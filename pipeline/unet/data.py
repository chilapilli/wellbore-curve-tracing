"""Stage 3 training data: crops streamed from whole scans, targets drawn from the polylines (targets.py).

No crop cache: each DataLoader worker loads one well at a time (about 1 s for a cleaned PNG), finds its curve styles,
cuts `per_well` crops and draws their targets, and hands them out through a shuffle buffer so that a batch mixes
wells. This scales to b01-b11 (5,498 wells) without RAM or disk limits.

Crops per well: `pos_share` are centred near a random labelled vertex (offset 64 px or more from the crop edge),
the rest lie at a random place inside a random zone rectangle (grid, text, empty paper inside the labelled tracks).
Wells are drawn with weight `oversample` for bilevel and palette scans, 1 for the rest.
"""
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch.utils.data import IterableDataset, get_worker_info

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
from rogii.io import load_rgb  # noqa: E402
from rogii.paths import cleaned_path, image_path  # noqa: E402

from . import targets as T  # noqa: E402
from .augment import augment  # noqa: E402

MODES = os.path.join(ROOT, "outputs", "analysis", "data_stats", "modes.csv")
LABELS = os.path.join(ROOT, "outputs", "unet", "labels")


@dataclass
class Well:
    id: str
    batch: str
    mode: str
    image: str          # path of the scan (cleaned PNG or raw TIFF)
    labels: str         # path of the label .npz


@dataclass
class CropCfg:
    size: int = 512
    per_well: int = 32
    pos_share: float = 0.7
    oversample: float = 3.0
    width: int = T.LINE_PX
    sigma: float = 0.0
    near: int = T.NEAR_PX
    gap: int = 0
    gap_w: float = 1.0
    augment: bool = True
    buffer: int = 96
    seed: int = 0
    extra: dict = field(default_factory=dict)   # more targets.draw arguments: extras=True, mult_px, skel_w


def scan_modes():
    """id -> PIL mode of the raw scan, for every scan measured by scripts/data_stats.py (b01-b03, b12, test)."""
    m = pd.read_csv(MODES, dtype={"id": str})
    return dict(zip(m["id"], m["mode"]))


def scan_path(wid, batch, images, mode, wait_clean=False):
    """The scan a well is read from. images: None or 'raw' = the raw TIFF; '<cache>' = the cleaned PNG in that
    cache; 'mix:<cache>' = the cleaned PNG for bilevel scans (mode '1') if it is there, else the raw TIFF (stage 1
    decision: cleaning helps bilevel scans only). None if the file is not on disk."""
    if images and images != "raw" and not images.startswith("mix:"):
        path = cleaned_path(images, wid, batch)
        return path if os.path.exists(path) else None
    if images and images.startswith("mix:") and mode == "1":
        path = cleaned_path(images[4:], wid, batch)
        if os.path.exists(path) or wait_clean:          # wait_clean: never fall back to the raw bilevel scan
            return path
    try:
        path = image_path(wid, batch)
    except FileNotFoundError:                          # the batch's raw folder is not on disk
        return None
    return path if os.path.exists(path) else None


def wells(batches, images=None, labels=LABELS, ids=None, wait_clean=False):
    """Wells of the batches with a scan (see scan_path) and labels on disk. wait_clean (with 'mix:'): a bilevel well
    whose cleaned PNG is not there yet is listed with that path anyway; CropStream skips it until the PNG appears
    (cleaning still running), instead of training on the raw bilevel scan."""
    modes = scan_modes()
    man = pd.read_csv(os.path.join(os.environ.get("ROGII_DATA", os.path.join(ROOT, "data", "raw")),
                                   "train_manifest.csv"), dtype={"id": str})
    keep = set(ids) if ids is not None else None
    out = []
    for b in batches:
        for wid in sorted(man.loc[man.part == b, "id"]):
            if keep is not None and wid not in keep:
                continue
            mode = modes.get(wid, "RGB")
            img = scan_path(wid, b, images, mode, wait_clean)
            lab = T.labels_path(labels, b, wid)
            if img and os.path.exists(lab):
                out.append(Well(wid, b, mode, img, lab))
    return out


def crop_origins(lab, H, W, cfg, rng):
    C = cfg.size
    pts = T.positive_points(lab)
    zone = lab["zone"]
    out = []
    for k in range(cfg.per_well):
        if (k < cfg.per_well * cfg.pos_share and len(pts)) or not len(zone):
            x, y = pts[rng.integers(len(pts))]
            y0 = int(y) - int(rng.integers(64, C - 64))
            x0 = int(x) - int(rng.integers(64, C - 64))
        else:
            zx0, zy0, zx1, zy1 = zone[rng.integers(len(zone))]
            y0 = int(rng.uniform(zy0, max(zy0 + 1, zy1 - C)))
            x0 = int(rng.uniform(zx0, max(zx0 + 1, zx1 - C)))
        out.append((max(0, min(y0, H - C)) if H >= C else 0, max(0, min(x0, W - C)) if W >= C else 0))
    return out


def styles_of(well, img, lab):
    """Curve styles of a well, read from the ink of the scan it is trained on; cached beside its labels as
    <id>.styles<version>_<image folder>.npy (the cleaned and raw scans can disagree)."""
    tag = os.path.basename(os.path.dirname(os.path.dirname(well.image))) if well.image.endswith(".png") else "raw"
    path = well.labels[:-4] + f".styles{T.STYLE_VERSION}_{tag}.npy"
    if os.path.exists(path):
        st = np.load(path)
        if len(st) == T.n_curves(lab):
            return st
    st, _ = T.curve_styles(lab, img)
    tmp = path[:-4] + f".{os.getpid()}.tmp.npy"
    np.save(tmp, st)
    os.replace(tmp, path)
    return st


def crops_of_well(well, cfg, rng):
    """Load a well and yield (image (C, C, 3) uint8, targets (7, C, C) float16, what augmentation did)."""
    img = load_rgb(well.image)
    lab = T.load(well.labels)
    styles = styles_of(well, img, lab)
    H, W = img.shape[:2]
    C = cfg.size
    for y0, x0 in crop_origins(lab, H, W, cfg, rng):
        h, w = min(C, H - y0), min(C, W - x0)
        x = np.full((C, C, 3), 255, np.uint8)
        x[:h, :w] = img[y0:y0 + h, x0:x0 + w]
        d = T.draw(lab, y0, x0, h, w, styles, cfg.width, cfg.sigma, cfg.near, cfg.gap, cfg.gap_w, **cfg.extra)
        t = np.zeros((len(d), C, C), np.float32)
        t[:, :h, :w] = d
        lr, ud = (rng.random() < 0.5, rng.random() < 0.5) if cfg.augment else (False, False)
        if lr:
            x = x[:, ::-1]
        if ud:
            x = x[::-1]
        t = T.flip_targets(t, lr, ud)
        how = "none"
        if cfg.augment:
            x, how = augment(np.ascontiguousarray(x), well.mode, rng)
        yield np.ascontiguousarray(x), t.astype(np.float16), how


class CropStream(IterableDataset):
    """Endless stream of (image (3, C, C) uint8 tensor, targets (7, C, C) float16 tensor)."""

    def __init__(self, wells_, cfg):
        super().__init__()
        self.wells, self.cfg = wells_, cfg
        w = np.array([cfg.oversample if wl.mode in ("1", "P") else 1.0 for wl in wells_])
        self.p = w / w.sum()

    def __iter__(self):
        info = get_worker_info()
        wid = info.id if info else 0
        rng = np.random.default_rng([self.cfg.seed, wid, os.getpid()])
        buf = []
        while True:
            well = self.wells[rng.choice(len(self.wells), p=self.p)]
            if not os.path.exists(well.image):           # bilevel scan still being cleaned (wells(wait_clean=True))
                continue
            try:
                for x, t, _ in crops_of_well(well, self.cfg, rng):
                    buf.append((x, t))
            except Exception as e:                   # a broken file must not stop training
                print(f"skip {well.id}: {e}", flush=True)
                continue
            while len(buf) > self.cfg.buffer // 2:
                x, t = buf.pop(rng.integers(len(buf)))
                yield torch.from_numpy(np.array(x)).permute(2, 0, 1), torch.from_numpy(t)


def fixed_crops(wells_, cfg, n_per_well=4, seed=1234):
    """Deterministic crops for monitoring (no augmentation): uint8 (N, 3, C, C), float16 (N, 7, C, C), modes."""
    c = CropCfg(**{**cfg.__dict__, "augment": False, "per_well": n_per_well})
    xs, ts, ms = [], [], []
    for k, well in enumerate(wells_):
        rng = np.random.default_rng([seed, k])
        for x, t, _ in crops_of_well(well, c, rng):
            xs.append(x.transpose(2, 0, 1))
            ts.append(t)
            ms.append(well.mode)
    return np.stack(xs), np.stack(ts), ms
