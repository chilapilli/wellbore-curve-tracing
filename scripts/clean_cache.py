"""Clean wells and cache them as PNG, so the U-Net can be trained and validated on cleaned scans (train.py /
validate.py --images DIR). Each scan goes through stage 2 then stage 1 (rogii.cut): images removed, tracks found
(rogii.tracks2), everything outside the tracks blanked to white (25 px of slack), the tracks cleaned with stage 1
(pipeline/preprocessing.py) told where they are. The tracks are written next to the scan, <id>.tracks.json: later
steps get the pixels in each track with rogii.cut.labels(json, H, W). --no-cut: stage 1 alone on the whole scan (the
original order; no JSON).

Only bilevel scans are cleaned (--clean-modes 1, the default; decided in docs/stages/1-cleaning.md, "Result: clean
bilevel scans only": cleaning helps bilevel only and harms palette). Every other scan gets its tracks found and the raw scan
linked in as <id>.tif (a hard link: no extra disk), so a reader of the cache (rogii.paths.cleaned_path) gets the
cleaned scan where there is one and the raw scan elsewhere. A cleaned <id>.png left from an earlier run of another
mode is removed. --clean-modes all cleans every scan (the clean_v3 behaviour). --reuse DIR hard-links what DIR already
holds (its tracks JSON, and its cleaned scan for scans this run cleans) instead of redoing it:

  python scripts/clean_cache.py --train b01 --wells 0 --val --reuse outputs/clean_v3 --out outputs/mixed_v3

  python scripts/clean_cache.py --train b01 --wells 132 --out outputs/clean_default     # the wells train.py picks
  python scripts/clean_cache.py --val --out outputs/clean_default                        # 60 val + 24 bilevel/palette
  python scripts/clean_cache.py --ids configs/val_b12_rgba.txt --out outputs/clean_v2     # b12 wells from a list
  python scripts/clean_cache.py --train b01 --wells 132 --val --cut-only --tracks-from outputs/clean_v3 --out outputs/cut_v3
                                                    # stage 2 alone, same tracks as clean_v3: what stage 1 adds
  python scripts/clean_cache.py --val --out outputs/clean_fade50 --set GRID_FADE=0.5      # override constants
  python scripts/clean_cache.py --test test_images_01 test_images_02 --out outputs/clean_default   # the test scans
  python scripts/clean_cache.py --train b07 --wells 0 --part 1/2 --out outputs/clean_v2    # every 2nd well of b07

--wells 0 takes every well of the batches whose scan is on disk (masks not needed). --part K/N keeps every N-th well
(by id), starting at the K-th, so N machines can share a folder. --modes 1,L keeps only bilevel and grey scans (PIL
modes); --only bilevel,grey keeps the scans preprocessing.py treats as bilevel or grey (it decodes each scan to tell).
With --force, wells already cleaned are cleaned again: after a change to preprocessing.py that only some scans see,

  python scripts/clean_cache.py --train b01 --wells 0 --val --only bilevel,grey --force --out outputs/clean_v2

Scans are written to <out>/<raw folder>/<id>.png, e.g. outputs/clean_v2/train_images_b01/0018ca82.png and
outputs/clean_v2/test_images_01/003bf3a0.png. Older caches hold <out>/<id>.png: --organise moves
those into the folders (readers take either; a flat file found while cleaning is moved, not redone):

  python scripts/clean_cache.py --organise --out outputs/clean_default

Each run appends a line to <out>/settings.txt: date, git commit, a hash of pipeline/preprocessing.py and of the
stage 2 code (src/rogii/tracks2.py, images.py, cut.py; "cut=off" with --no-cut) and the overrides, so a cache made by an older preprocessing can be told apart. Wells already in <out> are skipped: after
changing preprocessing.py, write to a new --out.

Strips are TALL rows high (not the U-Net's 1,024): each strip is cleaned with the full margin (needed_margin) above and
below, so the output is the same as with short strips, about 3 x faster.
"""
import argparse
import os
import shutil
import sys
import time
from multiprocessing import get_context

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
sys.path.insert(0, HERE)

from rogii import paths  # noqa: E402
from rogii.paths import cleaned_folder  # noqa: E402

TALL = 6000
SETS = []


def init(sets):
    import preprocessing as P
    for k, v in sets:
        if not hasattr(P, k):
            raise SystemExit(f"preprocessing has no constant {k}")
        setattr(P, k, v)


def src_path(wid, batch):
    """A training batch (b01..b12) or a test folder (test_images_01)."""
    if batch.startswith("test"):
        return f"{paths.find(batch)}/{wid}.tif"
    return paths.image_path(wid, batch)


def provenance():
    import datetime
    import hashlib
    import subprocess
    root = os.path.join(HERE, "..")
    commit = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", root, "status", "--porcelain", "pipeline/preprocessing.py"],
                           capture_output=True, text=True).stdout.strip()
    sha = hashlib.sha1(open(os.path.join(root, "pipeline", "preprocessing.py"), "rb").read()).hexdigest()[:10]
    h = hashlib.sha1()
    for f in ("tracks.py", "tracks2.py", "images.py", "cut.py"):
        h.update(open(os.path.join(root, "src", "rogii", f), "rb").read())
    return (f"{datetime.datetime.now():%Y-%m-%d %H:%M} commit={commit}{'+edits' if dirty else ''} "
            f"preprocessing.py sha1={sha} stage2 sha1={h.hexdigest()[:10]}")


def link(src, dst):
    """dst becomes a hard link to src (a copy if the two are on different disks). Written under a temporary name and
    renamed, so dst is never half-written, and a file already at dst is replaced, not written into (it may itself be
    a link to a raw scan)."""
    tmp = dst + ".link"
    if os.path.lexists(tmp):
        os.remove(tmp)
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def keep_raw(wid, batch, path, json_path, force, reuse):
    """A scan of a mode that is not cleaned: tracks found (or reused), the raw scan linked in as <id>.tif."""
    from rogii import tracks as T, tracks2 as T2
    raw = path[:-4] + ".tif"
    if os.path.exists(raw) and os.path.exists(json_path) and not os.path.exists(path) and not force:
        return wid, 0.0
    t = time.time()
    src = src_path(wid, batch)
    if force or not os.path.exists(json_path):
        given = reuse and f"{reuse}/{cleaned_folder(batch)}/{wid}.tracks.json"
        if given and os.path.exists(given):
            link(given, json_path)
        else:
            T.save(T2.find_tracks(src), json_path + ".tmp")
            os.replace(json_path + ".tmp", json_path)
    link(src, raw)
    if os.path.exists(path):
        os.remove(path)                               # cleaned by an earlier run: the raw scan is used now
    return wid, time.time() - t


def clean_one(job):
    import preprocessing as P
    from PIL import Image
    wid, batch, out, force, only, do_cut, cut_only, tracks_from, clean_modes, reuse = job
    path = f"{out}/{cleaned_folder(batch)}/{wid}.png"
    json_path = path[:-4] + ".tracks.json"
    if do_cut and not cut_only and clean_modes is not None:
        Image.MAX_IMAGE_PIXELS = None
        if Image.open(src_path(wid, batch)).mode not in clean_modes:
            return keep_raw(wid, batch, path, json_path, force, reuse)
        if os.path.lexists(path[:-4] + ".tif"):
            os.remove(path[:-4] + ".tif")             # was kept raw by an earlier run: cleaned now
    if os.path.exists(path) and (os.path.exists(json_path) or not do_cut) and not force:
        return wid, 0.0
    if reuse and do_cut and not cut_only and not force:
        have = f"{reuse}/{cleaned_folder(batch)}/{wid}"
        if os.path.exists(have + ".png") and os.path.exists(have + ".tracks.json"):
            link(have + ".tracks.json", json_path)
            link(have + ".png", path)
            return wid, 0.0
    if os.path.exists(f"{out}/{wid}.png") and not force:   # flat layout of older caches: move it in
        os.replace(f"{out}/{wid}.png", path)
        return wid, 0.0
    t = time.time()
    rgb = P.load_rgb(src_path(wid, batch))
    if only and not (("bilevel" in only and P.is_bilevel(rgb)) or ("grey" in only and P.is_grey(rgb))):
        return wid, -1.0                             # not a kind asked for: left as it is
    if do_cut:
        from rogii import cut, tracks as T, tracks2 as T2
        given = tracks_from and f"{tracks_from}/{cleaned_folder(batch)}/{wid}.tracks.json"
        if cut_only:
            bands = T.load(given) if given and os.path.exists(given) else T2.find_tracks(src_path(wid, batch))
            res = cut.cut_scan(rgb, bands, height=TALL)
        else:
            res, bands = cut.clean_scan(src_path(wid, batch), rgb, height=TALL)
        T.save(bands, json_path + ".tmp")
        os.replace(json_path + ".tmp", json_path)
    else:
        res = np.empty_like(rgb)
        for y0, strip in P.tiles(rgb, height=TALL, overlap=0):
            res[y0:y0 + len(strip)] = strip
    cv2.imwrite(path + ".tmp.png", cv2.cvtColor(res, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    os.replace(path + ".tmp.png", path)
    return wid, time.time() - t


def main():
    from train import pick_wells
    from rogii.paths import val_ids
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=None, help="batches, as train.py --batches")
    ap.add_argument("--wells", type=int, default=500, help="as train.py --wells; 0: every well whose scan is on disk")
    ap.add_argument("--part", default=None, help="K/N: every N-th well by id, from the K-th (split across machines)")
    ap.add_argument("--val", action="store_true", help="the 60 b12 val wells + configs/val_b12_bilevel_palette.txt")
    ap.add_argument("--ids", nargs="*", default=[], help="files of b12 ids, one per line, e.g. configs/val_b12_rgba.txt")
    ap.add_argument("--test", nargs="*", default=[], help="test image folders, e.g. test_images_01 test_images_02")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="K=value overrides of preprocessing constants")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--modes", default=None, help="only scans of these PIL modes, e.g. 1,L (bilevel, grey) or RGB,RGBA,P")
    ap.add_argument("--only", default=None, help="bilevel and/or grey: only scans preprocessing.py treats as such "
                                                 "(is_bilevel, is_grey on the whole scan; a 2-colour RGB file is bilevel)")
    ap.add_argument("--no-cut", action="store_true", help="stage 1 alone on the whole scan (no tracks cut, no JSON)")
    ap.add_argument("--cut-only", action="store_true", help="stage 2 alone: images removed, outside the tracks white, "
                    "no stage 1 cleaning (to measure what each stage does)")
    ap.add_argument("--tracks-from", default=None, help="with --cut-only: reuse <dir>/<raw folder>/<id>.tracks.json "
                    "from another cache (e.g. outputs/clean_v3), so both cut the same tracks")
    ap.add_argument("--clean-modes", default="1", help="PIL modes cleaned (default 1: bilevel only); the other scans "
                    "get tracks and the raw scan linked as <id>.tif. 'all': clean every scan (clean_v3)")
    ap.add_argument("--reuse", default=None, help="a cache made by the same code (e.g. outputs/clean_v3): hard-link "
                    "its tracks JSON and cleaned scans instead of redoing them")
    ap.add_argument("--force", action="store_true", help="clean again wells already in --out (after a cleaning change)")
    ap.add_argument("--shuffle", action="store_true", help="random order: a third copy on the same --out")
    ap.add_argument("--organise", action="store_true", help="move <out>/<id>.png into <out>/<raw folder>/, then stop")
    ap.add_argument("--shortest-first", action="store_true", help="for a second copy on the same --out: wells done by either are skipped")
    a = ap.parse_args()

    sets = [(kv.split("=", 1)[0], eval(kv.split("=", 1)[1])) for kv in a.set]
    os.makedirs(a.out, exist_ok=True)
    if a.organise:
        return organise(a.out)
    jobs = []
    if a.train and a.wells == 0:
        from train import read_curves_ids
        jobs += [(i, b, a.out) for b in a.train.split(",") for i in read_curves_ids(b)
                 if os.path.exists(src_path(i, b))]
    elif a.train:
        jobs += [(i, b, a.out) for i, b in pick_wells(a.train, a.wells)]
    if a.val:
        jobs += [(i, "b12", a.out) for i in val_ids(60) + extra_val_ids()]
    for path in a.ids:
        jobs += [(i, "b12", a.out) for i in read_ids(path)]
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    for folder in a.test:
        jobs += [(f[:-4], folder, a.out) for f in sorted(os.listdir(paths.find(folder))) if f.endswith(".tif")]
    if a.part:
        k, n = (int(v) for v in a.part.split("/"))
        jobs = sorted(set(jobs))[k - 1::n]
    jobs = list(dict.fromkeys(jobs))                                         # --val and --ids may overlap
    if a.modes:
        keep = set(a.modes.split(","))
        jobs = [j for j in jobs if Image.open(src_path(j[0], j[1])).mode in keep]
    only = set(a.only.split(",")) if a.only else None
    if a.cut_only and a.no_cut:
        raise SystemExit("--cut-only and --no-cut together leave nothing to do")
    clean_modes = None if a.clean_modes == "all" else set(a.clean_modes.split(","))
    jobs = [(*j, a.force, only, not a.no_cut, a.cut_only, a.tracks_from, clean_modes, a.reuse) for j in jobs]
    jobs.sort(key=lambda j: -Image.open(src_path(j[0], j[1])).height)       # longest first: even load
    if a.shortest_first:
        jobs.reverse()
    if a.shuffle:
        np.random.default_rng().shuffle(jobs)
    for folder in {cleaned_folder(j[1]) for j in jobs}:
        os.makedirs(f"{a.out}/{folder}", exist_ok=True)
    with open(f"{a.out}/settings.txt", "a") as f:
        f.write(f"{provenance()}{' cut=off' if a.no_cut else ''}{' stage1=off' if a.cut_only else ''} clean_modes={a.clean_modes} reuse={a.reuse} overrides={a.set} modes={a.modes} only={a.only} force={a.force} wells={len(jobs)}\n")
    t0 = time.time()
    with get_context("spawn").Pool(a.procs, initializer=init, initargs=(sets,)) as pool:
        skipped = 0
        for k, (wid, dt) in enumerate(pool.imap_unordered(clean_one, jobs), 1):
            skipped += dt < 0
            if k % 10 == 0 or k == len(jobs):
                print(f"  cleaned {k}/{len(jobs)}  {time.time() - t0:.0f} s"
                      + (f"  ({skipped} not {a.only}, left)" if a.only else ""), flush=True)


def organise(out):
    """Move the flat <out>/<id>.png of older caches into <out>/<raw folder>/<id>.png."""
    import pandas as pd
    where = dict(pd.read_csv(os.path.join(paths.RAW, "train_manifest.csv"), dtype={"id": str})[["id", "part"]].values)
    where = {i: cleaned_folder(b) for i, b in where.items()}
    for folder in ("test_images_01", "test_images_02"):
        try:
            where.update({f[:-4]: folder for f in os.listdir(paths.find(folder)) if f.endswith(".tif")})
        except FileNotFoundError:
            pass
    flat = [f for f in os.listdir(out) if f.endswith(".png") and not f.endswith(".tmp.png")]
    moved, unknown = 0, []
    for f in flat:
        folder = where.get(f[:-4])
        if folder is None:
            unknown.append(f)
            continue
        os.makedirs(f"{out}/{folder}", exist_ok=True)
        os.replace(f"{out}/{f}", f"{out}/{folder}/{f}")
        moved += 1
    print(f"moved {moved} scans into folders" + (f"; {len(unknown)} not found in the manifest or test folders: "
                                                   f"{unknown[:5]}" if unknown else ""))


def read_ids(path):
    return [s.strip() for s in open(path) if s.strip() and not s.startswith("#")]


def extra_val_ids():
    return read_ids(os.path.join(HERE, "..", "configs", "val_b12_bilevel_palette.txt"))


if __name__ == "__main__":
    main()
