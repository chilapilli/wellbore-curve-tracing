"""What the scans and labels really look like, for docs/DATA_FORMAT.md: scan mode, alpha, paper / grid / ink
colours, line width and style, label offset from the ink, overlap between labelled curves, and how the mask encodes
overlaps.

  python scripts/data_stats.py OUT_DIR [--sets b01 b02 b03 b12 test] [--per-set 80] [--procs 6] [--seed 0]
  python scripts/data_stats.py outputs/analysis/data_stats --sets b04 b05 --modes-only   # after downloading a batch

Writes OUT_DIR/modes.csv (header of every scan on disk), OUT_DIR/wells.csv (one row per sampled well) and
OUT_DIR/curves.csv (one row per labelled curve of a sampled well). A batch whose images are not on disk is measured
from its curves and mask only (overlap and mask columns). `test` has images only.

Without --modes-only, modes.csv is rewritten with the --sets given only. --modes-only replaces just those sets' rows
in the existing modes.csv, keeps the others and skips the well statistics: use it to add a newly downloaded batch
(stage 3's `--images mix:` reads a bilevel scan's cleaned PNG only if modes.csv lists the scan as mode 1).
"""
import argparse, colorsys, os, sys, time
from multiprocessing import get_context

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, f"{ROOT}/tools"); sys.path.insert(0, f"{ROOT}/src")
import metric  # noqa: E402
from rogii.paths import RAW  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
INK = 50          # a pixel is ink if one channel differs from the paper colour by more than this
WIN = 6           # half-width (px) of the row window looked at around a labelled point
ISOLATED = 8      # a labelled point is "isolated" if no other labelled curve is within this many px
NEAR = 4.0        # "overlapping": another labelled curve within the metric's tolerance


def colour_name(rgb):
    """Coarse ink-colour name of an RGB triple (0..255)."""
    r, g, b = (float(c) / 255 for c in rgb)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if max(r, g, b) - min(r, g, b) < 0.2 or s < 0.3:
        return "black" if v < 0.45 else "grey"
    h *= 360
    for top, name in ((20, "red"), (50, "orange/brown"), (75, "yellow"), (165, "green"), (195, "cyan"),
                      (260, "blue"), (330, "magenta/purple"), (360, "red")):
        if h < top:
            return name


def scan_paths(s):
    if s == "test":
        return {f[:-4]: f"{RAW}/{d}/{f}" for d in ("test_images_01", "test_images_02")
                for f in os.listdir(f"{RAW}/{d}") if f.endswith(".tif")}
    d = f"{RAW}/train_images_{s}"
    return {f[:-4]: f"{d}/{f}" for f in os.listdir(d) if f.endswith(".tif")} if os.path.isdir(d) else {}


def header(args):
    s, wid, path = args
    im = Image.open(path)
    return s, wid, im.mode, im.size[0], im.size[1]


def paper_of(rgb):
    """Paper colour: the most common colour (quantised to 8 levels per channel) of 3,000 random rows. Random, not
    every n-th row: some grids repeat every 25 rows, and a strided sample then lands on grid lines only."""
    rows = np.sort(np.random.default_rng(0).choice(len(rgb), min(len(rgb), 3000), replace=False))
    S = rgb[rows].reshape(-1, 3)
    q = (S // 32).astype(np.int32) @ np.array([64, 8, 1])
    vals, counts = np.unique(q, return_counts=True)
    top = vals[counts.argmax()]
    paper = np.median(S[q == top], 0)
    exact = np.unique(S.astype(np.int32) @ np.array([65536, 256, 1]), return_counts=True)[1]
    return paper, S, len(exact), exact.max() / len(S)


def runs(b):
    """Number of runs of True in a 1-D boolean array."""
    return int(np.count_nonzero(np.diff(np.concatenate([[0], b.astype(np.int8)])) == 1))


def image_stats(rgb, paper, zone):
    """Grid lines and colour fills in a 3,000-row block in the middle of the scan (zone=None) or of the zone."""
    H, W = rgb.shape[:2]
    if zone is not None:
        y0, y1 = int(zone[:, 1].min()), int(zone[:, 3].max())
        x0, x1 = int(max(0, zone[:, 0].min())), int(min(W, zone[:, 2].max()))
    else:
        y0, y1, x0, x1 = 0, H, 0, W
    mid = (y0 + y1) // 2
    a, b = max(0, mid - 1500), min(H, mid + 1500)
    blk = rgb[a:b, x0:x1].astype(np.int16)
    d = np.abs(blk - paper).max(2)
    ink = d > INK
    out = {"ink_share": float(ink.mean())}
    vcol = ink.mean(0) > 0.7                      # columns inked over 70 % of the block: vertical grid / track border
    hrow = ink.mean(1) > 0.4                      # rows inked over 40 % of the width: horizontal grid lines
    out["v_lines_per_1000px"] = runs(vcol) / max(1, x1 - x0) * 1000
    out["h_lines_per_1000rows"] = runs(hrow) / max(1, b - a) * 1000
    for key, sel in (("v_grid", ink & vcol[None, :]), ("h_grid", ink & hrow[:, None])):
        px = blk[sel]
        out[key + "_rgb"] = np.median(px, 0).round().astype(int).tolist() if len(px) > 50 else None
        out[key + "_colour"] = colour_name(np.median(px, 0)) if len(px) > 50 else None
    sat = (blk.max(2) - blk.min(2)) > 40
    out["colour_fill_share"] = float(binary_erosion(sat & (d > 30), np.ones((9, 9), bool)).mean())
    out["solid_fill_share"] = float(binary_erosion(d > 30, np.ones((9, 9), bool)).mean())
    return out


def curve_stats(curves, mask, rgb, paper):
    """One dict per labelled curve: overlap with other curves, how the mask shows it, and (with an image) its ink."""
    P = metric._Parts(curves)
    pts = [sp.pts for sp in P.curves]
    n = len(pts)
    if n == 0:
        return [], []
    sub = [p[::2] for p in pts]                                     # 2 px spacing is enough for distance tests
    own = np.repeat(np.arange(n), [len(p) for p in sub])
    allp = np.concatenate(sub)
    tree = cKDTree(allp)
    rows, pairs = [], []
    H, W = mask.shape
    for i, p in enumerate(sub):
        d, j = tree.query(p, k=24, distance_upper_bound=ISOLATED)
        o = own[np.minimum(j, len(own) - 1)]
        other8 = np.isfinite(d) & (o != i)
        other4 = other8 & (d <= NEAR)
        near4 = other4.any(1)
        # pairwise: share of curve i within 4 px of curve j
        hit_pt, hit_k = np.nonzero(other4)
        if len(hit_pt):
            u = np.unique(hit_pt * n + o[hit_pt, hit_k])
            cnt = np.bincount(u % n, minlength=n)
            for jj in np.flatnonzero(cnt):
                pairs.append((i, int(jj), cnt[jj] / len(p)))
        q = pts[i]
        ry = np.clip(np.rint(q[:, 1]).astype(int), 0, H - 1)
        rx = np.clip(np.rint(q[:, 0]).astype(int), 0, W - 1)
        mv = mask[ry, rx]
        r = {"curve": i, "length_px": len(q), "rows": float(q[:, 1].max() - q[:, 1].min()),
             "parts": int(P.curves[i].part.max()) + 1,
             "overlap4": float(near4.mean()), "isolated": float((~other8.any(1)).mean()),
             "mask_own": float((mv == i + 1).mean()), "mask_zero": float((mv == 0).mean()),
             "mask_other": float(((mv != i + 1) & (mv > 0)).mean()),
             "mask_mode_ok": bool(np.bincount(mv, minlength=i + 2).argmax() == i + 1)}
        iso = ~other8.any(1)
        qi = p[iso][::2]                                            # isolated points, 4 px apart
        if len(qi) > 20:
            yy = np.clip(np.rint(qi[:, 1]).astype(int), 0, H - 1)
            xx = np.clip(np.rint(qi[:, 0]).astype(int), WIN, W - WIN - 1)
            cols = xx[:, None] + np.arange(-WIN, WIN + 1)[None, :]
            mw = (mask[yy[:, None], cols] == i + 1).sum(1)
            # near-vertical points: the row window then cuts the line straight across
            k = np.flatnonzero(iso)[::2]
            nb = np.clip(k + 2, 0, len(p) - 1), np.clip(k - 2, 0, len(p) - 1)
            dy = p[nb[0], 1] - p[nb[1], 1]; dx = p[nb[0], 0] - p[nb[1], 0]
            vert = np.abs(dx) < 0.3 * np.maximum(dy, 1e-6)
            r["mask_width"] = float(np.median(mw[vert])) if vert.sum() > 10 else np.nan
            if rgb is not None:
                px = rgb[yy[:, None], cols].astype(np.int16)        # (m, 2 WIN + 1, 3)
                dist = np.abs(px - paper).max(2)
                inkm = dist > INK
                present = inkm.any(1)
                r["coverage"] = float(present.mean())               # share of the drawn curve with ink under it
                if present.sum() > 10:
                    core = px[np.arange(len(px)), dist.argmax(1)][present]
                    col = np.median(core, 0)
                    r["rgb"] = col.round().astype(int).tolist()
                    r["colour"] = colour_name(col)
                    r["contrast"] = float(np.median(dist.max(1)[present]))
                    pv = present & vert
                    if pv.sum() > 10:
                        r["ink_width"] = float(np.median(inkm[pv].sum(1)))
                        w = dist[pv] * inkm[pv]
                        cx = (w * np.arange(-WIN, WIN + 1)).sum(1) / w.sum(1)
                        off = np.abs(xx[pv] + cx - qi[pv, 0])
                        r["offset_med"] = float(np.median(off)); r["offset_p90"] = float(np.percentile(off, 90))
        rows.append(r)
    return rows, pairs


def well(args):
    s, wid, img, msk, cell, zcell = args
    t = time.time()
    w = {"set": s, "id": wid}
    rgb = paper = zone = None
    if img:
        im = Image.open(img)
        w.update(mode=im.mode, W=im.size[0], H=im.size[1])
        raw = np.asarray(im)
        if im.mode == "RGBA":
            a = raw[..., 3]
            w.update(alpha_min=int(a.min()), alpha_below_255=float((a < 255).mean()))
            rgb = raw[..., :3]                                      # convert("RGB") drops alpha the same way
        elif im.mode == "P":
            w["palette_used"] = int(len(np.unique(raw[::7])))
            rgb = np.asarray(im.convert("RGB"))
        else:
            rgb = raw if im.mode == "RGB" else np.asarray(im.convert("RGB"))
        del raw
        paper, S, ncol, exact = paper_of(rgb)
        w.update(paper_rgb=paper.round().astype(int).tolist(), distinct_colours=ncol, paper_exact_share=exact)
    if zcell is not None:
        zone = metric._parse_zone(zcell)
        w["zone_rects"] = len(zone)
    if rgb is not None:
        w.update(image_stats(rgb, paper, None))                    # whole width, middle of the scan: same for test
        if zone is not None:
            w.update({f"zone_{k}": v for k, v in image_stats(rgb, paper, zone).items()})
    crows, pairs = [], []
    if cell is not None:
        curves = metric._parse_curves(cell, ValueError, wid)
        w["n_curves"] = len(curves)
        mask = np.asarray(Image.open(msk))
        w["mask_max"] = int(mask.max())
        crows, pairs = curve_stats(curves, mask, rgb, paper)
        for r in crows:
            r.update(set=s, id=wid, mode=w.get("mode"))
        cname = {r["curve"]: r.get("colour") for r in crows}
        crgb = {r["curve"]: r.get("rgb") for r in crows}
        share = {(i, j): sh for i, j, sh in pairs}                 # share of curve i within 4 px of curve j
        keys = sorted({(min(i, j), max(i, j)) for i, j, _ in pairs})
        pairs = [dict(set=s, id=wid, a=a, b=b, share=max(share.get((a, b), 0), share.get((b, a), 0)),
                      share_min=min(share.get((a, b), 0), share.get((b, a), 0)),
                      same_name=(cname[a] is not None and cname[a] == cname[b]),
                      cdist=(float(np.abs(np.subtract(crgb[a], crgb[b])).max())
                             if crgb[a] is not None and crgb[b] is not None else np.nan))
                 for a, b in keys]
    w["seconds"] = time.time() - t
    return w, crows, pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sets", nargs="*", default=["b01", "b02", "b03", "b12", "test"])
    ap.add_argument("--per-set", type=int, default=80)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--modes-only", action="store_true", help="only update modes.csv: replace the rows of --sets, "
                    "keep the other sets' rows, skip the well statistics")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    paths = {s: scan_paths(s) for s in a.sets}
    ctx = get_context("spawn")
    with ctx.Pool(a.procs) as pool:
        heads = pool.map(header, [(s, w, p) for s in a.sets for w, p in sorted(paths[s].items())], chunksize=32)
    modes = pd.DataFrame(heads, columns=["set", "id", "mode", "W", "H"])
    path = f"{a.out}/modes.csv"
    if a.modes_only and os.path.exists(path):
        old = pd.read_csv(path, dtype={"id": str})
        modes = pd.concat([old[~old["set"].isin(a.sets)], modes], ignore_index=True)
    modes.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    if a.modes_only:
        print(f"modes.csv: {len(modes)} scans; " + ", ".join(f"{k} {v}" for k, v in modes["set"].value_counts().sort_index().items()))
        return
    jobs = []
    for s in a.sets:
        if s == "test":
            ids = sorted(paths[s])
            pick = pd.Series(ids).sample(min(a.per_set, len(ids)), random_state=a.seed)
            jobs += [(s, w, paths[s][w], None, None, None) for w in pick]
            continue
        cur = pd.read_csv(f"{RAW}/train_curves_{s}.csv", dtype={"id": str}).sample(frac=1, random_state=a.seed)
        cur = cur.head(a.per_set)
        jobs += [(s, r.id, paths[s].get(r.id), f"{RAW}/train_masks_{s}/{r.id}.png", r.curves, r.zone)
                 for r in cur.itertuples()]
        del cur
    t0 = time.time()
    W, C, Pr = [], [], []
    with ctx.Pool(a.procs) as pool:
        for k, (w, c, p) in enumerate(pool.imap_unordered(well, jobs, chunksize=1)):
            W.append(w); C += c; Pr += p
            if (k + 1) % 25 == 0:
                print(f"{k + 1}/{len(jobs)} wells, {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(W).to_csv(f"{a.out}/wells.csv", index=False)
    pd.DataFrame(C).to_csv(f"{a.out}/curves.csv", index=False)
    pd.DataFrame(Pr).to_csv(f"{a.out}/pairs.csv", index=False)
    print(f"done: {len(W)} wells, {len(C)} curves, {len(Pr)} overlapping pairs, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
