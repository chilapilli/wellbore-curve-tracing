"""Stage 2 contact sheets: judge the track finder and the cut by eye (zones are not ground truth for borders).

One row per well, three panels over the same rows:
  main: raw scan + green = track borders from the first version (rogii.tracks)
  new:  images removed (pink = removed, rogii.images) + green = borders from rogii.tracks2
  cut + cleaned: tracks cut out and cleaned (rogii.cut) = what the network sees; scans with no long border kept whole

  python scripts/stage2_sheets.py [--seed 0] [--n 30] [--per-sheet 6] [--ids ...] [--procs 4]
  -> outputs/stage2_order/seed<N>_sheet<K>.png and outputs/stage2_order/tracks/<id>.json

Wells are drawn at random per PIL mode (MIX: test has 3-4 x more bilevel and palette scans than training), one strip of
--rows rows each, between 10 % and 90 % of the scan.
"""
import argparse
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (os.path.join(ROOT, "src"), os.path.join(ROOT, "pipeline")):
    sys.path.insert(0, p)
from rogii import cut, paths, tracks as T, tracks2 as T2  # noqa: E402
import preprocessing as pp  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
FOLDERS = [f"train_images_b{i:02d}" for i in range(1, 13)] + ["test_images_01", "test_images_02"]
MIX = {"RGB": 12, "RGBA": 4, "1": 7, "P": 7}   # scans per mode for --n 30; test has 3-4x more bilevel and palette


# ---------------------------------------------------------------------------------------------------------------------
# Contact sheets
# ---------------------------------------------------------------------------------------------------------------------
def green(im, bands, y0, scale):
    """Track borders as drawn lines, interpolated row by row (a skewed border is a slant); a border on the scan's
    edge is drawn just inside it."""
    d = ImageDraw.Draw(im)
    lw = max(1, round(2.5 / scale))
    ys = np.arange(y0, y0 + im.height)
    xl, xr = T2.border_rows(bands, ys)
    step = max(1, im.height // 300)
    for arr in (xl, xr):
        for k in range(arr.shape[1]):
            pts = []
            for r in list(range(0, im.height, step)) + [im.height - 1]:
                x = arr[r, k]
                if np.isnan(x):
                    if len(pts) > 1:
                        d.line(pts, fill=T.TRACK_COLOUR, width=lw)
                    pts = []
                    continue
                pts.append((min(max(float(x), lw / 2), im.width - 1 - lw / 2), r))
            if len(pts) > 1:
                d.line(pts, fill=T.TRACK_COLOUR, width=lw)
    return im


def shrink(im, scale):
    return im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)


def one_well(job):
    wid, folder, seed, rows, scale, out_dir = job
    path = f"{paths.find(folder)}/{wid}.tif"
    with Image.open(path) as img:
        H, mode = img.height, img.mode
    t = time.time()
    old = T.find_tracks(path)
    t_old = time.time() - t
    t = time.time()
    new = T2.find_tracks(path)
    t_new = time.time() - t
    T.save(new, os.path.join(out_dir, "tracks", f"{wid}.json"))
    rng = np.random.default_rng([seed, int(wid, 16) % (2 ** 31)])
    lo, hi = int(0.1 * H), max(int(0.1 * H) + 1, int(0.9 * H) - rows)
    y0 = int(rng.integers(lo, hi)) if H > rows else 0
    y1 = min(H, y0 + rows)
    raw = T.load_rows(path, y0, y1)
    with Image.open(path) as img:
        H = img.height
    m = pp.needed_margin()
    a, b = max(0, y0 - m), min(H, y1 + m)
    part = T.load_rows(path, a, b)               # flags from this part only (whole-scan flags in clean_cache.py)
    no_img, mask, cleaned = cut.cut_clean(part, new, y0, y1, margin=m, row0=a)
    tint = no_img.copy()
    tint[mask] = (0.6 * raw[mask] + [102, 40, 60]).clip(0, 255).astype(np.uint8)
    p1 = shrink(green(Image.fromarray(raw), old, y0, scale), scale)
    p2 = shrink(green(Image.fromarray(tint), new, y0, scale), scale)
    p3 = shrink(green(Image.fromarray(cleaned).convert("RGB"), new, y0, scale), scale)
    n_old = len(T.track_at(old, (y0 + y1) // 2)["tracks"]) if old else 0
    n_new = len(T.track_at(new, (y0 + y1) // 2)["tracks"]) if new else 0
    labels = [f"main: {n_old} tracks, {len(old)} bands", f"new: {n_new} tracks, {len(new)} bands (pink = image)",
              "cut + cleaned" + ("" if n_new else " (no tracks: kept whole)")]
    title = f"{wid}  {folder}  mode {mode}  rows {y0:,}-{y1:,} of {H:,}"
    return title, [(np.asarray(p), lab) for p, lab in zip((p1, p2, p3), labels)]


def sheet(results, out, header):
    font, small = ImageFont.load_default(size=22), ImageFont.load_default(size=16)
    gap, top = 12, 56
    rows = []
    for title, panels in results:
        w = sum(p.shape[1] for p, _ in panels) + gap * (len(panels) - 1)
        h = max(p.shape[0] for p, _ in panels)
        row = Image.new("RGB", (w, h + top), (255, 255, 255))
        d = ImageDraw.Draw(row)
        d.text((4, 2), title, fill=(0, 0, 0), font=font)
        x = 0
        for p, lab in panels:
            d.text((x + 4, 32), lab, fill=(70, 70, 70), font=small)
            row.paste(Image.fromarray(p), (x, top))
            if x:
                d.rectangle([x - gap, top, x - 1, top + h], fill=(200, 200, 200))
            x += p.shape[1] + gap
        rows.append(row)
    W = max(r.width for r in rows)
    im = Image.new("RGB", (W, 40 + sum(r.height + 24 for r in rows)), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((4, 8), header, fill=(0, 0, 0), font=font)
    y = 40
    for r in rows:
        im.paste(r, (0, y))
        y += r.height + 24
        d.line([0, y - 12, W, y - 12], fill=(150, 150, 150), width=2)
    im.save(out)


def all_scans():
    """[(id, folder, mode)] of every raw scan on disk."""
    out = []
    for f in FOLDERS:
        try:
            d = paths.find(f)
        except FileNotFoundError:
            continue
        for name in sorted(os.listdir(d)):
            if name.endswith(".tif"):
                with Image.open(f"{d}/{name}") as im:
                    out.append((name[:-4], f, im.mode))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=30, help="wells, split by mode like MIX (scaled)")
    ap.add_argument("--per-sheet", type=int, default=6)
    ap.add_argument("--ids", nargs="+", help="these wells instead (any raw folder)")
    ap.add_argument("--rows", type=int, default=1200)
    ap.add_argument("--scale", type=float, default=0.4)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "stage2_order"))
    args = ap.parse_args()
    scans = all_scans()
    if args.ids:
        where = {w: f for w, f, _ in scans}
        wells = [(w, where[w]) for w in args.ids]
        tag = "ids"
    else:
        rng = np.random.default_rng(args.seed)
        total = sum(MIX.values())
        wells = []
        for mode, k in MIX.items():
            pool = [(w, f) for w, f, m in scans if m == mode]
            k = min(len(pool), max(1, round(args.n * k / total)))
            wells += [pool[i] for i in rng.choice(len(pool), size=k, replace=False)]
        order = rng.permutation(len(wells))
        wells = [wells[i] for i in order]
        tag = f"seed{args.seed}"
    os.makedirs(os.path.join(args.out, "tracks"), exist_ok=True)
    print(f"{len(wells)} wells: {' '.join(w for w, _ in wells)}", flush=True)
    jobs = [(w, f, args.seed, args.rows, args.scale, args.out) for w, f in wells]
    t = time.time()
    with get_context("spawn").Pool(args.procs) as pool:
        results = pool.map(one_well, jobs, chunksize=1)
    for k in range(0, len(results), args.per_sheet):
        out = os.path.join(args.out, f"{tag}_sheet{k // args.per_sheet + 1}.png")
        header = (f"{tag}  wells {k + 1}-{min(len(results), k + args.per_sheet)} of {len(results)}   "
                  f"new order: images removed -> tracks cut (sustained borders only) -> cleaned")
        sheet(results[k:k + args.per_sheet], out, header)
        print("saved", out)
    print(f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
