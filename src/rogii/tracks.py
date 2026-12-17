"""Stage 2: find the tracks (vertical panels) of a scan, and the borders inside them. No training.

A track is a panel ruled with a grid: its horizontal grid lines run from its left border to its right border, and
stop there. So the columns crossed by many long horizontal runs are the tracks, and each end of such a stretch is
snapped to the full-height vertical line there (the border). A track can be split into sub-tracks by a vertical line
heavier than its grid lines (a *divider*).

Output, per band of rows (all x in scan columns, all y in scan rows):

    {"y0": int, "y1": int,
     "tracks": [[x_left, x_right], ...],             # outer borders, left to right
     "dividers": [[x, ratio, top, spacing], ...]}    # heavier lines inside a track (see dividers_of)

Look at it:      python -m rogii.tracks [--seed 0] [--n 6] [--mode 1 P] [--ids ...]   (from src/)
                 -> outputs/tracks/contact_seed0.png: random wells with a cleaned scan in outputs/clean_v2, raw and
                 cleaned side by side, borders drawn. Zones are not ground truth: judge the borders by eye.
Write files:     python -m rogii.tracks --write b12 [--ids ...] [--cleaned]   -> outputs/tracks/<id>.json
In code:         bands = find_tracks(path_to_scan)
"""
import json
import os

import cv2
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

# ---------------------------------------------------------------------------------------------------------------------
# Parameters. "symptom -> which way to move it" in each comment.
# ---------------------------------------------------------------------------------------------------------------------
BLOCK = 400            # rows: the layout is measured per block, then equal neighbours are merged into bands
MARGIN = 100           # rows of context above and below a block (flatten, runs), cut off again
INK_THRESH = 40        # ink = 255 - min(R, G, B) after flattening the paper; faint grids missed -> lower
PAPER_K = 300          # flatten window (px), wider than any line
V_LEN, V_GAP = 150, 9  # vertical runs >= V_LEN rows, gaps <= V_GAP bridged (dotted bilevel grids); fewer lines -> lower
V_SLACK = 1            # px: a line may drift this far sideways (skewed scans) and still count as one column
V_COVER = 0.8          # a column is on a line if runs cover this share of the block's rows; borders missed -> lower
V_PEAK = 0.3           # ...and its cover beats the cover 3 px beyond each side by this (a fill is not a line)
V_MAX_W = 12           # px: wider "lines" are fills or text columns
H_LEN, H_GAP = 100, 9  # horizontal runs (grid rows) >= H_LEN px; depth ticks counted as grid -> raise
H_TRACK = 0.006        # a column is ruled if horizontal runs cover this share of rows; sparse grids missed -> lower
H_LINES = 3            # ...and are at least this many separate lines per block (one depth line across a gap is not a
                       # grid: tracks merged across the depth column -> raise)
H_CLOSE = 15           # px: gaps in a ruled stretch up to this are bridged (vertical lines, text)
MIN_TRACK_W = 60       # px: narrower ruled stretches are not tracks (ticks, legends)
SNAP = 12              # px: a track end snaps to the nearest vertical line this close
DIV_RATIO = 1.3        # lines inside a track at least this x the track's median line weight are listed as dividers
DIV_SPACING_N = 4      # lines each side used to measure the grid spacing on either side of a divider
DIV_TOP = 1.15         # a divider is strong if it is the heaviest line in its track by this factor...
DIV_SPACING = 1.5      # ...or the grid spacing changes across it by this factor (see strong)
DIV_MIN_GAP = 20       # px: dividers closer than this to the track's own borders are dropped
MERGE_TOL = 6          # px: two blocks have the same layout if every border is this close


# ---------------------------------------------------------------------------------------------------------------------
# Loading and ink
# ---------------------------------------------------------------------------------------------------------------------
def to_rgb(img):
    """PIL image of any mode -> (h, W, 3) uint8 RGB laid on white paper. Convert one block at a time: a whole
    50,000-row scan as float RGBA is over 1 GB."""
    if img.mode == "RGB":
        return np.asarray(img)
    rgba = np.asarray(img.convert("RGBA"))
    if rgba[..., 3].min() == 255:
        return np.ascontiguousarray(rgba[..., :3])
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    return (rgba[..., :3] * a + 255.0 * (1 - a)).astype(np.uint8)


def load_rows(path, y0=None, y1=None):
    """(h, W, 3) uint8 RGB of rows y0..y1 of a scan (the whole scan if y0 is None)."""
    with Image.open(path) as img:
        if y0 is not None:
            img = img.crop((0, y0, img.width, y1))
        return to_rgb(img)


def darkness(rgb, k=PAPER_K, f=8):
    """Ink darkness 0-255 with the paper flattened: the darkest channel divided by a max-filtered paper estimate
    (stage 1's flatten on one channel at 1/8 size: about 10x faster, enough to find lines)."""
    lo = np.minimum(np.minimum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])   # 20x faster than rgb.min(axis=2)
    h, w = lo.shape
    small = cv2.resize(lo, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    kk = max(1, k // f)
    paper = cv2.dilate(small, np.ones((kk, kk), np.uint8))
    paper = cv2.blur(paper, (kk, kk))
    paper = cv2.resize(paper, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return (255 - np.clip(lo.astype(np.float32) / np.maximum(paper, 1) * 255, 0, 255)).astype(np.uint8)


def runs(ink, length, gap, horizontal):
    """Ink pixels on straight runs at least `length` long (dashes up to `gap` bridged first)."""
    m = ink.astype(np.uint8)
    if gap > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((1, gap) if horizontal else (gap, 1), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, length) if horizontal else (length, 1), np.uint8))
    return m.astype(bool) & ink


def ink_of(rgb):
    """(ink mask, darkness 0-255) of a block."""
    dark = darkness(rgb)
    return dark >= INK_THRESH, dark


# ---------------------------------------------------------------------------------------------------------------------
# One block
# ---------------------------------------------------------------------------------------------------------------------
def vertical_lines(ink, dark, m0=0, m1=None):
    """Full-height vertical lines of a block: list of dicts x (ink-weighted centre), w (px), cover, weight (black px
    per row: width x darkness). Rows m0..m1 of the arrays are the block; the rest is context."""
    m1 = ink.shape[0] if m1 is None else m1
    m = ink
    if V_SLACK:
        m = cv2.dilate(ink.astype(np.uint8), np.ones((1, 2 * V_SLACK + 1), np.uint8)).astype(bool)
    cov = runs(m, V_LEN, V_GAP, False)[m0:m1].mean(axis=0)
    W = len(cov)
    on = cov >= V_COVER
    ends = np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8), 0]))
    mass = (dark[m0:m1].astype(np.float32) * ink[m0:m1]).sum(axis=0) / (255.0 * (m1 - m0))
    out = []
    for a, b in zip(ends[::2], ends[1::2]):
        if b - a > V_MAX_W + 2 * V_SLACK:
            continue
        side = max(cov[a - 3] if a >= 3 else 0.0, cov[b + 2] if b + 2 < W else 0.0)
        top = float(cov[a:b].max())
        if top - side < V_PEAK:
            continue
        cm = mass[a:b]
        x = float((np.arange(a, b) * cm).sum() / cm.sum()) if cm.sum() > 0 else (a + b - 1) / 2
        out.append(dict(x=x, w=int(b - a - 2 * V_SLACK), cover=top, weight=float(cm.sum())))
    return out


def ruled_stretches(ink, m0=0, m1=None):
    """Column stretches [a, b) crossed by horizontal grid runs: the tracks before their ends are snapped."""
    m1 = ink.shape[0] if m1 is None else m1
    h = runs(ink, H_LEN, H_GAP, True)[m0:m1]
    hcov = h.mean(axis=0)
    nlines = h[0].astype(np.int32) + (h[1:] & ~h[:-1]).sum(axis=0)
    on = ((hcov >= H_TRACK) & (nlines >= H_LINES)).astype(np.uint8)[None]
    on = cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((1, H_CLOSE), np.uint8))[0]
    ends = np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8), 0]))
    return [(int(a), int(b)) for a, b in zip(ends[::2], ends[1::2]) if b - a >= MIN_TRACK_W], hcov


def dividers_of(lines, xl, xr):
    """Lines inside a track heavier than its grid: [[x, ratio, top, spacing], ...].
    ratio: weight / median weight of the track's lines. top: weight / weight of the heaviest other line inside the
    track (> 1 only for the single heaviest). spacing: grid spacing on the wider side / on the narrower side, from the
    DIV_SPACING_N lines each side (1 = same grid both sides; a log grid next to a linear one gives more)."""
    inside = [ln for ln in lines if xl + DIV_MIN_GAP < ln["x"] < xr - DIV_MIN_GAP]
    if not inside:
        return []
    allx = np.array([xl] + [ln["x"] for ln in inside] + [xr])
    med = float(np.median([ln["weight"] for ln in inside]))
    out = []
    for i, ln in enumerate(inside):
        if med <= 0 or ln["weight"] < DIV_RATIO * med:
            continue
        others = [o["weight"] for j, o in enumerate(inside) if j != i]
        top = ln["weight"] / max(others) if others else 9.0
        k = i + 1                                     # index in allx
        left = np.diff(allx[max(0, k - DIV_SPACING_N):k + 1])
        right = np.diff(allx[k:k + DIV_SPACING_N + 1])
        sl, sr = (float(np.median(left)), float(np.median(right))) if len(left) and len(right) else (1.0, 1.0)
        out.append([round(ln["x"], 1), round(ln["weight"] / med, 2), round(top, 2),
                    round(max(sl, sr) / max(1.0, min(sl, sr)), 2)])
    return out


def strong(div, top=None, spacing=None):
    """True for a divider [x, ratio, top, spacing] likely to split a track into sub-tracks. The thresholds were picked
    by agreement with the training zones, which are not ground truth: check them by eye."""
    top = DIV_TOP if top is None else top
    spacing = DIV_SPACING if spacing is None else spacing
    return div[2] >= top or div[3] >= spacing


def snap(x, lines):
    """The vertical line nearest x within SNAP px, else None."""
    best = min(lines, key=lambda ln: abs(ln["x"] - x), default=None)
    return best if best is not None and abs(best["x"] - x) <= SNAP else None


def block_layout(rgb, m0=0, m1=None):
    """Tracks of one block of rows: list of dicts xl, xr (float, scan columns), snapped (left, right),
    dividers (see dividers_of). rgb rows m0..m1 are the block; the rest is context."""
    ink, dark = ink_of(rgb)
    lines = vertical_lines(ink, dark, m0, m1)
    stretches, _ = ruled_stretches(ink, m0, m1)
    tracks = []
    for a, b in stretches:
        left, right = snap(a, lines), snap(b - 1, lines)
        xl = left["x"] if left else float(a)
        xr = right["x"] if right else float(b - 1)
        div = dividers_of(lines, xl, xr)
        tracks.append(dict(xl=xl, xr=xr, snapped=[left is not None, right is not None], dividers=div))
    return tracks


# ---------------------------------------------------------------------------------------------------------------------
# A whole scan
# ---------------------------------------------------------------------------------------------------------------------
def block_layouts(img):
    """[(y0, y1, tracks)] for every BLOCK rows of an open PIL image (decoded once, converted a block at a time)."""
    H, W = img.height, img.width
    out = []
    for y0 in range(0, H, BLOCK):
        y1 = min(H, y0 + BLOCK)
        if y1 - y0 < V_LEN and out:                  # a short last block keeps the layout above it
            out.append((y0, y1, out[-1][2]))
            continue
        a, b = max(0, y0 - MARGIN), min(H, y1 + MARGIN)
        rgb = to_rgb(img.crop((0, a, W, b)))
        out.append((y0, y1, block_layout(rgb, y0 - a, y1 - a)))
    return out


def same_layout(t1, t2, tol=MERGE_TOL):
    return len(t1) == len(t2) and all(abs(p["xl"] - q["xl"]) <= tol and abs(p["xr"] - q["xr"]) <= tol
                                      for p, q in zip(t1, t2))


def merge_blocks(blocks):
    """Consecutive blocks with the same layout as the band's first block -> one band. A lone block that differs from two neighbours which agree
    (a title or label across the tracks) takes their layout. Borders are the median over the band's blocks; a
    divider is kept if it is found in at least half of them (ratio: median)."""
    lay = [t for _, _, t in blocks]
    for i in range(1, len(lay) - 1):
        if not same_layout(lay[i], lay[i - 1]) and same_layout(lay[i - 1], lay[i + 1]):
            lay[i] = lay[i - 1]
    groups = []
    for (y0, y1, _), t in zip(blocks, lay):
        if groups and same_layout(groups[-1]["blocks"][0], t):   # the band's first block: a skewed scan drifts
                                                                  # slowly and would chain into one band
            groups[-1]["y1"] = y1
            groups[-1]["blocks"].append(t)
        else:
            groups.append(dict(y0=y0, y1=y1, blocks=[t]))
    bands = []
    for g in groups:
        n = len(g["blocks"])
        tracks, dividers = [], []
        for k in range(len(g["blocks"][0])):
            xl = float(np.median([t[k]["xl"] for t in g["blocks"]]))
            xr = float(np.median([t[k]["xr"] for t in g["blocks"]]))
            tracks.append([int(round(xl)), int(round(xr))])
            ds = sorted(d for t in g["blocks"] for d in t[k]["dividers"])
            cluster = []
            for d in ds + [None]:
                if d is not None and (not cluster or d[0] - cluster[-1][0] <= MERGE_TOL):
                    cluster.append(d)
                    continue
                if len(cluster) * 2 >= n:
                    dividers.append([int(round(np.median([c[0] for c in cluster])))]
                                    + [round(float(np.median([c[j] for c in cluster])), 2) for j in (1, 2, 3)])
                cluster = [d] if d is not None else []
        bands.append(dict(y0=g["y0"], y1=g["y1"], tracks=tracks, dividers=dividers))
    return bands


def find_tracks(path):
    """Track borders of a scan: a list of bands {"y0", "y1", "tracks": [[xl, xr], ...], "dividers": [[x, ratio, top,
    spacing], ...]} (see dividers_of).
    y1 is exclusive. Every row of the scan is in exactly one band."""
    with Image.open(path) as img:
        img.load()
        return merge_blocks(block_layouts(img))


def track_at(bands, y):
    """The band containing row y."""
    for b in bands:
        if b["y0"] <= y < b["y1"]:
            return b
    return bands[-1] if bands else None


def save(bands, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(bands, f, separators=(",", ":"))


def load(path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------------------------------------------------
# By eye: contact sheets (python -m rogii.tracks). Zones are not ground truth for borders, so this is how stage 2 is
# judged: borders drawn on the scan, raw and cleaned side by side.
# ---------------------------------------------------------------------------------------------------------------------
TRACK_COLOUR, STRONG_COLOUR, WEAK_COLOUR = (0, 190, 0), (255, 120, 0), (230, 200, 0)
BAND_COLOUR, ZONE_COLOUR = (0, 120, 255), (255, 0, 255)


def draw_panel(rgb, bands, y0, zone=None, scale=1.0):
    """PIL image of rgb (rows y0.. of a scan) with the borders of `bands` drawn on it, shrunk by `scale`.
    Track ends green, strong dividers orange, other listed dividers thin yellow, a blue tick at the left where a new
    band starts, zone edges moved 25 px in as magenta ticks at the top and bottom (only if zone is given)."""
    from PIL import ImageDraw
    im = Image.fromarray(rgb)
    d = ImageDraw.Draw(im)
    h = rgb.shape[0]
    lw = max(1, round(2.5 / scale))                  # about 2-3 px wide after shrinking
    for b in bands:
        a, z = max(b["y0"], y0) - y0, min(b["y1"], y0 + h) - y0
        if a >= z:
            continue
        for x, *cue in b["dividers"]:
            if strong([x] + cue):
                d.line([x, a, x, z], fill=STRONG_COLOUR, width=lw)
            else:
                d.line([x, a, x, z], fill=WEAK_COLOUR, width=max(1, lw // 2))
        for xl, xr in b["tracks"]:
            for x in (xl, xr):
                d.line([x, a, x, z], fill=TRACK_COLOUR, width=lw)
        if b["y0"] > y0:
            d.line([0, a, 12 * lw, a], fill=BAND_COLOUR, width=lw)
    for x0, za, x1, zb in zone or []:
        if zb < y0 or za > y0 + h:
            continue
        top, bot = max(za, y0) - y0, min(zb, y0 + h) - y0
        for x in (x0 + 25, x1 - 25):
            d.line([x, top, x, top + 15 * lw], fill=ZONE_COLOUR, width=lw)
            d.line([x, bot - 15 * lw, x, bot], fill=ZONE_COLOUR, width=lw)
    if scale != 1.0:
        im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
    return im


def cached_wells(images):
    """[(id, batch)] of every well with a cleaned scan in the cache `images` (scripts/clean_cache.py) and its raw
    scan on disk. batch is b01..b12 or test_images_01/02. Older flat caches (<images>/<id>.png) are matched to the
    raw folder that holds the well."""
    from rogii import paths
    raw_dirs = {}
    for name in [f"train_images_b{i:02d}" for i in range(1, 13)] + ["test_images_01", "test_images_02"]:
        try:
            raw_dirs[name] = paths.find(name)
        except FileNotFoundError:
            pass
    batch_of = {name: (name if name.startswith("test") else name.split("_")[-1]) for name in raw_dirs}
    out = set()
    for entry in sorted(os.listdir(images)):
        sub = os.path.join(images, entry)
        if os.path.isdir(sub) and entry in raw_dirs:
            out |= {(f[:-4], batch_of[entry]) for f in os.listdir(sub)
                    if f.endswith(".png") and not f.endswith(".tmp.png")
                    and os.path.exists(f"{raw_dirs[entry]}/{f[:-4]}.tif")}
        elif entry.endswith(".png") and not entry.endswith(".tmp.png"):
            wid = entry[:-4]
            for name, d in raw_dirs.items():
                if os.path.exists(f"{d}/{wid}.tif"):
                    out.add((wid, batch_of[name]))
                    break
    return sorted(out)


def scan_paths(wid, batch, images):
    """(raw scan, cleaned scan) paths of a well."""
    from rogii import paths
    raw = f"{paths.find(batch)}/{wid}.tif" if batch.startswith("test") else paths.image_path(wid, batch)
    return raw, paths.cleaned_path(images, wid, batch)


def _detect(job):
    """Worker: find_tracks on one scan; (bands, seconds)."""
    import time
    t = time.time()
    return find_tracks(job), time.time() - t


def contact_sheet(wells, images, out, seed=0, rows=1500, scale=0.5, zones=False, procs=4, json_dir=None):
    """One PNG: per well a label bar, then the raw scan and the cleaned scan side by side over the same rows, each
    with the borders found on it (find_tracks on the whole scan). The rows shown are chosen at random (seeded) between
    10 % and 90 % of the scan's height."""
    from multiprocessing import get_context

    from PIL import ImageDraw, ImageFont

    from rogii import paths
    font, small = ImageFont.load_default(size=22), ImageFont.load_default(size=18)
    jobs = [p for wid, batch in wells for p in scan_paths(wid, batch, images)]
    with get_context("spawn").Pool(max(1, min(procs, len(jobs)))) as pool:
        found = pool.map(_detect, jobs, chunksize=1)
    rng = np.random.default_rng(seed)
    sheets, gap = [], 12
    for i, (wid, batch) in enumerate(wells):
        (raw_path, clean_path), (raw_bands, raw_s), (cl_bands, cl_s) = scan_paths(wid, batch, images), *found[2 * i:2 * i + 2]
        with Image.open(raw_path) as img:
            H, mode = img.height, img.mode
        lo, hi = int(0.1 * H), max(int(0.1 * H) + 1, int(0.9 * H) - rows)
        y0 = int(rng.integers(lo, hi)) if H > rows else 0
        y1 = min(H, y0 + rows)
        zone = None
        if zones and not batch.startswith("test"):
            zone = json.loads(paths.read_curves(batch).set_index("id").loc[wid, "zone"])
        panels = []
        for path, bands, secs, name in ((raw_path, raw_bands, raw_s, "raw"), (clean_path, cl_bands, cl_s, "cleaned")):
            rgb = load_rows(path, y0, y1)
            panel = draw_panel(rgb, bands, y0, zone, scale)
            n_tracks = len(track_at(bands, (y0 + y1) // 2)["tracks"]) if bands else 0
            panels.append((panel, f"{name}: {len(bands)} bands, {n_tracks} tracks mid-crop, {secs:.0f} s"))
            if json_dir:
                save(bands, os.path.join(json_dir, name, f"{wid}.json"))
        w = sum(p.width for p, _ in panels) + gap
        h = max(p.height for p, _ in panels)
        top = 56
        row = Image.new("RGB", (w, h + top), (255, 255, 255))
        d = ImageDraw.Draw(row)
        d.text((4, 2), f"{wid}  {batch}  mode {mode}  rows {y0:,}-{y1:,} of {H:,}", fill=(0, 0, 0), font=font)
        x = 0
        for panel, label in panels:
            d.text((x + 4, 30), label, fill=(80, 80, 80), font=small)
            row.paste(panel, (x, top))
            x += panel.width + gap
        d.rectangle([panels[0][0].width, top, panels[0][0].width + gap - 1, top + h], fill=(200, 200, 200))
        sheets.append(row)
    legend = ("green = track ends   orange = strong dividers   thin yellow = other dividers   "
              "blue tick (left) = new band" + ("   magenta = zone edge moved 25 px in" if zones else ""))
    W = max(r.width for r in sheets)
    sheet = Image.new("RGB", (W, 70 + sum(r.height + 24 for r in sheets)), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    d.text((4, 6), f"seed {seed}   cleaned scans: {os.path.relpath(images, paths.ROOT)}", fill=(0, 0, 0), font=font)
    d.text((4, 36), legend, fill=(0, 0, 0), font=small)
    y = 70
    for r in sheets:
        sheet.paste(r, (0, y))
        y += r.height + 24
        d.line([0, y - 12, W, y - 12], fill=(160, 160, 160), width=2)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    sheet.save(out)
    return out


if __name__ == "__main__":
    import argparse

    from rogii import paths

    ap = argparse.ArgumentParser(
        description="Stage 2 by eye: random wells, raw and cleaned scans side by side with the borders found on each.",
        epilog="Run from src/. Examples:  python -m rogii.tracks --seed 3   |   python -m rogii.tracks --mode 1 --n 4   |"
               "   python -m rogii.tracks --ids f107033c fb5d9590 --zones")
    ap.add_argument("--seed", type=int, default=0, help="picks the wells and the rows shown; a new seed, a new sheet")
    ap.add_argument("--n", type=int, default=6, help="wells on the sheet")
    ap.add_argument("--images", default=os.path.join(paths.ROOT, "outputs", "clean_v2"),
                    help="cleaned-scan cache (scripts/clean_cache.py); wells are drawn from those in it")
    ap.add_argument("--mode", nargs="+", help="only scans of these PIL modes: 1 (bilevel), P (palette), L, RGB, RGBA")
    ap.add_argument("--ids", nargs="+", help="these wells instead of random ones (must be in --images)")
    ap.add_argument("--rows", type=int, default=1500, help="rows shown per well")
    ap.add_argument("--scale", type=float, default=0.5, help="shrink the panels by this (1 = scan pixels)")
    ap.add_argument("--zones", action="store_true", help="also draw the training zones (not ground truth)")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--json", action="store_true", help="also save the bands to <out>/raw|cleaned/<id>.json")
    ap.add_argument("--write", metavar="BATCH", help="no sheet: write <out>/<id>.json for --ids (default: every scan) "
                    "of BATCH (b12, test_images_01, ...), found on the raw scans or, with --cleaned, on --images")
    ap.add_argument("--cleaned", action="store_true", help="with --write: use the cleaned scans")
    ap.add_argument("--out", default=os.path.join(paths.ROOT, "outputs", "tracks"))
    args = ap.parse_args()

    if args.write:
        from multiprocessing import get_context
        folder = paths.find(args.write if args.write.startswith("test") else f"train_images_{args.write}")
        ids = args.ids or sorted(f[:-4] for f in os.listdir(folder) if f.endswith(".tif"))
        jobs = [scan_paths(w, args.write, args.images)[int(args.cleaned)] for w in ids]
        with get_context("spawn").Pool(args.procs) as pool:
            for w, (bands, secs) in zip(ids, pool.imap(_detect, jobs)):
                save(bands, os.path.join(args.out, f"{w}.json"))
                print(f"{w}: {len(bands)} bands, {secs:.0f} s", flush=True)
        raise SystemExit

    wells = cached_wells(args.images)
    if args.ids:                                     # a sheet of these wells
        known = dict(wells)
        missing = [w for w in args.ids if w not in known]
        if missing:
            ap.error(f"not in {args.images} (or raw scan missing): {' '.join(missing)}")
        wells = [(w, known[w]) for w in args.ids]
    else:
        if args.mode:
            def mode_of(w):
                with Image.open(scan_paths(*w, args.images)[0]) as img:
                    return img.mode
            wells = [w for w in wells if mode_of(w) in args.mode]
        if not wells:
            ap.error(f"no wells in {args.images} match")
        pick = np.random.default_rng(args.seed).choice(len(wells), size=min(args.n, len(wells)), replace=False)
        wells = [wells[i] for i in sorted(pick)]
    tag = "ids" if args.ids else f"seed{args.seed}" + (f"_{'-'.join(args.mode)}" if args.mode else "")
    out = os.path.join(args.out, f"contact_{tag}.png")
    print(f"{len(wells)} wells: {' '.join(w for w, _ in wells)}")
    contact_sheet(wells, args.images, out, seed=args.seed, rows=args.rows, scale=args.scale, zones=args.zones,
                  procs=args.procs, json_dir=args.out if args.json else None)
    print("saved", out)
