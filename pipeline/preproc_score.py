"""How good is the preprocessing? A number, from the labels, no model needed.

    python pipeline/preproc_score.py              score the settings in preprocessing.py
    python pipeline/preproc_score.py --search 40  try 40 random settings, print the best

The idea
--------
After cleaning, a curve pixel should be dark and everything else (grid, fills,
photos, text, paper) white. So, inside the labelled zone of each well:

* positives = pixels on a labelled curve (within NEAR_PX of its polyline)
* negatives = pixels farther than FAR_PX from every labelled curve
* each pixel's score = its ink amount, 255 - darkest channel (0 = white)

The separation score is the average precision (AP) of "ink amount" at telling
positives from negatives: 1.0 = every curve pixel is darker than every other
pixel; low = grid, fills or paper are as dark as the curves, or curves were
erased. It is computed for the raw scan too, so you see the gain.

Two plain-language numbers are printed with it:
* kept   = share of curve pixels that were ink in the raw scan and still are
           (below 1 = the cleaning erased parts of curves: bad, makes gaps)
* white  = share of non-curve pixels that are (near) white after cleaning
* dark   = how dark curve pixels are after cleaning vs before (mean ink amount,
           cleaned / raw): above 1 = curves stronger, below 1 = curves fainter

Wells are averaged per scan mode, then weighted by the TEST set's mode mix
(57 % RGB, 5 % RGBA, 19 % bilevel, 18 % palette), so bilevel and palette count
as much as they will on the leaderboard.

Limits: some real curves inside the zone are not labelled and count as
negatives; dashed curves have gaps that count as positives (same for raw and
cleaned, so the comparison is fair). The proxy is not the competition score:
confirm a winner by training on cleaned scans and running scripts/pp_sweep.py.
"""
import argparse
import csv
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preprocessing as pp  # noqa: E402

csv.field_size_limit(sys.maxsize)

# ===========================================================================
# PARAMETERS
# ===========================================================================
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(ROOT, "outputs", "preprocessing")
LABEL_CACHE = os.path.join(OUT_DIR, "labels_cache.json")   # filled on the first run (slow: reads the big CSVs)

N_WINDOWS = 3        # windows per well, spread evenly over the zone
WIN_H = 512          # rows per window
NEAR_PX = 1          # curve pixels: within this many px of a labelled polyline
FAR_PX = 6           # non-curve pixels: farther than this from every labelled polyline
INK_T = 40           # "is ink" for the kept / white numbers (same scale as INK_THRESH)
TEST_MIX = {"RGB": 0.57, "RGBA": 0.05, "1": 0.19, "P": 0.18, "L": 0.01}   # test-set scan modes

# Wells to tune on: training batches b01-b03, sampled per scan mode, plus the
# odd ones from the comparison image. (batch, id)
TUNE_WELLS = [
    ("b03", "3a931bc4"), ("b03", "2ce72c58"), ("b02", "1d0a35be"), ("b01", "0a6af346"),
    ("b02", "1c3719a0"), ("b02", "29ff8f17"), ("b02", "22befc8c"), ("b01", "0259872e"),
    ("b01", "0a2ef06b"), ("b01", "106ff377"), ("b03", "35f3385b"), ("b02", "191674b2"),
    ("b02", "2478695f"),                                                       # RGB
    ("b03", "40d6ab03"), ("b03", "370202bd"),                                  # RGBA
    ("b01", "065e5d4c"), ("b01", "10e9dc9c"), ("b01", "13212d9e"), ("b03", "3e8aec9d"),
    ("b01", "089ad3c7"), ("b01", "0642457d"),                                  # palette
    ("b02", "231aa07b"), ("b03", "31f2b765"), ("b01", "117a6478"), ("b02", "1b9f0ece"),
    ("b03", "31812e58"),                                                       # bilevel
    ("b03", "431d1ee5"),                                                       # grey
]
# Wells to check the winner on (never tuned on): b12 palette + bilevel validation wells
# and a few b12 RGB wells.
CHECK_WELLS = [("b12", i) for i in (
    "f7b7a1c6", "f77f6fa6", "fd79d679", "f8987ec5", "fc6b883e", "f27898ec",
    "f878882d", "ff8cf893", "fa9f6fd6", "f7466361", "f709e407", "fb4dcedd",
    "f7056751", "f8e9202e", "fce59a97", "fc0579f5", "fc041068", "f5f09b2c")]   # last 6: RGB, val sample

# Random search: each trial picks one value per name from these lists.
SEARCH_SPACE = {
    "FLATTEN_K": [15, 31, 61, 151, 300],
    "INK_THRESH": [25, 35, 45, 60],
    "REMOVE_FILLS": [True, False],
    "FILL_MIN_WIDTH": [17, 25, 35, 51],
    "REMOVE_OFFGRID": [True, False],
    "OFFGRID_REACH": [50, 100, 150],
    "OFFGRID_JOIN": [5, 9, 17],
    "INK_NOISE_K": [0.0, 0.5, 1.0, 1.5],
    "INK_HYST": [0, 10, 20, 30],
    "FILL_INK": [60, 80, 110],
    "FLATTEN_PRE_BLUR": [0, 2, 4],
    "GRID_OPACITY_SAME": [0.15, 0.5, 0.8],
    "GRID_H_LEN": [100, 150, 250],
    "GRID_V_LEN": [120, 200, 400],
    "GRID_COLOUR_TOL": [30, 45, 70],
    "GRID_OPACITY": [0.0, 0.15, 0.4],
    "GRID_PROTECT_PX": [2, 4, 7],
    "LINE_GAIN": [1.0, 1.5, 2.5],
    "DO_CONTRAST": [True, False],
    "CLAHE_CLIP": [1.0, 2.0, 3.0],
}


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------
def _csv_path(batch):
    return os.path.join(pp.DATA_DIR, f"train_curves_{batch}.csv")


def load_labels(wells):
    """{id: {"curves": [...], "zone": [...]}} for the wells, cached in LABEL_CACHE."""
    cache = {}
    if os.path.exists(LABEL_CACHE):
        with open(LABEL_CACHE) as f:
            cache = json.load(f)
    missing = {}
    for b, i in wells:
        if i not in cache:
            missing.setdefault(b, set()).add(i)
    for b, ids in missing.items():
        print(f"reading labels of {len(ids)} wells from {os.path.basename(_csv_path(b))} (once) ...")
        with open(_csv_path(b), newline="") as f:
            for row in csv.DictReader(f):
                if row["id"] in ids:
                    cache[row["id"]] = {"curves": json.loads(row["curves"]), "zone": json.loads(row["zone"])}
                    ids.discard(row["id"])
                    if not ids:
                        break
    if missing:
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(LABEL_CACHE, "w") as f:
            json.dump(cache, f)
    return cache


def _path(well):
    b, i = well
    return os.path.join(pp.DATA_DIR, f"train_images_{b}", f"{i}.tif")


def _mode(well):
    with Image.open(_path(well)) as im:
        return im.mode


# ---------------------------------------------------------------------------
# Windows: raw pixels + where the curves are
# ---------------------------------------------------------------------------
def _pieces(curve):
    piece = []
    for p in curve:
        if p is None:
            if len(piece) > 1:
                yield np.asarray(piece, float)
            piece = []
        else:
            piece.append(p)
    if len(piece) > 1:
        yield np.asarray(piece, float)


def _draw(curves, y0, h, w, half):
    """Curves drawn (half-width `half` px) into an (h, w) mask of window rows y0..y0+h."""
    m = np.zeros((h, w), np.uint8)
    for c in curves:
        for pts in _pieces(c):
            keep = (pts[:, 1] >= y0 - 50) & (pts[:, 1] <= y0 + h + 50)
            if not keep.any():
                continue
            idx = np.flatnonzero(keep)
            for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                a, b = max(run[0] - 1, 0), min(run[-1] + 2, len(pts))
                q = pts[a:b] - [0, y0]
                q = np.round(q * 16).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(m, [q], False, 1, thickness=2 * half + 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)


def make_windows(well, label, margin, seed=0):
    """Raw rows (with `margin` rows padding) and curve / non-curve masks for N_WINDOWS windows."""
    path = _path(well)
    with Image.open(path) as im:
        W, H = im.size
    zone = np.asarray(label["zone"], float)
    zy0, zy1 = max(0, int(zone[:, 1].min())), min(H, int(zone[:, 3].max()))
    out = []
    for k in range(N_WINDOWS):
        c = zy0 + (k + 0.5) / N_WINDOWS * (zy1 - zy0)
        y0 = int(min(max(c - WIN_H / 2, 0), max(H - WIN_H, 0)))
        y1 = min(H, y0 + WIN_H)
        a, b = max(0, y0 - margin), min(H, y1 + margin)
        raw = pp.load_rgb(path, rows=(a, b))
        zmask = np.zeros((y1 - y0, W), bool)
        for x0, zy_0, x1, zy_1 in zone:
            r0, r1 = int(max(zy_0, y0)) - y0, int(min(zy_1, y1)) - y0
            if r1 > r0:
                zmask[r0:r1, int(max(x0, 0)):int(min(x1, W))] = True
        pos = _draw(label["curves"], y0, y1 - y0, W, NEAR_PX) & zmask
        near = _draw(label["curves"], y0, y1 - y0, W, FAR_PX)
        neg = zmask & ~near
        if pos.sum() < 50:
            continue
        out.append(dict(raw=raw, cut=(y0 - a, y1 - a), pos=pos, neg=neg))
    return out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def average_precision(hist_pos, hist_neg):
    """AP of a 0-255 score, from per-value counts (ties handled exactly)."""
    tp = np.cumsum(hist_pos[::-1]).astype(float)
    fp = np.cumsum(hist_neg[::-1]).astype(float)
    P = tp[-1]
    if P == 0:
        return float("nan")
    prec = tp / np.maximum(tp + fp, 1)
    recall_step = hist_pos[::-1] / P
    return float(np.sum(recall_step * prec))


def score_wells(windows_by_well, modes, clean=True, margin_needed=0):
    """Per-well dict(ap, kept, white) for the current pp settings (or raw)."""
    res = {}
    for well, wins in windows_by_well.items():
        hp = np.zeros(256)
        hn = np.zeros(256)
        kept_n = kept_d = white_n = white_d = 0
        dark_c = dark_r = 0.0
        for wd in wins:
            a, b = wd["cut"]
            raw = wd["raw"][a:b]
            if clean:
                pad = min(margin_needed, a)               # use only the margin needed
                img = pp.clean(wd["raw"][a - pad:b + min(margin_needed, len(wd["raw"]) - b)])[pad:pad + (b - a)]
            else:
                img = raw
            ink = pp.ink_amount(img)
            ink_raw = pp.ink_amount(raw)
            hp += np.bincount(ink[wd["pos"]], minlength=256)
            hn += np.bincount(ink[wd["neg"]], minlength=256)
            was = wd["pos"] & (ink_raw >= INK_T)
            kept_d += was.sum()
            kept_n += (was & (ink >= INK_T)).sum()
            dark_c += ink[was].sum(dtype=np.float64)
            dark_r += ink_raw[was].sum(dtype=np.float64)
            white_d += wd["neg"].sum()
            white_n += (wd["neg"] & (ink < INK_T)).sum()
        res[well] = dict(mode=modes[well], ap=average_precision(hp, hn),
                         kept=kept_n / max(kept_d, 1), white=white_n / max(white_d, 1),
                         dark=dark_c / max(dark_r, 1))
    return res


def summarise(res):
    """Mean per mode, then weighted by the test mix (modes missing from the set are skipped)."""
    df = pd.DataFrame(res).T
    per_mode = df.groupby("mode")[["ap", "kept", "white", "dark"]].mean()
    w = pd.Series({m: TEST_MIX.get(m, 0) for m in per_mode.index})
    w = w / w.sum()
    total = (per_mode.mul(w, axis=0)).sum()
    return per_mode, total


def print_report(name, res_raw, res_clean):
    pm_r, t_r = summarise(res_raw)
    pm_c, t_c = summarise(res_clean)
    print(f"\n== {name}: {len(res_clean)} wells ==")
    print(f"{'mode':6s} {'wells':>5s}  {'AP raw':>7s} {'AP clean':>8s}  {'kept':>5s}  {'dark':>5s}  {'white raw':>9s} {'white clean':>11s}")
    counts = pd.DataFrame(res_clean).T["mode"].value_counts()
    for m in pm_c.index:
        print(f"{m:6s} {counts[m]:5d}  {pm_r.loc[m, 'ap']:7.3f} {pm_c.loc[m, 'ap']:8.3f}  "
              f"{pm_c.loc[m, 'kept']:5.2f}  {pm_c.loc[m, 'dark']:5.2f}  {pm_r.loc[m, 'white']:9.2f} {pm_c.loc[m, 'white']:11.2f}")
    print(f"{'TEST-MIX':6s} {'':5s}  {t_r['ap']:7.3f} {t_c['ap']:8.3f}  {t_c['kept']:5.2f}  {t_c['dark']:5.2f}  "
          f"{t_r['white']:9.2f} {t_c['white']:11.2f}")
    return t_c


def prepare(wells, margin):
    labels = load_labels(wells)
    modes, windows = {}, {}
    t = time.time()
    for w in wells:
        if w[1] not in labels:
            print("  no labels for", w)
            continue
        wins = make_windows(w, labels[w[1]], margin)
        if wins:
            windows[w] = wins
            modes[w] = _mode(w)
    print(f"  {len(windows)} wells, {sum(len(v) for v in windows.values())} windows ready ({time.time() - t:.0f} s)")
    return windows, modes


def _set(params):
    for k, v in params.items():
        setattr(pp, k, v)


def _current(names):
    return {k: getattr(pp, k) for k in names}


def max_margin():
    """Largest margin any setting in SEARCH_SPACE can need (raw windows are cut to it)."""
    keep = _current(SEARCH_SPACE)
    _set({k: max(v) if not isinstance(v[0], bool) else True for k, v in SEARCH_SPACE.items()})
    pp.DO_FLATTEN = pp.DO_ISOLATE = True
    m = pp.needed_margin()
    _set(keep)
    return max(m, pp.needed_margin())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", type=int, default=0, help="number of random settings to try")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    margin = max_margin() if args.search else pp.needed_margin()
    print("tuning wells:")
    tune_w, tune_m = prepare(TUNE_WELLS, margin)
    raw_tune = score_wells(tune_w, tune_m, clean=False)

    if not args.search:
        t = time.time()
        res = score_wells(tune_w, tune_m, margin_needed=pp.needed_margin())
        print(f"  scored in {time.time() - t:.0f} s")
        print_report("TUNE (b01-b03)", raw_tune, res)
        print("\ncheck wells:")
        chk_w, chk_m = prepare(CHECK_WELLS, margin)
        raw_chk = score_wells(chk_w, chk_m, clean=False)
        res_chk = score_wells(chk_w, chk_m, margin_needed=pp.needed_margin())
        print_report("CHECK (b12, not tuned on)", raw_chk, res_chk)
        raw_all, res_all = {**raw_tune, **raw_chk}, {**res, **res_chk}
        worst = sorted(res_all.items(), key=lambda kv: kv[1]["ap"] - raw_all[kv[0]]["ap"])[:5]
        print("\nwells where cleaning helps least (AP clean - raw), add them to TEST_SCANS to look:")
        for w, r in worst:
            print(f"  {w[0]} {w[1]}  mode {r['mode']:4s}  AP {raw_all[w]['ap']:.3f} -> {r['ap']:.3f}  "
                  f"kept {r['kept']:.2f}  dark {r['dark']:.2f}")
        faint = sorted(res_all.items(), key=lambda kv: kv[1]["dark"])[:5]
        print("\nwells whose curves got faintest (dark < 1 = fainter than raw):")
        for w, r in faint:
            print(f"  {w[0]} {w[1]}  mode {r['mode']:4s}  dark {r['dark']:.2f}  kept {r['kept']:.2f}  "
                  f"AP {raw_all[w]['ap']:.3f} -> {r['ap']:.3f}")
        return

    rng = random.Random(args.seed)
    base = _current(SEARCH_SPACE)
    log_path = os.path.join(OUT_DIR, "search.csv")
    rows = []
    trials = [base] + [{k: rng.choice(v) for k, v in SEARCH_SPACE.items()} for _ in range(args.search)]
    for n, params in enumerate(trials):
        _set(params)
        t = time.time()
        res = score_wells(tune_w, tune_m, margin_needed=pp.needed_margin())
        _, tot = summarise(res)
        rows.append(dict(trial=n, ap=tot["ap"], kept=tot["kept"], white=tot["white"], **params))
        print(f"trial {n:3d}{' (current)' if n == 0 else ''}: AP {tot['ap']:.3f}  kept {tot['kept']:.2f}  "
              f"white {tot['white']:.2f}  ({time.time() - t:.0f} s)")
        pd.DataFrame(rows).sort_values("ap", ascending=False).to_csv(log_path, index=False)
    df = pd.DataFrame(rows).sort_values("ap", ascending=False)
    print(f"\nall trials: {log_path}\ntop 5:")
    print(df.head(5).to_string(index=False))
    best = {k: df.iloc[0][k] for k in SEARCH_SPACE}
    best = {k: (bool(v) if isinstance(SEARCH_SPACE[k][0], bool) else type(SEARCH_SPACE[k][0])(v))
            for k, v in best.items()}
    _set(best)
    print("\ncheck wells (b12, not tuned on), best settings:")
    chk_w, chk_m = prepare(CHECK_WELLS, margin)
    print_report("CHECK best", score_wells(chk_w, chk_m, clean=False),
                 score_wells(chk_w, chk_m, margin_needed=pp.needed_margin()))
    _set(base)
    print_report("CHECK current", score_wells(chk_w, chk_m, clean=False),
                 score_wells(chk_w, chk_m, margin_needed=pp.needed_margin()))
    print("\nPaste into the PARAMETERS block of preprocessing.py if CHECK best beats CHECK current:")
    for k, v in best.items():
        print(f"{k} = {v!r}")


if __name__ == "__main__":
    main()
