"""Re-run the baseline post-processing (src/rogii/postprocess.py, unchanged) on cached b12 probability maps (default: the 60
val wells of outputs/probs_baseline_b01_132w; env PROBS=<dir> to change) with overridden constants; score with tools/metric.py.
Results: outputs/analysis/<NAME>/ and one line appended to outputs/analysis/results.txt.
--source: probs (threshold the cached map), gtmask (the true mask: oracle), gtpoly (the true mask redrawn from the
polylines, 3 px, so overlapped curves are not hidden), and *_colour variants (split by ink colour).

  python scripts/pp_sweep.py NAME [--source probs|gtmask] [--threshold 0.15] [--set GAP_MAX=0 ...] [--procs 5]
"""
import argparse, json, os, sys, time
from multiprocessing import get_context

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, f"{ROOT}/src"); sys.path.insert(0, f"{ROOT}/tools"); sys.path.insert(0, ROOT)
from rogii.io import dumps, load_mask, load_prob, load_rgb, prob_file  # noqa: E402
from rogii.paths import image_path, mask_path, read_curves, val_ids  # noqa: E402
from rogii import postprocess as pp  # noqa: E402

PROBS = os.environ.get("PROBS", f"{ROOT}/outputs/probs_baseline_b01_132w")
_LABELS = {}


def gt_poly_mask(curves_json, H, W, width=3):
    """(H, W) bool: every labelled curve drawn as a `width` px line, never across a `null`."""
    from pipeline.unet.targets import draw_lines
    pieces = []
    for c in json.loads(curves_json):
        run = []
        for p in c + [None]:
            if p is None:
                if run:
                    pieces.append(np.asarray(run, np.float32))
                run = []
            else:
                run.append(p)
    return draw_lines(pieces, 0, 0, H, W, width).astype(bool)


def labels_of(wid):
    if not _LABELS:
        _LABELS.update(read_curves("b12").set_index("id")["curves"].to_dict())
    return _LABELS[wid]


def work(args):
    wid, source, thr, overrides = args
    for k, v in overrides.items():
        setattr(pp, k, v)
    image = load_rgb(image_path(wid, "b12"))
    if source.startswith("gtmask"):
        mask = load_mask(mask_path(wid, "b12"))
    elif source.startswith("gtpoly"):
        mask = gt_poly_mask(labels_of(wid), *image.shape[:2])
    else:
        mask = load_prob(prob_file(PROBS, wid)) >= int(thr * 255)
    t = time.time()
    if not source.endswith("_colour"):
        return wid, dumps(pp.curves_from_mask(mask, image)), time.time() - t
    # split the curve pixels by ink colour: achromatic (black/grey) + 6 hue bins; drop near-white background pixels
    ys, xs = np.nonzero(mask)
    px = image[ys, xs].astype(np.int16)
    mx, mn = px.max(1), px.min(1); sat = mx - mn
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    hue = np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)) % 360
    grp = np.where(sat < 50, 1, 2 + (((hue + 30) % 360) // 60).astype(int))          # 1 = achromatic, 2..7 = hue bins
    grp[(sat < 50) & (mn > 200)] = 0                                                    # background inside the mask
    lab = np.zeros(mask.shape, np.uint8); lab[ys, xs] = grp
    del mask, px
    curves = []
    for k in range(1, 8):
        if (grp == k).sum() >= pp.MIN_LINK:
            curves += pp.curves_from_mask(lab == k, image)
    curves.sort(key=lambda c: -len(c))
    return wid, dumps(curves[:300]), time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--source", default="probs")
    ap.add_argument("--threshold", type=float, default=0.15)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--procs", type=int, default=5)
    ap.add_argument("--ids", default=None, help="file with one id per line (default: the 60 baseline val ids)")
    a = ap.parse_args()
    overrides = {k: float(v) for k, v in (s.split("=") for s in a.set)}
    ids = [l.strip() for l in open(a.ids) if l.strip() and not l.startswith("#")] if a.ids else val_ids(60)
    out = f"{ROOT}/outputs/analysis/{a.name}"; os.makedirs(out, exist_ok=True)
    t0 = time.time()
    with get_context("spawn").Pool(a.procs) as pool:
        res = pool.map(work, [(i, a.source, a.threshold, overrides) for i in ids], chunksize=1)
    rows = {w: js for w, js, _ in res}
    sub = pd.DataFrame({"id": ids, "curves": [rows[i] for i in ids]})
    sub.to_csv(f"{out}/submission_val.csv", index=False)
    import metric
    sol = read_curves("b12"); sol = sol[sol.id.isin(ids)].reset_index(drop=True); sol["Usage"] = "Public"
    per = metric.score_per_well(sol, sub, "id", details=True)
    df = pd.DataFrame([(k, *v) if v is not None else (k, None, None, None, None) for k, v in per.items()],
                      columns=["id", "score", "pairs", "missed", "spurious"])
    df["n_pred"] = df.id.map(lambda i: len(json.loads(rows[i])))
    df.to_csv(f"{out}/per_well.csv", index=False)
    s = df.score.dropna()
    msg = (f"{a.name}: score {s.mean():.4f} | pairs {df.pairs.mean():.2f} missed {df.missed.mean():.2f} "
           f"spurious {df.spurious.mean():.2f} | curves/well {df.n_pred.mean():.0f} | {time.time() - t0:.0f} s "
           f"| source={a.source} thr={a.threshold} {overrides}")
    print(msg, flush=True)
    open(f"{ROOT}/outputs/analysis/results.txt", "a").write(msg + "\n")


if __name__ == "__main__":
    main()
