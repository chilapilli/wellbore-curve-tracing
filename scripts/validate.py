"""Predict validation wells of b12, turn them into curves and score them with the competition metric.

  python scripts/validate.py --weights checkpoints/baseline_b01.pt --n 60
  python scripts/validate.py --probs outputs/probs_baseline --n 60    # reuse saved probability maps (tune post-processing)
  python scripts/validate.py --probs outputs/probs_baseline --name fixed --set MIN_TRACK=2400 MIN_TRACK_PER_ROW=0.25 JOIN_PX=10

  python scripts/validate.py --weights checkpoints/clean.pt --images outputs/clean_v2 --bp --extra configs/val_b12_rgba.txt
                                                     # cleaned scans, plus 24 bilevel/palette and 23 RGBA wells
  python scripts/validate.py --weights checkpoints/clean.pt --images outputs/clean_default --bp   # cleaned scans,
                                                     # plus the 24 bilevel/palette wells (scored separately too)

Writes outputs/<name>/submission_val.csv and per_well.csv (score, pairs, missed, spurious per well).
Probability maps are cached as uint8 .npy (or compressed .npz, key p) in --probs, so post-processing can be re-run without the network.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from rogii.io import dumps, load_prob, load_rgb, prob_file  # noqa: E402
from rogii.paths import cleaned_path, image_path, read_curves, val_ids  # noqa: E402
from rogii import postprocess as pp  # noqa: E402


def post(args):
    """CPU work for one well, in a worker: probability map -> JSON curves."""
    wid, prob_file, threshold, overrides = args
    for k, v in overrides.items():                       # post-processing settings (src/rogii/postprocess.py)
        setattr(pp, k, type(getattr(pp, k))(v))
    image = load_rgb(image_path(wid, "b12"))
    prob = load_prob(prob_file)
    t = time.time()
    curves = pp.curves_from_mask(prob >= int(threshold * 255), image)
    return wid, dumps(curves), time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", help="model checkpoint (omit to reuse cached probability maps)")
    ap.add_argument("--probs", default=None, help="folder of cached probability maps (default outputs/probs_<weights name>)")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--threshold", type=float, default=pp.THRESHOLD)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--name", default=None, help="output folder name")
    ap.add_argument("--images", default=None, help="cleaned-scan cache fed to the network (clean_cache.py --out)")
    ap.add_argument("--bp", action="store_true", help="add the 24 wells of configs/val_b12_bilevel_palette.txt")
    ap.add_argument("--extra", nargs="*", default=[], help="more well lists (one b12 id per line), each scored as its own "
                                                          "set too, e.g. configs/val_b12_rgba.txt")
    ap.add_argument("--set", nargs="*", default=[], help="post-processing settings, e.g. MIN_TRACK=2400 JOIN_PX=10")
    a = ap.parse_args()
    overrides = dict(s.split("=", 1) for s in a.set)
    bad = [k for k in overrides if not hasattr(pp, k) or not k.isupper()]
    if bad:
        sys.exit(f"unknown post-processing settings {bad}")

    tag = os.path.splitext(os.path.basename(a.weights))[0] if a.weights else os.path.basename(a.probs.rstrip("/"))
    probs = a.probs or os.path.join("outputs", f"probs_{tag}")
    out_dir = os.path.join("outputs", a.name or tag)
    os.makedirs(probs, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    ids = val_ids(a.n)
    lists = ([os.path.join(HERE, "..", "configs", "val_b12_bilevel_palette.txt")] if a.bp else []) + a.extra
    named = {}                                           # set name -> its wells
    for path in lists:
        name = {"val_b12_bilevel_palette": "bilevel_palette24"}.get(os.path.basename(path)[:-4], os.path.basename(path)[:-4])
        named[name] = [s.strip() for s in open(path) if s.strip() and not s.startswith("#")]
        ids = ids + [i for i in named[name] if i not in ids]
    extra = [i for w in named.values() for i in w]

    # 1. network -> probability maps (GPU, main process), skipped for maps already on disk
    todo = [i for i in ids if prob_file(probs, i) is None]
    if todo:
        if not a.weights:
            sys.exit(f"{len(todo)} probability maps missing in {probs} and no --weights given")
        import torch
        from rogii.infer import predict
        from rogii.model import UNet, device
        dev = device()
        net = UNet().to(dev)
        net.load_state_dict(torch.load(a.weights, map_location=dev))
        net.eval()                                       # BatchNorm must use running statistics
        t0 = time.time()
        for k, wid in enumerate(todo, 1):
            src = cleaned_path(a.images, wid, "b12") if a.images else image_path(wid, "b12")
            np.save(f"{probs}/{wid}.npy", predict(net, load_rgb(src), dev))
            if k % 10 == 0 or k == len(todo):
                print(f"  predicted {k}/{len(todo)}  {time.time() - t0:.0f} s", flush=True)

    # 2. probability -> curves (CPU workers)
    t0 = time.time()
    with get_context("spawn").Pool(a.procs) as pool:
        res = pool.map(post, [(i, prob_file(probs, i), a.threshold, overrides) for i in ids], chunksize=1)
    rows = {wid: js for wid, js, _ in res}
    print(f"post-processing: {time.time() - t0:.0f} s (slowest well {max(r[2] for r in res):.0f} s)", flush=True)
    sub = pd.DataFrame({"id": ids, "curves": [rows[i] for i in ids]})
    sub.to_csv(f"{out_dir}/submission_val.csv", index=False)

    # 3. score with the competition metric
    import metric
    sol = read_curves("b12")
    sol = sol[sol["id"].isin(ids)].reset_index(drop=True)
    sol["Usage"] = "Public"
    t0 = time.time()
    per = metric.score_per_well(sol, sub, "id", details=True)
    df = pd.DataFrame([(k, *v) if v is not None else (k, None, None, None, None) for k, v in per.items()],
                      columns=["id", "score", "pairs", "missed", "spurious"])
    df["n_pred"] = df["id"].map(lambda i: len(json.loads(rows[i])))
    df.to_csv(f"{out_dir}/per_well.csv", index=False)
    s = df["score"].dropna()
    print(f"scored in {time.time() - t0:.0f} s")
    print(f"VALIDATION Curve-PQ ({len(s)} scored wells of {len(ids)}): {s.mean():.4f}")
    sets = {}
    if extra:
        main_ids = set(ids) - set(extra)
        for name, sel in [("val60", df.id.isin(main_ids))] + [(n, df.id.isin(w)) for n, w in named.items()]:
            sets[name] = float(df.loc[sel, "score"].dropna().mean())
            print(f"  {name}: {sets[name]:.4f}")
    print(f"  per-window means: pairs {df.pairs.mean():.2f}  missed {df.missed.mean():.2f}  spurious {df.spurious.mean():.2f}")
    json.dump(dict(score=float(s.mean()), n_scored=int(len(s)), threshold=a.threshold, weights=a.weights,
                   images=a.images, settings=overrides, **sets),
              open(f"{out_dir}/score.json", "w"), indent=1)


if __name__ == "__main__":
    main()
