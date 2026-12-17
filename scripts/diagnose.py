"""Where does the score go? Per 1600-row window, match predicted and annotated curves exactly as tools/metric.py does
(same resampling, zone clipping, F, Hungarian, F >= 0.5), then classify every unpaired curve:

  annotated, unpaired:  undetected  - less than 1/3 of it lies within 4 px of ANY prediction (no piece could pair)
                        merged      - the prediction covering it best is paired with another annotated curve
                        fragmented  - covered, but no single piece covers >= 1/3 of it
                        impure      - one piece covers it, but F < 0.5 because the piece also runs along other ink
  predicted, unpaired:  on_label    - >= 50 % of it lies within 4 px of an annotated curve (duplicate / fragment piece)
                        horizontal  - off-label, flat (height <= 30 px): grid line, text, fill edge
                        vertical    - off-label, straight (x std < 3 px, height >= 100): track border / grid line
                        other       - off-label, anything else (unlabelled curve, text column, ...)

Also records per annotated curve (per window) features that might explain failures, and counterfactual scores.

  python scripts/diagnose.py outputs/<model>/submission_val.csv outputs/analysis/<prefix> [--probs outputs/probs_<model>]
"""
import argparse, json, os, sys
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, f"{ROOT}/tools"); sys.path.insert(0, f"{ROOT}/src")
sys.path.insert(0, ROOT)
import metric  # noqa: E402
from viewer.errors import CHUNK, classify_window, prepared, windows_of  # noqa: E402,F401  (shared with the viewer)
from rogii.io import load_prob, load_rgb, prob_file  # noqa: E402
from rogii.paths import image_path  # noqa: E402


def one_well(args):
    wid, gt_cell, pred_cell, zone_cell, probs_dir = args
    gt = metric._parse_curves(gt_cell, ValueError, wid)
    pred = metric._parse_curves(pred_cell, ValueError, wid)
    zone = metric._parse_zone(zone_cell)
    GA, PA = metric._Parts(gt), metric._Parts(pred)
    gaps_y = [np.array([a[:, 1].min() for a in c][1:]) for c in gt]          # y where each new part (after a null) starts
    image = load_rgb(image_path(wid, "b12"))
    prob = load_prob(prob_file(probs_dir, wid), mmap=True) if probs_dir else None
    H, W = image.shape[:2]
    grows, prows, wrows = [], [], []
    for ya, zc in windows_of(zone):
        G = prepared(GA, zc)
        if not G: continue
        P = prepared(PA, zc) if len(pred) else []
        Gc, Pc = [c for _, c in G], [c for _, c in P]
        nG, nP = len(Gc), len(Pc)
        cw = classify_window(Gc, Pc)
        prec, rec, pair_of_g = cw["prec"], cw["rec"], cw["pair_of_g"]
        allg = np.concatenate([g.pts for g in Gc])
        g_owner = np.repeat(np.arange(nG), [len(g.pts) for g in Gc])
        # ---- annotated curves
        for b, (gi, g) in enumerate(G):
            cat, f = cw["g_cat"][b], cw["F_g"][b]
            if cat == "paired":
                a = pair_of_g[b]; pp_, rr_ = prec[a, b], rec[a, b]
            else:
                pp_ = rr_ = 0.0
            # features
            others = g_owner != b
            if others.any():
                d, _ = cKDTree(allg[others]).query(g.pts, distance_upper_bound=8.0); close = float(np.isfinite(d).mean())
            else: close = 0.0
            dd = np.abs(np.diff(g.pts, axis=0)); side = float((dd[:, 0] > dd[:, 1]).mean()) if len(dd) else 0.0
            yy = np.clip(np.rint(g.pts[:, 1]).astype(int), 0, H - 1); xx = np.clip(np.rint(g.pts[:, 0]).astype(int), 0, W - 1)
            px = image[yy[::3], xx[::3]].astype(float); grey = px.mean(1); sat = px.max(1) - px.min(1)
            ink = float(np.median(np.maximum(255 - grey, sat)))
            pr = float(np.mean(prob[yy[::3], xx[::3]]) / 255) if prob is not None else np.nan
            pdet = float((prob[yy[::3], xx[::3]] >= 38).mean()) if prob is not None else np.nan
            gy = gaps_y[gi]; ngap = int(((gy >= ya) & (gy < ya + CHUNK)).sum())
            gxs = g.pts[:, 0]
            edge = float(np.min([np.minimum(np.abs(gxs - z[0]), np.abs(gxs - z[2])).mean() for z in zc]))
            seam = float((np.abs(((gxs + 512) % 1024) - 512) <= 4).mean())   # within 4 px of a vertical tile seam (x = 1024k)
            grows.append(dict(id=wid, ya=ya, g=gi, cat=cat, F=f, prec=pp_, rec=rr_, length=len(g.pts), close8=close,
                              sideways=side, ink=ink, prob_mean=pr, prob_det=pdet, gaps=ngap, zone_edge_dist=edge, seam=seam))
        # ---- predicted curves
        for a, (pi, p) in enumerate(P):
            cat = cw["p_cat"][a]
            prows.append(dict(id=wid, ya=ya, p=pi, cat=cat, length=len(p.pts), height=p.bbox[3] - p.bbox[1]))
        pairs, sumF = cw["pairs"], cw["sumF"]
        cats = pd.Series([r["cat"] for r in prows if r["ya"] == ya]).value_counts()
        spur = nP - pairs; missed = nG - pairs
        def S(sp): return sumF / (pairs + 0.5 * missed + 0.5 * sp) if pairs + missed + sp else 0.0
        wrows.append(dict(id=wid, ya=ya, nG=nG, nP=nP, pairs=pairs, missed=missed, spurious=spur, S=S(spur),
                          S_no_offlabel=S(cats.get("on_label", 0)), S_no_spurious=S(0),
                          S_no_onlabel=S(spur - cats.get("on_label", 0)),
                          S_perfectF=(pairs / (pairs + 0.5 * missed + 0.5 * spur)) if nG else 0.0))
    return grows, prows, wrows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("sub"); ap.add_argument("out"); ap.add_argument("--probs", default=None)
    ap.add_argument("--procs", type=int, default=3)
    a = ap.parse_args()
    sub = pd.read_csv(a.sub, dtype={"id": str}); sol = pd.read_csv(f"{ROOT}/data/raw/train_curves_b12.csv", dtype={"id": str})
    sol = sol.set_index("id").loc[sub.id]
    jobs = [(w, sol.loc[w, "curves"], c, sol.loc[w, "zone"], a.probs) for w, c in zip(sub.id, sub.curves)]
    with get_context("spawn").Pool(a.procs) as pool:
        res = pool.map(one_well, jobs, chunksize=1)
    g = pd.DataFrame([r for x in res for r in x[0]]); p = pd.DataFrame([r for x in res for r in x[1]]); w = pd.DataFrame([r for x in res for r in x[2]])
    g.to_csv(a.out + "_gt.csv", index=False); p.to_csv(a.out + "_pred.csv", index=False); w.to_csv(a.out + "_win.csv", index=False)
    well = w.groupby("id")[["S", "S_no_offlabel", "S_no_onlabel", "S_no_spurious", "S_perfectF"]].mean()
    print("score (check vs metric):", round(well.S.mean(), 4))
    print("counterfactual scores:", well.mean().round(4).to_dict())
    print("\nannotated curves per window by outcome (share):"); print(g.cat.value_counts(normalize=True).round(3).to_dict())
    print("predicted curves per window by outcome (share):"); print(p.cat.value_counts(normalize=True).round(3).to_dict())
    print("per-window means:", (g.groupby(["id", "ya"]).cat.value_counts().unstack(fill_value=0).mean()).round(2).to_dict(),
          (p.groupby(["id", "ya"]).cat.value_counts().unstack(fill_value=0).mean()).round(2).to_dict())


if __name__ == "__main__":
    main()
