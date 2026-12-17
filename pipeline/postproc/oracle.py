"""Counterfactual rescoring of the stage-4 reference: where are the points?

Per 1,600-row window, every curve gets diagnose.py's outcome (viewer.errors.classify_window, the metric's matching).
Then S is recomputed as if every curve of one class were fixed:
  labelled classes (undetected = missed, merged, fragmented, impure): paired at the median pair F of the reference;
  predicted classes (on_label = duplicate / fragment piece, horizontal, vertical, other): removed;
  weak: every pair at F = 1.

  .venv/bin/python -m pipeline.postproc.oracle            # writes outputs/analysis/oracle/counterfactual.{csv,md}
"""
import os
from multiprocessing import get_context

import numpy as np
import pandas as pd

from pipeline.postproc import common as C

OUT = f"{C.ROOT}/outputs/analysis/oracle"
G_CATS = ["undetected", "merged", "fragmented", "impure"]
P_CATS = ["on_label", "horizontal", "vertical", "other"]


def one_well(wid):
    from viewer.errors import classify_window
    sc = C.scorer(wid)
    parts = C.to_parts(C.reference()[wid])
    PA = C.metric._Parts(parts) if parts else None
    rows, fs = [], []
    for ya, zc, G in sc.windows:
        P = PA.window(zc) if PA is not None else []
        cw = classify_window(G, P)
        r = dict(id=wid, ya=float(ya), nG=len(G), nP=len(P), pairs=cw["pairs"], sumF=cw["sumF"])
        for c in G_CATS:
            r["g_" + c] = cw["g_cat"].count(c)
        for c in P_CATS:
            r["p_" + c] = cw["p_cat"].count(c)
        rows.append(r)
        fs += [f for f, c in zip(cw["F_g"], cw["g_cat"]) if c == "paired"]
    return rows, fs


def main():
    os.makedirs(OUT, exist_ok=True)
    ids = C.sets()["all84"]
    with get_context("fork").Pool(2) as pool:
        res = pool.map(one_well, ids, chunksize=1)
    win = pd.DataFrame([r for x in res for r in x[0]])
    allF = np.array([f for x in res for f in x[1]])
    medF = float(np.median(allF))
    win.to_csv(f"{OUT}/windows.csv", index=False)
    win["missed"] = win.nG - win.pairs
    win["spur"] = win.nP - win.pairs

    def S(sumF, pairs, missed, spur):
        den = pairs + 0.5 * missed + 0.5 * spur
        return np.where(den > 0, sumF / np.where(den > 0, den, 1), 0.0)

    base = dict(sumF=win.sumF, pairs=win.pairs, missed=win.missed, spur=win.spur)

    def fix(g=(), p=(), perfect=False):
        k = sum(win["g_" + c] for c in g) if g else 0
        s = sum(win["p_" + c] for c in p) if p else 0
        sumF = (win.pairs if perfect else win.sumF) + k * (1.0 if perfect else medF)
        return S(sumF, win.pairs + k, win.missed - k, win.spur - s)

    cases = {
        "reference": S(**base),
        "missed (undetected) -> paired": fix(g=["undetected"]),
        "merged -> paired": fix(g=["merged"]),
        "fragmented -> paired": fix(g=["fragmented"]),
        "impure -> paired": fix(g=["impure"]),
        "all unpaired labels -> paired": fix(g=G_CATS),
        "spurious on_label (dup/fragment piece) removed": fix(p=["on_label"]),
        "spurious horizontal removed": fix(p=["horizontal"]),
        "spurious vertical removed": fix(p=["vertical"]),
        "spurious other (off-label) removed": fix(p=["other"]),
        "all spurious removed": fix(p=P_CATS),
        "fragmented paired + on_label removed": fix(g=["fragmented"], p=["on_label"]),
        "pairs at F = 1 (weak pairs)": S(win.pairs.astype(float), win.pairs, win.missed, win.spur),
        "all (everything fixed, F = median)": fix(g=G_CATS, p=P_CATS),
    }
    s = C.sets()
    rows = []
    ref_w = pd.Series(cases["reference"]).groupby(win.id).mean()
    for name, v in cases.items():
        w = pd.Series(v).groupby(win.id).mean()
        r = dict(case=name)
        for k in ("all84", "val60", "bp24"):
            r[k] = w[s[k]].mean()
            r["d_" + k] = r[k] - ref_w[s[k]].mean()
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/counterfactual.csv", index=False)
    per_win = win[["nG", "nP", "pairs", "missed", "spur"] + ["g_" + c for c in G_CATS] + ["p_" + c for c in P_CATS]]
    counts = per_win.groupby(win.id).mean().mean()
    with open(f"{OUT}/counterfactual.md", "w") as f:
        f.write("# Counterfactual rescoring of the stage-4 reference (r18_v2, s4_repro_84)\n\n")
        f.write(f"Per 1,600-row window, one class of error fixed at a time (labels paired at the median pair "
                f"$F = {medF:.3f}$; spurious curves removed). Classes as in `scripts/diagnose.py`. "
                f"Written by `pipeline/postproc/oracle.py`.\n\n")
        f.write("| Case | all 84 | val60 | BP24 | $\\Delta$ all 84 | $\\Delta$ val60 | $\\Delta$ BP24 |\n|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['case']} | {r['all84']:.4f} | {r['val60']:.4f} | {r['bp24']:.4f} | {r['d_all84']:+.4f} | "
                    f"{r['d_val60']:+.4f} | {r['d_bp24']:+.4f} |\n")
        f.write("\nPer window (mean over wells of the per-well mean):\n\n| Count | per window |\n|---|---|\n")
        for k, v in counts.items():
            f.write(f"| {k} | {v:.3f} |\n")
    print(df.round(4).to_string())
    print(counts.round(3).to_string())
    print("median pair F", medF)


if __name__ == "__main__":
    main()
