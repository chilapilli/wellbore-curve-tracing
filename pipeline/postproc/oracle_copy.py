"""How much would writing a curve twice gain? Two labelled curves printed on top of each other ("merged", the
largest loss in counterfactual.md) are often both within 4 px of one predicted curve; a copy of that curve can pair
with the second label.

Per well: score of the reference; of every curve written twice (copy_all); of the best single curve copied (oracle,
per well); of each curve copied only if it gains (oracle upper bound, whole curves). Writes
outputs/analysis/oracle/copy.csv.
"""
from multiprocessing import get_context

import numpy as np
import pandas as pd

from pipeline.postproc import common as C


def one(wid):
    sc = C.scorer(wid)
    ref = C.reference()[wid]
    base = sc.score(ref)[0]
    every = sc.score(ref + ref)[0]
    gains = []
    for k in range(len(ref)):
        gains.append(sc.score(ref + [ref[k]])[0] - base)
    pos = [ref[k] for k in range(len(ref)) if gains[k] > 0]
    greedy = sc.score(ref + pos)[0]
    # per window: best single copy in that window (a copy cut to the window's rows)
    wref = np.array([r[0] for r in sc.per_window(ref)])
    wbest = wref.copy()
    for k in range(len(ref)):
        wk = np.array([r[0] for r in sc.per_window(ref + [ref[k]])])
        wbest = np.maximum(wbest, wk)
    return dict(id=wid, ref=base, copy_window_oracle=float(wbest.mean()) if len(wbest) else base, copy_all=every, best_one=base + max([0] + gains), copy_gainers=greedy,
                n=len(ref), n_gain=len(pos), gains=gains)


def main():
    with get_context("fork").Pool(2) as pool:
        rows = pool.map(one, C.sets()["all84"], chunksize=1)
    df = pd.DataFrame(rows).set_index("id")
    per_curve = pd.DataFrame([dict(id=r["id"], k=k, gain=g) for r in rows for k, g in enumerate(r["gains"])])
    per_curve.to_csv(f"{C.ROOT}/outputs/analysis/oracle/copy_per_curve.csv", index=False)
    df.drop(columns="gains").to_csv(f"{C.ROOT}/outputs/analysis/oracle/copy.csv")
    for c in ("copy_all", "best_one", "copy_gainers", "copy_window_oracle"):
        print(c, C.fmt(C.report(df.ref.to_dict(), df[c].to_dict())))
    print("curves per well", df.n.mean(), "gainers per well", df.n_gain.mean())


if __name__ == "__main__":
    main()
