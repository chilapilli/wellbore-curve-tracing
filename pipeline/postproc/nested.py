"""Honest numbers for a tuned parameter: leave-one-well-out choice among a sweep's configs.

  .venv/bin/python -m pipeline.postproc.nested GROUP [--prefix PREFIX]

For every well, the config with the best mean score on the other 83 wells is applied to it; the result is compared,
paired by well, with the reference. Reads outputs/analysis/postproc/<GROUP>_per_well.csv.
"""
import argparse

import pandas as pd

from pipeline.postproc import common as C


def loo(df, names):
    tot = df[names].sum()
    n = len(df)
    out, picks = {}, {}
    for w in df.index:
        m = (tot - df.loc[w, names]) / (n - 1)
        best = m.idxmax()
        out[w], picks[w] = df.loc[w, best], best
    return out, pd.Series(picks).value_counts()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("group")
    ap.add_argument("--prefix", default=None)
    a = ap.parse_args()
    df = pd.read_csv(f"{C.OUT}/{a.group}_per_well.csv", dtype={"id": str}).set_index("id")
    names = [c for c in df.columns if "|" not in c and c != "ref" and c.startswith(a.prefix or a.group)]
    best = df[names].mean().idxmax()
    print(f"in-sample best: {best}: {C.fmt(C.report(df.ref.to_dict(), df[best].to_dict()))}")
    out, picks = loo(df, names)
    print(f"leave-one-out:  {C.fmt(C.report(df.ref.to_dict(), out))}")
    print("picks:", picks.to_dict())


if __name__ == "__main__":
    main()
