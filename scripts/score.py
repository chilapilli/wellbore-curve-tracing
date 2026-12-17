"""Score a submission file on training wells with the competition metric (Curve-PQ, tools/metric.py).

  python scripts/score.py outputs/baseline_b01_132w/submission_val.csv              # against b12
  python scripts/score.py my_val.csv.zip --batch b12 --per-well outputs/my_val_per_well.csv

Only the wells present in the submission are scored (a validation file holds a sample of a batch, not all of it).
Use scripts/check_submission.py for a test submission: test labels are hidden, so it can only be format-checked.
"""
import argparse
import os
import sys
import time
import zipfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from rogii.paths import read_curves  # noqa: E402
import metric  # noqa: E402


def read(path):
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            csvs = [n for n in z.namelist() if n.endswith(".csv")]
            if len(csvs) != 1:
                sys.exit(f"{path}: the zip must hold exactly one .csv, found {csvs}")
            return pd.read_csv(z.open(csvs[0]), dtype={"id": str})
    return pd.read_csv(path, dtype={"id": str})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="submission .csv or .csv.zip with columns id,curves")
    ap.add_argument("--batch", default="b12", help="training batch holding the labels (default b12)")
    ap.add_argument("--per-well", default=None, help="also write per-well results to this csv")
    a = ap.parse_args()

    sub = read(a.path)
    sol = read_curves(a.batch)
    unknown = set(sub["id"]) - set(sol["id"])
    if unknown:
        sys.exit(f"{len(unknown)} ids are not in {a.batch}, e.g. {sorted(unknown)[:3]}")
    sol = sol[sol["id"].isin(sub["id"])].reset_index(drop=True)
    sol["Usage"] = "Public"

    t0 = time.time()
    per = metric.score_per_well(sol, sub, "id", details=True)
    df = pd.DataFrame([(k, *v) if v is not None else (k, None, None, None, None) for k, v in per.items()],
                      columns=["id", "score", "pairs", "missed", "spurious"])
    s = df["score"].dropna()
    print(f"Curve-PQ on {a.batch}: {s.mean():.4f}  ({len(s)} scored wells of {len(df)}, {time.time() - t0:.0f} s)")
    print(f"per-window means: pairs {df.pairs.mean():.2f}  missed {df.missed.mean():.2f}  "
          f"spurious {df.spurious.mean():.2f}")
    if a.per_well:
        df.to_csv(a.per_well, index=False)
        print("per-well results:", a.per_well)


if __name__ == "__main__":
    main()
