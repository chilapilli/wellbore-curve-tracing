"""Check a submission's format before uploading, with the competition metric's own parser (same errors as Kaggle).

  python scripts/check_submission.py submission.csv.zip
  python scripts/check_submission.py submission.csv

Checks: every id of sample_submission.csv exactly once, every well parses (at most 300 curves, >= 2 points per curve,
points/length limits), whole-number coordinates. The test labels are hidden, so this checks the format, not the score.
Exits with status 1 and a list of problems if anything is wrong.
"""
import argparse
import json
import os
import sys
import zipfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import metric  # noqa: E402

SAMPLE = os.path.join(HERE, "..", "tools", "sample_submission.csv")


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
    ap.add_argument("path", help="submission.csv.zip or submission.csv")
    ap.add_argument("--sample", default=SAMPLE, help="sample_submission.csv with the expected ids")
    a = ap.parse_args()

    sub = read(a.path)
    problems = []
    for col in ("id", "curves"):
        if col not in sub.columns:
            sys.exit(f"FAIL: no column '{col}' (columns: {list(sub.columns)})")

    ids = set(pd.read_csv(a.sample, dtype={"id": str})["id"])
    dup = sub["id"][sub["id"].duplicated()]
    missing, unknown = ids - set(sub["id"]), set(sub["id"]) - ids
    if len(dup):
        problems.append(f"{len(dup)} duplicate ids, e.g. {list(dup[:3])}")
    if missing:
        problems.append(f"{len(missing)} missing ids (they would score 0), e.g. {sorted(missing)[:3]}")
    if unknown:
        problems.append(f"{len(unknown)} unknown ids, e.g. {sorted(unknown)[:3]}")

    n_curves = n_points = empty = 0
    for wid, cell in zip(sub["id"], sub["curves"]):
        try:
            metric._parse_curves(cell, metric.ParticipantVisibleError, f"well {wid}")
        except metric.ParticipantVisibleError as e:
            problems.append(str(e))
            continue
        curves = json.loads(cell) if isinstance(cell, str) and cell.strip() else []
        empty += not curves
        n_curves += len(curves)
        pts = [p for c in curves for p in c if p is not None]
        n_points += len(pts)
        if not all(float(v).is_integer() for p in pts for v in p):
            problems.append(f"well {wid}: non-integer coordinates (use whole numbers)")

    print(f"{len(sub)} wells, {n_curves} curves, {n_points} points, {empty} wells empty")
    if problems:
        print(f"FAIL: {len(problems)} problem(s)")
        for p in problems[:20]:
            print("  -", p)
        if len(problems) > 20:
            print(f"  ... and {len(problems) - 20} more")
        sys.exit(1)
    print("OK: ready to upload")


if __name__ == "__main__":
    main()
