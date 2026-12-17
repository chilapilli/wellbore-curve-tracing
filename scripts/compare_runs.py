"""Compare two validation runs well by well, per scan mode: is B (e.g. cleaned scans) better than A (raw)?

  python scripts/compare_runs.py outputs/light_raw/per_well.csv outputs/clean_v2_b01/per_well.csv
  python scripts/compare_runs.py A/per_well.csv B/per_well.csv --names raw cleaned

Reads the per_well.csv files that scripts/validate.py writes; only wells scored in both runs count. For each scan mode
(RGB, RGBA, bilevel '1', palette 'P', grey 'L') prints the wells, both means, the mean per-well difference B - A with
its standard error, and how many wells got better and worse. The verdict for a mode is "B" when the difference is at
least MIN_GAIN and at least 2 standard errors above 0, else "A". See docs/stages/1-cleaning.md, "Clean RGB and RGBA
scans too?". The last line weights the modes as in the test set.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from rogii.paths import image_path  # noqa: E402

MIN_GAIN = 0.01
TEST_MIX = {"RGB": 0.57, "RGBA": 0.05, "1": 0.19, "P": 0.18, "L": 0.01}   # share of the 1,000 test scans
Image.MAX_IMAGE_PIXELS = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    ap.add_argument("--batch", default="b12")
    a = ap.parse_args()
    na, nb = a.names
    A = pd.read_csv(a.a, dtype={"id": str}).set_index("id")["score"]
    B = pd.read_csv(a.b, dtype={"id": str}).set_index("id")["score"]
    df = pd.DataFrame({na: A, nb: B}).dropna()
    df["mode"] = [Image.open(image_path(i, a.batch)).mode for i in df.index]
    df["d"] = df[nb] - df[na]
    print(f"{'mode':6} {'wells':>5} {na:>8} {nb:>8} {'B - A':>8} {'± se':>6} {'better/worse':>13}  verdict")
    mix = 0.0
    for mode, g in df.groupby("mode"):
        se = g["d"].std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else float("nan")
        d = g["d"].mean()
        verdict = nb if (d >= MIN_GAIN and d >= 2 * se) else na
        few = "  (under 20 wells: too few to decide)" if len(g) < 20 else ""
        print(f"{mode:6} {len(g):5d} {g[na].mean():8.3f} {g[nb].mean():8.3f} {d:+8.3f} {se:6.3f} "
              f"{(g['d'] > 0).sum():6d}/{(g['d'] < 0).sum():<6d}  {verdict}{few}")
        mix += TEST_MIX.get(mode, 0) * d
    se = df["d"].std(ddof=1) / np.sqrt(len(df))
    print(f"{'all':6} {len(df):5d} {df[na].mean():8.3f} {df[nb].mean():8.3f} {df['d'].mean():+8.3f} {se:6.3f} "
          f"{(df['d'] > 0).sum():6d}/{(df['d'] < 0).sum():<6d}")
    print(f"test-mix weighted change (B - A): {mix / sum(TEST_MIX[m] for m in df['mode'].unique() if m in TEST_MIX):+.3f}")


if __name__ == "__main__":
    main()
