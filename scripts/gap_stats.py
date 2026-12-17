"""Gap statistics of the labelled curves (lengths and sideways shifts of the `null` gaps) and the path finder's gap
costs read from them. Writes outputs/analysis/gap_stats.json, read by src/rogii/decode/viterbi.py for its defaults.

  python scripts/gap_stats.py [--batches b01 b02 b03]
"""
import argparse, json, os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, f"{ROOT}/src")
from rogii.decode.gaps import gap_costs, gap_stats  # noqa: E402
from rogii.paths import read_curves  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", nargs="+", default=["b01", "b02", "b03"])
    a = ap.parse_args()
    curves = []
    for b in a.batches:
        for cell in read_curves(b)["curves"]:
            curves += json.loads(cell)
    stats = gap_stats(curves)
    out = {"batches": a.batches, "n_curves": len(curves), "stats": stats, "costs": gap_costs(stats)}
    os.makedirs(f"{ROOT}/outputs/analysis", exist_ok=True)
    json.dump(out, open(f"{ROOT}/outputs/analysis/gap_stats.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
