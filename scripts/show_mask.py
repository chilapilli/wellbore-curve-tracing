"""Close-up of a mask, pixel by pixel: scan | mask values printed on each pixel | the labelled polylines.

  python scripts/show_mask.py                                   # finds a spot in b12 where two curves run close
  python scripts/show_mask.py --id f08db1c4 --batch b12 --y0 62532 --x0 1112
Saves outputs/show/mask_<id>_<y0>_<x0>.png. Mask value k+1 = curve k of the CSV row; colours are for display only.
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from rogii.io import load_rgb  # noqa: E402
from rogii.paths import image_path, mask_path, read_curves  # noqa: E402

Image.MAX_IMAGE_PIXELS = None


def find_spot(mask, size, seed=0):
    """Top-left corner of a window holding at least two curves, each with > 25 pixels."""
    ys, xs = np.nonzero(mask)
    for j in np.random.default_rng(seed).integers(0, len(ys), 400):
        y0, x0 = max(0, ys[j] - size // 2), max(0, xs[j] - size // 2)
        w = mask[y0:y0 + size, x0:x0 + size]
        _, counts = np.unique(w[w > 0], return_counts=True)
        if len(counts) >= 2 and counts.min() > 25:
            return int(y0), int(x0)
    return None


def pieces(curve):
    """Split a curve at its nulls into arrays of points."""
    out, cur = [], []
    for p in curve + [None]:
        if p is None:
            if len(cur) > 1:
                out.append(np.array(cur, float))
            cur = []
        else:
            cur.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="b12")
    ap.add_argument("--id", default=None, help="well id (default: search the batch for two close curves)")
    ap.add_argument("--y0", type=int, default=None)
    ap.add_argument("--x0", type=int, default=None)
    ap.add_argument("--size", type=int, default=40, help="side of the close-up in pixels (values unreadable above ~60)")
    a = ap.parse_args()

    df = read_curves(a.batch)
    rows = df[df["id"] == a.id] if a.id else df.head(80)
    if rows.empty:
        sys.exit(f"well {a.id} not in {a.batch}")
    spot = None
    for _, r in rows.iterrows():
        mask = np.asarray(Image.open(mask_path(r["id"], a.batch)))
        if a.y0 is not None and a.x0 is not None:
            spot = (a.y0, a.x0)
        elif mask.max() >= 2:
            spot = find_spot(mask, a.size)
        if spot:
            wid, curves = r["id"], json.loads(r["curves"])
            break
    if not spot:
        sys.exit("no window with two curves found; pass --id, --y0 and --x0")
    y0, x0, S = *spot, a.size

    X = load_rgb(image_path(wid, a.batch))[y0:y0 + S, x0:x0 + S]
    M = mask[y0:y0 + S, x0:x0 + S]
    vals = sorted(int(v) for v in np.unique(M) if v)
    pal = plt.cm.tab10.colors
    cmap = ListedColormap([(1, 1, 1)] + [pal[k % 10] for k in range(int(mask.max()))])

    fig, ax = plt.subplots(1, 3, figsize=(19, 7))
    ax[0].imshow(X, interpolation="nearest")
    ax[0].set_title(f"scan ({S}x{S} px close-up)")
    ax[1].imshow(M, cmap=cmap, vmin=0, vmax=max(1, int(mask.max())), interpolation="nearest")
    for yy in range(M.shape[0]):
        for xx in range(M.shape[1]):
            v = int(M[yy, xx])
            ax[1].text(xx, yy, str(v), ha="center", va="center", fontsize=5.5, color="k" if v else "#bbb")
    ax[1].set_title("mask: the pixel values (0 = background, k+1 = curve k)")
    ax[2].imshow(X, interpolation="nearest", alpha=0.45)
    for v in vals:
        k = v - 1
        for n, s in enumerate(pieces(curves[k])):
            ax[2].plot(s[:, 0] - x0, s[:, 1] - y0, "-o", ms=3, lw=1.5, color=pal[k % 10],
                       label=f"curve {k}  (mask value {v})" if n == 0 else None)
    if vals:
        ax[2].legend(loc="lower right", fontsize=9)
    ax[2].set_xlim(-0.5, M.shape[1] - 0.5)
    ax[2].set_ylim(M.shape[0] - 0.5, -0.5)
    ax[2].set_title("polylines from the CSV (dots = stored [x, y] points)")
    for axis in ax:
        ticks = range(0, S, 5)
        axis.set_xticks(ticks)
        axis.set_yticks(ticks)
        axis.set_xticklabels([x0 + t for t in ticks], fontsize=7)
        axis.set_yticklabels([y0 + t for t in ticks], fontsize=7)
        axis.set_xlabel("x (column)")
        axis.set_ylabel("y (row)")
    plt.tight_layout()
    os.makedirs("outputs/show", exist_ok=True)
    out = f"outputs/show/mask_{wid}_{y0}_{x0}.png"
    plt.savefig(out, dpi=130)
    print(f"well {wid}: mask values here {vals} -> curves {[v - 1 for v in vals]}\nsaved {out}")


if __name__ == "__main__":
    main()
