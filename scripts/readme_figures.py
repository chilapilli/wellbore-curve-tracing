"""Figures for the README: scan -> U-Net probability -> traced curves, for a few b12 validation wells.

    python scripts/readme_figures.py                 # writes docs/img/readme_examples.png

Needs the b12 scans (data/raw/train_images_b12), the r18_v2 probability maps (outputs/probs_unet3_r18_v2) and the
viewer's curve files for the final decoder (stage4_a040) and the host baseline (baseline_b01_132w).
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from rogii import io, paths  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
VERSIONS = os.path.join(paths.ROOT, "outputs", "viewer", "versions")
PROBS = os.path.join(paths.ROOT, "outputs", "probs_unet3_r18_v2")
MODE = {"RGB": "RGB", "RGBA": "RGBA", "P": "palette", "1": "bilevel"}
# one well per scan type, each one the host baseline did badly on
WELLS = ["f0380104", "fd500561", "f04c9484", "fbad7388"]
COLOURS = ["#e4572e", "#2e86de", "#17a589", "#a35bd6", "#f39c12", "#c0392b"]


def pieces(curve):
    """Split a curve (points with null gaps) into runs of (N, 2) arrays."""
    run = []
    for p in curve:
        if p is None:
            if len(run) > 1:
                yield np.array(run, float)
            run = []
        else:
            run.append(p)
    if len(run) > 1:
        yield np.array(run, float)


def in_rows(curve, y0, y1):
    return any(((a[:, 1] >= y0) & (a[:, 1] < y1)).any() for a in pieces(curve))


def pick_window(gt, height, rows):
    """Rows [y0, y0 + rows) where the labelled curves wiggle the most: the most interesting stretch to show."""
    best, y_best = -1.0, 0
    for y0 in range(0, max(1, height - rows), rows // 4):
        s = 0.0
        for c in gt:
            for a in pieces(c):
                m = (a[:, 1] >= y0) & (a[:, 1] < y0 + rows)
                if m.sum() > 20:
                    s += np.abs(np.diff(a[m, 0])).sum()
        if s > best:
            best, y_best = s, y0
    return y_best


def draw(ax, curves, y0, x0, colours, lw=1.1):
    for k, c in enumerate(curves):
        for a in pieces(c):
            ax.plot(a[:, 0] - x0, a[:, 1] - y0, color=colours[k % len(colours)], lw=lw, solid_capstyle="round")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wells", nargs="+", default=WELLS)
    ap.add_argument("--rows", type=int, default=900, help="height of the window shown, in scan rows")
    ap.add_argument("--out", default=os.path.join(paths.ROOT, "docs", "img", "readme_examples.png"))
    args = ap.parse_args()

    labels = paths.read_curves("b12").set_index("id")
    ours = pd.read_csv(f"{VERSIONS}/stage4_a040/per_well.csv").set_index("id")
    base = pd.read_csv(f"{VERSIONS}/baseline_b01_132w/per_well.csv").set_index("id")

    cols = 4
    n = len(args.wells)
    ratios = sum([[1] * cols + [0.3] for _ in range(n)], [])[:-1]  # a thin spacer between wells
    fig, grid = plt.subplots(1, len(ratios), figsize=(2.05 * cols * n + 0.6 * (n - 1), 7.6),
                             gridspec_kw={"wspace": 0.06, "width_ratios": ratios})
    for k in range(cols, len(ratios), cols + 1):
        grid[k].axis("off")
    axes = [a for k, a in enumerate(grid) if (k + 1) % (cols + 1)]
    for i, wid in enumerate(args.wells):
        gt = json.loads(labels.loc[wid, "curves"])
        pred = json.load(open(f"{VERSIONS}/stage4_a040/curves/{wid}.json"))
        host = json.load(open(f"{VERSIONS}/baseline_b01_132w/curves/{wid}.json"))
        im = Image.open(paths.image_path(wid, "b12"))
        mode = MODE.get(im.mode, im.mode)
        W, H = im.size
        y0 = pick_window(gt, H, args.rows)
        y1 = y0 + args.rows
        xs = np.concatenate([a[:, 0] for c in gt for a in pieces(c) if ((a[:, 1] >= y0) & (a[:, 1] < y1)).any()])
        x0 = int(max(0, xs.min() - 60))
        x1 = int(min(W, max(xs.max() + 60, x0 + args.rows * 0.42)))
        scan = np.asarray(im.crop((x0, y0, x1, y1)).convert("RGB"))
        prob = io.load_prob(io.prob_file(PROBS, wid))[y0:y1, x0:x1]
        faded = (255 - 0.35 * (255 - scan.astype(float))).astype(np.uint8)

        panels = [
            (scan, None, "scan (input)"),
            (prob, "magma", "U-Net p(curve)"),
            (faded, pred, f"ours: {ours.loc[wid, 'score']:.2f}"),
            (faded, host, f"host baseline: {base.loc[wid, 'score']:.2f}"),
        ]
        for j, (img, curves, title) in enumerate(panels):
            ax = axes[cols * i + j]
            ax.imshow(img, cmap=curves if isinstance(curves, str) else None, aspect="auto",
                      interpolation="antialiased")
            if isinstance(curves, list):
                live = [c for c in curves if in_rows(c, y0, y1)]
                draw(ax, live, y0, x0, COLOURS)
                ax.set_xlim(0, x1 - x0)
                ax.set_ylim(y1 - y0, 0)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#d0d0d0")
            ax.set_title(title, fontsize=10, color="#222" if j < 2 else ("#0b7a3b" if j == 2 else "#a33"),
                         fontweight="bold" if j == 2 else "normal")
        axes[cols * i].text(0, -0.075, f"{wid} · {mode} scan · rows {y0:,}–{y1:,}", transform=axes[cols * i].transAxes,
                            fontsize=10.5, fontweight="bold", color="#222", va="bottom")
    fig.savefig(args.out, dpi=110, bbox_inches="tight", facecolor="white")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
