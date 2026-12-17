"""Draw small synthetic cases and score each with the competition metric, to show how Curve-PQ rewards and punishes.

  python scripts/metric_examples.py            # saves docs/img/metric_examples.png and prints the scores

Every case is one 1,600-row window (one scoring window). The data is made up, so the picture can be shared freely.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import metric  # noqa: E402

H = 1600
Y = np.arange(0, H + 1, 8.0)


def wiggle(x0, seed, y=Y, amp=14):
    r = np.random.default_rng(seed)
    x = x0 + amp * np.sin(y / 90 + seed) + np.cumsum(r.normal(0, 1.2, len(y)))
    return np.column_stack([x, y])


def poly(a):
    return [[float(x), float(y)] for x, y in a]


def cut(a, y0, y1):
    return a[(a[:, 1] >= y0) & (a[:, 1] <= y1)]


A, B, C = wiggle(100, 1), wiggle(200, 2), wiggle(320, 3)
ZONE = [[40, 0, 260, H]]

CASES = [  # title, labelled curves, predicted curves, note
    ("Good: within 4 px", [A], [A + [2, 0]], "follows the line, 2 px off"),
    ("Too far: 6 px off", [A], [A + [6, 0]], "looks right, but outside 4 px\n= 1 missed + 1 spurious"),
    ("Broken into 2 pieces", [A], [cut(A, 0, 780), cut(A, 820, H)], "only one piece can pair;\nthe other is spurious"),
    ("Same pieces, joined", [A], ["gap"], "one curve with a null gap\nbetween the pieces"),
    ("Two curves merged", [cut(A, 0, 800), cut(B, 800, H)], [np.r_[cut(A, 0, 800), cut(B, 800, H)]],
     "one prediction runs along 2 labels:\npairs with one, the other is missed"),
    ("Extra curve in the zone", [A], [A, B], "an unlabelled line traced\ninside the zone = spurious"),
    ("Extra curve outside", [A], [A, C], "outside the zone:\nignored, costs nothing"),
    ("Missed curve", [A, B], [A], "1 of 2 labels found"),
    ("Only part of the curve", [A], [cut(A, 0, 1000)], "covers 62 % of the label"),
]


def as_pred(p):
    if isinstance(p, str):                      # the "joined" case: the two pieces of case 3 with a null between
        return poly(cut(A, 0, 780)) + [None] + poly(cut(A, 820, H))
    return poly(p)


def score(gt, pred):
    g = metric._parse_curves(json.dumps([poly(c) for c in gt]), ValueError, "gt")
    p = metric._parse_curves(json.dumps([as_pred(c) for c in pred]), ValueError, "pred")
    return metric.score_well(g, p, np.array(ZONE, float), details=True)


def pieces(curve):
    out, cur = [], []
    for q in curve + [None]:
        if q is None:
            if len(cur) > 1:
                out.append(np.array(cur))
            cur = []
        else:
            cur.append(q)
    return out


def main():
    colours = plt.cm.tab10.colors
    fig, axes = plt.subplots(1, len(CASES), figsize=(2.5 * len(CASES), 8.2), sharey=True)
    for ax, (title, gt, pred, note) in zip(axes, CASES):
        s, pairs, missed, spurious = score(gt, pred)
        print(f"{title:26s} S={s:.2f}  pairs={pairs:.0f} missed={missed:.0f} spurious={spurious:.0f}")
        ax.axvspan(ZONE[0][0], ZONE[0][2], color="#f3efe0", zorder=0)
        for c in gt:
            ax.plot(c[:, 0], c[:, 1], color="#999", lw=7, alpha=0.55, solid_capstyle="butt", zorder=1)
        for k, c in enumerate(pred):
            for part in pieces(as_pred(c)):
                ax.plot(part[:, 0], part[:, 1], color=colours[[3, 0, 2, 1][k % 4]], lw=1.6, zorder=2)
        ax.set_title(f"{title}\nS = {s:.2f}", fontsize=10, fontweight="bold")
        ax.text(0.5, -0.02, f"pairs {pairs:.0f} · missed {missed:.0f} · spurious {spurious:.0f}\n{note}",
                transform=ax.transAxes, ha="center", va="top", fontsize=8.2)
        ax.set_xlim(20, 380)
        ax.set_ylim(H, 0)
        ax.set_xticks([])
    axes[0].set_ylabel("row (one 1,600-row scoring window)")
    fig.legend(handles=[plt.Line2D([], [], color="#999", lw=7, alpha=0.55, label="labelled curve"),
                        plt.Line2D([], [], color=colours[3], lw=1.6, label="predicted curve(s), one colour each"),
                        plt.Rectangle((0, 0), 1, 1, color="#f3efe0", label="zone (only this is scored)")],
               loc="upper center", ncol=3, frameon=False, fontsize=10)
    plt.tight_layout(rect=(0, 0.06, 1, 0.94))
    out = os.path.join(HERE, "..", "docs", "img", "metric_examples.png")
    plt.savefig(out, dpi=110)
    print("saved", os.path.relpath(out))



if __name__ == "__main__":
    main()
