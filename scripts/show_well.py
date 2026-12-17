"""Print a well's labels and save a picture of a slice of it (scan | scan + labelled curves + zone | mask).

  python scripts/show_well.py                                   # first well of b12
  python scripts/show_well.py --id f0380104 --batch b12 --y0 0 --rows 3000
Saves outputs/show/<id>_<y0>.png.
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from rogii.io import load_rgb  # noqa: E402
from rogii.paths import image_path, mask_path, read_curves  # noqa: E402
from PIL import Image  # noqa: E402


def parts(curve):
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
    ap.add_argument("--id", default=None)
    ap.add_argument("--y0", type=int, default=None, help="first row of the slice (default: start of the zone)")
    ap.add_argument("--rows", type=int, default=2500)
    a = ap.parse_args()

    df = read_curves(a.batch).set_index("id")
    wid = a.id or df.index[0]
    curves, zone = json.loads(df.loc[wid, "curves"]), json.loads(df.loc[wid, "zone"])
    img = load_rgb(image_path(wid, a.batch))
    H, W, _ = img.shape
    print(f"well {wid} ({a.batch}): image {W} x {H} px, {len(curves)} curves, {len(zone)} zone rectangles")
    for k, c in enumerate(curves):
        pts = np.array([p for p in c if p is not None], float)
        print(f"  curve {k:2d}: {len(pts):6d} points, {sum(p is None for p in c):3d} gaps, "
              f"x {pts[:, 0].min():6.0f}-{pts[:, 0].max():6.0f}, y {pts[:, 1].min():7.0f}-{pts[:, 1].max():7.0f}, "
              f"first points {c[:2]}")
    for z in zone:
        print("  zone", [round(v, 1) for v in z])

    y0 = a.y0 if a.y0 is not None else int(max(0, min(z[1] for z in zone)))
    y1 = min(H, y0 + a.rows)
    mask = np.asarray(Image.open(mask_path(wid, a.batch)))[y0:y1]
    crop = img[y0:y1]
    fig, ax = plt.subplots(1, 3, figsize=(3 * 5 * W / 1500, 5 * (y1 - y0) / 1500 + 1), sharey=True)
    ext = (0, W, y1, y0)
    ax[0].imshow(crop, extent=ext)
    ax[0].set_title("scan")
    ax[1].imshow(crop, extent=ext, alpha=0.5)
    cmap = plt.get_cmap("tab20")
    for k, c in enumerate(curves):
        labelled = False
        for p in parts(c):
            sel = (p[:, 1] >= y0 - 50) & (p[:, 1] <= y1 + 50)
            if sel.any():
                ax[1].plot(p[sel, 0], p[sel, 1], color=cmap(k % 20), lw=1.2, label=None if labelled else f"curve {k}")
                labelled = True
    for x0, zy0, x1, zy1 in zone:
        ax[1].add_patch(plt.Rectangle((x0, zy0), x1 - x0, zy1 - zy0, fill=False, ec="red", lw=1.5, ls="--"))
    ax[1].set_title("labels (colour = curve) + zone (red)")
    ax[1].legend(fontsize=6, loc="upper right")
    ax[2].imshow(np.ma.masked_equal(mask, 0), extent=ext, cmap="tab20", vmin=1, vmax=20, interpolation="nearest")
    ax[2].set_facecolor("white")
    ax[2].set_title("mask (value = curve number + 1)")
    for x in ax:
        x.set_xlim(0, W)
        x.set_ylim(y1, y0)
    os.makedirs("outputs/show", exist_ok=True)
    out = f"outputs/show/{wid}_{y0}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("saved", out)


if __name__ == "__main__":
    main()
