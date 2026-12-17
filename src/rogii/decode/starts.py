"""Stage 4 start points: one per (blob, ink colour, style) group, so the curves of a bundle each get their own start.
See docs/stages/4-path-finder-design.md, "Decisions made here".

A blob is an 8-connected component of the curve map (p >= thr, not yet covered by a traced curve) within a band of
rows; the map bridges dash gaps, so a dashed curve is one blob. Inside a blob, pixels with ink in the scan are grouped by colour group
(`colour_group`) and, when the style maps are given, by their most likely style; every group of at least `min_px`
pixels gives a start at its top row.
"""
from dataclasses import dataclass

import cv2
import numpy as np

N_STYLES = 3


@dataclass
class Start:
    y: int
    x: int
    group: int                    # colour group (1 achromatic, 2-7 hue bins) * N_STYLES + style, or colour group alone
    colour: np.ndarray            # float32 (3,): median RGB of the group's pixels
    style: np.ndarray | None      # float32 (3,): mean style probability (solid, dashed, dotted), None without maps


def colour_group(rgb):
    """int8 per pixel: 0 background (grey and light), 1 achromatic ink, 2-7 hue bins of 60 degrees (as pp_sweep.py)."""
    px = np.asarray(rgb).astype(np.int16)
    mx, mn = px.max(-1), px.min(-1)
    sat = mx - mn
    r, g, b = px[..., 0], px[..., 1], px[..., 2]
    hue = np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)) % 360
    grp = np.where(sat < 50, 1, 2 + (((hue + 30) % 360) // 60).astype(int))
    grp = np.where((sat < 50) & (mn > 200), 0, grp)
    return grp.astype(np.int8)


def find_starts(p, rgb, style, covered, thr=38, min_px=50, band=2048):
    """Starts of the uncovered curve ink, sorted by (y, x). p: (H, W) uint8; rgb: (H, W, 3) uint8; style: (H, W, 3)
    uint8 or None; covered: (H, W) bool or None. The mask is cut every `band` rows, so ink joined into one blob by grid
    lines or text still gives each curve a start in every band."""
    mask = p >= thr
    if covered is not None:
        mask &= ~covered
    if band:
        mask[band::band] = False
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8, ltype=cv2.CV_32S)
    if n <= 1:
        return []
    ys, xs = np.nonzero(lab)
    grp = colour_group(rgb[ys, xs]).astype(np.int64)
    keep = grp > 0                                        # pixels with ink in the scan
    ys, xs, grp = ys[keep], xs[keep], grp[keep]
    sub = grp
    if style is not None:
        st = style[ys, xs]
        sub = grp * N_STYLES + st.argmax(1)
    key = lab[ys, xs].astype(np.int64) * 64 + sub
    order = np.lexsort((xs, ys, key))                     # by key, then top row first
    key, ys, xs, sub = key[order], ys[order], xs[order], sub[order]
    bounds = np.flatnonzero(np.diff(key)) + 1
    out = []
    for a, b in zip(np.r_[0, bounds], np.r_[bounds, len(key)]):
        if b - a < min_px:
            continue
        y = int(ys[a])
        top = xs[a:b][ys[a:b] == y]
        cy, cx = ys[a:b], xs[a:b]
        out.append(Start(y=y, x=int(np.median(top)), group=int(sub[a]),
                         colour=np.median(rgb[cy, cx], axis=0).astype(np.float32),
                         style=None if style is None else (style[cy, cx].mean(0) / 255.0).astype(np.float32)))
    out.sort(key=lambda s: (s.y, s.x))
    return out
