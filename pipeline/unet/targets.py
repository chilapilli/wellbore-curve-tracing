"""Stage 3 training targets, drawn from the labelled polylines (not the mask PNGs, which hide overlapped curves and
skip curve numbers in 5 % of wells). See docs/stages/3-unet.md, "Targets".

A well's labels are kept as a small .npz (`labels_path`, made once by `build_cache`): every curve's points in one
(N, 2) float32 array with NaN rows where the CSV has `null`, `starts` (curve k is points[starts[k]:starts[k+1]]), and
the zone rectangles (Z, 4). Labelled curves never go up the page, so a window's points are found by binary search on y.

`draw(lab, y0, x0, h, w, styles)` gives, for one crop, a (7, h, w) float32 array:
  0   mask: every curve as a `width` px line, never across a `null`; blurred by `sigma` if > 0 (soft 0-1 target)
  1-2 direction (cos 2θ, sin 2θ), θ the segment's angle from the vertical; averaged where curves overlap, so the
      vector is shorter where they disagree. 0 off the lines
  3-5 style: solid, dashed, dotted, each its own yes/no channel (a pixel under a solid and a dashed curve is both)
  6   loss weight: 1 inside the zone and within `near` px of a labelled line (curves are traced past the zone edge at
      spikes), 0 elsewhere: real but unlabelled curves live there

With `extras=True` (the extra heads), three more channels, so (10, h, w):
  7   instance id: 1..K for the curves in the crop (numbered in the crop, at most MAX_INST), 0 off the lines, -1 where
      two or more curves' lines overlap (one pixel cannot carry two embeddings: left out of the pull term)
  8   multiplicity: 1 on a curve pixel that is also within `mult_px` px of another curve's line (two curves share or
      nearly share ink here), else 0
  9   skeleton: each curve drawn `skel_w` px wide (1 = the centre line), for the Skeleton Recall loss

Styles are not in the labels: `curve_styles` reads the scan's ink along each polyline, looking up to 2 px across
the line but not along it (≥ 90 % inked = solid; else short ink runs = dotted, longer runs = dashed).
"""
import json
import os

import cv2
import numpy as np

SHIFT = 4                       # cv2 sub-pixel bits: coordinates are drawn to 1/16 px
LINE_PX = 3                     # the host masks' width
NEAR_PX = 6                     # weight 1 within this many px of a labelled line, even outside the zone
SOLID, DASHED, DOTTED = 0, 1, 2
STYLE_NAMES = ("solid", "dashed", "dotted")
SOLID_COVER = 0.9               # share of a curve's length with ink under it, at or above which it is solid
INK_DIFF = 100                  # a pixel is ink if its darkest channel is this far below white (255)
DOT_RUN_PX = 8                  # median ink run at or under this (about two line widths): dotted, else dashed
INK_REACH_PX = 2                # ink looked for this far across the line (90 % of label points are within 2 px)
STYLE_VERSION = 2               # bump when the style rule changes: cached styles of older versions are redone
CHANNELS = 7
CHANNELS_EXTRAS = 10
MAX_INST = 64                   # instance ids per crop; curves past this get 0 (no embedding loss)


def labels_path(root, batch, wid):
    return os.path.join(root, batch, f"{wid}.npz")


def pack(curves_json, zone_json):
    """CSV strings -> dict of arrays (see module doc)."""
    pts, starts = [], [0]
    for c in json.loads(curves_json):
        a = np.array([[np.nan, np.nan] if p is None else p for p in c], np.float32).reshape(-1, 2)
        pts.append(a)
        starts.append(starts[-1] + len(a))
    points = np.concatenate(pts) if pts else np.zeros((0, 2), np.float32)
    zone = np.array(json.loads(zone_json) or [], np.float32).reshape(-1, 4)
    return dict(points=points, starts=np.array(starts, np.int64), zone=zone)


def build_cache(batch, root, read_curves, ids=None):
    """Write <root>/<batch>/<id>.npz for the wells of the batch's curve CSV (only `ids` if given). Returns the number
    written; wells already cached are skipped."""
    os.makedirs(os.path.join(root, batch), exist_ok=True)
    df = read_curves(batch)
    if ids is not None:
        df = df[df["id"].isin(set(ids))]
    n = 0
    for wid, cj, zj in zip(df["id"], df["curves"], df["zone"]):
        path = labels_path(root, batch, wid)
        if not os.path.exists(path):
            np.savez(path[:-4] + ".tmp.npz", **pack(cj, zj))
            os.replace(path[:-4] + ".tmp.npz", path)
            n += 1
    return n


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def n_curves(lab):
    return len(lab["starts"]) - 1


def curve_pieces(lab, k, y0=-np.inf, y1=np.inf):
    """Pieces (runs between nulls) of curve k that may touch rows [y0, y1): list of (n, 2) float32 arrays."""
    c = lab["points"][lab["starts"][k]:lab["starts"][k + 1]]
    if len(c) == 0:
        return []
    if np.isfinite(y0) or np.isfinite(y1):
        yv = np.maximum.accumulate(np.where(np.isnan(c[:, 1]), -np.inf, c[:, 1]))   # NaNs take the last y: sorted
        i0 = max(0, int(np.searchsorted(yv, y0, "left")) - 1)
        i1 = min(len(c), int(np.searchsorted(yv, y1, "right")) + 1)
        c = c[i0:i1]
    out = []
    for part in np.split(c, np.flatnonzero(np.isnan(c[:, 0]))):
        part = part[~np.isnan(part[:, 0])]
        if len(part):
            out.append(part)
    return out


def cv_thickness(width):
    """cv2's line `thickness` for an odd `width` in px. Measured (LINE_8, shifted points): t = 1, 2, 3 draw 1, 3, 5 px;
    from t = 3 on, odd t draws t + 2 px. (Early versions used (width + 1) // 2, right up to 5 px but too
    thin above: the 6 px "near" weight band was 3 px.)"""
    width = int(width)
    if width <= 1:
        return 1
    return 2 if width <= 3 else width - 2


def _fixed(p, x0, y0):
    return np.round((p - np.array([x0, y0], np.float32)) * (1 << SHIFT)).astype(np.int32)


def draw_lines(pieces, y0, x0, h, w, width, canvas=None, value=1):
    m = np.zeros((h, w), np.uint8) if canvas is None else canvas
    for p in pieces:
        q = _fixed(p, x0, y0).reshape(-1, 1, 2)
        if len(q) == 1:
            cv2.circle(m, tuple(int(v) for v in q[0, 0]), (width // 2) << SHIFT, value, -1, cv2.LINE_8, SHIFT)
        else:
            cv2.polylines(m, [q], False, value, cv_thickness(width), cv2.LINE_8, SHIFT)
    return m


def direction(dx, dy):
    """(cos 2θ, sin 2θ) of a segment, θ measured from the vertical: vertical (1, 0), horizontal (-1, 0)."""
    L2 = dx * dx + dy * dy
    if L2 == 0:
        return 1.0, 0.0
    return (dy * dy - dx * dx) / L2, 2 * dx * dy / L2


def zone_mask(zone, y0, x0, h, w):
    m = np.zeros((h, w), np.uint8)
    for zx0, zy0, zx1, zy1 in zone:
        a, b = max(int(np.floor(zy0 - y0)), 0), min(int(np.ceil(zy1 - y0)), h)
        c, d = max(int(np.floor(zx0 - x0)), 0), min(int(np.ceil(zx1 - x0)), w)
        if a < b and c < d:
            m[a:b, c:d] = 1
    return m


def draw(lab, y0, x0, h, w, styles=None, width=LINE_PX, sigma=0.0, near=NEAR_PX, gap=0, gap_w=1.0, extras=False,
         mult_px=3, skel_w=1):
    """(7, h, w) float32 targets for the crop at (y0, x0), (10, h, w) with `extras`; see the module doc. styles: one
    style per curve (`curve_styles`); None counts every curve as solid.

    gap > 0: background pixels within `gap` px of the lines of two different curves (the gap between close curves)
    get loss weight `gap_w` instead of 1, so the mask learns to keep a gap there (the U-Net separation weight,
    Ronneberger et al., 2015). Curves up to 2 (gap + 1) px apart are covered; curves closer than about 4 px leave no
    background between them."""
    pad = width + near + max(near, gap, mult_px if extras else 0) + 4 * sigma + 2
    out = np.zeros((CHANNELS_EXTRAS if extras else CHANNELS, h, w), np.float32)
    vec = np.zeros((h, w, 3), np.float32)              # sum of (cos, sin, 1) over the curves at each pixel
    near_m = np.zeros((h, w), np.uint8)
    bands = np.zeros((h, w), np.uint8) if gap > 0 else None   # how many curves' bands cover each pixel
    one = np.zeros((h, w, 3), np.float32)
    if extras:
        inst = np.zeros((h, w), np.int16)
        mband = np.zeros((h, w), np.uint8)
        skel = np.zeros((h, w), np.uint8)
        n_inst = 0
    for k in range(n_curves(lab)):
        pieces = curve_pieces(lab, k, y0 - pad, y0 + h + pad)
        if not pieces:
            continue
        if extras:
            mband += draw_lines(pieces, y0, x0, h, w, width + 2 * mult_px)
            draw_lines(pieces, y0, x0, h, w, skel_w, skel)
        one[:] = 0
        for p in pieces:
            q = _fixed(p, x0, y0)
            if len(q) == 1:
                cv2.circle(one, (int(q[0, 0]), int(q[0, 1])), (width // 2) << SHIFT, (1.0, 0.0, 1.0), -1,
                           cv2.LINE_8, SHIFT)
            for a, b, (dx, dy) in zip(q[:-1], q[1:], np.diff(p, axis=0)):
                c, s = direction(float(dx), float(dy))
                cv2.line(one, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (c, s, 1.0), cv_thickness(width), cv2.LINE_8,
                         SHIFT)
        on = one[..., 2] > 0
        vec[on] += one[on]
        if extras and on.any():
            n_inst += 1
            inst[on] = n_inst if n_inst <= MAX_INST else 0
        st = SOLID if styles is None else int(styles[k])
        out[3 + st][on] = 1
        if near > 0:
            draw_lines(pieces, y0, x0, h, w, width + 2 * near, near_m)
        if gap > 0:
            bands += draw_lines(pieces, y0, x0, h, w, width + 2 * gap)
    cnt = vec[..., 2]
    on = cnt > 0
    out[0] = on
    out[1][on] = vec[..., 0][on] / cnt[on]
    out[2][on] = vec[..., 1][on] / cnt[on]
    if sigma > 0:
        out[0] = np.maximum(out[0], cv2.GaussianBlur(out[0], (0, 0), sigma))
    out[6] = zone_mask(lab["zone"], y0, x0, h, w) | near_m
    if gap > 0 and gap_w != 1:
        out[6][(bands >= 2) & ~on & (out[6] > 0)] = gap_w
    if extras:
        inst[cnt >= 2] = -1
        out[7] = inst
        out[8] = on & (mband >= 2)
        out[9] = skel
    return out


def flip_targets(t, lr, ud):
    """Flip a (7, h, w) target like its image. Either flip negates sin 2θ; both together leave it."""
    if lr:
        t = t[:, :, ::-1]
    if ud:
        t = t[:, ::-1, :]
    if lr != ud:
        t = t.copy()
        t[2] = -t[2]
    return np.ascontiguousarray(t)


def sample_curve(pieces, step=1.0, normals=False):
    """Points every `step` px along each piece: a list of (n, 2) float arrays, one per piece. With normals=True,
    a list of (points, unit normals) pairs (the normal of the segment each point lies on)."""
    out = []
    for p in pieces:
        if len(p) == 1:
            out.append((p.copy(), np.array([[1.0, 0.0]])) if normals else p.copy())
            continue
        d = np.diff(p, axis=0).astype(np.float64)
        seg = np.hypot(d[:, 0], d[:, 1])
        s = np.concatenate([[0], np.cumsum(seg)])
        t = np.arange(0, s[-1] + 1e-6, step)
        pts = np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)
        if not normals:
            out.append(pts)
            continue
        k = np.clip(np.searchsorted(s, t, "right") - 1, 0, len(seg) - 1)
        L = np.maximum(seg[k], 1e-9)
        nrm = np.stack([-d[k, 1] / L, d[k, 0] / L], 1)
        nrm[seg[k] < 1e-9] = (1.0, 0.0)
        out.append((pts, nrm))
    return out


def ink_across(image, pts, nrm, reach=INK_REACH_PX):
    """bool per point: ink within `reach` px *across* the line (along its normal), none looked for along it, so the
    gaps of a dashed or dotted line stay gaps. Ink = darkest channel ≥ INK_DIFF below white. Points off the scan
    are left out: returns (ink, kept)."""
    H, W = image.shape[:2]
    xi, yi = np.round(pts[:, 0]).astype(np.int64), np.round(pts[:, 1]).astype(np.int64)
    kept = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
    pts, nrm = pts[kept], nrm[kept]
    best = np.full(len(pts), 255, np.int16)
    for k in range(-reach, reach + 1):
        x = np.clip(np.round(pts[:, 0] + k * nrm[:, 0]).astype(np.int64), 0, W - 1)
        y = np.clip(np.round(pts[:, 1] + k * nrm[:, 1]).astype(np.int64), 0, H - 1)
        np.minimum(best, image[y, x].min(axis=1), out=best)
    return (255 - best) >= INK_DIFF, kept


def curve_styles(lab, image):
    """One style per curve (SOLID / DASHED / DOTTED) from the ink under the polyline, plus the ink cover per curve.
    Ink is looked for up to INK_REACH_PX across the line (the label can sit beside thin ink on wiggly curves), never
    along it. Overlapping curves lend each other ink, so a dashed curve under a solid one reads as solid."""
    styles, cover = [], []
    for k in range(n_curves(lab)):
        runs, inked, total = [], 0, 0
        for pts, nrm in sample_curve(curve_pieces(lab, k), normals=True):
            v, _ = ink_across(image, pts, nrm)
            inked += int(v.sum())
            total += len(v)
            if len(v):                                  # lengths of the runs of ink
                d = np.diff(np.concatenate([[0], v.astype(np.int8), [0]]))
                runs.extend((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).tolist())
        c = inked / total if total else 1.0
        if c >= SOLID_COVER or not runs:
            st = SOLID
        else:
            st = DOTTED if np.median(runs) <= DOT_RUN_PX else DASHED
        styles.append(st)
        cover.append(c)
    return np.array(styles, np.int8), np.array(cover, np.float32)


def positive_points(lab):
    """All labelled vertices (x, y), for centring crops on curves."""
    P = lab["points"]
    return P[~np.isnan(P[:, 0])]
