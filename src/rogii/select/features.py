"""Stage 5 features: one row of float32 numbers per candidate (rogii.decode.candidates.Candidate). See
docs/stages/5-choose-curves.md, "Features".

Everything is computed from what exists at test time: the scan, stage 3's maps, stage 2's tracks and the candidate's
own path. There is no zone at test time, so where the curve lies (rows, track, neighbours) is in the features and the
model learns where annotators traced.
"""
import numpy as np
import pandas as pd

from rogii.decode.starts import colour_group

NEAR = 4            # px: the metric's tolerance, for overlaps between candidates
SAMPLES = 256       # points per candidate for the costlier features (grid lines, tracks)
REACH = 64          # px either way along a row or a column for the grid-line test
MODES = {"1": 0, "P": 1, "RGB": 2, "RGBA": 3, "L": 4}


def _runs(on):
    """Lengths of the hidden (False) runs of a bool array."""
    d = np.diff(np.r_[1, on.astype(np.int8), 1])
    return np.flatnonzero(d == 1) - np.flatnonzero(d == -1)


def _ink(px):
    """Ink in the scan (colour_group > 0: not grey-and-light) for (..., 3) uint8 pixels."""
    return colour_group(px) > 0


def _line_share(rgb, ys, xs, axis):
    """Per sampled point, the share of the REACH px either way along a column (axis 0) or row (axis 1) through it,
    within 1 px sideways, that holds ink: near 1 on a ruled grid line or border, low along a wavy curve."""
    H, W = rgb.shape[:2]
    out = np.empty(len(ys), np.float32)
    for i, (y, x) in enumerate(zip(ys, xs)):
        if axis == 0:
            win = rgb[max(0, y - REACH):y + REACH + 1, max(0, x - 1):x + 2]
            out[i] = _ink(win).any(1).mean() if win.size else 0
        else:
            win = rgb[max(0, y - 1):y + 2, max(0, x - REACH):x + REACH + 1]
            out[i] = _ink(win).any(0).mean() if win.size else 0
    return out


def _track_stats(bands, ys, xs):
    """Per sampled point: inside a track, distance to the nearest track border, track width, place across the track
    (0 left, 1 right) and tracks in the band; NaN where the well has no tracks there."""
    n = len(ys)
    inside, dist, width, rel, ntr = (np.full(n, np.nan, np.float32) for _ in range(5))
    if not bands:
        return inside, dist, width, rel, ntr
    y0s = np.array([b["y0"] for b in bands])
    for i, (y, x) in enumerate(zip(ys, xs)):
        k = np.searchsorted(y0s, y, side="right") - 1
        if k < 0 or not (bands[k]["y0"] <= y < bands[k]["y1"]) or not bands[k]["tracks"]:
            continue
        tr = np.asarray(bands[k]["tracks"], np.float32)
        ntr[i] = len(tr)
        edges = tr.ravel()
        dist[i] = np.abs(edges - x).min()
        j = np.flatnonzero((tr[:, 0] <= x) & (x <= tr[:, 1]))
        inside[i] = float(len(j) > 0)
        t = tr[j[0]] if len(j) else tr[np.argmin(np.abs(tr.mean(1) - x))]
        width[i] = t[1] - t[0]
        rel[i] = (x - t[0]) / max(t[1] - t[0], 1)
    return inside, dist, width, rel, ntr


def _nanstat(f, v):
    return float(f(v)) if np.isfinite(v).any() else np.nan


def _overlaps(cands, H):
    """Per candidate: share of its "on" rows within NEAR px of any other candidate, of a longer one, and of a stage 4
    one; and how many others share at least 20 % of its rows."""
    n = len(cands)
    any_, longer, s4, count = (np.zeros(n, np.float32) for _ in range(4))
    rows = []
    for c in cands:
        r = np.full(H, -10 ** 6, np.int32)
        r[c.ys] = c.xs
        rows.append(r)
    for i, c in enumerate(cands):
        hit_any = np.zeros(len(c.ys), bool)
        hit_long = np.zeros(len(c.ys), bool)
        hit_s4 = np.zeros(len(c.ys), bool)
        for j, d in enumerate(cands):
            if i == j or d.ys[-1] < c.ys[0] or d.ys[0] > c.ys[-1]:
                continue
            h = np.abs(rows[j][c.ys] - c.xs) <= NEAR
            if not h.any():
                continue
            hit_any |= h
            if len(d.ys) > len(c.ys):
                hit_long |= h
            if d.stage4:
                hit_s4 |= h
            count[i] += h.mean() >= 0.2
        any_[i], longer[i], s4[i] = hit_any.mean(), hit_long.mean(), hit_s4.mean()
    return any_, longer, s4, count


def well_features(cands, p, rgb, style, direction, bands, mode):
    """DataFrame, one row per candidate (same order). p (H, W) uint8; rgb (H, W, 3) uint8; style (H, W, 3) uint8 or
    None; direction (H, W, 2) int8 or None; bands: the well's tracks.json list or None; mode: the scan's PIL mode."""
    H, W = p.shape
    if not cands:
        return pd.DataFrame()
    ov_any, ov_long, ov_s4, ov_n = _overlaps(cands, H)
    n_on_all = np.array([len(c.ys) for c in cands], np.float32)
    rows = []
    for i, c in enumerate(cands):
        ys, xs = c.ys, c.xs
        n = len(ys)
        f = {}
        # length and gaps
        span = int(ys[-1] - ys[0] + 1)
        gaps = _runs(c.on)
        pts = [q for cv in c.curves for q in cv if q is not None]
        ax = np.array([q[0] for q in pts], np.float32)
        ay = np.array([q[1] for q in pts], np.float32)
        travel = sum(np.abs(np.diff(np.array([q for q in cv if q is not None], np.float32), axis=0)).sum()
                     for cv in c.curves if sum(q is not None for q in cv) > 1)
        f.update(n_on=n, span=span, on_share=n / span, n_gaps=len(gaps), gap_rows=float(gaps.sum()),
                 gap_max=float(gaps.max()) if len(gaps) else 0.0, n_nulls=sum(q is None for cv in c.curves for q in cv),
                 n_points=len(pts), travel_per_row=travel / span, n_pieces=len(c.curves),
                 height=float(ay.max() - ay.min()) if len(ay) else 0.0, width=float(ax.max() - ax.min()) if len(ax) else 0.0,
                 y_top=ys[0] / H, y_bot=ys[-1] / H, span_rel=span / H, H=H, W=W,
                 len_rank=float((n_on_all > n).sum()), len_rel=n / n_on_all.max(), n_cands=len(cands),
                 stage4=float(c.stage4), cost_per_row=c.cost / n, mode=MODES.get(mode, -1))
        # mask confidence along the path
        pv = p[ys, xs].astype(np.float32) / 255
        f.update(p_mean=pv.mean(), p_min=pv.min(), p_p10=np.percentile(pv, 10), p_med=np.median(pv),
                 p_low=(pv < 38 / 255).mean())
        # wiggle and straightness
        dx = np.abs(np.diff(xs)).astype(np.float32) if n > 1 else np.zeros(1, np.float32)
        f.update(wiggle=dx.mean(), wiggle_p90=np.percentile(dx, 90), x_std=float(xs.std()),
                 x_range=float(xs.max() - xs.min()), x_rel=float(np.median(xs)) / W)
        # colour along the path and of the start
        px = rgb[ys, xs].astype(np.float32)
        sat = px.max(1) - px.min(1)
        grp = colour_group(rgb[ys, xs])
        f.update(grey=px.mean(1).mean() / 255, sat_med=np.median(sat), rgb_std=px.std(0).mean(),
                 sat_std=sat.std(), ink_share=(grp > 0).mean(),
                 grp_agree=(grp == np.bincount(grp, minlength=8)[1:].argmax() + 1).mean(),
                 start_sat=float(c.start.colour.max() - c.start.colour.min()),
                 start_grey=float(c.start.colour.mean()) / 255)
        # style and direction maps along the path
        if style is not None:
            s = style[ys, xs].astype(np.float32).mean(0) / 255
            f.update(style_solid=s[0], style_dashed=s[1], style_dotted=s[2])
        else:
            f.update(style_solid=np.nan, style_dashed=np.nan, style_dotted=np.nan)
        if direction is not None:
            h = (1 - direction[ys, xs, 0].astype(np.float32) / 127) / 2
            f.update(dir_side=h.mean())
        else:
            f.update(dir_side=np.nan)
        # grid lines and tracks, on a sample of the path
        k = np.unique(np.linspace(0, n - 1, min(n, SAMPLES)).astype(int))
        sy, sx = ys[k], xs[k]
        vline, hline = _line_share(rgb, sy, sx, 0), _line_share(rgb, sy, sx, 1)
        inside, dist, tw, rel, ntr = _track_stats(bands, sy, sx)
        f.update(vline_med=np.median(vline), vline_hi=(vline > 0.9).mean(), hline_med=np.median(hline),
                 hline_hi=(hline > 0.9).mean(), outside_tracks=_nanstat(lambda v: 1 - np.nanmean(v), inside),
                 border_med=_nanstat(np.nanmedian, dist), border_min=_nanstat(np.nanmin, dist),
                 border_near=_nanstat(lambda v: np.nanmean(v <= 8), dist), track_w=_nanstat(np.nanmedian, tw),
                 track_rel=_nanstat(np.nanmedian, rel), n_tracks=_nanstat(np.nanmedian, ntr))
        # neighbours
        f.update(ov_any=ov_any[i], ov_longer=ov_long[i], ov_stage4=ov_s4[i], ov_count=ov_n[i])
        rows.append(f)
    return pd.DataFrame(rows).astype(np.float32)
