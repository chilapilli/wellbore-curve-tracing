"""Post-processing rules on a stage-4 output: curves = [[x, y] | None, ...] per curve, as written to the submission.

Every rule takes the curves (and, where it needs one, a quality per curve: higher is better; default the number of
rows a curve covers) and returns new curves. Nothing here reads images or maps, so any rule can run at test time on
predict_test.py's output.

  dedupe(curves, px, frac)        drop a curve that stays within px of a better one on >= frac of the shared rows
  trim(curves, px, min_run)       cut out of a curve the runs (>= min_run rows) where it doubles a better curve
  join(curves, ...)               write two curves that continue each other as ONE curve with a null between
  bridge(curves, gap_max, dx_max) replace a null by a straight line when the gap is short and the ends line up
"""
import numpy as np


# ----------------------------------------------------------------------------------------------- geometry helpers
def pieces(curve):
    """The curve's null-separated pieces as float arrays (n, 2)."""
    out, cur = [], []
    for q in curve:
        if q is None:
            if cur:
                out.append(np.asarray(cur, float))
            cur = []
        else:
            cur.append(q)
    if cur:
        out.append(np.asarray(cur, float))
    return out


def profile(curve):
    """(ys, xs): one x per covered row (int rows, ascending). A row holding points takes their median (sideways
    detours zig-zag either side of the path); a row between two points is interpolated along the segment."""
    ys, xs, iy, ix = [], [], [], []
    for a in pieces(curve):
        y, x = np.rint(a[:, 1]).astype(int), a[:, 0]
        ys.append(y)
        xs.append(x)
        for k in np.flatnonzero(np.diff(y) > 1):
            y0, y1 = y[k], y[k + 1]
            r = np.arange(y0 + 1, y1)
            iy.append(r)
            ix.append(x[k] + (x[k + 1] - x[k]) * (r - y0) / (y1 - y0))
    if not ys:
        return np.zeros(0, int), np.zeros(0)
    ys, xs = np.concatenate(ys), np.concatenate(xs)
    o = np.lexsort((xs, ys))
    ys, xs = ys[o], xs[o]
    uy, start, cnt = np.unique(ys, return_index=True, return_counts=True)
    lo = xs[start + (cnt - 1) // 2]
    hi = xs[start + cnt // 2]
    ux = (lo + hi) / 2
    if iy:
        iy, ix = np.concatenate(iy), np.concatenate(ix)
        keep = ~np.isin(iy, uy)
        uy, ux = np.concatenate([uy, iy[keep]]), np.concatenate([ux, ix[keep]])
        iy2, first = np.unique(uy, return_index=True)
        uy, ux = iy2, ux[first]
    return uy, ux


def rows_quality(curves, prof=None):
    return [len(p[0]) for p in (prof or [profile(c) for c in curves])]


# ----------------------------------------------------------------------------------------------- a. duplicates
def dedupe(curves, quality=None, styles=None, px=4, frac=0.7, denom="shared", min_shared=100, prof=None):
    """Best first; a curve is dropped if, against a kept curve of the same style, at least `frac` of the shared rows
    (denom='shared') or of its own rows (denom='own') are within px, with at least min_shared shared rows."""
    prof = prof or [profile(c) for c in curves]
    q = rows_quality(curves, prof) if quality is None else quality
    order = np.argsort(-np.asarray(q, float), kind="stable")
    kept = []
    for i in order:
        yi, xi = prof[i]
        dup = False
        for j in kept:
            if styles is not None and styles[i] != styles[j]:
                continue
            yj, xj = prof[j]
            common, ci, cj = np.intersect1d(yi, yj, assume_unique=True, return_indices=True)
            if len(common) < min_shared:
                continue
            near = (np.abs(xi[ci] - xj[cj]) <= px).sum()
            if near >= frac * (len(common) if denom == "shared" else len(yi)):
                dup = True
                break
        if not dup:
            kept.append(i)
    keep = set(kept)
    return [c for k, c in enumerate(curves) if k in keep]


# ----------------------------------------------------------------------------------------------- a2. local trim
def _runs(mask):
    e = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return list(zip(e[::2], e[1::2]))


def densify(curve):
    """One point per covered row along every downward segment (detours kept), so rows can be cut anywhere."""
    out = []
    for a in pieces(curve):
        if out:
            out.append(None)
        pts = [a[0]]
        for k in range(len(a) - 1):
            p0, p1 = a[k], a[k + 1]
            n = int(round(p1[1] - p0[1]))
            if n > 1:
                t = np.arange(1, n) / n
                pts.extend(np.column_stack([p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t]))
            pts.append(p1)
        out.extend([[int(round(x)), int(round(y))] for x, y in pts])
    return out


def cut_rows(curve, bad_rows):
    """The curve with every point on a row in bad_rows removed (a null where something was removed)."""
    bad = set(int(v) for v in bad_rows)
    out, gap = [], False
    for q in densify(curve):
        if q is None or q[1] in bad:
            gap = True
            continue
        if gap and out:
            out.append(None)
        gap = False
        out.append(q)
    # drop single-point pieces (the metric needs two points per part)
    res, cur = [], []
    for q in out + [None]:
        if q is None:
            if len(cur) >= 2:
                if res:
                    res.append(None)
                res.extend(cur)
            cur = []
        else:
            cur.append(q)
    return res


def trim(curves, quality=None, styles=None, px=4, min_run=50, min_left=50, prof=None):
    """Best first; from each curve remove the runs of >= min_run rows where it lies within px of a better curve
    (same style, if styles are given). A curve left with under min_left rows is dropped."""
    prof = prof or [profile(c) for c in curves]
    q = rows_quality(curves, prof) if quality is None else quality
    order = np.argsort(-np.asarray(q, float), kind="stable")
    out = {}
    done = []
    for i in order:
        yi, xi = prof[i]
        near = np.zeros(len(yi), bool)
        for j in done:
            if styles is not None and styles[i] != styles[j]:
                continue
            yj, xj = prof[j]
            common, ci, cj = np.intersect1d(yi, yj, assume_unique=True, return_indices=True)
            near[ci[np.abs(xi[ci] - xj[cj]) <= px]] = True
        bad = np.zeros(len(yi), bool)
        for a, b in _runs(near):
            if b - a >= min_run:
                bad[a:b] = True
        if bad.any():
            if (~bad).sum() < min_left:
                continue
            c = cut_rows(curves[i], yi[bad])
            if not c:
                continue
            out[i] = c
        else:
            out[i] = curves[i]
        done.append(i)
    return [out[k] for k in range(len(curves)) if k in out]


# ----------------------------------------------------------------------------------------------- b. join with nulls
def _end_fit(ys, xs, at_end, fit_rows):
    """(y, x, slope dx/dy) at the curve's end (at_end) or start, slope from the last/first fit_rows covered rows."""
    if at_end:
        sel = ys >= ys[-1] - fit_rows
        y, x = ys[-1], xs[-1]
    else:
        sel = ys <= ys[0] + fit_rows
        y, x = ys[0], xs[0]
    yy, xx = ys[sel], xs[sel]
    slope = np.polyfit(yy, xx, 1)[0] if len(yy) >= 5 and np.ptp(yy) > 0 else 0.0
    return y, x, slope


def join(curves, gap_max=600, lat_max=200, tol=4.0, fit_rows=100, overlap_max=0, both=True, prof=None):
    """Glue curve A's end to curve B's start (B starts below A's end, gap <= gap_max rows, |dx| <= lat_max) when the
    slope extrapolation of A's end lands within tol px of B's start (and, if both, B's backward extrapolation lands
    within tol of A's end). Glued curves are written as one curve with a null between (no line drawn: the metric
    never joins parts). Greedy by extrapolation error; each end used once; chains allowed."""
    prof = prof or [profile(c) for c in curves]
    ok = [len(p[0]) >= 2 for p in prof]
    ends = [(_end_fit(*p, True, fit_rows), _end_fit(*p, False, fit_rows)) if o else None for p, o in zip(prof, ok)]
    cand = []
    for a in range(len(curves)):
        if not ok[a]:
            continue
        (ya, xa, sa), _ = ends[a]
        for b in range(len(curves)):
            if b == a or not ok[b]:
                continue
            _, (yb, xb, sb) = ends[b]
            gap = yb - ya
            if gap < -overlap_max or gap > gap_max or abs(xb - xa) > lat_max:
                continue
            ea = abs(xa + sa * gap - xb)
            eb = abs(xb - sb * gap - xa)
            err = max(ea, eb) if both else ea
            if err <= tol:
                cand.append((err, a, b))
    cand.sort()
    nxt, prv = {}, {}
    for err, a, b in cand:
        if a in nxt or b in prv:
            continue
        # no cycles
        k = b
        while k in nxt:
            k = nxt[k]
        if k == a:
            continue
        nxt[a], prv[b] = b, a
    out = []
    for k in range(len(curves)):
        if k in prv:
            continue
        c, j = list(curves[k]), k
        while j in nxt:
            j = nxt[j]
            c = c + [None] + list(curves[j])
        out.append(c)
    return out


# ----------------------------------------------------------------------------------------------- d. bridge nulls
def bridge(curves, gap_max=60, dx_max=8):
    """Remove a null (draw the straight line across) when the hidden rows between the pieces are <= gap_max and the
    columns either side differ by <= dx_max."""
    out = []
    for c in curves:
        ps = pieces(c)
        if not ps:
            continue
        res = [ps[0].astype(int).tolist()]
        for a in ps[1:]:
            last = res[-1][-1]
            first = a[0]
            if 0 <= first[1] - last[1] <= gap_max and abs(first[0] - last[0]) <= dx_max:
                res[-1].extend(a.astype(int).tolist())
            else:
                res.append(a.astype(int).tolist())
        cur = []
        for k, r in enumerate(res):
            if k:
                cur.append(None)
            cur.extend(r)
        out.append(cur)
    return out


# ----------------------------------------------------------------------------------------------- c. emit threshold
def adaptive_threshold(scores, miss_ratio=0.6, scale=1.0, start=0.4, iters=20):
    """Keep threshold from the metric's arithmetic. A window scores S = 2 sum(F) / (nG + nP), so a curve that pairs
    with probability q at F helps iff q F > S / 2. Estimate the well's S from its own keep scores (expected pairs =
    sum of q over the kept curves, labels nG = pairs (1 + miss_ratio)); F cancels: thr = pairs / (nG + nP).
    Iterated to a fixed point. miss_ratio 0.6 = missed / pairs of the stage-4 reference (1.49 / 2.55)."""
    q = np.sort(np.nan_to_num(np.asarray(scores, float), nan=0.0))[::-1]
    thr = start
    for _ in range(iters):
        kept = q[q >= thr]
        pairs = kept.sum()
        n_g = max(pairs * (1 + miss_ratio), 1.0)
        new = scale * pairs / (n_g + len(kept)) if len(kept) else scale * 0.5 / 1.8   # nothing kept: S = 0.5
        if abs(new - thr) < 1e-4:
            break
        thr = new
    return thr
