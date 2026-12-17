"""Probability map -> curves. `curves_from_mask` is the host baseline (skeleton -> chains -> greedy linking), kept
as the reference so that improvements can be measured against it. One constant differs from the host: MIN_TRACK is
2,400, not 100 (HOST_MIN_TRACK); set MIN_TRACK = HOST_MIN_TRACK to get the host's output.
Two more fixes are off until set (pp_sweep.py / validate.py --set, viewer --set):
  MIN_TRACK_PER_ROW 0.25   on wells under 9,600 rows the MIN_TRACK cut is 1/4 of the height (short wells keep curves)
  JOIN_PX 10               no gap between consecutive pieces of a curve that end/start within 10 px
See docs/BASELINE_ANALYSIS.md (improvements 1 and 2)."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize

THRESHOLD = 0.15
MIN_LINK, MIN_TRACK, MAX_CURVES = 20, 2400, 300  # the metric accepts at most 300 curves per well
# MIN_TRACK: a linked curve with fewer mask pixels than this is dropped. Host: 100. 2,400 drops short fake curves
#   (grid pieces, border ticks): +0.052 on 60 val wells, +0.093 on 24 bilevel/palette (docs/BASELINE_ANALYSIS.md).
HOST_MIN_TRACK = 100
GAP_MAX, COL_MAX = 1500, 110                     # linking: largest gap (rows), largest colour distance
MIN_TRACK_PER_ROW = 0.0  # > 0: the MIN_TRACK cut is at most this x the well's height, so short wells keep curves
JOIN_PX = 0.0            # > 0: join a curve's consecutive pieces when the next starts within this many px of the last


def curves_from_mask(mask, image):
    H, W = mask.shape
    ys, xs = np.nonzero(skeletonize(mask))
    if len(ys) < MIN_LINK:
        return []
    key = ys.astype(np.int64) * W + xs
    n = len(key)
    edges = []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):   # 8-neighbourhood of every skeleton pixel
        ok = (xs + dx >= 0) & (xs + dx < W) & (ys + dy < H)
        nk = key[ok] + dy * W + dx
        pos = np.searchsorted(key, nk)
        pos[pos >= n] = n - 1
        hit = key[pos] == nk
        edges.append((np.flatnonzero(ok)[hit], pos[hit]))
    a = np.concatenate([e[0] for e in edges])
    b = np.concatenate([e[1] for e in edges])
    deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    ncomp, comp = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)
    nj = (deg[a] < 3) & (deg[b] < 3)                   # edges that do not touch a junction -> chains
    _, chain = connected_components(coo_matrix((np.ones(nj.sum(), np.int8), (a[nj], b[nj])), shape=(n, n)), directed=False)
    order = np.argsort(chain, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(chain[order])) + 1)
    size = np.bincount(comp)
    parts = {}
    for g in groups:
        if len(g) < 3 or deg[g[0]] >= 3 or size[comp[g[0]]] < MIN_LINK:
            continue
        pts = approximate_polygon(np.column_stack([xs[g], ys[g]]).astype(float), 1.0)
        if len(pts) >= 2:
            parts.setdefault(int(comp[g[0]]), []).append(pts)
    comps = np.array(sorted(parts))
    if len(comps) == 0:
        return []
    root = {int(c): int(c) for c in comps}

    def find_root(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    if len(comps) > 1:                                 # link: the end of a piece -> the start of another one below
        o = np.argsort(comp, kind="stable")
        sc = comp[o]
        st = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]])
        en = np.r_[st[1:], n] - 1
        first = dict(zip(sc[st].tolist(), o[st].tolist()))
        last = dict(zip(sc[st].tolist(), o[en].tolist()))
        fi = np.array([first[int(c)] for c in comps])
        la = np.array([last[int(c)] for c in comps])
        ty, tx, by, bx = ys[fi].astype(float), xs[fi].astype(float), ys[la].astype(float), xs[la].astype(float)
        colour = np.stack([np.bincount(comp, weights=image[ys, xs, k].astype(float), minlength=ncomp) / np.maximum(size, 1)
                           for k in range(3)], 1)[comps]
        by_top = np.argsort(ty)
        tys = ty[by_top]
        cand = []
        for i in range(len(comps)):
            js = by_top[np.searchsorted(tys, by[i] - 15):np.searchsorted(tys, by[i] + GAP_MAX, side="right")]
            js = js[js != i]
            if len(js) == 0:
                continue
            gap = np.maximum(ty[js] - by[i], 0)
            dx = np.abs(tx[js] - bx[i])
            cd = np.linalg.norm(colour[js] - colour[i], axis=1)
            m = (dx <= 12 + 0.06 * gap) & (cd <= COL_MAX)
            cand += [(d + 0.05 * g_ + 0.3 * c, i, int(j)) for j, g_, d, c in zip(js[m], gap[m], dx[m], cd[m])]
        cand.sort()
        has_next, has_prev = set(), set()
        for _, i, j in cand:                           # cheapest links first, one successor and one predecessor each
            if i in has_next or j in has_prev:
                continue
            ri, rj = find_root(int(comps[i])), find_root(int(comps[j]))
            if ri == rj:
                continue
            root[ri] = rj
            has_next.add(i)
            has_prev.add(j)
    tracks = {}
    for c in comps:
        tracks.setdefault(find_root(int(c)), []).append(int(c))
    min_track = min(MIN_TRACK, MIN_TRACK_PER_ROW * H) if MIN_TRACK_PER_ROW > 0 else MIN_TRACK
    items = sorted([(sum(int(size[c]) for c in v), v) for v in tracks.values() if sum(int(size[c]) for c in v) >= min_track],
                   key=lambda t: -t[0])
    out = []
    for _, v in items[:MAX_CURVES]:
        cur = []
        for c in v:
            for p in parts[c]:
                pts = np.rint(p).astype(int).tolist()    # whole pixels keep the file small
                # a gap (None) between pieces, unless the next one starts where the last ended: the metric scores the
                # parts of a curve separately and ignores parts under 50 px, so a gap at every fork loses them
                if cur and not (JOIN_PX > 0 and np.hypot(pts[0][0] - cur[-1][0], pts[0][1] - cur[-1][1]) <= JOIN_PX):
                    cur.append(None)
                cur += pts
        out.append(cur)
    return out
