"""Stage 4 candidates: trace every start of a well with the Viterbi kernel, drop repeats, keep the curves the
selection rule keeps. See docs/stages/4-path-finder-design.md.

Per round: starts of the ink not yet covered (`find_starts`), top to bottom; a start outside every track, or on pixels
covered by a curve with the same key, is skipped. Each trace covers COVER px either side of its "on" rows for new
starts; a trace long enough to be selected also covers them for its key: later traces of that key see them as paper,
so they do not follow a traced curve again. A trace runs over WINDOW rows,
then 4x as many while its path has not ended inside the window. Then a
candidate is dropped when at least CONTAIN of its "on" rows lie within NEAR px of a longer candidate with the same key.
The key is the start's colour group when gamma_c > 0 and its style when gamma_s > 0 (else every candidate shares it),
so curves of a bundle survive only when a term can tell them apart. Selection is postprocess.py's rule.
"""
from dataclasses import dataclass

import numpy as np
from numba import njit
from skimage.measure import approximate_polygon

from .starts import N_STYLES, find_starts
from .viterbi import pixel_cost, trace

MIN_TRACK, MIN_TRACK_PER_ROW, MAX_CURVES = 2400, 0.25, 300   # as the baseline: postprocess.py with --set 0.25
NEAR = 4            # px: the metric's tolerance
COVER = 8           # px either side of a traced curve that later starts and traces of the same key treat as covered
WINDOW = 512        # rows traced at first; x4 while the path has not ended inside the window (speed only:
                    # the path is the same, the sweep stops g_max rows after its best end)
CONTAIN = 0.9       # share of a candidate's "on" rows near a longer one, at or above which it is a repeat
XNEAR = 0.0         # px: the same test across keys (colour groups, styles), tighter than NEAR because real neighbours
                    # run a median 2.8 px apart and only 0.2 % closer than 1.5 px; 0: off. With one key (gamma_c and
                    # gamma_s 0, the default) the same-key test at NEAR already covers it, so it changes nothing there
TRACK_PAD = 20      # px either side of the start's track
SIMPLIFY = 1.0
SPIKE_THR = 128     # curve-map value of ink when following a spike sideways from the path
SPIKE_MIN = 5       # px beyond the path before a run of ink is a spike (a line is ~3 px wide)
SPIKE_SHED = (10, 20, 40, 80, 160, 0)    # px of reach a spike needs to stay when a curve is over MAX_TRAVEL (0: none)
MAX_TRAVEL = 1.8e6   # px of travel per curve: the metric rejects a submission holding a curve over 2,000,000
MAX_POINTS = 4_500_000   # vertices per well: the metric rejects a submission holding a well over 5,000,000
SPIKE_MAX = 400     # px: a longer run is taken for something else (a grid line, another curve)      # px: approximate_polygon tolerance
SAT_REF = 50.0      # RGB chroma (max - min) at which ink counts as fully coloured (as starts.colour_group)
# Track 2D: the instance embedding of stage 3 (r34_full_e and later), every part off until a Terms weight turns it on
EMB_RUN = 200       # rows: the second pass's reference is the mean embedding of the path's last EMB_RUN rows
EMB_PASSES = 2      # 1: the start's embedding all the way down; 2: then once more against the first path's running mean
EMB_ANCHOR = 6      # px: the start's embedding is the mean over the box of this half-size below its top pixel
EMB_GATE = 1.125    # embedding distance (0.75 of the loss's delta_d 1.5) above which ending a gap costs Terms.gate
EMB_FREE = 1.125    # distance the w_e term does not charge (a hinge, as the loss's pull): costs are relative to
                    # stopping, so a charge on a curve's own spread (pseudo noise alone is about 1.0) ends every trace
EMB_SAME = 1.5      # a near-duplicate (same key, NEAR, CONTAIN) is a repeat only if the two mean embeddings are closer
MULT_THR = 128      # multiplicity map (255 p) at or above which ink is shared: a traced curve does not cover it


@dataclass
class Terms:
    gamma_s: float = 0.0     # style mismatch
    gamma_c: float = 0.0     # colour mismatch, per RGB unit (0 on bilevel and unknown modes)
    alpha: float = 0.4       # sideways moves cheaper on sideways ink (direction map); +0.011 on all 84 b12 wells
    alpha_ink: float = 0.9   # sideways moves cheaper across ink in the row: lam (1 - alpha_ink p / 255)
    border: float = 0.0      # cost of crossing a track edge
    w_e: float = 0.0         # track 2D: cost per unit of embedding distance beyond EMB_FREE from the reference (0: off)
    gate: float = 0.0        # track 2D: cost of ending a gap where the embedding is over EMB_GATE from it (0: off)
    share: float = 0.0       # track 2D: > 0 lets later traces through ink the multiplicity map calls shared (0: off)


class Embeddings:
    """A well's instance embedding as stage 3 writes it: one (D,) vector per pixel of the mask, stored sparse.
    idx: (N,) int64 flat index y W + x, sorted; e: (N, D) float. Pixels off the mask have no vector."""

    def __init__(self, idx, e, H, W):
        self.idx, self.e, self.H, self.W = np.asarray(idx, np.int64), np.asarray(e, np.float32), H, W

    def at(self, ys, xs):
        """(len, D) vectors at the points, NaN rows where a pixel has none."""
        f = np.asarray(ys, np.int64) * self.W + np.asarray(xs, np.int64)
        i = np.minimum(np.searchsorted(self.idx, f), len(self.idx) - 1)
        out = np.full((len(f), self.e.shape[1]), np.nan, np.float32)
        hit = self.idx[i] == f if len(self.idx) else np.zeros(len(f), bool)
        out[hit] = self.e[i[hit]]
        return out

    def window(self, y0, y1, x0, x1):
        """Local rows, local columns and vectors of the pixels in rows [y0, y1), columns [x0, x1)."""
        lo, hi = np.searchsorted(self.idx, [y0 * self.W, y1 * self.W])
        f = self.idx[lo:hi]
        ys, xs = f // self.W, f % self.W
        k = (xs >= x0) & (xs < x1)
        return (ys[k] - y0).astype(np.int64), (xs[k] - x0).astype(np.int64), self.e[lo:hi][k]

    def anchor(self, y, x, avoid=(), half=None):
        """The start's identity, from the vectors in the box [y, y + 2 half] x [x - half, x + half] (None if empty):
        the one nearest the start pixel, averaged with every vector within EMB_GATE of it. With `avoid` (the mean vectors of curves already traced through here), the box's vector farthest from all of
        them picks the identity, and the mean is over the vectors within EMB_GATE of it: in ink two curves share,
        the second start then takes the curve not traced yet. None if every vector is within EMB_SAME of one."""
        h = EMB_ANCHOR if half is None else half
        r, c, v = self.window(y, min(self.H, y + 2 * h + 1), max(0, x - h), min(self.W, x + h + 1))
        if not len(v):
            return None
        avoid = [a for a in avoid if a is not None]
        if avoid:
            far = np.min([np.linalg.norm(v - a, axis=1) for a in avoid], axis=0)
            if far.max() < EMB_SAME:
                return None
            pick = v[np.argmax(far)]
        else:                                          # the vector nearest the start pixel: commit to one curve
            pick = v[np.argmin(r ** 2 + (c + max(0, x - h) - x) ** 2)]
        return v[np.linalg.norm(v - pick, axis=1) <= EMB_GATE].mean(0)

    def distance(self, y0, y1, x0, x1, ref):
        """(n, w) float32: distance of each pixel's vector from ref ((D,), or (n, D) per row); 0 without a vector.
        Also the (n, w) bool of pixels with a vector."""
        n, w = y1 - y0, x1 - x0
        d, has = np.zeros((n, w), np.float32), np.zeros((n, w), bool)
        r, c, v = self.window(y0, y1, x0, x1)
        if len(v):
            ref = np.asarray(ref, np.float32)
            d[r, c] = np.linalg.norm(v - (ref[r] if ref.ndim == 2 else ref), axis=1)
            has[r, c] = True
        return d, has


def running_ref(emb, path, x_off, anchor, n_rows, run=None):
    """(n_rows, D) reference per row of a window starting at path.y0: the mean of the path's vectors over its previous
    `run` "on" rows (causal), the anchor before the first; past the path's end, its last mean."""
    run = EMB_RUN if run is None else run
    D = emb.e.shape[1]
    ref = np.empty((n_rows, D), np.float32)
    ref[:] = anchor
    ys = np.flatnonzero(path.on)
    if not len(ys):
        return ref
    v = emb.at(path.y0 + ys, path.xs[ys] + x_off)
    ok = ~np.isnan(v[:, 0])
    ys, v = ys[ok], v[ok]
    if not len(ys):
        return ref
    cs = np.vstack([np.zeros((1, D), np.float64), np.cumsum(v, 0, dtype=np.float64)])
    rows = np.arange(n_rows)
    hi = np.searchsorted(ys, rows)                     # vectors strictly above each row
    lo = np.searchsorted(ys, rows - run)
    cnt = (hi - lo)[:, None]
    mean = (cs[hi] - cs[lo]) / np.maximum(cnt, 1)
    has = cnt[:, 0] > 0
    ref[has] = mean[has]
    past = rows > ys[-1]
    if past.any():                                     # after the path ends: its last running mean
        lo_last = np.searchsorted(ys, ys[-1] - run + 1)
        ref[past] = (cs[len(ys)] - cs[lo_last]) / max(1, len(ys) - lo_last)
    return ref


def track_columns(bands, y, x, W, pad=TRACK_PAD):
    """[x0, x1) of the track holding (x, y), widened by pad; the whole width without a track there."""
    for b in bands or []:
        if b["y0"] <= y < b["y1"]:
            for left, right in b["tracks"]:
                if left - pad <= x <= right + pad:
                    return max(0, int(left) - pad), min(W, int(right) + pad + 1)
    return 0, W


def in_tracks(bands, y, x, pad=TRACK_PAD):
    """False only when the well has tracks in this band and (x, y) is outside all of them (+pad)."""
    for b in bands or []:
        if b["y0"] <= y < b["y1"]:
            return not b["tracks"] or any(left - pad <= x <= right + pad for left, right in b["tracks"])
    return True


@njit(cache=True)
def _spike_tips(p, ys, xs, thr, lo, hi):
    """Per row: the far ends of the row's ink run through (xs[i], ys[i])."""
    H, W = p.shape
    left = xs.copy()
    right = xs.copy()
    for i in range(len(ys)):
        y, x = ys[i], xs[i]
        for step in (-1, 1):
            c = x
            while 0 <= c + step < W and abs(c + step - x) <= hi:
                if p[y, c + step] < thr:
                    break
                c += step
            if abs(c - x) >= lo and abs(c - x) <= hi:
                if step < 0:
                    left[i] = c
                else:
                    right[i] = c
    return left, right


SIDE_FLOOR = 0.05   # of lam: the sideways cost never reaches 0, however cheap ink and direction make it
_LEVELS = np.arange(256, dtype=np.uint8)


def colour_cost(rgb, c_star, terms):
    """gamma_c times the colour mismatch between each pixel and the start's ink, in [0, gamma_c]: brightness plays
    no part. Two terms, each a mismatch of a property worth matching on:

      chroma   |w - w*|            w = min(sat, SAT_REF) / SAT_REF, sat = max - min of the channels
      hue      min(w, w*) * d      d in [0, 1], the distance between the chroma-normalised opponent channels,
                                   trusted only as far as both colours actually have a hue

    Why not the Euclidean RGB distance it replaces: that one ran 0 to 441, so `gamma_c` had to be tiny and a single
    dark or pale pixel could still outweigh the curve evidence, and its biggest values were for pixels of the SAME
    ink seen lighter (anti-aliased edges) or darker (overprinted crossings) -- exactly the pixels a trace must cross.
    Measured, it cost -0.066 on the 24 bilevel/palette wells. This one is bounded by 1 and is flat in brightness.

    It matters because of where the score is actually lost: curves run a median 2.8 px apart with 4 px ink, so their
    strokes merge into one blob no mask can split, and 76 % of the merged pairs differ only in ink colour."""
    px = rgb.astype(np.float32, copy=False)
    mx, mn = px.max(-1), px.min(-1)
    sat = mx - mn
    w = np.minimum(sat, np.float32(SAT_REF)) * np.float32(1 / SAT_REF)

    c = np.asarray(c_star, np.float32)
    sat_s = float(c.max() - c.min())
    w_s = np.float32(min(sat_s, SAT_REF) / SAT_REF)

    cost = np.abs(w - w_s)                                  # chroma mismatch: grey ink against coloured ink
    if sat_s > 0:
        a_s = np.float32((c[0] - c[1]) / sat_s)             # the start's chroma-normalised opponent channels
        b_s = np.float32((c[1] - c[2]) / sat_s)
        inv = np.float32(1) / np.maximum(sat, np.float32(1e-3))
        d = np.abs((px[..., 0] - px[..., 1]) * inv - a_s)
        d += np.abs((px[..., 1] - px[..., 2]) * inv - b_s)
        d *= np.float32(0.5)
        np.minimum(d, np.float32(1), out=d)
        d *= np.minimum(w, w_s)                             # no hue evidence where either colour is grey
        cost += d
    cost *= np.float32(terms.gamma_c)
    return cost


def unary_for(p, rgb, style, start, params, terms, mode):
    """Pixel cost of a window for the curve from `start`: -log p (relative to stopping), plus gamma_s times the L1
    distance of the style map (/255) from the start's style, plus `colour_cost` against the start's ink. No colour
    term on bilevel ("1") or unknown modes: the scan carries no colour there."""
    u = pixel_cost(_LEVELS, params)[p]                 # p is uint8: a lookup, one pass
    if terms.gamma_s > 0 and style is not None and start.style is not None:
        s_star = np.asarray(start.style, np.float32)
        u += np.float32(terms.gamma_s) * np.abs(style / np.float32(255) - s_star).sum(-1)
    if terms.gamma_c > 0 and mode not in ("1", None) and start.colour is not None:
        u += colour_cost(rgb, start.colour, terms)
    return u.astype(np.float32, copy=False)


def side_for(p, direction, params, terms):
    """Cost of one px sideways: lam (1 - alpha_ink p/255 - alpha h), h = p/255 (1 - cos 2theta)/2 the horizontal ink
    (direction[..., 0] / 127 is cos 2theta), floored at SIDE_FLOOR lam."""
    if terms.alpha > 0 and direction is not None:
        # two float32 windows, built in place: this is every production trace's path (alpha defaults to 0.4), on the
        # same hot path where full-height cost arrays once reached 44.8 GB
        q = np.multiply(p, np.float32(1 / 255), dtype=np.float32)            # the ink share
        h = np.multiply(direction[..., 0], np.float32(-terms.alpha / (2 * 127)), dtype=np.float32)
        h += np.float32(terms.alpha / 2)               # alpha/2 (1 - cos 2theta): the horizontal share
        h *= q                                         # ... scaled by the ink
        q *= np.float32(terms.alpha_ink)
        h += q                                         # alpha_ink q + alpha h
        np.subtract(np.float32(1), h, out=h)
        np.maximum(h, np.float32(SIDE_FLOOR), out=h)
        h *= np.float32(params.lam)
        return h
    lut = np.float32(params.lam) * np.maximum(1 - np.float32(terms.alpha_ink) * _LEVELS / np.float32(255),
                                              np.float32(SIDE_FLOOR))
    return lut.astype(np.float32)[p]                   # a function of p alone: a lookup, one pass


def _split_travel(points, cap):
    """Split one curve into pieces whose travel each fits `cap`, so no piece can be rejected by the scorer. Pieces are
    contiguous (each begins at the last point of the one before) and a gap (None) always starts a new one, as it does
    for the metric. A single simplified segment longer than `cap` is subdivided along its length."""
    pieces, cur, t, prev = [], [], 0.0, None
    for q in points:
        if q is None:
            if len(cur) > 1:
                pieces.append(cur)
            cur, t, prev = [], 0.0, None
            continue
        if prev is None:
            cur, t, prev = [q], 0.0, q
            continue
        (x0, y0), (x1, y1) = prev, q
        step = abs(x1 - x0) + abs(y1 - y0)
        n = max(1, int(np.ceil(step / cap)))           # each sub-step is then at most cap long
        for i in range(1, n + 1):
            r = (int(round(x0 + (x1 - x0) * i / n)), int(round(y0 + (y1 - y0) * i / n)))
            seg = abs(r[0] - cur[-1][0]) + abs(r[1] - cur[-1][1])
            if t + seg > cap and len(cur) > 1:
                pieces.append(cur)
                cur, t = [cur[-1]], 0.0
                seg = abs(r[0] - cur[-1][0]) + abs(r[1] - cur[-1][1])
            cur.append(r)
            t += seg
        prev = q
    if len(cur) > 1:
        pieces.append(cur)
    return pieces


def _travel(points):
    """Total |dx| + |dy| along the points, gaps (None) not counted."""
    t, prev = 0.0, None
    for q in points:
        if q is None:
            prev = None
            continue
        if prev is not None:
            t += abs(q[0] - prev[0]) + abs(q[1] - prev[1])
        prev = q
    return t


def path_to_points(path, x_off, g_null, p=None, min_reach=0):
    """[x, y] int points in scan pixels; hidden runs of at least g_null rows become None, shorter ones are left out (the
    scorer joins the points either side). With p, the sideways spikes the path skips (one x per row cannot go out and
    back) are added as detours to their tips."""
    on, xs = path.on, path.xs
    if p is not None:
        ys_on = (path.y0 + np.flatnonzero(on)).astype(np.int64)
        x_on = (xs[on] + x_off).astype(np.int64)
        left, right = _spike_tips(p, ys_on, x_on, SPIKE_THR, max(SPIKE_MIN, min_reach), SPIKE_MAX)
        tip = {int(y): (int(l), int(r)) for y, l, r in zip(ys_on, left, right)}
    out, piece, hidden = [], [], 0

    def flush():
        if piece:
            a = np.asarray(piece, float)
            out.extend([[int(round(px)), int(round(py))] for px, py in approximate_polygon(a, SIMPLIFY)])

    for i in range(len(xs)):
        if not on[i]:
            hidden += 1
            continue
        if hidden >= g_null and piece:
            flush()
            out.append(None)
            piece = []
        hidden = 0
        x, y = xs[i] + x_off, path.y0 + i
        piece.append((x, y))
        if p is not None:
            for t in tip[y]:
                if t != x:
                    piece.extend([(t, y), (x, y)])
    flush()
    return out


def _rows(path, x_off, H):
    """Full-height int32 column per scan row of the path's "on" rows, -10**6 elsewhere."""
    r = np.full(H, -10 ** 6, np.int32)
    ys = path.y0 + np.flatnonzero(path.on)
    r[ys] = path.xs[path.on] + x_off
    return r


def _key(start, terms, styled):
    g = start.group // N_STYLES if styled else start.group
    s = start.group % N_STYLES if styled else 0
    return (g if terms.gamma_c > 0 else 0, s if styled else 0)


def _emit(final, p, g_null, floor):
    """One curve per surviving path. `floor` is the shallowest detour kept (None: no detours). Each curve is then held
    under MAX_TRAVEL by shedding its shallowest spikes, and split if even a bare path is over: one curve past the
    scorer's length limit rejects the whole submission, so this is a hard invariant, not a preference."""
    out = []
    for _, path, x0, _ in final:
        c = path_to_points(path, x0, g_null, None if floor is None else p, floor or 0)
        for reach in SPIKE_SHED:                       # over the cap: shed the shallowest spikes, deepest last
            if _travel(c) <= MAX_TRAVEL:
                break
            c = path_to_points(path, x0, g_null, p if reach else None, reach)
        out.extend([c] if _travel(c) <= MAX_TRAVEL else _split_travel(c, MAX_TRAVEL))
    return out[:MAX_CURVES]


def min_track_of(H):
    """The selection rule's shortest kept path ("on" rows) for a well H rows tall."""
    return min(MIN_TRACK, MIN_TRACK_PER_ROW * H) if MIN_TRACK_PER_ROW > 0 else MIN_TRACK


def decode_well(p, rgb, style, direction, bands, mode, params, terms, rounds=3, emb=None, mult=None):
    """Curves of one well, longest first: a list of lists of [x, y] / None. p (H, W) uint8; rgb (H, W, 3) uint8;
    style (H, W, 3) uint8 or None; direction (H, W, 2) int8 or None; bands: the well's tracks.json list or None;
    emb: Embeddings or None; mult: (H, W) uint8 multiplicity map or None (track 2D, used only with its Terms on)."""
    H = p.shape[0]
    kept = trace_well(p, rgb, style, direction, bands, mode, params, terms, rounds, emb, mult)
    final = [f[:4] for f in dedupe(kept, H, min_track_of(H), same_of(terms, emb))]
    for floor in (0, *SPIKE_SHED[:-1], None):          # the well is over MAX_POINTS: shed the shallowest spikes
        out = _emit(final, p, params.g_null, floor)    # everywhere, deepest last; None drops every detour
        if sum(len(c) for c in out) <= MAX_POINTS:
            break
    while len(out) > 1 and sum(len(c) for c in out) > MAX_POINTS:
        out.pop()                                      # bare paths alone exceed it: drop the shortest curves
    return out


def same_of(terms, emb):
    """EMB_SAME when track 2D's ink sharing is on with embeddings, else None (the repeat test ignores embeddings)."""
    return EMB_SAME if emb is not None and terms.share > 0 else None


def _differ(a, b, same):
    """Two paths whose mean embeddings are at least `same` apart: different curves, however close."""
    return same is not None and a.emb is not None and b.emb is not None and np.linalg.norm(a.emb - b.emb) >= same


def dedupe(kept, H, min_on, same=None):
    """Traces with at least min_on "on" rows, longest first, without repeats (at least CONTAIN of a trace's "on"
    rows within NEAR px of a longer one with the same key, or within XNEAR px of one with any key):
    [(key, path, x0, rows, start, x1)]. A repeat is judged
    against longer traces only, so lowering min_on adds traces after the ones kept at a higher min_on and never
    changes those: stage 4's curves are exactly the pool's traces with at least min_track rows. With `same`, two
    traces whose mean embeddings are at least `same` apart are never repeats (track 2D)."""
    long = sorted((t for t in kept if t[1].on.sum() >= min_on), key=lambda t: -int(t[1].on.sum()))
    final = []
    for key, path, x0, start, x1 in long:
        rows = _rows(path, x0, H)
        ys = np.flatnonzero(rows >= 0)
        if any(np.mean(np.abs(f[3][ys] - rows[ys]) <= (NEAR if f[0] == key else XNEAR)) >= CONTAIN
               for f in final if (f[0] == key or XNEAR > 0) and not _differ(f[1], path, same)):
            continue
        final.append((key, path, x0, rows, start, x1))
    return final


def trace_well(p, rgb, style, direction, bands, mode, params, terms, rounds=3, emb=None, mult=None):
    """Every trace of a well, in tracing order: [(key, path, x0, start, x1)], x0:x1 the columns traced in.
    Track 2D (emb, mult, Terms w_e / gate / share): see `_trace_start`."""
    H, W = p.shape
    use_emb = emb is not None and terms.w_e > 0
    shared = mult is not None and terms.share > 0
    min_track = min_track_of(H)
    styled = style is not None and terms.gamma_s > 0
    covered = np.zeros((H, W), bool)                   # any key: where no new start is looked for
    cov = {}                                           # key -> (H, W) bool: covered for that key
    paper = np.float32(pixel_cost(np.zeros(1, np.uint8), params)[0])
    kept = []                                          # (key, path, x_off)
    for _ in range(rounds):
        starts = find_starts(p, rgb, style if styled else None, covered)
        traced = 0
        for s in starts:
            key = _key(s, terms, styled)
            if (key in cov and cov[key][s.y, s.x]) or not in_tracks(bands, s.y, s.x):
                continue
            x0, x1 = track_columns(bands, s.y, s.x, W)
            anchor = None
            if use_emb:
                near = [k[1].emb for k in kept if _passes(k[1], k[2], s.y, s.x)] if shared else []
                anchor = emb.anchor(s.y, s.x, near)
                if anchor is None and near:            # every curve here is traced already
                    continue
            path = _trace_start(p, rgb, style if styled else None, direction, s, key, cov, x0, x1, mode, params,
                                terms, paper, emb, None if anchor is None else (lambda n: anchor))
            if anchor is not None and EMB_PASSES >= 2:
                first = path
                path = _trace_start(p, rgb, style if styled else None, direction, s, key, cov, x0, x1, mode,
                                    params, terms, paper, emb, lambda n: running_ref(emb, first, x0, anchor, n))
            if emb is not None and (use_emb or shared):
                on = np.flatnonzero(path.on)
                v = emb.at(path.y0 + on, path.xs[on] + x0)
                v = v[~np.isnan(v[:, 0])]
                path.emb = v.mean(0) if len(v) else None
            kept.append((key, path, x0, s, x1))
            traced += 1
            ys = path.y0 + np.flatnonzero(path.on)
            xc = path.xs[path.on] + x0
            m = cov.setdefault(key, np.zeros((H, W), bool)) if len(ys) >= min_track else None
            for dx in range(-COVER, COVER + 1):
                xs = np.clip(xc + dx, 0, W - 1)
                yk = ys
                if shared:                             # ink two curves share stays open for the second one
                    k = mult[ys, xs] < MULT_THR
                    yk, xs = ys[k], xs[k]
                covered[yk, xs] = True
                if m is not None:
                    m[yk, xs] = True
        if not traced:
            break
    return kept


def _passes(path, x_off, y, x):
    """The path is "on" within COVER px of (x, y)."""
    i = y - path.y0
    return 0 <= i < len(path.xs) and path.on[i] and abs(int(path.xs[i]) + x_off - x) <= COVER


def _trace_start(p, rgb, style, direction, s, key, cov, x0, x1, mode, params, terms, paper, emb=None, ref_of=None):
    """One trace from start s over columns [x0, x1). It runs over WINDOW rows, then 4x as many while the path has not
    ended inside the window (speed only: the path is the same). With ref_of (n -> the (D,) or (n, D) reference of a
    window of n rows), track 2D adds w_e times each pixel's embedding distance from the reference, beyond EMB_FREE,
    to its cost and,
    with Terms.gate, `gate` to ending a gap on a pixel over EMB_GATE from it."""
    H = p.shape[0]
    n = WINDOW
    while True:
        # costs of this window only: full-height arrays kept per column range grew with every change of track
        # borders down the well (fb5d9590: 98 bands, 44.8 GB)
        y1 = min(H, s.y + n)
        win = p[s.y:y1, x0:x1]
        unary = unary_for(win, rgb[s.y:y1, x0:x1], None if style is None else style[s.y:y1, x0:x1], s, params,
                          terms, mode)
        side = side_for(win, None if direction is None else direction[s.y:y1, x0:x1], params, terms)
        leave = None
        if ref_of is not None:
            d, has = emb.distance(s.y, y1, x0, x1, ref_of(y1 - s.y))
            unary += np.float32(terms.w_e) * np.maximum(d - np.float32(EMB_FREE), np.float32(0))
            if terms.gate > 0:
                leave = np.where(has & (d > EMB_GATE), np.float32(terms.gate), np.float32(0)).astype(np.float32)
        if key in cov:
            unary[cov[key][s.y:y1, x0:x1]] = paper
        path = trace(unary, side, s.y, s.x - x0, params, leave)
        if y1 == H or s.y + len(path.xs) - 1 + params.g_max < y1 - 1:
            return path
        n *= 4


@dataclass
class Candidate:
    """One curve stage 5 may choose. `curves` is what is written if it is chosen: one curve, or several pieces when
    the path is over MAX_TRAVEL. ys, xs: scan row and column of every "on" row of the path."""
    curves: list
    ys: np.ndarray
    xs: np.ndarray
    y0: int                    # first row of the path
    on: np.ndarray             # bool per path row (False: hidden)
    cost: float
    key: tuple
    start: object              # starts.Start
    cols: tuple                # (x0, x1): the columns it was traced in
    stage4: bool               # at least min_track "on" rows: stage 4's rule keeps it


POOL_MIN_ON = 200   # "on" rows: a shorter trace is not a candidate (stage 5's "very short" rule)


def candidate_pool(p, rgb, style, direction, bands, mode, params, terms, rounds=3, min_on=POOL_MIN_ON, emb=None,
                   mult=None):
    """Stage 5's candidates: every trace of at least min_on "on" rows that is not a repeat, longest first. Tracing is
    stage 4's exactly, so the candidates with `stage4` set are decode_well's curves (before its MAX_POINTS budget,
    which the selection applies to the curves it keeps)."""
    H = p.shape[0]
    min_track = min_track_of(H)
    out = []
    for key, path, x0, rows, start, x1 in dedupe(trace_well(p, rgb, style, direction, bands, mode, params, terms,
                                                            rounds, emb, mult), H, min(min_on, min_track),
                                                 same_of(terms, emb)):
        ys = np.flatnonzero(rows >= 0).astype(np.int32)
        out.append(Candidate(curves=_emit([(key, path, x0, rows)], p, params.g_null, 0), ys=ys, xs=rows[ys],
                             y0=int(path.y0), on=path.on, cost=float(path.cost), key=key, start=start,
                             cols=(int(x0), int(x1)), stage4=bool(len(ys) >= min_track)))
    return out
