"""Stage 4 kernel: the cheapest path of one candidate curve down the rows (Viterbi). See docs/stages/4-path-finder.md
and docs/stages/4-path-finder-design.md.

Two states per column and row: "on" the curve at x, or "hidden" at x (a gap: the ink is missing but the curve goes on).

  on[x]  = unary[r, x] + min( jump from any on[x'] of the last row,  leave a gap from hidden[x'], |x - x'| <= d_leave )
  hid[x] = g_stay + min( hid[x] of the last row (if its gap is under g_max rows),  on[x] of the last row + g_enter )
           (a gap begins only from a pixel with ink, and keeps its column)

The jump costs side[r, k] for every column k crossed (lam, or less where the ink runs sideways), capped at lam * cap,
and starts only from a pixel with ink; on paper a path moves at most 1 px per row. Two sweeps (left to right, right to left) give the exact minimum in O(W) per row (Felzenszwalb and Huttenlocher).
Leaving a gap costs g_leave + lam per px between the gap's column and the landing column.

Costs are relative to stopping: confident ink costs less than 0 (-log p + log p_ref), so a path ends at the cheapest
"on" state of any row. The sweep stops g_max rows after the last new cheapest "on" state, or at the last row.
"""
import json
import os
from dataclasses import dataclass, field

import numpy as np
from numba import njit

_STATS = os.path.join(os.path.dirname(__file__), "..", "..", "..", "outputs", "analysis", "gap_stats.json")
E_HID = 0.1  # price of one row without ink evidence, added to the gap-length term of g_stay


def _gap_costs():
    try:
        with open(_STATS) as f:
            return json.load(f)["costs"]
    except (OSError, KeyError, ValueError):
        return {"g_enter": 8.0, "g_stay": 0.005, "g_leave": 0.0}


@dataclass
class Params:
    lam: float = 0.5           # sideways cost per column crossed
    cap: float = 40.0          # a jump costs at most lam * cap
    g_enter: float = field(default_factory=lambda: _gap_costs()["g_enter"])
    g_stay: float = field(default_factory=lambda: _gap_costs()["g_stay"] + E_HID)
    g_leave: float = field(default_factory=lambda: _gap_costs()["g_leave"])
    g_max: int = 400           # longest gap (rows); also: stop this many rows after the last new best "on" state
    g_null: int = 20           # gaps of at least this many rows are written as null
    d_leave: int = 16          # a gap ends at most this many px sideways of where it began (labels: 95th percentile)
    eps: float = 1e-3          # floor on p
    p_ref: float = 0.5         # p at which a pixel costs 0


@dataclass
class Path:
    y0: int                    # scan row of xs[0]
    xs: np.ndarray             # int32, local column per row
    on: np.ndarray             # bool, False where the path is hidden (a gap)
    cost: float
    emb: np.ndarray | None = None   # float32 (12,): mean embedding of the "on" rows (track 2D), None without maps


def pixel_cost(p, params):
    """-log max(p / 255, eps) + log p_ref, float32."""
    q = np.maximum(p.astype(np.float32) / 255.0, np.float32(params.eps))
    return (-np.log(q) + np.float32(np.log(params.p_ref))).astype(np.float32)


@njit(cache=True)
def _block_min(g, B, pre, pre_i, suf, suf_i):
    """Prefix and suffix minima (value and index) of g within blocks of B columns (van Herk / Gil-Werman)."""
    w = g.shape[0]
    for x in range(w):
        if x % B == 0 or g[x] < pre[x - 1]:
            pre[x], pre_i[x] = g[x], x
        else:
            pre[x], pre_i[x] = pre[x - 1], pre_i[x - 1]
    for x in range(w - 1, -1, -1):
        if x == w - 1 or (x + 1) % B == 0 or g[x] <= suf[x + 1]:
            suf[x], suf_i[x] = g[x], x
        else:
            suf[x], suf_i[x] = suf[x + 1], suf_i[x + 1]


@njit(cache=True)
def _window_min(h, lam, d, out, src, buf, ibuf):
    """out[x] = min over |k - x| <= d of h[k] + lam |x - k|, src[x] = that k. Window minima of h[k] - lam k over
    [x - d, x] and of h[k] + lam k over [x, x + d], each from block prefix and suffix minima: O(W)."""
    w = h.shape[0]
    B = d + 1
    g, pre, suf = buf[0], buf[1], buf[2]
    pre_i, suf_i = ibuf[0], ibuf[1]
    for x in range(w):
        g[x] = h[x] - lam * x
    _block_min(g, B, pre, pre_i, suf, suf_i)
    for x in range(w):                                   # k in [x - d, x]
        lo = max(x - d, 0)
        v, k = pre[x], pre_i[x]
        if lo // B != x // B and suf[lo] < v:
            v, k = suf[lo], suf_i[lo]
        out[x] = v + lam * x
        src[x] = k
    for x in range(w):
        g[x] = h[x] + lam * x
    _block_min(g, B, pre, pre_i, suf, suf_i)
    for x in range(w):                                   # k in [x, x + d]
        hi = min(x + d, w - 1)
        v, k = suf[x], suf_i[x]
        if hi // B != x // B and pre[hi] < v:
            v, k = pre[hi], pre_i[hi]
        c = v - lam * x
        if c < out[x]:
            out[x] = c
            src[x] = k


@njit(cache=True, fastmath=True)
def _viterbi(unary, side, x0, lam, cap, g_enter, g_stay, g_leave, g_max, d_leave):
    n, w = unary.shape
    INF = np.float32(1e30)
    on = np.full(w, INF, np.float32)
    hid = np.full(w, INF, np.float32)
    hlen = np.zeros(w, np.int32)
    on[x0] = unary[0, x0]
    src_x = np.empty((n, w), np.int16)      # "on" state: column it came from (rows are written before read)
    src_s = np.empty((n, w), np.uint8)      # "on" state: 0 from on, 1 from hidden
    hsrc = np.empty((n, w), np.uint8)       # hidden state: 0 from hidden (same x), 1 from on (same x)
    f = np.empty(w, np.float32)
    fs = np.empty(w, np.int32)
    new_on = np.empty(w, np.float32)
    new_hid = np.empty(w, np.float32)
    lv = np.empty(w, np.float32)
    ls = np.empty(w, np.int32)
    buf = np.empty((3, w), np.float32)
    ibuf = np.empty((2, w), np.int32)
    best, brow, bx = on[x0], 0, x0
    capc = np.float32(lam * cap)
    for r in range(1, n):
        if r - brow > g_max:
            break
        up, ur, sr = unary[r - 1], unary[r], side[r]
        # jump from the last row's "on" states on ink: two sweeps, then the cap
        m = -1
        for x in range(w):
            if up[x] < 0:
                f[x] = on[x]
                if m < 0 or on[x] < on[m]:
                    m = x
            else:
                f[x] = INF
            fs[x] = x
        for x in range(1, w):
            c = f[x - 1] + sr[x]
            if c < f[x]:
                f[x] = c
                fs[x] = fs[x - 1]
        for x in range(w - 2, -1, -1):
            c = f[x + 1] + sr[x]
            if c < f[x]:
                f[x] = c
                fs[x] = fs[x + 1]
        cm = on[m] + capc if m >= 0 else INF
        _window_min(hid, lam, d_leave, lv, ls, buf, ibuf)
        for x in range(w):
            v, sx, ss = f[x], fs[x], 0
            if cm < v:
                v, sx = cm, m
            # from any "on" state (ink or paper): stay, or step 1 px
            if on[x] < v:
                v, sx = on[x], x
            if x > 0 and on[x - 1] + sr[x] < v:
                v, sx = on[x - 1] + sr[x], x - 1
            if x < w - 1 and on[x + 1] + sr[x] < v:
                v, sx = on[x + 1] + sr[x], x + 1
            # leave a gap that began within d_leave px
            if lv[x] + g_leave < v:
                v, sx, ss = lv[x] + g_leave, ls[x], 1
            new_on[x] = ur[x] + v
            src_x[r, x] = sx
            src_s[r, x] = ss
            # stay hidden, or enter a gap (only from a pixel with ink)
            a = hid[x] if hlen[x] < g_max else INF
            b = on[x] + g_enter if up[x] < 0 else INF
            if a <= b:
                new_hid[x] = a + g_stay
                hsrc[r, x] = 0
                hlen[x] += 1
            else:
                new_hid[x] = b + g_stay
                hsrc[r, x] = 1
                hlen[x] = 1
            if new_on[x] < best:
                best, brow, bx = new_on[x], r, x
        on, new_on = new_on, on
        hid, new_hid = new_hid, hid
    xs = np.empty(brow + 1, np.int32)
    flags = np.empty(brow + 1, np.bool_)
    x, state = bx, 0
    for r in range(brow, -1, -1):
        xs[r] = x
        flags[r] = state == 0
        if r == 0:
            break
        if state == 0:
            nx, ns = src_x[r, x], src_s[r, x]
            x, state = nx, ns
        else:
            state = 1 - hsrc[r, x]       # from hidden stays hidden (1), from on becomes on (0)
    return xs, flags, best


def _gated_kernel():
    """_viterbi with one more argument, `leave` (n, w): a price for ending a gap on each pixel (track 2D's embedding
    gate). Built from _viterbi's own source, so the two cannot drift apart, and compiled separately: a runtime flag in
    the shared kernel made every trace 3.5x slower (5.4 s against 1.6 s on 52,000 x 500), gate on or off."""
    import inspect
    src = inspect.getsource(_viterbi.py_func)
    src = src[src.index("def "):]                       # drop the decorator
    head = "def _viterbi(unary, side, x0, lam, cap, g_enter, g_stay, g_leave, g_max, d_leave):"
    body = """            if lv[x] + g_leave < v:
                v, sx, ss = lv[x] + g_leave, ls[x], 1"""
    assert src.count(head) == 1 and src.count(body) == 1
    src = src.replace(head, head.replace("_viterbi(", "_viterbi_gated(").replace("):", ", leave):"))
    src = src.replace(body, """            lc = lv[x] + g_leave + leave[r, x]
            if lc < v:
                v, sx, ss = lc, ls[x], 1""")
    ns = {}
    exec(compile(src, "<_viterbi_gated>", "exec"), {**globals()}, ns)
    return njit(fastmath=True)(ns["_viterbi_gated"])


_GATED = None


def trace(unary, side, y0, x0, params, leave=None):
    """The cheapest path from (row 0, column x0) of `unary`; row 0 is scan row y0. unary, side: float32 (n, w).
    leave: float32 (n, w) or None, an extra cost of ending a gap on each pixel (track 2D's embedding gate)."""
    global _GATED
    args = (np.ascontiguousarray(unary, np.float32), np.ascontiguousarray(side, np.float32), int(x0),
            np.float32(params.lam), np.float32(params.cap), np.float32(params.g_enter), np.float32(params.g_stay),
            np.float32(params.g_leave), int(params.g_max), int(params.d_leave))
    if leave is None:
        xs, on, cost = _viterbi(*args)
    else:
        if _GATED is None:
            _GATED = _gated_kernel()
        xs, on, cost = _GATED(*args, np.ascontiguousarray(leave, np.float32))
    return Path(int(y0), xs, on, float(cost))
