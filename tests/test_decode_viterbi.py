import time

import numpy as np

from rogii.decode.viterbi import Params, pixel_cost, trace


def line_map(h, w, xs, value=255):
    """p map with ink at column xs[r] in every row r where xs[r] >= 0."""
    p = np.zeros((h, w), np.uint8)
    for r, x in enumerate(xs):
        if x >= 0:
            p[r, x] = value
    return p


def run(p, x0, y0=0, **kw):
    params = Params(**kw)
    side = np.full(p.shape, params.lam, np.float32)
    return trace(pixel_cost(p, params), side, y0, x0, params)


def test_follows_a_straight_line():
    path = run(line_map(300, 60, [20] * 200 + [-1] * 100), 20)
    assert len(path.xs) == 200 and path.on.all() and (path.xs == 20).all()


def test_follows_a_spike():
    xs = [20] * 300
    xs[100:110] = [40] * 10
    path = run(line_map(300, 60, xs), 20, lam=0.05)
    assert (path.xs[100:110] == 40).all() and path.xs[150] == 20


def test_bridges_a_gap():
    path = run(line_map(300, 60, [20] * 100 + [-1] * 30 + [20] * 170), 20)
    assert len(path.xs) == 300
    assert not path.on[100:130].any() and path.on[130] and path.on[-1]


def test_stops_at_the_end_instead_of_jumping():
    p = line_map(500, 120, [20] * 200 + [-1] * 300) | line_map(500, 120, [-1] * 250 + [80] * 250)
    path = run(p, 20)
    assert path.y0 + len(path.xs) - 1 == 199


def test_crossing_keeps_its_line():
    h = 200
    a = np.linspace(20, 60, h).round().astype(int)
    b = np.linspace(60, 20, h).round().astype(int)
    p = line_map(h, 80, b, value=40) | line_map(h, 80, a)    # B is weak evidence for this candidate (as colour makes it)
    path = run(p, 20)
    assert abs(int(path.xs[-1]) - 60) <= 1


def test_starts_near_the_bottom():
    p = line_map(300, 60, [20] * 300)
    path = run(p[297:], 20, y0=297)                            # rows 297-299 of the scan
    assert path.y0 == 297 and 1 <= len(path.xs) <= 3


def test_hidden_run_longer_than_g_max_ends_the_path():
    path = run(line_map(400, 60, [20] * 100 + [-1] * 150 + [20] * 150), 20, g_max=100)
    assert len(path.xs) == 100


def test_speed():
    rng = np.random.default_rng(0)                             # stage 3 maps are mostly paper: 10 % random ink
    p = np.where(rng.random((52000, 500)) < 0.1, rng.integers(0, 256, (52000, 500)), 0).astype(np.uint8)
    p[:, 250] = 255
    params = Params()
    unary, side = pixel_cost(p, params), np.full(p.shape, params.lam, np.float32)
    trace(unary[:100], side[:100], 0, 250, params)             # compile
    t = time.time()
    trace(unary, side, 0, 250, params)
    assert time.time() - t < 1.0


def test_window_min_matches_brute_force():
    from rogii.decode.viterbi import _window_min
    rng = np.random.default_rng(1)
    h = rng.random(200).astype(np.float32) * 20
    h[rng.random(200) < 0.5] = 1e30
    out, src, buf = np.empty(200, np.float32), np.empty(200, np.int32), np.empty((3, 200), np.float32)
    _window_min(h, np.float32(0.5), 16, out, src, buf, np.empty((2, 200), np.int32))
    for x in range(200):
        ks = np.arange(max(0, x - 16), min(200, x + 17))
        c = h[ks] + 0.5 * np.abs(ks - x)
        assert abs(out[x] - c.min()) < 1e-3 * max(1.0, c.min()) and abs(int(src[x]) - x) <= 16
