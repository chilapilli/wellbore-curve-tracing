"""Track 2D: embedding-gated decoding (candidates.Embeddings, Terms.w_e / gate / share)."""
import numpy as np
import pytest

from rogii.decode import candidates as cd
from rogii.decode.viterbi import Params, Path, trace

BLACK = (20, 20, 20)
A, B = np.eye(12, dtype=np.float32)[0] * 3, np.eye(12, dtype=np.float32)[1] * 3      # two identities, 4.2 apart


@pytest.fixture(autouse=True)
def short_curves(monkeypatch):
    monkeypatch.setattr(cd, "MIN_TRACK", 50)
    monkeypatch.setattr(cd, "MIN_TRACK_PER_ROW", 0.0)


def well(h=400, w=100):
    return np.zeros((h, w), np.uint8), np.full((h, w, 3), 255, np.uint8)


def embeddings(p, parts):
    """Each part (rows, cols, vector) gives its pixels that vector; pixels of several parts get their mean."""
    H, W = p.shape
    acc, cnt = np.zeros((H, W, 12), np.float32), np.zeros((H, W), np.float32)
    for rows, cols, v in parts:
        acc[rows, cols] += v
        cnt[rows, cols] += 1
    ys, xs = np.nonzero(cnt)
    idx = ys.astype(np.int64) * W + xs
    order = np.argsort(idx)
    return cd.Embeddings(idx[order], (acc[ys, xs] / cnt[ys, xs, None])[order], H, W), cnt


def decode(p, rgb, emb=None, mult=None, **kw):
    terms = cd.Terms(**kw)
    return cd.decode_well(p, rgb, None, None, None, "RGB", Params(), terms, emb=emb, mult=mult)


def columns(p, rgb, emb=None, mult=None, **kw):
    """Column per scan row of every curve decode_well would write (-10**6 where it is not "on")."""
    terms, H = cd.Terms(**kw), p.shape[0]
    kept = cd.trace_well(p, rgb, None, None, None, "RGB", Params(), terms, 3, emb, mult)
    return [f[3] for f in cd.dedupe(kept, H, cd.min_track_of(H), cd.same_of(terms, emb))]


def fork_with_gap():
    """Curve A runs straight down x = 21 with a 50-row gap; curve B branches off A at row 200 with no gap. Without
    identities the trace from A's top follows B (all ink, no gap cost); it should stay on A."""
    p, rgb = well()
    a_rows = np.r_[10:250, 300:390]
    p[a_rows, 20:23] = 255
    rgb[a_rows, 20:23] = BLACK
    parts = [(a_rows[:, None], np.arange(20, 23)[None, :], A)]
    for y in range(200, 390):
        x = 21 + (y - 200) * 30 // 190
        p[y, x - 1:x + 2] = 255
        rgb[y, x - 1:x + 2] = BLACK
        parts.append((y, slice(x - 1, x + 2), B))
    emb, _ = embeddings(p, parts)
    return p, rgb, emb


def test_without_identities_the_trace_takes_the_branch():
    p, rgb, emb = fork_with_gap()
    first = columns(p, rgb)[0]                             # the longest: from A's top down the branch
    assert first[10] == 21 and first[350] > 30


def test_the_embedding_keeps_the_trace_on_its_own_curve():
    p, rgb, emb = fork_with_gap()
    cols = columns(p, rgb, emb, w_e=1.0)
    a = [c for c in cols if c[10] == 21]
    assert len(a) == 1 and abs(a[0][350] - 21) <= 1 and a[0][270] < 0, [c[[10, 270, 350]] for c in cols]


def test_terms_off_change_nothing_even_with_maps():
    p, rgb, emb = fork_with_gap()
    mult = np.full(p.shape, 255, np.uint8)
    assert decode(p, rgb) == decode(p, rgb, emb, mult)


def shared_pair():
    """Two curves of one ink 3 px apart all the way down: one blob, one colour group."""
    p, rgb = well()
    p[10:390, 20:26] = 255
    rgb[10:390, 20:26] = BLACK
    emb, cnt = embeddings(p, [(slice(10, 390), slice(20, 23), A), (slice(10, 390), slice(23, 26), B)])
    mult = np.where(p > 0, 255, 0).astype(np.uint8)
    return p, rgb, emb, mult


def test_shared_ink_gives_one_curve_without_sharing():
    p, rgb, emb, mult = shared_pair()
    assert len(decode(p, rgb, emb, mult, w_e=1.0)) == 1


def test_shared_ink_gives_both_curves_with_sharing():
    p, rgb, emb, mult = shared_pair()
    cols = columns(p, rgb, emb, mult, w_e=1.0, share=1.0)
    xs = sorted(np.median(c[c >= 0]) for c in cols)
    assert len(cols) == 2 and xs[0] <= 22 and xs[1] >= 23, xs
    assert len(decode(p, rgb, emb, mult, w_e=1.0, share=1.0)) == 2


def test_running_reference_looks_only_above():
    p, _ = well(100, 10)
    p[:, 5] = 255
    emb, _ = embeddings(p, [(slice(0, 50), 5, A), (slice(50, 100), 5, B)])
    path = Path(0, np.full(100, 5, np.int32), np.ones(100, bool), 0.0)
    ref = cd.running_ref(emb, path, 0, np.zeros(12, np.float32), 100, run=20)
    assert np.allclose(ref[0], 0)                          # nothing above row 0: the anchor
    assert np.allclose(ref[40], A) and np.allclose(ref[60], (10 * A + 10 * B) / 20) and np.allclose(ref[90], B)


def test_gated_kernel_with_no_price_matches_the_default():
    rng = np.random.default_rng(1)
    unary = rng.normal(0.5, 1.0, (300, 40)).astype(np.float32)
    unary[:, 20] = -1
    unary[120:160, 20] = 3                                 # a gap
    side = np.full(unary.shape, 0.5, np.float32)
    a = trace(unary, side, 0, 20, Params())
    b = trace(unary, side, 0, 20, Params(), leave=np.zeros_like(unary))
    assert np.array_equal(a.xs, b.xs) and np.array_equal(a.on, b.on)


def test_a_curves_own_noise_does_not_end_its_trace():
    """Pseudo embeddings: the curve's vector plus noise of 0.3 a dimension (about 1.0 in all). A charge on that spread
    made every pixel cost more than stopping, and traces ended after one row."""
    p, rgb = well()
    p[10:390, 20:23] = 255
    rgb[10:390, 20:23] = BLACK
    noise = np.random.default_rng(0).normal(scale=0.3, size=(380, 3, 12)).astype(np.float32)
    emb, _ = embeddings(p, [(slice(10, 390), slice(20, 23), A + noise)])
    cols = columns(p, rgb, emb, w_e=1.0)
    assert len(cols) == 1 and (cols[0] >= 0).sum() >= 370
