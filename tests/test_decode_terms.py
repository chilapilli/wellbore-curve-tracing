import numpy as np
import pytest

from rogii.decode import candidates as cd
from rogii.decode.starts import Start
from rogii.decode.viterbi import Params

BLACK, RED = (20, 20, 20), (220, 30, 30)


@pytest.fixture(autouse=True)
def short_curves(monkeypatch):
    monkeypatch.setattr(cd, "MIN_TRACK", 50)
    monkeypatch.setattr(cd, "MIN_TRACK_PER_ROW", 0.0)


def crossing(h=200, w=80, b_colour=BLACK):
    """A from x=20 (top) to x=60 (bottom), B from x=60 to x=20, crossing at mid-height; A red, B b_colour."""
    p = np.zeros((h, w), np.uint8)
    rgb = np.full((h, w, 3), 255, np.uint8)
    ys = np.arange(h)
    for x_top, x_bot, col in ((20, 60, RED), (60, 20, b_colour)):
        xs = np.round(x_top + (x_bot - x_top) * ys / (h - 1)).astype(int)
        for dx in (-1, 0, 1):
            p[ys, xs + dx] = 255
            rgb[ys, xs + dx] = col
    return p, rgb


def ends(curves):
    """x of the bottom end of the curve that starts nearest x=20 and of the one that starts nearest x=60."""
    out = {}
    for c in curves:
        pts = [q for q in c if q is not None]
        top, bot = min(pts, key=lambda q: q[1]), max(pts, key=lambda q: q[1])
        if top[1] <= 5:
            out[20 if abs(top[0] - 20) < abs(top[0] - 60) else 60] = bot[0]
    return out


def decode(p, rgb, style=None, direction=None, mode="RGB", **kw):
    terms = cd.Terms(**{k: v for k, v in kw.items() if k in ("gamma_s", "gamma_c", "alpha", "alpha_ink")})
    params = Params(**{k: v for k, v in kw.items() if k in ("lam",)})
    return cd.decode_well(p, rgb, style, direction, None, mode, params, terms)


def test_colour_keeps_each_curve_through_a_crossing():
    p, rgb = crossing()
    e = ends(decode(p, rgb, gamma_c=0.01))
    assert abs(e[20] - 60) <= 3 and abs(e[60] - 20) <= 3


def test_style_keeps_each_curve():
    p, rgb = crossing(b_colour=RED)                                # same ink: only the style tells them apart
    style = np.zeros(p.shape + (3,), np.uint8)
    ys = np.arange(p.shape[0])
    xa = np.round(20 + 40 * ys / (len(ys) - 1)).astype(int)
    xb = np.round(60 - 40 * ys / (len(ys) - 1)).astype(int)
    for dx in (-1, 0, 1):
        style[ys, xa + dx, 0] = 255                                # A solid
        style[ys, xb + dx, 1] = 255                                # B dashed
    mid = slice(95, 106)                                           # the crossing itself: both styles
    style[mid, :, :2] = np.maximum(style[mid, :, :2], (p[mid, :, None] > 0) * 255).astype(np.uint8)
    e = ends(decode(p, rgb, style=style, gamma_s=1.0))
    assert abs(e[20] - 60) <= 3 and abs(e[60] - 20) <= 3


def test_no_colour_on_bilevel_or_unknown_mode():
    p, rgb = crossing()
    s = Start(10, 20, 2, (220, 30, 30), None)
    params, with_c, without = Params(), cd.Terms(gamma_c=0.01), cd.Terms(gamma_c=0.0)
    for mode in ("1", None):
        assert np.array_equal(cd.unary_for(p, rgb, None, s, params, with_c, mode),
                              cd.unary_for(p, rgb, None, s, params, without, mode))
    assert not np.array_equal(cd.unary_for(p, rgb, None, s, params, with_c, "RGB"),
                              cd.unary_for(p, rgb, None, s, params, without, "RGB"))


def test_direction_makes_spikes_cheap():
    # a vertical line with a 40 px horizontal step at row 100: sideways at lam=2 costs 80 without help
    h, w = 200, 100
    p = np.zeros((h, w), np.uint8)
    rgb = np.full((h, w, 3), 255, np.uint8)
    p[:101, 30] = 255
    p[100, 30:71] = 255
    p[100:, 70] = 255
    rgb[p > 0] = BLACK
    direction = np.zeros((h, w, 2), np.int8)
    direction[..., 0] = 127                                        # cos 2θ = 1: vertical ink
    direction[100, 30:71, 0] = -127                                # cos 2θ = -1: horizontal ink
    span = lambda cs: max(max(q[1] for q in c if q) - min(q[1] for q in c if q) for c in cs)
    assert span(decode(p, rgb, direction=direction, lam=2.0, alpha_ink=0.0, alpha=0.8)) >= 190
    assert span(decode(p, rgb, direction=direction, lam=2.0, alpha_ink=0.0, alpha=0.0)) < 190


def test_side_cost_never_negative():
    p = np.full((4, 4), 255, np.uint8)
    direction = np.zeros((4, 4, 2), np.int8)
    direction[..., 0] = -127
    side = cd.side_for(p, direction, Params(), cd.Terms(alpha_ink=0.9, alpha=0.8))
    assert (side > 0).all()


def test_direction_is_on_by_default():
    """The default Terms discounts sideways moves across ink that runs sideways: alpha 0.4 on all 84 b12
    wells is +0.011 +- 0.003 (val60 +0.009, bilevel/palette +0.016), so the term is a decoder default."""
    p = np.full((4, 4), 255, np.uint8)
    vertical = np.zeros((4, 4, 2), np.int8)
    vertical[..., 0] = 127                                         # cos 2θ = 1: the ink runs down the well
    sideways = np.zeros((4, 4, 2), np.int8)
    sideways[..., 0] = -127                                        # cos 2θ = -1: the ink runs across it
    terms = cd.Terms()
    assert cd.side_for(p, sideways, Params(), terms).mean() < cd.side_for(p, vertical, Params(), terms).mean()


def test_the_direction_branch_does_not_copy_the_window():
    """alpha 0.4 is the default, so every production trace takes side_for's array branch. The lookup branch it
    replaces peaks at one float32 window; this one must not cost several (the memory test in
    test_decode_candidates.py passes direction=None, so it only ever measured the lookup branch)."""
    import tracemalloc
    p = np.random.randint(0, 255, (4000, 400), dtype=np.uint8)
    direction = np.random.randint(-127, 127, (4000, 400, 2), dtype=np.int8)
    window = p.size * 4                                            # one float32 cost window
    peaks = {}
    for name, d in (("lut", None), ("direction", direction)):
        terms = cd.Terms(alpha=0.0) if d is None else cd.Terms()
        cd.side_for(p, d, Params(), terms)                         # warm up, then measure
        tracemalloc.start()
        cd.side_for(p, d, Params(), terms)
        peaks[name] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    assert peaks["lut"] < 1.5 * window
    assert peaks["direction"] < 2.5 * window, (
        f"{peaks['direction'] / window:.1f} windows against the lookup branch's {peaks['lut'] / window:.1f}")


# --- the colour distance: brightness-invariant (hue), replacing the rejected Euclidean RGB one -------------------
# The Euclidean version was measured and rejected (-0.066 on bilevel/palette): it spent its budget on BRIGHTNESS,
# so a curve's own anti-aliased and overprinted pixels were punished hardest and traces died. These pin the three
# properties that failure demands, on the real geometry of the problem: curves run ~2.8 px apart with 4 px ink, so
# their strokes merge in intensity and 76 % of the merged pairs differ only in ink colour.

PALE_RED = (255, 180, 180)      # an anti-aliased edge of a red line: same hue, much lighter
DARK_RED = (120, 0, 0)          # a red line overprinted by another: same hue, much darker
GREY = (150, 150, 150)          # a grid line or faded ink: no hue at all, so no colour evidence either way


def _cost(px, star, gamma_c=1.0):
    """The colour part alone, for one pixel, as unary_for would add it."""
    rgb = np.full((1, 1, 3), px, np.uint8)
    return float(cd.colour_cost(rgb, np.asarray(star, np.float32), cd.Terms(gamma_c=gamma_c))[0, 0])


def test_a_lighter_shade_of_the_same_ink_is_nearly_free():
    """The whole reason the old term failed. An anti-aliased red pixel must not be charged for being pale."""
    same = _cost(PALE_RED, RED)
    other = _cost((180, 255, 180), RED)       # as pale, but green: the hue IS different, so it must cost
    assert same < 0.1, f"a pale red pixel costs {same:.3f} against its own red curve"
    assert other > 5 * max(same, 1e-3), f"pale red {same:.3f} vs pale green {other:.3f}: hue must dominate"


def test_a_darker_shade_of_the_same_ink_is_nearly_free():
    """Where two curves overprint, the shared pixels go dark. Charging for that kills the trace at the crossing."""
    assert _cost(DARK_RED, RED) < 0.1


def test_grey_is_free_against_grey_ink_and_costly_against_coloured_ink():
    """Anti-aliasing a RED line on white paper gives pale red, not grey, so grey against a red curve is real
    evidence of a different curve and must cost. Anti-aliasing a BLACK line does give grey, so grey against
    achromatic ink must be free. Having no hue is itself a property to match on, not missing evidence."""
    assert _cost(GREY, BLACK) < 0.1, "a grey pixel is what a black curve's own edge looks like"
    assert _cost(GREY, RED) > 0.5, "a grey pixel is not part of a red curve"
    assert _cost(RED, BLACK) > 0.5, "nor a red pixel part of a black one"


def test_a_different_hue_at_the_same_brightness_costs_the_most():
    """What the term is FOR: separating two merged curves that differ only in ink."""
    hue = _cost((0, 0, 255), RED)             # blue pixel, red curve: both fully saturated, equally dark
    assert hue > 0.5, f"blue against red costs only {hue:.3f}"
    assert hue > 5 * _cost(PALE_RED, RED), "a different hue must cost far more than a lighter shade"


def test_it_scales_with_gamma_c():
    assert _cost((0, 0, 255), RED, gamma_c=2.0) == pytest.approx(2 * _cost((0, 0, 255), RED, gamma_c=1.0), rel=1e-5)
