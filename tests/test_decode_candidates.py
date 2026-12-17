import numpy as np
import pytest

from rogii.decode import candidates as cd
from rogii.decode.viterbi import Params, Path

BLACK, RED = (20, 20, 20), (220, 30, 30)


@pytest.fixture(autouse=True)
def short_curves(monkeypatch):
    monkeypatch.setattr(cd, "MIN_TRACK", 50)                 # the test curves are a few hundred rows
    monkeypatch.setattr(cd, "MIN_TRACK_PER_ROW", 0.0)


def _parts(curve):
    """The gap-separated runs of points in one curve (the metric measures each on its own)."""
    out, cur = [], []
    for q in curve:
        if q is None:
            if len(cur) > 1:
                out.append(cur)
            cur = []
        else:
            cur.append(q)
    return out + ([cur] if len(cur) > 1 else [])


def well(h=400, w=100):
    return np.zeros((h, w), np.uint8), np.full((h, w, 3), 255, np.uint8)


def ink(p, rgb, rows, cols, colour=BLACK):
    p[rows, cols] = 255
    rgb[rows, cols] = colour


def decode(p, rgb, **kw):
    terms = cd.Terms(**{k: v for k, v in kw.items() if k in ("gamma_s", "gamma_c", "alpha", "alpha_ink", "border")})
    params = Params(**{k: v for k, v in kw.items() if k in ("lam",)})
    return cd.decode_well(p, rgb, None, None, kw.get("bands"), kw.get("mode", "RGB"), params, terms)


def pieces(curve):
    return sum(q is None for q in curve) + 1


def test_two_lines_two_curves():
    p, rgb = well()
    ink(p, rgb, slice(10, 390), slice(20, 23))
    ink(p, rgb, slice(10, 390), slice(70, 73))
    curves = decode(p, rgb)
    assert len(curves) == 2
    assert sorted(round(np.median([q[0] for q in c if q])) for c in curves) == [21, 71]


def test_one_curve_is_traced_once():
    p, rgb = well()
    ink(p, rgb, slice(10, 390), slice(20, 23))
    ink(p, rgb, slice(10, 390), slice(23, 26), (25, 25, 25))     # same colour group, touching: one curve
    assert len(decode(p, rgb)) == 1


def test_overlap_kept_if_colours_differ():
    p, rgb = well()
    ink(p, rgb, slice(10, 390), slice(20, 23))
    ink(p, rgb, slice(10, 390), slice(23, 26), RED)
    assert len(decode(p, rgb, gamma_c=0.01)) == 2


def test_overlap_3px_apart_survives_the_cross_key_repeat_test(monkeypatch):
    monkeypatch.setattr(cd, "XNEAR", 2.0)                       # real neighbours: a median 2.8 px apart
    p, rgb = well()
    ink(p, rgb, slice(10, 390), slice(20, 23))
    ink(p, rgb, slice(10, 390), slice(23, 26), RED)
    assert len(decode(p, rgb, gamma_c=0.01)) == 2


def _trace(y0, xs):
    xs = np.asarray(xs, np.int32)
    return Path(y0, xs, np.ones(len(xs), bool), 0.0)


def test_cross_key_repeat_is_dropped_only_with_xnear(monkeypatch):
    """Two keys tracing the same ridge 1 px apart: a duplicate across keys (XNEAR 2), two curves without it."""
    long, short = _trace(0, [50] * 300), _trace(10, [51] * 280)
    kept = [((0, 0), long, 0, None, 100), ((1, 0), short, 0, None, 100)]
    assert len(cd.dedupe(kept, 400, 50)) == 2
    monkeypatch.setattr(cd, "XNEAR", 2.0)
    assert len(cd.dedupe(kept, 400, 50)) == 1
    far = _trace(10, [54] * 280)                                # 4 px away: a real neighbour, kept
    assert len(cd.dedupe([kept[0], ((1, 0), far, 0, None, 100)], 400, 50)) == 2


def test_long_gap_becomes_null():
    p, rgb = well()
    ink(p, rgb, slice(10, 200), slice(20, 23))
    ink(p, rgb, slice(230, 390), slice(20, 23))
    curves = decode(p, rgb)
    assert len(curves) == 1 and pieces(curves[0]) == 2


def test_points_are_scan_pixels():
    path = Path(y0=100, xs=np.array([5] * 10 + [5] * 30 + [6] * 10, np.int32),
                on=np.array([True] * 10 + [False] * 30 + [True] * 10), cost=-1.0)
    pts = cd.path_to_points(path, x_off=40, g_null=20)
    assert pts[0] == [45, 100] and pts[-1] == [46, 149] and pts.count(None) == 1
    assert all(isinstance(v, int) for q in pts if q for v in q)


def test_no_tracks_uses_full_width():
    assert cd.track_columns(None, 10, 5, 300) == (0, 300)
    assert cd.track_columns([{"y0": 0, "y1": 50, "tracks": [], "dividers": [], "trusted": True}], 10, 5, 300) == (0, 300)
    bands = [{"y0": 0, "y1": 50, "tracks": [[100, 200]], "dividers": [], "trusted": True}]
    assert cd.track_columns(bands, 10, 150, 300) == (80, 221)
    assert cd.track_columns(bands, 10, 20, 300) == (0, 300)     # start outside every track


def test_empty_well():
    p, rgb = well()
    assert decode(p, rgb) == []


def test_cap_300(monkeypatch):
    monkeypatch.setattr(cd, "MAX_CURVES", 3)
    p, rgb = well(w=200)
    for x in range(10, 190, 30):
        ink(p, rgb, slice(10, 390), slice(x, x + 3))
    assert len(decode(p, rgb)) == 3


def test_starts_outside_tracks_are_skipped():
    bands = [{"y0": 0, "y1": 400, "tracks": [[10, 40]], "dividers": [], "trusted": True}]
    assert cd.in_tracks(bands, 5, 30) and not cd.in_tracks(bands, 5, 80) and cd.in_tracks(None, 5, 80)
    p, rgb = well()
    ink(p, rgb, slice(10, 390), slice(20, 23))
    ink(p, rgb, slice(10, 390), slice(80, 83))                   # in the margin
    curves = decode(p, rgb, bands=bands)
    assert len(curves) == 1 and abs(curves[0][0][0] - 21) <= 1


def zigzag(h=400, w=100):
    """A curve that swings 12 px sideways every 4 rows, drawn as connected horizontal runs (as a jagged log trace)."""
    p, rgb = well(h, w)
    xs = [40 + (12 if (r // 4) % 2 else 0) for r in range(h)]
    for r in range(10, h - 10):
        a, b = sorted((xs[r - 1], xs[r]))
        ink(p, rgb, slice(r, r + 1), slice(a, b + 3))
    return p, rgb


def test_jagged_curve_is_followed_with_the_ink_discount():
    p, rgb = zigzag()
    assert len(decode(p, rgb)) == 1                           # default alpha_ink
    curve = decode(p, rgb)[0]
    assert max(q[1] for q in curve if q) >= 385


def test_jagged_curve_stops_without_it():
    p, rgb = zigzag()
    curves = decode(p, rgb, alpha_ink=0.0, lam=2.0)
    assert not curves or max(q[1] for q in curves[0] if q) < 385


def test_memory_stays_bounded_when_track_borders_change_down_the_well():
    # fb5d9590: 98 bands of slightly different track borders; full-height cost arrays kept per column range
    # reached a 44.8 GB footprint and the worker was killed. 30 bands, each a short line in a shifted track; lines on
    # the same side are 1000 rows apart, too far for a gap (g_max 400), so each band needs its own trace.
    import tracemalloc
    h, band = 15000, 500
    p, rgb = well(h, 300)
    bands = []
    for i in range(h // band):
        bands.append({"y0": i * band, "y1": (i + 1) * band, "tracks": [[100 + i, 200 + i]], "dividers": [],
                      "trusted": True})
        ink(p, rgb, slice(i * band + 350, i * band + 410), 105 + i if i % 2 else 195 + i)  # clear of the 2048-row cuts
    decode(p, rgb, bands=bands)                                  # compile the kernel outside the measurement
    tracemalloc.start()
    curves = decode(p, rgb, bands=bands)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(curves) == h // band
    assert peak < 100e6, f"peak {peak / 1e6:.0f} MB"     # ~520 MB when every range kept full-height costs


def spiky(h=400, w=200):
    # a vertical curve with a one-row spike out to the right and one to the left: one x per row cannot hold them
    p, rgb = well(h, w)
    ink(p, rgb, slice(0, h), 100)
    ink(p, rgb, 150, slice(100, 170))
    ink(p, rgb, 250, slice(40, 101))
    return p, rgb


def test_spikes_are_added_back():
    p, rgb = spiky()
    (curve,) = decode(p, rgb)
    pts = np.array([q for q in curve if q is not None])
    near = lambda x, y: (np.hypot(pts[:, 0] - x, pts[:, 1] - y) <= 1.5).any()
    assert near(169, 150) and near(40, 250)


def test_short_bumps_are_not_spikes():
    p, rgb = well()
    ink(p, rgb, slice(0, 400), 50)
    ink(p, rgb, 200, slice(50, 53))                          # 2 px beyond the path: line width, not a spike
    (curve,) = decode(p, rgb)
    pts = np.array([q for q in curve if q is not None])
    assert pts[:, 0].max() <= 51


def test_curve_travel_stays_under_the_metric_cap(monkeypatch):
    # one over-long curve makes the scorer reject the whole submission ("curve N is too long"), so the shallowest
    # spikes are shed until the curve fits; the deep ones stay
    monkeypatch.setattr(cd, "MAX_TRAVEL", 7000.0)
    p, rgb = well(400, 300)
    ink(p, rgb, slice(0, 400), 100)
    for k, y in enumerate(range(5, 395, 5)):
        ink(p, rgb, y, slice(100, 180 if k % 2 else 110))        # 80 px deep every other spike, else 10 px
    (curve,) = decode(p, rgb)
    a = np.array([q for q in curve if q is not None], float)
    assert np.abs(np.diff(a, axis=0)).sum() <= cd.MAX_TRAVEL
    assert (a[:, 0] > 150).sum() >= 20, "the deep spikes should survive the shedding"


def test_a_bare_path_over_the_cap_is_split(monkeypatch):
    # the last shedding rung rebuilds the curve with no detours at all; if even that is over the cap it used to be
    # emitted unchecked, and one over-long curve makes the scorer reject the WHOLE submission
    monkeypatch.setattr(cd, "MAX_TRAVEL", 100.0)
    monkeypatch.setattr(cd, "MIN_TRACK", 100)                    # the cap is under test here, not the length rule
    p, rgb = well(400, 60)
    ink(p, rgb, slice(0, 400), slice(29, 32))                    # a plain vertical line: 399 px of travel, no spikes
    curves = decode(p, rgb)
    assert curves, "the curve should still be emitted, in pieces"
    for c in curves:
        assert cd._travel(c) <= cd.MAX_TRAVEL
    for part in _parts(curves[0]):                               # every gap-separated part must fit on its own
        assert np.abs(np.diff(np.array(part, float), axis=0)).sum() <= cd.MAX_TRAVEL


def test_points_per_well_stay_under_the_metric_cap(monkeypatch):
    # the metric also rejects a submission whose well holds more than MAX_POINTS vertices
    monkeypatch.setattr(cd, "MAX_POINTS", 500)
    p, rgb = well(400, 300)
    ink(p, rgb, slice(0, 400), 100)
    for y in range(2, 398):
        ink(p, rgb, y, slice(100, 180))                          # a deep spike on nearly every row
    curves = decode(p, rgb)
    assert sum(len(c) for c in curves) <= cd.MAX_POINTS


def test_a_second_ink_on_the_same_stroke_does_not_double_the_curve(monkeypatch):
    """One stroke, two colour groups: specks of red ink inside a black stroke make a red start as well as a black
    one, and both trace the same path. XNEAR's cross-key repeat test must collapse them. It is off by default, so
    the test turns it on.

    Why this and not `test_overlap_kept_if_colours_differ`: there the two inks run 3 px apart, which is where real
    neighbouring curves live (86.5 % of overlapping pairs sit at 2.5-4 px). Here they are coincident, and real
    pairs essentially never are (0.2 % under 1.5 px), so coincident traces are duplicates of one curve.

    Measured on dev30: with XNEAR off, gamma_c 0.25 emits 3.5x too many curves (251 -> 881,
    spurious/well 0.85 -> 9.17). XNEAR 2 removes about a quarter of them and costs nothing at gamma_c 0, where it
    reproduced the baseline's score, missed, spurious and curves/well exactly."""
    monkeypatch.setattr(cd, "XNEAR", 2.0)
    p, rgb = well()
    ink(p, rgb, slice(10, 390), slice(20, 23))
    ink(p, rgb, slice(10, 390, 5), 21, RED)                  # 76 red pixels: enough for a start of its own
    assert len(decode(p, rgb, gamma_c=0.25)) == 1
