"""The post-processing fixes (JOIN_PX, MIN_TRACK_PER_ROW) are off by default and change only what they should.
Tests run with the host MIN_TRACK (100) unless they set it."""
import numpy as np
import pytest

from rogii import postprocess as pp


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setattr(pp, "MIN_TRACK", pp.HOST_MIN_TRACK)   # the test line (380 px) is under the 2,400 default

    def set_(**kw):
        for k, v in kw.items():
            monkeypatch.setattr(pp, k, v)
    return set_


def forked_line(h=400, w=60):
    """A vertical 3 px line with a 6 px side spur at mid-height: the spur makes a skeleton junction, which splits
    the line into pieces with a gap between them."""
    m = np.zeros((h, w), bool)
    m[10:h - 10, 29:32] = True
    m[h // 2:h // 2 + 3, 32:38] = True
    return m, np.full((h, w, 3), 255, np.uint8)


def pieces(curve):
    return sum(p is None for p in curve) + 1


def test_default_keeps_gaps(settings):
    m, img = forked_line()
    curves = pp.curves_from_mask(m, img)
    assert curves and max(pieces(c) for c in curves) > 1


def test_join_removes_gaps_between_touching_pieces(settings):
    m, img = forked_line()
    before = pp.curves_from_mask(m, img)
    settings(JOIN_PX=10.0)
    after = pp.curves_from_mask(m, img)
    assert len(after) == len(before)
    assert sum(pieces(c) for c in after) < sum(pieces(c) for c in before)
    # the points are the same, only the gaps went
    assert [[p for p in c if p is not None] for c in after] == [[p for p in c if p is not None] for c in before]


def test_min_track_per_row_keeps_short_wells(settings):
    m, img = forked_line()
    settings(MIN_TRACK=2400)
    assert pp.curves_from_mask(m, img) == []                 # 380 px of curve < 2,400
    settings(MIN_TRACK_PER_ROW=0.125)                        # cut = min(2400, 400 / 8) = 50
    assert pp.curves_from_mask(m, img)
