import numpy as np
import pytest

import metric
from viewer.errors import well_errors

ZONE = np.array([[0.0, 0.0, 200.0, 1600.0]])


def line(x, y0=0.0, y1=1599.0):
    return [np.array([[x, y0], [x, y1]], float)]


def cats(cards, side):
    return sorted(c["category"] for c in cards if c["side"] == side)


def test_perfect_pair_no_cards():
    cards, windows = well_errors([line(50)], [line(50)], ZONE)
    assert cards == []
    assert windows[0]["S"] == 1.0


def test_missed_card_cost():
    cards, windows = well_errors([line(50)], [], ZONE)
    assert cats(cards, "gt") == ["missed"]
    assert cards[0]["cost"] == pytest.approx(1.0)


def test_merged():
    cards, windows = well_errors([line(50), line(52)], [line(51)], ZONE)
    assert cats(cards, "gt") == ["merged"]
    assert windows[0]["pairs"] == 1


def test_flat_spurious():
    flat = [np.array([[60.0, 800.0], [150.0, 805.0]])]
    cards, _ = well_errors([line(50)], [line(50), flat], ZONE)
    assert cats(cards, "pred") == ["flat"]
    assert cards[0]["cost"] == pytest.approx(1 / 1 - 1 / (1 + 0.5))


def test_duplicate_piece():
    cards, _ = well_errors([line(50)], [line(50), line(50, 100, 400)], ZONE)
    assert cats(cards, "pred") == ["duplicate"]


def test_weak_pair():
    cards, _ = well_errors([line(50)], [line(50, 0, 1000)], ZONE)
    assert cats(cards, "gt") == ["weak"]
    F = cards[0]["F"]
    assert F < 0.8
    assert cards[0]["cost"] == pytest.approx(1 - F)


def wiggly(rng, x):
    ys = np.sort(rng.uniform(0, 3199, 40))
    return [np.column_stack([x + rng.normal(0, 3, len(ys)).cumsum() * 0.3, ys])]


def test_window_scores_match_metric():
    rng = np.random.default_rng(0)
    zone = np.array([[0.0, 0.0, 400.0, 3200.0]])
    for _ in range(5):
        gt = [wiggly(rng, x) for x in rng.uniform(40, 360, rng.integers(1, 5))]
        pred = [[a + np.array([rng.uniform(0, 6), 0.0]) for a in g] for g in gt if rng.random() > 0.3]
        if rng.random() > 0.5:
            pred.append(wiggly(rng, rng.uniform(40, 360)))
        _, windows = well_errors(gt, pred, zone)
        expect = metric.score_well(gt, pred, zone, chunk=metric.WINDOW)
        assert np.mean([w["S"] for w in windows]) == pytest.approx(expect, abs=1e-9)
