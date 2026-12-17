"""Stage 5: candidate pool, features, labels, rules, greedy selection and the folds."""
from types import SimpleNamespace

import numpy as np
import pytest

from rogii.decode import candidates as cd
from rogii.decode.viterbi import Params
from rogii.select import choose as ch
from rogii.select.features import well_features
from rogii.select.labels import well_labels
from rogii.select.train_ranker import auc, folds_of

BLACK = (20, 20, 20)


@pytest.fixture(autouse=True)
def short_curves(monkeypatch):
    monkeypatch.setattr(cd, "MIN_TRACK", 150)                # the test curves are a few hundred rows
    monkeypatch.setattr(cd, "MIN_TRACK_PER_ROW", 0.0)


def scene():
    """Two long vertical lines and one short one, 400 rows."""
    p = np.zeros((400, 120), np.uint8)
    rgb = np.full((400, 120, 3), 255, np.uint8)
    for rows, cols in ((slice(10, 390), slice(20, 23)), (slice(10, 390), slice(70, 73)), (slice(150, 230),
                                                                                         slice(100, 103))):
        p[rows, cols] = 255
        rgb[rows, cols] = BLACK
    return p, rgb


def test_pool_holds_stage4_curves_and_the_short_ones():
    p, rgb = scene()
    params, terms = Params(), cd.Terms()
    pool = cd.candidate_pool(p, rgb, None, None, None, "RGB", params, terms, min_on=50)
    out = cd.decode_well(p, rgb, None, None, None, "RGB", params, terms)
    assert [cv for c in pool if c.stage4 for cv in c.curves] == out
    assert len(out) == 2 and len(pool) == 3                # the 80-row line: a candidate, not a stage 4 curve
    assert not pool[-1].stage4 and len(pool[-1].ys) < 150


def test_features_one_row_per_candidate():
    p, rgb = scene()
    pool = cd.candidate_pool(p, rgb, None, None, None, "RGB", Params(), cd.Terms(), min_on=50)
    f = well_features(pool, p, rgb, None, None, None, "RGB")
    assert len(f) == len(pool) and f.notna()[["n_on", "p_mean", "wiggle", "ov_any"]].all().all()
    assert f.n_on.iloc[0] >= f.n_on.iloc[-1] and f.stage4.tolist() == [1, 1, 0]
    assert (f.ov_any == 0).all()                           # the lines are far apart


def line(x, y0, y1):
    return [[x, y] for y in range(y0, y1, 5)]


def test_labels_keep_the_matched_drop_the_rest():
    gt = [line(20, 0, 1500), line(70, 0, 1500)]
    zone = [[0, 0, 200, 1500]]
    cands = [[line(21, 0, 1500)],                          # on a labelled curve
             [line(71, 0, 1500)],                          # on the other
             [line(21, 0, 1400)],                          # a repeat of the first: Hungarian pairs only one
             [line(150, 0, 1500)],                         # off every label
             [line(500, 0, 1500)]]                         # outside the zone: no label
    spans, paired, meanF, label = well_labels(cands, gt, zone)
    assert label[:4].tolist() == [1, 1, 0, 0] and np.isnan(label[4]) and spans[4] == 0
    assert meanF[0] > 0.9


def cand(xs, y0=0):
    xs = np.asarray(xs, np.int32)
    ys = np.arange(y0, y0 + len(xs), dtype=np.int32)
    return SimpleNamespace(curves=[[[int(x), int(y)] for x, y in zip(xs, ys)]], ys=ys, xs=xs, stage4=True)


def test_rules_drop_flat_and_straight_whole_candidates():
    flat = SimpleNamespace(curves=[[[0, 5], [300, 20]]], xs=np.arange(300), ys=np.arange(300))
    assert ch.rule_drop(flat) == "flat"
    assert ch.rule_drop(cand(np.full(200, 40))) == "straight"
    assert ch.rule_drop(cand(40 + 10 * np.sin(np.arange(200) / 10))) is None


def test_greedy_skips_repeats_of_the_same_style_only():
    a, b, c = cand(np.full(300, 40)), cand(np.full(300, 42)), cand(np.full(300, 90))
    picked = ch.choose([a, b, c], np.array([0.9, 0.8, 0.7]), 0.5)
    assert picked == [0, 2]                                # b lies within 4 px of a
    assert ch.choose([a, b, c], np.array([0.9, 0.8, 0.7]), 0.5, styles=[0, 1, 0]) == [0, 1, 2]
    assert ch.choose([a, b, c], np.array([0.9, 0.8, 0.4]), 0.5) == [0]   # below the threshold
    assert ch.choose([a, c], np.array([np.nan, 0.7]), 0.5) == [1]        # NaN: dropped by a rule


def test_greedy_holds_the_point_limit():
    cs = [cand(np.full(300, 10 * i)) for i in range(5)]
    picked = ch.choose(cs, np.linspace(0.9, 0.6, 5), 0.5, max_points=700)
    assert picked == [0, 1]                                # 300 points each: the lowest scores go


def test_folds_split_wells_by_mode_and_are_fixed():
    ids = [f"{i:08x}" for i in range(20)]
    modes = {w: ("1" if i < 10 else "RGB") for i, w in enumerate(ids)}
    f = folds_of(ids, modes, 5)
    assert f == folds_of(list(reversed(ids)), modes, 5)
    for m in ("1", "RGB"):
        assert sorted(f[w] for w in ids if modes[w] == m) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_auc():
    assert auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5


def test_numpy_forest_matches_lightgbm(tmp_path):
    """Forest must give LightGBM's scores, NaN included. LightGBM is run in a subprocess: it and torch each load a
    libomp, and one process holding both aborts (which is why Forest exists)."""
    import json
    import subprocess
    import sys
    code = f"""
import json, numpy as np, lightgbm as lgb
rng = np.random.default_rng(0)
X = rng.normal(size=(600, 5)); X[rng.random(X.shape) < 0.1] = np.nan
y = (np.nan_to_num(X[:, 0]) + 0.5 * np.nan_to_num(X[:, 1]) ** 2 > 0.3).astype(int)
b = lgb.train(dict(objective="binary", num_leaves=15, verbose=-1, min_data_in_leaf=5), lgb.Dataset(X, y), 40)
np.save("{tmp_path}/X.npy", X); np.save("{tmp_path}/p.npy", b.predict(X))
json.dump(b.dump_model(), open("{tmp_path}/trees.json", "w"))
"""
    subprocess.run([sys.executable, "-c", code], check=True)
    from rogii.select.train_ranker import Forest
    f = Forest(json.load(open(tmp_path / "trees.json")))
    assert np.allclose(f.predict(np.load(tmp_path / "X.npy")), np.load(tmp_path / "p.npy"), atol=1e-9)
