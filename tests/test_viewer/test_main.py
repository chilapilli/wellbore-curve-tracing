"""`python -m viewer setup` on a fresh clone: no cached maps, maybe no checkpoint."""
import pytest

import viewer.__main__ as M
from viewer import versions as V


def test_setup_stops_without_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("ROGII_VIEWER_DIR", str(tmp_path / "viewer"))
    monkeypatch.setattr(M, "BASELINE_WEIGHTS", str(tmp_path / "missing.pt"))
    with pytest.raises(SystemExit, match="not in git"):
        M.main(["setup", "--skip-test"])


def test_setup_predicts_b12_wells_without_cached_maps(tmp_path, monkeypatch):
    # a fresh clone has no outputs/probs_baseline_b01_132w: the 84 b12 wells must be predicted, not left empty
    monkeypatch.setenv("ROGII_VIEWER_DIR", str(tmp_path / "viewer"))
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"")
    monkeypatch.setattr(M, "BASELINE_WEIGHTS", str(weights))
    calls = []
    monkeypatch.setattr(V, "import_probs", lambda name, src, wells: 0)
    monkeypatch.setattr(V, "predict_wells", lambda name, w, set_, wells: calls.append((name, set_, list(wells))) or 0)
    monkeypatch.setattr(V, "postprocess_version", lambda *a, **k: None)
    monkeypatch.setattr(V, "score_version", lambda *a, **k: None)
    M.main(["setup", "--skip-test"])
    assert (M.BASELINE, "b12", list(V.default_b12())) in calls


def _fake_build(monkeypatch):
    monkeypatch.setattr(V, "import_probs", lambda name, src, wells: 0)
    monkeypatch.setattr(V, "predict_wells", lambda *a: 0)
    monkeypatch.setattr(V, "postprocess_version", lambda *a, **k: None)
    monkeypatch.setattr(V, "score_version", lambda *a, **k: None)


def test_setup_says_where_the_baselines_come_from(tmp_path, monkeypatch):
    # also on a machine that ran an older setup: its version.json has no note yet
    monkeypatch.setenv("ROGII_VIEWER_DIR", str(tmp_path / "viewer"))
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"")
    monkeypatch.setattr(M, "BASELINE_WEIGHTS", str(weights))
    _fake_build(monkeypatch)
    V.write_meta(M.BASELINE, kind="weights", weights=str(weights))
    M.main(["setup", "--skip-test"])
    assert "organisers" in V.meta(M.BASELINE)["note"]
    assert "2,400" in V.meta("baseline_mintrack2400")["note"]


def test_add_keeps_a_note(tmp_path, monkeypatch):
    monkeypatch.setenv("ROGII_VIEWER_DIR", str(tmp_path / "viewer"))
    _fake_build(monkeypatch)
    monkeypatch.setattr(V, "import_curves", lambda name, csv, probs: 0)
    M.main(["add", "k", "--curves", "x.csv", "--note", "Kaggle run 12, b01-b11"])
    assert V.meta("k")["note"] == "Kaggle run 12, b01-b11"
