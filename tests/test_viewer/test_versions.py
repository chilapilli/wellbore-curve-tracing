import json
import os

import numpy as np
import pandas as pd
import pytest

import metric
from viewer import versions as V

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASE_SUB = os.path.join(ROOT, "outputs", "analysis", "base_repro", "submission_val.csv")


@pytest.fixture
def vdir(tmp_path, monkeypatch):
    monkeypatch.setenv("ROGII_VIEWER_DIR", str(tmp_path / "viewer"))
    return tmp_path


def base_rows(n):
    return pd.read_csv(BASE_SUB, dtype={"id": str}).head(n)


def test_make_test_list_strata(tmp_path):
    path = tmp_path / "wells.txt"
    ids = V.make_test_list(str(path), seed=0)
    assert len(ids) == 150
    modes = [V.scan_mode("test", i) for i in ids]
    assert modes.count("1") == 50 and modes.count("P") == 50
    assert open(path).readline().startswith("#")
    assert V.make_test_list(str(path), seed=0) == ids


def test_score_version_matches_metric(vdir):
    rows = base_rows(3)
    csv = vdir / "sub.csv"; rows.to_csv(csv, index=False)
    V.import_curves("t", str(csv))
    got = V.score_version("t")
    sol = pd.read_csv(os.path.join(ROOT, "data", "raw", "train_curves_b12.csv"), dtype={"id": str})
    sol = sol[sol.id.isin(rows.id)].reset_index(drop=True); sol["Usage"] = "Public"
    per = metric.score_per_well(sol, rows, "id")
    assert got["overall"] == pytest.approx(np.mean([v for v in per.values() if v is not None]), abs=1e-12)
    err = pd.read_csv(os.path.join(V.vdir("t"), "errors.csv"))
    assert list(err.columns) == ["id", "side", "curve", "ya", "category", "F", "cost", "length", "x0", "y0", "x1", "y1"]


def test_partial_version(vdir):
    rows = base_rows(2)
    test_id = pd.read_csv(os.path.join(ROOT, "data", "raw", "sample_submission.csv"), dtype={"id": str}).id[0]
    rows = pd.concat([rows, pd.DataFrame({"id": [test_id], "curves": ["[[[10,10],[10,500]]]"]})])
    csv = vdir / "sub.csv"; rows.to_csv(csv, index=False)
    V.import_curves("p", str(csv))
    scores = V.score_version("p")
    (info,) = V.list_versions()
    assert info["wells"] == {"b12": 2, "test": 1}
    assert scores["n"] == 2 and scores["test_mix"] is None


def test_npz_roundtrip(vdir, tmp_path):
    wid = base_rows(1).id[0]
    src = tmp_path / "npy"; src.mkdir()
    a = np.random.default_rng(0).integers(0, 256, (10, 7), dtype=np.uint8)
    np.save(src / f"{wid}.npy", a)
    V.import_probs("n", [str(src)], [wid])
    assert np.array_equal(np.load(os.path.join(V.vdir("n"), "probs", f"{wid}.npz"))["p"], a)


def test_paths_in_the_repo_are_stored_relative(vdir):
    # version folders get copied between teammates' machines: a path under someone's home folder means nothing there
    V.write_meta("w", kind="weights", weights=os.path.join(ROOT, "checkpoints", "x.pt"))
    assert V.meta("w")["weights"] == "checkpoints/x.pt"
    V.write_meta("o", kind="weights", weights="/elsewhere/y.pt")
    assert V.meta("o")["weights"] == "/elsewhere/y.pt"


def test_each_version_says_where_it_comes_from(vdir):
    V.write_meta("w", kind="weights", weights="checkpoints/x.pt", note="Trained on b01-b11 on Kaggle.")
    V.write_meta("p", kind="postprocess", base="w", probs_from="w", pp={"MIN_TRACK": 2400.0})
    V.write_meta("c", kind="curves", source="outputs/k.csv")
    about = {v["name"]: v["about"] for v in V.list_versions()}
    assert about["w"] == "Checkpoint checkpoints/x.pt. Trained on b01-b11 on Kaggle."
    assert about["p"] == "Maps of w, post-processing MIN_TRACK=2400."
    assert about["c"] == "Curves from outputs/k.csv."


def test_track_lines(tmp_path, monkeypatch):
    import json as _json
    from viewer import versions as VV
    folder = tmp_path / "raw" / "test_images_01"
    folder.mkdir(parents=True)
    monkeypatch.setattr(VV, "image_file", lambda s, w: str(folder / f"{w}.tif"))
    monkeypatch.setenv("ROGII_CLEANED", str(tmp_path / "clean"))
    assert VV.track_lines("test", "abcdef01", 3000) is None                  # not cleaned yet
    out = tmp_path / "clean" / "test_images_01"
    out.mkdir(parents=True)
    (out / "abcdef01.png").write_bytes(b"")
    bands = [{"y0": 0, "y1": 1000, "tracks": [[10, 100], [200, 300]], "trusted": True, "dividers": []},
             {"y0": 1000, "y1": 2000, "tracks": [[12, 102], [202, 302]], "trusted": True, "dividers": []},
             {"y0": 2000, "y1": 2500, "tracks": [], "trusted": False, "dividers": []},
             {"y0": 2500, "y1": 3000, "tracks": [[10, 300]], "trusted": True, "dividers": []}]
    (out / "abcdef01.tracks.json").write_text(_json.dumps(bands))
    t = VV.track_lines("test", "abcdef01", 3000)
    assert t["n"] == 2 and t["untrusted"] == [[2000, 2500]]
    assert len(t["borders"]) == 6                         # 4 borders over rows 0-1999, then 2 for the single track
    left = t["borders"][0]
    assert left[0] == [10.0, 0] and left[-1] == [12.0, 1999] and len(left) < 10   # thinned to where it bends
    assert {b[0][0] for b in t["borders"] if b[0][1] == 2500} == {10.0, 300.0}
