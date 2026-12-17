"""predict_test.py: pick a random sample of test wells, and write a submission.csv.zip the scorer accepts.

The competition rejects a whole submission that breaks a format rule, so these pin the rules the driver itself is
responsible for: the id set, the whole-number coordinates, and that an unfinished well costs only its own score.
"""
import importlib.util
import json
import os
import zipfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("predict_test", os.path.join(HERE, "..", "scripts", "predict_test.py"))
pt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pt)


def sample(tmp_path, n=20):
    path = tmp_path / "sample_submission.csv"
    ids = [f"{i:08x}" for i in range(n)]
    pd.DataFrame({"id": ids, "curves": ["[]"] * n}).to_csv(path, index=False)
    return str(path), ids


def read_zip(path):
    with zipfile.ZipFile(path) as z:
        assert z.namelist() == ["submission.csv"], "Kaggle wants one csv, named submission.csv"
        return pd.read_csv(z.open("submission.csv"), dtype={"id": str})


def test_pick_ids_is_a_deterministic_subset_of_the_sample(tmp_path):
    path, ids = sample(tmp_path, 50)
    a = pt.pick_ids(path, 10, seed=0)
    assert len(a) == 10 and len(set(a)) == 10
    assert set(a) <= set(ids), "every submitted id must come from sample_submission.csv"
    assert a == pt.pick_ids(path, 10, seed=0), "the sample must be reproducible"
    assert a != pt.pick_ids(path, 10, seed=1), "a different seed must give a different sample"


def test_the_zip_holds_every_sample_id_and_leaves_unfinished_wells_empty(tmp_path):
    path, ids = sample(tmp_path, 20)
    out = str(tmp_path / "submission.csv.zip")
    pt.write_zip({ids[3]: "[[[1,2],[3,4]]]"}, path, out)
    df = read_zip(out)
    assert list(df["id"]) == ids, "a missing id scores 0 and risks rejection: write all of them"
    assert df.loc[df.id == ids[3], "curves"].iloc[0] == "[[[1,2],[3,4]]]"
    assert set(df.loc[df.id != ids[3], "curves"]) == {"[]"}, "wells not decoded must be []"


def test_coordinates_are_written_as_whole_numbers(tmp_path):
    path, ids = sample(tmp_path, 5)
    out = str(tmp_path / "submission.csv.zip")
    pt.write_zip({ids[0]: pt.row([[(1, 2), (3, 4)]])}, path, out)
    cell = read_zip(out).loc[lambda d: d.id == ids[0], "curves"].iloc[0]
    assert "." not in cell, f"floats inflate the file and break the format: {cell}"
    assert json.loads(cell) == [[[1, 2], [3, 4]]]


def test_a_gap_survives_as_null(tmp_path):
    path, ids = sample(tmp_path, 5)
    out = str(tmp_path / "submission.csv.zip")
    pt.write_zip({ids[0]: pt.row([[(1, 2), None, (3, 4)]])}, path, out)
    cell = read_zip(out).loc[lambda d: d.id == ids[0], "curves"].iloc[0]
    assert json.loads(cell) == [[[1, 2], None, [3, 4]]], "null marks a gap and must not be dropped"


class FakeKaggle:
    """Stands in for the network boundary only: it writes the file Kaggle would have sent."""
    def __init__(self, has=()):
        self.has, self.asked = set(has), []

    def fetch(self, remote, quiet=False):
        self.asked.append(remote)
        if remote not in self.has:
            return False
        path = os.path.join(pt.__dict__["_RAW_FOR_TESTS"], remote)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "wb").write(b"tif")
        return True


def use_raw(tmp_path, monkeypatch):
    raw = str(tmp_path / "raw")
    os.makedirs(raw, exist_ok=True)
    monkeypatch.setitem(pt.__dict__, "_RAW_FOR_TESTS", raw)
    monkeypatch.setenv("ROGII_DATA", raw)
    import rogii.paths
    monkeypatch.setattr(rogii.paths, "RAW", raw)
    return raw


def test_a_scan_already_on_disk_is_not_downloaded_and_not_ours_to_delete(tmp_path, monkeypatch):
    raw = use_raw(tmp_path, monkeypatch)
    os.makedirs(f"{raw}/test_images_02", exist_ok=True)
    open(f"{raw}/test_images_02/abc.tif", "wb").write(b"tif")
    dl = FakeKaggle(has=["test_images_01/abc.tif"])
    path, fetched = pt.ensure_scan("abc", dl)
    assert path == f"{raw}/test_images_02/abc.tif"
    assert dl.asked == [], "it was already on disk: do not spend a download on it"
    assert fetched is False, "deleting a scan the user already had would destroy their data"


def test_a_missing_scan_is_fetched_and_flagged_as_ours(tmp_path, monkeypatch):
    raw = use_raw(tmp_path, monkeypatch)
    dl = FakeKaggle(has=["test_images_02/xyz.tif"])
    path, fetched = pt.ensure_scan("xyz", dl)
    assert path == f"{raw}/test_images_02/xyz.tif" and os.path.exists(path)
    assert dl.asked == ["test_images_01/xyz.tif", "test_images_02/xyz.tif"], "try folder 01, then 02"
    assert fetched is True, "this run fetched it, so this run may delete it"


def test_a_well_in_neither_folder_is_reported_not_guessed(tmp_path, monkeypatch):
    use_raw(tmp_path, monkeypatch)
    path, fetched = pt.ensure_scan("nope", FakeKaggle())
    assert path is None and fetched is False


def test_a_run_that_decoded_nothing_writes_no_zip(tmp_path, monkeypatch):
    """An all-empty submission scores 0.00 and passes check_submission.py, so it is a trap: uploading it spends one
    of five daily slots to learn nothing. A run whose wells all failed must not leave an uploadable file."""
    use_raw(tmp_path, monkeypatch)
    out = tmp_path / "run"
    rc = pt.main(["--n", "3", "--no-download", "--out", str(out)])
    assert not os.path.exists(out / "submission.csv.zip"), "nothing was decoded: there is nothing to upload"
    assert rc is None, "main must not hand back a path to a file it refused to write"


def test_a_partial_run_still_writes_what_it_has(tmp_path, monkeypatch):
    """The opposite case: some wells decoded is the normal, useful outcome -- that is the whole sampling design."""
    path, ids = sample(tmp_path, 8)
    out = str(tmp_path / "part")
    os.makedirs(f"{out}/wells", exist_ok=True)
    zip_path = pt.write_zip({ids[1]: "[[[1,2],[3,4]]]"}, path, f"{out}/submission.csv.zip")
    assert os.path.exists(f"{out}/submission.csv.zip") and zip_path is not None


def test_load_env_fills_only_what_the_shell_has_not_set(tmp_path, monkeypatch):
    """A token in .env is useless unless something reads it: nothing in this repo did, so a .env written by hand
    looked like a fix and changed nothing. The shell still wins, so an export can override the file."""
    env = tmp_path / ".env"
    env.write_text("# a comment\nKAGGLE_API_TOKEN=from-the-file\nexport OTHER='quoted value'\nBLANK=\n\nbad line\n")
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.setenv("OTHER", "from-the-shell")
    found = pt.load_env(str(env))
    assert os.environ["KAGGLE_API_TOKEN"] == "from-the-file"
    assert os.environ["OTHER"] == "from-the-shell", "an exported value must win over the file"
    assert found == ["KAGGLE_API_TOKEN"], f"it must report what it set, by name only: {found}"
    assert "BLANK" not in os.environ, "an empty value is not a token"


def test_load_env_is_quiet_when_there_is_no_file(tmp_path):
    assert pt.load_env(str(tmp_path / "nope.env")) == []


def test_a_failure_is_recorded_on_disk_not_only_printed(tmp_path, monkeypatch):
    """A 6-hour run printed 24 failures and saved none, so the reasons lived only in a terminal scrollback. The
    error has to outlive the run, or the next person cannot tell a transient from a real bug."""
    use_raw(tmp_path, monkeypatch)
    out = tmp_path / "run"
    pt.main(["--n", "2", "--no-download", "--out", str(out)])
    log = out / "failed.json"
    assert log.exists(), "the failures must be written down"
    rec = json.loads(log.read_text())
    assert len(rec) == 2 and set(rec) == set(pt.pick_ids(pt.SAMPLE, 2, 0))
    assert all("FileNotFoundError" in v for v in rec.values()), f"the reason must be kept, not just the id: {rec}"


def test_a_well_that_later_succeeds_is_dropped_from_the_failure_log(tmp_path, monkeypatch):
    """The log is the run's current state, not an append-only history: a retried well that works must not stay
    listed as failed, or the count misleads the next reader."""
    use_raw(tmp_path, monkeypatch)
    out = tmp_path / "run2"
    os.makedirs(out / "wells", exist_ok=True)
    ids = pt.pick_ids(pt.SAMPLE, 2, 0)
    (out / "failed.json").write_text(json.dumps({i: "OldError: whatever" for i in ids}))
    json.dump({"curves": "[[[1,2],[3,4]]]", "mode": "RGB", "secs": 1.0},
              open(out / "wells" / f"{ids[0]}.json", "w"))
    pt.main(["--n", "2", "--no-download", "--out", str(out)])
    rec = json.loads((out / "failed.json").read_text())
    assert ids[0] not in rec, "it is decoded now: it must not still be listed as failed"
    assert ids[1] in rec


def test_shards_split_the_sample_into_disjoint_parts_that_cover_it():
    """Machines share the test run by shard: every well must land in exactly one shard, or a well is decoded twice
    (wasted hours) or never (scored 0)."""
    ids = [f"{i:08x}" for i in range(11)]
    parts = [pt.shard_ids(ids, f"{k}/3") for k in range(3)]
    assert sorted(sum(parts, [])) == sorted(ids)
    assert sum(len(p) for p in parts) == len(ids), "no well in two shards"
    for bad in ("3/3", "-1/3", "1", "a/b", "0/0"):
        try:
            pt.shard_ids(ids, bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} must be refused")


def cache_well(out, wid):
    os.makedirs(out / "wells", exist_ok=True)
    json.dump({"curves": "[[[1,2],[3,4]]]", "mode": "RGB", "secs": 1.0}, open(out / "wells" / f"{wid}.json", "w"))


def test_a_shard_writes_no_zip_and_the_merge_run_writes_all_of_them(tmp_path, monkeypatch):
    """A shard's zip would hold only its own wells and score a fraction: easy to upload by mistake. So a shard
    writes none; a run without --shard over the shared wells/ folder writes the whole one."""
    use_raw(tmp_path, monkeypatch)
    out = tmp_path / "run"
    ids = pt.pick_ids(pt.SAMPLE, 4, 0)
    for wid in pt.shard_ids(ids, "0/2"):
        cache_well(out, wid)
    pt.main(["--n", "4", "--no-download", "--out", str(out), "--shard", "0/2"])
    assert not (out / "submission.csv.zip").exists(), "a shard must not write an uploadable zip"
    for wid in pt.shard_ids(ids, "1/2"):                # the other machine's wells, copied in
        cache_well(out, wid)
    assert pt.main(["--n", "4", "--no-download", "--out", str(out)]) is not None
    sub = read_zip(out / "submission.csv.zip")
    assert (sub.set_index("id").loc[ids, "curves"] != "[]").all(), "the merge run must write every cached well"


def test_each_shard_keeps_its_own_failure_log(tmp_path, monkeypatch):
    """Shards on one folder must not overwrite each other's failure log."""
    use_raw(tmp_path, monkeypatch)
    out = tmp_path / "run"
    ids = pt.pick_ids(pt.SAMPLE, 4, 0)
    pt.main(["--n", "4", "--no-download", "--out", str(out), "--shard", "1/2"])
    assert not (out / "failed.json").exists()
    rec = json.loads((out / "failed_1of2.json").read_text())
    assert set(rec) == set(pt.shard_ids(ids, "1/2"))
