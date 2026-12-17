import csv

import pytest

from viewer import notes as N

SETS = {"b12": ["b1", "b2"], "test": ["t1"]}


@pytest.fixture
def nd(tmp_path, monkeypatch):
    monkeypatch.setenv("ROGII_NOTES_DIR", str(tmp_path))
    monkeypatch.setattr(N, "me", lambda: "bob")
    return tmp_path


def entry(**kw):
    e = dict(set="b12", well="b1", version="v1", key="gt:0:1600", y0=1600, y1=3200, x=40, type="merged", note="two logs")
    e.update(kw)
    return e


def test_roundtrip_and_delete(nd):
    N.save(entry(), SETS)
    (row,) = N.read_all()
    assert row["author"] == "bob" and row["note"] == "two logs" and row["type"] == "merged"
    N.save(entry(note=""), SETS)
    assert N.read_all() == []


def test_rejects_wrong_set(nd):
    with pytest.raises(ValueError):
        N.save(entry(well="t1"), SETS)
    with pytest.raises(ValueError):
        N.save(entry(set="test", well="t1", type="nope"), SETS)


def test_test_note_with_hand_picked_type(nd):
    N.save(entry(set="test", well="t1", version="v1", key="pt:500:40", type="missed"), SETS)
    assert N.read_all()[0]["set"] == "test"


def test_teammates_visible_not_writable(nd):
    alice = nd / "alice.csv"
    with open(alice, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=N.FIELDS); w.writeheader()
        w.writerow({**{k: "" for k in N.FIELDS}, **{k: str(v) for k, v in entry(note="alice says").items()}})
    before = alice.read_bytes()
    N.save(entry(), SETS)
    assert sorted(r["author"] for r in N.read_all()) == ["alice", "bob"]
    assert alice.read_bytes() == before


def test_sorted_file(nd):
    N.save(entry(key="b", y0=5000, y1=5100), SETS)
    N.save(entry(key="a", y0=100, y1=200), SETS)
    rows = list(csv.DictReader(open(nd / "bob.csv")))
    assert [r["y0"] for r in rows] == ["100", "5000"]


def test_uncommitted_counts_untracked(nd):
    N.save(entry(), SETS)
    assert N.uncommitted() == 1
    assert "bob.csv" in N.commit_command()
