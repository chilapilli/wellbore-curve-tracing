"""The notes bar's Share button: commit your notes file (only that file) and push it, on throwaway git repos."""
import subprocess
from types import SimpleNamespace

import pytest

from viewer import notes as N

SETS = {"b12": ["b1", "b2"], "test": ["t1"]}
NOTE = dict(set="b12", well="b1", version="v1", key="gt:0:1600", y0=1600, y1=3200, x=40, type="merged", note="two logs")


def git(repo, *args):
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


def clone(remote, path, name):
    subprocess.run(["git", "clone", "-q", str(remote), str(path)], check=True, capture_output=True)
    git(path, "config", "user.name", name)
    git(path, "config", "user.email", f"{name}@example.com")
    return path


@pytest.fixture
def repo(tmp_path, monkeypatch):
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    a = clone(remote, tmp_path / "a", "bob")
    (a / "README.md").write_text("hello\n")
    git(a, "add", "README.md")
    git(a, "commit", "-qm", "start")
    git(a, "push", "-q", "-u", "origin", "main")
    monkeypatch.setattr(N, "ROOT", str(a))
    monkeypatch.setenv("ROGII_NOTES_DIR", str(a / "docs" / "viewer-notes"))
    return SimpleNamespace(remote=remote, a=a, tmp=tmp_path)


def remote_files(remote):
    """Files changed by the remote's last commit, and its message."""
    return git(remote, "show", "--name-only", "--format=%s", "main").split()


def test_share_commits_only_the_notes_file_and_pushes(repo):
    N.save(NOTE, SETS)
    (repo.a / "other.txt").write_text("staged, not mine to commit\n")
    git(repo.a, "add", "other.txt")
    (repo.a / "README.md").write_text("changed, not committed\n")
    ok, msg = N.share()
    assert ok, msg
    assert remote_files(repo.remote) == ["Viewer", "notes", "(bob)", "docs/viewer-notes/bob.csv"]
    assert git(repo.a, "diff", "--cached", "--name-only").split() == ["other.txt"]     # still staged
    assert (repo.a / "README.md").read_text() == "changed, not committed\n"
    assert N.uncommitted() == 0 and N.unpushed() == 0


def test_share_pulls_first_when_the_remote_moved_on(repo):
    b = clone(repo.remote, repo.tmp / "b", "sui")
    (b / "code.py").write_text("x = 1\n")
    git(b, "add", "code.py")
    git(b, "commit", "-qm", "teammate's work")
    git(b, "push", "-q")
    N.save(NOTE, SETS)
    ok, msg = N.share()
    assert ok, msg
    assert "pulled" in msg
    log = git(repo.remote, "log", "--format=%s", "main").splitlines()
    assert log[:2] == ["Viewer notes (bob)", "teammate's work"]


def test_share_never_pulls_over_uncommitted_work(repo):
    b = clone(repo.remote, repo.tmp / "b", "sui")
    (b / "code.py").write_text("x = 1\n")
    git(b, "add", "code.py")
    git(b, "commit", "-qm", "teammate's work")
    git(b, "push", "-q")
    N.save(NOTE, SETS)
    (repo.a / "README.md").write_text("half-done edit\n")
    ok, msg = N.share()
    assert not ok
    assert "git pull --rebase" in msg and "uncommitted" in msg
    assert (repo.a / "README.md").read_text() == "half-done edit\n"
    assert not (repo.a / "code.py").exists()                     # nothing was pulled
    assert N.uncommitted() == 0 and N.unpushed() == 1             # committed here, waiting to be pushed
    git(repo.a, "stash", "-q")                                    # once the tree is clean, the button finishes the job
    ok, msg = N.share()
    assert ok, msg
    assert N.unpushed() == 0


def test_share_with_nothing_new(repo):
    N.save(NOTE, SETS)
    assert N.share()[0]
    ok, msg = N.share()
    assert ok and "nothing" in msg


def test_share_refuses_a_notes_file_outside_the_repo(repo, monkeypatch):
    git(repo.a, "commit", "-q", "--allow-empty", "-m", "local work, not pushed")
    monkeypatch.setenv("ROGII_NOTES_DIR", str(repo.tmp / "elsewhere"))
    N.save(NOTE, SETS)
    ok, msg = N.share()
    assert not ok and "outside" in msg
    assert git(repo.remote, "log", "--format=%s", "main").splitlines() == ["start"]     # nothing pushed
