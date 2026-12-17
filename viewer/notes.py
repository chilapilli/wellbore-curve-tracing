"""Viewer notes, shared through git: one CSV per person in docs/viewer-notes/<git user.name>.csv.

You only ever write your own file, so two people never edit the same file and `git pull` never conflicts on notes.
Every file in the folder is read, so after a pull everyone's notes show, each with its author (the file name).
A row is keyed by (set, well, version, key); key is a card id (gt:<curve>:<window row>, pred:<curve>:<window row>)
or a point (pt:<row>:<column>), or `well` for an overall note on the whole well. Saving an empty note removes the row. The file is rewritten atomically and kept
sorted so that diffs stay small.
"""
import csv
import io
import os
import re
import subprocess
import threading
from datetime import datetime

from rogii.paths import ROOT

FIELDS = ["set", "well", "version", "key", "y0", "y1", "x", "type", "note", "updated"]
KEY = ("set", "well", "version", "key")
NOTE_TYPES = ["missed", "merged", "split", "impure", "weak", "duplicate", "flat", "vertical", "other", "note"]
MAX_NOTE = 4000
_lock = threading.Lock()


def notes_dir():
    return os.environ.get("ROGII_NOTES_DIR", os.path.join(ROOT, "docs", "viewer-notes"))


def me():
    try:
        name = subprocess.run(["git", "-C", ROOT, "config", "user.name"], capture_output=True, text=True).stdout
    except OSError:
        name = ""
    return re.sub(r"[^A-Za-z0-9_.-]", "", name.strip()) or "anonymous"


def my_file():
    return os.path.join(notes_dir(), f"{me()}.csv")


def _rows(text):
    return [{k: (r.get(k) or "") for k in FIELDS} for r in csv.DictReader(io.StringIO(text))]


def _read(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return _rows(f.read())


def read_all():
    """Every note in the folder, each with `author` (its file name)."""
    d = notes_dir()
    out = []
    for name in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if name.endswith(".csv"):
            out += [dict(r, author=name[:-4]) for r in _read(os.path.join(d, name))]
    return out


def check(entry, sets):
    """A note from the page, validated and normalised to strings. sets: {set: [well ids]}."""
    if not isinstance(entry, dict):
        raise ValueError("note must be an object")
    s, well = str(entry.get("set")), str(entry.get("well"))
    if s not in sets or well not in sets[s]:
        raise ValueError(f"well {well} is not in the {s} set")
    if entry.get("type") not in NOTE_TYPES:
        raise ValueError(f"type must be one of {NOTE_TYPES}")
    version, key = str(entry.get("version") or "")[:80], str(entry.get("key") or "")[:120]
    if not key:
        raise ValueError("note needs a key")
    y0, y1 = int(entry["y0"]), int(entry["y1"])
    if not 0 <= y0 <= y1:
        raise ValueError("bad rows")
    x = entry.get("x")
    x = "" if x in (None, "") else str(int(x))
    note = str(entry.get("note") or "")[:MAX_NOTE].replace("\r\n", "\n").replace("\r", "\n").strip()
    return {"set": s, "well": well, "version": version, "key": key, "y0": str(y0), "y1": str(y1), "x": x,
            "type": entry["type"], "note": note}


def save(entry, sets):
    """Add, change or (empty note) remove one of your notes. Returns the stored row, or None if removed."""
    row = check(entry, sets)
    key = tuple(row[k] for k in KEY)
    path = my_file()
    with _lock:
        rows = [r for r in _read(path) if tuple(r[k] for k in KEY) != key]
        if row["note"]:
            row["updated"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            rows.append(row)
        rows.sort(key=lambda r: (r["set"], r["well"], r["version"], int(r["y0"]), r["key"]))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)
    return dict(row, author=me()) if row["note"] else None


def _rel():
    return os.path.relpath(my_file(), ROOT)


def uncommitted():
    """How many of your notes differ from the last commit (all of them if the file was never committed)."""
    now = {tuple(r[k] for k in FIELDS if k != "updated") for r in _read(my_file())}
    try:
        res = subprocess.run(["git", "-C", ROOT, "show", f"HEAD:{_rel()}"], capture_output=True, text=True)
        head = {tuple(r[k] for k in FIELDS if k != "updated") for r in _rows(res.stdout)} if res.returncode == 0 else set()
    except OSError:
        head = set()
    return len(now ^ head)


def commit_command():
    return f'git add {_rel()} && git commit -m "Viewer notes ({me()})" && git push'


def _git(*args):
    # never wait on a password prompt: a push that needs one fails with git's message instead
    return subprocess.run(["git", "-C", ROOT, *args], capture_output=True, text=True, timeout=120,
                          env=dict(os.environ, GIT_TERMINAL_PROMPT="0"))


def _said(res):
    lines = [x.strip() for x in (res.stderr + "\n" + res.stdout).splitlines() if x.strip()]
    return lines[-1] if lines else f"git exited with {res.returncode}"


def unpushed():
    """Commits of your notes file that the remote branch does not have yet; None if the branch tracks no remote."""
    res = _git("rev-list", "--count", "@{upstream}..HEAD", "--", _rel())
    return int(res.stdout) if res.returncode == 0 else None


def share():
    """The notes bar's Share button: commit your notes file (that file only, whatever else is staged or changed) and
    push it. If the push is refused because the remote has newer commits, pull them (rebase) first, but only when
    nothing else in the repo is uncommitted, and abort on a conflict: other work is never touched.
    Returns (ok, message)."""
    rel, who = _rel(), me()
    if rel.startswith(".."):
        return False, f"your notes file ({my_file()}) is outside the repo, so there is nothing to commit or push"
    try:
        if os.path.exists(my_file()) and _git("status", "--porcelain", "--", rel).stdout.strip():
            _git("add", "--", rel)
            res = _git("commit", "-m", f"Viewer notes ({who})", "--only", "--", rel)
            if res.returncode:
                return False, f"not committed: {_said(res)}"
        if unpushed() == 0:
            return True, "nothing new to share: your notes are all pushed"
        if _git("push").returncode == 0:
            return True, f"pushed your notes ({rel})"
        if _git("status", "--porcelain", "--untracked-files=no").stdout.strip():
            return False, ("committed but not pushed: the remote has newer commits, and you have other uncommitted "
                           "changes, so the viewer did not pull. Run git pull --rebase, then click again")
        res = _git("pull", "--rebase")
        if res.returncode:
            _git("rebase", "--abort")
            return False, f"committed but not pushed: pulling the newer commits failed ({_said(res)}). " \
                          "Run git pull --rebase yourself, then click again"
        res = _git("push")
        if res.returncode:
            return False, f"committed but not pushed: {_said(res)}"
        return True, f"pulled the newer commits, then pushed your notes ({rel})"
    except subprocess.TimeoutExpired:
        return False, "git took over 2 minutes and was stopped; try again, or share from a terminal"
