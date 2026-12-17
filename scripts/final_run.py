"""The final run: all 1,000 test wells, shared between laptops in units of about 2 hours. Guide: docs/FINAL_RUN.md.

Teammates (each laptop, as often as you like):
  python scripts/final_run.py go --units 3        # claim the next 3 free units, run them, pack the results
  python scripts/final_run.py status              # who has what, what is done

Merging (one machine):
  python scripts/final_run.py merge ~/Downloads/final_*.zip [--from-dir DIR]   # collect, then write the submission
  python scripts/final_run.py fill                # decode every test well still missing, on this machine

Other commands: check (the preflight alone), claim N, run [--units U07 U08], pack, release U07, make-units (once, by
whoever froze the run). The decoder is frozen: r18_v2 + stage 4 defaults, identical to outputs/analysis/s4_repro_84
(0.7163 on the 84 b12 wells). `check` refuses to run if the code, the weights or the gap costs differ.
"""
import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONF = f"{ROOT}/configs/final_run"
UNITS = f"{CONF}/units.csv"
CLAIMS = f"{CONF}/claims"
FROZEN = f"{CONF}/frozen.json"
OUT = f"{ROOT}/outputs/final_run"
WELLS = f"{OUT}/wells"
GAP_STATS = f"{ROOT}/outputs/analysis/gap_stats.json"
CKPT = f"{ROOT}/checkpoints/unet3_r18_v2.pt"
SAMPLE = f"{ROOT}/tools/sample_submission.csv"
PY = sys.executable

UNIT_S = 7200          # seconds of work a unit is filled to, on an M5 Air
BIG_MPX = 300          # wells larger than this go in "big" units: an 8 GB laptop fails or swaps on them
BIG_RAM_GB = 16        # a big unit needs at least this much memory
EST = (60.0, 2.4)      # seconds a well on an M5 Air: a + b Mpx (mean 250 s at 78 Mpx, the 100-well run of 12-12)
FROZEN_FILES = ["scripts/predict_test.py", "scripts/download.py", "src/rogii/decode/*.py", "src/rogii/cut.py",
                "src/rogii/tracks2.py", "src/rogii/images.py", "src/rogii/io.py", "src/rogii/paths.py",
                "pipeline/unet/*.py", "pipeline/preprocessing.py"]


# ------------------------------------------------------------------------------------------------------------ helpers
def git(*args, check=True):
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    if check and r.returncode:
        raise SystemExit(f"git {' '.join(args)} failed:\n{r.stderr.strip()}")
    return r


def who():
    name = git("config", "user.name", check=False).stdout.strip()
    if not name:
        raise SystemExit("set your name first: git config user.name <your GitHub name>")
    return name


def ram_gb():
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def frozen_files():
    out = []
    for pat in FROZEN_FILES:
        out += sorted(glob.glob(f"{ROOT}/{pat}"))
    return [os.path.relpath(f, ROOT) for f in out]


def units():
    return pd.read_csv(UNITS, dtype={"id": str, "unit": str})


def unit_ids(u):
    d = units()
    ids = list(d[d.unit == u].id)
    if not ids:
        raise SystemExit(f"no unit {u}: see python scripts/final_run.py status")
    return ids


def read_claim(u):
    path = f"{CLAIMS}/{u}.json"
    return json.load(open(path)) if os.path.exists(path) else None


def write_claim(u, rec):
    os.makedirs(CLAIMS, exist_ok=True)
    with open(f"{CLAIMS}/{u}.json", "w") as fh:
        json.dump(rec, fh, indent=1, sort_keys=True)
        fh.write("\n")


def now():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M")


def done_here(ids):
    """Ids with a finished well file in outputs/final_run/wells/."""
    out = []
    for w in ids:
        try:
            json.load(open(f"{WELLS}/{w}.json"))["curves"]
            out.append(w)
        except (OSError, ValueError, KeyError):
            pass
    return out


def push_claims(message, files, attempts=5):
    """Commit the claim files and push; on a rejected push (someone else pushed first), undo, pull and say so. The
    caller re-reads the claims and tries again, so two laptops never hold the same unit."""
    git("add", *files)
    git("commit", "-m", message, "--", *files)
    r = git("push", check=False)
    if r.returncode == 0:
        return True
    git("reset", "--soft", "HEAD~1")                   # undo the local commit, then the files themselves
    git("restore", "--staged", "--", *files, check=False)
    for f in files:
        rel = os.path.relpath(f, ROOT)
        if git("cat-file", "-e", f"HEAD:{rel}", check=False).returncode == 0:
            git("checkout", "HEAD", "--", rel)         # a status update: back to the pushed version
        elif os.path.exists(f):
            os.remove(f)                               # a new claim: gone
    git("pull", "--rebase")
    return False


def require_clean():
    dirty = git("status", "--porcelain", "--untracked-files=no").stdout.strip()
    if dirty:
        raise SystemExit("your copy of the repo has local changes to tracked files; claims are pushed with git, so "
                         "commit or stash them first:\n" + dirty)


# ---------------------------------------------------------------------------------------------------------- make-units
def make_units(a):
    """Once, on the machine that froze the run: the 1,000 test ids in predict_test's random order (seed 0), the first
    100 as unit T100 (decoded earlier: outputs/submissions/test100), the rest packed in that order into
    units of about UNIT_S seconds; wells over BIG_MPX in units of their own."""
    sys.path.insert(0, f"{ROOT}/scripts")
    from predict_test import pick_ids
    ids = pick_ids(SAMPLE, 1000, 0)
    m = pd.read_csv(f"{ROOT}/outputs/analysis/data_stats/modes.csv", dtype={"id": str})
    m = m[m.set == "test"].set_index("id")
    rows = []
    for w in ids[:100]:
        mpx = m.loc[w, "W"] * m.loc[w, "H"] / 1e6
        rows.append(("T100", w, m.loc[w, "mode"], round(mpx, 1), round(EST[0] + EST[1] * mpx), mpx > BIG_MPX))
    for big in (False, True):
        k, acc, n = 0, 0.0, 0
        prefix = "B" if big else "U"
        for w in ids[100:]:
            mpx = m.loc[w, "W"] * m.loc[w, "H"] / 1e6
            if (mpx > BIG_MPX) != big:
                continue
            est = EST[0] + EST[1] * mpx
            if acc and acc + est / 2 > UNIT_S:     # close the unit when this well would overfill it by more than half
                k, acc = k + 1, 0.0
            rows.append((f"{prefix}{k + 1:02d}", w, m.loc[w, "mode"], round(mpx, 1), round(est), big))
            acc += est
    d = pd.DataFrame(rows, columns=["unit", "id", "mode", "mpx", "est_s", "big"])
    assert sorted(d.id) == sorted(ids) and d.id.is_unique
    os.makedirs(CONF, exist_ok=True)
    d.to_csv(UNITS, index=False)
    files = {f: sha(f"{ROOT}/{f}") for f in frozen_files()}
    json.dump({"decoder": "r18_v2 + stage 4 defaults (= outputs/analysis/s4_repro_84, 0.7163 on 84 b12 wells)",
               "checkpoint": {"path": os.path.relpath(CKPT, ROOT), "sha256": sha(CKPT)},
               "gap_costs": json.load(open(GAP_STATS))["costs"], "files": files},
              open(FROZEN, "w"), indent=1)
    shutil.copyfile(GAP_STATS, f"{CONF}/gap_stats.json")
    s = d.groupby("unit").agg(n=("id", "size"), est_h=("est_s", lambda x: x.sum() / 3600), big=("big", "max"))
    print(s.to_string())
    print(f"{len(s)} units; work {d.est_s.sum() / 3600:.0f} h on an M5 Air, {d[d.unit != 'T100'].est_s.sum() / 3600:.0f}"
          f" h without T100")


# --------------------------------------------------------------------------------------------------------------- check
def check(a=None, quiet=False):
    """Everything a laptop needs before a unit, so a run never produces curves that differ from the frozen ones."""
    problems = []
    fz = json.load(open(FROZEN))
    for f, h in fz["files"].items():
        if not os.path.exists(f"{ROOT}/{f}"):
            problems.append(f"missing {f}: git pull")
        elif sha(f"{ROOT}/{f}") != h:
            problems.append(f"{f} differs from the frozen code: git pull, and undo any local change to it")
    if not os.path.exists(CKPT):
        problems.append(f"no {os.path.relpath(CKPT, ROOT)}: train it (docs/stages/3-unet.md, 57 MB) and put it in checkpoints/")
    elif sha(CKPT) != fz["checkpoint"]["sha256"]:
        problems.append(f"{os.path.relpath(CKPT, ROOT)} is not the frozen weights (sha256 differs): get it again")
    if not os.path.exists(GAP_STATS):              # the decoder reads its gap costs from here; without, it guesses
        os.makedirs(os.path.dirname(GAP_STATS), exist_ok=True)
        shutil.copyfile(f"{CONF}/gap_stats.json", GAP_STATS)
        print(f"wrote {os.path.relpath(GAP_STATS, ROOT)} from configs/final_run/", flush=True)
    if json.load(open(GAP_STATS)).get("costs") != fz["gap_costs"]:
        problems.append(f"{os.path.relpath(GAP_STATS, ROOT)} differs from the frozen gap costs: delete it and run "
                        f"check again (it is rewritten from configs/final_run/gap_stats.json)")
    sys.path.insert(0, f"{ROOT}/scripts")
    try:
        from predict_test import load_env
        load_env()
    except Exception:
        pass
    if not (os.environ.get("KAGGLE_API_TOKEN") or os.path.exists(os.path.expanduser("~/.kaggle/access_token"))):
        problems.append("no Kaggle token: put KAGGLE_API_TOKEN=... in .env (repo root) or the token in "
                        "~/.kaggle/access_token (see docs/GETTING_DATA.md); accept the competition rules on Kaggle")
    for mod in ("numba", "torch", "cv2", "skimage", "PIL"):
        try:
            __import__(mod)
        except ImportError:
            problems.append(f"python package {mod} missing: uv pip install -r requirements.txt")
    free = shutil.disk_usage(ROOT).free / 2 ** 30
    if free < 8:
        problems.append(f"only {free:.0f} GB free on disk: the largest scan is 1.8 GB; free at least 8 GB")
    if problems:
        raise SystemExit("Not ready:\n  - " + "\n  - ".join(problems))
    if not quiet:
        print(f"Ready: frozen code, weights and gap costs match; {ram_gb():.0f} GB RAM "
              f"({'big units allowed' if ram_gb() >= BIG_RAM_GB else 'normal units only'}); {free:.0f} GB free.")


# --------------------------------------------------------------------------------------------------------------- claim
def claim(n, big=None):
    """Claim the next n free units (big ones only with BIG_RAM_GB of memory), pushed to git so nobody else takes them."""
    require_clean()
    me = who()
    allow_big = ram_gb() >= BIG_RAM_GB if big is None else big
    for _ in range(6):
        git("pull", "--rebase")
        d = units()
        order = [u for u in dict.fromkeys(d.unit) if u != "T100"]
        bigs = set(d[d.big].unit)
        free = [u for u in order if read_claim(u) is None and (allow_big or u not in bigs)]
        if allow_big:                              # a big machine takes the big units first: nobody else can
            free = sorted(free, key=lambda u: u not in bigs)
        take = free[:n]
        if not take:
            print("No free units left" + ("" if allow_big else " that fit this laptop's memory") + ".")
            return []
        files = []
        for u in take:
            write_claim(u, {"unit": u, "who": me, "claimed": now(), "status": "claimed",
                            "wells": int((d.unit == u).sum()), "est_h": round(d[d.unit == u].est_s.sum() / 3600, 1)})
            files.append(f"{CLAIMS}/{u}.json")
        if push_claims(f"Final run: {me} claims {' '.join(take)}", files):
            print(f"Claimed {' '.join(take)} for {me}.")
            return take
        print("Someone claimed at the same moment; trying again.", flush=True)
    raise SystemExit("could not push the claim after 6 tries: check your network and git access, then try again")


def release(a):
    require_clean()
    git("pull", "--rebase")
    for u in a.units:
        rec = read_claim(u)
        if rec is None:
            print(f"{u} is not claimed")
            continue
        os.remove(f"{CLAIMS}/{u}.json")
        git("rm", "-q", "--cached", f"{CLAIMS}/{u}.json", check=False)
    git("commit", "-m", f"Final run: {who()} releases {' '.join(a.units)}", check=False)
    git("push")
    print(f"Released {' '.join(a.units)}: anyone can claim them again.")


# ----------------------------------------------------------------------------------------------------------------- run
def my_open_units():
    me = who()
    out = []
    for f in sorted(glob.glob(f"{CLAIMS}/*.json")):
        rec = json.load(open(f))
        if rec["who"] == me and rec["status"] != "done":
            out.append(rec["unit"])
    return out


def run_units(us, retries=1):
    """Decode every well of the units, one unit at a time (each a predict_test.py --ids run; a run that stops resumes
    where it was), retry the failed wells once, and mark each unit done in git when all its wells are decoded."""
    check(quiet=True)
    os.makedirs(f"{OUT}/units", exist_ok=True)
    for i, u in enumerate(us, 1):
        ids = unit_ids(u)
        path = f"{OUT}/units/{u}.txt"
        with open(path, "w") as fh:
            fh.write("".join(f"{w}\n" for w in ids))
        t = dt.datetime.now()
        print(f"\n=== {u} ({i}/{len(us)}): {len(ids)} wells, started {t:%H:%M} ===", flush=True)
        for attempt in range(1 + retries):
            if len(done_here(ids)) == len(ids):
                break
            if attempt:
                print(f"--- {u}: retrying {len(ids) - len(done_here(ids))} failed wells", flush=True)
            subprocess.run([PY, f"{ROOT}/scripts/predict_test.py", "--n", "1000", "--seed", "0", "--ids", path,
                            "--out", OUT], cwd=ROOT)
        got = done_here(ids)
        mins = (dt.datetime.now() - t).total_seconds() / 60
        missing = sorted(set(ids) - set(got))
        rec = read_claim(u) or {"unit": u, "who": who()}
        rec.update({"status": "done" if not missing else "partial", "finished": now(), "decoded": len(got),
                    "minutes": round(mins), "missing": missing})
        write_claim(u, rec)
        for _ in range(3):                         # best effort: the results are safe on disk either way
            try:
                if push_claims(f"Final run: {rec['who']} {rec['status']} {u} ({len(got)}/{len(ids)})",
                               [f"{CLAIMS}/{u}.json"]):
                    break
                write_claim(u, rec)
            except SystemExit as e:
                print(f"(could not push the status of {u}: {e}; it is saved locally)", flush=True)
                break
        print(f"=== {u}: {len(got)}/{len(ids)} wells in {mins:.0f} min" +
              (f"; not decoded: {', '.join(missing)} (fill reruns them)" if missing else ""), flush=True)


def run(a):
    us = a.units or my_open_units()
    if not us:
        raise SystemExit("no units to run: claim some first (python scripts/final_run.py go --units N)")
    run_units(us)
    pack(None)


def go(a):
    check(quiet=False)
    take = claim(a.units, a.big)
    if take:
        run_units(take)
        pack(None)


# ---------------------------------------------------------------------------------------------------------------- pack
def pack(a):
    """One zip of every finished well on this laptop, to send to the machine that merges. Safe to send more than once: merging
    the same well twice changes nothing."""
    got = sorted(glob.glob(f"{WELLS}/*.json"))
    if not got:
        print("Nothing decoded here yet.")
        return None
    os.makedirs(f"{OUT}/send", exist_ok=True)
    path = f"{OUT}/send/final_{who()}_{dt.datetime.now():%m%d-%H%M}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in got:
            z.write(f, f"wells/{os.path.basename(f)}")
    print(f"\nPacked {len(got)} wells -> {path} ({os.path.getsize(path) / 1e6:.0f} MB).\n"
          f"Send that file to the machine that merges. Keep it until the submission is in.")
    return path


# --------------------------------------------------------------------------------------------------------------- merge
def merge(a):
    """Collect every machine's zips (and any wells/ folder, e.g. outputs/submissions/test100/wells) into
    outputs/final_run/wells/, then write outputs/final_run/submission.csv.zip from every well decoded so far."""
    os.makedirs(WELLS, exist_ok=True)
    test_ids = set(units().id)
    added = same = conflict = 0

    def take(name, data):
        nonlocal added, same, conflict
        w = os.path.basename(name)[:-5]
        if w not in test_ids:
            return
        rec = json.loads(data)
        json.loads(rec["curves"])                  # a broken file stops here, not on Kaggle
        dst = f"{WELLS}/{w}.json"
        if os.path.exists(dst):
            old = json.load(open(dst))
            if old["curves"] == rec["curves"]:
                same += 1
            else:
                conflict += 1                      # two decodes of one well differ: keep the first, report it
                print(f"  {w}: a second decode differs from the one kept (same frozen code should not do this)")
            return
        with open(dst, "w") as fh:
            json.dump(rec, fh)
        added += 1

    for zp in a.zips:
        with zipfile.ZipFile(zp) as z:
            for n in z.namelist():
                if n.endswith(".json"):
                    take(n, z.read(n))
    for d in a.from_dir or []:
        for f in glob.glob(f"{d}/*.json"):
            take(f, open(f).read())
    print(f"merged: {added} new wells, {same} already here, {conflict} conflicting")
    write_submission()


def write_submission():
    sys.path.insert(0, f"{ROOT}/scripts")
    sys.path.insert(0, f"{ROOT}/src")
    from predict_test import write_zip
    d = units()
    got = set(done_here(list(d.id)))
    rows = {w: json.load(open(f"{WELLS}/{w}.json"))["curves"] for w in got}
    by_unit = d.assign(done=d.id.isin(got)).groupby("unit").done.agg(["sum", "size"])
    open_units = by_unit[by_unit["sum"] < by_unit["size"]]
    print(f"{len(got)}/1000 wells decoded." + (" Units not complete: " + ", ".join(
        f"{u} {r['sum']}/{r['size']}" for u, r in open_units.iterrows()) if len(open_units) else ""))
    zp = f"{OUT}/submission.csv.zip"
    write_zip(rows, SAMPLE, zp)
    print(f"-> {zp} ({os.path.getsize(zp) / 1e6:.0f} MB); every missing well is written [] and scores 0.")
    subprocess.run([PY, f"{ROOT}/scripts/check_submission.py", zp], cwd=ROOT)
    if len(got) < 1000:
        print("Still missing wells: wait for teammates' zips, or decode them here with: "
              "python scripts/final_run.py fill")


def fill(a):
    """Decode, on this machine, every test well not yet in outputs/final_run/wells/, then write the submission."""
    check(quiet=True)
    d = units()
    have = set(done_here(list(d.id)))             # once: each call reads every well file (GBs)
    missing = [w for w in d.id if w not in have]
    if a.only_unclaimed:
        claimed = {f[:-5].split("/")[-1] for f in glob.glob(f"{CLAIMS}/*.json")}
        missing = [w for w, u in zip(d.id, d.unit) if w in set(missing) and u not in claimed]
    if not missing:
        print("Nothing missing.")
    else:
        os.makedirs(f"{OUT}/units", exist_ok=True)
        path = f"{OUT}/units/fill.txt"
        with open(path, "w") as fh:
            fh.write("".join(f"{w}\n" for w in missing))
        print(f"decoding {len(missing)} missing wells (about "
              f"{d[d.id.isin(missing)].est_s.sum() / 3600:.1f} h on an M5)", flush=True)
        subprocess.run([PY, f"{ROOT}/scripts/predict_test.py", "--n", "1000", "--seed", "0", "--ids", path,
                        "--out", OUT], cwd=ROOT)
    write_submission()


# -------------------------------------------------------------------------------------------------------------- status
def status(a):
    git("pull", "--rebase", check=False)
    d = units()
    s = d.groupby("unit", sort=False).agg(wells=("id", "size"), est_h=("est_s", lambda x: x.sum() / 3600),
                                          big=("big", "max"))
    rows = []
    for u, r in s.iterrows():
        c = read_claim(u) if u != "T100" else {"who": "-", "status": "done (test100)"}
        rows.append((u, r.wells, f"{r.est_h:.1f}", "big" if r.big else "", (c or {}).get("who", "-"),
                     (c or {}).get("status", "free"), len(done_here(list(d[d.unit == u].id)))))
    t = pd.DataFrame(rows, columns=["unit", "wells", "est_h", "size", "who", "status", "here"])
    print(t.to_string(index=False))
    n_done = sum(1 for _, r in t.iterrows() if str(r.status).startswith("done"))
    print(f"\n{n_done}/{len(t)} units done, {(t.status == 'claimed').sum()} claimed, {(t.status == 'free').sum()} "
          f"free; {len(done_here(list(d.id)))}/1000 wells on this machine.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("go", help="claim N units, run them, pack the results")
    g.add_argument("--units", type=int, required=True, help="how many units (about 2 h each on an M4/M5 Air)")
    g.add_argument("--big", action=argparse.BooleanOptionalAction, default=None,
                   help="allow units of very large scans (default: only with 16 GB of RAM or more)")
    c = sub.add_parser("claim", help="claim N units without running them")
    c.add_argument("n", type=int)
    r = sub.add_parser("run", help="run your claimed units (or the ones named)")
    r.add_argument("--units", nargs="*", default=None)
    rl = sub.add_parser("release", help="give units back")
    rl.add_argument("units", nargs="+")
    m = sub.add_parser("merge", help="collect zips and write the submission")
    m.add_argument("zips", nargs="*")
    m.add_argument("--from-dir", nargs="*", default=None, help="folders of <id>.json well files")
    f = sub.add_parser("fill", help="decode the missing wells here, then write the submission")
    f.add_argument("--only-unclaimed", action="store_true", help="skip wells of units someone has claimed")
    for name in ("status", "pack", "check", "make-units"):
        sub.add_parser(name)
    a = ap.parse_args(argv)
    {"go": go, "claim": lambda a: claim(a.n), "run": run, "release": release, "merge": merge, "fill": fill,
     "status": status, "pack": pack, "check": check, "make-units": make_units}[a.cmd](a)


if __name__ == "__main__":
    main()
