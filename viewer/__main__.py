"""Error viewer: b12 wells (scored, with error cards) and test wells (no labels, not scored), side by side with the
model's maps and curves, with notes shared through git. A local server (127.0.0.1 only) feeds viewer/page.html.

    python -m viewer                      # = serve: opens http://127.0.0.1:8766
    python -m viewer serve --port 8770 --no-browser
    python -m viewer setup                # first run: test-well list, baseline + MIN_TRACK 2400 versions, scores,
                                          # then baseline predictions on the 150 test wells (~1 h on a Mac);
                                          # needs checkpoints/baseline_b01_132w.pt. See docs/VIEWER.md.
    python -m viewer add NAME --weights checkpoints/x.pt [--wells default|b12|test|all-b12] [--note "where from"]
    python -m viewer add NAME --from-version BASE --set MIN_TRACK=2400 THRESHOLD=0.2
    python -m viewer add NAME --curves val_and_test.csv [--probs DIR_OF_NPY]
    python -m viewer rescore NAME
    python -m viewer list

A version is a folder in outputs/viewer/versions/ (see viewer/versions.py). `add` on an existing version only fills
in what is missing (wells without maps or curves), so it can be run again after a base version gains wells.
Notes: docs/viewer-notes/<git user.name>.csv; commit yours to share them.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, os.path.join(ROOT, "src"), os.path.join(ROOT, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from viewer import versions as V  # noqa: E402

BASELINE = "baseline_b01_132w"
BASELINE_WEIGHTS = os.path.join(ROOT, "checkpoints", f"{BASELINE}.pt")
BASELINE_NOTE = ("The organisers' baseline recipe (their notebook in baseline/, reproduced in src/rogii/), trained on "
                 "an Apple-silicon Mac on 132 b01 wells, 14 epochs. Not the organisers' own model, which is "
                 "trained on 500 wells.")
MINTRACK = "baseline_mintrack2400"
MINTRACK_NOTE = ("Same model and maps as baseline_b01_132w; drops traced pieces shorter than 2,400 skeleton pixels "
                 "instead of 100 (docs/BASELINE_ANALYSIS.md, improvement 1).")
BASELINE_MAPS = [os.path.join(ROOT, "outputs", f"probs_{BASELINE}"), os.path.join(ROOT, "outputs", "analysis",
                                                                                    "probs_extra")]


def wells_for(choice):
    """{set: [ids]} for --wells."""
    sets = V.well_sets()
    b12 = list(V.all_b12_ids()) if choice == "all-b12" else list(V.default_b12())
    return {"b12": b12 if choice in ("default", "b12", "all-b12") else [],
            "test": sets["test"] if choice in ("default", "test", "all-b12") else []}


def parse_set(pairs):
    out = {}
    for s in pairs or []:
        k, _, v = s.partition("=")
        if k not in V.PP_KEYS or not v:
            raise SystemExit(f"--set takes KEY=VALUE with KEY in {V.PP_KEYS}, got {s!r}")
        out[k] = float(v)
    return out


def add(a):
    name = a.name
    V.vdir(name)
    if a.weights:
        weights = os.path.abspath(a.weights)
        V.write_meta(name, kind="weights", weights=weights)
        for set_, ids in wells_for(a.wells).items():
            if ids:
                V.predict_wells(name, weights, set_, ids)
        V.postprocess_version(name, procs=a.procs)
    elif a.from_version:
        if a.from_version not in [v["name"] for v in V.list_versions()]:
            raise SystemExit(f"no version {a.from_version}")
        V.postprocess_version(name, parse_set(a.set), base=a.from_version, procs=a.procs)
    elif a.curves:
        V.import_curves(name, a.curves, a.probs)
    else:
        raise SystemExit("give --weights, --from-version or --curves")
    if a.note:
        V.write_meta(name, note=a.note)
    print_scores(name, V.score_version(name, procs=a.procs))


def print_scores(name, s):
    if not s or s["overall"] is None:
        print(f"{name}: no b12 wells scored")
        return
    bt = ", ".join(f"{t} {v:.3f} ({s['n_by_type'][t]})" for t, v in s["by_type"].items() if v is not None)
    mix = f", test mix ≈ {s['test_mix']:.3f}" if s["test_mix"] is not None else ""
    print(f"{name}: {s['overall']:.4f} on {s['n']} b12 wells ({bt}{mix})")


HOST_PP = {"MIN_TRACK": 100}      # the baseline version is the host's post-processing (postprocess.HOST_MIN_TRACK)


def setup(a):
    if not os.path.exists(BASELINE_WEIGHTS):
        raise SystemExit(f"setup needs {os.path.relpath(BASELINE_WEIGHTS, ROOT)}, which is not in git (checkpoints/ is "
                         "ignored): copy it from a teammate (6 MB), or retrain it with python scripts/train.py --batches "
                         f"b01 --epochs 14 --out {os.path.relpath(BASELINE_WEIGHTS, ROOT)} (about 2.5 h on a Mac)")
    if not os.path.exists(V.TEST_LIST):
        V.make_test_list()
        print(f"wrote {V.TEST_LIST}")
    b12 = list(V.default_b12())
    V.write_meta(BASELINE, kind="weights", weights=BASELINE_WEIGHTS, note=BASELINE_NOTE)
    V.write_meta(MINTRACK, note=MINTRACK_NOTE)
    n = V.import_probs(BASELINE, BASELINE_MAPS, b12)
    print(f"{BASELINE}: imported {n} maps")
    n = V.predict_wells(BASELINE, BASELINE_WEIGHTS, "b12", b12)     # wells with no cached map, e.g. on a fresh clone
    if n:
        print(f"{BASELINE}: predicted {n} b12 wells")
    V.postprocess_version(BASELINE, HOST_PP, procs=a.procs)
    print_scores(BASELINE, V.score_version(BASELINE, procs=a.procs))
    mt = MINTRACK
    V.postprocess_version(mt, {"MIN_TRACK": 2400}, base=BASELINE, procs=a.procs)
    print_scores(mt, V.score_version(mt, procs=a.procs))
    if a.skip_test:
        return
    print("predicting the 150 test wells with the baseline (about 30 s per well)…", flush=True)
    V.predict_wells(BASELINE, BASELINE_WEIGHTS, "test", V.well_sets()["test"])
    V.postprocess_version(BASELINE, HOST_PP, procs=a.procs)
    V.postprocess_version(mt, {"MIN_TRACK": 2400}, base=BASELINE, procs=a.procs)
    V.progress(BASELINE, "done", 1, 1)
    V.progress(mt, "done", 1, 1)
    print("test wells done")


def tiles(a):
    """Write the tile packs of every viewer well (scan and cleaned scan) that are missing or out of date."""
    from multiprocessing import get_context
    from viewer.tiles import clear_tmp, pack_job, pack_worker_init
    sets = V.well_sets()
    jobs = [(s, w, tuple(a.layers)) for s in a.sets for w in sets[s]]
    print(f"tile packs for {len(jobs)} wells ({', '.join(a.layers)}), {a.procs} processes", flush=True)
    import signal
    clear_tmp()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))      # kill: stop the workers too, as Ctrl+C does
    made = 0
    pool = get_context("spawn").Pool(a.procs, initializer=pack_worker_init)
    try:
        for i, (s, w, done, err) in enumerate(pool.imap_unordered(pack_job, jobs), 1):
            made += len(done)
            if err:
                print(f"  {s} {w}: {err}", flush=True)
            if i % 10 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} wells, {made} packs written", flush=True)
        pool.close()
    except (KeyboardInterrupt, SystemExit):
        print(f"stopped: {made} packs written. Run it again to carry on (finished wells are skipped).", flush=True)
        return 1
    finally:
        pool.terminate()
        pool.join()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("serve")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--no-browser", action="store_true")
    p = sub.add_parser("add")
    p.add_argument("name")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--weights")
    g.add_argument("--from-version")
    g.add_argument("--curves")
    p.add_argument("--set", nargs="*", help="post-processing settings for --from-version, e.g. MIN_TRACK=2400")
    p.add_argument("--probs", help="with --curves: a folder of <id>.npy probability maps")
    p.add_argument("--wells", default="default", choices=["default", "b12", "test", "all-b12"])
    p.add_argument("--note", help="where it comes from, e.g. 'trained on b01-b11 on Kaggle, 30 epochs'")
    p.add_argument("--procs", type=int, default=4)
    p = sub.add_parser("setup")
    p.add_argument("--skip-test", action="store_true", help="don't predict the test wells")
    p.add_argument("--procs", type=int, default=4)
    p = sub.add_parser("rescore")
    p.add_argument("name")
    p.add_argument("--procs", type=int, default=4)
    sub.add_parser("list")
    p = sub.add_parser("tiles", help="write tile packs ahead of time, so every well opens at once")
    p.add_argument("--sets", nargs="*", default=["b12", "test"], choices=["b12", "test"])
    p.add_argument("--layers", nargs="*", default=["scan", "clean"], choices=["scan", "clean"])
    p.add_argument("--procs", type=int, default=2)
    a = ap.parse_args(argv)
    if a.cmd in (None, "serve"):
        from viewer.server import serve
        return serve(getattr(a, "port", 8766), not getattr(a, "no_browser", False))
    if a.cmd == "add":
        return add(a)
    if a.cmd == "setup":
        return setup(a)
    if a.cmd == "tiles":
        return tiles(a)
    if a.cmd == "rescore":
        return print_scores(a.name, V.score_version(a.name, procs=a.procs))
    for v in V.list_versions():
        s = v["scores"]
        score = f"{s['overall']:.4f}" if s and s["overall"] is not None else "not scored"
        print(f"{v['name']:32s} {score:>10s}  b12 {v['wells']['b12']:3d}  test {v['wells']['test']:3d}  "
              f"{v['meta'].get('kind', '')}")


if __name__ == "__main__":
    sys.exit(main())
