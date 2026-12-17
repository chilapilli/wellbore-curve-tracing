"""Stage 4: decode cached b12 maps with the path finder (src/rogii/decode/) and score with tools/metric.py. Writes
outputs/analysis/<NAME>/submission_val.csv and per_well.csv (as scripts/pp_sweep.py, so compare_runs.py, diagnose.py
and the viewer read them) and appends one line to outputs/analysis/results.txt.

  python scripts/decode_sweep.py NAME [--ids FILE] [--set lam=0.5 gamma_s=1 MIN_TRACK=2400 ...] [--procs 3]

--set takes Params fields (lam, cap, g_enter, g_stay, g_leave, g_max, g_null, d_leave, eps, p_ref), Terms fields
(gamma_s, gamma_c, alpha, border), rounds, and candidates.py constants (MIN_TRACK, MIN_TRACK_PER_ROW, MAX_CURVES,
NEAR, CONTAIN, TRACK_PAD, XNEAR, SIDE_FLOOR, EMB_*). Maps: PROBS (default outputs/probs_unet3_r18_v2) and MAPS
(outputs/unet/r18_v2/maps); track 2D (Terms w_e, gate, share) reads emb_idx, emb and mult from EMB (default MAPS).
"""
import argparse, dataclasses, glob, hashlib, json, os, sys, time
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, f"{ROOT}/src"); sys.path.insert(0, f"{ROOT}/tools")
from rogii.decode import candidates as cd  # noqa: E402
from rogii.decode.viterbi import Params  # noqa: E402
from rogii.io import dumps, load_prob, load_rgb, prob_file  # noqa: E402
from rogii.paths import image_path, read_curves, val_ids  # noqa: E402

PROBS = os.environ.get("PROBS", f"{ROOT}/outputs/probs_unet3_r18_v2")
MAPS = os.environ.get("MAPS", f"{ROOT}/outputs/unet/r18_v2/maps")
EMB = os.environ.get("EMB", MAPS)
TRACKS = f"{ROOT}/outputs/mixed_v3/train_images_b12"
MODES = f"{ROOT}/outputs/analysis/data_stats/modes.csv"
P_KEYS = {f.name for f in dataclasses.fields(Params)}
T_KEYS = {f.name for f in dataclasses.fields(cd.Terms)}


def split(overrides):
    p = {k: v for k, v in overrides.items() if k in P_KEYS}
    t = {k: v for k, v in overrides.items() if k in T_KEYS}
    c = {k: v for k, v in overrides.items() if k not in P_KEYS | T_KEYS | {"rounds"}}
    for k in c:
        if not hasattr(cd, k):
            raise SystemExit(f"unknown setting {k}")
    return p, t, c, int(overrides.get("rounds", 3))


def work(args):
    try:
        return _work(args)
    except Exception as e:                             # one unreadable well must not abort a 1000-well run
        return args[0], None, f"{type(e).__name__}: {e}"


def _work(args):
    wid, mode, overrides = args
    p_kw, t_kw, consts, rounds = split(overrides)
    for k, v in consts.items():
        setattr(cd, k, type(getattr(cd, k))(v))
    params = Params(**{k: type(getattr(Params(), k))(v) for k, v in p_kw.items()})
    terms = cd.Terms(**t_kw)
    t = time.time()
    p = load_prob(prob_file(PROBS, wid))
    style = direction = None
    if terms.gamma_s > 0 or terms.alpha > 0:
        with np.load(f"{MAPS}/{wid}.npz") as z:
            style = z["style"] if terms.gamma_s > 0 else None
            direction = z["dir"] if terms.alpha > 0 else None
    emb = mult = None
    if terms.w_e > 0 or terms.share > 0:              # track 2D
        with np.load(f"{EMB}/{wid}.npz") as z:
            emb = cd.Embeddings(z["emb_idx"], z["emb"], *p.shape)
            mult = z["mult"] if "mult" in z.files else None
    rgb = load_rgb(image_path(wid, "b12"))
    tf = f"{TRACKS}/{wid}.tracks.json"
    bands = json.load(open(tf)) if os.path.exists(tf) else None
    curves = cd.decode_well(p, rgb, style, direction, bands, mode, params, terms, rounds, emb, mult)
    return wid, dumps(curves), time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--ids", default=None, help="file with one id per line (default: the 60 baseline val ids)")
    a = ap.parse_args()
    overrides = {k: float(v) for k, v in (s.split("=") for s in a.set)}
    split(overrides)                                   # fail early on unknown keys
    ids = [l.strip() for l in open(a.ids) if l.strip() and not l.startswith("#")] if a.ids else val_ids(60)
    modes = pd.read_csv(MODES, dtype={"id": str}).set_index("id")["mode"].to_dict() if os.path.exists(MODES) else {}
    out = f"{ROOT}/outputs/analysis/{a.name}"; os.makedirs(out, exist_ok=True)
    t0 = time.time()
    cache = f"{out}/wells"; os.makedirs(cache, exist_ok=True)
    # The cache is keyed on everything that changes a well's curves: the decoder's own source, the overrides and the
    # id list. Without this, re-running a name after editing the decoder or changing --set silently returns the old
    # curves and writes them to results.txt under the new label -- a plausible-looking wrong number.
    src = b"".join(open(f, "rb").read() for f in sorted(glob.glob(f"{ROOT}/src/rogii/decode/*.py")))
    key = {"code": hashlib.sha256(src).hexdigest()[:16], "set": dict(sorted(overrides.items())), "ids": len(ids)}
    meta = f"{out}/meta.json"
    if os.path.exists(meta) and json.load(open(meta)) != key:
        stale = glob.glob(f"{cache}/*.json")
        for f in stale:
            os.remove(f)
        print(f"decoder source, --set or --ids changed since this run: dropped {len(stale)} cached wells", flush=True)
    with open(f"{meta}.tmp", "w") as fh:
        json.dump(key, fh)
    os.replace(f"{meta}.tmp", meta)
    res = []
    for w in ids:                                      # wells finished by an earlier, interrupted run
        f = f"{cache}/{w}.json"
        if os.path.exists(f):
            try:
                res.append(tuple(json.load(open(f))))
            except json.JSONDecodeError:               # a kill mid-write leaves a truncated file
                os.remove(f)
    todo = [w for w in ids if w not in {r[0] for r in res}]
    procs = a.procs
    while todo:
        # A worker killed for memory leaves a multiprocessing.Pool waiting forever; the executor raises instead,
        # so the wells it lost are retried, one process at a time.
        try:
            with ProcessPoolExecutor(procs, mp_context=get_context("spawn")) as ex:
                futs = [ex.submit(work, (w, modes.get(w), overrides)) for w in todo]
                for fu in as_completed(futs):
                    r = fu.result()
                    with open(f"{cache}/{r[0]}.json.tmp", "w") as fh:
                        json.dump(list(r), fh)
                    os.replace(f"{cache}/{r[0]}.json.tmp", f"{cache}/{r[0]}.json")
                    res.append(r); todo.remove(r[0])
                    if r[1] is None:
                        print(f"{len(res)}/{len(ids)} {r[0]} FAILED {r[2]}", flush=True)
                    else:
                        print(f"{len(res)}/{len(ids)} {r[0]} {r[2]:.0f} s", flush=True)
        except BrokenProcessPool:
            print(f"a worker died; retrying {len(todo)} wells with 1 process", flush=True)
            if procs == 1:
                raise
            procs = 1
    rows = {w: ("[]" if js is None else js) for w, js, _ in res}
    bad = [w for w, js, why in res if js is None]
    if bad:
        print(f"{len(bad)} well(s) failed and are scored as []: " + ", ".join(f"{w} ({why})" for w, _, why in res
                                                                             if _ is None), flush=True)
    secs = np.mean([s for _, js, s in res if js is not None]) if len(bad) < len(res) else 0.0
    sub = pd.DataFrame({"id": ids, "curves": [rows[i] for i in ids]})
    sub.to_csv(f"{out}/submission_val.csv", index=False)
    import metric
    sol = read_curves("b12"); sol = sol[sol.id.isin(ids)].reset_index(drop=True); sol["Usage"] = "Public"
    per = metric.score_per_well(sol, sub, "id", details=True)
    df = pd.DataFrame([(k, *v) if v is not None else (k, None, None, None, None) for k, v in per.items()],
                      columns=["id", "score", "pairs", "missed", "spurious"])
    df["n_pred"] = df.id.map(lambda i: len(json.loads(rows[i])))
    df.to_csv(f"{out}/per_well.csv", index=False)
    s = df.score.dropna()
    msg = (f"{a.name}: score {s.mean():.4f} | pairs {df.pairs.mean():.2f} missed {df.missed.mean():.2f} "
           f"spurious {df.spurious.mean():.2f} | curves/well {df.n_pred.mean():.0f} | {secs:.0f} s/well "
           f"{time.time() - t0:.0f} s | n={len(ids)} ids={a.ids or 'val60'} | decode {overrides}")
    print(msg, flush=True)
    open(f"{ROOT}/outputs/analysis/results.txt", "a").write(msg + "\n")


if __name__ == "__main__":
    main()
