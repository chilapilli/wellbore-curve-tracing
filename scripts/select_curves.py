"""Stage 5: build candidates with features and labels, cross-validate the keep model, fit the final one.
See docs/stages/5-choose-curves.md.

  python scripts/select_curves.py build NAME [--ids FILE] [--procs 3] [--decode gamma_c=0.25 XNEAR=2 ...]
  python scripts/select_curves.py cv NAME [--ids FILE] [--folds 5] [--set num_leaves=31 ...]
  python scripts/select_curves.py fit NAME --out checkpoints/select_r18_v2.txt [--thr 0.4]

build decodes each b12 well with stage 4's tracing (as scripts/decode_sweep.py: maps from PROBS and MAPS, the
stage 2 tracks, the defaults of Params and Terms) and keeps every candidate of at least POOL_MIN_ON rows, so stage 4's
own curves are the subset with `stage4` set. Wells go to outputs/select/NAME/wells/<id>.pkl.

cv scores every candidate with a model that never saw its well (folds by well), sweeps the keep threshold, and scores
the chosen curves with tools/metric.py against stage 4's rule on the same candidates. It writes
outputs/analysis/select_NAME/{submission_val.csv, per_well.csv, oof.csv} (the shapes decode_sweep.py writes, so
compare_runs.py, diagnose.py and the viewer read them) and appends a line to outputs/analysis/results.txt.
"""
import argparse, glob, hashlib, json, os, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (ROOT, f"{ROOT}/src", f"{ROOT}/tools"):
    sys.path.insert(0, _p)

PROBS = os.environ.get("PROBS", f"{ROOT}/outputs/probs_unet3_r18_v2")
MAPS = os.environ.get("MAPS", f"{ROOT}/outputs/unet/r18_v2/maps")
TRACKS = f"{ROOT}/outputs/mixed_v3/train_images_b12"
MODES = f"{ROOT}/outputs/analysis/data_stats/modes.csv"
BP = f"{ROOT}/configs/val_b12_bilevel_palette.txt"
THRS = np.round(np.arange(0.10, 0.91, 0.05), 2)


def modes():
    return pd.read_csv(MODES, dtype={"id": str}).set_index("id")["mode"].to_dict() if os.path.exists(MODES) else {}


def read_ids(path):
    return [l.strip() for l in open(path) if l.strip() and not l.startswith("#")]


def all84():
    from rogii.paths import val_ids
    return val_ids(60) + read_ids(BP)


# ---------------------------------------------------------------------------------------------------------------- build
def decoder_settings(decode):
    """Params, Terms and candidates.py constants from --decode k=v (as decode_sweep.py --set)."""
    import dataclasses
    from rogii.decode import candidates as cd
    from rogii.decode.viterbi import Params
    p_keys = {f.name for f in dataclasses.fields(Params)}
    t_keys = {f.name for f in dataclasses.fields(cd.Terms)}
    p_kw, t_kw = {}, {}
    for k, v in decode.items():
        if k in p_keys:
            p_kw[k] = type(getattr(Params(), k))(v)
        elif k in t_keys:
            t_kw[k] = float(v)
        elif hasattr(cd, k):
            setattr(cd, k, type(getattr(cd, k))(v))
        else:
            raise SystemExit(f"unknown decoder setting {k}")
    return Params(**p_kw), cd.Terms(**t_kw)


def _build(args):
    wid, mode, decode = args
    from rogii.decode import candidates as cd
    from rogii.decode.viterbi import Params
    from rogii.io import load_prob, load_rgb, prob_file
    from rogii.paths import image_path, read_curves
    from rogii.select.features import well_features
    from rogii.select.labels import well_labels
    from rogii.select.choose import rule_drop
    t = time.time()
    params, terms = decoder_settings(decode)
    p = load_prob(prob_file(PROBS, wid))
    style = direction = None
    if os.path.exists(f"{MAPS}/{wid}.npz"):
        with np.load(f"{MAPS}/{wid}.npz") as z:
            style, direction = z["style"], z["dir"]
    rgb = load_rgb(image_path(wid, "b12"))
    tf = f"{TRACKS}/{wid}.tracks.json"
    bands = json.load(open(tf)) if os.path.exists(tf) else None
    cands = cd.candidate_pool(p, rgb, None, direction, bands, mode, params, terms, 3)
    feats = well_features(cands, p, rgb, style, direction, bands, mode)
    sol = read_curves("b12").set_index("id").loc[wid]
    spans, paired, meanF, label = well_labels([c.curves for c in cands], json.loads(sol.curves), json.loads(sol.zone))
    if len(cands):
        feats.insert(0, "id", wid)
        feats["rule"] = [rule_drop(c) or "" for c in cands]
        feats["spans"], feats["paired"], feats["meanF"], feats["label"] = spans, paired, meanF, label
    lite = [dict(curves=c.curves, ys=c.ys, xs=c.xs, stage4=c.stage4) for c in cands]
    return wid, lite, feats, time.time() - t


def _work(args):
    try:
        return _build(args)
    except Exception as e:                             # one bad well must not abort the run
        return args[0], None, f"{type(e).__name__}: {e}", 0.0


def build(a):
    ids = read_ids(a.ids) if a.ids else all84()
    out = f"{ROOT}/outputs/select/{a.name}/wells"; os.makedirs(out, exist_ok=True)
    # keyed on what changes a pool (the decoder, the features, the labels), not on the selection code
    src = b"".join(open(f, "rb").read() for f in sorted(glob.glob(f"{ROOT}/src/rogii/decode/*.py")) +
                   [f"{ROOT}/src/rogii/select/features.py", f"{ROOT}/src/rogii/select/labels.py"])
    decode = dict(s.split("=") for s in a.decode)
    decoder_settings(decode)                           # fail early on unknown keys
    key = hashlib.sha256(src + json.dumps(sorted(decode.items())).encode()).hexdigest()[:16]
    meta = f"{out}/../meta.json"
    if os.path.exists(meta) and json.load(open(meta)).get("code") != key:
        stale = glob.glob(f"{out}/*.pkl")
        for f in stale:
            os.remove(f)
        print(f"decoder or stage 5 source changed: dropped {len(stale)} cached wells", flush=True)
    json.dump({"code": key, "decode": decode}, open(meta, "w"))
    todo = [w for w in ids if not os.path.exists(f"{out}/{w}.pkl")]
    md = modes()
    print(f"{len(ids) - len(todo)} wells cached, {len(todo)} to do", flush=True)
    with ProcessPoolExecutor(a.procs, mp_context=get_context("spawn")) as ex:
        futs = [ex.submit(_work, (w, md.get(w), decode)) for w in todo]
        for k, fu in enumerate(as_completed(futs), 1):
            wid, lite, feats, secs = fu.result()
            if lite is None:
                print(f"{k}/{len(todo)} {wid} FAILED {feats}", flush=True)
                continue
            with open(f"{out}/{wid}.pkl.tmp", "wb") as fh:
                pickle.dump({"cands": lite, "feats": feats}, fh)
            os.replace(f"{out}/{wid}.pkl.tmp", f"{out}/{wid}.pkl")
            n4 = sum(c["stage4"] for c in lite)
            print(f"{k}/{len(todo)} {wid} {len(lite)} candidates ({n4} stage 4) {secs:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------------------------- cv
def load_wells(name, ids):
    wells = {}
    for w in ids:
        f = f"{ROOT}/outputs/select/{name}/wells/{w}.pkl"
        if os.path.exists(f):
            d = pickle.load(open(f, "rb"))
            d["cands"] = [SimpleNamespace(**c) for c in d["cands"]]
            wells[w] = d
    return wells


def table(wells):
    return pd.concat([d["feats"] for d in wells.values() if len(d["cands"])], ignore_index=True)


def feature_names(df):
    from rogii.select.features import MODES  # noqa: F401  (the mode column is numeric)
    return [c for c in df.columns if c not in ("id", "rule", "spans", "paired", "meanF", "label")]


def score(rows, ids):
    """Per-well metric scores of {id: JSON curves}."""
    import metric
    from rogii.paths import read_curves
    sol = read_curves("b12"); sol = sol[sol.id.isin(ids)].reset_index(drop=True); sol["Usage"] = "Public"
    sub = pd.DataFrame({"id": ids, "curves": [rows[i] for i in ids]})
    per = metric.score_per_well(sol, sub, "id", details=True)
    df = pd.DataFrame([(k, *v) if v is not None else (k, None, None, None, None) for k, v in per.items()],
                      columns=["id", "score", "pairs", "missed", "spurious"])
    df["n_pred"] = df.id.map(lambda i: len(json.loads(rows[i])))
    return df.set_index("id"), sub


def _rows_at(args):
    """{id: JSON} for one threshold, from out-of-fold scores."""
    from rogii.io import dumps
    from rogii.select.choose import choose, curves_of, style_of
    wells, scores, thr = args
    out = {}
    for w, d in wells.items():
        if not d["cands"]:
            out[w] = "[]"; continue
        styles = [style_of(r) for r in d["feats"].to_dict("records")]
        out[w] = dumps(curves_of(d["cands"], choose(d["cands"], scores[w], thr, styles)))
    return thr, out


def stage4_rows(wells):
    from rogii.io import dumps
    from rogii.select.choose import curves_of
    return {w: dumps(curves_of(d["cands"], [i for i, c in enumerate(d["cands"]) if c.stage4])) if d["cands"]
            else "[]" for w, d in wells.items()}


def paired(a, b, ids):
    d = (a.loc[ids, "score"] - b.loc[ids, "score"]).dropna()
    return f"{d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f} ({(d > 0).sum()}/{(d < 0).sum()})"


def cv(a):
    from rogii.select.train_ranker import auc, cross_val, folds_of
    ids = read_ids(a.ids) if a.ids else all84()
    wells = load_wells(a.name, ids)
    missing = [w for w in ids if w not in wells]
    if missing:
        raise SystemExit(f"{len(missing)} wells not built yet, e.g. {missing[:3]}: run build first")
    df = table(wells)
    feats = feature_names(df)
    md = modes()
    df.loc[df.rule != "", "label"] = np.nan                 # dropped by a rule: neither trained on nor chosen
    params = {k: type_of(v) for k, v in (s.split("=") for s in a.set)}
    folds = folds_of(ids, md, a.folds)
    t = time.time()
    oof, best = cross_val(df, feats, folds, params)
    df["oof"] = np.where(df.rule != "", np.nan, oof)
    lab = df.label.notna()
    print(f"{len(df)} candidates, {int(lab.sum())} labelled ({df.label[lab].mean():.2f} keep), "
          f"{(df.rule != '').sum()} dropped by rules {df.rule[df.rule != ''].value_counts().to_dict()}; "
          f"out-of-fold AUC {auc(df.label[lab], df.oof[lab]):.4f} (stage 4 rule as a score: "
          f"{auc(df.label[lab], df.n_on[lab]):.4f}); best rounds {best}; {time.time() - t:.0f} s", flush=True)
    scores = {w: g.oof.to_numpy() for w, g in df.groupby("id", sort=False)}
    scores.update({w: np.zeros(0) for w in wells if w not in scores})
    out = f"{ROOT}/outputs/analysis/select_{a.name}{a.tag}"; os.makedirs(out, exist_ok=True)
    df.to_csv(f"{out}/oof.csv", index=False)
    base, _ = score(stage4_rows(wells), ids)
    val60, bp = [w for w in ids if w not in set(read_ids(BP))], [w for w in read_ids(BP) if w in set(ids)]
    print(f"stage 4 rule on the pool: val60 {base.loc[val60, 'score'].mean():.4f} "
          f"bp24 {base.loc[bp, 'score'].mean():.4f}", flush=True)
    thrs = [a.thr] if a.thr is not None else (a.thrs or list(THRS))
    with ProcessPoolExecutor(a.procs, mp_context=get_context("spawn")) as ex:
        sel = dict(ex.map(_rows_at, [(wells, scores, t) for t in thrs]))
    res = {}
    for t in thrs:
        per, _ = score(sel[t], ids)
        res[t] = per
        print(f"thr {t:.2f}: val60 {per.loc[val60, 'score'].mean():.4f} bp24 {per.loc[bp, 'score'].mean():.4f} "
              f"all84 {per.score.mean():.4f} | missed {per.missed.mean():.2f} spurious {per.spurious.mean():.2f} "
              f"curves/well {per.n_pred.mean():.1f}", flush=True)
    t_best = max(res, key=lambda t: res[t].score.mean())
    per = res[t_best]
    per.reset_index().to_csv(f"{out}/per_well.csv", index=False)
    pd.DataFrame({"id": ids, "curves": [sel[t_best][i] for i in ids]}).to_csv(f"{out}/submission_val.csv", index=False)
    base.reset_index().to_csv(f"{out}/per_well_stage4.csv", index=False)
    by_mode = {m: paired(per, base, [w for w in ids if md.get(w) == m]) for m in ("1", "P", "RGB", "RGBA")}
    msg = (f"select_{a.name}{a.tag}: thr {t_best:.2f} (best of {len(thrs)} on all 84) | val60 "
           f"{per.loc[val60, 'score'].mean():.4f} vs {base.loc[val60, 'score'].mean():.4f} {paired(per, base, val60)}"
           f" | bp24 {per.loc[bp, 'score'].mean():.4f} vs {base.loc[bp, 'score'].mean():.4f} "
           f"{paired(per, base, bp)} | all84 {paired(per, base, ids)} | by mode {by_mode} | missed "
           f"{per.missed.mean():.2f} spurious {per.spurious.mean():.2f} (stage 4 {base.missed.mean():.2f} "
           f"{base.spurious.mean():.2f}) | curves/well {per.n_pred.mean():.1f} | {params or 'default'} "
           f"folds {a.folds}")
    print(msg, flush=True)
    open(f"{ROOT}/outputs/analysis/results.txt", "a").write(msg + "\n")
    json.dump({"threshold": float(t_best), "best_rounds": best, "params": params},
              open(f"{out}/cv.json", "w"), indent=1)


def type_of(v):
    try:
        return int(v)
    except ValueError:
        return float(v)


# ------------------------------------------------------------------------------------------------------------------ fit
def fit(a):
    from rogii.select.train_ranker import save, train
    ids = all84()
    wells = load_wells(a.name, ids)
    df = table(wells)
    df.loc[df.rule != "", "label"] = np.nan
    feats = feature_names(df)
    info = json.load(open(f"{ROOT}/outputs/analysis/select_{a.name}{a.tag}/cv.json"))
    thr = a.thr if a.thr is not None else info["threshold"]
    rounds = int(np.median(info["best_rounds"]))
    lab = df.label.notna()
    b = train(df.loc[lab, feats], df.label[lab], params=info["params"], rounds=rounds)
    save(b, a.out, float(thr), feats, {"rounds": rounds, "wells": len(wells), "pool": a.name,
                                       "params": info["params"]})
    print(f"saved {a.out} (+ .json): {rounds} rounds on {int(lab.sum())} candidates of {len(wells)} wells, "
          f"threshold {thr}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "cv", "fit"])
    ap.add_argument("name")
    ap.add_argument("--ids", default=None)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--thr", type=float, default=None)
    ap.add_argument("--thrs", type=float, nargs="*", default=None, help="thresholds to sweep (default 0.10-0.90)")
    ap.add_argument("--tag", default="", help="suffix of the output folder, to keep variants apart")
    ap.add_argument("--set", nargs="*", default=[], help="LightGBM parameters, e.g. num_leaves=31")
    ap.add_argument("--decode", nargs="*", default=[], help="build: decoder settings, e.g. gamma_c=0.25 XNEAR=2")
    ap.add_argument("--out", default=f"{ROOT}/checkpoints/select_r18_v2.txt")
    a = ap.parse_args()
    {"build": build, "cv": cv, "fit": fit}[a.cmd](a)


if __name__ == "__main__":
    main()
