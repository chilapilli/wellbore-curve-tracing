"""Score post-processing rules on the 84 b12 wells, paired by well against the stage-4 reference (s4_repro_84).

  .venv/bin/python -m pipeline.postproc.sweep GROUP [GROUP ...] [--procs 2]

GROUPs: dedupe, trim, join, bridge, select, combo (see CONFIGS). Writes outputs/analysis/postproc/<group>_per_well.csv
(one column per config) and <group>_summary.csv; prints the paired comparison of every config with the reference.
Rules run on the reference curves; the pool (outputs/select/pool_r18_v2) gives each curve's exact row profile, style
and out-of-fold keep score.
"""
import argparse
import os
import pickle
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd

from pipeline.postproc import common as C
from pipeline.postproc import rules as R


class Ctx:
    """One well: the reference curves and the pool."""

    def __init__(self, wid):
        self.wid = wid
        self.ref = C.reference()[wid]
        d = pickle.load(open(f"{C.POOL}/{wid}.pkl", "rb"))
        self.cands = d["cands"]
        self.feats = d["feats"]
        s4 = [k for k, c in enumerate(self.cands) if c["stage4"]]
        self.s4 = s4
        self.prof = [(self.cands[k]["ys"], self.cands[k]["xs"].astype(float)) for k in s4]
        from rogii.select.choose import style_of
        self.styles_all = [style_of(r) for r in self.feats.to_dict("records")]
        self.styles = [self.styles_all[k] for k in s4]
        self.oof = None

    def oof_scores(self):
        if self.oof is None:
            o = _oof()
            self.oof = o.get(self.wid, np.full(len(self.cands), np.nan))
        return self.oof


_OOF = None


def _oof():
    global _OOF
    if _OOF is None:
        df = pd.read_csv(C.OOF, dtype={"id": str}, usecols=["id", "n_on", "oof"])
        _OOF = {w: g.oof.to_numpy() for w, g in df.groupby("id", sort=False)}
    return _OOF


def select(ctx, thr, overlap=0.8):
    """Stage 5's greedy choice at a threshold on the out-of-fold keep scores (rule c)."""
    from types import SimpleNamespace
    from rogii.select.choose import choose, curves_of
    cands = [SimpleNamespace(**c) for c in ctx.cands]
    s = ctx.oof_scores()
    thr_w = thr(ctx, s) if callable(thr) else thr
    return curves_of(cands, choose(cands, s, thr_w, ctx.styles_all, overlap=overlap))


def select_idx(ctx, thr, overlap=0.8):
    """(curves, profiles) of stage 5's choice: profiles from the pool, for rules that need them."""
    from types import SimpleNamespace
    from rogii.select.choose import choose
    cands = [SimpleNamespace(**c) for c in ctx.cands]
    s = ctx.oof_scores()
    thr_w = thr(ctx, s) if callable(thr) else thr
    picked = choose(cands, s, thr_w, ctx.styles_all, overlap=overlap)
    curves, prof = [], []
    for i in picked:
        for cv in cands[i].curves:
            curves.append(cv)
            prof.append((cands[i].ys, cands[i].xs.astype(float)))
    return curves[:300], prof[:300]


def _combo(thr, join_kw=None, bridge_kw=None):
    def f(c):
        if thr is None:
            curves, prof = c.ref, c.prof
        else:
            curves, prof = select_idx(c, thr)
        if join_kw:
            curves = R.join(curves, prof=prof, **join_kw)
        if bridge_kw:
            curves = R.bridge(curves, **bridge_kw)
        return curves
    return f


def arith_thr(f_hat=0.9, miss_ratio=0.6, scale=1.0):
    """Metric arithmetic: keep a curve iff q * F > S / 2. S of the well estimated from its own scores:
    S = 2 sum(F) / (nG + nP) with expected pairs sum(q) over the kept curves, nG = pairs * (1 + miss_ratio)."""
    def f(ctx, s):
        q = np.sort(np.nan_to_num(s, nan=0.0))[::-1]
        thr = 0.4
        for _ in range(20):
            kept = q[q >= thr]
            pairs = kept.sum()
            nG = max(pairs * (1 + miss_ratio), 1.0)
            S = 2 * f_hat * pairs / (nG + len(kept)) if len(kept) else 0.5
            new = scale * S / (2 * f_hat)
            if abs(new - thr) < 1e-4:
                break
            thr = new
        return thr
    return f


def _configs():
    cfg = {}
    cfg["ref"] = lambda c: c.ref
    for px in (3, 4, 6):
        for fr in (0.5, 0.7, 0.9):
            cfg[f"dedupe_px{px}_f{fr}"] = (lambda px, fr: lambda c: R.dedupe(c.ref, prof=c.prof, px=px, frac=fr))(px, fr)
            cfg[f"dedupe_px{px}_f{fr}_styled"] = (lambda px, fr: lambda c: R.dedupe(
                c.ref, prof=c.prof, styles=c.styles, px=px, frac=fr))(px, fr)
    for fr in (0.5, 0.7):
        cfg[f"dedupe_px4_f{fr}_own"] = (lambda fr: lambda c: R.dedupe(c.ref, prof=c.prof, px=4, frac=fr, denom="own"))(fr)
    for run in (50, 100, 200, 400):
        cfg[f"trim_px4_run{run}"] = (lambda run: lambda c: R.trim(c.ref, prof=c.prof, px=4, min_run=run))(run)
        cfg[f"trim_px4_run{run}_styled"] = (lambda run: lambda c: R.trim(c.ref, prof=c.prof, styles=c.styles, px=4,
                                                                          min_run=run))(run)
    for tol in (4, 8, 16, 32):
        for gap in (200, 600):
            cfg[f"join_tol{tol}_gap{gap}"] = (lambda tol, gap: lambda c: R.join(c.ref, prof=c.prof, tol=tol,
                                                                                 gap_max=gap))(tol, gap)
    cfg["join_tol4_gap600_one"] = lambda c: R.join(c.ref, prof=c.prof, tol=4, gap_max=600, both=False)
    cfg["join_tol16_gap1600_lat400"] = lambda c: R.join(c.ref, prof=c.prof, tol=16, gap_max=1600, lat_max=400)
    for gap, dx in ((80, 8), (400, 64)):
        if True:
            cfg[f"bridge_gap{gap}_dx{dx}"] = (lambda gap, dx: lambda c: R.bridge(c.ref, gap_max=gap, dx_max=dx))(gap, dx)
    for thr in (0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6):
        cfg[f"select_thr{thr}"] = (lambda thr: lambda c: select(c, thr))(thr)
    for sc in (0.8, 1.0, 1.2):
        for mr in (0.3, 0.6, 1.0):
            cfg[f"select_arith_s{sc}_m{mr}"] = (lambda sc, mr: lambda c: select(c, arith_thr(miss_ratio=mr, scale=sc)))(sc, mr)
    arith = lambda c, s: R.adaptive_threshold(s, miss_ratio=0.6)
    cfg["combo_arith"] = _combo(arith)
    cfg["combo_arith_join"] = _combo(arith, dict(tol=32, gap_max=600))
    cfg["combo_thr0.4_join"] = _combo(0.4, dict(tol=32, gap_max=600))
    return cfg


CONFIGS = _configs()
EXTRA = {}          # filled by combo runs (module-level so forked workers see it)


def _work(args):
    ids, names = args
    rows = []
    for w in ids:
        ctx = Ctx(w)
        sc = C.scorer(w)
        r = {"id": w}
        t = {}
        for n in names:
            fn = CONFIGS.get(n) or EXTRA[n]
            t0 = time.time()
            curves = fn(ctx)
            t1 = time.time()
            s = sc.score(curves)
            r[n] = s[0]
            r[n + "|pairs"], r[n + "|missed"], r[n + "|spur"] = s[1], s[2], s[3]
            r[n + "|n"] = len(curves)
            r[n + "|t_rule"] = t1 - t0
        rows.append(r)
    return rows


def run(names, procs=2, ids=None):
    ids = ids or C.sets()["all84"]
    if "ref" not in names:
        names = ["ref"] + list(names)
    # heavy wells spread across workers
    order = sorted(ids, key=lambda w: -len(str(C.reference()[w])))
    chunks = [order[k::procs] for k in range(procs)]
    with get_context("fork").Pool(procs) as pool:
        res = pool.map(_work, [(c, names) for c in chunks])
    return pd.DataFrame([r for x in res for r in x]).set_index("id").loc[ids]


def summarize(df, names):
    ref = df["ref"].to_dict()
    out = []
    for n in names:
        if n == "ref":
            continue
        rep = C.report(ref, df[n].to_dict())
        out.append(dict(config=n, **{f"{k}_{m}": rep[k][m] for k in ("all84", "val60", "bp24") for m in ("d", "se", "better", "worse")},
                        mix_d=rep["mix"]["d"], mix_se=rep["mix"]["se"], all84=rep["all84"]["mean_b"],
                        val60=rep["val60"]["mean_b"], bp24=rep["bp24"]["mean_b"],
                        missed=df[n + "|missed"].mean(), spur=df[n + "|spur"].mean(), n_curves=df[n + "|n"].mean(),
                        t_rule=df[n + "|t_rule"].mean()))
        print(f"{n:32s} {C.fmt(rep)}  missed {df[n + '|missed'].mean():.2f} spur {df[n + '|spur'].mean():.2f}", flush=True)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(C.OUT, exist_ok=True)
    groups = {g: [n for n in CONFIGS if n.startswith(g)] for g in a.groups}
    if not a.summary_only:        # one pass over the wells for every group: the reference is scored once
        t = time.time()
        allnames = [n for g in groups.values() for n in g]
        big = run(allnames, a.procs)
        print(f"{len(allnames)} configs, {time.time() - t:.0f} s", flush=True)
    for g, names in groups.items():
        if a.summary_only:
            df = pd.read_csv(f"{C.OUT}/{g}_per_well.csv", dtype={"id": str}).set_index("id")
        else:
            cols = ["ref"] + [c for c in big.columns if c.split("|")[0] in names or c.startswith("ref|")]
            df = big[list(dict.fromkeys(cols))]
            df.to_csv(f"{C.OUT}/{g}_per_well.csv")
        print(f"== {g}: {len(names)} configs; ref all84 {df['ref'].mean():.4f}", flush=True)
        summarize(df, names).to_csv(f"{C.OUT}/{g}_summary.csv", index=False)

if __name__ == "__main__":
    main()
