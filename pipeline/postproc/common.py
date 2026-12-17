"""Shared helpers for Track 2A (metric-aware post-processing): the 84 b12 wells, their labels, the stage-4 reference,
a cached window scorer that gives tools/metric.py's numbers exactly, and paired per-well statistics.

Curves everywhere are the submission's form: a list of curves, each a list of [x, y] points with None for a gap.
"""
import json
import os
import sys
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in (f"{ROOT}/tools", f"{ROOT}/src", ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
import metric  # noqa: E402

REF = f"{ROOT}/outputs/analysis/s4_repro_84"
POOL = f"{ROOT}/outputs/select/pool_r18_v2/wells"
OOF = f"{ROOT}/outputs/analysis/select_pool_r18_v2/oof.csv"
OUT = f"{ROOT}/outputs/analysis/postproc"
CHUNK = metric.WINDOW
TEST_MIX = {"RGB": 0.62, "1": 0.19, "P": 0.18}       # RGBA counted as RGB (task brief)


def _ids(path):
    return [l.strip() for l in open(path) if l.strip() and not l.startswith("#")]


@lru_cache(None)
def sets():
    all84 = _ids(f"{ROOT}/outputs/analysis/ids_b12_84.txt")
    bp24 = _ids(f"{ROOT}/configs/val_b12_bilevel_palette.txt")
    val60 = [i for i in all84 if i not in set(bp24)]
    return dict(all84=all84, val60=val60, bp24=bp24)


@lru_cache(None)
def modes():
    m = pd.read_csv(f"{ROOT}/outputs/analysis/data_stats/modes.csv", dtype={"id": str})
    m = m[m.set == "b12"].set_index("id")["mode"]
    return m.to_dict()


@lru_cache(None)
def solution():
    sol = pd.read_csv(f"{ROOT}/data/raw/train_curves_b12.csv", dtype={"id": str}).set_index("id")
    return sol


@lru_cache(None)
def reference():
    """{id: curves} of the stage-4 reference (s4_repro_84)."""
    sub = pd.read_csv(f"{REF}/submission_val.csv", dtype={"id": str})
    return {w: json.loads(c) for w, c in zip(sub.id, sub.curves)}


def to_parts(curves):
    """Submission curves -> metric's parsed form (list of lists of (n, 2) arrays), as metric._parse_curves does."""
    if not curves:
        return []
    return metric._parse_curves(json.dumps(curves), ValueError, "pred")


class WellScorer:
    """Scores predictions for one well exactly as metric.score_well(..., chunk=WINDOW), with the labels' windows
    prepared once."""

    def __init__(self, wid):
        sol = solution()
        self.gt = metric._parse_curves(sol.loc[wid, "curves"], ValueError, wid)
        self.zone = metric._parse_zone(sol.loc[wid, "zone"])
        GA = metric._Parts(self.gt)
        self.windows = []
        z = self.zone
        for ya in np.arange(np.floor(z[:, 1].min() / CHUNK) * CHUNK, z[:, 3].max(), CHUNK):
            zc = z.copy()
            zc[:, 1] = np.maximum(zc[:, 1], ya)
            zc[:, 3] = np.minimum(zc[:, 3], ya + CHUNK)
            zc = zc[zc[:, 3] > zc[:, 1]]
            if len(zc) == 0:
                continue
            G = GA.window(zc)
            if G:
                self.windows.append((ya, zc, G))

        self._cache = {}

    def curve_rows(self, curve):
        """Per window: the F row of one predicted curve against the window's labels (None: the curve keeps under
        MIN_LEN px in the window). F of a pair depends on that pair alone, so rows are cached per curve and the
        Hungarian step is redone on the stacked rows: the same numbers as metric._match."""
        key = json.dumps(curve)
        if key in self._cache:
            return self._cache[key]
        parts = to_parts([curve])
        rows = []
        if parts:
            sp = metric._Parts(parts).curves[0]
            for ya, zc, G in self.windows:
                c = metric._prepare_sampled([sp], zc)
                rows.append(None if c is None else _f_row(G, c))
        else:
            rows = [None] * len(self.windows)
        self._cache[key] = rows
        return rows

    def per_window(self, curves):
        rows = [self.curve_rows(c) for c in curves]
        out = []
        for k, (ya, zc, G) in enumerate(self.windows):
            R = [r[k] for r in rows if r[k] is not None]
            if not R:
                out.append((0.0, 0, len(G), 0))
            else:
                out.append(metric._assign(np.array(R), len(G), len(R)))
        return out

    def per_window_exact(self, curves):
        """The metric's own path (slow): for checks."""
        parts = to_parts(curves)
        PA = metric._Parts(parts) if parts else None
        return [metric._match(G, PA.window(zc) if PA is not None else []) for ya, zc, G in self.windows]

    def score(self, curves):
        """(S, pairs, missed, spurious): means over windows, as score_well(details=True)."""
        r = self.per_window(curves)
        if not r:
            return None
        return tuple(float(v) for v in np.mean(np.array(r, float), axis=0))


def _f_row(G, c):
    """F of one prepared predicted curve c against every prepared label in G, as metric._match computes it."""
    n_g = len(G)
    gl = np.array([len(g.pts) for g in G])
    tg = cKDTree(np.concatenate([g.pts for g in G]), balanced_tree=False, compact_nodes=False)
    reach = metric.TAU + 1e-9
    g_of = np.repeat(np.arange(n_g), gl)
    m = c.tree.sparse_distance_matrix(tg, reach, output_type="ndarray")
    i, j = m["i"], m["j"]
    u = np.unique(i * n_g + g_of[j])
    prec = np.bincount(u % n_g, minlength=n_g) / len(c.pts)
    u = np.unique(j)
    rec = np.bincount(g_of[u], minlength=n_g) / gl
    tot = prec + rec
    F = np.where(tot > 0, 2 * prec * rec / np.where(tot > 0, tot, 1.0), 0.0)
    F[F < metric.PAIR_F_MIN] = 0.0
    return F


@lru_cache(None)
def scorer(wid):
    return WellScorer(wid)


def paired(a, b, ids=None):
    """Paired per-well difference b - a on ids: (mean, se, better, worse, n)."""
    ids = ids if ids is not None else sorted(set(a) & set(b))
    d = np.array([b[i] - a[i] for i in ids], float)
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return float(d.mean()), float(se), int((d > 1e-12).sum()), int((d < -1e-12).sum()), len(d)


def mix_delta(a, b, ids):
    """Test-mix weighted mean change (0.62 RGB(+RGBA), 0.19 bilevel, 0.18 palette) with its SE."""
    m = modes()
    groups = {"RGB": [i for i in ids if m[i] in ("RGB", "RGBA")], "1": [i for i in ids if m[i] == "1"],
              "P": [i for i in ids if m[i] == "P"]}
    tot = sum(TEST_MIX.values())
    mean, var = 0.0, 0.0
    for k, w in TEST_MIX.items():
        g = groups[k]
        if not g:
            continue
        d = np.array([b[i] - a[i] for i in g])
        mean += w / tot * d.mean()
        var += (w / tot) ** 2 * (d.var(ddof=1) / len(d) if len(d) > 1 else 0)
    return mean, float(np.sqrt(var))


def report(a, b):
    """Dict of paired comparisons b vs a on all84, val60, bp24 and the test mix."""
    s = sets()
    out = {}
    for k in ("all84", "val60", "bp24"):
        ids = [i for i in s[k] if i in a and i in b]
        m, se, bt, wr, n = paired(a, b, ids)
        out[k] = dict(mean_a=float(np.mean([a[i] for i in ids])), mean_b=float(np.mean([b[i] for i in ids])),
                      d=m, se=se, better=bt, worse=wr, n=n)
    m, se = mix_delta(a, b, [i for i in s["all84"] if i in a and i in b])
    out["mix"] = dict(d=m, se=se)
    return out


def fmt(r):
    return (f"all84 {r['all84']['d']:+.4f}±{r['all84']['se']:.4f} ({r['all84']['better']}/{r['all84']['worse']})  "
            f"val60 {r['val60']['d']:+.4f}±{r['val60']['se']:.4f} ({r['val60']['better']}/{r['val60']['worse']})  "
            f"bp24 {r['bp24']['d']:+.4f}±{r['bp24']['se']:.4f} ({r['bp24']['better']}/{r['bp24']['worse']})  "
            f"mix {r['mix']['d']:+.4f}±{r['mix']['se']:.4f}")
