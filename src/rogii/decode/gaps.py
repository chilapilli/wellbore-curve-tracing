"""Gap statistics from labelled curves (the `null`s), and the path finder's gap costs read from them as probabilities.
See docs/stages/4-path-finder.md, method step 9."""
import math

import numpy as np


def _runs(curve):
    run = []
    for p in curve:
        if p is None:
            if run:
                yield run
            run = []
        else:
            run.append(p)
    if run:
        yield run


def gap_stats(curves):
    """curves: list of curves, each a list of [x, y] points with None at gaps. Lengths in rows, shifts in px."""
    lens, shifts, rows = [], [], 0.0
    for c in curves:
        runs = list(_runs(c))
        for r in runs:
            ys = [p[1] for p in r]
            rows += max(ys) - min(ys)
        for a, b in zip(runs, runs[1:]):
            lens.append(b[0][1] - a[-1][1])
            shifts.append(abs(b[0][0] - a[-1][0]))
    lens, shifts = np.asarray(lens, float), np.asarray(shifts, float)
    q = lambda v, f: float(f(v)) if len(v) else 0.0
    return {"n_gaps": len(lens), "labelled_rows": rows, "gaps_per_row": len(lens) / rows if rows else 0.0,
            "len_mean": q(lens, np.mean), "len_median": q(lens, np.median),
            "len_p95": q(lens, lambda v: np.percentile(v, 95)),
            "shift_median": q(shifts, np.median), "shift_p95": q(shifts, lambda v: np.percentile(v, 95))}


def gap_costs(stats, e_hid=0.0):
    """g_enter = -log(gaps per labelled row); g_stay = -log(1 - 1/mean gap length) + e_hid; g_leave = 0."""
    return {"g_enter": -math.log(stats["gaps_per_row"]),
            "g_stay": -math.log(1 - 1 / stats["len_mean"]) + e_hid,
            "g_leave": 0.0}
