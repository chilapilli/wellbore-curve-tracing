"""Stage 5 labels: is a candidate a curve the annotators traced? Matched with the metric's own rule (per 1,600-row
window of the zone, Hungarian, F >= 0.5 within 4 px) through viewer/errors.py, with every candidate of the well
present at once. See docs/stages/5-choose-curves.md, "Labels for training".

A candidate is **keep** when it is paired in at least half the windows it spans: a pair adds F (about 0.8) to a
window's numerator where an unpaired curve adds only 1/2 to its denominator, so one pair outweighs one spurious window
(a strict majority would drop a two-window curve paired in one, which the score wants). A candidate with no part of
50 px or more inside the zone spans no window: it gets no label (NaN) and stays out of training, because nobody
annotated there.
"""
import json

import numpy as np

import metric
from viewer.errors import classify_window, prepared, windows_of


def well_labels(cand_curves, gt_curves, zone):
    """cand_curves: per candidate, its list of curves (one, or pieces); gt_curves: the well's labelled curves;
    zone: the metric's zone (list of [x0, y0, x1, y1]). Returns float arrays per candidate: windows spanned, windows
    paired, mean F over the windows spanned (0 where unpaired), and the label (1 keep, 0 drop, NaN no window)."""
    owner = np.repeat(np.arange(len(cand_curves)), [len(c) for c in cand_curves])
    flat = [cv for c in cand_curves for cv in c]
    n = len(cand_curves)
    spans, paired, sumF = np.zeros(n), np.zeros(n), np.zeros(n)
    # as the metric reads a cell; candidates one at a time, because a pool may hold more than a submission's 300
    # curves and 5,000,000 points
    parse = lambda cs: metric._parse_curves(json.dumps(cs), ValueError, "well")
    GA = metric._Parts(parse(gt_curves))
    PA = metric._Parts([parse([cv])[0] for cv in flat]) if flat else None
    for _, zc in windows_of(np.asarray(zone, float)):
        G = prepared(GA, zc)
        if not G or PA is None:
            continue
        P = prepared(PA, zc)
        if not P:
            continue
        cw = classify_window([g for _, g in G], [q for _, q in P])
        prec, rec = cw["prec"], cw["rec"]
        tot = prec + rec
        F = np.where(tot > 0, 2 * prec * rec / np.where(tot > 0, tot, 1), 0)
        got = {}                                          # candidate -> best F of a paired piece in this window
        seen = set()
        for a, (pi, _) in enumerate(P):
            k = int(owner[pi])
            seen.add(k)
            if a in cw["pair_of_p"]:
                got[k] = max(got.get(k, 0.0), float(F[a, cw["pair_of_p"][a]]))
        for k in seen:
            spans[k] += 1
            if k in got:
                paired[k] += 1
                sumF[k] += got[k]
    with np.errstate(invalid="ignore", divide="ignore"):
        meanF = np.where(spans > 0, sumF / spans, 0.0)
        label = np.where(spans > 0, (paired / np.maximum(spans, 1) >= 0.5).astype(float), np.nan)
    return spans, paired, meanF, label
