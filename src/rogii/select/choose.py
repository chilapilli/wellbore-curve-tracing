"""Stage 5 selection: the rules on whole candidates, then greedy by keep score. See docs/stages/5-choose-curves.md,
"Selection" and "Rules applied before the model".

Greedy: highest score first; a candidate is skipped when at least OVERLAP of its "on" rows lie within NEAR px of a
curve already picked with the same style; stop below the threshold or at MAX_CURVES. Then the well is held under the
metric's point limit by dropping the lowest-scored curves, because one well over it rejects the whole submission.
"""
import numpy as np

from rogii.decode.candidates import MAX_CURVES, MAX_POINTS, NEAR

OVERLAP = 0.8       # share of a candidate's rows near a picked curve of the same style at which it is skipped
FLAT = 30           # px: a candidate this tall or less is text or a grid line
STRAIGHT_STD = 3    # px: x standard deviation under which a candidate ...
STRAIGHT_ROWS = 100     # ... at least this tall is a ruled line (a grid line or a border)


def rule_drop(cand):
    """The rule that drops a whole candidate before the model, or None. Rules act on whole candidates only:
    filtering pieces by shape removed real spikes and cost 0.065."""
    pts = np.array([q for cv in cand.curves for q in cv if q is not None], np.float32)
    if len(pts) < 2:
        return "empty"
    height = pts[:, 1].max() - pts[:, 1].min()
    if height <= FLAT:
        return "flat"
    if height >= STRAIGHT_ROWS and cand.xs.std() < STRAIGHT_STD:
        return "straight"
    return None


def style_of(feats_row):
    """A candidate's style for the overlap test: the most likely of solid, dashed, dotted along it (0 without maps)."""
    s = [feats_row.get(k, np.nan) for k in ("style_solid", "style_dashed", "style_dotted")]
    return int(np.nanargmax(s)) if np.isfinite(s).any() else 0


def choose(cands, scores, thr, styles=None, overlap=OVERLAP, near=NEAR, max_curves=MAX_CURVES,
           max_points=MAX_POINTS):
    """Indices of the chosen candidates, best first. cands: Candidate list; scores: keep score per candidate (NaN:
    dropped by a rule); styles: int per candidate (None: all one style)."""
    styles = np.zeros(len(cands), int) if styles is None else np.asarray(styles)
    order = [i for i in np.argsort(-np.nan_to_num(np.asarray(scores, float), nan=-1), kind="stable")
             if np.isfinite(scores[i]) and scores[i] >= thr]
    picked = []
    for i in order:
        c = cands[i]
        dup = False
        for j in picked:
            if styles[j] != styles[i]:
                continue
            d = cands[j]
            common, ci, di = np.intersect1d(c.ys, d.ys, assume_unique=True, return_indices=True)
            if len(common) and (np.abs(c.xs[ci] - d.xs[di]) <= near).sum() >= overlap * len(c.ys):
                dup = True
                break
        if not dup:
            picked.append(i)
        if len(picked) >= max_curves:
            break
    while len(picked) > 1 and sum(len(cv) for i in picked for cv in cands[i].curves) > max_points:
        picked.pop()
    return picked


def curves_of(cands, picked, max_curves=MAX_CURVES):
    """The submission's curves for the chosen candidates (a split candidate gives several), at most max_curves."""
    return [cv for i in picked for cv in cands[i].curves][:max_curves]


def keep_scores(cands, feats, booster, names):
    """The model's keep score per candidate; NaN where a rule drops it."""
    if not cands:
        return np.zeros(0)
    s = booster.predict(feats[names])
    drop = np.array([rule_drop(c) is not None for c in cands])
    return np.where(drop, np.nan, s)


def select_well(cands, feats, booster, thr, names):
    """Stage 5 end to end for one well: the curves to submit."""
    if not cands:
        return []
    scores = keep_scores(cands, feats, booster, names)
    styles = [style_of(r) for r in feats.to_dict("records")]
    return curves_of(cands, choose(cands, scores, thr, styles))
