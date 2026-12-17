"""Test-time entry points for the Track 2A rules (to be called from scripts/predict_test.py).

Rule c (emit threshold from the metric's arithmetic) replaces stage 5's fixed keep threshold by a per-well one:

    from pipeline.postproc.apply import select_well_adaptive
    curves = select_well_adaptive(cands, feats, booster, names)        # instead of select_well(..., thr, names)

cands, feats come from rogii.decode.candidates.candidate_pool + rogii.select.features.well_features (as
predict_test.py --select builds them); booster, names from rogii.select.train_ranker.load(checkpoint).
"""
from pipeline.postproc.rules import adaptive_threshold


def select_well_adaptive(cands, feats, booster, names, miss_ratio=0.6):
    """Stage 5's choice with the keep threshold set per well by adaptive_threshold (rule c)."""
    from rogii.select.choose import choose, curves_of, keep_scores, style_of
    if not cands:
        return []
    scores = keep_scores(cands, feats, booster, names)
    thr = adaptive_threshold(scores, miss_ratio=miss_ratio)
    styles = [style_of(r) for r in feats.to_dict("records")]
    return curves_of(cands, choose(cands, scores, thr, styles))
