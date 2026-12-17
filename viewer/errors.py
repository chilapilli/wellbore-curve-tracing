"""Per-window matching of predicted and labelled curves, exactly as tools/metric.py matches them (same resampling,
zone clipping, F, Hungarian, F >= 0.5), and the outcome of every curve. Shared by the viewer and
scripts/diagnose.py, so both always agree.

Outcomes (classify_window, diagnose's names):
  labelled:  paired | undetected (< 1/3 of it within 4 px of any prediction) | merged (the prediction covering it best
             is paired with another labelled curve) | fragmented (no single piece covers >= 1/3 of it) | impure
             (one piece covers it, but F < 0.5 because the piece also runs along other ink)
  predicted: paired | on_label (>= 50 % within 4 px of a labelled curve) | horizontal (height <= 30 px) |
             vertical (x std < 3 px, height >= 100) | other

well_errors turns these into the viewer's cards, with the spec's names and the score each fix would gain.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

import metric

TAU, CHUNK, FMIN = metric.TAU, metric.WINDOW, metric.PAIR_F_MIN
WEAK_F = 0.8                     # a pair below this F gets a "weak" card
CARD_NAME = {"undetected": "missed", "merged": "merged", "fragmented": "split", "impure": "impure",
             "on_label": "duplicate", "horizontal": "flat", "vertical": "vertical", "other": "other"}


def windows_of(zone):
    """(first row, zone clipped to the window) for every 1,600-row window the zone touches, as the metric cuts them."""
    for ya in np.arange(np.floor(zone[:, 1].min() / CHUNK) * CHUNK, zone[:, 3].max(), CHUNK):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + CHUNK)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc): yield ya, zc


def prepared(parts_obj, zc):
    """[(curve index, clipped curve)] for the curves of a metric._Parts that keep >= MIN_LEN px inside zc."""
    ya, yb = zc[:, 1].min(), zc[:, 3].max()
    out = []
    for i in np.flatnonzero((parts_obj.ymax >= ya) & (parts_obj.ymin <= yb)):
        c = metric._prepare_sampled([parts_obj.curves[i]], zc)
        if c is not None: out.append((int(i), c))
    return out


def pr_matrix(G, P):
    """precision[p, g], recall[p, g] (within TAU), as metric._match computes them."""
    nP, nG = len(P), len(G)
    prec, rec = np.zeros((nP, nG)), np.zeros((nP, nG))
    trees_g = [cKDTree(c.pts) for c in G]; trees_p = [cKDTree(c.pts) for c in P]
    for a, p in enumerate(P):
        for b, g in enumerate(G):
            bx0, by0, bx1, by1 = g.bbox; px0, py0, px1, py1 = p.bbox
            if px0 > bx1 + TAU or px1 < bx0 - TAU or py0 > by1 + TAU or py1 < by0 - TAU: continue
            dp, _ = trees_g[b].query(p.pts, distance_upper_bound=TAU + 1e-9); prec[a, b] = np.isfinite(dp).mean()
            dg, _ = trees_p[a].query(g.pts, distance_upper_bound=TAU + 1e-9); rec[a, b] = np.isfinite(dg).mean()
    return prec, rec


def classify_window(Gc, Pc):
    """Match one window's prepared curves and give every curve its outcome (diagnose's names, see the module doc)."""
    nG, nP = len(Gc), len(Pc)
    if nP:
        prec, rec = pr_matrix(Gc, Pc)
        tot = prec + rec
        F = np.where(tot > 0, 2 * prec * rec / np.where(tot > 0, tot, 1), 0); F[F < FMIN] = 0
        r, c = linear_sum_assignment(-F); ok = F[r, c] >= FMIN
        pair_of_g = {int(cc): int(rr) for rr, cc, o in zip(r, c, ok) if o}
        allp = cKDTree(np.concatenate([p.pts for p in Pc]))
    else:
        prec = rec = F = np.zeros((0, nG)); pair_of_g = {}
    pair_of_p = {v: k for k, v in pair_of_g.items()}
    g_cat, F_g = [], []
    for b, g in enumerate(Gc):
        if b in pair_of_g:
            g_cat.append("paired"); F_g.append(float(F[pair_of_g[b], b])); continue
        F_g.append(0.0)
        ru = float(np.isfinite(allp.query(g.pts, distance_upper_bound=TAU + 1e-9)[0]).mean()) if nP else 0.0
        if ru < 1 / 3: g_cat.append("undetected")
        else:
            a = int(np.argmax(rec[:, b]))
            g_cat.append("merged" if a in pair_of_p else "fragmented" if rec[a, b] < 1 / 3 else "impure")
    tg = cKDTree(np.concatenate([g.pts for g in Gc]))
    p_cat = []
    for a, p in enumerate(Pc):
        if a in pair_of_p: p_cat.append("paired"); continue
        pu = float(np.isfinite(tg.query(p.pts, distance_upper_bound=TAU + 1e-9)[0]).mean())
        x0, y0, x1, y1 = p.bbox
        if pu >= 0.5: p_cat.append("on_label")
        elif y1 - y0 <= 30: p_cat.append("horizontal")
        elif p.pts[:, 0].std() < 3 and y1 - y0 >= 100: p_cat.append("vertical")
        else: p_cat.append("other")
    return dict(g_cat=g_cat, p_cat=p_cat, F_g=F_g, pairs=len(pair_of_g), sumF=float(sum(F_g)),
                prec=prec, rec=rec, pair_of_g=pair_of_g, pair_of_p=pair_of_p)


def well_errors(gt_curves, pred_curves, zone):
    """(cards, windows) of one well. A card is an unpaired curve or a weak pair, with `cost` = the well score gained
    if that one error were fixed (see the design doc); windows are the metric's windows with their score S."""
    zone = np.asarray(zone, float)
    GA, PA = metric._Parts(gt_curves), metric._Parts(pred_curves)
    cards, windows = [], []
    for ya, zc in windows_of(zone):
        G = prepared(GA, zc)
        if not G: continue
        P = prepared(PA, zc) if len(pred_curves) else []
        cw = classify_window([c for _, c in G], [c for _, c in P])
        nG, nP, pairs, sumF = len(G), len(P), cw["pairs"], cw["sumF"]
        missed, spur = nG - pairs, nP - pairs
        den = pairs + 0.5 * missed + 0.5 * spur
        S = sumF / den
        windows.append(dict(ya=float(ya), nG=nG, nP=nP, pairs=pairs, missed=missed, spurious=spur, S=S))
        for b, (gi, g) in enumerate(G):
            cat, F = cw["g_cat"][b], cw["F_g"][b]
            if cat == "paired":
                if F >= WEAK_F: continue
                name, S2 = "weak", (sumF + 1 - F) / den
            else:
                name, S2 = CARD_NAME[cat], (sumF + 1) / (pairs + 1 + 0.5 * (missed - 1) + 0.5 * spur)
            cards.append(dict(side="gt", curve=gi, ya=float(ya), category=name, F=F, dS=S2 - S,
                              length=len(g.pts), bbox=[float(v) for v in g.bbox]))
        for a, (pi, p) in enumerate(P):
            cat = cw["p_cat"][a]
            if cat == "paired": continue
            S2 = sumF / (pairs + 0.5 * missed + 0.5 * (spur - 1))
            cards.append(dict(side="pred", curve=pi, ya=float(ya), category=CARD_NAME[cat], F=0.0, dS=S2 - S,
                              length=len(p.pts), bbox=[float(v) for v in p.bbox]))
    for c in cards:
        c["cost"] = c.pop("dS") / len(windows)
    return cards, windows
