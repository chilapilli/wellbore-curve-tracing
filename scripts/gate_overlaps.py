"""Where a decoder's missed curves are: overlapped or not, by same or different ink, and how far apart.

  python scripts/gate_overlaps.py outputs/analysis/s4_a040_84/submission_val.csv

Answers the question stage 3 made item 9 (a learned per-curve instance output) conditional on -- "are the errors
mostly same-colour, same-style swaps?" -- by replicating the metric's own matching to name which labelled curves
went unpaired, then describing each one's overlap with its neighbours.

Re-run it after any change to the model or the decoder: the answer chooses the next piece of work. With
`unet3_r18_v2` and the stage 4 decoder, it said no (17.6 % same ink), which dropped item 9. See
[BASELINE_ANALYSIS](../docs/BASELINE_ANALYSIS.md#item-9s-gate-the-answer-is-no).

Writes <out>/gate_rows.csv (one row per curve-window) and <out>/gate_sep.csv (one row per overlapping curve).
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (f"{ROOT}/src", f"{ROOT}/tools", ROOT):
    sys.path.insert(0, p)
import metric
from rogii.paths import image_path, read_curves
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

NEAR = 4.0          # the metric's tolerance: "overlapping" means another labelled curve this close
OVERLAP_MIN = 0.30  # a curve counts as overlapped when this share of its points have a neighbour that close


def windows_with_ids(parts, zone):
    """As metric._Parts.window, but keeping each curve's original index."""
    cand = np.flatnonzero((parts.ymax >= zone[:, 1].min()) & (parts.ymin <= zone[:, 3].max()))
    out = []
    for i in cand:
        c = metric._prepare_sampled([parts.curves[i]], zone)
        if c is not None:
            out.append((int(i), c))
    return out


def matched_ids(G, P):
    """Original indices of the annotated curves that found a partner in this window."""
    gi = [i for i, _ in G]
    if not P:
        return set()
    Gc, Pc = [c for _, c in G], [c for _, c in P]
    n_g, n_p = len(Gc), len(Pc)
    gl = np.array([len(c.pts) for c in Gc]); pl = np.array([len(c.pts) for c in Pc])
    tg = cKDTree(np.concatenate([c.pts for c in Gc]))
    tp = cKDTree(np.concatenate([c.pts for c in Pc]))
    g_of = np.repeat(np.arange(n_g), gl); p_of = np.repeat(np.arange(n_p), pl)
    m = tp.sparse_distance_matrix(tg, metric.TAU + 1e-9, output_type="ndarray")
    i, j = m["i"], m["j"]
    u = np.unique(i * n_g + g_of[j])
    prec = np.bincount(p_of[u // n_g] * n_g + u % n_g, minlength=n_p * n_g).reshape(n_p, n_g) / pl[:, None]
    u = np.unique(j * n_p + p_of[i])
    rec = np.bincount(g_of[u // n_p] * n_p + u % n_p, minlength=n_p * n_g).reshape(n_g, n_p).T / gl[None, :]
    tot = prec + rec
    F = np.where(tot > 0, 2 * prec * rec / np.where(tot > 0, tot, 1.0), 0.0)
    F[F < metric.PAIR_F_MIN] = 0.0
    r, c = linear_sum_assignment(-F)
    return {gi[c[k]] for k in range(len(r)) if F[r[k], c[k]] >= metric.PAIR_F_MIN}


def ink_of(curves, rgb):
    """Median colour of each labelled curve's own pixels, and its darkness against the page."""
    H, W, _ = rgb.shape
    out = []
    for parts in curves:
        # a parsed curve is a LIST of its gap-separated parts, each an (n, 2) array
        q = np.concatenate([np.asarray(a, float) for a in parts]) if len(parts) else np.zeros((0, 2))
        if len(q) == 0:
            out.append(None); continue
        y = np.clip(np.rint(q[:, 1]).astype(int), 0, H - 1)
        x = np.clip(np.rint(q[:, 0]).astype(int), 0, W - 1)
        px = rgb[y, x].astype(float)
        dark = px.sum(1) <= np.percentile(px.sum(1), 60)      # the darkest 60 %: the label can sit off the ink
        out.append(np.median(px[dark], 0) if dark.sum() else np.median(px, 0))
    return out


def overlaps(curves):
    """For each curve: (overlapped share, the partner it overlaps most, that partner's share)."""
    P = metric._Parts(curves)
    pts = [sp.pts for sp in P.curves]
    n = len(pts)
    if n == 0:
        return []
    sub = [p[::2] for p in pts]
    own = np.repeat(np.arange(n), [len(p) for p in sub])
    tree = cKDTree(np.concatenate(sub))
    res = []
    for i, p in enumerate(sub):
        d, j = tree.query(p, k=24, distance_upper_bound=NEAR)
        o = own[np.minimum(j, len(own) - 1)]
        hit = np.isfinite(d) & (o != i)
        share = float(hit.any(1).mean())
        partner, best = None, 0.0
        sep = np.nan
        if hit.any():
            hp, hk = np.nonzero(hit)
            u = np.unique(hp * n + o[hp, hk])
            cnt = np.bincount(u % n, minlength=n) / len(p)
            partner, best = int(cnt.argmax()), float(cnt.max())
        sep = float(np.median(d[hit & (o == partner)])) if partner is not None else np.nan
        res.append((share, partner, best, sep))
    return res


def summarise(d, ink=40.0):
    """Print the gate's answer. `ink`: RGB distance below which two inks count as the same (flat 20-90)."""
    d = d.copy()
    d["ovl"] = d.overlap >= OVERLAP_MIN
    d["same_ink"] = d.ovl & (d.ink_dist < ink)
    m = d[~d.paired]
    print(f"\n{len(d)} curve-windows, {d.id.nunique()} wells: paired {len(d) - len(m)}, missed {len(m)}\n")
    print("Of the missed curve-windows:")
    print(f"  not overlapped at all          {100 * (~m.ovl).mean():5.1f} %")
    print(f"  overlapped, DIFFERENT ink      {100 * (m.ovl & ~m.same_ink).mean():5.1f} %")
    print(f"  overlapped, SAME ink           {100 * m.same_ink.mean():5.1f} %   <- item 9 only helps here")
    print("\nMissed rate by situation (is overlap what breaks it?):")
    for lab, g in (("not overlapped", d[~d.ovl]), ("different-ink overlap", d[d.ovl & ~d.same_ink]),
                   ("same-ink overlap", d[d.same_ink])):
        print(f"  {lab:22s} {100 * (~g.paired).mean():5.1f} %   (n={len(g)})")
    o = d[d.ovl & d.median_sep.notna()]
    if len(o):
        print("\nHow far apart overlapping curves run (4 px ink: under ~1.5 px no mask can split them):")
        for lo, hi, lab in ((0, 1.5, "co-incident <1.5 px"), (1.5, 2.5, "1.5-2.5 px"), (2.5, 4.1, "2.5-4 px")):
            g = o[(o.median_sep >= lo) & (o.median_sep < hi)]
            print(f"  {lab:22s} {100 * len(g) / len(o):5.1f} % of them, missed {100 * (~g.paired).mean():5.1f} %")
        print(f"  median separation      {o.median_sep.median():.2f} px")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("sub", help="a submission_val.csv over b12 wells")
    ap.add_argument("--out", default=None, help="where to write the csvs (default: beside the submission)")
    ap.add_argument("--ink", type=float, default=40.0, help="RGB distance counting as the same ink")
    a = ap.parse_args(argv)
    out = a.out or os.path.dirname(os.path.abspath(a.sub))
    sub = pd.read_csv(a.sub, dtype={"id": str})
    sol = read_curves("b12")
    sol = sol[sol.id.isin(sub.id)].set_index("id")
    rows = []
    for k, (wid, cell) in enumerate(zip(sub.id, sub.curves), 1):
        gt = metric._parse_curves(sol.loc[wid, "curves"], ValueError, wid)
        pr = metric._parse_curves(cell, ValueError, wid)
        zone = np.asarray(metric._parse_zone(sol.loc[wid, "zone"]), float)
        rgb = np.asarray(Image.open(image_path(wid, "b12")).convert("RGB"))
        ink, ov = ink_of(gt, rgb), overlaps(gt)
        G_all, P_all = metric._Parts(gt), metric._Parts(pr)
        for ya in np.arange(np.floor(zone[:, 1].min() / metric.WINDOW) * metric.WINDOW,
                            zone[:, 3].max(), metric.WINDOW):
            zc = zone.copy()
            zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + metric.WINDOW)
            zc = zc[zc[:, 3] > zc[:, 1]]
            if not len(zc):
                continue
            G = windows_with_ids(G_all, zc)
            if not G:
                continue
            P = windows_with_ids(P_all, zc)
            ok = matched_ids(G, P)
            for gi, _ in G:
                share, partner, best, sep = ov[gi]
                dist = np.nan
                if partner is not None and ink[gi] is not None and ink[partner] is not None:
                    dist = float(np.linalg.norm(np.asarray(ink[gi]) - np.asarray(ink[partner])))
                rows.append({"id": wid, "y": float(ya), "curve": gi, "paired": gi in ok,
                             "overlap": share, "partner_share": best, "ink_dist": dist,
                             "median_sep": sep})
        print(f"{k}/{len(sub)} {wid}", flush=True, end="\r")
    d = pd.DataFrame(rows)
    d.to_csv(f"{out}/gate_rows.csv", index=False)
    summarise(d, a.ink)
    print(f"\nrows: {out}/gate_rows.csv")
    return d


if __name__ == "__main__":
    main()
