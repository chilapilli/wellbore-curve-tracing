"""How often stage 2's borders (src/rogii/tracks.py) agree with the training zones. NOT accuracy.

The zones are not ground truth for track borders. Annotators drew them loosely around the tracks they labelled: often
25 px outside a border, but sometimes much farther. On skewed scans they are drawn around the drift. Some stop at an
inner line where the annotator chose to split a track, and tracks nobody labelled have no zone at all. So a low
number can mean a bad border or a loose zone. Judge borders by eye (python -m rogii.tracks, from src/); use this
script only to list wells that disagree a lot with their zones, then look at those.

Each zone edge, moved 25 px in, is compared with the detected borders every 400 rows inside the zone:

  row_*         share of (zone edge, row) samples with a detected border within TOL px at that row: track ends only
                ("outer"), or track ends and strong dividers ("all", tracks.strong)
  rect_*        share of zone edges matched by the outermost position of the detected border over the rectangle's
                rows (allows for skew)
  near_zone_*   share of detected borders inside a zone that lie within TOL px of one of its edges
  outside       share of labelled curve points (inside a zone) more than TOL px outside every detected track

  python scripts/eval_tracks.py [--sets tune check] [--per-batch 30] [--procs 8] [--out outputs/tracks_eval/<name>]
  python scripts/eval_tracks.py --ids b12:fc81076d b02:262a5b63      (a few wells)

Sets: tune = --per-batch wells each of b01, b02, b03 (random_state 0); check = the 60 b12 val wells + the 24 bilevel/palette
b12 wells (configs/val_b12_bilevel_palette.txt). Writes edges.csv, dets.csv, curves.csv, wells.csv to --out.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, f"{ROOT}/src")
from rogii import paths, tracks as T  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
ZONE_PAD = 25      # px between a zone edge and the track border it is drawn around
TOL = 5            # px: a detected border this close to a zone border counts
ENV_REACH = 80     # px: detected borders farther than this from a zone border are ignored by the envelope match
SAMPLE = 400       # rows between samples


def zone_borders(zone, y):
    """[(x, rect index, side)] of the borders of every zone rectangle covering row y (side -1 left, +1 right)."""
    return [(e, i, side) for i, (x0, y0, x1, y1) in enumerate(zone) if y0 <= y <= y1
            for e, side in ((x0 + ZONE_PAD, -1), (x1 - ZONE_PAD, 1))]


def compare_well(job):
    batch, wid, curves_cell, zone_cell, out_dir = job
    path = paths.image_path(wid, batch)
    with Image.open(path) as im:
        mode, W = im.mode, im.width
    t = time.time()
    bands = T.find_tracks(path)
    secs = time.time() - t
    T.save(bands, os.path.join(out_dir, "tracks", f"{wid}.json"))
    zone = json.loads(zone_cell)
    base = dict(batch=batch, id=wid, mode=mode)
    edges, dets = [], []
    if zone:
        ys = np.arange(SAMPLE // 2, int(max(z[3] for z in zone)), SAMPLE)
        for y in ys:
            gts = zone_borders(zone, y)
            if not gts:
                continue
            band = T.track_at(bands, y)
            outer = [e for t in band["tracks"] for e in t]
            divs = band["dividers"]
            for g, i, side in gts:
                if g < 0 or g > W - 1:
                    edges.append(dict(base, y=int(y), g=g, rect=i, side=side, off_image=True))
                    continue
                x_out = min(outer, key=lambda e: abs(e - g), default=np.nan)
                near = min(divs, key=lambda d: abs(d[0] - g), default=[np.nan, 0.0, 0.0, 0.0])
                edges.append(dict(base, y=int(y), g=round(g, 1), rect=i, side=side, off_image=False,
                                  x_out=x_out, x_div=near[0], div_ratio=near[1], div_top=near[2], div_spacing=near[3]))
            lo_hi = [(x0, x1) for x0, y0, x1, y1 in zone if y0 <= y <= y1]
            for x, kind, d in [(e, "outer", [0, 0, 0, 0]) for e in outer] + [(d[0], "divider", d) for d in divs]:
                if any(lo <= x <= hi for lo, hi in lo_hi):
                    dets.append(dict(base, y=int(y), x=x, kind=kind, ratio=d[1], top=d[2], spacing=d[3],
                                     d_gt=min(abs(x - g) for g, _, _ in gts)))
    curves = []
    starts = np.array([b["y0"] for b in bands])
    for k, c in enumerate(json.loads(curves_cell)):
        pts = np.array([p for p in c if p is not None], float)
        if len(pts) == 0:
            continue
        inz = np.zeros(len(pts), bool)
        for x0, y0, x1, y1 in zone:
            inz |= (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
        pts = pts[inz]
        if len(pts) == 0:
            continue
        bi = np.clip(np.searchsorted(starts, pts[:, 1], side="right") - 1, 0, len(bands) - 1)
        inside = np.zeros(len(pts), bool)
        for j in np.unique(bi):
            m = bi == j
            for xl, xr in bands[j]["tracks"]:
                inside[m] |= (pts[m, 0] >= xl - TOL) & (pts[m, 0] <= xr + TOL)
        curves.append(dict(base, curve=k, n=len(pts), outside=int((~inside).sum())))
    return edges, dets, curves, dict(base, secs=round(secs, 1), bands=len(bands))


def jobs_for(sets, per_batch, out_dir, ids=None):
    jobs = []
    if ids:                                          # "b12:fc81076d b02:262a5b63 ..."
        for item in ids:
            b, wid = item.split(":")
            r = paths.read_curves(b).set_index("id").loc[wid]
            jobs.append(("ids", b, wid, r.curves, r.zone, out_dir))
        return jobs
    if "tune" in sets:
        for b in ("b01", "b02", "b03"):
            df = paths.read_curves(b)
            on_disk = {f[:-4] for f in os.listdir(paths.find(f"train_images_{b}"))}
            df = df[df.id.isin(on_disk)].sample(per_batch, random_state=0)
            jobs += [("tune", b, r.id, r.curves, r.zone, out_dir) for r in df.itertuples()]
    if "check" in sets:
        df = paths.read_curves("b12").set_index("id")
        extra = [ln.split(",")[0].strip() for ln in open(f"{ROOT}/configs/val_b12_bilevel_palette.txt")
                 if ln.strip() and not ln.startswith("#")]
        for wid in list(dict.fromkeys(paths.val_ids() + extra)):
            jobs.append(("check", "b12", wid, df.loc[wid, "curves"], df.loc[wid, "zone"], out_dir))
    return jobs


def _run(job):
    name, *rest = job
    e, d, c, w = compare_well(tuple(rest))
    for rows in (e, d, c):
        for r in rows:
            r["set"] = name
    w["set"] = name
    return e, d, c, w


def with_matches(edges):
    """Per-row matches (ok_outer, ok_all) and per-rectangle "envelope" matches (env_outer, env_all) of zone borders.
    Envelope: a skewed scan's border drifts sideways (fb5d9590: 264 -> 320 px down the well) and the zone rectangle is
    drawn around the drift, so its edge matches the outermost position of the detected border over the rectangle's
    rows, not every row. Detected borders more than ENV_REACH px from the zone border are not considered."""
    e = edges[~edges.off_image].copy()
    strong_div = e.apply(lambda r: T.strong([r.x_div, r.div_ratio, r.div_top, r.div_spacing]), axis=1)
    e["x_all"] = np.where(strong_div & ((e.x_div - e.g).abs() < (e.x_out - e.g).abs()), e.x_div, e.x_out)
    for k in ("out", "all"):
        e[f"ok_{k}"] = (e[f"x_{k}"] - e.g).abs() <= TOL
        x = e[f"x_{k}"].where((e[f"x_{k}"] - e.g).abs() <= ENV_REACH)
        lo = x.groupby([e.id, e.rect, e.side]).transform("min")
        hi = x.groupby([e.id, e.rect, e.side]).transform("max")
        e[f"env_{k}"] = (np.where(e.side < 0, lo, hi) - e.g).abs() <= TOL
    return e


def summary(edges, dets, curves):
    e = with_matches(edges)
    lines = []
    for (s, m), g in [((s, "all"), g) for s, g in e.groupby("set")] + list(e.groupby(["set", "mode"])):
        dd = dets[(dets.set == s) & ((dets["mode"] == m) | (m == "all"))]
        cc = curves[(curves.set == s) & ((curves["mode"] == m) | (m == "all"))]
        rect = g.groupby(["id", "rect", "side"])[["env_out", "env_all"]].first()
        o = dd[dd.kind == "outer"]
        v = dd[dd.kind == "divider"]
        v = v[v.apply(lambda r: T.strong([r.x, r.ratio, r.top, r.spacing]), axis=1)] if len(v) else v
        lines.append(dict(set=s, mode=m, wells=g.id.nunique(), edges=len(rect),
                          row_outer=g.ok_out.mean(), row_all=g.ok_all.mean(),
                          rect_outer=rect.env_out.mean(), rect_all=rect.env_all.mean(),
                          near_zone_outer=(o.d_gt <= TOL).mean() if len(o) else np.nan,
                          near_zone_div=(v.d_gt <= TOL).mean() if len(v) else np.nan,
                          div_per_edge=len(v) / max(1, len(g)),
                          outside=cc.outside.sum() / max(1, cc.n.sum())))
    return pd.DataFrame(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sets", nargs="+", default=["tune", "check"])
    ap.add_argument("--per-batch", type=int, default=30)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--ids", nargs="+", help="only these wells, as batch:id (replaces --sets)")
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "tracks_eval", "latest"))
    args = ap.parse_args()
    jobs = jobs_for(args.sets, args.per_batch, args.out, args.ids)
    t = time.time()
    with get_context("spawn").Pool(args.procs) as pool:
        res = pool.map(_run, jobs, chunksize=1)
    edges = pd.DataFrame([r for x in res for r in x[0]])
    dets = pd.DataFrame([r for x in res for r in x[1]])
    curves = pd.DataFrame([r for x in res for r in x[2]])
    wells = pd.DataFrame([x[3] for x in res])
    e = with_matches(edges)
    per = e.groupby(["set", "id", "mode"])[["ok_out", "env_out", "ok_all", "env_all"]].mean().reset_index()
    wells = wells.merge(per, on=["set", "id", "mode"], how="left")
    for name, df in (("edges", edges), ("dets", dets), ("curves", curves), ("wells", wells)):
        df.to_csv(os.path.join(args.out, f"{name}.csv"), index=False)
    pd.set_option("display.width", 200)
    print("Agreement with the training zones (NOT accuracy: zones are not ground truth; check borders by eye)\n")
    print(summary(edges, dets, curves).round(3).to_string(index=False))
    print(f"\n{len(jobs)} wells in {time.time() - t:.0f} s; detection {wells.secs.mean():.1f} s per well; "
          f"off-image zone borders: {int(edges.off_image.sum())} of {len(edges)}")
    print("wells that disagree most with their zones (look at them: python -m rogii.tracks --ids ...):")
    print(wells.sort_values("env_all").head(12).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
