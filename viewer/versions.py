"""Versions: one folder per model or post-processing variant, holding its curves (and maps) for b12 and test wells,
and, once scored, its scores and error cards.

  outputs/viewer/versions/<name>/version.json     what it is: kind, source, post-processing settings, git commit
                                 wells.json       {"b12": [ids], "test": [ids]} that have curves
                                 curves/<id>.json the well's predicted curves (submission format)
                                 probs/<id>.npz   probability map, uint8 (np.savez_compressed, key "p"), if any
                                 scores.json      overall, n, by scan type, test-mix estimate (b12 only)
                                 per_well.csv     id, mode, score, pairs, missed, spurious
                                 errors.csv       one row per error card
                                 windows.csv      one row per scored 1,600-row window
  outputs/viewer/jobs/<name>.json                 progress of the job building it
  outputs/viewer/cache/modes.json                 PIL mode of every scan looked at

Set ROGII_VIEWER_DIR to put outputs/viewer elsewhere (tests do).
The `cleaned scan` image is read from the cleaned-scan cache (scripts/clean_cache.py), outputs/mixed_v3 by default (bilevel scans cleaned, the rest raw);
set ROGII_CLEANED to show another one.
"""
import json
import os
import shutil
import re
import subprocess
import time
from functools import lru_cache
from multiprocessing import get_context

import numpy as np
import pandas as pd
from PIL import Image

import metric
from rogii.paths import RAW, ROOT, image_path, val_ids

Image.MAX_IMAGE_PIXELS = None
TEST_LIST = os.path.join(ROOT, "configs", "viewer_test_wells.txt")
EXTRA_B12 = os.path.join(ROOT, "configs", "val_b12_bilevel_palette.txt")
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
PP_KEYS = ("THRESHOLD", "MIN_LINK", "MIN_TRACK", "MAX_CURVES", "GAP_MAX", "COL_MAX", "MIN_TRACK_PER_ROW", "JOIN_PX")
TYPE_OF = {"RGB": "rgb", "RGBA": "rgb", "L": "rgb", "1": "bilevel", "P": "palette"}
TEST_MIX = {"rgb": 0.624, "bilevel": 0.192, "palette": 0.184}     # shares of the 1,000 test scans


def viewer_dir():
    return os.environ.get("ROGII_VIEWER_DIR", os.path.join(ROOT, "outputs", "viewer"))


def vdir(name):
    if not NAME_RE.match(name or ""):
        raise ValueError(f"bad version name {name!r}: letters, digits, _ . - only")
    return os.path.join(viewer_dir(), "versions", name)


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def _read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


# ---------------------------------------------------------------- wells

def read_ids(path):
    with open(path) as f:
        return [s.strip() for s in f if s.strip() and not s.startswith("#")]


@lru_cache(maxsize=1)
def all_b12_ids():
    return tuple(pd.read_csv(os.path.join(RAW, "train_curves_b12.csv"), dtype={"id": str}, usecols=["id"]).id)


@lru_cache(maxsize=1)
def all_test_ids():
    return tuple(pd.read_csv(os.path.join(RAW, "sample_submission.csv"), dtype={"id": str}, usecols=["id"]).id)


@lru_cache(maxsize=1)
def default_b12():
    """The 60 validation wells of the baseline + the 24 bilevel/palette wells."""
    return tuple(val_ids(60)) + tuple(read_ids(EXTRA_B12))


def well_sets():
    """The wells the viewer offers: b12 = default_b12(); test = the sample in configs/viewer_test_wells.txt. Wells
    any version has curves for are added (e.g. after --wells all-b12)."""
    b12 = list(default_b12())
    test = read_ids(TEST_LIST) if os.path.exists(TEST_LIST) else []
    for v in list_versions():
        b12 += [w for w in v["well_ids"].get("b12", []) if w not in b12]
        test += [w for w in v["well_ids"].get("test", []) if w not in test]
    return {"b12": b12, "test": test}


def set_of(wid):
    if wid in all_b12_ids():
        return "b12"
    if wid in all_test_ids():
        return "test"
    raise ValueError(f"{wid} is neither a b12 nor a test well")


def image_file(set_, wid):
    if set_ == "b12":
        return image_path(wid, "b12")
    for d in ("test_images_01", "test_images_02"):
        p = os.path.join(RAW, d, f"{wid}.tif")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"test image {wid}")


def cleaned_dir():
    return os.environ.get("ROGII_CLEANED", os.path.join(ROOT, "outputs", "mixed_v3"))


def cleaned_file(set_, wid):
    """The well's cleaned scan (<cache>/<raw folder>/<id>.png), or None if it is not cleaned yet."""
    try:
        folder = os.path.basename(os.path.dirname(image_file(set_, wid)))
    except FileNotFoundError:
        return None
    path = os.path.join(cleaned_dir(), folder, f"{wid}.png")
    if os.path.exists(path):
        return path
    raw = path[:-4] + ".tif"                  # a mode that is not cleaned: the cache links the raw scan (only bilevel
    return raw if os.path.exists(raw) else None   # scans are cleaned)


TRACK_STEP = 8          # rows between samples of a track border (then thinned to where it bends)


def track_lines(set_, wid, H):
    """Stage 2's track borders for the viewer, from <id>.tracks.json beside the cleaned scan; None if there is none.
    {"borders": [[[x, y], ...], ...] (each track's left and right border as polylines, row by row as
    rogii.cut.labels cuts them, split where the number of tracks changes), "untrusted": [[y0, y1], ...] (rows with no
    tracks: kept whole), "n": most tracks in a row}."""
    png = cleaned_file(set_, wid)
    path = png and png[:-4] + ".tracks.json"
    if not path or not os.path.exists(path):
        return None
    from rogii import tracks2
    bands = _read_json(path, [])
    ys = np.unique(np.concatenate([np.arange(0, H, TRACK_STEP), [H - 1]] +
                                  [[b["y0"], max(b["y0"], b["y1"] - 1)] for b in bands])).clip(0, H - 1)
    xl, xr = tracks2.border_rows(bands, ys)
    count = (~np.isnan(xl)).sum(1) if xl.size else np.zeros(len(ys), int)
    borders = []
    for k in range(xl.shape[1]):
        for xs in (xl[:, k], xr[:, k]):
            run = []
            for i, y in enumerate(ys):
                if np.isnan(xs[i]) or (run and count[i] != count[i - 1]):
                    if len(run) > 1:
                        borders.append(_thin(run))
                    run = []
                if not np.isnan(xs[i]):
                    run.append([round(float(xs[i]), 1), int(y)])
            if len(run) > 1:
                borders.append(_thin(run))
    untrusted, start = [], None
    for i, y in enumerate(ys):
        if count[i] == 0 and start is None:
            start = int(y)
        if count[i] > 0 and start is not None:
            untrusted.append([start, int(y)])
            start = None
    if start is not None:
        untrusted.append([start, H])
    return {"borders": borders, "untrusted": untrusted, "n": int(xl.shape[1])}


def _thin(pts, tol=0.5):
    """Douglas-Peucker: keep the fewest points such that every dropped one lies within tol px (in x) of the line."""
    a = np.asarray(pts, float)
    keep = np.zeros(len(a), bool)
    keep[[0, -1]] = True
    stack = [(0, len(a) - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        (x0, y0), (x1, y1) = a[i], a[j]
        mid = a[i + 1:j]
        d = np.abs(x0 + (x1 - x0) * (mid[:, 1] - y0) / max(y1 - y0, 1) - mid[:, 0])
        k = int(d.argmax())
        if d[k] > tol:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return [pts[i] for i in np.flatnonzero(keep)]


def scan_mode(set_, wid):
    """PIL mode of the scan (from the TIFF header), cached in cache/modes.json."""
    path = os.path.join(viewer_dir(), "cache", "modes.json")
    cache = _read_json(path, {})
    key = f"{set_}/{wid}"
    if key not in cache:
        cache = _read_json(path, {})
        cache[key] = Image.open(image_file(set_, wid)).mode
        _write_json(path, cache)
    return cache[key]


def _header_mode(path):
    return Image.open(path).mode


def make_test_list(path=TEST_LIST, seed=0):
    """150 test wells: 50 bilevel, 50 palette, 50 RGB/RGBA/grey (by TIFF header), sampled with `seed`."""
    ids = list(all_test_ids())
    with get_context("spawn").Pool(8) as pool:
        modes = pool.map(_header_mode, [image_file("test", w) for w in ids], chunksize=16)
    cache_path = os.path.join(viewer_dir(), "cache", "modes.json")
    cache = _read_json(cache_path, {})
    cache.update({f"test/{w}": m for w, m in zip(ids, modes)})
    _write_json(cache_path, cache)
    df = pd.DataFrame({"id": ids, "kind": [{"1": "bilevel", "P": "palette"}.get(m, "rgb") for m in modes]})
    pick = pd.concat([df[df.kind == k].sample(50, random_state=seed) for k in ("bilevel", "palette", "rgb")])
    out = sorted(pick.id)
    with open(path, "w") as f:
        f.write(f"# 150 test wells for the viewer: 50 bilevel, 50 palette, 50 RGB/RGBA/grey (seed {seed}). "
                "Made by viewer.versions.make_test_list.\n")
        f.write("\n".join(out) + "\n")
    return out


# ---------------------------------------------------------------- version folders

def meta(name):
    return _read_json(os.path.join(vdir(name), "version.json"), {})


PATH_KEYS = ("weights", "source", "probs_dir")


def _repo_path(p):
    """`p` relative to the repo when it is inside it: version folders are copied between teammates' machines."""
    if isinstance(p, str) and os.path.isabs(p):
        r = os.path.relpath(p, ROOT)
        if not r.startswith(".."):
            return r
    return p


def write_meta(name, **fields):
    m = meta(name)
    m.update({k: _repo_path(v) if k in PATH_KEYS else v for k, v in fields.items()}, name=name)
    m.setdefault("created", time.strftime("%Y-%m-%d %H:%M"))
    try:
        m.setdefault("git", subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True,
                                           text=True).stdout.strip())
    except OSError:
        pass
    _write_json(os.path.join(vdir(name), "version.json"), m)
    return m


def wells_of(name):
    return _read_json(os.path.join(vdir(name), "wells.json"), {"b12": [], "test": []})


def curves_path(name, wid):
    return os.path.join(vdir(name), "curves", f"{wid}.json")


def save_curves(name, rows):
    """rows: {id: curves JSON string}. Adds or replaces those wells' curves and updates wells.json."""
    os.makedirs(os.path.join(vdir(name), "curves"), exist_ok=True)
    wells = wells_of(name)
    for wid, js in rows.items():
        with open(curves_path(name, wid), "w") as f:
            f.write(js if isinstance(js, str) else json.dumps(js, separators=(",", ":")))
        s = set_of(wid)
        if wid not in wells[s]:
            wells[s].append(wid)
    _write_json(os.path.join(vdir(name), "wells.json"), wells)


def load_curves(name, wid):
    with open(curves_path(name, wid)) as f:
        return f.read()


def export_csv(name, path, set_=None):
    """The version's curves as a submission-style CSV (id, curves)."""
    wells = wells_of(name)
    ids = [w for s in ("b12", "test") if set_ in (None, s) for w in wells[s]]
    pd.DataFrame({"id": ids, "curves": [load_curves(name, w) for w in ids]}).to_csv(path, index=False)


def probs_file(name, wid):
    """Path of the well's probability map for this version (following "probs_from"), or None."""
    seen = set()
    while name and name not in seen:
        seen.add(name)
        p = os.path.join(vdir(name), "probs", f"{wid}.npz")
        if os.path.exists(p):
            return p
        name = meta(name).get("probs_from")
    return None


def load_probs(name, wid):
    p = probs_file(name, wid)
    return None if p is None else np.load(p)["p"]


def about(m):
    """One line on where a version comes from: what it was built from, then its note."""
    kind = m.get("kind")
    if kind == "weights":
        out = f"Checkpoint {m.get('weights')}"
    elif kind == "postprocess":
        pp = ", ".join(f"{k}={v:g}" for k, v in (m.get("pp") or {}).items())
        out = f"Maps of {m.get('base')}" + (f", post-processing {pp}" if pp else ", same post-processing")
    elif kind == "curves":
        out = f"Curves from {m.get('source')}"
    else:
        out = ""
    note = (m.get("note") or "").strip()
    return " ".join(x for x in (out + "." if out else "", note) if x)


def list_versions():
    root = os.path.join(viewer_dir(), "versions")
    out = []
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        if not NAME_RE.match(name):
            continue
        w = wells_of(name)
        m = meta(name)
        out.append({"name": name, "meta": m, "about": about(m),
                    "scores": _read_json(os.path.join(vdir(name), "scores.json")),
                    "wells": {s: len(w.get(s, [])) for s in ("b12", "test")}, "well_ids": w,
                    "status": _read_json(os.path.join(viewer_dir(), "jobs", f"{name}.json"))})
    return out


def progress(name, stage, done, total, error=None):
    _write_json(os.path.join(viewer_dir(), "jobs", f"{name}.json"),
                {"stage": stage, "done": done, "total": total, "error": error, "time": time.strftime("%H:%M:%S")})


# ---------------------------------------------------------------- building versions

def import_probs(name, src_dirs, wells):
    """Copy <src>/<id>.npy maps into the version as compressed .npz (<src>/<id>.npz is copied as it is).
    Returns the number imported."""
    os.makedirs(os.path.join(vdir(name), "probs"), exist_ok=True)
    n = 0
    for k, wid in enumerate(wells):
        dst = os.path.join(vdir(name), "probs", f"{wid}.npz")
        if os.path.exists(dst):
            continue
        for d in src_dirs:
            src = os.path.join(d, f"{wid}.npy")
            if os.path.exists(src):
                np.savez_compressed(dst, p=np.load(src))
                n += 1
                break
            if os.path.exists(src[:-4] + ".npz"):
                shutil.copyfile(src[:-4] + ".npz", dst)
                n += 1
                break
        progress(name, "importing maps", k + 1, len(wells))
    return n


def predict_wells(name, weights, set_, wells):
    """Run the model on wells that have no map yet; maps saved as .npz."""
    import torch
    from rogii.infer import predict
    from rogii.io import load_rgb
    from rogii.model import UNet, device
    todo = [w for w in wells if probs_file(name, w) is None]
    if not todo:
        return 0
    dev = device()
    net = UNet().to(dev)
    net.load_state_dict(torch.load(weights, map_location=dev))
    net.eval()                                            # BatchNorm must use running statistics
    os.makedirs(os.path.join(vdir(name), "probs"), exist_ok=True)
    for k, wid in enumerate(todo):
        progress(name, f"predicting {set_}", k, len(todo))
        np.savez_compressed(os.path.join(vdir(name), "probs", f"{wid}.npz"),
                            p=predict(net, load_rgb(image_file(set_, wid)), dev))
    progress(name, f"predicting {set_}", len(todo), len(todo))
    return len(todo)


def _post_one(args):
    wid, set_, prob_file, overrides = args
    from rogii import postprocess as pp
    from rogii.io import dumps, load_rgb
    for k, v in overrides.items():
        setattr(pp, k, type(getattr(pp, k))(v))
    prob = np.load(prob_file)["p"]
    return wid, dumps(pp.curves_from_mask(prob >= int(pp.THRESHOLD * 255), load_rgb(image_file(set_, wid))))


def postprocess_version(name, overrides=None, base=None, procs=4):
    """Curves from the maps of `base` (default: this version) with the baseline post-processing and `overrides`
    (keys of PP_KEYS). Only wells whose curves are missing are processed."""
    overrides = {k: v for k, v in (overrides or {}).items()}
    bad = set(overrides) - set(PP_KEYS)
    if bad:
        raise ValueError(f"unknown post-processing settings {sorted(bad)}; known: {PP_KEYS}")
    src = base or name
    if base and base != name:
        write_meta(name, kind="postprocess", base=base, probs_from=base, pp=overrides)
    from rogii import postprocess as pp
    write_meta(name, threshold=float(overrides.get("THRESHOLD", pp.THRESHOLD)))
    jobs = []
    for s in ("b12", "test"):
        for wid in sorted(set(wells_of(src)[s]) | set(_maps_of(src))):
            if set_of(wid) != s or os.path.exists(curves_path(name, wid)):
                continue
            pf = probs_file(src, wid)
            if pf:
                jobs.append((wid, s, pf, overrides))
    with get_context("spawn").Pool(procs) as pool:
        for k, (wid, js) in enumerate(pool.imap_unordered(_post_one, jobs)):
            save_curves(name, {wid: js})
            progress(name, "post-processing", k + 1, len(jobs))
    return len(jobs)


def _maps_of(name):
    """Ids with a map in this version (own folder or probs_from chain)."""
    out, seen = set(), set()
    while name and name not in seen:
        seen.add(name)
        d = os.path.join(vdir(name), "probs")
        out |= {f[:-4] for f in os.listdir(d) if f.endswith(".npz")} if os.path.isdir(d) else set()
        name = meta(name).get("probs_from")
    return out


def import_curves(name, csv_path, probs_dir=None):
    """A version from curves made elsewhere: a CSV with id, curves (b12 and/or test ids), maps optional."""
    df = pd.read_csv(csv_path, dtype={"id": str})
    write_meta(name, kind="curves", source=os.path.abspath(csv_path), probs_dir=probs_dir)
    save_curves(name, dict(zip(df.id, df.curves)))
    if probs_dir:
        import_probs(name, [probs_dir], list(df.id))
    return len(df)


# ---------------------------------------------------------------- scoring

def _errors_one(args):
    wid, gt_cell, pred_cell, zone_cell = args
    from viewer.errors import well_errors
    cards, windows = well_errors(metric._parse_curves(gt_cell, ValueError, wid),
                                 metric._parse_curves(pred_cell, ValueError, wid), metric._parse_zone(zone_cell))
    return wid, cards, windows


def score_version(name, procs=4):
    """Score the version's b12 wells with tools/metric.py and build its error cards. Returns scores.json's content."""
    ids = wells_of(name)["b12"]
    progress(name, "scoring", 0, len(ids))
    sol = pd.read_csv(os.path.join(RAW, "train_curves_b12.csv"), dtype={"id": str})
    sol = sol[sol.id.isin(ids)].reset_index(drop=True)
    sol["Usage"] = "Public"
    sub = pd.DataFrame({"id": ids, "curves": [load_curves(name, w) for w in ids]})
    per = metric.score_per_well(sol, sub, "id", details=True) if ids else {}
    rows = [dict(id=w, mode=scan_mode("b12", w), score=v[0], pairs=v[1], missed=v[2], spurious=v[3])
            for w, v in per.items() if v is not None]
    pw = pd.DataFrame(rows, columns=["id", "mode", "score", "pairs", "missed", "spurious"])
    pw.to_csv(os.path.join(vdir(name), "per_well.csv"), index=False)
    progress(name, "error cards", 0, len(ids))
    s = sol.set_index("id")
    cards, wins = [], []
    with get_context("spawn").Pool(procs) as pool:
        jobs = [(w, s.loc[w, "curves"], c, s.loc[w, "zone"]) for w, c in zip(sub.id, sub.curves)]
        for k, (wid, cs, ws) in enumerate(pool.imap_unordered(_errors_one, jobs)):
            cards += [dict(id=wid, side=c["side"], curve=c["curve"], ya=c["ya"], category=c["category"], F=c["F"],
                           cost=c["cost"], length=c["length"], x0=c["bbox"][0], y0=c["bbox"][1], x1=c["bbox"][2],
                           y1=c["bbox"][3]) for c in cs]
            wins += [dict(id=wid, **w) for w in ws]
            progress(name, "error cards", k + 1, len(ids))
    cols = ["id", "side", "curve", "ya", "category", "F", "cost", "length", "x0", "y0", "x1", "y1"]
    pd.DataFrame(cards, columns=cols).sort_values("cost", ascending=False).to_csv(
        os.path.join(vdir(name), "errors.csv"), index=False)
    pd.DataFrame(wins, columns=["id", "ya", "nG", "nP", "pairs", "missed", "spurious", "S"]).to_csv(
        os.path.join(vdir(name), "windows.csv"), index=False)
    pw["type"] = pw["mode"].map(TYPE_OF)
    by_type = {t: (float(pw[pw.type == t].score.mean()) if (pw.type == t).any() else None) for t in TEST_MIX}
    counts = {t: int((pw.type == t).sum()) for t in TEST_MIX}
    mix = sum(TEST_MIX[t] * by_type[t] for t in TEST_MIX) if all(v is not None for v in by_type.values()) else None
    out = {"overall": float(pw.score.mean()) if len(pw) else None, "n": int(len(pw)), "by_type": by_type,
           "n_by_type": counts, "test_mix": mix, "pairs": float(pw.pairs.mean()) if len(pw) else None,
           "missed": float(pw.missed.mean()) if len(pw) else None,
           "spurious": float(pw.spurious.mean()) if len(pw) else None}
    _write_json(os.path.join(vdir(name), "scores.json"), out)
    progress(name, "done", len(ids), len(ids))
    return out
