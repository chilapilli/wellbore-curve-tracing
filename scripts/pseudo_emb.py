"""Track 2D's oracle: embedding maps made from the labels, in the contract stage 3 writes (r34_full_e and later), so
stage 4's embedding terms can be built and bounded before a model predicts them.

  python scripts/pseudo_emb.py --ids outputs/analysis/ids_dev30.txt [--out outputs/unet/gt_pseudo_emb/maps]

For each well, every labelled curve gets a random 12-d unit vector times SCALE; each pixel of the curve mask
(p >= MASK_THR, from PROBS) that lies on a curve's line (drawn LINE px wide) takes that curve's vector, the mean of the
vectors where several lines cross it, and Gaussian noise of NOISE per dimension on every mask pixel (pixels on no
labelled line get noise only: off-label ink). mult is 255 where at least two lines cover a mask pixel. Writes
<out>/<id>.npz with emb_idx (N,) int64 (flat y W + x, sorted), emb (N, 12) float16 and mult (H, W) uint8.
"""
import argparse
import hashlib
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, f"{ROOT}/src")
from rogii.io import load_prob, prob_file  # noqa: E402
from rogii.paths import read_curves  # noqa: E402

PROBS = os.environ.get("PROBS", f"{ROOT}/outputs/probs_unet3_r18_v2")
D, SCALE, NOISE, LINE, MASK_THR = 12, 3.0, 0.3, 3, 38          # MASK_THR: 0.15 of 255, as stage 3 writes emb


def parts(curve):
    out, cur = [], []
    for q in curve:
        if q is None:
            if len(cur) > 1:
                out.append(cur)
            cur = []
        else:
            cur.append(q)
    return out + ([cur] if len(cur) > 1 else [])


def well(wid, curves, H, W, p):
    idx = np.flatnonzero(p.reshape(-1) >= MASK_THR).astype(np.int64)
    acc = np.zeros((len(idx), D), np.float32)
    cnt = np.zeros(len(idx), np.int32)
    rng = np.random.default_rng(int(hashlib.md5(wid.encode()).hexdigest()[:8], 16))
    for c in curves:
        v = rng.normal(size=D).astype(np.float32)
        v *= SCALE / np.linalg.norm(v)
        for part in parts(c):
            pts = np.round(np.asarray(part, np.float64)).astype(np.int64)
            x0, y0 = max(0, pts[:, 0].min() - LINE), max(0, pts[:, 1].min() - LINE)
            x1, y1 = min(W, pts[:, 0].max() + LINE + 1), min(H, pts[:, 1].max() + LINE + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            canvas = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.polylines(canvas, [(pts - [x0, y0]).astype(np.int32).reshape(-1, 1, 2)], False, 1, LINE)
            ys, xs = np.nonzero(canvas)
            f = (ys + y0).astype(np.int64) * W + (xs + x0)
            pos = np.searchsorted(idx, f)
            ok = pos < len(idx)
            ok[ok] = idx[pos[ok]] == f[ok]
            pos = np.unique(pos[ok])                    # a pixel counts once per part
            acc[pos] += v
            cnt[pos] += 1
    emb = np.where(cnt[:, None] > 0, acc / np.maximum(cnt, 1)[:, None], 0)
    emb += rng.normal(scale=NOISE, size=emb.shape).astype(np.float32)
    mult = np.zeros(H * W, np.uint8)
    mult[idx[cnt >= 2]] = 255
    return idx, emb.astype(np.float16), mult.reshape(H, W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", default=f"{ROOT}/outputs/unet/gt_pseudo_emb/maps")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ids = [l.strip() for l in open(a.ids) if l.strip() and not l.startswith("#")]
    sol = read_curves("b12").set_index("id")
    for k, wid in enumerate(ids, 1):
        dst = f"{a.out}/{wid}.npz"
        if os.path.exists(dst):
            continue
        p = load_prob(prob_file(PROBS, wid))
        H, W = p.shape
        idx, emb, mult = well(wid, json.loads(sol.loc[wid, "curves"]), H, W, p)
        np.savez_compressed(f"{dst[:-4]}.tmp.npz", emb_idx=idx, emb=emb, mult=mult)
        os.replace(f"{dst[:-4]}.tmp.npz", dst)
        print(f"{k}/{len(ids)} {wid} {len(idx)} mask px, {int((mult > 0).sum())} shared", flush=True)


if __name__ == "__main__":
    main()
