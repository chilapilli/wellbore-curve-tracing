"""Pixel-level checks of the stage 3 outputs (docs/stages/3-unet.md, "How we test it"), counted where the loss
weight is 1 (inside the zone or next to a labelled line):

  mask   precision, recall and F1 at the decoder's threshold 0.15 and at 0.5, and average precision (AP)
  dir    mean angle error in degrees on labelled curve pixels (θ = ½ atan2(sin 2θ, cos 2θ); 90° is the worst)
  style  F1 at 0.5 for each of solid, dashed, dotted, and for "broken" (dashed or dotted, either output), on labelled
         curve pixels only: stage 4 reads the style only along a path. (In early versions every weighted
         pixel counted, so a style predicted off the curves was a false positive too.)
"""
import numpy as np
import torch

from .targets import STYLE_NAMES


class Accum:
    """Add batches with `add(logits, targets)`; `result()` gives a dict of floats."""

    def __init__(s, bins=256, mult_ch=None):
        s.mult_ch = mult_ch                   # logit of the multiplicity head (Phase 1), if the net has one
        s.mt = np.zeros(3, np.int64)          # multiplicity on curve pixels: tp, fp, fn at 0.5
        s.pos = np.zeros(bins, np.int64)      # histogram of mask probability on positive / negative pixels
        s.neg = np.zeros(bins, np.int64)
        s.bins = bins
        s.ang_sum = 0.0
        s.ang_n = 0
        s.st = np.zeros((4, 3), np.int64)     # per style (solid, dashed, dotted, broken): tp, fp, fn

    @torch.no_grad()
    def add(s, logits, t):
        logits, t = logits.float(), t.float()
        w = t[:, 6] > 0.5
        y = t[:, 0] > 0.5
        p = torch.sigmoid(logits[:, 0])
        q = (p * (s.bins - 1)).round().long().clamp(0, s.bins - 1)
        s.pos += torch.bincount(q[w & y], minlength=s.bins).cpu().numpy()
        s.neg += torch.bincount(q[w & ~y], minlength=s.bins).cpu().numpy()
        if logits.shape[1] >= 3:
            on = w & y
            d = torch.tanh(logits[:, 1:3])
            a_hat = 0.5 * torch.atan2(d[:, 1], d[:, 0])
            a = 0.5 * torch.atan2(t[:, 2], t[:, 1])
            diff = torch.remainder(a_hat - a, np.pi)
            err = torch.minimum(diff, np.pi - diff)[on]
            s.ang_sum += float(err.sum()) * 180 / np.pi
            s.ang_n += int(err.numel())
        if logits.shape[1] >= 6:
            ps = torch.sigmoid(logits[:, 3:6]) > 0.5
            ts = t[:, 3:6] > 0.5
            ps = torch.cat([ps, ps[:, 1:2] | ps[:, 2:3]], 1)    # 4th: broken = dashed or dotted
            ts = torch.cat([ts, ts[:, 1:2] | ts[:, 2:3]], 1)
            wm = (w & y)[:, None]
            s.st[:, 0] += ((ps & ts) & wm).sum((0, 2, 3)).cpu().numpy()
            s.st[:, 1] += ((ps & ~ts) & wm).sum((0, 2, 3)).cpu().numpy()
            s.st[:, 2] += ((~ps & ts) & wm).sum((0, 2, 3)).cpu().numpy()
        if s.mult_ch is not None and logits.shape[1] > s.mult_ch and t.shape[1] >= 10:
            pm = torch.sigmoid(logits[:, s.mult_ch]) > 0.5
            tm = t[:, 8] > 0.5
            on = w & y
            s.mt += np.array([int((pm & tm & on).sum()), int((pm & ~tm & on).sum()), int((~pm & tm & on).sum())])

    def result(s):
        out = {}
        tp_c = s.pos[::-1].cumsum()[::-1]                 # pixels at or above each bin
        fp_c = s.neg[::-1].cumsum()[::-1]
        P = s.pos.sum()
        for thr in (0.15, 0.5):
            k = int(round(thr * (s.bins - 1)))
            tp, fp = tp_c[k], fp_c[k]
            pr, rc = tp / max(1, tp + fp), tp / max(1, P)
            out[f"prec@{thr}"], out[f"rec@{thr}"] = float(pr), float(rc)
            out[f"f1@{thr}"] = float(2 * pr * rc / max(1e-9, pr + rc))
        prec = tp_c / np.maximum(1, tp_c + fp_c)
        rec = tp_c / max(1, P)
        out["ap"] = float(np.sum(-np.diff(np.concatenate([rec, [0]])) * prec))
        if s.ang_n:
            out["angle_err"] = s.ang_sum / s.ang_n
        if s.st.any():
            for k, name in enumerate(list(STYLE_NAMES) + ["broken"]):
                tp, fp, fn = s.st[k]
                out[f"f1_{name}"] = float(2 * tp / max(1, 2 * tp + fp + fn))
        if s.mt.any():
            tp, fp, fn = s.mt
            out["f1_mult"] = float(2 * tp / max(1, 2 * tp + fp + fn))
        return out
