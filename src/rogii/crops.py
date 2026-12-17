"""Training crop sampler (host baseline): 256x256 crops, most centred near an annotated curve pixel."""
import zlib

import numpy as np

from .io import load_mask, load_rgb
from .paths import cleaned_path, image_path, mask_path

C, CROPS, POSITIVE = 256, 64, 46


def crops_of(args):
    """args: (id, batch) or (id, batch, images): images is a cleaned-scan cache (scripts/clean_cache.py), or None for raw."""
    wid, batch, *rest = args
    images = rest[0] if rest else None
    rng = np.random.default_rng(zlib.crc32(wid.encode()))
    X = load_rgb(cleaned_path(images, wid, batch) if images else image_path(wid, batch))
    M = load_mask(mask_path(wid, batch))
    H, W = M.shape
    xs_, ys_ = np.zeros((CROPS, C, C, 3), np.uint8) + 255, np.zeros((CROPS, C, C), np.uint8)
    yy, xx = np.nonzero(M)
    if len(yy) == 0:
        return xs_[:0], ys_[:0]
    lo, hi = int(yy.min()), int(yy.max())
    for t in range(CROPS):
        if t < POSITIVE:
            j = rng.integers(len(yy))
            y0 = int(yy[j]) - int(rng.integers(32, C - 32))
            x0 = int(xx[j]) - int(rng.integers(32, C - 32))
        else:
            y0 = int(rng.integers(lo, max(lo + 1, hi - C)))
            x0 = int(rng.integers(0, max(1, W - C + 1)))
        y0 = max(0, min(y0, H - C)) if H >= C else 0
        x0 = max(0, min(x0, W - C)) if W >= C else 0
        h, w_ = min(C, H - y0), min(C, W - x0)
        xs_[t, :h, :w_] = X[y0:y0 + h, x0:x0 + w_]
        ys_[t, :h, :w_] = M[y0:y0 + h, x0:x0 + w_]
    return xs_, ys_
