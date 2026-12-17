"""Scan-type augmentation for stage 3 crops (docs/stages/3-unet.md, "Training data").

The test set has 3-4 x more bilevel and palette scans than training (38 % against 10 %), so colour crops are turned
into look-alikes of those scans, and the photometric changes are mild ones that keep the ink's shape. Nothing here
moves a pixel: flips are done with the targets, in data.py.

  bilevel  the darkest channel thresholded (every ink colour prints black, as on paper logs), after a little blur and
           noise so the edges come out ragged
  palette  quantised to 12-24 colours with Floyd-Steinberg dithering (soft colours turn speckled)
  grey     luminance in all three channels
  hue      the colour channels permuted (red curves become blue ...)
  tone     brightness and contrast
  noise    Gaussian noise (the "noisy" scan tier)
"""
import cv2
import numpy as np
from PIL import Image

P_BILEVEL, P_PALETTE, P_GREY = 0.2, 0.2, 0.05   # for colour crops; the rest stay colour
P_HUE, P_TONE, P_NOISE = 0.3, 0.3, 0.1


def to_bilevel(img, rng):
    v = img.min(axis=2).astype(np.float32)
    s = rng.uniform(0, 0.8)
    if s > 0.2:
        v = cv2.GaussianBlur(v, (0, 0), s)
    v += rng.normal(0, rng.uniform(0, 15), v.shape).astype(np.float32)
    out = np.where(v < rng.uniform(110, 200), 0, 255).astype(np.uint8)
    return np.repeat(out[..., None], 3, axis=2)


def to_palette(img, rng):
    k = int(rng.integers(12, 25))
    q = Image.fromarray(img).quantize(colors=k, dither=Image.Dither.FLOYDSTEINBERG)
    return np.asarray(q.convert("RGB"))


def to_grey(img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return np.repeat(g[..., None], 3, axis=2)


def augment(img, mode, rng):
    """img (h, w, 3) uint8 RGB; mode = the PIL mode of the well's scan ('RGB', 'RGBA', '1', 'P', 'L').
    Returns (augmented image, what was done)."""
    done = []
    if mode not in ("1", "P"):
        r = rng.random()
        if r < P_BILEVEL:
            return to_bilevel(img, rng), "bilevel"
        if r < P_BILEVEL + P_PALETTE:
            img, done = to_palette(img, rng), ["palette"]
        elif r < P_BILEVEL + P_PALETTE + P_GREY:
            img, done = to_grey(img), ["grey"]
    if mode != "1":
        if rng.random() < P_HUE:
            img = np.ascontiguousarray(img[..., rng.permutation(3)])
            done.append("hue")
        if rng.random() < P_TONE:
            f = img.astype(np.float32) * rng.uniform(0.8, 1.1) + rng.uniform(-20, 20)
            img = np.clip(f, 0, 255).astype(np.uint8)
            done.append("tone")
        if rng.random() < P_NOISE:
            f = img.astype(np.float32) + rng.normal(0, rng.uniform(3, 12), img.shape)
            img = np.clip(f, 0, 255).astype(np.uint8)
            done.append("noise")
    return img, "+".join(done) or "none"
