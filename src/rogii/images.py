"""Stage 2, first step: remove images from a raw scan before the tracks are found and cut (rogii.tracks2, rogii.cut).

"Images" = anything that is not curves, grid or text and would make the track finder see ruling where there is none:
  * photos and colour maps: thick (>= IMG_THICK px both ways), dark on average, not one flat colour (a flat colour is
    a shaded track: kept, stage 1 turns it into paper later), or one flat black-ish colour (solid image blocks);
  * striped image logs (acoustic waveforms): vertical ink runs >= IMG_STRIPE_LEN rows covering >= IMG_DENSE of every
    IMG_WIN x IMG_WIN window, with no horizontal ruling around (a dense log-scale grid is ruled across), over an area
    at least IMG_MIN_W wide and IMG_MIN_H tall. Vertical runs, not all ink: a bilevel stipple fill is as dense but made
    of dots, and curves are drawn on it.
Both are painted white. Nothing else changes.
"""
import cv2
import numpy as np

IMG_THICK = 25        # px: photos / colour maps are solid at least this thick both ways (stage 1's FILL_MIN_WIDTH)
IMG_INK = 80          # ...and at least this dark on average (stage 1's FILL_INK)
IMG_FLAT_TOL = 15     # a blob is one flat colour (a shaded track, kept) if IMG_FLAT_SHARE of it is within this of its
IMG_FLAT_SHARE = 0.75 # median colour (stage 1's FILL_UNIFORM_*)
IMG_FLAT_DARK = 80    # ...unless that colour is darker than this (max channel): a shaded track is never black, a solid
                      # black image block is (03e8abe3, bilevel). Stage 1's FILL_MAX_DARK
IMG_BLOCK = 81        # px: ...and a black blob (flat or not) is solid this thick both ways: bunches of a dense jagged
                      # black curve are solid 25-60 px and were cut out as rectangles (20040336)
IMG_WIN = 31          # px: window for ink density
IMG_STRIPE_LEN = 25   # rows: a stripe is a vertical ink run at least this long (gaps up to 3 rows bridged)
IMG_DENSE = 0.15      # share of a window on stripes that makes it image texture; a grid's vertical lines are 0.04-0.08
IMG_RULED = 0.03      # ...unless horizontal runs >= 60 px cover this share of the rows around it: a dense log grid is
                      # ruled across, an image log is not
IMG_MIN_W = 60        # px: a striped image area is at least this wide...
IMG_MIN_H = 200       # ...and this tall
IMG_GROW = 4          # px: painted area grown by this (anti-aliased edges)


def image_mask(rgb, dark):
    """Bool mask of image pixels. dark: ink darkness 0-255 (tracks.darkness)."""
    ink = (dark >= 40).astype(np.uint8)
    mask = np.zeros(ink.shape, bool)
    # photos and colour maps: thick dark blobs that are not one flat colour
    thick = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((IMG_THICK, IMG_THICK), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(thick, connectivity=8)
    if n > 1:
        mean = np.bincount(lab.ravel(), dark.ravel().astype(np.float64), n) / np.maximum(np.bincount(lab.ravel(), minlength=n), 1)
        for i in np.flatnonzero(mean >= IMG_INK):
            if i == 0:
                continue
            x, y, w, h = stats[i, :4]
            comp = lab[y:y + h, x:x + w] == i
            px = rgb[y:y + h, x:x + w][comp].astype(np.int16)
            med = np.median(px, axis=0)
            flat = np.mean(np.abs(px - med).max(axis=1) <= IMG_FLAT_TOL) >= IMG_FLAT_SHARE
            if flat and med.max() >= IMG_FLAT_DARK:
                continue                                  # one flat pale colour: a shaded track, not an image
            if med.max() < IMG_FLAT_DARK:                 # black, flat or not (anti-aliased curve bunches fail the flat test)
                big = cv2.morphologyEx(comp.astype(np.uint8), cv2.MORPH_OPEN, np.ones((IMG_BLOCK, IMG_BLOCK), np.uint8),
                                       borderType=cv2.BORDER_CONSTANT, borderValue=0)   # outside the crop is paper
                                       # (OpenCV's default counts it as ink: a 25 px blob survived an 81 px opening)
                if not big.any():
                    continue                              # black but not a block: a dense curve's bunch
                comp = cv2.dilate(big, np.ones((IMG_THICK, IMG_THICK), np.uint8)).astype(bool) & comp
            mask[y:y + h, x:x + w] |= comp
    # striped image logs: dense ink texture over a large area
    from rogii.tracks import runs
    stripes = runs(ink.astype(bool), IMG_STRIPE_LEN, 3, horizontal=False)
    dens = cv2.boxFilter(stripes.astype(np.float32), -1, (IMG_WIN, IMG_WIN))
    hrun = runs(ink.astype(bool), 60, 3, horizontal=True)
    ruled = cv2.boxFilter(hrun.astype(np.float32), -1, (IMG_WIN, 3 * IMG_WIN)) >= IMG_RULED
    dense = ((dens >= IMG_DENSE) & ~ruled).astype(np.uint8)
    dense = cv2.morphologyEx(dense, cv2.MORPH_OPEN, np.ones((IMG_MIN_H, IMG_MIN_W), np.uint8))
    dense = cv2.dilate(dense, np.ones((IMG_WIN, IMG_WIN), np.uint8))   # back out to the area's edges
    mask |= dense.astype(bool)
    if IMG_GROW:
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((2 * IMG_GROW + 1,) * 2, np.uint8)).astype(bool)
    return fill_holes(mask)


def fill_holes(mask):
    """Areas the image mask encloses are part of the image: labels and arrows printed on an image log break the
    thick-blob test and were left as islands (04f70cca). A track never is enclosed: it reaches the crop's top and bottom."""
    outside = np.pad(~mask, 1, constant_values=True).astype(np.uint8)
    cv2.floodFill(outside, None, (0, 0), 2)
    return mask | (outside[1:-1, 1:-1] == 1)


def remove_images(rgb, dark=None):
    """(rgb with images painted white, mask)."""
    from rogii import tracks as T
    dark = T.darkness(rgb) if dark is None else dark
    m = image_mask(rgb, dark)
    out = rgb.copy()
    out[m] = 255
    return out, m
