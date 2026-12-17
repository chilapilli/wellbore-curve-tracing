"""Stage 2 then stage 1, in that order: cut the tracks out of a scan and clean what is left.

  1. remove images (rogii.images: photos, colour maps, striped image logs, black blocks)
  2. find the tracks on the scan with images removed (rogii.tracks2.find_tracks)
  3. per strip: remove images, blank everything outside the tracks (TRACK_PAD px of slack for spikes), clean with
     stage 1 told where the tracks are (preprocessing.clean(tracks=...)), then set the outside to pure white again
     (cleaning may tint it). Rows where the scan is not trusted (no long border) are kept whole.

scripts/clean_cache.py does this for every scan and writes <id>.png and <id>.tracks.json side by side.

Later steps tell which pixels are in a track from the JSON:

  from rogii import cut
  lab = cut.labels("outputs/clean_v3/train_images_b01/0018ca82.tracks.json", H, W)   # int16 (H, W)
  # lab == k: inside track k (from 1, left to right); 0: outside every track; -1: row kept whole (not trusted)
  inside = cut.inside(lab)          # bool: lab != 0, the pixels a model should look at

Borders are interpolated row by row (a skewed border is a slant); a track that runs to the scan's edge has its border
at x = 0 or W - 1, so the rightmost track's right edge is always defined.
"""
import numpy as np

from rogii import tracks as T
from rogii import tracks2 as T2
from rogii.images import remove_images

TRACK_PAD = 25   # px outside a track kept when the rest is blanked: spikes overshoot the border (labelled points beyond
                 # the tracks, 40 train wells: < 0.1 % past 10 px outside 3 wells with a missed track; spikes to 36-82
                 # px). Annotators drew zones 25 px outside the borders too


def track_map(bands, y0, n_rows, W):
    """int32 (n_rows, W) for stage 1's tracks=: k inside track k (no padding), 0 elsewhere; None if no row has one."""
    lab = T2.label_map(bands, y0, n_rows, W).astype(np.int32)
    lab[lab < 0] = 0
    return lab if lab.any() else None


def keep_mask(bands, y0, n_rows, W):
    """Bool (n_rows, W): inside a track (+ TRACK_PAD) for rows y0..; whole rows where the scan is not trusted."""
    return T2.label_map(bands, y0, n_rows, W, pad=TRACK_PAD) != 0


def scan_flags(rgb):
    """Stage 1's scan kinds, decided once on the whole scan (as preprocessing.tiles)."""
    import preprocessing as pp
    return dict(aged=pp.DO_AGED and pp.is_aged(rgb), dithered=pp.is_dithered(rgb), bilevel=pp.is_bilevel(rgb),
                grey=pp.is_grey(rgb))


def cut_clean(rgb, bands, y0, y1, flags=None, margin=None, row0=0):
    """(images removed, removed mask, tracks cut and cleaned) for scan rows y0..y1, computed with stage 1's margin
    above and below (so strips join without seams). rgb holds scan rows row0.. (the whole scan by default)."""
    import preprocessing as pp
    m = pp.needed_margin() if margin is None else margin
    flags = scan_flags(rgb) if flags is None else flags
    H, W = row0 + rgb.shape[0], rgb.shape[1]
    a, b = max(row0, y0 - m), min(H, y1 + m)
    no_img, mask = remove_images(rgb[a - row0:b - row0])
    keep = keep_mask(bands, a, b - a, W)
    cut = np.where(keep[..., None], no_img, 255).astype(np.uint8)
    cleaned = pp.clean(cut, tracks=track_map(bands, a, b - a, W), **flags)
    cleaned[~keep] = 255                            # pure white outside the tracks, whatever cleaning did
    s = slice(y0 - a, y1 - a)
    return no_img[s], mask[s], cleaned[s]


def clean_scan(path, rgb=None, height=6000):
    """(cleaned scan, bands) for a scan file: tracks found, then cut and cleaned in strips of `height` rows."""
    rgb = T.load_rows(path) if rgb is None else rgb
    bands = T2.find_tracks(path)
    flags = scan_flags(rgb)
    out = np.empty_like(rgb)
    for y0 in range(0, len(rgb), height):
        y1 = min(len(rgb), y0 + height)
        out[y0:y1] = cut_clean(rgb, bands, y0, y1, flags)[2]
    return out, bands


def cut_scan(rgb, bands, height=6000):
    """Stage 2 alone (no stage 1 cleaning): images removed, everything outside the tracks (+ TRACK_PAD) pure white.
    Images are removed strip by strip with the same margin cut_clean uses, so the pixels kept match its input."""
    import preprocessing as pp
    m, H, W = pp.needed_margin(), rgb.shape[0], rgb.shape[1]
    out = np.empty_like(rgb)
    for y0 in range(0, H, height):
        y1 = min(H, y0 + height)
        a, b = max(0, y0 - m), min(H, y1 + m)
        no_img = remove_images(rgb[a:b])[0][y0 - a:y1 - a]
        keep = keep_mask(bands, y0, y1 - y0, W)
        out[y0:y1] = np.where(keep[..., None], no_img, 255)
    return out


def labels(tracks_json, H, W, y0=0, n_rows=None):
    """int16 (n_rows, W) for scan rows y0..: k inside track k, 0 outside, -1 where the row is kept whole. tracks_json
    is a path (<id>.tracks.json) or the bands themselves. No padding: TRACK_PAD px each side are kept in the cleaned
    scan too, for spikes."""
    bands = T.load(tracks_json) if isinstance(tracks_json, str) else tracks_json
    return T2.label_map(bands, y0, H - y0 if n_rows is None else n_rows, W)


def inside(lab, pad=0):
    """Bool: pixels in a track (or on a row kept whole), optionally widened by pad px each side."""
    m = lab != 0
    if pad:
        import cv2
        m = cv2.dilate(m.astype(np.uint8), np.ones((1, 2 * pad + 1), np.uint8)).astype(bool)
    return m
