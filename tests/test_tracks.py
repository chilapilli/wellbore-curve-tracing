"""Stage 2 (rogii.tracks) on a synthetic log: two ruled tracks with a depth column between them, a divider in the
second track where a fine grid meets a coarse one, and a curve. Positions must come back within 2 px."""
import numpy as np
import pytest
from PIL import Image

from rogii import tracks as T

GREY, BLACK = 128, 0


def synthetic_log(h=1600, w=900, skew=0.0):
    img = np.full((h, w, 3), 245, np.uint8)               # off-white paper
    ys = np.arange(h)

    def vline(x, colour, width=1):
        for y in ys:                                      # skew: px of drift per row
            xx = int(round(x + skew * y))
            img[y, xx:xx + width] = colour

    def hlines(x0, x1, every):
        for y in range(0, h, every):
            img[y, x0:x1] = GREY

    # track A: 50..350, grid every 25 px
    hlines(50, 351, 20)
    for x in range(75, 350, 25):
        vline(x, GREY)
    vline(50, BLACK, 2)
    vline(349, BLACK, 2)
    # track B: 420..850; fine grid (15 px) up to the divider at 600, coarse (50 px) after
    hlines(420, 851, 20)
    for x in range(435, 600, 15):
        vline(x, GREY)
    for x in range(650, 850, 50):
        vline(x, GREY)
    vline(600, BLACK, 3)
    vline(420, BLACK, 2)
    vline(849, BLACK, 2)
    # a wiggly curve in track A, and depth numbers (short blobs) in the gap
    xs = (200 + 60 * np.sin(ys / 40)).astype(int)
    for y, x in zip(ys, xs):
        img[y, x - 1:x + 2] = (0, 0, 200)
    for y in range(100, h, 400):
        img[y:y + 12, 370:400] = BLACK
    return img


def run(img):
    return T.merge_blocks(T.block_layouts(img if isinstance(img, Image.Image) else Image.fromarray(img)))


def test_tracks_and_divider():
    bands = run(synthetic_log())
    assert len(bands) == 1 and bands[0]["y0"] == 0 and bands[0]["y1"] == 1600
    tracks = bands[0]["tracks"]
    assert len(tracks) == 2
    for (xl, xr), (el, er) in zip(tracks, [(50.5, 349.5), (420.5, 849.5)]):
        assert abs(xl - el) <= 2 and abs(xr - er) <= 2
    divs = [d for d in bands[0]["dividers"] if T.strong(d)]
    assert len(divs) == 1 and abs(divs[0][0] - 601) <= 2
    assert divs[0][3] >= 2                                  # 15 px grid on one side, 50 px on the other


def test_every_row_in_one_band():
    bands = run(synthetic_log(h=2100))
    assert bands[0]["y0"] == 0 and bands[-1]["y1"] == 2100
    assert all(a["y1"] == b["y0"] for a, b in zip(bands, bands[1:]))
    assert T.track_at(bands, 2099) is bands[-1]


@pytest.mark.parametrize("skew", [0.004])                  # 6 px of drift over the strip
def test_skewed_scan(skew):
    bands = run(synthetic_log(skew=skew))
    for b in bands:
        mid = (b["y0"] + b["y1"]) / 2
        assert len(b["tracks"]) == 2
        assert abs(b["tracks"][0][0] - (50.5 + skew * mid)) <= 3


def test_bilevel_dotted_grid():
    """Bilevel scans print grey grid lines as dots: bridged up to V_GAP rows."""
    img = synthetic_log()
    grey = (img[..., 0] == GREY)
    dots = grey & ((np.arange(img.shape[0])[:, None] % 6) < 3)  # 3 on, 3 off
    img[grey & ~dots] = 245
    bilevel = Image.fromarray(np.where(img.min(axis=2) < 200, 0, 255).astype(np.uint8)).convert("1")
    bands = run(bilevel)
    assert [len(b["tracks"]) for b in bands] == [2]
