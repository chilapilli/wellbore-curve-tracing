import numpy as np

from rogii.decode.starts import colour_group, find_starts

BLACK, RED = (20, 20, 20), (220, 30, 30)


def canvas(h=200, w=80):
    return np.zeros((h, w), np.uint8), np.full((h, w, 3), 255, np.uint8)


def ink(p, rgb, rows, cols, colour=BLACK):
    p[rows, cols] = 255
    rgb[rows, cols] = colour


def test_colour_groups():
    g = colour_group(np.array([[255, 255, 255], [20, 20, 20], [220, 30, 30], [30, 30, 220]], np.uint8))
    assert g[0] == 0 and g[1] == 1 and g[2] >= 2 and g[3] >= 2 and g[2] != g[3]


def test_two_separate_lines_give_two_starts():
    p, rgb = canvas()
    ink(p, rgb, slice(10, 190), slice(20, 23))
    ink(p, rgb, slice(30, 190), slice(60, 63))
    s = find_starts(p, rgb, None, None)
    assert [(a.y, a.x) for a in s] == [(10, 21), (30, 61)]


def test_one_blob_two_colours_gives_two_starts():
    p, rgb = canvas()
    ink(p, rgb, slice(10, 190), slice(20, 23))
    ink(p, rgb, slice(10, 190), slice(23, 26), RED)              # touching: one blob of ink
    s = find_starts(p, rgb, None, None)
    assert len(s) == 2 and {a.group for a in s} == {1, int(colour_group(np.array(RED, np.uint8)))}
    red = [a for a in s if a.group != 1][0]
    assert red.colour[0] > 150


def test_small_blob_gives_none():
    p, rgb = canvas()
    ink(p, rgb, slice(10, 30), slice(20, 22))                    # 40 px
    assert find_starts(p, rgb, None, None) == []


def test_covered_pixels_are_ignored():
    p, rgb = canvas()
    ink(p, rgb, slice(10, 190), slice(20, 23))
    ink(p, rgb, slice(30, 190), slice(60, 63))
    covered = np.zeros(p.shape, bool)
    covered[:, 15:30] = True
    s = find_starts(p, rgb, None, covered)
    assert [(a.y, a.x) for a in s] == [(30, 61)]


def test_style_splits_groups():
    p, rgb = canvas()
    ink(p, rgb, slice(10, 190), slice(20, 23))
    ink(p, rgb, slice(10, 190), slice(23, 26))
    style = np.zeros(p.shape + (3,), np.uint8)
    style[:, 20:23, 0] = 230                                     # solid
    style[:, 23:26, 1] = 230                                     # dashed
    s = find_starts(p, rgb, style, None)
    assert len(s) == 2 and s[0].style is not None
    assert {int(np.argmax(a.style)) for a in s} == {0, 1}


def test_joined_curves_get_a_start_in_each_band():
    p, rgb = canvas(h=300)
    ink(p, rgb, slice(10, 290), slice(20, 23))
    ink(p, rgb, slice(10, 290), slice(60, 63))
    ink(p, rgb, slice(10, 13), slice(20, 63))                    # a grid line joins them: one blob
    assert len(find_starts(p, rgb, None, None, band=0)) == 1
    s = find_starts(p, rgb, None, None, band=100)
    assert {a.x for a in s if a.y >= 100} == {21, 61}
