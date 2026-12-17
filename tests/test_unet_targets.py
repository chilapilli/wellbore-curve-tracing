import json

import numpy as np

from pipeline.unet import targets as T


def lab_of(curves, zone=((0, 0, 1000, 1000),)):
    return T.pack(json.dumps(curves), json.dumps([list(z) for z in zone]))


def test_vertical_line_mask_and_direction():
    lab = lab_of([[[20, 0], [20, 100]]])
    t = T.draw(lab, 0, 0, 64, 40)
    assert t.shape == (7, 64, 40)
    cols = np.flatnonzero(t[0, 30])
    assert list(cols) == [19, 20, 21]                  # 3 px wide, centred
    assert np.allclose(t[1][t[0] > 0], 1) and np.allclose(t[2][t[0] > 0], 0)   # vertical: (1, 0)
    assert t[3].sum() == t[0].sum() and t[4].sum() == 0  # solid when no styles given
    assert t[6].min() == 1                             # all inside the zone


def test_crop_offset_and_horizontal_direction():
    lab = lab_of([[[0, 50], [200, 50]]])
    t = T.draw(lab, 40, 100, 20, 30)                   # rows 40-59, cols 100-129
    assert list(np.flatnonzero(t[0][:, 5])) == [9, 10, 11]
    assert np.allclose(t[1][t[0] > 0], -1)             # horizontal: (-1, 0)


def test_diagonal_sin_sign_and_flips():
    lab = lab_of([[[0, 0], [100, 100]]])               # x grows with y: sin 2θ = +1
    t = T.draw(lab, 0, 0, 50, 50)
    on = t[0] > 0
    assert np.allclose(t[2][on], 1) and np.allclose(t[1][on], 0, atol=1e-6)
    f = T.flip_targets(t, lr=True, ud=False)
    assert np.allclose(f[2][f[0] > 0], -1)
    f2 = T.flip_targets(t, lr=True, ud=True)
    assert np.allclose(f2[2][f2[0] > 0], 1)


def test_no_line_across_null():
    lab = lab_of([[[20, 0], [20, 30], None, [20, 60], [20, 100]]])
    t = T.draw(lab, 0, 0, 100, 40)
    assert t[0, 45].sum() == 0 and t[0, 10].sum() > 0 and t[0, 80].sum() > 0


def test_overlap_averages_direction_and_keeps_both_styles():
    lab = lab_of([[[20, 0], [20, 100]], [[20, 0], [20, 100]]])
    t = T.draw(lab, 0, 0, 50, 40, styles=[T.SOLID, T.DASHED])
    on = t[0] > 0
    assert np.allclose(t[1][on], 1)
    assert (t[3][on] == 1).all() and (t[4][on] == 1).all()
    lab2 = lab_of([[[20, 0], [20, 100]], [[0, 25], [40, 25]]])   # vertical meets horizontal: vectors cancel
    t2 = T.draw(lab2, 0, 0, 50, 40)
    assert abs(t2[1, 25, 20]) < 1e-6


def test_weight_zone_and_near_line():
    lab = lab_of([[[30, 0], [30, 100]]], zone=((0, 0, 10, 100),))
    t = T.draw(lab, 0, 0, 50, 60)
    assert t[6, 10, 5] == 1                            # in the zone
    assert t[6, 10, 30] == 1 and t[6, 10, 34] == 1     # on / near the line, outside the zone
    assert t[6, 10, 50] == 0                           # far from both


def test_window_search_finds_long_segments():
    lab = lab_of([[[20, 0], [20, 10000]]])             # two vertices far outside the crop
    t = T.draw(lab, 5000, 0, 32, 40)
    assert t[0, :, 20].all()


def test_curve_styles():
    img = np.full((200, 60, 3), 255, np.uint8)
    img[:, 9:12] = 0                                   # solid line at x=10
    for y in range(0, 200, 20):
        img[y:y + 12, 29:32] = (255, 0, 0)             # red dashes at x=30: 12 on, 8 off
    for y in range(0, 200, 8):
        img[y:y + 3, 49:52] = (0, 0, 255)              # blue dots at x=50: 3 on, 5 off
    lab = lab_of([[[10, 0], [10, 199]], [[30, 0], [30, 199]], [[50, 0], [50, 199]]])
    styles, cover = T.curve_styles(lab, img)
    assert list(styles) == [T.SOLID, T.DASHED, T.DOTTED]
    assert cover[0] == 1.0 and cover[1] < 0.9 and cover[2] < 0.9


def test_styles_tolerate_sideways_offset_but_keep_gaps():
    img = np.full((200, 60, 3), 255, np.uint8)
    img[:, 12:13] = 0                                  # thin solid line 2 px right of its label at x=10
    for y in range(0, 200, 6):
        img[y:y + 2, 40:42] = 0                        # dots: 2 on, 4 off, label at x=41
    lab = lab_of([[[10, 0], [10, 199]], [[41, 0], [41, 199]]])
    styles, cover = T.curve_styles(lab, img)
    assert list(styles) == [T.SOLID, T.DOTTED]
    assert cover[0] == 1.0 and cover[1] < 0.5


def test_sample_curve_normals():
    (pts, nrm), = T.sample_curve([np.array([[0, 0], [0, 10]], np.float32)], normals=True)
    assert len(pts) == 11 and np.allclose(np.abs(nrm[:, 0]), 1) and np.allclose(nrm[:, 1], 0)


def test_gap_weight_between_close_curves_only():
    lab = lab_of([[[20, 0], [20, 100]], [[28, 0], [28, 100]], [[70, 0], [70, 100]]])   # 8 px apart, and one far
    t0 = T.draw(lab, 0, 0, 50, 100)
    t = T.draw(lab, 0, 0, 50, 100, gap=6, gap_w=5.0)
    assert np.array_equal(t[:6], t0[:6])                # only the weight changes
    assert (t[6, 25, 22:27] == 5).all()                # background between the close pair
    assert (t[6, 25, [19, 20, 21, 27, 28, 29]] == 1).all()   # the lines themselves keep weight 1
    assert (t[6, 25, 60:80] <= 1).all()                # around the lone curve: nothing to separate
    assert t[6, 25, 10] == 1                           # outside the pair, one band only


def test_cv_thickness_draws_the_width_asked():
    lab = lab_of([[[40, 0], [40, 100]]])
    pieces = T.curve_pieces(lab, 0, -30, 80)
    for wd in (1, 3, 5, 7, 9, 15, 21):
        assert len(np.flatnonzero(T.draw_lines(pieces, 0, 0, 50, 100, wd)[25])) == wd
