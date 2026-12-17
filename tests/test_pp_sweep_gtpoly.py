import json

from scripts.pp_sweep import gt_poly_mask


def test_draws_each_piece_not_across_nulls():
    m = gt_poly_mask(json.dumps([[[10, 0], [10, 40], None, [10, 60], [10, 99]]]), 100, 30)
    assert m.dtype == bool and m[20, 9:12].all() and m[80, 10]
    assert not m[50, 10]                                        # the null gap stays empty
