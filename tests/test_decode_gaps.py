from rogii.decode.gaps import gap_costs, gap_stats


def test_one_gap():
    c = [[10, 0], [10, 100], None, [13, 150], [13, 200]]      # rows 0-100, gap 100->150 shifted 3 px, rows 150-200
    s = gap_stats([c])
    assert s["n_gaps"] == 1 and s["labelled_rows"] == 150
    assert s["len_median"] == 50 and s["shift_median"] == 3
    assert abs(s["gaps_per_row"] - 1 / 150) < 1e-9


def test_no_gaps_and_costs():
    s = gap_stats([[[0, 0], [0, 50]]])
    assert s["n_gaps"] == 0 and s["gaps_per_row"] == 0
    c = gap_costs({"gaps_per_row": 0.01, "len_mean": 50.0}, e_hid=1.0)
    assert abs(c["g_enter"] - 4.60517) < 1e-4 and abs(c["g_stay"] - (0.020203 + 1.0)) < 1e-4
