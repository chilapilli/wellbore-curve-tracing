"""The final run's units (configs/final_run/units.csv): every test well exactly once, in units a laptop can finish."""
import importlib.util
import json
import os

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fr = _module("final_run", f"{ROOT}/scripts/final_run.py")
pt = _module("predict_test", f"{ROOT}/scripts/predict_test.py")
U = pd.read_csv(fr.UNITS, dtype={"id": str, "unit": str})


def test_every_test_well_exactly_once():
    ids = pd.read_csv(fr.SAMPLE, dtype={"id": str}).id
    assert U.id.is_unique and sorted(U.id) == sorted(ids)


def test_t100_is_the_sample_decoded_on_12_12():
    assert list(U[U.unit == "T100"].id) == pt.pick_ids(fr.SAMPLE, 100, 0)


def test_big_scans_are_only_in_big_units():
    rest = U[U.unit != "T100"]
    assert (rest.big == rest.unit.str.startswith("B")).all()
    assert (rest[rest.big].mpx > fr.BIG_MPX).all() and (rest[~rest.big].mpx <= fr.BIG_MPX).all()


def test_units_are_about_two_hours():
    h = U[U.unit != "T100"].groupby("unit").est_s.sum() / 3600
    full = h.drop([h[h.index.str.startswith(p)].index[-1] for p in ("U", "B")])   # the last of each kind is the rest
    assert full.between(1.7, 2.3).all(), full[~full.between(1.7, 2.3)]


def test_frozen_files_match_the_repo():
    fz = json.load(open(fr.FROZEN))
    assert set(fz["files"]) == set(fr.frozen_files())
    assert all(fr.sha(f"{ROOT}/{f}") == h for f, h in fz["files"].items())
