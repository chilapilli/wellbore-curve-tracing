"""clean_cache.py: only bilevel scans are cleaned; the others get tracks and a hard link to the raw scan."""
import importlib.util
import json
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("clean_cache", os.path.join(HERE, "..", "scripts", "clean_cache.py"))
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)

from rogii import paths, tracks2  # noqa: E402

BANDS = [{"y0": 0, "y1": 8, "tracks": [[1, 6]], "dividers": [], "trusted": True}]


def scans(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    Image.fromarray(np.full((8, 8), 3, np.uint8)).convert("P").save(raw / "pal.tif")
    Image.fromarray(np.full((8, 8), 255, np.uint8)).convert("1").save(raw / "bil.tif")
    monkeypatch.setattr(cc, "src_path", lambda wid, batch: str(raw / f"{wid}.tif"))
    monkeypatch.setattr(tracks2, "find_tracks", lambda path: BANDS)
    out = tmp_path / "out"
    (out / "train_images_b01").mkdir(parents=True)
    return raw, out


def job(wid, out, reuse=None, force=False):
    return (wid, "b01", str(out), force, None, True, False, None, {"1"}, reuse)


def test_palette_scan_links_raw(tmp_path, monkeypatch):
    raw, out = scans(tmp_path, monkeypatch)
    stale = out / "train_images_b01" / "pal.png"
    stale.write_bytes(b"cleaned before")                       # a cleaned scan from a clean-everything run
    cc.clean_one(job("pal", out))
    tif = out / "train_images_b01" / "pal.tif"
    assert os.stat(tif).st_ino == os.stat(raw / "pal.tif").st_ino    # a hard link: no extra disk
    assert not stale.exists()
    assert json.load(open(out / "train_images_b01" / "pal.tracks.json")) == BANDS
    assert paths.cleaned_path(str(out), "pal", "b01") == str(tif)
    assert cc.clean_one(job("pal", out)) == ("pal", 0.0)        # done: skipped next time


def test_reuse_links_cleaned_bilevel(tmp_path, monkeypatch):
    raw, out = scans(tmp_path, monkeypatch)
    old = tmp_path / "old" / "train_images_b01"
    old.mkdir(parents=True)
    (old / "bil.png").write_bytes(b"png")
    (old / "bil.tracks.json").write_text(json.dumps(BANDS))
    (old / "pal.tracks.json").write_text(json.dumps(BANDS))
    cc.clean_one(job("bil", out, reuse=str(tmp_path / "old")))
    cc.clean_one(job("pal", out, reuse=str(tmp_path / "old")))
    new = out / "train_images_b01"
    assert os.stat(new / "bil.png").st_ino == os.stat(old / "bil.png").st_ino
    assert os.stat(new / "pal.tracks.json").st_ino == os.stat(old / "pal.tracks.json").st_ino
    assert not (new / "bil.tif").exists()
    assert paths.cleaned_path(str(out), "bil", "b01") == str(new / "bil.png")


def test_relink_never_writes_into_raw(tmp_path, monkeypatch):
    raw, out = scans(tmp_path, monkeypatch)
    before = (raw / "pal.tif").read_bytes()
    cc.clean_one(job("pal", out))
    cc.clean_one(job("pal", out, force=True))                   # re-linked over the existing link
    assert (raw / "pal.tif").read_bytes() == before
