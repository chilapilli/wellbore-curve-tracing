import io

import numpy as np
import pytest
from PIL import Image

from viewer.tiles import TILE, Wells


def png(b):
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGBA"))


@pytest.fixture
def scan():
    return np.random.default_rng(0).integers(0, 256, (600, 300, 3), dtype=np.uint8)


@pytest.fixture
def bar_map():
    p = np.full((600, 300), 20, np.uint8)
    p[:, 100:105] = 200
    return p


@pytest.fixture
def wells(scan, bar_map, tmp_path, monkeypatch):
    monkeypatch.setenv("ROGII_VIEWER_DIR", str(tmp_path))
    return Wells(load_rgb=lambda s, w: scan, load_prob=lambda v, w: None if v == "nomaps" else bar_map)


def test_scan_tile_exact(wells, scan):
    t = png(wells.tile_png("b12", "x", "scan", 0, 0, 1))
    assert np.array_equal(t[..., :3], scan[256:512, 0:256])
    assert (t[..., 3] == 255).all()


def test_edge_tile_padded(wells, scan):
    t = png(wells.tile_png("b12", "x", "scan", 0, 1, 2))
    assert t.shape == (TILE, TILE, 4)
    assert np.array_equal(t[:600 - 512, :300 - 256, :3], scan[512:, 256:])
    assert (t[600 - 512:, :, 3] == 0).all() and (t[:, 300 - 256:, 3] == 0).all()


def test_zoomed_out(wells, scan):
    t = png(wells.tile_png("b12", "x", "scan", 3, 0, 0))
    assert t.shape == (TILE, TILE, 4)
    assert np.abs(t[0, 0, :3].astype(int) - scan[0:8, 0:8].reshape(-1, 3).mean(0)).max() <= 2


def test_out_of_range_transparent(wells):
    t = png(wells.tile_png("b12", "x", "scan", 0, 5, 5))
    assert (t[..., 3] == 0).all()


def test_mask_threshold(wells):
    t = png(wells.tile_png("b12", "x", "mask", 0, 0, 0, version="v", threshold=0.5))
    assert (t[:, 100:105, 3] == 255).all()
    assert (t[:, :100, 3] == 0).all() and (t[:, 105:300 - 44, 3] == 0).all()


def test_skeleton_thin(wells):
    t = png(wells.tile_png("b12", "x", "skeleton", 0, 0, 0, version="v", threshold=0.5))
    on = t[50:200, :, 3] == 255
    assert (on.sum(1) == 1).all() and (np.argmax(on, 1) == 102).all()


def test_no_maps_placeholder(wells):
    t = png(wells.tile_png("b12", "x", "prob", 0, 0, 0, version="nomaps"))
    assert t.shape == (TILE, TILE, 4)


def test_overview_narrow(wells, scan):
    o = png(wells.overview_png("b12", "x"))
    assert o.shape[1] <= 96 and o.shape[0] >= 600 // 4


def test_heat_opacity_grows_with_probability():
    # laid over a scan, unsure pixels must stay see-through and sure ones solid
    from viewer.tiles import HEAT
    a = HEAT[:, 3].astype(int)
    assert a[0] == 0 and a[255] == 255
    assert (np.diff(a) >= 0).all()
    assert a[32] < 128


def test_clean_tile_from_cleaned_scan(scan, bar_map):
    cleaned = 255 - scan
    w = Wells(load_rgb=lambda s, i: scan, load_prob=lambda v, i: bar_map, load_clean=lambda s, i: cleaned)
    t = png(w.tile_png("b12", "x", "clean", 0, 0, 1))
    assert (t[:256, :256, :3] == cleaned[256:512, :256]).all() and (t[:256, :256, 3] == 255).all()


def test_clean_tile_placeholder_when_not_cleaned(wells):
    t = png(wells.tile_png("b12", "x", "clean", 0, 0, 0))
    assert t.shape == (TILE, TILE, 4) and (t[..., 3] == 255).all() and t[..., :3].std() > 0


def test_pack_serves_same_tiles_and_follows_source(scan, bar_map, tmp_path, monkeypatch):
    import os
    import time
    from viewer import tiles as TT
    monkeypatch.setenv("ROGII_VIEWER_DIR", str(tmp_path))
    src = tmp_path / "scan.tif"
    src.write_bytes(b"x")
    calls = []

    def load(s, w):
        calls.append(w)
        return scan
    w = Wells(load_rgb=load, load_prob=lambda v, i: bar_map, source=lambda l, s, i: str(src) if l == "scan" else None)
    first = [w.tile_png("b12", "x", "scan", z, 0, 1) for z in (0, 3)]
    monkeypatch.setattr(TT, "IDLE_S", 0.05)
    for _ in range(200):                                  # the pack is written in the background; the thread then ends
        if os.path.exists(TT.pack_base("scan", "b12", "x") + ".idx.npz") and w.thread is None:
            break
        time.sleep(0.05)
    assert w.thread is None
    w2 = Wells(load_rgb=load, load_prob=lambda v, i: bar_map, source=lambda l, s, i: str(src) if l == "scan" else None)
    n = len(calls)
    assert [w2.tile_png("b12", "x", "scan", z, 0, 1) for z in (0, 3)] == first and len(calls) == n   # read, not decoded
    assert (png(w2.tile_png("b12", "x", "scan", 0, 9, 9))[..., 3] == 0).all()                         # past the edge
    src.write_bytes(b"changed")                           # a new source: the pack is out of date, decoded again
    w2.tile_png("b12", "x", "scan", 0, 0, 0)
    assert len(calls) == n + 1
    for _ in range(200):
        if w2.thread is None:
            break
        time.sleep(0.05)
