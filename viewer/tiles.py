"""Image tiles for the viewer, cut on demand. Zoom z means one tile pixel = 2**z scan pixels; a tile is TILE x TILE.

Layers: scan (block mean), clean (the cleaned scan, block mean), prob (block max, heat colours, transparent where 0), mask (block max >= threshold),
skeleton (skeleton of the mask, computed on the tile with a margin; at z > 2 the mask is shown instead).
Downscaled copies of each well are built once (a pyramid, each level half the last) and kept with the well in a
small LRU, so zoomed-out tiles cost no more than close-up ones.

Images (scan, clean) are also kept on disk as packs: every tile at every zoom, PNG-encoded, in one file per well
(outputs/viewer/cache/tiles/<layer>/<set>_<id>.tiles, with an .idx.npz of offsets). A tile is then one read of a few
kB, with nothing decoded: only what is on screen (and the ring the page prefetches) is read. A pack is built in the
background the first time a well is opened (that first view decodes the whole scan, as before), or ahead of time with
`python -m viewer tiles`; it is rebuilt when its source file changes.
"""
import io
import os
import queue
import threading
from collections import OrderedDict
from threading import Lock

import numpy as np
from PIL import Image, ImageDraw
from skimage.morphology import skeletonize

TILE = 256
MAX_Z = 8
SKELETON_MAX_Z = 2
MARGIN = 16
OVERVIEW_W = 96
MASK_RGB = (90, 220, 255)
SKEL_RGB = (255, 230, 80)
TMP = ".tmp"         # half-written packs, in a sub-folder of each layer's packs
IDLE_S = 2           # the pack writer thread ends after this long with nothing to do


def _heat_lut():
    """256 x 4 RGBA lookup: black-red-yellow-white heat. Opacity rises from 0 at probability 0 to solid at 0.5, so
    laid over a scan the unsure pixels stay see-through."""
    v = np.arange(256) / 255
    rgb = np.stack([np.clip(3 * v, 0, 1), np.clip(3 * v - 1, 0, 1), np.clip(3 * v - 2, 0, 1)], 1)
    alpha = np.clip(2 * v, 0, 1)[:, None]
    return (np.concatenate([rgb, alpha], 1) * 255).round().astype(np.uint8)


HEAT = _heat_lut()


def _halve(a, how):
    """Half-size copy of a (H, W) or (H, W, C) array: 2 x 2 mean or max, edges padded by repetition."""
    if how == "mean" and a.dtype == np.uint8 and a.ndim == 3 and a.shape[2] == 3:
        return np.asarray(Image.fromarray(a).reduce(2))                 # same box mean, in C
    h, w = a.shape[:2]
    if h % 2 or w % 2:
        pad = [(0, h % 2), (0, w % 2)] + [(0, 0)] * (a.ndim - 2)
        a = np.pad(a, pad, mode="edge")
    b = a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2, *a.shape[2:])
    if how == "max":
        return b.max(axis=(1, 3))
    return ((b.astype(np.uint16).sum(axis=(1, 3)) + 2) // 4).astype(np.uint8)


def _png(rgba):
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG", compress_level=1)
    return buf.getvalue()


def _blank():
    return np.zeros((TILE, TILE, 4), np.uint8)


def _placeholder(text):
    im = Image.new("RGBA", (TILE, TILE), (40, 40, 48, 255))
    ImageDraw.Draw(im).multiline_text((12, TILE // 2 - 12), text.replace(" for ", "\nfor "), fill=(200, 200, 210, 255))
    return _png(np.asarray(im))


class _LRU:
    def __init__(self, size):
        self.size, self.d, self.lock = size, OrderedDict(), Lock()

    def get(self, key, make):
        with self.lock:
            if key in self.d:
                self.d.move_to_end(key)
                return self.d[key]
        value = make()
        with self.lock:
            self.d[key] = value
            self.d.move_to_end(key)
            while len(self.d) > self.size:
                self.d.popitem(last=False)
        return value


class _Pyramid:
    """Level 0 = the array; level z = level z-1 halved; built on first use."""

    def __init__(self, a, how):
        self.levels, self.how, self.lock = [a], how, Lock()

    def level(self, z):
        with self.lock:
            while len(self.levels) <= z:
                self.levels.append(_halve(self.levels[-1], self.how))
            return self.levels[z]


def _image_tile(a, tx, ty):
    """PNG of tile (tx, ty) of a level of an RGB image: opaque where the image is, see-through past its edge. Whole
    tiles are RGB at compress level 6: 3-4 x smaller than RGBA at level 1, as fast to write."""
    part = a[ty * TILE:(ty + 1) * TILE, tx * TILE:(tx + 1) * TILE]
    h, w = part.shape[:2]
    buf = io.BytesIO()
    if h == w == TILE:
        Image.fromarray(np.ascontiguousarray(part)).save(buf, "PNG", compress_level=6)
    else:
        out = _blank()
        out[:h, :w, :3], out[:h, :w, 3] = part, 255
        Image.fromarray(out, "RGBA").save(buf, "PNG", compress_level=6)
    return buf.getvalue()


def pack_base(layer, set_, wid):
    from viewer.versions import viewer_dir
    return os.path.join(viewer_dir(), "cache", "tiles", layer, f"{set_}_{wid}")


def _stamp(path):
    st = os.stat(path)
    return np.array([st.st_size, st.st_mtime_ns], np.int64)


def write_pack(base, pyr, stamp):
    """Every tile of every zoom 0..MAX_Z of an image pyramid into <base>.tiles, offsets into <base>.idx.npz (written
    last, so a pack with an index is whole)."""
    tmp_dir = os.path.join(os.path.dirname(base), TMP)
    os.makedirs(tmp_dir, exist_ok=True)
    tmp = os.path.join(tmp_dir, f"{os.path.basename(base)}.{os.getpid()}.{threading.get_ident()}")
    idx = {}
    try:
        _write_tiles(tmp, pyr, idx)
        np.savez(tmp + ".idx.npz", stamp=stamp, **idx)
        os.replace(tmp + ".tiles", base + ".tiles")
        os.replace(tmp + ".idx.npz", base + ".idx.npz")
    finally:                                          # stopped part-way: leave no half-written file behind
        for ext in (".tiles", ".idx.npz"):
            if os.path.exists(tmp + ext):
                os.remove(tmp + ext)


def clear_tmp(age_s=3600):
    """Remove half-written packs left by a run that was killed (older than age_s, so a live writer is left alone)."""
    import time
    from viewer.versions import viewer_dir
    root = os.path.join(viewer_dir(), "cache", "tiles")
    for layer in ("scan", "clean"):
        d = os.path.join(root, layer)
        for f in os.listdir(d) if os.path.isdir(d) else []:          # older layout: temp files beside the packs
            if f.count(".") >= 3 and f.endswith((".tiles", ".npz")):
                p = os.path.join(d, f)
                if time.time() - os.path.getmtime(p) > age_s:
                    os.remove(p)
        d = os.path.join(d, TMP)
        for f in os.listdir(d) if os.path.isdir(d) else []:
            p = os.path.join(d, f)
            if time.time() - os.path.getmtime(p) > age_s:
                os.remove(p)


def _write_tiles(tmp, pyr, idx):
    pos = 0
    with open(tmp + ".tiles", "wb") as f:
        for z in range(MAX_Z + 1):
            a = pyr.level(z)
            ny, nx = -(-a.shape[0] // TILE), -(-a.shape[1] // TILE)
            o = np.zeros((ny, nx, 2), np.int64)
            for ty in range(ny):
                for tx in range(nx):
                    b = _image_tile(a, tx, ty)
                    f.write(b)
                    o[ty, tx] = pos, len(b)
                    pos += len(b)
            idx[f"z{z}"] = o


class _Packs:
    """Index of each pack looked at (checked against its source's size and mtime on every tile)."""

    def __init__(self):
        self.idx, self.lock = {}, Lock()

    def tile(self, base, stamp, z, tx, ty):
        """The tile's PNG bytes from a pack up to date with stamp; None if there is no such pack."""
        with self.lock:
            hit = self.idx.get(base)
        if hit is None or not np.array_equal(hit["stamp"], stamp):
            try:
                with np.load(base + ".idx.npz") as d:
                    hit = {k: d[k] for k in d.files}
            except (OSError, ValueError):
                return None
            if not np.array_equal(hit["stamp"], stamp):
                return None
            with self.lock:
                self.idx[base] = hit
        o = hit[f"z{z}"]
        if ty >= o.shape[0] or tx >= o.shape[1]:
            return _image_tile(np.zeros((0, 0, 3), np.uint8), 0, 0)      # past the edge: see-through
        off, n = o[ty, tx]
        with open(base + ".tiles", "rb") as f:
            f.seek(int(off))
            return f.read(int(n))


class Wells:
    """Decoded scans and maps of recently viewed wells, and the tiles cut from them.
    load_rgb(set_, wid) -> (H, W, 3) uint8; load_prob(version, wid) -> (H, W) uint8 or None;
    load_clean(set_, wid) -> (H, W, 3) uint8 or None (not cleaned yet); source(layer, set_, wid) -> the image's file,
    or None: images with a source are served from a pack once it is built (see the module docstring)."""

    def __init__(self, load_rgb, load_prob, load_clean=lambda s, w: None, size=3, source=lambda l, s, w: None):
        self.load_rgb, self.load_prob, self.load_clean, self.source = load_rgb, load_prob, load_clean, source
        self.scans, self.maps, self.cleans = _LRU(size), _LRU(size), _LRU(size)
        self.packs, self.todo, self.queued = _Packs(), queue.Queue(), set()
        self.qlock, self.thread = Lock(), None

    def _builder(self):
        """Background: write a pack from the pyramid already in memory (one at a time); ends when idle."""
        while True:
            try:
                key, pyr, stamp = self.todo.get(timeout=IDLE_S)
            except queue.Empty:
                with self.qlock:
                    if self.todo.empty():
                        self.thread = None
                        return
                continue
            try:
                write_pack(key, pyr, stamp)
            except OSError:
                pass
            finally:
                with self.qlock:
                    self.queued.discard(key)

    def _queue_pack(self, key, pyr, stamp):
        with self.qlock:
            if key in self.queued:
                return
            self.queued.add(key)
            self.todo.put((key, pyr, stamp))
            if self.thread is None:          # only while there is work: a live thread makes fork() unsafe
                self.thread = threading.Thread(target=self._builder, daemon=True)
                self.thread.start()

    def image_tile(self, layer, set_, wid, z, tx, ty):
        """A scan or clean tile: from the pack if it is built, else cut from the image in memory (and the pack
        queued). None for a clean tile of a well not cleaned yet."""
        src = self.source(layer, set_, wid)
        stamp = None
        if src is not None:
            try:
                stamp = _stamp(src)
            except OSError:
                src = None
        if stamp is not None:
            b = self.packs.tile(pack_base(layer, set_, wid), stamp, z, tx, ty)
            if b is not None:
                return b
        pyr = self._scan(set_, wid) if layer == "scan" else self._clean(set_, wid)
        if pyr is None:
            return None
        if stamp is not None:
            self._queue_pack(pack_base(layer, set_, wid), pyr, stamp)   # the path now: settings may change
        return _image_tile(pyr.level(z), tx, ty)

    def _scan(self, set_, wid):
        return self.scans.get((set_, wid), lambda: _Pyramid(self.load_rgb(set_, wid), "mean"))

    def _clean(self, set_, wid):
        def make():
            a = self.load_clean(set_, wid)
            return None if a is None else _Pyramid(a, "mean")
        return self.cleans.get((set_, wid), make)

    def _map(self, version, wid):
        def make():
            p = self.load_prob(version, wid)
            return None if p is None else _Pyramid(p, "max")
        return self.maps.get((version, wid), make)

    @staticmethod
    def _cut(a, tx, ty):
        """The TILE x TILE window (tx, ty) of a level array, and the size of its part inside the array."""
        y0, x0 = ty * TILE, tx * TILE
        part = a[y0:y0 + TILE, x0:x0 + TILE]
        return part, part.shape[0], part.shape[1]

    def tile_png(self, set_, wid, layer, z, tx, ty, version=None, threshold=0.15):
        if not (0 <= z <= MAX_Z and tx >= 0 and ty >= 0):
            raise ValueError("bad tile address")
        out = _blank()
        if layer in ("scan", "clean"):
            b = self.image_tile(layer, set_, wid, z, tx, ty)
            return _placeholder("not cleaned yet") if b is None else b
        if layer not in ("prob", "mask", "skeleton"):
            raise ValueError(f"unknown layer {layer}")
        pyr = self._map(version, wid)
        if pyr is None:
            return _placeholder("no maps for this version")
        cut = int(threshold * 255)
        if layer == "skeleton" and z <= SKELETON_MAX_Z:
            return _png(self._skeleton(pyr.level(0), z, tx, ty, cut))
        part, h, w = self._cut(pyr.level(z), tx, ty)
        if layer == "prob":
            out[:h, :w] = HEAT[part]
        else:
            on = part >= cut
            out[:h, :w][on] = (*MASK_RGB, 255)
        return _png(out)

    @staticmethod
    def _skeleton(p, z, tx, ty, cut):
        s = 2 ** z
        y0, x0 = ty * TILE * s, tx * TILE * s
        ya, xa = max(0, y0 - MARGIN), max(0, x0 - MARGIN)
        crop = p[ya:y0 + TILE * s + MARGIN, xa:x0 + TILE * s + MARGIN] >= cut
        sk = skeletonize(crop)[y0 - ya:y0 - ya + TILE * s, x0 - xa:x0 - xa + TILE * s]
        for _ in range(z):
            sk = _halve(sk, "max")
        out = _blank()
        h, w = sk.shape
        out[:h, :w][sk.astype(bool)] = (*SKEL_RGB, 255)
        return out

    def overview_png(self, set_, wid, cache_dir=None):
        """The whole scan, block-meaned to at most OVERVIEW_W px wide; cached on disk."""
        from viewer.versions import viewer_dir
        cache_dir = cache_dir or os.path.join(viewer_dir(), "cache", "overview")
        path = os.path.join(cache_dir, f"{set_}_{wid}.png")
        if os.path.exists(path):
            with open(path, "rb") as f:
                return f.read()
        return write_overview(self._scan(set_, wid), path)


def write_overview(pyr, path):
    """The overview PNG of a scan pyramid, written to path; its bytes."""
    z = 0
    while pyr.level(z).shape[1] > OVERVIEW_W:
        z += 1
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(pyr.level(z))).save(buf, "PNG")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(buf.getvalue())
    os.replace(tmp, path)
    return buf.getvalue()


def _load_rgb(set_, wid):
    from rogii.io import load_rgb
    from viewer.versions import image_file
    return load_rgb(image_file(set_, wid))


def _load_clean(set_, wid):
    from rogii.io import load_rgb
    from viewer.versions import cleaned_file
    path = cleaned_file(set_, wid)
    return None if path is None else load_rgb(path)


def _load_prob(version, wid):
    from viewer.versions import load_probs
    return load_probs(version, wid) if version else None


def _source(layer, set_, wid):
    from viewer.versions import cleaned_file, image_file
    try:
        return image_file(set_, wid) if layer == "scan" else cleaned_file(set_, wid)
    except FileNotFoundError:
        return None


def build_packs(set_, wid, layers=("scan", "clean")):
    """Write the packs of a well that are missing or out of date (and its overview); the layers written."""
    from viewer.versions import viewer_dir
    done = []
    for layer in layers:
        src = _source(layer, set_, wid)
        if src is None:
            continue
        stamp, base = _stamp(src), pack_base(layer, set_, wid)
        try:
            with np.load(base + ".idx.npz") as d:
                if np.array_equal(d["stamp"], stamp):
                    continue
        except (OSError, ValueError):
            pass
        from rogii.io import load_rgb
        pyr = _Pyramid(load_rgb(src), "mean")
        write_pack(base, pyr, stamp)
        if layer == "scan":
            ov = os.path.join(viewer_dir(), "cache", "overview", f"{set_}_{wid}.png")
            if not os.path.exists(ov):
                write_overview(pyr, ov)
        done.append(layer)
    return done


def pack_worker_init():
    """Pool workers ignore Ctrl+C: the parent stops them, so they never write to a pipe that has gone. When stopped
    (SIGTERM) they exit through write_pack's cleanup, so no half-written pack is left."""
    import signal
    import sys
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))


def pack_job(job):
    """(set, id, layers written, error or None) for python -m viewer tiles: one bad scan must not stop the rest."""
    set_, wid, layers = job
    try:
        return set_, wid, build_packs(set_, wid, layers), None
    except Exception as e:
        return set_, wid, [], repr(e)[:200]


WELLS = Wells(_load_rgb, _load_prob, _load_clean, source=_source)
