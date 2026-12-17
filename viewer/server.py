"""The viewer's local web server (127.0.0.1 only): the page, tiles, curves, error cards, scores, notes and jobs.
Modelled on the football possession viewer. Start it with `python -m viewer` (see viewer/__main__.py)."""
import errno
import http.server
import json
import os
import re
import subprocess
import sys
import threading
import webbrowser
from urllib.parse import parse_qs, urlparse

import pandas as pd

from rogii.paths import RAW, ROOT
from viewer import notes as N
from viewer import versions as V
from viewer.tiles import WELLS

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "page.html")
DEFAULT_PORT = 8766
TEST_BANNER = ("TEST WELLS: no gt (ground truth). There is no score and no error list here, only the model's "
               "output. Pick the error type yourself when you write a note.")
TEST_SCORE_TEXT = "not scored (no gt)"
CATEGORIES = [["missed", "Missed"], ["merged", "Merged / bundled"], ["split", "Split"],
              ["impure", "Impure (mixed with grid/text)"], ["weak", "Weak match"],
              ["duplicate", "Spurious: duplicate piece"], ["flat", "Spurious: flat"],
              ["vertical", "Spurious: vertical line"], ["other", "Spurious: other"]]
LAYERS = ("scan", "clean", "prob", "mask", "skeleton")
ALL_CARDS = 3000
MAX_BODY = 64 << 10
TILE_RE = re.compile(r"^/tile/(b12|test)/([0-9a-f]{8})/(scan|clean|prob|mask|skeleton)/(\d)/(\d+)_(\d+)\.png$")
OVERVIEW_RE = re.compile(r"^/overview/(b12|test)/([0-9a-f]{8})\.png$")
WELL_RE = re.compile(r"^[0-9a-f]{8}$")


class HttpError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status, self.message = status, message


# ---------------------------------------------------------------- data the handlers read

_gt_lock = threading.Lock()


def gt_of(wid):
    """(curves JSON, zone JSON) of a b12 well, from a per-well cache built once from train_curves_b12.csv."""
    path = os.path.join(V.viewer_dir(), "cache", "gt", f"{wid}.json")
    if not os.path.exists(path):
        with _gt_lock:
            if not os.path.exists(path):
                os.makedirs(os.path.dirname(path), exist_ok=True)
                for r in pd.read_csv(os.path.join(RAW, "train_curves_b12.csv"), dtype={"id": str}).itertuples():
                    with open(os.path.join(os.path.dirname(path), f"{r.id}.json"), "w") as f:
                        json.dump({"curves": r.curves, "zone": r.zone}, f)
    with open(path) as f:
        d = json.load(f)
    return d["curves"], d["zone"]


_table_cache = {}


def table(name, file):
    """A version's CSV (errors / windows / per_well), cached until the file changes."""
    path = os.path.join(V.vdir(name), file)
    if not os.path.exists(path):
        return None
    key, mt = (name, file), os.path.getmtime(path)
    hit = _table_cache.get(key)
    if hit and hit[0] == mt:
        return hit[1]
    df = pd.read_csv(path, dtype={"id": str})
    _table_cache[key] = (mt, df)
    return df


def card_id(r):
    return f"{r['id']}/{r['side']}:{int(r['curve'])}:{int(r['ya'])}"


def cards_of(name, wid=None):
    df = table(name, "errors.csv")
    if df is None:
        return []
    if wid is not None:
        df = df[df.id == wid]
    out = df.head(ALL_CARDS if wid is None else len(df)).to_dict("records")
    for r in out:
        r["card"] = card_id(r)
    return out


def compare(a, b):
    pa, pb = table(a, "per_well.csv"), table(b, "per_well.csv")
    if pa is None or pb is None:
        raise HttpError(404, "both versions must be scored")
    m = pa[["id", "score"]].merge(pb[["id", "score"]], on="id", suffixes=("_a", "_b"))
    per_well = [{"id": r.id, "a": r.score_a, "b": r.score_b, "delta": r.score_a - r.score_b} for r in m.itertuples()]
    shared = set(m.id)
    ea, eb = table(a, "errors.csv"), table(b, "errors.csv")
    ea, eb = ea[ea.id.isin(shared)], eb[eb.id.isin(shared)]
    status, fixed = {}, []
    gb = {(r.id, int(r.curve), int(r.ya)) for r in eb[eb.side == "gt"].itertuples()}
    ga = {(r.id, int(r.curve), int(r.ya)) for r in ea[ea.side == "gt"].itertuples()}
    for r in ea.to_dict("records"):
        if r["side"] == "gt":
            status[card_id(r)] = "same" if (r["id"], int(r["curve"]), int(r["ya"])) in gb else "new"
    for r in eb[eb.side == "gt"].to_dict("records"):
        if (r["id"], int(r["curve"]), int(r["ya"])) not in ga:
            fixed.append(dict(r, card=card_id(r)))
    pbx = {}
    for r in eb[eb.side == "pred"].to_dict("records"):
        pbx.setdefault((r["id"], int(r["ya"])), []).append(r)
    matched = set()
    for r in ea[ea.side == "pred"].to_dict("records"):
        hit = None
        for q in pbx.get((r["id"], int(r["ya"])), []):
            if q["x0"] <= r["x1"] and r["x0"] <= q["x1"] and q["y0"] <= r["y1"] and r["y0"] <= q["y1"]:
                hit = q
                break
        status[card_id(r)] = "same" if hit is not None else "new"
        if hit is not None:
            matched.add(card_id(hit))
    fixed += [dict(q, card=card_id(q)) for qs in pbx.values() for q in qs if card_id(q) not in matched]
    return {"shared": len(shared), "per_well": per_well, "cards": status, "fixed": fixed}


# ---------------------------------------------------------------- jobs

class Jobs:
    """Version-building jobs, one at a time, each `python -m viewer add …` in its own process."""

    def __init__(self):
        self.items, self.lock, self.wake = [], threading.Lock(), threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def add(self, name, argv):
        with self.lock:
            if any(j["name"] == name and j["state"] in ("queued", "running") for j in self.items):
                raise HttpError(409, f"a job for {name} is already queued")
            self.items.append({"name": name, "argv": argv, "state": "queued", "returncode": None})
        self.wake.set()

    def status(self):
        with self.lock:
            out = [dict(j) for j in self.items]
        for j in out:
            j["progress"] = V._read_json(os.path.join(V.viewer_dir(), "jobs", f"{j['name']}.json"))
        return out

    def _run(self):
        while True:
            self.wake.wait()
            with self.lock:
                job = next((j for j in self.items if j["state"] == "queued"), None)
                if job is None:
                    self.wake.clear()
                    continue
                job["state"] = "running"
            log = os.path.join(V.viewer_dir(), "jobs", f"{job['name']}.log")
            os.makedirs(os.path.dirname(log), exist_ok=True)
            with open(log, "w") as f:
                rc = subprocess.run([sys.executable, "-m", "viewer", "add", job["name"], *job["argv"]], cwd=ROOT,
                                    stdout=f, stderr=subprocess.STDOUT).returncode
            with self.lock:
                job["state"], job["returncode"] = ("done" if rc == 0 else "failed"), rc


def job_argv(body):
    """`python -m viewer add` arguments for a POST /api/versions body."""
    kind = body.get("kind")
    if kind == "weights":
        argv = ["--weights", str(body["weights"])]
    elif kind == "postprocess":
        argv = ["--from-version", str(body["base"])]
        sets = body.get("set") or {}
        if sets:
            argv += ["--set", *[f"{k}={v}" for k, v in sets.items()]]
    elif kind == "curves":
        argv = ["--curves", str(body["curves"])] + (["--probs", str(body["probs"])] if body.get("probs") else [])
    else:
        raise HttpError(400, "kind must be weights, postprocess or curves")
    if body.get("wells"):
        argv += ["--wells", str(body["wells"])]
    if str(body.get("note") or "").strip():
        argv += ["--note", str(body["note"]).strip()[:500]]
    return argv


# ---------------------------------------------------------------- HTTP

class Handler(http.server.BaseHTTPRequestHandler):
    jobs = None

    def _check_host(self):
        # Only answer requests addressed to this machine by name: a page on another domain that resolves to
        # 127.0.0.1 (DNS rebinding) sends its own name as Host, and would otherwise pass as same-origin.
        port = self.server.server_address[1]
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            raise HttpError(403, "forbidden host")

    def do_GET(self):
        try:
            self._check_host()
            self._get()
        except HttpError as e:
            self._json({"error": e.message}, e.status)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        try:
            self._check_host()
            self._post()
        except HttpError as e:
            self._json({"error": e.message}, e.status)

    def _get(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        route = u.path
        if route == "/":
            if not os.path.exists(PAGE):
                raise HttpError(404, "page.html missing")
            with open(PAGE, "rb") as f:
                return self._bytes(f.read(), "text/html; charset=utf-8")
        m = TILE_RE.match(route)
        if m:
            set_, wid, layer, z, tx, ty = m.groups()
            self._well(set_, wid)
            version = q.get("version") or None
            thr = float(V.meta(version).get("threshold", 0.15)) if version else 0.15
            return self._bytes(WELLS.tile_png(set_, wid, layer, int(z), int(tx), int(ty), version, thr), "image/png")
        m = OVERVIEW_RE.match(route)
        if m:
            self._well(*m.groups())
            return self._bytes(WELLS.overview_png(*m.groups()), "image/png")
        if route == "/api/meta":
            sets = V.well_sets()
            return self._json({
                "me": N.me(), "categories": CATEGORIES, "note_types": N.NOTE_TYPES, "test_banner": TEST_BANNER,
                "test_score_text": TEST_SCORE_TEXT, "test_mix": V.TEST_MIX,
                "sets": {s: [{"id": w, "mode": V.scan_mode(s, w)} for w in ids] for s, ids in sets.items()},
                "versions": V.list_versions()})
        if route == "/api/well":
            set_, wid = q.get("set"), q.get("id")
            self._well(set_, wid)
            from PIL import Image
            with Image.open(V.image_file(set_, wid)) as im:
                W, H = im.size
            out = {"id": wid, "set": set_, "W": W, "H": H, "mode": V.scan_mode(set_, wid),
                   "cleaned": V.cleaned_file(set_, wid) is not None,
                   "cleaned_raw": (V.cleaned_file(set_, wid) or "").endswith(".tif"), "tracks": V.track_lines(set_, wid, H)}
            if set_ == "b12":
                out["gt"], out["zone"] = gt_of(wid)
            return self._json(out)
        if route == "/api/curves":
            name, wid = self._version(q), q.get("id") or ""
            if not WELL_RE.match(wid) or not os.path.exists(V.curves_path(name, wid)):
                raise HttpError(404, "not predicted yet")
            return self._bytes(b'{"curves":' + V.load_curves(name, wid).encode() + b"}", "application/json")
        if route == "/api/errors":
            name, wid = self._version(q), q.get("id")
            if wid is None:
                return self._json({"cards": cards_of(name)})
            if wid in V.well_sets()["test"]:
                raise HttpError(400, "test wells have no gt")
            self._well("b12", wid)
            w = table(name, "windows.csv")
            wins = [] if w is None else w[w.id == wid].to_dict("records")
            return self._json({"cards": cards_of(name, wid), "windows": wins})
        if route == "/api/scores":
            name = self._version(q)
            pw = table(name, "per_well.csv")
            return self._json({"scores": V._read_json(os.path.join(V.vdir(name), "scores.json")),
                               "per_well": [] if pw is None else pw.to_dict("records")})
        if route == "/api/compare":
            return self._json(compare(self._version(q, "a"), self._version(q, "b")))
        if route == "/api/notes":
            return self._json({"notes": N.read_all(), "me": N.me(), "uncommitted": N.uncommitted(),
                               "unpushed": N.unpushed(), "file": N._rel(), "commit_command": N.commit_command()})
        if route == "/api/jobs":
            return self._json({"jobs": self.jobs.status() if self.jobs else []})
        raise HttpError(404, "not found")

    def _post(self):
        # Only this page may write: JSON only (another site can't send it without a preflight we never answer),
        # and from our own origin if the browser says where it comes from.
        origin = self.headers.get("Origin")
        if not (self.headers.get("Content-Type") or "").startswith("application/json") or \
                (origin and origin != f"http://{self.headers.get('Host')}"):
            raise HttpError(403, "forbidden")
        size = int(self.headers.get("Content-Length") or 0)
        if not 0 < size <= MAX_BODY:
            raise HttpError(413, "body too large or empty")
        try:
            body = json.loads(self.rfile.read(size))
        except ValueError:
            raise HttpError(400, "not JSON")
        route = urlparse(self.path).path
        if route == "/api/notes":
            try:
                return self._json({"note": N.save(body, V.well_sets())})
            except (ValueError, KeyError, TypeError) as e:
                raise HttpError(400, str(e)[:200])
        if route == "/api/notes/share":        # the notes bar's button: commit your notes file and push it
            ok, message = N.share()
            return self._json({"ok": ok, "message": message})
        if route == "/api/versions":
            name = str(body.get("name") or "")
            try:
                V.vdir(name)
                argv = job_argv(body)
            except (ValueError, KeyError) as e:
                raise HttpError(400, str(e)[:200])
            if not self.jobs:
                raise HttpError(503, "jobs are not running")
            self.jobs.add(name, argv)
            return self._json({"queued": name})
        raise HttpError(404, "not found")

    def _well(self, set_, wid):
        if set_ not in ("b12", "test") or wid not in V.well_sets()[set_]:
            raise HttpError(404, "unknown well")

    def _version(self, q, key="version"):
        name = q.get(key)
        try:
            d = V.vdir(name)
        except ValueError:
            raise HttpError(400, "bad version name")
        if not os.path.isdir(d):
            raise HttpError(404, f"no version {name}")
        return name

    def _json(self, obj, status=200):
        self._bytes(json.dumps(_clean(obj)).encode(), "application/json", status)

    def _bytes(self, body, ctype, status=200):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _clean(o):
    """Plain JSON: numpy scalars as Python numbers, NaN as null (browsers reject NaN)."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        o = o.item()
    if isinstance(o, float) and o != o:
        return None
    return o


def make_server(port=DEFAULT_PORT, jobs=None):
    Handler.jobs = jobs
    return http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(port=DEFAULT_PORT, open_browser=True):
    url = f"http://127.0.0.1:{port}/"
    try:
        server = make_server(port, Jobs())
    except OSError as e:
        if e.errno != errno.EADDRINUSE:
            raise
        print(f"port {port} is already in use, most likely by a viewer you already started: open {url} and reload "
              f"the tab. To run a second one: python -m viewer serve --port {port + 1}")
        if open_browser:
            webbrowser.open(url)
        return 0
    print(f"viewer running at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0
