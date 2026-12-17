"""Download images (+ masks) of selected wells straight from the Kaggle API, in parallel, without fetching the whole
112 GB. Uses the token in $KAGGLE_API_TOKEN or ~/.kaggle/access_token (generate at kaggle.com/settings/api).

Examples
  python scripts/download.py --batch b12 --n 60            # 60 validation wells of b12 (same sample as the baseline)
  python scripts/download.py --batch b12 --n 60 --bp --curves --no-masks   # the 84 val wells + train_curves_b12.csv
  python scripts/download.py --batch b01                   # all of batch 1
  python scripts/download.py --test                        # all 1000 test images
Files land in data/raw/<folder>/<id>.{tif,png}; existing files are skipped.
(The kaggle CLI is not used: one process per file is slow and it reports every failure as "Authentication required".)
"""
import argparse
import os
import shutil
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from rogii.paths import COMP, RAW, TOOLS, val_ids  # noqa: E402

API = f"https://www.kaggle.com/api/v1/competitions/data/download/{COMP}/"
MAX_AUTH_FAILURES = 5
MAX_RATE_LIMITED = 30        # HTTP 429 retries per file (they do not count as attempts)


def token():
    t = os.environ.get("KAGGLE_API_TOKEN")
    if not t:
        path = os.path.expanduser("~/.kaggle/access_token")
        if not os.path.exists(path):
            sys.exit("No Kaggle token: set KAGGLE_API_TOKEN or save one to ~/.kaggle/access_token")
        t = open(path).read().strip()
    return t


def ssl_context():
    """A context that verifies Kaggle's certificate. Python's own trust store can be empty on macOS
    (ssl.get_default_verify_paths().cafile is None), and every https request then fails instantly with
    "certificate verify failed" -- before authentication, so it reads like a rejected token. certifi's bundle fixes
    it. Verification is never turned off: that would hide the problem by removing the protection."""
    ctx = ssl.create_default_context()
    if not ctx.get_ca_certs():
        try:
            import certifi
            ctx.load_verify_locations(certifi.where())
        except Exception:                            # no certifi: leave the default, and let the error say so
            pass
    return ctx


class Downloader:
    def __init__(self, tok):
        self.headers = {"Authorization": f"Bearer {tok}"}
        self.auth_failures = 0
        self.lock = threading.Lock()
        self.pause_until = 0.0       # shared back-off: on HTTP 429 every thread waits
        self.backoff = 15.0
        self.ssl = ssl_context()

    def fetch(self, remote, retries=3, quiet=False):
        """True if RAW/remote exists afterwards; False on 404 or repeated errors."""
        target = os.path.join(RAW, remote)
        if os.path.exists(target):
            return True
        if self.auth_failures >= MAX_AUTH_FAILURES:
            return False
        os.makedirs(os.path.dirname(target), exist_ok=True)
        url = API + urllib.parse.quote(remote, safe="")       # the "/" in the path must be escaped
        tmp = f"{target}.part{threading.get_ident()}"
        attempt = limited = 0
        err = "?"
        while attempt < retries:
            wait = self.pause_until - time.time()
            if wait > 0:
                time.sleep(wait)
            try:
                req = urllib.request.Request(url, headers=self.headers)
                with urllib.request.urlopen(req, timeout=120, context=self.ssl) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
                os.replace(tmp, target)                         # no half-written files under the real name
                with self.lock:
                    self.backoff = max(15.0, self.backoff * 0.9)
                return True
            except urllib.error.HTTPError as e:
                err = f"HTTP {e.code}"
                if e.code == 404:
                    break
                if e.code == 429 and limited < MAX_RATE_LIMITED:   # rate limited: back off, then retry
                    limited += 1
                    ra = e.headers.get("Retry-After") if e.headers else None
                    with self.lock:
                        delay = float(ra) if ra and ra.isdigit() else self.backoff
                        if delay > 600:                       # a quota, not a throttle: give up cleanly
                            print(f"Kaggle download quota reached: it asks to wait {delay / 3600:.1f} h. "
                                  "Stopping; re-run later (existing files are skipped).", flush=True)
                            os._exit(2)
                        self.backoff = min(300.0, self.backoff * 1.5)
                        if time.time() + delay > self.pause_until:
                            self.pause_until = time.time() + delay
                            print(f"rate limited: pausing {delay:.0f} s", flush=True)
                    continue
                if e.code in (401, 403):
                    with self.lock:
                        self.auth_failures += 1
                        if self.auth_failures == MAX_AUTH_FAILURES:
                            print(f"Stopping: {MAX_AUTH_FAILURES} authentication errors. Is the token valid? "
                                  "(kaggle.com/settings/api)", flush=True)
                    break
            except Exception as e:                              # network hiccup: retry
                err = repr(e)[:120]
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
            attempt += 1
        if not quiet:
            print("FAILED", remote, err, flush=True)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", help="b01..b12")
    ap.add_argument("--n", type=int, default=0, help="number of wells (0 = all); b12 uses the validation sample")
    ap.add_argument("--no-masks", action="store_true")
    ap.add_argument("--bp", action="store_true", help="with --batch b12: add the 24 wells of configs/val_b12_bilevel_palette.txt")
    ap.add_argument("--curves", action="store_true", help="also the batch's curve CSV (fetched first: b12's sample needs it)")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    jobs = []
    dl = Downloader(token())
    if a.curves and a.batch:
        print(f"train_curves_{a.batch}.csv:", "ok" if dl.fetch(f"train_curves_{a.batch}.csv") else "FAILED", flush=True)
    if a.test:
        ids = pd.read_csv(os.path.join(TOOLS, "sample_submission.csv"), dtype={"id": str})["id"]
        jobs = [(f"test_images_01/{i}.tif", f"test_images_02/{i}.tif") for i in ids]   # one of the two folders
    else:
        if not a.batch:
            ap.error("--batch or --test")
        b = a.batch
        if b == "b12" and a.n:
            ids = val_ids(a.n)
            if a.bp:
                bp = os.path.join(os.path.dirname(__file__), "..", "configs", "val_b12_bilevel_palette.txt")
                ids += [s.strip() for s in open(bp) if s.strip() and not s.startswith("#") and s.strip() not in ids]
        else:
            m = pd.read_csv(os.path.join(RAW, "train_manifest.csv"), dtype={"id": str})
            ids = sorted(m.loc[m.part == b, "id"])
            if a.n:
                ids = sorted(np.random.default_rng(0).permutation(ids)[:a.n])
        for i in ids:
            jobs.append((f"train_images_{b}/{i}.tif",))
            if not a.no_masks:
                jobs.append((f"train_masks_{b}/{i}.png",))

    def run(alts):
        for k, remote in enumerate(alts):
            # alternatives (test folders): a 404 on the first is expected, so do not report it
            last = k == len(alts) - 1
            if dl.fetch(remote, retries=3 if last else 1, quiet=not last):
                return True
        return False

    ok = 0
    with ThreadPoolExecutor(a.jobs) as ex:
        for n, r in enumerate(ex.map(run, jobs), 1):
            ok += r
            if n % 50 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} processed, {ok} ok", flush=True)
    print(f"done: {ok}/{len(jobs)} files present")
    sys.exit(0 if ok == len(jobs) else 1)


if __name__ == "__main__":
    main()
