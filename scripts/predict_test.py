"""Stage 6: predict a sample of the test set and write submission.csv.zip.

  python scripts/predict_test.py --n 100 --seed 0 --out outputs/submissions/test100

One well at a time, end to end: fetch the scan, clean it if it is bilevel, run the U-Net, decode with the stage 4
path finder, keep only the curves. The probability and direction maps never reach disk -- a full run would be 15 GB
of them -- so peak disk is one scan, and the finished rows are cached per well, so an interrupted run resumes.

The score is the MEAN over the test wells (tools/metric.py), and a well left "[]" is scored as 0 rather than
skipped. So a random sample of K wells is an unbiased estimate of the whole-test score, recovered as
(leaderboard * 1000 / K); on the 84 validation wells the per-well SD is 0.22, so K = 100 estimates it to +-0.022.
Sample randomly, never by any property of the well: a biased sample makes that arithmetic a lie.
"""
import argparse, json, os, sys, time

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, f"{ROOT}/src", f"{ROOT}/tools", f"{ROOT}/pipeline"):
    sys.path.insert(0, p)

SAMPLE = f"{ROOT}/tools/sample_submission.csv"
CKPT = f"{ROOT}/checkpoints/unet3_r18_v2.pt"
FOLDERS = ("test_images_01", "test_images_02")     # a test scan is in one of the two; which one is not known ahead
CLEAN_MODES = ("1",)                               # stage 1 helps bilevel scans only (+0.076); it hurts palette
TALL = 6000


def load_env(path=None):
    """Put KEY=value lines of a .env file into the environment, and return the names it set. The shell wins: a value
    already exported is left alone. Without this a token written to .env reaches nothing -- download.py reads
    $KAGGLE_API_TOKEN or ~/.kaggle/access_token, and no part of this repo loads .env. Names only are ever returned
    or printed: the values are secrets."""
    path = path or f"{ROOT}/.env"
    if not os.path.exists(path):
        return []
    set_here = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if k.startswith("export "):
            k = k[len("export "):].strip()
        v = v.strip().strip('"').strip("'")
        if v and not os.environ.get(k):
            os.environ[k] = v
            set_here.append(k)
    return set_here


def pick_ids(sample_path=SAMPLE, n=100, seed=0):
    """A reproducible random sample of n test ids. Random is the point: see the module docstring."""
    ids = pd.read_csv(sample_path, dtype={"id": str})["id"]
    return list(ids.sample(min(n, len(ids)), random_state=seed))


def shard_ids(ids, spec):
    """The K-th of N disjoint parts of ids ("K/N", K from 0), so machines can share one run: every N-th id from the
    K-th. Together the N shards cover ids exactly once."""
    try:
        k, n = (int(x) for x in spec.split("/"))
    except ValueError:
        raise ValueError(f"--shard wants K/N, e.g. 0/3: got {spec!r}") from None
    if not 0 <= k < n:
        raise ValueError(f"--shard {spec}: K must be 0 to N-1")
    return ids[k::n]


def row(curves):
    """One well's curves as the submission cell: whole numbers only, no spaces, null kept as the gap marker."""
    out = [[None if p is None else [int(p[0]), int(p[1])] for p in c] for c in curves]
    return json.dumps(out, separators=(",", ":"))


def write_zip(rows, sample_path=SAMPLE, out="submission.csv.zip"):
    """Every id of sample_submission.csv, in its order; a well not in `rows` is written "[]" (scored 0, not skipped).
    One csv named submission.csv inside the zip, which is what Kaggle accepts."""
    from rogii.io import write_submission
    ids = list(pd.read_csv(sample_path, dtype={"id": str})["id"])
    return write_submission(rows, ids, out)


def save_failures(out, rows, failed, name="failed.json"):
    """<out>/failed.json: id -> reason, for the wells not decoded. Rewritten each time, so a well that succeeds on a
    retry stops being listed. Printing alone lost the reasons of a 6-hour run to a terminal scrollback."""
    rec = {w: e for w, e in failed if w not in rows}
    path = f"{out}/{name}"
    if not rec:
        if os.path.exists(path):
            os.remove(path)
        return rec
    with open(f"{path}.tmp", "w") as fh:
        json.dump(rec, fh, indent=1, sort_keys=True)
    os.replace(f"{path}.tmp", path)
    return rec


def free_memory(dev):
    """Give the device's cached blocks back between wells. Torch keeps freed allocations for reuse, which is right
    for training and wrong here: each well is a different shape, and 24 of 100 wells failed transiently on a 9 GB
    machine where they succeed when run alone."""
    import gc
    import torch
    gc.collect()
    if dev == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()
    elif dev == "cuda":
        torch.cuda.empty_cache()


def ensure_scan(wid, dl=None):
    """(path, fetched) for the well's .tif. `fetched` says THIS run downloaded it, and so may delete it again: a
    scan that was already on disk belongs to the user, and deleting it would destroy data this run did not create.
    (None, False) if the id is in neither test folder. RAW is read at call time so a test can redirect it."""
    from rogii import paths
    for f in FOLDERS:
        path = f"{paths.RAW}/{f}/{wid}.tif"
        if os.path.exists(path):
            return path, False
    if dl is None:
        return None, False
    for f in FOLDERS:
        if dl.fetch(f"{f}/{wid}.tif", quiet=True):
            return f"{paths.RAW}/{f}/{wid}.tif", True
    return None, False


def decode_one(wid, path, net, dev, params, terms, rounds, select=None):
    """One well's curves. The network reads the cleaned scan, the decoder reads the RAW one: its colour check needs
    the ink as it was printed, and stage 1 rewrites the pixels. select: (booster, threshold, feature names) of a
    stage 5 model (rogii.select.train_ranker.load) to choose the curves; None keeps stage 4's MIN_TRACK rule."""
    from PIL import Image
    from pipeline.unet.predict import predict_maps
    from rogii import cut, tracks2
    from rogii.decode import candidates as cd
    import preprocessing as P

    Image.MAX_IMAGE_PIXELS = None
    mode = Image.open(path).mode
    rgb = P.load_rgb(path)
    if mode in CLEAN_MODES:
        net_input, bands = cut.clean_scan(path, rgb, height=TALL)
    else:
        net_input, bands = rgb, tracks2.find_tracks(path)
    p, direction, style = predict_maps(net, net_input, dev,
                                       extras=terms.alpha > 0 or terms.gamma_s > 0 or select is not None)
    del net_input
    if select is None:
        return cd.decode_well(p, rgb, None, direction, bands, mode, params, terms, rounds), mode
    from rogii.select.choose import select_well
    from rogii.select.features import well_features
    cands = cd.candidate_pool(p, rgb, None, direction, bands, mode, params, terms, rounds)
    feats = well_features(cands, p, rgb, style, direction, bands, mode)
    return select_well(cands, feats, *select), mode


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="test wells to decode; the rest are written []")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=f"{ROOT}/outputs/submissions/test100")
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--dev", default=None, help="cuda, mps or cpu (default: the best available)")
    ap.add_argument("--no-download", action="store_true", help="fail a well whose scan is not on disk")
    ap.add_argument("--keep-scans", action="store_true", help="do not delete a scan this run fetched")
    ap.add_argument("--select", default=None, help="stage 5 model (scripts/select_curves.py fit) to choose the "
                    "curves; default: stage 4's MIN_TRACK rule")
    ap.add_argument("--shard", default=None, help="K/N: decode only every N-th well from the K-th (K from 0), to "
                    "share a run between machines; writes no zip. Merge: copy every <out>/wells/ into one, then run "
                    "again without --shard")
    ap.add_argument("--ids", default=None, help="file with one test id per line: decode exactly these (one or more "
                    "units of the final run, scripts/final_run.py); writes no zip")
    a = ap.parse_args(argv)

    import torch
    from pipeline.unet.predict import load
    from rogii.decode.viterbi import Params
    from rogii.decode import candidates as cd

    dev = a.dev or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ids = pick_ids(SAMPLE, a.n, a.seed)
    tag = ""
    if a.shard:
        ids = shard_ids(ids, a.shard)
        tag = "_" + a.shard.replace("/", "of")
    if a.ids:
        want = [l.strip() for l in open(a.ids) if l.strip() and not l.startswith("#")]
        unknown = sorted(set(want) - set(pick_ids(SAMPLE, 10 ** 6, a.seed)))
        if unknown:
            raise SystemExit(f"--ids: {len(unknown)} ids are not test ids, e.g. {unknown[:3]}")
        ids, tag = want, "_" + os.path.splitext(os.path.basename(a.ids))[0]
    out = os.path.abspath(a.out); cache = f"{out}/wells"; os.makedirs(cache, exist_ok=True)
    with open(f"{out}/ids{tag}.txt", "w") as fh:
        fh.write("".join(f"{i}\n" for i in ids))

    rows, todo = {}, []
    for wid in ids:                                    # wells finished by an earlier, interrupted run
        f = f"{cache}/{wid}.json"
        try:
            rows[wid] = json.load(open(f))["curves"]
        except (OSError, ValueError, KeyError):
            todo.append(wid)
    print(f"{len(rows)} wells cached, {len(todo)} to do, device {dev}", flush=True)

    dl = None
    if todo and not a.no_download:
        got = load_env()                               # a token in .env reaches nothing unless it is loaded here
        if got:
            print(f".env supplied {', '.join(got)}", flush=True)
        sys.path.insert(0, f"{ROOT}/scripts")
        from download import Downloader, token
        dl = Downloader(token())

    net = load(a.ckpt, dev)[0] if todo else None
    params, terms, failed, t0 = Params(), cd.Terms(), [], time.time()
    select = None
    if a.select:
        from rogii.select.train_ranker import load as load_select
        select = load_select(a.select)
    for k, wid in enumerate(todo, 1):
        t = time.time()
        try:
            path, fetched = ensure_scan(wid, dl)
            if path is None:
                raise FileNotFoundError(f"{wid}.tif in neither {FOLDERS[0]} nor {FOLDERS[1]}")
            curves, mode = decode_one(wid, path, net, dev, params, terms, 3, select)
            cell = row(curves)
            with open(f"{cache}/{wid}.json.tmp", "w") as fh:
                json.dump({"curves": cell, "mode": mode, "secs": time.time() - t}, fh)
            os.replace(f"{cache}/{wid}.json.tmp", f"{cache}/{wid}.json")
            rows[wid] = cell
            if fetched and not a.keep_scans:
                os.remove(path)                        # peak disk is one scan, not 12.9 GB
            print(f"{k}/{len(todo)} {wid} {mode} {len(curves)} curves {time.time() - t:.0f} s", flush=True)
        except Exception as e:                         # one bad well must not lose the other 99
            failed.append((wid, f"{type(e).__name__}: {e}"))
            print(f"{k}/{len(todo)} {wid} FAILED {type(e).__name__}: {e}", flush=True)
        save_failures(out, rows, failed, f"failed{tag}.json")  # after every well: a run that dies keeps its reasons
        free_memory(dev)                               # torch caches device memory; 9 GB does not spare any

    done = len(rows)
    if a.shard or a.ids:                               # its zip would hold only part of the run: a trap to upload
        print(f"\n{'Shard ' + a.shard if a.shard else a.ids}: {done}/{len(ids)} wells in {cache}, {len(failed)} "
              f"failed. No zip: copy every machine's wells/ into one folder, then run again without --shard.",
              flush=True)
        return None
    if not done:
        # An all-empty submission scores 0.00 and still passes check_submission.py, so writing one is a trap: it
        # would spend one of five daily uploads to learn nothing. Refuse, and say what went wrong.
        print(f"\nNo well decoded; {len(failed)} failed in {time.time() - t0:.0f} s. No submission written: an "
              "all-empty file scores 0.00 and would spend one of five daily uploads.", flush=True)
        for w, e in failed[:3]:
            print(f"  {w}: {e}", flush=True)
        if all("FileNotFoundError" in e for _, e in failed):
            print("Every scan was missing, so none could be fetched. Check the Kaggle token "
                  "($KAGGLE_API_TOKEN or ~/.kaggle/access_token, not credentials.json) and that the "
                  "competition's rules are accepted; then run this again -- nothing is lost.", flush=True)
        return None
    zip_path = f"{out}/submission.csv.zip"
    write_zip(rows, SAMPLE, zip_path)
    print(f"\n{done}/{a.n} wells decoded in {time.time() - t0:.0f} s -> {zip_path} "
          f"({os.path.getsize(zip_path) / 1e6:.0f} MB)", flush=True)
    if failed:
        print(f"{len(failed)} failed (written as []): " + ", ".join(f"{w} ({e})" for w, e in failed), flush=True)
    print(f"Check it:  python scripts/check_submission.py {zip_path}")
    print(f"Estimate:  leaderboard * 1000 / {done} = the whole-test mean", flush=True)
    return zip_path


if __name__ == "__main__":
    main()
