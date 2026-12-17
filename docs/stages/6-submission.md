# Stage 6: write the submission

[← Architecture](../ARCHITECTURE.md) · [All stages](README.md)

## Run it

**Status: done.** All 1,000 test wells were decoded in units of about 2 hours
on three machines with `scripts/final_run.py` (claims through git, then `merge` and `fill`): see
[FINAL_RUN.md](../FINAL_RUN.md). `predict_test.py --ids FILE` decodes exactly the wells listed (a unit).

Writing, predicting, checking and uploading all work. A first upload of a 100-well sample
scored 0.0701, so $\bar{s} = 0.701 \pm 0.022$ against a local val60 of 0.703. Log:
[docs/submission-log.md](../submission-log.md).

**Requirements.** See [Setup for every stage](README.md#setup-for-every-stage) for Python and the data folder.

**Data.** `tools/sample_submission.csv` (in the repo) lists the 1,000 test ids. To score a validation file:
`train_curves_b12.csv`.

**Commands.**

```bash
python scripts/predict_test.py --n 100 --seed 0 --out outputs/submissions/test100   # ~5 h, resumable
python scripts/check_submission.py outputs/submissions/test100/submission.csv.zip   # "OK: ready to upload"
python scripts/score.py outputs/baseline_b01_132w/submission_val.csv               # score a b12 validation file
python scripts/score.py my_val.csv.zip --batch b12 --per-well outputs/my_val_per_well.csv
```

**Sharing the run between machines** (all 1,000 wells is about 70 h on one machine): give each machine its own
`--shard K/N`, K from 0 to N-1, with the same `--n` and `--seed`. Each decodes every N-th well and writes no zip, so a
shard's partial file cannot be uploaded by mistake. Then copy every machine's `<out>/wells/*.json` into one folder
and run once more without `--shard`: with every well cached it decodes nothing and writes the whole zip.

```bash
python scripts/predict_test.py --n 1000 --out outputs/submissions/test1000 --shard 0/3   # machine A; 1/3, 2/3 on B, C
python scripts/predict_test.py --n 1000 --out outputs/submissions/test1000 --no-download  # after merging wells/
```

Failures go to `failed_KofN.json` per shard.

`predict_test.py` needs a Kaggle token in `$KAGGLE_API_TOKEN` or `~/.kaggle/access_token` (not
`credentials.json`, which is the `kaggle` CLI's own file). Upload `submission.csv.zip` on the competition's Submit
page: 5 uploads a day.

## Submitting a sample of the test set

A full run is 1,000 wells: 12.9 GB of scans, 15.5 GB of maps and about 50 hours. None of that is needed to learn
what the first submission is for, because of how the metric aggregates.

The score is the **mean of the per-well scores**, and a well written `[]` is scored as 0, not skipped
(`score_well` returns `None` only when the well holds no annotated curve). So decoding a random $K$ of the 1,000
and leaving the rest `[]` gives a leaderboard number that recovers the whole-test mean:

```math
\bar{s} = \text{LB} \times \frac{1000}{K}
```

The sample must be random, never chosen by any property of the well, or that arithmetic is a lie. With a per-well
SD of 0.22 (measured on the 84 b12 val wells):

| $K$ | scans fetched | run time | SE of $\bar{s}$ |
|---|---|---|---|
| 50 | 0.65 GB | ~2.5 h | $\pm 0.031$ |
| **100** | **1.3 GB** | **~5 h** | **$\pm 0.022$** |
| 200 | 2.6 GB | ~10 h | $\pm 0.016$ |
| 1000 | 12.9 GB | ~50 h | $\pm 0.007$ |

**Caveat.** If the public leaderboard scores only a subset of the 1,000, a random $K$ lands on its share, so the
estimate stays unbiased but is noisier than the table (public 30 % of test $\Rightarrow$ about $\pm 0.04$ at
$K = 100$).

`predict_test.py` keeps peak disk at one scan: the probability and direction maps stay in memory and the scan is
deleted after decoding **only if this run fetched it**. Finished wells are cached in `<out>/wells/<id>.json`, so an
interrupted run resumes. One well that fails is written `[]` and named at the end; it never loses the others.

**Run it sequentially.** Decoding is memory-hungry and this machine has 9 GB; running wells concurrently thrashed
swap badly enough once to turn a 32 s well into 8,397 s. Wells over ~300 Mpx (2 of the 100-well sample, max
351 Mpx) are the likeliest to fail.

Measured per stage on one 27 Mpx bilevel well: load 0.8 s, clean 15.7 s, predict 20.7 s, decode 40.5 s. Decode
dominates and scales with pixels (40.5 s at 27 Mpx, 108 s at 98 Mpx). Prediction is fastest in `bfloat16`
(20.7 s against 28.6 s in `float16`), which is `predict_maps`'s default.

## How it works

**Purpose.** Write the chosen curves in the exact format Kaggle accepts, and keep a record of every upload.

**Inputs → outputs.**

* Chosen polylines (float or int `[x, y]`, `null` at gaps).
* → `submission.csv.zip`, holding one `submission.csv`: `id,curves`, one row per test well, compact JSON, whole
  numbers.

**Method.**

* **Simplify each visible part** with `cv2.approxPolyDP(points, epsilon=1.0, closed=False)`: Douglas-Peucker, which
  drops points that lie within 1 px of the line between their neighbours. The baseline uses the same algorithm
  (`skimage.measure.approximate_polygon`, tolerance 1).
* **Round to whole numbers.** This moves a point by at most 0.71 px.
* **Put `null` between parts.** Drop parts with a single point; the metric ignores them anyway.
* **Write every id** of `tools/sample_submission.csv`, with `[]` for wells where nothing was found.
* **Validate** with `scripts/check_submission.py`, which uses the metric's own parser. Then log the upload.

**Key parameters.** $\varepsilon = 1$ px. The four limits a submission is rejected for, all enforced by
`metric._parse_curves` and so by `check_submission.py`: at most 300 curves per well, 5,000,000 points per well,
coordinates up to 1,000,000, and a single gap-separated part up to 2,000,000 px long. The decoder guards the last
three itself (`MAX_CURVES`, `MAX_POINTS`, `MAX_TRAVEL` in `src/rogii/decode/candidates.py`), measuring length as
Manhattan distance where the metric uses Euclidean -- an over-estimate, so the guard never lets a curve through
that the scorer would reject.

**How we test it.** `scripts/check_submission.py` must print `OK: ready to upload`. Then score the validation version
of the same file with `scripts/score.py`. Simplifying with $\varepsilon = 1$ should change the score by less than
0.001.

**Status: done.** Done: `rogii.io.dumps` and `write_submission` (zip, fills missing ids with `[]`),
`scripts/check_submission.py`, `scripts/score.py`, `scripts/predict_test.py` and
[docs/submission-log.md](../submission-log.md). A first upload gave $\bar{s} = 0.701 \pm 0.022$ from a 100-well
sample, against a local val60 of 0.703.

**To do.**

- [x] Upload the first sample submission and compare the recovered $\bar{s}$ with the local 0.703 / 0.749.
      **Done: LB 0.0701 on 100 of 1,000 wells, so $\bar{s} = 0.701 \pm 0.022$ against val60 0.703 --
      no discrepancy is detectable at this precision** (95 % CI 0.66-0.74). The interval cannot resolve the
      $+0.011$ kind of change we tune for: for that the local 84-well loop is the more precise instrument.
      See [submission-log.md](../submission-log.md).
- [x] Upload log [docs/submission-log.md](../submission-log.md).
- [ ] All 1,000 wells, for a real leaderboard position: about 62 h of decoding at the measured 250 s/well.
- [ ] A check that the score changes by less than 0.001 before and after simplifying.
