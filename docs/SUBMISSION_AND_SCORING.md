# Submissions: format, checking, and scoring

How a submission is written, how to check it before uploading, and how to score a model locally. The scorer is the
organisers' own [tools/metric.py](../tools/metric.py) (Curve-PQ), so local scores follow the leaderboard's rules.
For the label format itself, see [DATA_FORMAT.md](DATA_FORMAT.md).

## Two ways a model gets scored

**The test set: only Kaggle can score it.** The 1,000 test images have no labels for us. Upload a submission and
Kaggle scores it with the same `metric.py` against its hidden labels:

* the **public** leaderboard uses 30 % of the test wells, and you see that score at once;
* the **private** leaderboard uses the other 70 %. It decides the final ranking and is shown only at the end.
* 5 uploads a day: enough to confirm a model, not to tune one.

**b12: our stand-in test set, scored locally.** Batch 12 is never used for training, so it behaves like unseen data,
but it has labels. Run the same pipeline on it and score with the same metric, as often as you like
([below](#scoring-locally-validation)). The organisers recommend this split in `tools/AGENTS.md`, and their baseline
scores the same 60 b12 wells, so our numbers are directly comparable with theirs.

```text
train on b01–b11 ──► try changes, score each on b12 (local, free)
                          │
                          ▼ keep what improves b12
                 run on test images ──► upload ──► Kaggle score (public now, private at the end)
```

If b12 scores go up but the leaderboard does not, b12 is not representative enough. One known difference: about
38 % of test images are black-and-white or palette scans, against about 12 % in b01 and b12.

## Format

One row per test well, columns `id,curves`. `curves` is the same JSON as in the training labels: a list of curves,
each a list of `[x, y]` points, with `null` for a gap. **There is no zone column**: the scorer has its own hidden zone
and ignores anything outside it.

```text
id,curves
003bf3a0,"[[[293,252],[307,255],null,[310,253]],[[120,300],[121,420]]]"
006edb3a,[]
```

Rules:

* **Every id of `sample_submission.csv`, exactly once.** Unknown or duplicate ids are rejected. A missing well scores 0.
  A well with nothing found is written as `[]`, not left out.
* **Whole numbers** for coordinates, and compact JSON: `json.dumps(curves, separators=(",", ":"))`.
* **At most 300 curves per well**, 5,000,000 points per well, coordinates up to 1,000,000, one curve up to 2,000,000 px
  long. Every curve needs at least two points.
* **One row per well.** Rows can be a few MB.
* **Upload a zip**: `submission.csv.zip` holding one `submission.csv`. The plain CSV is hundreds of MB.

Upload (5 submissions per day):

```bash
kaggle competitions submit -c rogii-2-wellbore-curve-tracing -f submission.csv.zip -m "message"
```

> There is no script yet that runs the model on the test images and writes the zip. The pieces exist in
> `src/rogii/`: `infer.predict` (image → probability map), `postprocess.curves_from_mask` (map → curves) and
> `io.write_submission` (writes the zip, filling any missing id with `[]`).

## Checking a submission before uploading

The test labels are hidden, so a test submission cannot be scored locally. But its format can be checked with the
metric's own parser, which raises the same errors Kaggle would:

```bash
python scripts/check_submission.py submission.csv.zip     # or a plain submission.csv
```

It checks that every id of `sample_submission.csv` appears exactly once, that every well parses (at most 300 curves,
at least two points per curve, size limits), and that all coordinates are whole numbers. It prints `OK: ready to
upload`, or `FAIL` with the list of problems and exit status 1:

```text
1000 wells, 1 curves, 2 points, 998 wells empty
FAIL: 4 problem(s)
  - 1 duplicate ids, e.g. ['010427c0']
  - 1 missing ids (they would score 0), e.g. ['00da89e8']
  - well 003bf3a0: non-integer coordinates (use whole numbers)
  - well 006edb3a: curve 0 needs at least two points
```

## Scoring locally (validation)

Score a model on training wells it has not seen: **b12**, which is kept out of training (see
[above](#two-ways-a-model-gets-scored)). The default sample is the same 60 wells the organisers' baseline used.

```bash
python scripts/validate.py --weights checkpoints/baseline_b01_132w.pt --n 60
python scripts/validate.py --probs outputs/probs_baseline_b01_132w --n 60 --threshold 0.2   # re-tune post-processing only
```

The weights file is not in git: see [GETTING_DATA.md](GETTING_DATA.md#getting-the-trained-model).

It runs in three steps:

1. **Network → probability maps**, one per well, cached as `outputs/probs_<model>/<id>.npy`. Wells already cached are
   skipped, so post-processing can be re-run without the network.
2. **Probability maps → curves** with `rogii.postprocess.curves_from_mask`.
3. **Curves → score** with `metric.score_per_well`.

Results go to `outputs/<model>/`:

| File | Contents |
|---|---|
| `score.json` | The overall validation score, number of wells scored, threshold, weights. |
| `per_well.csv` | One row per well: `score`, `pairs`, `missed`, `spurious` (averaged over the well's windows), `n_pred` (curves predicted). |
| `submission_val.csv` | The predicted curves, in submission format. |

To score any submission file on training wells (for example one written by an experiment), without rerunning the
model:

```bash
python scripts/score.py outputs/baseline_b01_132w/submission_val.csv                    # against b12 → 0.4076
python scripts/score.py my_val.csv.zip --batch b12 --per-well outputs/my_val_per_well.csv  # also save per-well results
```

Only the wells in the file are scored, so a 60-well validation file is scored on those 60 wells.

On Linux x86_64 the metric uses a compiled kernel; on a Mac it falls back to pure Python (same numbers, slower: about
8 s for 60 wells).

## How the score works

The score is **Curve-PQ**: "panoptic quality" for curves. It asks two questions at once: *did you find each labelled
curve as one curve?* and *does it follow the line?*

### The steps, for one well

```text
 labelled curves (hidden)        your predicted curves
          │                               │
          └──────────────┬────────────────┘
                         ▼
 1. Resample every curve at 1 px; keep only what is inside the zone (pieces < 50 px dropped)
                         ▼
 2. Cut the well into windows of 1,600 rows; score each window separately (steps 3–5)
                         ▼
 3. For every predicted × labelled pair:
        precision = share of the prediction within 4 px of the label
        recall    = share of the label within 4 px of the prediction
        F         = harmonic mean of the two  (1 = perfect, 0 = nowhere near)
                         ▼
 4. Pair them one to one, maximising total F (Hungarian algorithm). A pair counts only if F ≥ 0.5.
        pairs    = counted pairs
        missed   = labelled curves left without a pair
        spurious = predicted curves inside the zone left without a pair
                         ▼
 5. Window score  S = sum of F over pairs / (pairs + 0.5 × missed + 0.5 × spurious)
                         ▼
 6. Well score  = mean over windows that contain a labelled curve
    Final score = mean over wells
```

### What is a pair?

A **pair** is one predicted curve matched with one labelled curve: the metric treats them as the same curve. In each
window, every label can pair with **at most one** prediction and every prediction with **at most one** label, and a
match counts only if $F \ge 0.5$. Leftovers are **missed** (labels with no pair) or **spurious** (predictions with no
pair).

Example: labels A and B; prediction 1 follows A ($F = 0.9$), prediction 2 follows B ($F = 0.8$), prediction 3 is a
second copy of A. Predictions 1 and 2 pair with A and B. A is taken, so prediction 3 is spurious, however accurate:

```math
S = \frac{0.9 + 0.8}{2 + 0 + \tfrac{1}{2}} = 0.68
```

### Why F is defined this way

F answers: *does this one prediction trace this one labelled curve?* Each part of it closes a loophole.

* **Precision alone is not enough.** Trace only the easy 100 px of a curve, perfectly, and precision is 1. Precision
  rewards short, safe fragments.
* **Recall alone is not enough.** Draw one long line that zigzags over everything, and recall is 1. Recall rewards
  covering everything.
* **So F needs both, via the harmonic mean** of precision $P$ and recall $R$:

```math
F = \frac{2PR}{P + R}
```

  It is high only when both are high: $P = 1.0$ and $R = 0.1$ give $F \approx 0.18$ (a plain average would give 0.55).
  One good number cannot hide a bad one. This is the usual F1 score of classification, applied to the points of a
  curve.
* **Within 4 px, not exact pixels.** Tracing a scanned line is never pixel-exact, and the annotators themselves are
  within 4 px in 95 % of cases. A prediction as good as a person gets full marks; one further away is treated as a
  different line.
* **Measured along the length (resampled at 1 px).** A long stretch counts more than a short one, and how many vertices
  a polyline has makes no difference.

Example: a prediction 1,000 px long, 800 px of it within 4 px of the label → precision 0.80. The label is 1,200 px
long, 750 px of it within 4 px of the prediction → recall 0.625.

```math
F = \frac{2 \times 0.80 \times 0.625}{0.80 + 0.625} \approx 0.70
```

### Why S is defined this way

S answers: *over the whole window, how many curves did you find, each as one curve, and how well?* It splits into two
factors:

```math
S = \frac{\sum F}{\text{pairs} + \tfrac{1}{2}\,\text{missed} + \tfrac{1}{2}\,\text{spurious}}
  = \underbrace{\frac{\sum F}{\text{pairs}}}_{\text{how well you traced the ones you found}}
  \times
  \underbrace{\frac{\text{pairs}}{\text{pairs} + \tfrac{1}{2}\,\text{missed} + \tfrac{1}{2}\,\text{spurious}}}_{\text{how many curves you got right}}
```

* **The first factor (average F)** rewards accurate traces.
* **The second factor** is the F1 score again, but counting whole curves instead of points: pairs are hits, missed
  curves are misses, spurious curves are false alarms. Each miss and each false alarm weighs ½, so they cost the same:
  neither "trace everything" nor "trace only the safe curves" is free.
* A wrong curve (no pair) costs twice: the label is **missed** and the prediction is **spurious**. $\tfrac{1}{2} + \tfrac{1}{2}$
  adds a whole 1 to the denominator, the same weight as a pair, but with nothing added on top.

**Why one-to-one pairing?** Without it, a curve cut into 10 pieces would have 10 predictions each "matching" the same
label. Pairing one to one means only one piece can pair. The other 9 are spurious. That is what makes fragmenting and
duplicating expensive.

**Why F ≥ 0.5 to count?** A pair must cover most of the curve, and most of the prediction must lie on it. This stops a
small fragment from claiming a curve, and makes a prediction that runs along two curves pair with only one of them.

**Why the Hungarian algorithm?** It finds the one-to-one pairing with the **largest total F**, so you are never
punished because a good prediction was "used up" on the wrong label. Example with 2 labels and 3 predictions:

| F | G1 | G2 |
|---|---|---|
| **P1** | 0.9 | 0.6 |
| **P2** | 0.8 | 0 |
| **P3** | 0 | 0 (was 0.3, below 0.5) |

* Taking the best pair first: P1–G1 (0.9). G2 is left with nothing above 0.5, so it is missed; P2 and P3 are
  spurious. $S = \frac{0.9}{1 + 0.5 + 1} = 0.36$.
* Hungarian, the best total: P1–G2 (0.6) + P2–G1 (0.8) = 1.4; only P3 is spurious. $S = \frac{1.4}{2 + 0.5} = 0.56$.
  (This is what `tools/metric.py` returns for this table.)

### What wins and loses score

Each panel below is one window with made-up curves, scored with the real `tools/metric.py`. Grey = labelled curve,
coloured = predicted curves (one colour per curve), beige = zone.

![Curve-PQ on synthetic examples](img/metric_examples.png)

| Case | What happens | S |
|---|---|---|
| Good: within 4 px | 1 pair, $F = 1$ → $\frac{1}{1}$ | **1.00** |
| Too far: 6 px off | $F = 0$, no pair → 1 missed + 1 spurious → $\frac{0}{0.5 + 0.5}$ | **0.00** |
| Broken into 2 pieces | the best piece covers half the label ($F \approx 0.66$), the other piece is spurious → $\frac{0.66}{1 + 0.5}$ | **0.44** |
| Same pieces, joined with `null` | one curve → it pairs with the whole label; only the gap's rows are missed | **0.99** |
| Two curves merged | the prediction covers both labels: pairs with one ($F \approx 0.66$), the other is missed → $\frac{0.66}{1 + 0.5}$ | **0.43** |
| Extra curve in the zone | 1 perfect pair + 1 spurious → $\frac{1}{1 + 0.5}$ | **0.67** |
| Extra curve outside the zone | clipped away before scoring | **1.00** |
| Missed curve | 1 perfect pair + 1 missed → $\frac{1}{1 + 0.5}$ | **0.67** |
| Only part of the curve | $R = 0.62$, $P = 1$ → $F = \frac{2 \times 0.62}{1.62} \approx 0.77$ | **0.77** |

Remake the picture with `python scripts/metric_examples.py`.

### The other design choices

* **Only the zone.** Annotators traced only some tracks. Outside the zone nobody knows the truth, so nothing there is
  scored, in either direction.
* **1,600-row windows.** Wells range from about 9,000 to over 200,000 rows. Windows stop one long well or one long
  curve from dominating, and judge tracing locally: a curve broken *between* two windows is not punished, one broken
  *inside* a window is. 1,600 is the 5th percentile of how far a labelled curve runs, so nearly every curve spans at
  least one whole window.

### How we lose score

In order of how much it costs, judging from the examples:

1. **Offsets above 4 px.** A trace 5–6 px off scores like no trace and adds a spurious curve. Causes: drawing the edge
   of a thick line instead of its centre, or rounding and down-scaling errors.
2. **Fragmentation.** One curve split into pieces inside a window: ~0.44 instead of 1. Causes: thresholding, faint ink,
   dashed lines, crossings. **Fix: link pieces, and join them with `null` rather than writing separate curves.**
3. **Merging.** One prediction running along two curves, for example switching lines where they cross or touch: the
   second curve is missed. Causes: the skeleton joins at crossings, and the linker picks the wrong continuation.
4. **Spurious curves in the zone:** grid lines, text, fills, or real curves the annotators chose not to trace. Each
   costs as much as a missed curve.
5. **Missed curves:** faint, thin, or unusually coloured lines the model does not find.
6. **Partial coverage:** a curve found over only part of the window loses in proportion (62 % covered → 0.77).

Our baseline, as means per window: 1.80 pairs, 2.46 missed, 2.87 spurious. With that many unpaired curves the
denominator is about $1.80 + \tfrac{1}{2}(2.46) + \tfrac{1}{2}(2.87) \approx 4.5$, so even perfect pairs could only reach about 0.4. The losses are in
**missed and spurious curves (fragments, merges, extras)**, not in pixel accuracy.

## Results so far

| Model | Trained on | Validation (60 wells of b12) | pairs | missed | spurious |
|---|---|---|---|---|---|
| Baseline U-Net (`baseline_b01_132w`) | 132 wells of b01, 14 epochs, Apple MPS (~2.6 h) | **0.408** | 1.80 | 2.46 | 2.87 |

`pairs`, `missed` and `spurious` are means per window. For comparison, the organisers report about 0.42 on the public
leaderboard for their baseline trained on one batch.
