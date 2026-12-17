# Architecture: from scan to submission

The high-level map of the pipeline: what each stage does, how the stages connect, how progress is measured and
what to build next. Each stage has its own page in [stages/](stages/README.md), with what to install, what data to
download, the commands to run, the method in detail, results and to-dos. Written for readers who are new to ML and
OpenCV.

Read it alongside:

* [stages/](stages/README.md): one page per stage, and the setup every stage needs.
* [BASELINE_ANALYSIS.md](BASELINE_ANALYSIS.md): where the organisers' baseline loses score, with measurements. Numbers
  quoted here come from it unless a line says otherwise.
* [DATA_FORMAT.md](DATA_FORMAT.md): what the scans and labels look like.
* [GETTING_DATA.md](GETTING_DATA.md): downloading and extracting the data.
* [SUBMISSION_AND_SCORING.md](SUBMISSION_AND_SCORING.md): the submission format and how the metric works, with
  pictures.

**Status words.** **Done**: the code is in the repo and has been measured. **In progress**: code exists, but it is not
yet used end to end or not yet measured on the score. **Not started**: no code yet; a module path is proposed.

## Contents

1. [Overview](#overview)
2. [Main diagram](#main-diagram)
3. [The stages](#the-stages)
4. [Data contracts](#data-contracts)
5. [Validation plan](#validation-plan)
6. [Failure modes and fixes](#failure-modes-and-fixes)
7. [Roadmap](#roadmap)
8. [Open questions and assumptions](#open-questions-and-assumptions)

## Overview

Each well is one very tall scanned image of a printed well log. We must return every log curve in it as a polyline of
`[x, y]` points in the scan's own pixels. The score, Curve-PQ, rewards each labelled curve that is found **as one whole
curve** within 4 px. It takes points off for curves that are broken into pieces, merged with a neighbour, or invented.

Our design splits the work three ways:

* **A neural network finds evidence at every pixel:** is this curve ink? Which way does the line run? Is it solid,
  dashed or dotted?
* **A path finder joins the evidence into whole curves**, one row at a time.
* **A scorer picks the final set** from those candidates.

The design reuses the one from our football possession tracker: a network gives evidence for every frame, and a
Viterbi decoder finds the most likely track through time. Here "time" is the row of the scan.

### Why this design

The organisers' baseline is a U-Net (a network that marks curve pixels), then a skeleton (thins the marked pixels to
1-pixel lines), then linking (joins the pieces of skeleton into curves). It loses score in two main ways:

* **Jagged curves are broken into many pieces.** We looked at the U-Net's probability map: it **is continuous** along
  the jagged curves where the output breaks. So the breaks come from the skeleton and linking step (the *decoder*), not
  from the U-Net. The repo's measurements agree. The skeleton cuts a curve at every fork, and the metric ignores any
  piece shorter than 50 px, which is 22 % of the drawn length. Simply joining pieces that end within 10 px of each other
  raises the validation score from 0.408 to 0.498.
* **Curves printed on top of each other are merged into one.** These overlaps account for 76 % of the labelled curves
  we miss. A single curve/background mask cannot tell them apart: even the *true* masks, run through the baseline
  decoder, score only 0.637.

So **priority 1 was replacing the skeleton and linking with a path finder (stage 4)**. It needed no training and
fixed the breaks. **Done** (0.703 / 0.749), and it clears the true-mask ceiling above. The expectation that
the network's extra outputs would then tell overlapping curves apart was only half right: the direction output is
worth $+0.011$, the colour term was measured and rejected, and the style head is too weak on dashed and dotted to
try. What actually recovered the most was not a cost term at all but **spike detours** ($+0.088$): one $x$ per row
cannot represent a curve that shoots sideways and returns within a row or two.

### How it is scored

The organisers' scorer, `tools/metric.py`, matches predicted and labelled curves one to one inside 1,600-row windows.
A pair counts if $F \ge 0.5$, where $P$ and $R$ are the pair's precision and recall within 4 px. Stretches shorter
than 50 px are dropped, and the parts of a curve with `null` gaps are scored as one curve. The score of one window:

```math
S = \frac{\sum_{\text{pairs}} F}{\text{pairs} + \tfrac{1}{2}\,\text{missed} + \tfrac{1}{2}\,\text{spurious}},
\qquad F = \frac{2PR}{P + R}
```

## Main diagram

Stages 0 and 4 (orange, thick border) are the top priority. How the path finder steps from one row to the next
is drawn in [stage 4](stages/4-path-finder.md#close-up-one-step-of-the-path-finder).

```mermaid
%%{init: {"themeVariables": {"fontSize": "20px"}, "flowchart": {"nodeSpacing": 50, "rankSpacing": 70, "padding": 20, "wrappingWidth": 320}}}%%
flowchart TD
    S0["Stage 0<br/>Baseline + local scorer + folds"]
    TRAIN["Training data<br/>train_curves_b*.csv + scans<br/>(polylines, zone)"]
    TGT["Draw targets from polylines"]
    SCAN["Scan .tif, one per well"]
    S1["Stage 1<br/>Load and clean (OpenCV)"]
    S2["Stage 2<br/>Find the tracks (OpenCV)"]
    S3["Stage 3<br/>U-Net, 3 outputs (PyTorch)"]
    OA["(a) curve mask"]
    OB["(b) direction field"]
    OC["(c) style masks"]
    S4["Stage 4<br/>Path finder (Viterbi, Numba)"]
    S5["Stage 5<br/>Choose curves (LightGBM + rules)"]
    S6["Stage 6<br/>Write the submission"]
    SC["Local Curve-PQ scorer<br/>tools/metric.py"]
    KG["Kaggle leaderboard"]

    SCAN -->|"every scan"| S2
    S2 -->|"bilevel scans only: tracks cut out,<br/>rest white; tracks.json"| S1
    SCAN -->|"RGB, RGBA, palette: raw"| S3
    TRAIN -->|"polylines + zone"| TGT
    TGT -->|"target maps: mask, direction, style"| S3
    S1 -->|"cleaned bilevel scans"| S3
    S3 -->|"p(curve), H × W"| OA
    S3 -->|"cos 2θ, sin 2θ, H × W × 2"| OB
    S3 -->|"solid / dashed / dotted, H × W × 3"| OC
    OA -->|"mask map"| S4
    OB -->|"direction map"| S4
    OC -->|"style maps"| S4
    S2 -->|"track borders (x ranges per band)"| S4
    S4 -->|"candidate polylines"| S5
    TRAIN -->|"labels for keep/drop"| S5
    S5 -->|"chosen polylines"| S6
    S6 -->|"submission rows (id, curves)"| SC
    S6 -->|"submission.csv.zip"| KG
    S0 -->|"baseline score + folds to beat"| SC
    SC -->|"per-window scores: keep or revert the change"| S0

    classDef prio fill:#ffe0c2,stroke:#c2410c,stroke-width:3px,color:#000
    classDef data fill:#eef2ff,stroke:#6b7280,color:#000
    classDef out fill:#f0fdf4,stroke:#15803d,color:#000
    class S0,S4 prio
    class TRAIN,SCAN,TGT data
    class OA,OB,OC out
```

## The stages

Every coordinate in every stage is in **original scan pixels**: x = column, y = row, origin at the top-left of the
scan. No stage resizes, rotates or crops the image in a way that moves pixels. Strips and padding are bookkeeping: a
strip remembers its first row `y0`, and padding is added on the right or bottom only, then cut off again.

| Stage | What it does | Runs on | Status | Page |
|---|---|---|---|---|
| 0. Baseline and scorer | The organisers' U-Net, skeleton and linking, rebuilt as modules; their scorer; error viewer | GPU to train and predict, CPU to score | Mostly done: 0.408 val (0.459 with `MIN_TRACK` 2,400) | [0-baseline.md](stages/0-baseline.md) |
| 1. Load and clean | Makes every scan look alike: white paper, faded grid, no fills or photos; never moves a pixel | CPU | Done: only bilevel scans are cleaned (+0.070 on them, +0.017 on the test mix, light model); RGB, RGBA and palette go in raw (cleaning made palette worse) | [1-cleaning.md](stages/1-cleaning.md) |
| 2. Find the tracks | Track borders and dividers per band of rows, from the ruled grid | CPU | Done (baseline): track ends reliable, dividers not. Blanking outside the tracks does not change the score (the metric ignores curves outside the zone); the borders are kept for stage 4 | [2-tracks.md](stages/2-tracks.md) |
| 3. U-Net, three outputs | Per pixel: curve or not, line direction, solid / dashed / dotted | GPU | Done: `r18_v2` in `pipeline/unet/` (ResNet18, b01–b03, mixed input), 0.606 val 60 / 0.612 bilevel-palette with the baseline decoder (host maps 0.562 / 0.488). ResNet34 on b01–b11 (`r34_full_e`) lost: 0.706 against 0.716 on all 84 (more spurious curves); its embeddings are for Track 2D | [3-unet.md](stages/3-unet.md) |
| 4. Path finder (Viterbi) | Joins the evidence into whole curves, one row at a time; gaps become `null` | CPU (Numba) | **Done**, used for the final submission: 0.703 val 60 / 0.749 bilevel-palette on `r18_v2` maps. On: spike detours, `alpha_ink` 0.9, direction `alpha` 0.4. Off: colour, style, `XNEAR`, Track 2D (embeddings; built, not measured in time). [Further sweeps](stages/4-path-finder.md#results-further-sweeps) | [4-path-finder.md](stages/4-path-finder.md) |
| 5. Choose curves | Keeps the curves annotators would trace, drops the rest (LightGBM + rules) | CPU | **Off**: built, +0.009 / +0.008 over the `MIN_TRACK` rule, under the gate; the rule is used | [5-choose-curves.md](stages/5-choose-curves.md) |
| 6. Write the submission | `submission.csv.zip` in the exact format; format check; upload log | CPU | **Done**: public LB 0.686 on all 1,000 test wells. `scripts/final_run.py` splits the test wells into units of about 2 h that machines claim through git, and merges them ([FINAL_RUN.md](FINAL_RUN.md)). A first upload of 100 wells gave $\bar{s} = 0.701 \pm 0.022$ against a local val60 of 0.703; [log](submission-log.md) | [6-submission.md](stages/6-submission.md) |

## Data contracts

**Every coordinate is in original scan pixels**: x = column, y = row, origin at the top-left of the full scan, never
in strip, crop or padded coordinates. A strip carries its `y0`; convert with $y = y_0 + r$ before anything leaves the
stage.

| Artifact | Format, shape, dtype | Coordinates | Saved where |
|---|---|---|---|
| Scan | `.tif`, any PIL mode → (H, W, 3) uint8 RGB | scan pixels | `data/raw/train_images_bNN/<id>.tif`, `data/raw/test_images_0N/<id>.tif` |
| Network input scan | bilevel scans: the cleaned PNG, `outputs/mixed_v3/train_images_bNN/<id>.png`; every other scan: the raw `.tif`. Read with `--images mix:outputs/mixed_v3` (the stage 3 default); mode from `outputs/analysis/data_stats/modes.csv` | scan pixels | made by `scripts/clean_cache.py --modes 1` |
| Labels | CSV `id, curves, zone`; JSON polylines (float), zone rectangles `[x0, y0, x1, y1]` | scan pixels | `data/raw/train_curves_bNN.csv` |
| Instance mask (given) | PNG (H, W) uint8, value $k+1$ = curve $k$, 3 px lines, later curves on top | scan pixels | `data/raw/train_masks_bNN/<id>.png` |
| Training targets | mask (H, W) float16 0–1, direction (H, W, 2) float16, style (H, W, 3) uint8, loss weight (H, W) uint8 | scan pixels | computed on the fly in the data loader, not saved |
| Folds | CSV `id, batch, mode, fold` | — | `configs/folds.csv` (proposed) |
| Cleaned strip | (h, W, 3) uint8 with `y0` int; h = 1,024 except for short scans | row `r` = scan row `y0 + r` | memory only (`pipeline/preprocessing.tiles`) |
| Network input | (B, 3, h, W′) float32, values 0–1, W′ = W padded on the right to a multiple of 32 | as the strip; padding cut off | memory only |
| Curve mask (3a) | (H, W) uint8 = $255\,p$ | scan pixels | `outputs/probs_<model>/<id>.npy` (host baseline maps); stage 3: `outputs/probs_unet3_<run>/<id>.npz`, key `p` |
| Direction field (3b) | (H, W, 2) int8 = $127 \cdot (\cos 2\theta, \sin 2\theta)$, 0 where $p < 0.15$ | scan pixels | `outputs/unet/<run>/maps/<id>.npz`, key `dir` (`predict.py --maps K`) |
| Style masks (3c) | (H, W, 3) uint8 = $255 \cdot$ probability, order solid, dashed, dotted, 0 where $p < 0.15$ | scan pixels | `outputs/unet/<run>/maps/<id>.npz`, key `style` |
| Track borders (2) | JSON `[{"y0": int, "y1": int, "tracks": [[x_left, x_right], …], "dividers": […], "trusted": bool}, …]`, every row in one band, `y1` exclusive; per-pixel labels with `rogii.cut.labels` (borders interpolated row by row) | scan pixels (v2: float) | `outputs/clean_v3/<raw folder>/<id>.tracks.json` (v2, every cleaned scan); `outputs/tracks/<id>.json` (v1, 84 b12 val wells) |
| Candidates (4) | JSON per well: `[{"cid": int, "points": [[x, y], …, null, …], "cost": float, "start": [x, y]}, …]` | scan pixels, int | `outputs/candidates_<run>/<id>.json` (proposed) |
| Candidate features and labels (5) | Parquet, one row per candidate: `id, cid, fold, label, <features>` | — | `outputs/select_<run>/features.parquet` (proposed) |
| Chosen curves (5) | as candidates, plus `"keep_score": float` | scan pixels, int | `outputs/selected_<run>/<id>.json` (proposed) |
| Validation submission | CSV `id, curves` for b12 wells | scan pixels, int | `outputs/<model>/submission_val.csv` (exists) |
| Scores | `score.json`, `per_well.csv` (`score, pairs, missed, spurious, n_pred`), per-window rows | — | `outputs/<model>/`, `outputs/analysis/<prefix>*` |
| Test submission | `submission.csv.zip` with one `submission.csv`: `id, curves`, compact JSON, int | scan pixels, int | `outputs/submissions/<date>_<name>.csv.zip` (proposed) |

**Size warning.** One map of a median well (52,000 × 1,700) is 88 MB as uint8. Direction and style are 2 and 3 times
that. `outputs/` is already 11 GB for 84 wells. Save direction and style compressed (mostly zeros), and only for
validation wells. For test wells, run stages 3–4 together without saving the maps.

## Validation plan

* **Hold-out: b12, never trained on.** We report two sets: the organisers' 60 wells (comparable with their numbers and
  every number in our docs) and the 24 bilevel/palette wells in `configs/val_b12_bilevel_palette.txt`. The viewer's 84
  wells are those two sets together.
* **Folds: 5 folds over the 5,498 wells of b01–b11, split by well.** Every strip and crop of a well stays in that well's
  fold, so the network never sees part of a validation well. Stratify by scan mode and batch, so each fold has its
  share of bilevel and palette scans. Folds are used to train the 5 stage 3 models, to make out-of-fold candidates for
  stage 5, and to tune stage 4 on maps the network did not train on. b12 is the final check.
* **Score per window, as the metric does.** Report the mean per-window score for each scan mode, plus a **test-mix
  score**. That weights the modes as in the test set (weights normalised to sum to 1):

```math
S_{\text{test mix}} = 0.62\,S_{\text{RGB}} + 0.19\,S_{\text{bilevel}} + 0.18\,S_{\text{palette}}
```

* **Compare changes well by well.** 60 wells give a standard error of 0.033 on the score itself, too big to judge a
  small change. The per-well *difference* between two versions is much less noisy (0.009–0.019 in our experiments).
  Report the mean difference, its standard error, and how many wells got better and worse.
* **Look at the worst windows.**
  * `scripts/diagnose.py` sorts each lost curve into undetected, merged, fragmented or impure (mixed with other ink).
  * The viewer ranks error cards by cost.
  * For every change, look at the 10 worst windows before believing the average.
* **A learning curve before collecting more data.** Train stage 3 on 25 %, 50 % and 100 % of the b01–b11 wells (same
  folds) and plot the validation score against the number of wells.
  * Still rising at 100 %: more data pays. That could mean synthetic scans, or pseudo-labels on test images, which the
    rules allow.
  * Flat: work on the decoder and selection instead.
* **One change at a time, against the current reference.** The reference is the baseline until stage 0's quick fixes
  are built in; after that, the best version so far. Log each result in the experiment log of
  [BASELINE_ANALYSIS.md](BASELINE_ANALYSIS.md) and in the daily log.
* **Kaggle confirms, it does not tune.** The public leaderboard is 300 wells, which is noisy, and we get 5 uploads a
  day. Upload only a change that improved locally, and log local and public scores side by side.

## Failure modes and fixes

| Failure | What it looks like | Evidence | Fix | Stage |
|---|---|---|---|---|
| Broken jagged curves | One curve comes out as many pieces; pieces under 50 px are ignored by the metric | Every skeleton fork adds a gap: 22 % of the drawn length lies in pieces under 50 px; joining pieces ≤ 10 px apart gives +0.090; the U-Net map is continuous where the output breaks | Viterbi with a capped jump cost and the direction term; short gaps bridged, long ones written as `null` | 4 (3b) |
| Merged overlapping curves | Two or more curves printed on top of each other come out as one | 76 % of missed labelled curves; true masks through the baseline decoder score only 0.637 | Style masks and direction field so the path keeps to one curve; candidates may overlap. Last resort: instance embeddings | 3b, 3c, 4 |
| Invented curves | Grid lines, borders, text or unlabelled curves inside the zone | 2.87 spurious curves per window (baseline); 6–10 on bilevel and palette scans | Rules for straight vertical, flat and short traces, then LightGBM selection | 5 |
| Coordinate drift | Traces a few px off: a 6 px offset scores like no trace at all | 4 px tolerance; a 1 % resize moves points up to 17 px | No geometric preprocessing; padding only on the right and bottom; strips carry `y0`; all coordinates in scan pixels | 1, 6 |
| Bilevel and palette scans *(added)* | 2–4 × more spurious curves | 38 % of test against 11–14 % of training; bilevel 0.37 where true masks give 0.87 | Scan-type augmentation and oversampling; no colour term on bilevel; validate on the 24-well set | 1, 3, 4 |

## Roadmap

In priority order. Each step is measured against the one before, one change at a time.

1. **Stage 0: finish the baseline.**
   * `scripts/predict_test.py` and a first upload, to check that local and public scores agree.
   * Build the ≤ 10 px join into `postprocess.py` (`MIN_TRACK` 2,400 is in; both together:
     validation ≈ 0.56). This is the new score to beat.
   * `configs/folds.csv`.
2. **Stage 4: the path finder replaces skeleton + linking.** **Done** (0.703 val 60 / 0.749
   bilevel-palette; it beat both bars). Remaining leads, in
   [4-path-finder.md](stages/4-path-finder.md#next-steps): `SIDE_FLOOR` is what caps the sideways cost, not `alpha`;
   a brightness-invariant colour distance; and a `diagnose.py` pass on the new output to choose the next piece of
   work rather than guessing.
3. **Stage 3, part 1: a better mask.**
   * ResNet34 U-Net on b01–b11 with scan-type augmentation; mask output only.
   * The stage 1 cleaning A/B is done: train on the mixed input (cleaned bilevel, raw rest). Next the
     learning curve.
   * To train on more batches: download the b04–b11 scans (about 52 GB), add them to `modes.csv` and clean their
     bilevel scans ([stage 1, adding more training batches](stages/1-cleaning.md#adding-more-training-batches)).
4. **Stage 3, part 2: the direction and style outputs**, wired into stage 4's cost terms. Aimed at merged overlaps.
   Done on the stage 3 side (`r18_v2`: direction error 8°, style F1 solid 0.93, "broken" 0.65) and
   **measured in stage 4**: direction is adopted ($+0.011$ on all 84), colour is rejected
   ($-0.066$ on bilevel/palette), style is not worth a sweep until the head learns dashed (F1 0.14) and dotted
   (0.38). Ink colour is read from the scan by stage 4, not predicted.
5. **Stage 5: choosing curves** with LightGBM on out-of-fold candidates, replacing the `MIN_TRACK` rule. **Built and
   measured**, cross-validated on the 84 b12 wells: $+0.009$ val 60, $+0.008$ bilevel/palette, all of it
   fewer spurious curves; under the gain gate, so **off** (the rule is used). Revisit with the next model's maps.
6. **Stage 2: tracks.** Done (`src/rogii/tracks2.py`, judged by eye): runs before stage 1, which cleans
   only the tracks of bilevel scans; each cleaned scan has `<id>.tracks.json`. Next: wire the borders into stage 4 as a cost, and
   dividers only if stage 4 shows jumps between sub-tracks. (Stage 4 confines traces to the track ± 20 px and the border cost was never needed; the dividers are still unused.)
7. **Later, if the numbers ask for it:** after the first stage 4, a per-curve volatility (Kalman-style) sideways cost
   and instance embeddings for same-style overlaps (both in [stage 4's to-do](stages/4-path-finder.md)); HRNet if
   spikes stay smeared after cheaper fixes ([stage 3](stages/3-unet.md#jagged-curves-r18_mix)),
   flip TTA (averaging predictions over flipped copies of the input), and self-training on test images (allowed).

## Open questions and assumptions

**Not verified from the repo or the data:**

* **Notebooks disabled, no inference time limit.** Taken from the brief. The repo only shows that a file is uploaded.
  Check the competition's Overview and Rules pages.
* **Whether external data is allowed.** The guide defers to the Rules page; not checked. Self-training on test images
  *is* allowed.
* **The U-Net continuity diagnosis** comes from inspection by eye and is not yet measured on all val wells.
  `scripts/diagnose.py` has the column needed (`prob_det`).
* **Style labels.** The annotation has no style field. The coverage rule (≥ 90 % ink = solid) comes from
  DATA_FORMAT.md, but the dashed vs dotted split is untested.
* **Dash-dot curves** exist (DATA_FORMAT.md mentions them). Do they need a fourth style channel?
* **Whether gap costs learnt from b12 statistics carry over to the test set**, which has 3–4 × more bilevel scans
  (30 % of bilevel curves are dashed).
* **All stage 3, 4 and 5 parameter values are starting guesses**, not measured.

**Answered by the data (from DATA_FORMAT.md):**

* **How often curves cross track borders** (stage 2): labelled curve points more than 5 px outside every detected
  track are 0.1 % (b01–b03) and 1.4 % (b12). So track ends can be a strong cost, while dividers can be no more than a
  soft one.

* **Do masks fill in dashes?** Mostly yes. A dashed curve's label runs on across the dash gaps: dashed or dotted
  curves have ink under only 50–90 % of the labelled line. `null` marks longer breaks: a median 55 rows, 95th
  percentile 336, with a median sideways shift of 1 px. 42 % of curves have at least one `null`.
* **How nulls are used.** Short interruptions where the printed line is missing (dashes, faint ink, clipped spikes),
  never a jump. Only 0.2 % of gaps jump more than half a track width.
* **Identical labels.** 3 % of wells have two labelled curves with exactly the same points: separate printed curves
  that coincide. The metric counts both, so stage 4 must allow overlapping candidates and stage 5 must not merge them
  if their styles differ.

**Assumptions the design rests on:**

* Curves only go down the page (true for every b12 curve). If test scans break this, stage 4 needs a "sideways run"
  state.
* The 60 + 24 b12 wells predict the leaderboard well enough once we weight by scan mode. This is unchecked until the
  first upload.
* Unlabelled curves inside the zone are rare enough that treating them as "drop" in stage 5 does not teach the model to
  drop real curves.
