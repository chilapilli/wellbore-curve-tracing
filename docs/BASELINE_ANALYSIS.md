# Baseline analysis

What the organisers' baseline does, where it loses score, and what to try first.

**Setup:** baseline recipe trained on our 132 b01 wells (`checkpoints/baseline_b01_132w.pt`, not in
git; organisers use 500), scored with `tools/metric.py` on the baseline's 60 b12 val wells unless noted:
**0.408** (a different 60 wells could move it ±0.07). 

References like `postprocess.py:93` are file and line in `src/rogii/`, our Python copy of the notebook (`train.py` is
in `scripts/`). The numbers come from `scripts/pp_sweep.py` and `scripts/diagnose.py`.

## In short

* **Biggest loss: curves printed on top of each other.** The model outputs one curve/background mask, so curves
  that overlap become one blob and one predicted curve. 76 % of all unmatched labelled curves run within 8 px of
  another labelled curve for over 30 % of their length. Even the **true masks** run through the same
  post-processing only score **0.637**.
* **Biggest test risk: scan type.** 38 % of test scans are bilevel (black and white) or palette images, against
  11–14 % in training. On those, the model makes 2–4 × more spurious curves: bilevel 0.37 where perfect masks give 0.87.
* **Cheapest win: drop short curves.** Keeping only linked curves of ≥ 2,400 skeleton pixels (`MIN_TRACK`, now
  100) scores **+0.052** on validation (55 of 60 wells better, none worse) and **+0.093** on bilevel/palette wells.
  Estimated test score with the test's scan mix: 0.383 → 0.446.
* **Second cheap win, bigger: stop cutting curves into tiny pieces.** The baseline writes each curve as many pieces
  (a gap at every fork of its skeleton: f2c15f2a's longest curve has 8,368), and the metric ignores any piece under
  50 px: 22 % of the drawn length. Joining pieces that end within 10 px of each other (dropping the gap), tried on the
  submitted curves: **+0.090** on validation (54 of 60 wells better), **+0.102** on top of `MIN_TRACK` 2,400
  (0.459 → 0.561, 57 of 60 better; bilevel/palette 0.422 → 0.489). Not yet built into the post-processing.
* **Not worth tuning** (each moves the score by under 0.01):
  * **Probability threshold** (baseline 0.15): anything from 0.08 to 0.5 scores 0.401–0.410.
  * **Colour check when joining broken pieces of a curve:** turned off, 0.408 → 0.408.
  * **Longest gap a join may bridge:** 1,500 → 300 rows, 0.408 → 0.409.
* **Makes it worse:** splitting curve pixels by ink colour, 0.408 → 0.333.

## 1. Pipeline

The notebook (`baseline/rogii-baseline-unet-2gpu-local.ipynb`) cuts 256 × 256 crops from 500 random b01 wells,
trains a small U-Net to mark curve pixels, runs it on 1,024 px tiles of every image, turns the probability map into
curves (threshold → one-pixel skeleton → chains between junctions → link pieces further down → JSON with `null`
between pieces), scores 60 b12 wells with the competition metric and writes `submission.csv.zip` for the test wells.

```text
scan (RGB) ─► U-Net on 1,024 px tiles ─► probability 0..255 ─► ≥ 0.15 ─► skeleton ─► chains ─► link ─► curves (JSON)
```

| Step | Notebook cell | Local copy | What it does |
|---|---|---|---|
| Settings, `find()` | 1 | `src/rogii/paths.py` | Data paths; `TRAIN_WELLS=500`, `EPOCHS=14`, `VAL_WELLS=60` |
| Training crops | 6, 8 | `src/rogii/crops.py` | 64 crops per well: 46 within 32–224 px of a random labelled pixel, 18 anywhere in the labelled depth range; target `mask > 0` |
| Model + training | 10 | `src/rogii/model.py`, `scripts/train.py` | U-Net, channels 16–192, 1.56 M parameters; input $(x/255 - 0.5)/0.5$; loss BCE (positive weight 4) + soft Dice; AdamW, LR $2 \times 10^{-3}$ one-cycle, 14 epochs, batch 64; flips + brightness ±15 %; last epoch kept |
| Prediction | 12 | `src/rogii/infer.py` | 1,024 px tiles + 32 px context, white padding, sigmoid → uint8 |
| Map → curves | 5, 6 (`post`) | `src/rogii/postprocess.py` | `curves_from_mask`, below |
| Local score | 14 | `scripts/validate.py` | `metric.score` on 60 b12 wells, 1,600-row windows (same as the leaderboard) |
| Submission | 16 | `src/rogii/io.py` | Every sample id, `[]` if missing, zipped |

**`curves_from_mask` step by step** (`src/rogii/postprocess.py`):

1. Threshold at 0.15 (:9) and skeletonise (:16).
2. Join touching skeleton pixels; **each connected piece becomes one curve** (:32, :93–106).
3. Cut at junctions (degree ≥ 3) into chains (:33–36); drop chains < 3 px and pieces < 20 px (`MIN_LINK`, :40);
   simplify each chain with Douglas-Peucker, 1 px (:42).
4. Link pieces downward (:56–91). The bottom pixel of piece $i$ links to the top pixel of piece $j$ if $j$ starts
   between 15 rows above and 1,500 rows below (:72), within $12 + 0.06\,\text{gap}$ px sideways and a mean-colour
   distance ≤ 110 (:79). Cost $d_x + 0.05\,\text{gap} + 0.3\,d_{\text{colour}}$ (:80); cheapest links first, at most
   one successor and one predecessor per piece (:83–91).
5. Keep linked tracks of ≥ 100 skeleton pixels (`MIN_TRACK`), at most 300, largest first (:95–98); pieces joined with
   `null`, coordinates rounded (:99–105).

**Evaluation** matches the leaderboard metric exactly (same file, same 1,600-row windows). What differs is the data:
60 wells is noisy (standard error 0.033), and the sample has only 7 bilevel/palette wells where the test set has 38 %.

## 2. Key assumptions

* **Curves don't overlap.** One binary mask, one skeleton, one curve per connected blob. False in ~17 % of wells,
  where more than half of the labelled length lies within 4 px of another labelled curve (b01 and b12 alike).
* **Training scans look like test scans.** Only b01 is used; test has 3 × more bilevel and palette scans.
* **Colour identifies a curve** in linking. Meaningless on bilevel scans (19 % of test).
* **A broken curve resumes almost straight below**: within $12 + 0.06\,\text{gap}$ px sideways. Jagged, spiky
  curves break this.
* **All unlabelled ink is background**, including whole tracks outside the zone that nobody annotated.
* **About 37 px of context is enough** to tell a curve from a grid line or text (the measured effective receptive field).
* **Hand-set constants** (threshold, `MIN_LINK`, `MIN_TRACK`, link limits and costs) carry over to all scan types.

## 3. Weaknesses

Severity is the likely effect on the leaderboard score. "Curve-windows" are labelled curves counted once per
1,600-row window, as the metric counts them.

### Data and edge-case failures

| Failure mode | Trigger | Cause (file:line) | Evidence | Severity |
|---|---|---|---|---|
| Overlapping curves collapse into one | 2+ curves printed within ~4 px: multi-log tracks, bundles in narrow tracks | Binary target `crops.py:35`, one output channel `model.py:13`; one curve per connected blob `postprocess.py:93–106` | 76 % of unmatched labelled curve-windows; matched 8 % of the time vs 83 % for isolated curves; true-mask ceiling 0.637 | **High** |
| Bilevel and palette scans | 38 % of test (bilevel 19 %, palette 18 %) vs 11–14 % in b01/b12 | Train on b01 only (cell 8); no greyscale, dither or palette augmentation `train.py:91–95` | 24 extra b12 wells: bilevel 0.366 vs 0.873 with true masks; palette 0.294 vs 0.561; spurious curves 6.3 and 10.4 per window vs 2.9 | **High** |
| Curve split into several predicted curves | Dashed or gapped lines, jagged spiky curves, bilevel scans | Links only from a piece's bottom pixel to the next piece's top pixel, $d_x \le 12 + 0.06\,\text{gap}$ `postprocess.py:61–80`; pieces < 20 px dropped :40 | Extra pieces on labelled curves: 1.0 per window (3.5 on bilevel/palette); isolated curves matched 81 % → 36 % as gaps per window go 0 → 3–10; worst well (0.00) is 85 % covered but split into 28 curves | **Medium–high** |
| Curve joined with grid lines or text it touches | Dark depth/grid lines across the annotated track | Model also fires on grid lines; the whole connected blob becomes one curve `postprocess.py:93–106` | "Impure" (found but mixed with other ink) 6 % of labelled curve-windows; one well scores 0.01 with 87 flat spurious pieces | Medium |
| Short spurious curves inside the zone | Grid lines, text columns, unlabelled curves, leftover pieces of real curves | No notion of track or zone; `MIN_TRACK = 100` keeps short pieces `postprocess.py:10` | Spurious 2.87 per window; `MIN_TRACK = 2400` cuts it to 1.42 and scores 0.459 | **High, cheap to fix** |
| Curves cut into pieces the metric ignores | Every fork in the skeleton: spurs from a ragged mask edge, crossings, grid contact, jagged curves | Each chain between two junctions becomes its own part, with a `null` gap between parts `postprocess.py:39–44, :99–104`; the metric scores parts separately and drops parts under 50 px (`tools/metric.py:244–262`, `MIN_LEN`) | 84 b12 wells: 1.17 M pieces in 6,927 curves; 22 % of the drawn length in pieces under 50 px. A perfect line cut into 40 px pieces scores 0, into 50 px pieces 0.995. Joining pieces ≤ 10 px apart: 0.408 → 0.498 | **High, cheap to fix** |
| Close but separate curves merge | Curves 4–8 px apart | Predicted lines are fatter than the 3 px labels: pixel precision 0.55, recall 0.90 at 0.15 | Merge rate rises with closeness | Medium (part of row 1) |
| Short wells score low | Wells under 50,000 rows (23 of 60) | Splitting and grid contact, not overlap: 2.3 extra pieces on labelled curves per window (0.9 in long wells), 14 % impure (6 %) | Score 0.25 vs 0.52 per window | Medium; root cause unknown |
| Unlabelled tracks taught as background | Crops outside the zone | Sampler ignores the zone `crops.py:29–30` | 13 % of crop area is outside the zone (32 % for the 18 "anywhere" crops) | Low–medium |
| Validation misleads decisions | Small sample, wrong scan mix | 60-well sample, seed 0 (cell 14, `paths.py:43–46`) | Standard error 0.033; reweighted to the test mix the same model scores ≈ 0.38, not 0.408 | Medium |

Checked and **not** a problem: the threshold (0.08–0.5 all within ±0.005), tile seams (line ends within 2 px of a
seam: 0.60 % vs 0.49 % if uniform), the alpha channel (fully opaque in every RGBA scan sampled), the colour limit
in linking (0.408 → 0.408 without it), sideways spikes as such (curves that move sideways a lot are matched *more*
often, 64 %), and faint ink in b12 (1.6 % of curve-windows; not checked on test).

### Model-level failures

| Failure | Evidence | Cause (file:line) | Severity | Change to try |
|---|---|---|---|---|
| The output cannot hold curve identity | True-mask ceiling 0.637; overlaps are 76 % of the misses | One sigmoid channel `model.py:13`, target `mask > 0` `io.py:17` | **High** | Per-curve embeddings or curve channels, learned from the instance masks (mask value $k+1$ = curve $k$); a rule-based colour split fails |
| Loss does not match the metric | Pixel BCE + Dice treats a merge or a break as a few wrong pixels; lines come out fat (precision 0.55, recall 0.90) | `train.py:37–42` | Medium–high | Thinner centre-line target or distance-based regression; a separation term between instances |
| Small effective context | 205 px theoretical, but 90 % of the influence within 37 px | 4 poolings, 16–192 channels `model.py:13`, 256 px crops | Medium | Deeper or pretrained encoder, 512–1,024 px crops |
| Greedy local decoding | Merges and splits are never revisited; no matching through junctions | `postprocess.py:33–36`, :81–91 | Medium–high | Pair chain ends through junctions by direction; global matching or tracking down the well |
| Little data, few augmentations | No overfitting (loss 0.425 on training wells vs 0.445 unseen b01 vs 0.442 b12), so more data and capacity are safe | b01 only; flips + brightness `train.py:91–95` | Medium (high via scan types) | Train on b01–b11; scan-type augmentation |
| No validation during training | Last epoch kept, no early stopping | `train.py:82–110` | Low | Score b12 crops each epoch |
| Inference extras unused | No TTA, single scale; threshold untuned but makes no difference | `infer.py` | Low | Flip TTA |
| Hand-tuned linking | Colour in the link cost means nothing on bilevel scans | `postprocess.py:66–80` | Medium | Scan-type-aware linking (no colour term on bilevel) |

## 4. Improvements, ranked by gain ÷ effort

| # | Change | Fixes | Effort | Expected gain | How to validate |
|---|---|---|---|---|---|
| 1 | `MIN_TRACK` 100 → 2,400 skeleton pixels, scaled down for short wells (e.g. $\min(2400,\ H/8)$ for a well $H$ rows tall; the scaling is untested) | Short spurious curves and leftover pieces | 1 line | **+0.052** val (paired SE 0.009, 55 of 60 wells better, 0 worse); **+0.093** bilevel/palette (21 of 24 better, 0 worse) | `scripts/pp_sweep.py NAME --set MIN_TRACK=2400` on both sets; check no short test well comes out empty (8 test wells are < 3,000 rows) |
| 2 | Join the pieces of a curve: drop the `null` between two pieces when one ends within 10 px of where the next starts (better: order each curve's chains along it and join through the junctions) | Curves cut into pieces under 50 px, which the metric ignores | 1 line (the simple join) | **+0.090** val (paired SE 0.019, 54 of 60 better, 6 worse); **+0.102** on top of #1 (57 of 60 better, 3 worse); bilevel/palette +0.049, +0.067 on top of #1 (22 of 24 better) | Measured on the submitted curves (scratch script), not yet in `postprocess.py`: build it there, then `scripts/pp_sweep.py` on both sets; 3 px gains only +0.021, 25 px +0.105 but 9 wells worse, no gaps at all +0.082 with 22 worse |
| 3 | Better validation: add the 24 bilevel/palette wells (`configs/val_b12_bilevel_palette.txt`), report per scan type and a test-mix-weighted score, compare wells pairwise | Misleading validation | Hours | No score by itself; the 60-well sample overstates this model by ≈ 0.025 and hides scan-type effects | — |
| 4 | Train on b01–b11 instead of b01 | Little data; scan types | Hours on a Kaggle GPU | Organisers: "helps clearly"; not measured here. No overfitting seen, so it should pay | Both validation sets |
| 5 | Scan-type augmentation: random bilevel (threshold or dither), palette quantisation (~24 colours), greyscale, hue rotation | Bilevel and palette shift | ½–1 day | Large on 38 % of test: bilevel scores 0.37 where true masks give 0.87 | Bilevel/palette set; spurious per window |
| 6 | Junction-aware linking: pair chain ends through junctions by direction and colour; link chain ends instead of blob top/bottom; allow larger sideways jumps along the curve's slope | Splits, grid merges, short wells | 1–2 days | Moderate: extra pieces on labelled curves are 1.0 per window (3.5 on bilevel/palette), and with a large `MIN_TRACK` unlinked pieces are dropped instead of linked | `scripts/diagnose.py`: extra pieces and impure should fall; the true-mask score should rise above 0.637 |
| 7 | Ignore pixels outside the zone in the loss | Unlabelled tracks taught as background | Hours | Small–moderate | Pixel recall; off-label spurious |
| 8 | Thinner target (centre line ± 1 px) or lower positive weight | Fat lines merging close curves | 1 day | Moderate | Merged share in `diagnose.py`; pixel precision |
| 9 | Learned instance output: per-curve embeddings (or a fixed set of curve channels) trained from the instance masks (mask value $k+1$ = curve $k$), with occlusion handled | Overlapping curves | Days–week | Largest: overlaps are 76 % of misses, and the binary-mask ceiling is 0.637. 76 % of overlapping pairs differ in ink colour, but a rule-based colour split fails, so it has to be learned | Score the true instance masks through the new decoder first (ceiling), then train |
| 10 | Larger context: deeper or pretrained encoder, bigger crops, multi-scale | Grid/text spurious, linking ambiguity | Days | Moderate | Spurious per window |
| 11 | Tracking decoder: follow each curve down the well (dynamic programming over candidate x per row, or min-cost flow over chain ends) | Splits and merges at crossings | Days–week | Moderate–large | `diagnose.py` merged + fragmented |
| 12 | Ensembling, flip TTA, self-training on test images (allowed by the rules) | General | Days | Small–moderate | Both validation sets |

**Don't bother:** tuning the threshold; the colour limit in linking; keeping tiny pieces (`MIN_LINK` 5: 0.405); shorter link gaps (`GAP_MAX` 300: 0.409); splitting curve pixels by hue before skeletonising (true masks 0.637 → 0.409, model 0.408 → 0.333: it shreds curves at anti-aliased edges and crossings and recovers no hidden curve); filtering *pieces* of curves by shape (−0.065, it removes real spikes); filtering whole flat curves and straight vertical lines (+0.009 alone, but +0.001 on top of `MIN_TRACK` 1,200, which already removes them). **Stage 4's colour term as it stands** (`Terms.gamma_c`, Euclidean RGB distance from the start blob's median ink): a global $\gamma_c = 0.01$ costs $-0.066 \pm 0.036$ on the 24 bilevel/palette wells (palette $-0.131$ on 12), and gating it to RGB and RGBA leaves only $+0.015 \pm 0.014$ on all 84 — real but under 2 SE. See [stages/4-path-finder.md](stages/4-path-finder.md) for the diagnosis: the distance conflates brightness with hue, so it penalises a curve's own anti-aliased and overprinted pixels and the trace dies.

### Item 9's gate: **the answer is no**

Stage 3 made item 9 conditional -- *"after the first stage 4, if its errors are mostly same-colour, same-style
swaps"*. Stage 4 is done, so the gate was measured: the metric's own matching, replicated to name which labelled
curves went unpaired, over 13,151 curve-windows on all 84 b12 wells.

| Of the 5,255 missed curve-windows | share |
|---|---|
| not overlapped at all | 26.3 % |
| overlapped by ink of a **different** colour | **56.1 %** |
| overlapped by ink of the **same** colour | **17.6 %** |

Stable for "same ink" thresholds from 20 to 90 RGB units. **Item 9 addresses 18 % of the loss**, so it is not worth
days to a week; it is dropped, not disproved.

Two findings behind that, both of which revise this table's reasoning:

* **Overlap is still the whole problem, and colour barely changes it.** Missed rate by situation: 17.4 % not
  overlapped, 73.4 % different-ink overlap, 76.7 % same-ink overlap. Overlap quadruples the miss rate whether or
  not the curves look alike, so the decoder is not failing for want of a way to *tell them apart*.
* **Overlapping curves are not co-incident.** Only 0.2 % of them (one curve in 84 wells) run under 1.5 px apart;
  86.5 % are 2.5-4 px apart, median 2.78 px, and 81 % of the overlap misses are in that band. Almost none are brief
  crossings: 72 % of all misses are curves running alongside for a third of their length or more.

A thinner mask target (item 8) does **not** follow from that second point, which was the obvious next thought:
ink is a median 4 px wide ([DATA_FORMAT](DATA_FORMAT.md#curves-the-labels-polylines)), so two strokes 2.8 px apart leave no background
between them and **no binary mask of any width separates them**. What remains is the ink colour, which 76 % of the
merged pairs differ in -- the signal the rejected colour term was reaching for and spent on brightness instead. See
[stage 4](stages/4-path-finder.md#results-the-colour-term) for that diagnosis and `colour_cost` in
`src/rogii/decode/candidates.py` for the brightness-invariant replacement.

## 5. Open questions and what was not verified

* **Why do short wells split curves so much more?** Measured that they do (see the table), not why: older scan styles, denser grids and dashed lines are guesses.
* **Do test bilevel and palette scans behave like b12's?** Checked only their colour content (same: 2 colours;
  ~23 colours), not the layout or the scores.
* **How much does more training data help?** Not measured here; the organisers say it helps clearly.
* **Absolute numbers will shift** with the organisers' 500-well model (≈ 0.42 public). The relative findings should hold.
* **Nothing here was checked against the leaderboard.** The test estimates (≈ 0.38 baseline, ≈ 0.45 with
  `MIN_TRACK` 2,400) reweight b12 results by scan type. `MIN_TRACK` was chosen on these same 84 wells; it improved
  every well that changed, but confirm it with one submission.
* **Why bilevel curves split into many pieces** (3.5 extra pieces per window) is a hypothesis: grid contacts move a
  piece's top/bottom pixel away from where the curve continues. Not verified.
* **Joining a curve's pieces** was tried only on the submitted curves: the gap is dropped when the next piece in the
  list starts within 10 px of where the last one ended, so pieces stored out of order along the curve stay apart. Built
  into `postprocess.py`, ordering chains along the curve should do better; 10 px was picked on these same wells, and
  25 px gains more but makes 9 of 60 wells worse. Confirm with `scripts/pp_sweep.py` and one submission.
* **Same-ink overlaps** (21 % of overlapping pairs) need line style (solid, dashed, dotted) to separate. Untested.
* **Faint lines and colour fills** were not studied on the test set.

## Experiment log

All on the 60 b12 validation wells with the cached `baseline_b01_132w` maps, unless the row says otherwise.
Per-window means as in `scripts/validate.py`.

| Experiment | Score | Pairs | Missed | Spurious |
|---|---|---|---|---|
| Baseline (threshold 0.15) | 0.408 | 1.80 | 2.46 | 2.87 |
| True masks through the same post-processing (ceiling) | 0.637 | 1.91 | 2.35 | 0.28 |
| Threshold 0.08 / 0.25 / 0.35 / 0.5 | 0.410 / 0.407 / 0.406 / 0.401 | 1.80–1.82 | 2.43–2.46 | 2.63–3.63 |
| No linking | 0.369 | 1.63 | 2.62 | 3.74 |
| No colour limit in linking | 0.408 | 1.80 | 2.46 | 2.85 |
| `MIN_TRACK` 300 / 600 / 1,200 | 0.425 / 0.437 / 0.450 | 1.78–1.80 | 2.46–2.47 | 2.39 / 2.07 / 1.76 |
| **`MIN_TRACK` 2,400** | **0.459** | 1.74 | 2.52 | 1.42 |
| `MIN_TRACK` 5,000 | 0.457 | 1.64 | 2.62 | 1.04 |
| `MIN_LINK` 5 (keep tiny pieces, e.g. dots) | 0.405 | 1.80 | 2.46 | 2.99 |
| `GAP_MAX` 300 (shorter links) | 0.409 | 1.78 | 2.48 | 2.84 |
| Split curve pixels by hue (7 groups), true masks | 0.409 | 1.79 | 2.47 | 6.25 |
| Split curve pixels by hue (7 groups), model | 0.333 | 1.70 | 2.56 | 6.56 |
| Drop whole flat curves (≤ 60 px) + straight vertical lines | 0.416 (0.450 with `MIN_TRACK` 1,200) | | | |
| 24 bilevel/palette b12 wells, model | 0.330 | 1.69 | 1.80 | 8.38 |
| Same 24 wells, true masks | 0.717 | 2.00 | 1.50 | 0.26 |
| Join a curve's pieces when one ends within 3 / **10** / 25 px of the next (drop the `null`), on the submitted curves | 0.428 / **0.498** / 0.513 | | | |
| Join every piece of a curve (no gaps at all) | 0.490 (38 wells better, 22 worse) | | | |
| `MIN_TRACK` 2,400, then join within 3 / **10** / 25 px | 0.483 / **0.561** / 0.580 | | | |
| Same 24 wells, `MIN_TRACK` 300 / 1,200 / **2,400** / 5,000 | 0.356 / 0.402 / **0.422** / 0.430 | 1.52–1.69 | 1.80–1.98 | 6.25 → 1.49 |
| Same 24 wells, join within 10 px: model / `MIN_TRACK` 2,400 | 0.378 / 0.489 | | | |
| All 84 b12 wells (the viewer's set), model: all / RGB (53) / bilevel (17) / palette (14) | 0.385 / 0.421 / 0.367 / 0.273 | 1.77 | 2.27 | 4.44 |
| Same 84 wells, `MIN_TRACK` 2,400 | 0.449 / 0.467 / 0.506 / 0.310 | 1.72 | 2.32 | 1.68 |
| Light model (6 epochs, 132 b01 wells), raw scans: 60 val / 24 bilevel/palette / all 84 | 0.361 / 0.244 / 0.328 | | | 7.30 |
| Same light model on cleaned scans (stage 1): 60 val / 24 bilevel/palette / all 84; bilevel only +0.073 | 0.368 / 0.269 / 0.340 | | | 6.17 |
| Both light models with `MIN_TRACK` 2,400, all 84: raw / cleaned | 0.392 / 0.410 | 1.68 / 1.74 | 2.36 / 2.30 | 2.43 / 2.21 |
| Organisers' weights (`asimandia/rogii-baseline-unet-2gpu-local`), baseline post-processing | 0.432 | 1.84 | 2.42 | 2.48 |
| Same, `MIN_TRACK` 2,400 / `JOIN_PX` 10 (built into `postprocess.py`) / both | 0.476 / 0.528 / **0.584** | 1.79 / 2.07 / 2.01 | 2.47 / 2.19 / 2.25 | 1.11 / 2.53 / 0.91 |
| Same, both + `MIN_TRACK_PER_ROW` 0.125 / 0.25 (cut capped at 1/8 or 1/4 of the well height) | 0.582 / **0.584** | | | |
| Same 24 bilevel/palette wells, organisers' weights: baseline / `MIN_TRACK` 2,400 / `JOIN_PX` 10 / both + 0.25 | 0.401 / 0.489 / 0.450 / **0.554** | 1.89 / 1.85 / 2.07 / 2.04 | 1.60 / 1.65 / 1.42 / 1.46 | 3.88 / 1.66 / 3.84 / 1.57 |
| True masks redrawn from the polylines (3 px, so overlapped curves are drawn), `MIN_TRACK` 2,400 + `JOIN_PX` 10 + `MIN_TRACK_PER_ROW` 0.25: 60 val / 24 bilevel-palette (the ceiling of this decoder for stage 4) | **0.678** / **0.736** | 1.92 / 1.95 | 2.34 / 1.54 | 0.14 / 0.10 |
| Stage 4 path finder (`src/rogii/decode/`, Viterbi tracing per start, curve map only, `alpha_ink` 0.9), r18_v2 maps: 60 val / 24 bilevel-palette (current decoder on the same maps: 0.606 / 0.612; change $+0.034 \pm 0.018$ / $+0.111 \pm 0.028$; test-mix weighted $+0.049$ / $+0.112$; worse on 6 of 7 RGBA wells) | **0.640** / **0.723** | 2.45 / 2.41 | 1.81 / 1.08 | 0.86 / 0.41 |
| Same + spike detours (each row's sideways ink run added back; RGBA-style curves shoot sideways and return within a row or two): 60 val / 24 bilevel-palette (change vs the current decoder $+0.088 \pm 0.016$ / $+0.122 \pm 0.029$, 48/12 and 21/3 wells better; every scan mode ahead) | **0.694** / **0.733** | 2.54 / 2.41 | 1.72 / 1.08 | 0.77 / 0.44 |
| Same + the colour term, $\gamma_c = 0.01$ (global): 60 val / 24 bilevel-palette (change vs spike detours $+0.014 \pm 0.021$ / $-0.066 \pm 0.036$, 36/19 and 2/10 wells better; by mode RGB $+0.022$ (46), RGBA $+0.038$ (7), **palette $-0.131$ (12)**, bilevel 0 (off by design); **rejected**) | 0.708 / 0.668 | 2.55 / 2.33 | 1.71 / 1.17 | 0.62 / 0.87 |
| Same + the colour term on RGB and RGBA only (palette and bilevel wells decode unchanged, so this is exact, not estimated): 60 val / 24 bilevel-palette (change $+0.021 \pm 0.019$ / $0.000$, 36/17 wells better, all 84 $0.705 \to 0.721$, $+0.015 \pm 0.014$; **under the 2 SE gate, not adopted**) | 0.716 / 0.733 | — | — | — |
| Same + the direction term, $\alpha = 0.4$ (**adopted as the default**): 60 val / 24 bilevel-palette (change vs spike detours $+0.009 \pm 0.003$ / $+0.016 \pm 0.006$, 45/15 and 20/4 wells better; all 84 $0.705 \to 0.716$, $+0.011 \pm 0.003$, 65/19, test-mix weighted $+0.011$; by mode bilevel $+0.020$ (17), palette $+0.014$ (14), RGB $+0.009$ (46), RGBA $-0.002$ (7); flat from $\alpha = 0.4$ to $0.8$) | **0.703** / **0.749** | 2.58 / 2.47 | 1.68 / 1.02 | 0.80 / 0.46 |

Where the baseline's score goes (`scripts/diagnose.py`): labelled curve-windows are matched 43 %, merged into a
prediction matched to another curve 26 %, not covered 23 %, covered but mixed with other ink 6 %, split with no
piece big enough 2 %. Predicted curves: matched 47 %, extra piece on a labelled curve 24 %, other off-label ink 18 %,
flat 7 %, straight vertical 6 %. Without any spurious curve the score would be 0.522; with perfect F on every pair, 0.498.
