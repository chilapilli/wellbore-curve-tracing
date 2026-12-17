# Stage 5: choose curves

[← Architecture](../ARCHITECTURE.md) · [All stages](README.md)

## Run it

**Status: OFF.** Built and measured, not used in the pipeline. Submissions choose curves with stage 4's
`MIN_TRACK` rule; stage 5 runs only when `predict_test.py` is given `--select`. On the 84 b12 wells, cross-validated
by well, it beats the rule by $+0.0087 \pm 0.0048$ on the 60 val wells and $+0.0080 \pm 0.0042$ on the 24
bilevel/palette wells: just under the gain gate (at least $+0.01$ and 2 SE on both sets). See
[Results](#results).

**Decision: leave it off and revisit when the maps change.** It must be retrained for any new stage 3
model anyway, and fold models of the next U-Net (b01–b11) would give out-of-fold candidates on thousands of wells,
the training set it was designed for: then run `build`, `cv`, `fit` and decide again. Its gain is all fewer spurious
curves; the score is lost mostly to missed curves, which it cannot recover, so effort goes there first.

**Requirements.** See [Setup for every stage](README.md#setup-for-every-stage) for Python and the data folder. Also
LightGBM (in `requirements.txt`), to train only: prediction reads the saved trees with NumPy (see
[LightGBM and torch](#lightgbm-and-torch-in-one-process)).

**Data.** The same as [stage 4](4-path-finder.md#run-it): `r18_v2` probability maps (`outputs/probs_unet3_r18_v2/`),
direction and style maps (`outputs/unet/r18_v2/maps/`), the stage 2 track files, the b12 scans,
`train_curves_b12.csv` for labels, and `outputs/analysis/gap_stats.json` (`python scripts/gap_stats.py`; without it
the decoder silently uses default gap costs).

```bash
python scripts/select_curves.py build pool_r18_v2 --procs 3      # trace + features + labels, 84 wells, ~60 min
python scripts/select_curves.py cv pool_r18_v2                   # out-of-fold scores, threshold sweep, scoring
python scripts/select_curves.py fit pool_r18_v2 --out checkpoints/select_r18_v2.txt
python scripts/predict_test.py --n 100 --select checkpoints/select_r18_v2.txt --out outputs/submissions/test100_s5
```

`build` caches each well in `outputs/select/<NAME>/wells/<id>.pkl` (about 300 MB for 84 wells) and drops the cache
when the decoder, `features.py` or `labels.py` change. `cv` writes `outputs/analysis/select_<NAME>/` (`per_well.csv`,
`submission_val.csv` in `decode_sweep.py`'s shapes, so `compare_runs.py`, `diagnose.py` and the viewer read them;
`oof.csv` with every candidate's features, label and out-of-fold score) and a line in `outputs/analysis/results.txt`.
`--set num_leaves=15 ...` overrides LightGBM settings, `--thrs` the thresholds swept, `--tag` names the variant.

## How it works

**Purpose.** From the many candidates, keep the curves annotators would have traced and drop the rest. Every extra
curve inside the zone costs as much as a missed one.

**Inputs → outputs.**

* Candidate polylines with features (one table row per candidate: float32 columns).
* → chosen polylines, at most 300 per well, plus a keep score in 0–1 for each.

**Method.** As planned, with the changes marked **Built:**.

* **Candidates.** **Built:** stage 4 traces exactly as before (`trace_well`), and `candidate_pool` keeps every trace
  of at least 200 "on" rows that is not a repeat of a longer one, instead of only those past `MIN_TRACK`. A repeat is
  judged against longer traces only, so stage 4's curves are exactly the pool's candidates with `stage4` set (checked
  on real wells and in `tests/test_select.py`), and the comparison with the rule uses the same candidates.
* **Labels for training.** Run stages 1–4 on training wells, using fold models so that the network's confidence is no
  better than on test (*out-of-fold*). **Built:** there are no fold models, and b04–b11 have masks but no scans on
  disk. `r18_v2` never saw b12, so its maps of the 84 b12 wells are already out-of-sample: those are the training
  wells, and the model is cross-validated by well (5 folds, stratified by scan mode), so every well is scored by a
  model that never saw it. Then match each candidate to the labelled curves with the metric's own rule: per
  1,600-row window, Hungarian, $F \ge 0.5$ at 4 px. Reuse `viewer/errors.py` (`classify_window`), which already does
  this. A candidate is **keep** if it is paired in most of the windows it spans, otherwise **drop**. **Built:** in at
  least half: a pair adds its $F \approx 0.8$ to a window's numerator where a spurious curve adds only $\tfrac{1}{2}$
  to its denominator, so a two-window curve paired in one is worth keeping. Candidates
  entirely outside the zone get no label and are left out of training, because nobody annotated there.
* **Features:**
  * length;
  * mean and lowest mask confidence;
  * colour spread along the curve;
  * number and total length of gaps;
  * wiggle (mean sideways movement per row);
  * distance to the nearest grid line;
  * overlap with other candidates;
  * style;
  * track width and position.

  There is no zone at test time, so the model must learn where annotators work.
* **Model.** LightGBM, a gradient-boosted tree model that is fast and handles mixed features well. **Built:**
  early stopping on a fifth of the *training* wells, not on the scored fold (on b12 that fold is also the validation
  set, so stopping on it would leak). The final model trains on all 84 wells for the median best round (81).
* **Selection.** Greedy: highest score first. Skip a candidate that mostly overlaps one already picked (≥ 80 % of it
  within 4 px) **with the same style**. Stop below a score threshold or at 300 curves. **Built:** the style is the
  most likely of solid, dashed and dotted along the curve; then the lowest-scored curves are dropped while the well
  is over the metric's point limit.
* **Rules applied before the model:**
  * drop dead-straight vertical traces (x standard deviation < 3 px over ≥ 100 rows: grid lines and borders);
  * drop flat traces (≤ 30 px tall: text, grid);
  * drop very short traces.

  Rules act on **whole candidates only**: filtering *pieces* by shape removed real spikes and cost 0.065.

**Key parameters.**

| Parameter | Start |
|---|---|
| LightGBM | 255 leaves, learning rate 0.05, early stopping on the fold |
| Keep threshold | 0.5, then tune for the best score (not for accuracy) |
| Overlap limit for the greedy step | 80 % within 4 px |
| Shortest candidate kept | the stage 0 value (`MIN_TRACK` 2,400 skeleton px ≈ 2,400 px of curve), then let the model decide |

**How we test it.**

* Out-of-fold AUC (how well the keep score ranks keep above drop).
* More importantly, the validation score against the simple `MIN_TRACK` rule (+0.052 on its own), and "spurious per
  window" from `scripts/diagnose.py`: 2.87 for the baseline, 1.42 with `MIN_TRACK` 2,400.

**Status: built, OFF.** Modules: `src/rogii/select/features.py`, `labels.py`,
`train_ranker.py`, `choose.py`; `candidate_pool` in `src/rogii/decode/candidates.py`; `scripts/select_curves.py`;
`predict_test.py --select`. Tests: `tests/test_select.py`.

## Results

84 b12 wells, `r18_v2` maps, stage 4's defaults. 4,487 candidates (53 a well); 3,060 with a label (17 % keep); 263
dropped by the straight-line rule, none by the flat rule. The stage 4 rule on the pool gives 0.7032 / 0.7491, the
stage 4 numbers exactly (and `decode_sweep.py` gave 0.7163 on all 84 independently).

**Ranking.** Out-of-fold AUC 0.935, against 0.931 for the length alone (stage 4's rule as a score). Length is still
the main feature (`n_on` 34 % of the gain, then span, points, mean $p$, the stage 4 flag).

**Threshold** (out-of-fold scores, 255 leaves):

| Threshold | val60 | bp24 | all 84 | missed/window | spurious/window | curves/well |
|---|---|---|---|---|---|---|
| stage 4 rule | 0.7032 | 0.7491 | 0.7163 | 1.49 | 0.70 | 8 |
| 0.30 | 0.7075 | 0.7553 | 0.7212 | 1.50 | 0.62 | 7.7 |
| **0.40** | **0.7119** | **0.7570** | **0.7248** | 1.52 | 0.54 | 6.7 |
| 0.50 | 0.7102 | 0.7520 | 0.7221 | 1.57 | 0.49 | 6.0 |
| 0.60 | 0.7111 | 0.7413 | 0.7197 | 1.62 | 0.43 | 5.2 |
| 0.80 | 0.6924 | 0.6916 | 0.6922 | 1.90 | 0.29 | 3.7 |

**Against the rule at 0.40** (paired by well; wells better/worse):

| Set | Change |
|---|---|
| val60 | $+0.0087 \pm 0.0048$ (26/11), 1.8 SE |
| bp24 | $+0.0080 \pm 0.0042$ (8/5), 1.9 SE |
| all 84 | $+0.0085 \pm 0.0036$ (34/16), 2.4 SE |
| by mode | bilevel $+0.004 \pm 0.004$ (4/2), palette $+0.011 \pm 0.006$ (6/3), RGB $+0.004 \pm 0.003$ (20/11), RGBA $+0.045 \pm 0.034$ (4/0) |

The threshold was picked on the same 84 wells (best of 17), which flatters it a little, though 0.30–0.50 all gain.
The gain is all in **spurious** curves (0.70 → 0.54 a window); **missed** rises slightly (1.49 → 1.52). The short
candidates the rule drops almost never help, so stage 5 works as a better junk filter, not a recovery of missed
curves. Smaller trees (15 leaves, 40 per leaf) gave val60 $+0.013 \pm 0.008$ but bp24 $+0.004 \pm 0.008$ at
threshold 0.50: noisier, not better. Not tuned further, because the 84 wells are both training and validation here.

**Verdict.** Positive on both sets and in every scan mode, but under the gate on both sets: **off**. `predict_test.py` keeps the rule unless `--select` is given. `checkpoints/select_r18_v2.txt` is trained on
all 84 b12 wells, so any later b12 score of it is in-sample.

### LightGBM and torch in one process

LightGBM and torch each load their own `libomp`, and on macOS a process holding both aborts (`OMP: Error #15`),
whichever loads first. Stage 6 runs the U-Net and the selection in one process, so prediction never imports LightGBM:
`fit` also saves the trees as JSON (`<model>.trees.json`), and `train_ranker.Forest` evaluates them in NumPy (identical
to LightGBM's scores on all 4,487 candidates, NaN included; tested). LightGBM is imported only inside `train`.

**To do.**

- [x] Keep/drop labels with the metric's matching; features; LightGBM.
- [x] Greedy selection; compare with the `MIN_TRACK` rule on both validation sets: $+0.009$ / $+0.008$, under the
      gate ([Results](#results)).
- [x] Features from the stage 2 tracks: the share of a candidate outside the tracks, its distance to a track border.
- [ ] More wells, which is what the gate needs: the 36 b01–b03 wells `r18_v2` held out are out-of-sample too (maps,
      tracks, then `build --ids`), and with fold models b01–b03 (about 1,500 wells) could give real out-of-fold
      candidates. Training on b01–b11 also frees b12 to be a clean test again.
- [ ] Recover missed curves, not just drop junk: stage 5 cannot choose a curve stage 4 never traced. Measure how
      many missed labelled curves have any candidate in the pool (`oof.csv` with `diagnose.py`) before adding
      features.
- [ ] Candidates from several models' maps (the models pair different curves: one of 5 pairs 56 % of labelled
      curves, the best alone 48.5 %), with this stage choosing; averaging the maps instead lost 0.007–0.017
      ([stage 3](3-unet.md#model-complementarity-map-averaging-and-the-track-filter)).
