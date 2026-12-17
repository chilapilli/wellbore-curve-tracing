# Stage 3: U-Net with three outputs

[← Architecture](../ARCHITECTURE.md) · [All stages](README.md)

## Run it

**Status: done; the submitted model is `r18_v2`.** The six-output U-Net of this page is built in
`pipeline/unet/`, trained on crops streamed from whole scans with targets drawn from the polylines. **The model
stage 4 builds on is `checkpoints/unet3_r18_v2.pt`** (ResNet18, b01–b03 on the mixed input, gap weight, style on
curve pixels): 0.606 on the 60 val wells and 0.612 on the 24 bilevel/palette wells with the best baseline decoder,
against 0.562 and 0.488 for the host's maps. Its maps: masks in `outputs/probs_unet3_r18_v2/`, direction and style
for all 84 b12 val wells in `outputs/unet/r18_v2/maps/`. In the viewer as `unet3_r18_v2` (and `ref_best_decoder`,
`unet3_r18_base`, `unet3_r18_mix`, `unet3_r18_mix3`). Results in the [experiment log](#experiment-log). A ResNet34 on b01–b11 was
tried and lost (0.706 against 0.716 on all 84 wells).

**Requirements.** See [Setup for every stage](README.md#setup-for-every-stage) for Python and the data folder. No new
package: the network is written in plain PyTorch (`segmentation_models_pytorch` is not needed). A GPU: Apple MPS or
NVIDIA CUDA. ImageNet weights are read from torchvision's cache, `~/.cache/torch/hub/checkpoints/`:
`resnet18-f37072fd.pth` or `resnet34-b627a593.pth` (download it once from
`https://download.pytorch.org/models/resnet34-b627a593.pth`). Without them the encoder starts from random weights.

**Data.**

* Scans: **`--images mix:outputs/mixed_v3`, the default**: the cleaned scan for bilevel scans, the
  raw TIFF for the rest ([stage 1](1-cleaning.md)'s decision: a light model on this mix beats all-raw by $+0.017$ on
  the test mix and ties all-cleaned). Also raw (`--images raw`) or all cleaned (`--images outputs/clean_v3`). A bilevel well not cleaned yet falls back to its raw scan. `predict.py` takes
  the same `--images`.
* Labels: the curve CSVs of the training batches and b12, turned into one small `.npz` per well, once
  (`outputs/unet/labels/<batch>/<id>.npz`, about 0.4 MB a well). The mask PNGs are not used.
* Scan modes: `outputs/analysis/data_stats/modes.csv` (from `scripts/data_stats.py`), for oversampling bilevel and
  palette wells and for `mix:`. Wells missing from it count as RGB, so a missing batch's bilevel scans are read raw
  and not oversampled: add each newly downloaded batch with `data_stats.py … --modes-only` first
  ([stage 1, adding more training batches](1-cleaning.md#adding-more-training-batches)).

**Commands** (from the repo root, virtual environment active):

```bash
python -m pipeline.unet.labels b01 b12                                  # label cache, ~25 s a batch
python -m pipeline.unet.labels b02 b03                                  # more batches
python -m pipeline.unet.train --name r18_v2 --batches b01,b02,b03 --gap 6 --gap-w 5 --steps 3000 --epoch-steps 250   # ~1.5 h on the M5 (MPS)
python -m pipeline.unet.predict --ckpt checkpoints/unet3_r18_v2.pt --bp --maps 84 --score
python scripts/compare_runs.py outputs/<reference>/per_well.csv outputs/unet3_r18_base_fixed/per_well.csv
python -m pytest tests/test_unet_targets.py tests/test_unet_model.py
```

* `train` holds out `--hold` 36 wells of the training batches (6 bilevel, 6 palette, seeded) and prints the
  loss and the pixel checks on fixed crops of them every `--epoch-steps` steps. b12 is never used in training.
  Writes `checkpoints/unet3_<name>.pt` (last) and `_best.pt` (lowest held-out loss), and
  `outputs/unet/<name>/log.csv` and `config.json`.
* `predict` writes the mask maps as compressed `.npz` to `outputs/probs_unet3_<name>/` (about 5 MB a well, against
  90 MB as `.npy`); `validate.py`, `pp_sweep.py`, `diagnose.py` and the viewer read both. `--maps K` also saves the
  direction and style maps of the first K wells (0 where $p < 0.15$; about 4 MB a well). Run again, it keeps masks
  already written, so adding maps never changes a scored mask. `--score` runs `scripts/validate.py` with the best decoder settings
  so far (`MIN_TRACK` 2,400, `MIN_TRACK_PER_ROW` 0.25, `JOIN_PX` 10) into `outputs/unet3_<name>_fixed/`.
* Options worth knowing: `--encoder resnet34`, `--out-ch 1` (mask only), `--loss alpha=0 beta=0 gamma=0`,
  `--sigma 1` (blurred mask target), `--width 5`, `--oversample 1`, `--no-augment`, `--max-wells N` (learning curve),
  `--images raw`.

**Extra heads (ResNet34 run `r34_full_e`).** Every flag defaults to the `r18_v2` behaviour. The run:

```bash
python -m pipeline.unet.train --name r34_full_e --encoder resnet34 \
  --batches b01,b02,b03,b04,b05,b06,b07,b08,b09,b10,b11 --images mix:outputs/mixed_v3 --wait-clean \
  --gap 6 --gap-w 5 --full-ch 32 \
  --embed-dim 12 --embed-dv 0.5 --embed-dd 1.5 --embed-window 512 --embed-neighbour-px 15 --embed-neighbour-w 3.0 \
  --embed-exclude-overlap --embed-w 0.25 --mult-head --mult-px 3 --mult-w 0.5 \
  --cldice 0 --skel-recall 0.5 --skel-tube 1 --ema 0.999 --seed 0 \
  --bs 16 --accum 4 --steps 8000 --epoch-steps 400
python -m pipeline.unet.predict --ckpt checkpoints/unet3_r34_full_e_ema.pt --bp --maps 84 --score
```

* **Outputs** (logit channels): 0–5 as before, 6 multiplicity, 7–18 the embedding. The stage 4 decoder reads
  channels 0–5 only, so it runs on the new maps unchanged.
* **Extra targets** (`targets.draw(extras=True)`, channels 7–9):
  * the instance id of each curve in the crop, set to $-1$ where two curves' lines overlap;
  * multiplicity, which is 1 on a curve pixel within `--mult-px` of another curve's line;
  * the skeleton, a 1 px centre line.
* **Embedding loss** (De Brabandere et al., 2017), computed in each 512 px crop, which is the window. It pulls each
  pixel to within $\delta_v$ of its curve's mean $\mu_c$. It pushes the means of two curves at least $2\delta_d$
  apart, with weight 3 when the two curves come within 15 px of each other. Overlap pixels are left out of the pull
  term, and at most 4,096 curve pixels are sampled per crop:

```math
L_{\text{emb}} = \frac{1}{K}\sum_c \overline{\left[\lVert \mu_c - e_i \rVert - \delta_v\right]_+^2}
+ \frac{\sum_{a \ne b} w_{ab}\left[2\delta_d - \lVert \mu_a - \mu_b \rVert\right]_+^2}{\sum_{a \ne b} w_{ab}}
+ 0.001\,\overline{\lVert \mu_c \rVert}
```

* **Other losses.** Skeleton Recall, $1 - \frac{\sum p\,S}{\sum S}$ over the centre lines $S$, replaces clDice. It
  is cheaper on MPS: 0.52 s against 0.61 s for a pass of 4 crops. The multiplicity head uses BCE with positive weight
  4, over the loss weight.
* **Gate numbers in the held-out check:** `f1_mult`, and `emb_sep`, the share of neighbouring curve pairs whose means
  are more than $\delta_d$ apart (the gate needs at least 0.80). `--ema 0.999` also saves `_ema.pt` and logs `ema_*`.
* **Maps** (`predict --maps K`, for a checkpoint with these heads):
  * `mult` is $(H, W)$ uint8, $255\,p$;
  * the embedding is stored sparse, only where $p \ge 0.15$: `emb_idx` holds flat indices $y W + x$ (sorted) and
    `emb` the $(N, 12)$ float16 values;
  * `predict_maps(..., heads=…)` returns them as a 4th value.
* **`--wait-clean`**: bilevel wells whose cleaned PNG is not written yet are skipped until it is, never read raw.
* **Batching:** 16 crops a step run as 4 passes of 4 (`--accum 4`), because 16 at once on MPS was 9 times slower
  while the M5 was short of memory.
* **Not in this run:**
  * a softmax style head, because per-curve style becomes the Phase 3 classifier;
  * the converted-scan cache, for lack of time; bilevel and palette scans still come from augmentation.

**Code** (`pipeline/unet/`):

| File | What it does |
|---|---|
| `targets.py` | Label cache; draws the 7 target channels for a crop (mask, direction, 3 styles, loss weight); per-curve style from the ink |
| `augment.py` | Scan-type augmentation: bilevel, palette, grey, hue, tone, noise |
| `data.py` | Well table, crop sampling, the streaming `CropStream` (shuffle buffer), fixed held-out crops |
| `net.py` | ResNet18/34 encoder (torchvision layout, loads its ImageNet weights) + U-Net decoder with a full-resolution skip |
| `losses.py` | $\mathrm{BCE}_w$ + Dice + clDice + direction + style, all masked by the loss weight |
| `metrics.py` | Pixel checks: mask AP and F1, mean angle error, style F1 |
| `train.py`, `predict.py`, `labels.py` | Command-line steps |

## How it works

**Purpose.** For every pixel, say how likely it is to be curve ink, which way the line runs, and in what style it is
drawn. This is the evidence the path finder needs to keep to one curve at crossings and bundles.

**Inputs → outputs.**

* **Training input**: crops (B, 3, 512, 512) float32, values 0–1, cut from whole scans: the cleaned PNG for bilevel
  scans, the raw TIFF otherwise (`--images mix:outputs/mixed_v3`).
* **Inference input** (what the finished model is given): the whole scan, cut into 1,024 × 1,024 tiles with 64 px of
  context on every side (white beyond the scan's edge), so (B, 3, 1,152, 1,152). Only each tile's middle 1,024 ×
  1,024 is kept, so tile edges never show in the maps.
* **Output**: logits (B, 6, h, w) float32: one raw score per channel per pixel. A *logit* is any real number;
  *sigmoid* turns it into a probability 0–1, *tanh* into a value −1 to 1.
* **Saved** (`predict.py`): the mask as `outputs/probs_unet3_<run>/<id>.npz` (key `p`); direction and style with
  `--maps K` as `outputs/unet/<run>/maps/<id>.npz` (keys `dir`, `style`), set to 0 where $p < 0.15$ (they mean
  nothing off the curves, and zeros compress: about 4 MB a well instead of about 320 MB).

| Channel | Name | What it says for each pixel | Output → saved as | Target in training (from the labelled polylines) | Loss |
|---|---|---|---|---|---|
| 0 | Curve mask $p$ | How likely the pixel is curve ink | sigmoid → (H, W) uint8, $255\,p$ | 1 on a 3 px line drawn through every labelled curve (never across a `null` gap), 0 elsewhere. Drawn from the polylines, not the given PNG masks, so curves hidden under other curves count too | BCE (positives weighted 4, the gap between two curves 5), Dice and clDice, inside the loss weight (channel 6 of the target: the zone and 6 px around each labelled line) |
| 1 | Direction $\cos 2\theta$ | Which way the line runs: $\theta$ is the angle from the vertical | tanh → (H, W) int8, $127 \cos 2\theta$ | Per polyline segment from its $(\Delta x, \Delta y)$: $\cos 2\theta = \frac{\Delta y^2 - \Delta x^2}{\Delta x^2 + \Delta y^2}$; averaged where curves overlap | Squared error, on curve pixels only |
| 2 | Direction $\sin 2\theta$ | (the other half of the direction) | tanh → int8, $127 \sin 2\theta$ | $\sin 2\theta = \frac{2\,\Delta x\,\Delta y}{\Delta x^2 + \Delta y^2}$. Doubling the angle makes up and down the same (a line has no arrow); a flip left-right or up-down negates it | as channel 1 |
| 3 | Solid | The curve here is drawn as a solid line | sigmoid → (H, W, 3) uint8, $255\,p$, first | 1 on the curve's line if its style is solid | BCE on curve pixels only |
| 4 | Dashed | …as a dashed line | second | 1 if dashed (weighted 2 ×: rare) | as channel 3 |
| 5 | Dotted | …as a dotted line | third | 1 if dotted (weighted 4 ×: rarer) | as channel 3 |

* **How each curve's style is found** (the labels do not say it): walk along the labelled polyline in 1 px steps
  and look for ink up to 2 px either side, across the line only (darkest channel at least 100 below white). If at
  least 90 % of the steps find ink, the curve is solid; otherwise the median run of inked steps decides: up to 8 px
  is dotted, longer is dashed. Read from the scan the network is trained on, cached per well. On 12 b12 wells: 80 %
  solid, 17 % dashed, 3 % dotted. Solid against not solid is reliable; dashed against dotted is not yet (held-out F1
  0.14 and 0.38, but 0.65 for "broken", either of the two).
* Styles are separate yes/no channels, not one choice of three, because a pixel where a solid and a dashed curve
  overlap is both.
* **Colour is not a network output.** The ink colour is in the scan itself, so stage 4 reads it there along each
  path ($\gamma_c$ in [stage 4](4-path-finder.md)). It is a strong hint: only 13 % of overlapping curve pairs share an
  ink colour. It is missing on bilevel scans (black only) and coarse on palette scans, and where two curves overlap
  the pixel shows only the top one. A colour output (each curve's own ink colour, filled in across dash gaps and
  faint stretches) is an option if stage 4 shows the raw scan colour is too noisy.

**Method.**

* **Model.** `segmentation_models_pytorch.Unet` with a ResNet34 *encoder* (the first half of the network, pretrained
  on ImageNet photos) and 6 output channels. Try HRNet later, but only if spikes come out smeared (HRNet keeps
  full-resolution features throughout). The baseline's own U-Net sees only about 37 px around each pixel. A pretrained
  ResNet34 sees much further, which helps tell curves from grid lines and text.
* **Targets, drawn from the training polylines.** Use the polylines, not the PNG masks: the PNG hides overlapped curves
  and skips curve numbers in 5 % of wells. The module `src/rogii/targets.py` is not started.
  * (a) **Mask:** each curve is drawn as a 3–5 px line, then blurred a little (Gaussian, $\sigma \approx 1$), giving a
    soft 0–1 target. Lines are not drawn across `null` gaps. Pixels outside the zone get weight 0 in the loss, because
    real but unlabelled curves live there.
  * (b) **Direction:** $\theta$ is the angle of the polyline segment from the vertical. The target $(\cos 2\theta,
    \sin 2\theta)$ uses the *doubled* angle, so a line read upwards or downwards gives the same value (a line has no
    arrow). A vertical line gives $(1, 0)$ and a horizontal one $(-1, 0)$. Where curves overlap, average their vectors;
    the vector gets shorter where they disagree, which itself flags a crossing.
  * (c) **Style:** the labels do not say the style, so it is derived for each curve from the scan. Read the ink along
    the polyline: if ink covers ≥ 90 % of it, the curve is solid. Otherwise, short ink runs (about a line width) mean
    dotted and longer runs mean dashed. Each style is its own yes/no channel, because a pixel where a solid and a dashed
    curve overlap is both.
* **Loss** (what training minimises):

```math
\mathcal{L} = \mathrm{BCE}_{w}(m) + \mathrm{Dice}(m) + \alpha\,\mathrm{clDice}(m)
+ \beta\,\frac{\sum_i y_i\,\lVert \hat d_i - d_i \rVert^2}{\sum_i y_i}
+ \gamma\,\mathrm{BCE}(s)
```

  * $\mathrm{BCE}_w$ is binary cross-entropy, with weight $w$ on curve pixels because they are only 0.7 % of all
    pixels.
  * Dice rewards overlap between the predicted and true mask.
  * clDice rewards keeping a line *connected*: it compares soft skeletons, so a break costs more than a slightly fat
    edge.
  * The direction term is a squared error counted only on curve pixels ($y_i = 1$).
  * $s$ are the style channels. Their BCE is counted only on curve pixels too, with the rare styles' positives
    weighted up (see below).
* **Training data.**
  * The 5,498 wells of b01–b11 (b12 stays held out).
  * **Scan-type augmentation**: random bilevel (threshold or dither), palette (≤ 24 colours), greyscale and hue
    changes. Bilevel and palette wells are oversampled 3–4 ×, because the test set has 3–4 × more of them than
    training.
  * Flips. A left-right flip must also negate $\sin 2\theta$.
* **Inference.** Full resolution, no downscaling. Strips overlap by 128 rows: keep each strip's middle and drop 64 rows
  at each inner edge. Average the 5 fold models (masks and styles as probabilities; directions as vectors).
* **Later, only if needed:** an *instance-embedding* output (a vector per pixel that is similar for pixels of the same
  curve), for overlapping curves of the same colour and style. 13 % of overlapping pairs share an ink colour.

**Key parameters.**

| Parameter | Start |
|---|---|
| Encoder | ResNet34, ImageNet weights |
| Crop size, batch | 512 × 512, 16 |
| Mask target width, blur | 3 px, $\sigma = 1$ (try 5 px) |
| Positive weight $w$ | 4 (the baseline's value) |
| Loss weights $\alpha, \beta, \gamma$ | 0.5, 1.0, 0.5 |
| Optimiser | AdamW, learning rate $10^{-3}$ with one-cycle schedule |
| Oversampling of bilevel and palette wells | 3 × |

**How we test it.**

* Pixel-level checks: AP of the mask against the redrawn targets, the mean angle error of the direction on curve
  pixels, and F1 for each style.
* **The real test**: feed the maps to the decoders and score them. Feed them to the baseline decoder (`pp_sweep.py`
  with `PROBS=`) and later to stage 4. Compare scores on both validation sets.

**What the baseline does, and where it differs from the plan above.**

* **Encoder: ResNet18, not ResNet34**, for the first run: only ResNet18's ImageNet weights were on disk and package
  installs were not possible. `--encoder resnet34` builds the planned one; it trains about 25 % slower on the M5
  (6.6 against 8.9 crops/s at 512 px, fp32).
* **Decoder**: as `segmentation_models_pytorch`'s Unet (256-128-64-32-16 channels, nearest upsampling, two 3 × 3
  conv-BN-ReLU per step), plus two 16-channel convolutions on the input as a full-resolution skip, because the
  labelled lines are 3 px wide and the encoder's first features are at half resolution.
* **Targets** (`targets.py`, tested in `tests/test_unet_targets.py`):
  * mask: each curve a 3 px line through its polyline, never across a `null`; no blur in the first run (`--sigma`).
    On 60 crops of 12 b12 wells, 97.8 % of the PNG mask's pixels are in it; it has about 14 % more pixels than
    the PNG, mostly curves the PNG paints over;
  * direction: per polyline segment, $(\cos 2\theta, \sin 2\theta)$ drawn along the 3 px line; averaged where curves
    overlap. Flips negate $\sin 2\theta$;
  * style: per curve, the share of 1 px samples along the polyline with ink within 1 px (darkest channel ≥ 100
    below white). ≥ 0.9 is solid; else a median ink run ≤ 8 px is dotted, longer is dashed. 12 b12 wells: 80 %
    solid, 17 % dashed, 3 % dotted, against 79 % solid in DATA_FORMAT.md. Not yet checked by eye. Overlapping
    curves lend each other ink, so a dashed curve under a solid one reads as solid;
  * loss weight: 1 inside the zone and within 6 px of a labelled line (spikes leave the zone), 0 elsewhere. In the
    early runs (`r18_base`, `r18_mix`, `r18_mix3`) the 6 px band was drawn 3 px wide: `cv_thickness` was
    right only up to 5 px lines;
  * gap weight (`--gap 6 --gap-w 5`, from `r18_v2`): background pixels within 6 px of the lines of two different
    curves get BCE weight 5 instead of 1, so the mask keeps a gap between curves up to 14 px apart (the separation
    weight of the original U-Net). Dice, clDice, direction and style see the weight only as 0 or 1. On 96 b01 crops
    these pixels are 0.7 % of the weighted pixels.
* **Crops** (`data.py`): 512 × 512, 32 per well load, 70 % centred near a random labelled vertex, 30 % at a random
  place in a zone rectangle. Bilevel and palette wells are drawn 3 × as often. Workers stream crops through a
  96-crop shuffle buffer; nothing is cached to disk.
* **Augmentation** (`augment.py`) of colour crops: 20 % bilevel (darkest channel, blur and noise, threshold
  110–200: every ink colour prints black), 20 % palette (12–24 colours, Floyd–Steinberg), 5 % grey; then 30 % hue
  (channels permuted), 30 % tone, 10 % noise. Palette scans get only the last three, bilevel scans nothing. Flips
  left-right and up-down.
* **Loss**: as above with $w = 4$, $\alpha = 0.5$, $\beta = 1$, $\gamma = 0.5$; clDice with 5 soft-skeleton steps.
  Style BCE: on curve pixels only, positive weights 1 / 2 / 4 for solid / dashed / dotted (from `r18_v2`; before,
  it was averaged over every weighted pixel, and dashed and dotted were never predicted: their probability stayed
  under 0.2 on every curve pixel of 6 val wells).
  AdamW, learning rate $10^{-3}$, one-cycle (10 % warm-up), weight decay $10^{-4}$, batch 16, bf16 autocast.
* **Inference** (`predict.py`): 1,024 px tiles with 64 px of context on every side (128 px of overlap between
  neighbours, as planned), one model, no flips.

**To do.**

- [x] `pipeline/unet/targets.py`: mask, direction and style targets from polylines, with a zone weight map
      (unit tests; checked against the PNG masks). Still to check by eye on 20 wells.
- [x] Per-curve style labels from the ink. Still to check 50 curves by eye.
- [x] Six-output U-Net (ResNet18) with scan-type augmentation on cleaned b01; compared with the baseline maps
      ([experiment log](#experiment-log)).
- [x] Style loss on curve pixels only, rare styles weighted up; "broken" (dashed or dotted) F1.
- [x] Where missed curves come from, and the gap weight against fused masks ([below](#where-r18_mix-loses-curves)).
- [x] ResNet34 on b01–b11 (`r34_full_e`): 0.706 against 0.716 on all 84, more spurious curves; not used.
- [x] Jagged curves: a wider full-resolution head (`r18_wide`) does not sharpen them; crops already
      land on them 1.9 × their share, so more oversampling is a weak lever. HRNet is not worth trying for this
      ([below](#jagged-curves-r18_mix)); look at the target width, the positive weight and the decoder instead.
- [ ] Instance-embedding output: after the first stage 4, if its errors are mostly same-colour, same-style swaps
      (see [stage 4's to-do](4-path-finder.md)).
- [ ] Splitting prediction across machines (`predict.py` with a list of well ids and `--shard i/n`): one model takes
      about 9 h for the 1,000 test scans on the M5 (33 s a scan); a second Mac can take a share.
- [ ] Check 50 style labels by eye; if dotted stays unreliable, merge dashed and dotted into "broken".
- [ ] 5 fold models; ensemble at inference.
- [ ] Learning curve on 25 / 50 / 100 % of wells (see [Validation plan](../ARCHITECTURE.md#validation-plan)).

## Experiment log

Scores are Curve-PQ from `tools/metric.py` with the best decoder so far (`curves_from_mask` with `MIN_TRACK` 2,400,
`MIN_TRACK_PER_ROW` 0.25, `JOIN_PX` 10), on the 60 b12 val wells and the 24 bilevel/palette b12 wells, cleaned scans
(`clean_v3`) unless the row says otherwise. From `r18_mix` on, the input is `mix:outputs/mixed_v3`. Pixel checks are on the 144 fixed crops of the 36 held-out b01 wells.

| Run | Training | Steps × batch | val 60 | bilevel/palette 24 | Held-out AP | Angle error | Style F1 solid / dashed / dotted |
|---|---|---|---|---|---|---|---|
| reference: host baseline maps (`probs_baseline_b01_132w`) | host U-Net, 132 b01 wells, raw scans | — | 0.562 | 0.488 | — | — | — |
| `r18_base` (input `clean_v3`) | b01: 464 wells (36 more held out), all scans cleaned | 3,000 × 16 (161 min) | **0.601** | **0.571** | 0.752 | 8.2° | 0.60 / 0 / 0 |
| `r18_mix` (input `mix:outputs/mixed_v3`) | b01: same 464 wells, bilevel cleaned, rest raw | 3,000 × 16 (123 min) | **0.603** | **0.591** | 0.751 | 7.9° | 0.67 / 0 / 0 |
| `r18_mix3` (input mix) | b01–b03: 1,464 wells (36 more held out), bilevel cleaned, rest raw | 3,000 × 16 (70 min) | **0.607** | **0.594** | 0.756 | 8.0° | 0.66 / 0 / 0 |
| `r18_v2` (input mix) | as `r18_mix3`, plus gap weight (`--gap 6 --gap-w 5`), style loss on curve pixels, 6 px near band | 3,000 × 16 (85 min) | **0.606** | **0.612** | 0.749 | 8.2° | 0.93 / 0.14 / 0.38 (broken 0.65)¹ |
| `r18_wide` (input mix) | as `r18_v2`, with `--full-ch 32`: 32 channels in the full-resolution skip and last decoder step, not 16 | 3,000 × 16 (131 min) | 0.608 | 0.589 | 0.751 | 8.1° | 0.93 / 0.05 / 0.42 (broken 0.62) |

`r18_base` against the reference, by scan mode (84 wells, `scripts/compare_runs.py`): bilevel +0.088 ± 0.015 (16 of 17 better), palette +0.088 ± 0.030 (12 of 14), RGB +0.041 ± 0.012 (34 of 46), RGBA −0.041 ± 0.038 (3 of 7); all +0.051 ± 0.010, test-mix weighted +0.054. Spurious curves per window 1.49 → 0.93; missed 2.07 → 2.01. Dashed and dotted are never predicted (F1 0): too few examples at 17 % and 3 %.

`r18_mix` against `r18_base` (84 wells): bilevel +0.006 ± 0.008 (10 of 17 better), palette +0.040 ± 0.027 (7 of 14), RGB −0.003 ± 0.006 (20 of 46), RGBA +0.019 ± 0.055 (3 of 7); all +0.008 ± 0.007, test-mix weighted +0.007. As the light model predicted: a tie overall, palette better, bilevel equal. The held-out pixel checks of the two runs are on different inputs (cleaned vs mix), so compare them only roughly. Decision: train and predict on the mix from here on.

¹ From `r18_v2` on, style F1 is counted on curve pixels only.

`r18_v2` against `r18_mix3` (same wells and steps; 84 b12 wells): bilevel +0.013 ± 0.025 (11 of 17 better), palette
+0.026 ± 0.016 (9 of 14), RGB −0.001 ± 0.007 (23 of 46), RGBA −0.020 ± 0.011 (0 of 7); all 0.608 against 0.603,
+0.005 ± 0.007, test-mix weighted +0.006. Per window: merged 1.72 → 1.68, undetected 0.20 → 0.22, spurious 0.83 →
0.91. The gap weight thins the mask between close curves a little (fused at $p \ge 0.15$, same curve pairs: 4–6 px
apart 88 → 82 %, 6–8 px 58 → 50 %, 8–12 px 41 → 34 %, 12–16 px 17 → 13 %; fill-in around very jagged curves 2.22 →
2.08 px per row), not enough for the baseline decoder to pair more curves. The style head now works: dashed and
dotted are predicted, and "broken" (either) is usable at F1 0.65. **Stage 3 is frozen at `r18_v2`** for stage 4;
the merged curves are left to stage 4's path finder.

`r18_mix3` against `r18_mix` (84 wells): bilevel +0.003 ± 0.012, palette +0.002 ± 0.007, RGB −0.001 ± 0.007, RGBA +0.035 ± 0.024 (7 of 7 better); all +0.004 ± 0.005 (51 of 84), test-mix weighted +0.002. Spurious curves per window 0.89 → 0.83, missed 1.99 → 1.98. Three times the wells at the same 3,000 steps is a tie: each well is loaded about 1 time instead of 3. More data may need more steps; the missed curves are not a data problem (see below). Held-out checks are on a different set of 36 wells, so they compare only roughly.

### Where `r18_mix` loses curves

`scripts/diagnose.py` on `r18_mix` (84 wells, 1,600-row windows): of the labelled curves per window, 2.17 are paired,
**1.71 merged** into a prediction paired with another curve, 0.38 impure, 0.21 undetected and 0.03 fragmented. The
host baseline lost 23 % of its labelled curves as undetected; `r18_mix` loses 4.7 %. Without any spurious curve the
score would be 0.664, and with perfect $F$ on every pair 0.688.

**The network finds the missed curves.** The share of each curve's points with $p \ge 0.15$ is 0.996 for merged,
0.99 for impure and 0.97 for undetected curves. They are lost because they lie next to another curve:

| Outcome | Curve-windows | Median distance to the nearest other labelled curve | Points within 3 px of another curve |
|---|---|---|---|
| Paired | 6,324 | 231 px | 0 % |
| Merged | 4,988 | 2.2 px | 62 % |
| Impure | 1,124 | 5.0 px | 29 % |
| Undetected | 615 | 8.0 px | 9 % |

* **61 % of merged curves are within 4 px of another curve** (median distance): the two lines overlap, and no
  single mask can split them. That is stage 4's job, using direction, style and colour.
* **Most of the rest are 4–40 px apart (11 % are further), and the mask joins them.** The mask is fused (above the threshold all the way across)
  on this share of the points of missed curves with a neighbour 4–16 px away:

| Distance to the other curve | Curve-windows | Fused at $p \ge 0.15$ | at $0.5$ | at $0.8$ |
|---|---|---|---|---|
| 4–6 px | 2,392 | 86 % | 74 % | 62 % |
| 6–8 px | 663 | 55 % | 42 % | 30 % |
| 8–12 px | 1,091 | 39 % | 28 % | 20 % |
| 12–16 px | 125 | 14 % | 9 % | 6 % |

  Two 3 px lines 8–12 px apart leave a 5–9 px gap, yet the mask fills it in 39 % of cases, and 20 % even at
  $p \ge 0.8$. No decoder threshold fixes this: threshold 0.3 scores 0.598 (val 60 0.606, bilevel/palette 0.578)
  and 0.5 scores 0.593 (0.604, 0.566), against 0.600 at 0.15; missed curves per window barely move (1.99, 1.97, 1.95). The fix has to be in training: the gap weight (above), first tried in `r18_v2`.

### Jagged curves (`r18_mix`)

Jaggedness of a labelled curve-window: its mean sideways movement per row, $J = \overline{|x_{y+1} - x_y|}$ (px per
row). Mask fill-in: pixels with $p \ge 0.15$ within 12 px of the curve but more than 3 px from every labelled line,
per row of the curve. Coverage: the share of the curve's 3 px line with $p \ge 0.15$.

| $J$ (px/row) | Curve-windows | Paired | Merged | Median $F$ of the paired | Coverage | Fill-in (px/row) |
|---|---|---|---|---|---|---|
| 0–0.25 | 2,093 | 32 % | 51 % | 0.965 | 0.975 | 0.32 |
| 0.25–0.5 | 3,429 | 30 % | 54 % | 0.964 | 0.986 | 0.24 |
| 0.5–1 | 2,929 | 41 % | 42 % | 0.982 | 0.976 | 0.39 |
| 1–2 | 1,857 | 68 % | 23 % | 0.971 | 0.952 | 0.76 |
| 2–4 | 1,747 | 78 % | 16 % | 0.892 | 0.938 | 1.46 |
| over 4 | 1,091 | 76 % | 11 % | 0.809 | 0.927 | 2.26 |

* **The mask does smear jagged curves**: fill-in grows 7 × from smooth to very jagged, coverage falls from 0.98
  to 0.93 (spike tips lost), and the median $F$ of a paired very jagged curve is 0.81 against 0.96–0.98.
* **But jagged curves are not the ones we miss**: they are paired 76–78 % of the time; smooth curves only 30–32 %
  (half of them are merged, as they run in bundles).
* **What it is worth**: curves with $J > 2$ are 22 % of curve-windows and 35 % of pairs. Raising their $F$ to the
  smooth curves' level would add at most about $\frac{0.75 \times 0.09}{3.7} \approx 0.018$ to the score (0.75
  such pairs per window, $F$ up by 0.09 on average, 3.7 the score's denominator per window). Pairing even a fifth of
  the 1.7 merged curves per window is worth more.
* Not yet split: how much of the lost $F$ is the mask, and how much the decoder's skeleton cutting the corners of a
  filled-in zigzag.

### Model complementarity, map averaging and the track filter

**The models pair different curves.** Per labelled curve-window (13,151 on the 84 b12 wells), the share paired by
one model and not the other, for every pair of the 5 models (host maps `ref`, `r18_base`, `r18_mix`, `r18_mix3`,
`r18_v2`):

| A | B | Only A | Only B | Either |
|---|---|---|---|---|
| `ref` | `r18_v2` | 4.5 % | 5.5 % | 52.9 % |
| `ref` | `r18_mix` | 4.5 % | 5.1 % | 52.6 % |
| `r18_base` | `r18_v2` | 3.6 % | 4.2 % | 52.1 % |
| `r18_mix` | `r18_v2` | 3.2 % | 3.6 % | 51.7 % |
| `r18_mix3` | `r18_v2` | 3.2 % | 3.4 % | 51.7 % |
| `r18_mix` | `r18_mix3` | 2.6 % | 2.8 % | 50.9 % |

Each model alone pairs 47.5–48.5 %; at least one of the 5 pairs 56.3 %, all 5 pair 40.0 %. Of the curves only
`ref` pairs, `r18_v2` merges 70 % into a neighbour.

**Averaging the probability maps does not turn that into score.** Maps averaged pixel by pixel, then the same
decoder (`MIN_TRACK` 2,400, `MIN_TRACK_PER_ROW` 0.25, `JOIN_PX` 10), 84 wells:

| Maps | All 84 | val 60 | bilevel/palette 24 | Against `r18_v2` (0.608) | Spurious per window |
|---|---|---|---|---|---|
| `r18_v2` alone | **0.608** | 0.606 | 0.612 | — | 0.91 |
| 4 U-Nets, equal weights | 0.601 | 0.605 | 0.590 | −0.007 ± 0.006 (palette −0.032) | 0.81 |
| host 30 % + `r18_v2` 70 % | 0.593 | 0.596 | 0.584 | −0.015 ± 0.008 | 1.00 |
| host + `r18_v2`, equal | 0.591 | 0.593 | 0.585 | −0.017 | 1.03 |
| all 5, equal | 0.591 | 0.594 | 0.586 | −0.017 ± 0.009 | 0.90 |

Averaging smooths the maps: fewer spurious curves with the U-Nets alone, but fewer pairs (2.01 against 2.06 per
window), most of all on palette scans. The complementary curves are mostly close neighbours, and an averaged map
joins them more, not less. **Decision: no map-averaging ensemble.** It would also cost one prediction per model:
about 9 h per model for the 1,000 test scans on the M5. Worth trying later only in another form: candidates from
several models' maps, with stage 5 choosing among them ([stage 5](5-choose-curves.md)); or several seeds of one recipe
once stage 4 decodes them.

**Handwriting and other ink between tracks.** Cutting every predicted point more than 25 px outside the stage 2
tracks (`outputs/mixed_v3/train_images_b12/<id>.tracks.json`) from `r18_v2`'s curves: 15.3 % of predicted points
go, but only 0.7 % of labelled points lie there, and the score does not move (0.6065 against 0.6079; dropping whole
curves mostly outside: 0.6063). Inside the scored zone, spurious curves are almost never between tracks: 0.7 % of
the 751 off-label ("other") spurious curve-windows lie mostly outside the tracks + 25 px, about as many as for paired
curves (0.9 %). Most points cut are outside the zone, where the metric ignores them. The spurious curves that cost
score lie inside tracks. So: no hard filter and no handwriting network for now; the track borders go into stage 4 as
a soft cost (already planned), and the share of a curve outside the tracks becomes a stage 5 feature.

### A wider full-resolution head (`r18_wide`)

`r18_wide` is `r18_v2` with 32 channels instead of 16 in the full-resolution skip and the last decoder step
(`--full-ch 32`, 27 K more parameters, 131 min instead of 85): the cheap test of HRNet's idea, more capacity where
pixel detail is decided. Against `r18_v2` (84 wells): all 0.603 against 0.608, $-0.005 \pm 0.007$ (palette
$-0.031 \pm 0.023$, RGBA $+0.010$), test-mix weighted $-0.006$: a tie. On the very jagged curves ($J > 4$ px per
row) it changes nothing: fill-in 2.29 against 2.08 px per row, median $F$ of the paired 0.81 against 0.82, coverage
0.92 against 0.92. The smear on jagged curves is not for lack of capacity at full resolution, so HRNet is unlikely to
fix it either. Left for the final model: the target width (3 px), the positive weight (4) and the decoder's skeleton.
