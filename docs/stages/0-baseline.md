# Stage 0: baseline and scorer

[← Architecture](../ARCHITECTURE.md) · [All stages](README.md)

## Run it

**Status: mostly done.** The organisers' baseline, rebuilt as Python modules, plus their scorer.

**Requirements.** See [Setup for every stage](README.md#setup-for-every-stage) for Python and the data folder. Training and prediction run on the GPU (Apple MPS or NVIDIA CUDA), or on the CPU,
much more slowly. A light run (132 wells, 6 epochs) takes about 3 h on the M5.

**Data to download** (into `data/raw/`, see [GETTING_DATA.md](../GETTING_DATA.md)):

| What | Why | Size |
|---|---|---|
| Root files: `train_manifest.csv`, `train_curves_bNN.csv` | well lists and labels | about 5 GB |
| `train_images_b01` + `train_masks_b01` | training | about 7 GB |
| `train_images_b12` + `train_masks_b12` | the 84 validation wells | about 6 GB |
| `checkpoints/baseline_b01_132w.pt` and `.json` (from training below) | to skip training | 6 MB |

**Commands** (from the repo root, with the virtual environment active):

```bash
python scripts/extract.py --zip data/rogii.zip --images b01,b12                    # or: download.py --batch b12 --n 60
python scripts/train.py --batches b01 --wells 132 --epochs 14 --out checkpoints/baseline_b01_132w.pt
python scripts/validate.py --weights checkpoints/baseline_b01_132w.pt --n 60 --bp   # predict + score 60 + 24 wells
python scripts/validate.py --probs outputs/probs_baseline_b01_132w --n 60           # re-score cached maps, no network
python scripts/pp_sweep.py mt100 --set MIN_TRACK=100                                # post-processing with other constants
python scripts/diagnose.py outputs/baseline_b01_132w/submission_val.csv outputs/analysis/baseline_   # where score is lost
python -m viewer setup && python -m viewer                                          # look at the errors (docs/VIEWER.md)
```

Outputs: `outputs/probs_<model>/<id>.npy` (probability maps), `outputs/<model>/submission_val.csv`, `score.json`,
`per_well.csv`.

## How it works

**Purpose.** Get a score we trust before changing anything, so that every later change can be measured against it.

**Inputs → outputs.**

* Scans (H, W, 3) uint8 and the trained baseline weights (`checkpoints/baseline_b01_132w.pt`, not in git).
* → probability maps (H, W) uint8, cached as `outputs/probs_<model>/<id>.npy`.
* → validation curves `outputs/<model>/submission_val.csv`.
* → scores: `outputs/<model>/score.json`, `per_well.csv`, and per-window rows from `scripts/diagnose.py`.

**Method.**

* **The baseline is reproduced in Python modules:** `src/rogii/crops.py` (training crops), `model.py` (U-Net, 1.56 M
  parameters), `infer.py` (1,024 px tiles), `postprocess.py` (`curves_from_mask`: skeleton and linking) and `io.py`
  (submission zip). Training runs with `scripts/train.py`, validation with `scripts/validate.py`.
* **The local scorer is the organisers' own `tools/metric.py`**, not something we wrote, so local scores follow the
  leaderboard's rules exactly. Writing our own scorer is therefore not needed.
* **Per-window scores already exist.** `scripts/diagnose.py` writes one row per 1,600-row window, with the score $S$
  and why each unpaired curve failed. `viewer/errors.py` uses the same matching for the error viewer
  (`python -m viewer`).
* **Post-processing experiments** (`scripts/pp_sweep.py`) rerun `curves_from_mask` on cached maps with changed
  constants, without rerunning the network.

**Key parameters.**

| Parameter | Value | Where |
|---|---|---|
| Window, tolerance, minimum F, minimum stretch | 1,600 rows, 4 px, 0.5, 50 px (fixed by the metric) | `tools/metric.py:55-61` |
| Probability threshold | 0.15 (not worth tuning: 0.08–0.5 all within ±0.005) | `src/rogii/postprocess.py:10` |
| `MIN_TRACK` (shortest curve kept, skeleton pixels) | **2,400** (the host's 100 is `HOST_MIN_TRACK`) | `src/rogii/postprocess.py:11` |
| Validation wells | 60 b12 wells (the organisers' sample) + 24 bilevel/palette b12 wells | `rogii.paths.val_ids`, `configs/val_b12_bilevel_palette.txt` |

**How we test it.** `tools/metric.py` scores on the 60 val wells and on the 24 bilevel/palette wells. Then one Kaggle
upload, to check that the local and public scores agree.

**Status: mostly done.** Baseline trained on 132 b01 wells: **0.408** on the 60 val wells (the organisers report
≈ 0.42 public with 500 wells). Two cheap fixes have been measured on the baseline's output:

* `MIN_TRACK` 2,400: 0.459. Built in: the default.
* `MIN_TRACK` 2,400 plus joining pieces ≤ 10 px apart: **0.561**, or 0.489 on the bilevel/palette wells. Not built
  into `postprocess.py` yet.

**No upload yet, no folds yet**, and no script yet runs the model on the test images.

**To do.**

- [ ] `scripts/predict_test.py` (not started): run the model on the 1,000 test scans, write the zip with
      `rogii.io.write_submission`, check it with `scripts/check_submission.py`.
- [ ] First upload: baseline + `MIN_TRACK` 2,400. Record the local and public scores (stage 6 log).
- [ ] Build the ≤ 10 px join into `postprocess.py` as a new function (keep `curves_from_mask` unchanged as the
      reference). This becomes the score every later stage must beat. (`MIN_TRACK` 2,400 is in.)
- [ ] `scripts/make_folds.py` → `configs/folds.csv` (not started): 5 folds over the b01–b11 wells, see
      [Validation plan](../ARCHITECTURE.md#validation-plan).
- [ ] Measure the "U-Net map is continuous where the output breaks" diagnosis on all val wells. `scripts/diagnose.py`
      already records `prob_det`, the share of a labelled curve where $p \ge 0.15$.
- [ ] Train the baseline on b01–b11. Images of b04–b11 still have to be extracted from `data/rogii.zip`, at 5–9 GB
      per batch.
