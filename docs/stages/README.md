# The stages

[← Architecture](../ARCHITECTURE.md)

One page per stage of the pipeline. Each starts with **Run it** (status, requirements, data to download, commands),
then **How it works** (inputs and outputs, method, parameters, how we test it, results, to-do). For how the stages fit
together, see [ARCHITECTURE.md](../ARCHITECTURE.md).

| Stage | Page | Status | Runs on |
|---|---|---|---|
| 0. Baseline and scorer | [0-baseline.md](0-baseline.md) | Mostly done | GPU to train and predict, CPU to score |
| 1. Load and clean | [1-cleaning.md](1-cleaning.md) | Done: bilevel scans cleaned after stage 2, the rest read raw (`--images mix:outputs/mixed_v3`) | CPU |
| 2. Find the tracks | [2-tracks.md](2-tracks.md) | Done (v2, runs before stage 1) | CPU |
| 3. U-Net with three outputs | [3-unet.md](3-unet.md) | Done: `r18_v2` is used (the ResNet34 `r34_full_e` scored 0.706 against 0.716) | GPU |
| 4. Path finder (Viterbi) | [4-path-finder.md](4-path-finder.md) | Done, used for the final submission: 0.703 val 60 / 0.749 bilevel-palette on `r18_v2` maps; Track 2D built, off | CPU (Numba) |
| 5. Choose curves | [5-choose-curves.md](5-choose-curves.md) | **Off**: built, +0.009 val 60 / +0.008 bilevel-palette, under the gate; `--select` to use it | CPU |
| 6. Write the submission | [6-submission.md](6-submission.md) | **Done**: public LB 0.686 on all 1,000 test wells, [FINAL_RUN.md](../FINAL_RUN.md) | CPU |

## Setup for every stage

1. **Get the code.** Clone the repo and `git pull` before each run, so every machine runs the same code.
2. **Python 3.12 and the packages** (with [uv](https://docs.astral.sh/uv/)):

   ```bash
   uv venv -p 3.12 .venv && uv pip install -r requirements.txt
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   ```

3. **Data in `data/raw/`.** It is not in git (the licence forbids sharing it). Download it as in
   [GETTING_DATA.md](../GETTING_DATA.md); each stage page says which folders it needs. To keep the data elsewhere,
   set `ROGII_DATA` to that folder.
4. **Run commands from the repo root** unless a page says otherwise. `data/`, `outputs/` and `checkpoints/` are not in
   git; train the weights with stages 0 and 3 (see GETTING_DATA.md).

## Data each stage needs

| Stage | Folders in `data/raw/` | Other |
|---|---|---|
| 0 | root files; `train_images_b01`, `train_masks_b01` (training); `train_images_b12`, `train_masks_b12` (validation) | `checkpoints/baseline_b01_132w.pt` to skip training |
| 1 | `train_manifest.csv`; the raw scans of the folders you clean (`train_images_bNN`, `test_images_0N`) | masks only to train afterwards |
| 2 | the raw scans you want tracks for; `train_curves_b01.csv`–`b03.csv`, `b12.csv` to score | |
| 3 | images (raw or cleaned) of the training batches, their curve CSVs (no masks); b12 to validate | `outputs/analysis/data_stats/modes.csv`; ImageNet weights in `~/.cache/torch/hub/checkpoints/` |
| 4 | probability maps (`outputs/probs_unet3_r18_v2/`), direction and style maps (`outputs/unet/r18_v2/maps/`), track files from stage 2 | `train_curves_b12.csv` to score |
| 5 | as stage 4, plus `train_curves_b12.csv` for labels | `outputs/analysis/gap_stats.json` |
| 6 | `tools/sample_submission.csv` (in the repo); `train_curves_b12.csv` to score validation files | a Kaggle token: `predict_test.py` downloads the test scans itself |

Sizes: a training image folder is 5–9 GB, its masks about 0.4 GB, the root files about 5 GB, the test images
6.8 + 6.1 GB. The full Kaggle zip is about 104 GB.
