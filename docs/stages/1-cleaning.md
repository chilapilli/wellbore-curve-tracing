# Stage 1: load and clean

[← Architecture](../ARCHITECTURE.md) · [All stages](README.md)

## Run it

**Status: done.** Code in `pipeline/preprocessing.py`. **Stage 1 runs after stage 2**:
`clean_cache.py` removes images, finds the tracks, blanks everything outside them and cleans the tracks with
`preprocessing.clean(tracks=…)` (see [stage 2](2-tracks.md)). **Only bilevel scans are cleaned**
(`--clean-modes 1`, the default; see [the result](#result-clean-bilevel-scans-only) below): every other scan gets its tracks found and the raw
scan hard-linked in. The cache in use is `outputs/mixed_v3`; stage 3 reads it with `--images mix:outputs/mixed_v3`
(the default), which takes the raw TIFF for every scan that is not bilevel, so only bilevel scans need cleaning:

```bash
python scripts/clean_cache.py --train b02,b03,b12 --wells 0 --modes 1 --out outputs/mixed_v3   # bilevel scans only
```

**Bilevel scans by folder:** b01 32, b02 21, b03 21, b12 31, test 192. To add b04–b11, follow
[Adding more training batches](#adding-more-training-batches). **`mix:` finds the bilevel scans in
`outputs/analysis/data_stats/modes.csv`**, which covers b01–b03, b12 and test only: a batch missing from it has its
bilevel scans read raw. The light scripts (`scripts/train.py`,
`validate.py --images outputs/mixed_v3`) need the raw links too: those exist for b01 and the 107 val wells. `outputs/clean_v3` holds every scan cleaned (the A/B
arm; `--clean-modes all`), and `--no-cut` cleans the whole scan with no tracks (the original order).

**What it makes.** One scan per well, in a folder named like the raw one, with `<id>.tracks.json` beside it (which
pixels are in each track: `rogii.cut.labels`):

* bilevel scans: the cleaned scan, `outputs/mixed_v3/train_images_b01/<id>.png`;
* every other scan: `<id>.tif`, a hard link to the raw scan (no extra disk). Anything that writes a cache file must
  write a new file and rename it, never write into an existing one, or it would change the raw scan.

`rogii.paths.cleaned_path` returns whichever is there. `--reuse outputs/clean_v3` hard-links the tracks and cleaned
scans another cache already has instead of redoing them (`mixed_v3` was made this way in 20 s for b01 and val). Also
`<out>/settings.txt`, a line per run with the commit, a hash of `preprocessing.py` and one of the stage 2 code. Older
caches hold `<out>/<id>.png`; `python scripts/clean_cache.py --organise --out <out>` moves them into
the folders (the readers take either).
`train.py --images` and `validate.py --images` read these scans in place of the raw ones.

### Adding more training batches

To train on b01–b11 (b12 is validation), the scans of
b04–b11 must be on disk, listed in `modes.csv` and, for the bilevel ones, cleaned. Their masks and curve CSVs are
already in `data/raw/`; only the scans are missing.

1. **Make room.** The eight folders are about 52 GB (about 6.5 GB a batch: b01 is 6.7 GB, b12 5.0 GB), on top of
   the 104 GB `data/rogii.zip`. Either extract to an
   external drive (`ROGII_DATA=/Volumes/<drive>/raw`, see "Data to download"), or free space first. `outputs/clean_v3`
   (9.4 GB, every scan cleaned) is only needed to rerun the all-cleaned arm or `r18_base`.
2. **Extract the scans** (masks are there already):

   ```bash
   python scripts/extract.py --zip data/rogii.zip --images b04,b05,b06,b07,b08,b09,b10,b11 --no-masks --no-root
   ```

3. **Add them to `modes.csv`.** Use `--modes-only`: without it, `data_stats.py` rewrites `modes.csv` with only the
   batches given, and every other bilevel scan would be read raw.

   ```bash
   python scripts/data_stats.py outputs/analysis/data_stats --sets b04 b05 b06 b07 b08 b09 b10 b11 --modes-only
   ```

   It prints the scans per batch: 500 each, 499 for b08 and b10 (their mask counts).
4. **Clean their bilevel scans** (about 200 scans, 5 % of a batch; `--modes 1` skips the rest, which stage 3 reads raw):

   ```bash
   caffeinate -i nice -n 10 python scripts/clean_cache.py --train b04,b05,b06,b07,b08,b09,b10,b11 --wells 0 --modes 1 \
       --out outputs/mixed_v3 --procs 5
   ```

   About 45 min alone with 5 processes, about 2 h with 3 processes beside GPU training (b02, b03 and b12 took 36 min
   that way). Safe to stop and rerun.
5. **Check** that every bilevel scan has its PNG:

   ```bash
   python - <<'PY'
   import os, pandas as pd
   m = pd.read_csv("outputs/analysis/data_stats/modes.csv", dtype={"id": str})
   b = m[(m["mode"] == "1") & (m["set"] != "test")]
   miss = [(s, i) for s, i in zip(b["set"], b["id"]) if not os.path.exists(f"outputs/mixed_v3/train_images_{s}/{i}.png")]
   print(len(b), "bilevel training scans,", len(miss), "not cleaned", miss[:5])
   PY
   ```

6. **Train** with `--batches b01,b02,b03,b04,b05,b06,b07,b08,b09,b10,b11` ([stage 3](3-unet.md)); the input stays
   `mix:outputs/mixed_v3`.

### Requirements

* See [Setup for every stage](README.md#setup-for-every-stage) for Python and the data folder. The cleaning uses the CPU only (OpenCV and NumPy); no GPU.
* **RAM.** A worker holds up to 2.5 GB on the tallest scans; 6 workers take about 9 GB. Use `--procs 6` with 24 GB or
  more, `--procs 4` with 16 GB, `--procs 2` with 8 GB.
* **Disk.** The raw scans of your folders (5–9 GB a training folder; test 6.8 + 6.1 GB), plus about 3.7 GB of output per
  500 wells.
* **Time.** A 10-core Apple M5 (6 workers) cleans about 7.75 M rows an hour. A training folder is 32–35 M rows, about
  4.5 h. All 14 folders are 455 M rows: about 59 h on one machine when every scan is cleaned.
* **Same cleaning everywhere.** When several machines share the work, they must run the same code: check that the
  `preprocessing.py sha1=` and `stage2 sha1=` in each machine's `settings.txt` are the same.
* **Time with the cut:** finding the tracks removes images block by block, then each strip again before
  cleaning; one 38,571-row scan took 43 s on one core. Measure the hourly rate from the first run's `settings.txt` and
  log before splitting work across machines.
* **Keep the machine awake and plugged in.** On a Mac, put `caffeinate -i` in front of the command. On Windows, set
  sleep to "never" while plugged in.

### Data to download

Only the raw scans of the folders you clean, plus the root files (`train_manifest.csv` lists the wells of each
batch). Masks are not needed to clean; they are needed later to train.

* **From Kaggle:** the competition's Data tab, *Download All* (about 104 GB), saved as `data/rogii.zip`, then
  extract your folders only. You need the 104 GB for the zip plus the extracted folders; delete the zip afterwards.

  ```bash
  python scripts/extract.py --zip data/rogii.zip --images b03,b04,b05,b06,b07 --no-masks   # some folders
  ```

`scripts/download.py` (Kaggle API) has a daily quota of a few GB: fine for a few wells, too little for whole folders.

### Commands

```bash
python scripts/clean_cache.py --train b01 --wells 0 --out outputs/mixed_v3                  # every well of b01
python scripts/clean_cache.py --train b01 --wells 132 --val --out outputs/mixed_v3          # the wells train.py picks + 84 val
python scripts/clean_cache.py --test test_images_01 test_images_02 --out outputs/mixed_v3   # the 1,000 test scans
python scripts/clean_cache.py --train b07 --wells 0 --part 1/2 --out outputs/mixed_v3       # every 2nd well of b07
python scripts/clean_cache.py --val --out outputs/clean_x --set GRID_OPACITY=0.3            # try a constant, new folder
python scripts/clean_cache.py --train b01 --wells 0 --val --only bilevel,grey --force --out outputs/mixed_v3   # redo some
```

* `--wells 0` takes every well of the batches whose scan is on disk. `--part K/N` keeps every N-th well by id, from
  the K-th, so N machines can share one folder.
* **Safe to stop and restart.** Wells already in `--out` are skipped and each PNG is written in one step, so after a
  crash or sleep run the same command again. After changing `preprocessing.py`, write to a new `--out`.
* **After a cleaning change that only some scans see**, redo just those: `--only bilevel,grey` keeps the scans
  `preprocessing.py` treats as bilevel or grey (it decodes each scan to tell: a 2-colour RGB file counts as bilevel),
  `--force` overwrites. `--modes 1,L` filters by the file's PIL mode instead, without decoding.
* Progress is printed every 10 wells: `cleaned 30/584  1435 s`. Wells go longest first, so the early ones are the
  slowest.

### Train and score on cleaned scans

```bash
python scripts/train.py --batches b01 --wells 500 --images outputs/mixed_v3 --out checkpoints/clean_v3_b01.pt
python scripts/validate.py --weights checkpoints/clean_v3_b01.pt --images outputs/mixed_v3 --bp
```

* A well is used if its cleaned PNG and its mask are on disk; the raw scan is not needed. So the training machine
  needs the masks (`train_masks_bNN`, about 0.4 GB a batch) but not the raw scans.
* **RAM limit.** `train.py` holds every crop in memory: 64 crops of $256 \times 256 \times 4$ bytes, about 17 MB a
  well. 24 GB of RAM fits about 1,000 wells; training on more needs crops streamed from disk.

### Decide: clean RGB and RGBA scans too?

**Why it matters.** RGB and RGBA are 62 % of the test scans (57 % and 5 %) and most of the training scans. They take
most of the cleaning time: about 5 of the 8 h for the test set, and most of the 59 h for all 14 folders. If cleaning
does not help them, clean only bilevel, palette and grey scans, and feed RGB and RGBA raw.

**What we know so far** (light model: 132 b01 wells, 6 epochs, one seed; cleaning from before the fixes described below;
`scripts/compare_runs.py outputs/light_raw/per_well.csv outputs/light_clean/per_well.csv`):

| Mode | Wells | Raw | Cleaned | Cleaned − raw | Better / worse |
|---|---|---|---|---|---|
| Bilevel | 17 | 0.178 | 0.251 | +0.073 ± 0.020 | 14 / 3 |
| Palette | 14 | 0.264 | 0.252 | −0.012 ± 0.024 | 5 / 8 |
| RGB | 46 | 0.399 | 0.400 | +0.001 ± 0.014 | 22 / 24 |
| RGBA | 7 | 0.349 | 0.334 | −0.016 ± 0.038 | 2 / 5 |

With `MIN_TRACK` 2,400: RGB +0.009, RGBA −0.038. So RGB is flat, and RGBA is undecided: 7 wells are too few. The
later fixes target the losses seen on RGB and palette scans (grid stubs beside curves), and a model has not
tested them yet. The answer may change, so test again with `outputs/clean_v3`.

**The test.** Change one thing only: the input.

1. Train two models with the same recipe: same wells, epochs and seed (`train.py` seeds itself), the same
   post-processing (`MIN_TRACK` 2,400), and the same crop-by-track setting. One reads raw scans, one cleaned scans.
2. Score both on the 60 val wells, the 24 bilevel/palette wells, and the 23 RGBA wells of
   `configs/val_b12_rgba.txt`, so that RGBA has 30 wells. Clean those 23 first with the `--ids` line below.
3. Compare well by well, per mode, with `scripts/compare_runs.py`.

```bash
python scripts/clean_cache.py --ids configs/val_b12_rgba.txt --val --out outputs/clean_v3   # if not cleaned yet
python scripts/train.py --batches b01 --wells 500 --epochs 6 --out checkpoints/raw_b01.pt
python scripts/train.py --batches b01 --wells 500 --epochs 6 --images outputs/clean_v3 --out checkpoints/clean_v3_b01.pt
python scripts/validate.py --weights checkpoints/raw_b01.pt --bp --extra configs/val_b12_rgba.txt
python scripts/validate.py --weights checkpoints/clean_v3_b01.pt --images outputs/clean_v3 --bp --extra configs/val_b12_rgba.txt
python scripts/compare_runs.py outputs/raw_b01/per_well.csv outputs/clean_v3_b01/per_well.csv --names raw cleaned
```

**The rule, fixed before seeing the result.** Clean a scan mode only if cleaned beats raw on that mode's wells by at
least 0.01 on average **and** by at least 2 standard errors of the per-well difference. `compare_runs.py` prints this
verdict for each mode, and flags modes with under 20 wells as too few to decide. A flat result means do not clean:
the hours go to other work, and raw input is one less thing that can go wrong.

* **Close calls.** If the difference sits within about 0.01 of the line, retrain the raw arm with a second seed
  before deciding (one seed's noise is about 0.01), and look at the 10 worst wells of each arm in the viewer.
* **Weigh by the test mix too.** The last line of `compare_runs.py` weights the modes as in the test set. A mode
  decision must not lower it.
* **If RGB or RGBA should stay raw:** clean only the other modes, and train and predict on that mix. Not built yet:
  a `--modes` filter in `clean_cache.py`, and a fallback to the raw scan in `train.py` and `validate.py` for wells
  with no cleaned scan. A model trained on the mix should then beat all-raw and match all-cleaned once more.

### Result: clean bilevel scans only

Three arms, the same light recipe (132 b01 wells, 6 epochs, one seed, the same crops, `MIN_TRACK` 2,400), scored on
107 wells (60 val, 24 bilevel/palette, 23 more RGBA):

* **raw**: the scans as given;
* **cut**: stage 2 alone (images removed, white outside the tracks + 25 px; `clean_cache.py --cut-only`,
  `outputs/cut_v3`);
* **clean_v3**: stage 2 then stage 1 (`outputs/clean_v3`).

Each cell is the mean per-well difference $\pm$ its standard error, then wells better / worse. Run by
`outputs/ab_v3/run.sh`; per-well scores in `outputs/ab3_{raw,cut,clean}/per_well.csv`.

| Mode | Wells | Raw | Cut | clean_v3 | Cut − raw | clean_v3 − cut (stage 1) | clean_v3 − raw |
|---|---|---|---|---|---|---|---|
| Bilevel | 17 | 0.345 | 0.333 | 0.421 | $-0.012 \pm 0.015$, 9 / 8 | $+0.088 \pm 0.025$, 15 / 2 | $+0.076 \pm 0.020$, 15 / 2 |
| Palette | 14 | 0.303 | 0.315 | 0.290 | $+0.012 \pm 0.011$, 8 / 5 | $-0.025 \pm 0.012$, 3 / 10 | $-0.013 \pm 0.012$, 7 / 6 |
| RGB | 46 | 0.437 | 0.439 | 0.444 | $+0.002 \pm 0.008$, 22 / 23 | $+0.005 \pm 0.014$, 22 / 24 | $+0.007 \pm 0.015$, 27 / 19 |
| RGBA | 30 | 0.366 | 0.356 | 0.364 | $-0.010 \pm 0.011$, 14 / 16 | $+0.008 \pm 0.012$, 15 / 15 | $-0.001 \pm 0.011$, 15 / 15 |
| All | 107 | 0.385 | 0.383 | 0.398 | $-0.002 \pm 0.005$ | $+0.015 \pm 0.009$ | $+0.013 \pm 0.008$ |
| Test mix | | | | | $+0.001$ | $+0.016$ | $+0.016$ |

* **Bilevel: clean (stage 2 + stage 1).** The gain is stage 1's: the cut alone does nothing.
* **Palette: no stage 1.** Stage 1 makes palette worse on 10 of 14 wells ($-0.025$, about 2 standard errors). This
  matches what is seen in the viewer: faint, blurry palette curves are faded into the paper and the grid. The cut
  alone is $+0.012 \pm 0.011$: one standard error, so by the rule palette stays raw. The cut is the one to re-test
  when more palette wells are scored.
* **RGB and RGBA: raw.** Neither step moves them by more than its noise.
* **Grey (`L`): raw by default.** It is not measured: there are no grey val wells, and it is 1 % of test.
* **The mix:** clean_v3 for bilevel and raw for the rest. Scored by taking each well from its own arm, it gives
  $+0.015$ on the test mix over raw. That equals all-cleaned ($+0.016$), but cleans only 19 % of the test scans
  (`outputs/ab_v3/hybrid_per_well.csv`). A model trained on that mixed input has not been scored yet.

**A model trained on the mix** (`outputs/mixed_v3`: 7 of the 132 training wells are cleaned bilevel scans, the
rest raw; same recipe; `outputs/ab_v3/run_mixed.sh`, per-well scores in `outputs/ab3_mixed/per_well.csv`) scores
0.397. It matches the stitched estimate ($+0.000 \pm 0.004$), so the bilevel gain holds even when cleaned scans are
rare in training:

| Mode | Wells | Mixed | Mixed − raw | Mixed − clean_v3 |
|---|---|---|---|---|
| Bilevel | 17 | 0.414 | $+0.070 \pm 0.016$, 14 / 3 | $-0.006 \pm 0.014$, 7 / 10 |
| Palette | 14 | 0.314 | $+0.011 \pm 0.016$, 9 / 4 | $+0.024 \pm 0.013$, 9 / 4 |
| RGB | 46 | 0.440 | $+0.003 \pm 0.005$, 24 / 22 | $-0.004 \pm 0.014$, 21 / 25 |
| RGBA | 30 | 0.360 | $-0.006 \pm 0.007$, 18 / 12 | $-0.005 \pm 0.008$, 17 / 13 |
| All | 107 | 0.397 | $+0.012 \pm 0.005$ | $-0.001 \pm 0.007$ |
| Test mix | | | $+0.017$ | $+0.000$ |

**Decision: train and predict on the mix.** It beats all-raw (bilevel $+0.070$), ties all-cleaned on the test mix,
does not lose palette as all-cleaned does, and cleans about a fifth of the scans. The tie with all-cleaned means
the choice over it rests on palette and on cost, not on a measured gain overall.

**Why the cut does nothing for the score.** The model hardly ever draws outside the tracks:

* In the raw arm, 0.65 % of predicted curve points are outside the tracks + 25 px. That is 62 of 2,865 curves.
* Dropping those 62 from the raw arm's predictions changes the score by $+0.0005$ (3 wells better, none worse).
  The cut arm has none outside, but no fewer spurious curves (2.36 a window against raw's 2.27).
* Training crops mostly come from inside the tracks: 46 of the 64 crops per well are centred on a curve.

So the errors are inside the tracks: grid, merged curves, missed faint curves. The track borders are still worth
having for later steps (per-track curve counts, `rogii.cut.labels`), but not as a change to the input.

Caveats: one seed, a light model, and fewer than 20 bilevel and palette wells. Bilevel's gain is large enough
anyway (15 of 17 wells, as in the earlier run). Palette's loss is about at the rule's line, so it is a "do not add",
not a proven harm.

## How it works

**Purpose.** Make every scan look alike (white paper, dark lines, faded grid) without moving a single pixel. Then cut it
into strips the network can handle.

**Inputs → outputs.**

* Scan file → (H, W, 3) uint8 RGB.
* → strips (1,024, W, 3) uint8, each with its first row `y0` (int).
* Row `r` of a strip is row `y0 + r` of the scan. A scan shorter than 1,024 rows gives one strip of H rows.

**With tracks given** (`clean(rgb, tracks=label_map)`, the current order: [stage 2](2-tracks.md) has already
blanked everything outside the tracks, removed images and kept only thin ruling):

* a horizontal grid line must span $\ge 0.6$ of its track (`GRID_H_SPAN`); vertical grid lines must be thin, with
  paper 4 px either side (`GRID_V_THIN_PX`: not a column through a dense curve);
* `GRID_COVER_*` and `REMOVE_OFFGRID` are skipped: the cut has done their job;
* in every mode, solid ink blobs are left out of the ink-noise estimate (`INK_NOISE_SOLID_*`: dense curves lost
  blotches); a solid block is a fill only if it covers $\ge 0.3$ of its colour region (`FILL_CORE_SHARE`); vertical
  lines are faded only in the vertical runs' own colours (`GRID_V_OWN_COLOURS`).

**Method** (`pipeline/preprocessing.py`). Each step is a function, switched on or off by a `DO_*` flag at the top of
the file. `clean()` runs them in this order:

0. **`unfill` first** (`UNFILL_FIRST`, not on aged paper): fills are turned into paper on the raw scan, where a panel is
   still one flat colour. Flatten's wide paper estimate spills the white beside a narrow panel into it and turns it into
   a ramp ($241 \to 191$ across the grey panel of `989d9497`), which `unfill` then misses and the photo test erased,
   curve and all. Photos are still found on the scan flattened without this step.

1. **`load_rgb`**: open any mode (RGB, RGBA, bilevel, palette, grey), convert to RGBA, and lay it onto white paper. With
   `rows=(y0, y1)` it loads only those rows, so a 100k-row scan does not need gigabytes of memory.
2. **`flatten_background`**: makes the paper evenly white. At ¼ size, the scan is blurred (so mottled paper counts by
   its average, not its brightest speck), then a *dilate* (maximum filter) wider than any line wipes out the ink and
   leaves an estimate of the paper colour. A Gaussian blur smooths it. Dividing each channel by it turns the paper white
   and keeps each ink's colour.
3. **`isolate_lines`**: a step added beyond the original plan. Ink is
   $\text{ink} = 255 - \min(R, G, B)$ (0 = white, 255 = black or a pure colour).
   * **Ink mask** (`find_ink`): ink $\ge 40$, the threshold raised on textured paper by the local paper ink, plus
     fainter pixels down to $40 - 20$ that touch ink (hysteresis), so faint tails stay. The local paper ink is the
     30th percentile of each block scaled up to the median ($p_{30} \cdot \frac{50}{30}$, `INK_NOISE_PCT`): in dense
     hatching the median is curve ink, and the raised threshold cut curves into dashes (`5132abaa`). Dithered scans
     (bilevel, or palette without grey) and aged paper keep the median, since their stains are scattered dots that a
     lower percentile lets through (`8f875fcf`: +57 % ink). The raised threshold is capped at 255, so pure black is
     always ink: a bilevel block more than half black (stipple fills, `186bf66c`) otherwise got $40 + 255$ and turned
     white whole.
   * **Fills by colour** (`unfill`): a common colour forming solid blocks $\ge 15 \times 15$ px (85 % its own colour,
     $\ge 1{,}500$ px) is a fill. Near it each pixel is divided by the local fill colour, as flatten divides by the
     paper: the fill turns white and the curves drawn on it stay. Nothing is deleted.
   * **Photos**: patchy ink blobs $\ge 25$ px thick both ways with mean ink $\ge 80$ (photos, colour maps) are painted
     white. A flat one-colour blob is a fill, handled above; "flat" is judged on the raw scan.
   * **Grid**: long straight runs (150 px across, 200 px down, dashes bridged) in one of the strip's grid colours are
     faded to 15 %. A horizontal run $\ge 300$ px in one row (`GRID_FLAT_LEN`) is grid whatever its colour, if
     it is not grid already and its row's flat runs cover $\ge 50\,\%$ of the width (`GRID_FLAT_SPAN`): coloured
     depth lines (red on `d364f4ba`) are too few to make their colour a grid colour, and they cross every track,
     where a step-shaped curve stays inside one. A straight run that bends away at both ends, each to one side only,
     is a curve's straight stretch and not grid (`bent_runs`; the black curve on `8ae3d0b2`). Bridging dashes also
     joins a curve drawn as stacked short strokes into long "lines" (`1d190e14`: 97 % of the curve); a run pixel is
     not grid where, along most of the run within $\pm 40$ px, the ink across it is wider than 6 px and unbroken along
     it for under 8 px (`thin_runs`); thin lines, thick lines and solid blocks stay grid. Where a curve crosses a grid
     line, the line is kept so the curve is not cut. If the curves use the
     grid's colour too (black on black: bilevel, grey, many RGB), the grid is faded only to 50 % and is kept where
     it touches curve ink (1 px), specks under 20 px protecting nothing.
     **Bilevel: following a curve along a line** (`follow_along`, `BILEVEL_FOLLOW_GAP`). A curve crossing a line
     touches it on both sides at one place; a curve lying along it touches one side here and there as it wobbles off
     and back (`1b9f0ece`), or slides across it at a shallow slope (`31812e58`). Grid between one-sided touches by
     ink blobs $\ge 12$ px, at most 30 px apart along the line, is kept dark.
     **Grey: darker strokes** (`GRID_STROKE_TOL`). On grey scans a straight run whose mean ink is more than 40 above
     the median grid pixel, with non-grid ink at one end where it stops, is a curve's flat spike running on to a
     track border (`5132abaa`), not grid. A darker major line meets only grid at its ends.
   * **Off-grid**: ink blobs lying entirely farther than 100 px from the grid are painted white (logos, side notes).
   * **Unruled** (`GRID_COVER_*`): curve tracks are ruled across; image-log tracks (striped acoustic waveforms:
     `0d2fb51b`, `4f71f610`, `49cfd8c7`) and margins are not. Ruling is a horizontal run $\ge 40$ px in a grid
     colour with paper 4 px above and below along at least half of its row within $\pm 40$ px (stripe runs have ink
     on both sides), or an unbroken one $\ge 80$ px (grid lines through stipple fills; stripe runs exist only once
     their gaps are bridged) without ink all along one side (edges of solid blocks). Ink with no ruling within 300 rows above or below, or 10 px to the side, is painted white,
     non-grid blobs whole if most of them is unruled. Applied only if ruling covers $\ge 30\,\%$ of the strip. Depth
     numbers stay: the depth column's ticks count as ruling, and raising the 40 px to drop them wipes narrow tracks
     (`fd79d679`: 60 and 120 px wide).
   * **Last**: paper set to pure white; the lines darkened 1.8× without changing their hue.
4. **Aged paper** (`is_aged`, `aged_cleanup`), only for warm (brown, cream, pink) paper: about 0.5 % of test scans and
   none of the 600 training scans checked. Decided once per scan. Flatten uses a median filter (120 px, σ 15) in place
   of the maximum filter, which took the scanner bed for paper. Every long run is grid whatever its tint (one ink).
   Small, pale speckle is removed (dots and dashes of curves are dark, so they stay), then lines are made black.
5. **`boost_contrast`**: *CLAHE* (contrast that adapts to each small area) on the lightness channel of the LAB colour
   space only, so hues do not change.
6. **`sharpen`** (off by default): an unsharp mask, which sharpens edges.
7. **`remove_specks`** (off by default): paints blobs of a few pixels white. **The blob size limit must stay below the
   size of one dot of a dotted curve**; `speck_sizes()` measures dot sizes.
8. **`tiles`**: full-width strips with overlap. Each strip is cleaned with extra rows above and below (the margin from
   `needed_margin()`), which are then cut off, so the filters behave the same at strip edges as in the middle.

**The rule: never resize, rotate or crop** in a way that moves pixels. The output is scored in original coordinates
with a 4 px tolerance, and a resize by even 1 % shifts a point 17 px across a 1,700 px scan. The stage 3 encoder needs
sizes divisible by 32, so pad with white on the right and at the bottom, and cut the padding off the output.

**Key parameters** (all at the top of `pipeline/preprocessing.py`, each with a "symptom → which way to move it" note).

| Parameter | Now | Note |
|---|---|---|
| `FLATTEN_K`, `FLATTEN_PRE_BLUR`, `FLATTEN_SCALE` | 300 px, 2, 4 | $K$ must stay wider than the widest line (2–8 px) |
| `INK_THRESH`, `INK_NOISE_K`, `INK_HYST` | 40, 1.0, 20 | The faintest labelled curve is 77 |
| `INK_NOISE_PCT` | 30 | Percentile for the paper ink; 50 on dithered and aged scans |
| `INK_THRESH_MAX` | 255 | Cap on the raised threshold |
| `UNFILL_FIRST` | True | Fills turned into paper before flatten |
| `FILL_CORE`, `FILL_BRIDGE`, `FILL_SOLID` | 15 px, 5 px, 0.85 | Fills turned into paper by colour |
| `FILL_MIN_WIDTH`, `FILL_INK` | 25 px, 80 | Photos and colour maps painted white |
| `GRID_OPACITY`, `GRID_OPACITY_SAME` | 0.15, 0.5 | Grid in the curves' own colour is faded less |
| `GRID_H_LEN`, `GRID_V_LEN`, `GRID_PROTECT_PX` | 150 px, 200 px, 4 px | Long straight runs count as grid |
| `GRID_FLAT_LEN` | 300 px | One-row horizontal runs this long are grid in any colour |
| `GRID_FLAT_SPAN` | 0.5 | ...only in rows whose flat runs cover this share of the width |
| `BEND_REACH`, `BEND_SIDE` | 6 px, 8 px | Runs bending away at an end are curves; 0 = off |
| `GRID_THIN_PX`, `GRID_THIN_SEG` | 6 px, 8 px | Wide and broken-up runs (stacked strokes) are not grid; 0 = off |
| `GRID_PROTECT_NEAR_PX`, `GRID_PROTECT_MIN_AREA` | 1 px, 20 px | Shared-colour grid kept dark only where it touches curve ink; specks protect nothing. Was 4 px, 0 |
| `BILEVEL_PROTECT_NEAR_PX`, `BILEVEL_PROTECT_MIN_AREA` | 1 px, 20 px | Bilevel scans; were 4 px, 0 until `BILEVEL_FOLLOW_GAP` |
| `BILEVEL_FOLLOW_GAP`, `GRID_FOLLOW_GAP` | 30 px, 0 (off) | Grid kept between one-sided touches this far apart: bilevel only; on RGB it kept whole lines dark (`191674b2`) |
| `GRID_FOLLOW_MIN_AREA`, `GRID_FOLLOW_REACH`, `GRID_FOLLOW_ACROSS` | 12 px, 3 px, 5 px | Smallest touching blob; how near counts as touching; widest line |
| `GRID_STROKE_TOL` | 40 | Grey scans only: darker straight runs with ink at one end are curve spikes; on RGB it cost `1c3719a0` 0.067 |
| `GRID_TONE_TOL`, `GRID_TONE_WIN`, `GRID_TONE_MIN_LEN` | 40, 40 px, 4 px | A stretch of grid line ≥ 4 px much darker than the line nearby is a curve dash on it, kept |
| `OFFGRID_REACH`, `OFFGRID_JOIN` | 100 px, 9 px | Whole blobs only |
| `GRID_COVER_REACH`, `GRID_COVER_SLACK` | 300 px, 10 px | Unruled ink painted white; 0 = off |
| `GRID_COVER_LEN`, `GRID_COVER_THIN`, `GRID_COVER_MIN` | 40 px, 0.5, 0.3 | What counts as ruling |
| `GRID_COVER_SOLID` | 80 px | Unbroken runs count as ruling inside fills |
| `LINE_GAIN` | 1.8 | |
| `AGED_WARM`, `AGED_FLATTEN_K`, `AGED_LINE_INK` | 15, 120 px, 150 | Aged paper only |
| `CLAHE_CLIP`, `CLAHE_TILE_PX` | 3.0, 128 px | Clip 4 turns brown and lavender paper into speckle |
| `SHARPEN_SIGMA`, `SHARPEN_AMOUNT` | 1.0, 0.7 | Off |
| `SPECK_MAX_AREA` | 2 px | Off; must stay below one dot |
| `TILE_HEIGHT`, `TILE_OVERLAP` | 1,024 rows, 128 rows | |

**How we test it.**

* **By eye.** `python pipeline/preprocessing.py` writes `outputs/preprocessing/compare.png`: one row per scan type
  (9 types, listed in `TEST_SCANS`), columns raw | cleaned | changed, at 1:1 pixels.
  `python pipeline/preprocessing.py aged` writes `compare_aged.png` over 8 test scans with unusual paper
  (`AGED_SCANS`). `python pipeline/preprocessing.py test [seed]` writes `compare_test.png` over 2 random test scans
  per mode, not in either list; a new seed gives a new batch.
* **Proxy score.** `python pipeline/preproc_score.py` gives the *average precision* (AP) of "how dark is this pixel" at
  telling labelled-curve pixels from pixels more than 6 px from any curve, for raw and cleaned scans. It is weighted by
  the test set's mix of scan modes, and also prints *kept* (curve ink that survives), *dark* (curve ink after / before)
  and the wells where cleaning helps least. `--search 40` tries random settings. Labels are cached in
  `outputs/preprocessing/labels_cache.json` on the first run.
* **Final word.** Retrain on cleaned strips and compare the local score with raw input. A step is kept only if the
  score improves. `python scripts/clean_cache.py --train b01 --wells 132 --val --out outputs/clean_<name>` caches
  cleaned scans as PNG (each run stamps `settings.txt` with the commit and a hash of `preprocessing.py`); then
  `scripts/train.py --images outputs/clean_<name>` and `scripts/validate.py --images outputs/clean_<name> --bp`.
  About 1 s per 1,000 rows per core after the speed-ups (same output, 1.9 × faster); the 1,000 test
  scans (62 M rows) take about 8 h on one machine.

**Status: in progress.** All steps are coded; about 6 s for 3,670 × 1,700 rows (0.3 s before `isolate_lines`). Proxy AP,
weighted by the test mix:

| Wells | Raw | Cleaned |
|---|---|---|
| Tuning: 27 wells, b01–b03 | 0.244 | 0.470 |
| Check: 18 wells, b12, not tuned on | 0.233 | 0.368 |

Bilevel 0.108 → 0.407. Palette is the weak spot: b12 `f878882d` falls 0.578 → 0.285 after cleaning.

**Competition score, light model A/B** (commit `100b876`). The baseline U-Net was trained twice for 6
epochs on the same 132 b01 wells and the same crops: once on raw scans, once on cleaned ones
(`outputs/clean_default/`). Both were scored on the 84 b12 val wells, with the same post-processing (`MIN_TRACK` 100,
colour check on the raw scan). Change is the mean per-well difference ± its standard error.

| Wells | Raw | Cleaned | Change | Better / worse |
|---|---|---|---|---|
| 60 val | 0.361 | 0.368 | | |
| 24 bilevel/palette | 0.244 | 0.269 | | |
| Bilevel (17) | 0.178 | 0.251 | +0.073 ± 0.020 | 13 / 2 |
| Palette (14) | 0.264 | 0.252 | −0.012 ± 0.024 | 5 / 7 |
| RGB (46) | 0.399 | 0.400 | +0.001 ± 0.014 | 21 / 22 |
| RGBA (7) | 0.349 | 0.334 | −0.016 ± 0.038 | 2 / 3 |
| All 84 | 0.328 | 0.340 | +0.012 ± 0.011 | 41 / 34 |

* **Cleaning helps bilevel scans only.** There, invented curves fall from 21.8 to 14.8 per window. Other modes are
  flat within noise.
* **Biggest losses:** `f5f09b2c` 0.975 → 0.612 (16 % of its curve ink faded as grid), `f8e9202e` 0.540 → 0.289,
  `f27898ec` 0.564 → 0.338 (palette), `fbaf8c72` 0.389 → 0.176 (RGBA).
* **One seed per arm**, so differences of about 0.01 are not yet trustworthy; the bilevel gain is 3.6 standard errors.
* **With `MIN_TRACK` 2,400** in post-processing, both arms: raw 0.392, cleaned 0.410 (+0.018 ± 0.011); bilevel
  +0.076, palette +0.008, RGB +0.009, RGBA −0.038. It removes `f8e9202e`'s loss (fake curves from border ticks).
* **Why the other losses happen:** grid lines are faded only in part. Dark stubs stay where a curve passes (each
  crossing on `f5f09b2c`, long stretches of major lines on `f27898ec`), and a solid border becomes dashes. The model
  reads the stubs as curve ink, which splits curves and adds short flat ones. Pictures: `outputs/ab_light_compare/`.
* A light run costs about 3 h per arm: use it for yes/no questions, not for tuning constants (use the proxy score).

**Fixes after the A/B** (not yet tested with a retrained model). The stubs came from the protection
around curves on a grid colour the curves share: every grid pixel within 4 px of any ink stayed dark, and was then
darkened with the lines. Now (not on bilevel scans) only grid touching curve ink stays dark, specks under 20 px protect
nothing, and a stretch of grid line much darker than the line nearby (a curve dash lying on it) is kept. On bilevel
scans the old protection stays: there a curve lying on a black grid line (`1b9f0ece`) or crossing many (`31812e58`)
is told apart only by it. The same light model on one 1,600-row stretch, old → new cleaned scan: `f5f09b2c`
0.18 → 0.94, `f8e9202e` 0.40 → 0.55, `f27898ec` 0.30 → 0.44. Proxy AP, all / bilevel / palette / grey / RGB:

| Wells | Old | New |
|---|---|---|
| Tune | 0.469 / 0.412 / 0.308 / 0.411 / 0.533 | 0.473 / 0.412 / 0.336 / 0.435 / 0.531 |
| Check | 0.366 / – / 0.278 / – / 0.394 | 0.372 / – / 0.308 / – / 0.393 |

The RGB dips (`106ff377`, `1c3719a0`) are the proxy's 3 px curve band taking grid beside a curve, or the gaps of a
dashed curve, for curve ink: the cleaned scans look better.

**Bilevel and grey fixes** (proxy and by eye, no retrained model). Bilevel scans now use the
narrow protection too, with the curve followed along the line (see Method). Proxy AP on the 5 bilevel tune wells:
0.412 → 0.439; every well equal or better (`1b9f0ece` 0.837 → 0.861, `117a6478` 0.326 → 0.387, `231aa07b`
0.257 → 0.301), and the dark stubs at crossings are gone. In one run against the old settings, every other mode
scores the same (tune AP 0.473 → 0.478, check AP 0.367 both), as the output for RGB, RGBA and palette scans is
bit-identical. Tried and dropped:

| Variant | Bilevel AP | Why not |
|---|---|---|
| Narrow protection alone | 0.403 | loses a curve on a line (`1b9f0ece` window 0.764 → 0.479) |
| Follow, touches $\ge 20$ px | 0.433 | a curve on a line pokes out only in small bits (`1b9f0ece` window 0.574) |
| Follow, gap 60 / 120 px | 0.418 / 0.391 | keeps grid between ticks and labels dark |
| Follow on every shared-colour grid | all 0.483 (vs 0.478) | `191674b2` (RGB): whole vertical lines kept dark |

Grey darker strokes were checked by eye on the test scan `5132abaa` (spikes running to a border no longer grey;
major lines stay grid) and change nothing on the one grey proxy well, `431d1ee5` (black grid). The bilevel and grey
checks have no check-set wells: b12 has no grey scans, and the check set no bilevel ones.

**To do.**

- [ ] Find why palette well b12 `f878882d` gets worse after cleaning.
- [ ] Record the proxy AP for each step switched on alone.
- [ ] Run `--search`, then confirm the best settings on the check wells.
- [ ] Measure dot sizes on dotted curves, then choose `SPECK_MAX_AREA`.
- [ ] Check that `isolate_lines` keeps horizontal spikes and flat curve stretches (it fades straight runs ≥ 150 px in a
      grid colour).
- [ ] Aged: pale speckle left on `006edb3a`.
- [ ] Fill slivers under 15 px between packed curves keep their colour (`9d1ed28e`). Tried: a fill takes every pixel of
      its colour joined to a solid block through the bridged mask; all yellow gone, proxy unchanged. Not yet applied.
- [ ] The "curves share this grid colour" test counts all non-grid ink (text, bars, ticks) as curve ink, so it sits
      near its 25 % threshold on some scans (brown on `d364f4ba`: 20 %). Count curve-like ink only.
- [ ] Turn detected grid into neutral grey (one look for every scan); only a training run can judge it.
- [ ] `preproc_score.py` cleans each 512-row window with the full worst-case margin (1,879 rows each side): about
      8× the pixels it scores. A smaller margin would make each setting several times faster.
- [ ] Move the module to `src/rogii/preprocess.py` and find files with `rogii.paths.find`.
- [x] A/B test on the score: the same stage 3 model trained on raw strips and on cleaned strips (bilevel +0.073,
      others flat).
- [ ] Fix the losses: `f5f09b2c` (curve ink faded as grid), then `f8e9202e`, `f27898ec`, `fbaf8c72`, cleaned vs raw.
- [ ] Retrain the raw arm with a second seed to size seed noise.
- [ ] Bilevel follow-along and grey strokes: confirm with a retrained model (bilevel wells of the 84 val wells).
- [ ] Follow-along on RGB and palette scans needs a guard against noisy ink beside lines (`191674b2`): it would add
      +0.005 tune AP (grey 0.446, palette 0.350).
- [x] Decide: clean RGB and RGBA scans too, or bilevel, palette and grey only. Decided: bilevel only
      (see [the result](#result-clean-bilevel-scans-only) above).
- [x] Build the bilevel-only input (`outputs/mixed_v3`; `pipeline/unet` also takes `--images mix:<cache>`) and
      score a model trained on it: test mix $+0.017$ over raw, equal to all-cleaned.
