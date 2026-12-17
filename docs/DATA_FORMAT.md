# Training labels: format and what they look like

What the training data contains and how the labels are encoded. Numbers come from batch b12 (415 wells) unless
noted. The data itself is **not in this repo**: the licence forbids redistributing it, and the files are too big for
GitHub. See [GETTING_DATA.md](GETTING_DATA.md) to download it and look at real examples.

## In short

* **One well = one image.** A very tall scan of a printed well log (`.tif`). It is a binary image file: opening it as
  text shows random symbols, whatever the encoding. View it with `scripts/show_well.py` (or save a slice as PNG).
* **Scans come in four modes.** Training: 80 % RGB, 9 % RGBA, 6 % bilevel (black and white), 5 % palette (≤ 24
  colours). Test: 57 % RGB, 5 % RGBA, **19 % bilevel, 18 % palette**. Alpha is always 255, so `.convert("RGB")`
  loses nothing. See [What the scans look like](#what-the-scans-look-like).
* **The labels are lines.** For each well, `curves` lists the printed log curves a person traced. Each curve is a list of
  `[x, y]` points (x = column, y = row, from the top-left corner). Join the points with straight lines. `null` = a short
  break in the line.
* **The zone is where the labels count.** `zone` = rectangles around the tracks the annotators worked in. Only curves
  inside it are scored. Outside it, real curves exist but nobody labelled them.
* **The mask is the same lines, drawn as pixels.** A greyscale PNG, same size as the scan. Each pixel holds a number,
  not a colour:
  * `0` = no labelled curve here;
  * `1` = curve 0 of the `curves` list, `2` = curve 1, … (value = curve number + 1).
  * The number says *which curve* the pixel belongs to. It has nothing to do with the ink colour on the scan.
  * Values are tiny (1–43 out of 255), so a mask opened in an image viewer looks all black.
  * Lines are 3 px wide. Where curves overlap, only the later curve shows. Rebuild masks from the polylines for
    training (see [Masks](#masks-an-instance-map-not-just-01)).
* **Curves often lie on top of each other.** 27 % of all labelled length is within 4 px of another labelled curve,
  typically bundles of 3–5 curves in different colours and dash styles.
* **Test data** (`test_images_01/`, `test_images_02/`, 1,000 wells): images only. No curves, no zone, no mask.
* **A submission** is `id,curves` only: the same curve format, whole numbers. You do **not** submit a zone; the scorer
  uses its own hidden zone and ignores anything you draw outside it. Details:
  [SUBMISSION_AND_SCORING.md](SUBMISSION_AND_SCORING.md).
* **Scoring** (`tools/metric.py`, Curve-PQ): each predicted curve must follow one labelled curve within 4 px. Breaking
  a curve into pieces, merging two curves, or adding extra curves inside the zone all cost score.

Example: one row of the mask of well `f08db1c4` (b12), row 62540, columns 1112–1139:

```text
0 0 0 0 0 0 0 6 6 6 0 0 0 0 0 0 0 0 0 0 5 5 5 0 0 0 0 0
              └─────┘                   └─────┘
              curve 5                   curve 4        (a blue line and a red line on the scan)
```

The same spot as a picture, a 40 × 40 px close-up. Left: the scan. Middle: the mask, with each pixel's value printed
(colours added for display only). Right: the polylines from the CSV, where the dots are the stored `[x, y]` points.

![Mask close-up: scan, mask values, polylines](img/mask_closeup.png)

Remake it with `python scripts/show_mask.py --id f08db1c4 --batch b12 --y0 62532 --x0 1112`.

## Files per batch (b01 … b12)

| File | What it is |
|---|---|
| `train_images_bNN/<id>.tif` | The scanned log, LZW-compressed TIFF. Open with PIL and `.convert("RGB")`. Width median 1,700 px (5th–95th: 830–1,960, max 4,800); height median 52,000 rows (10,000–164,000, max 242,000). |
| `train_masks_bNN/<id>.png` | Same size as the image, 8-bit greyscale. **Instance map**: 0 = background, *k*+1 = curve *k* of the CSV row (see below). |
| `train_curves_bNN.csv` | One row per well: `id, curves, zone` (both JSON). ~400 MB per batch. |
| `train_manifest.csv` | `id, part`: which batch a well is in (500 wells per batch; b08 and b10 have 499, b12 has 415). |

Test set: `test_images_01/<id>.tif` and `test_images_02/<id>.tif`, 500 wells each (6.8 + 6.1 GB). Images only; the
ids are the 1,000 rows of `sample_submission.csv`.

## `curves`: the labels (polylines)

A JSON list of curves. A curve is a list of `[x, y]` points, where `x` = column and `y` = row, in pixels of the
original image with the origin at the top left.

```text
[                                              <- list of curves in the well
  [[327.0, 9.0], [254.0, 14.0], [228.0, 19.0], [217.0, 24.0], ...],             <- curve 0
  [[468.0, 533.0], [462.0, 536.0], null, [461.5, 540.0], [461.0, 542.0], ...],  <- curve 1, with a gap (null)
  ...
]
```

* **Coordinates are decimals** in the labels (e.g. `461.5`). **Submissions must use whole numbers.**
* **`null` = gap.** The line is broken there (a dashed curve, a curve going off-scale, a missing piece). The points
  either side are not joined. 42 % of curves have at least one gap; the median is 0 and the 95th percentile is 61.
  A curve with gaps is still **one** curve for the metric.
* **Polylines are simplified.** Vertices are not one per row: median spacing 5.8 px (5th–95th: 1.4–39 px).
  Interpolate linearly between vertices to get the line.
* **Order of points** follows the curve, normally top to bottom (increasing `y`). Curves can move sideways a lot,
  e.g. jumping from x=327 to x=208 within 25 rows at the start of a trace.

| Per well / per curve | 5th pct | median | 95th pct |
|---|---|---|---|
| Curves per well (max 43) | 1 | 4 | 22 |
| Points per curve | 163 | 2,867 | 21,797 |
| Depth covered by a curve (rows) | 1,479 | 15,583 | 107,130 |

## `zone`: where the labels are complete

A JSON list of rectangles `[x0, y0, x1, y1]` (decimals): the tracks (vertical panels) in which annotators traced
curves, limited to the annotated depth range.

```text
[[129.9, 7.2, 707.5, 23630.5], [777.7, 0.2, 1858.2, 23627.6], [153.5, 23588.0, 704.4, 26089.3], ...]
```

* Median 3 rectangles per well (5th–95th: 1–6). Typical width 240–1,050 px (one track); height up to the whole well.
* A track that changes layout further down the log gets a new rectangle (as in the example: same tracks, new rows).
* **Only the zone is scored.** Outside it there are real curves that nobody labelled. Inside it, labels are *mostly*
  complete, but annotators may have skipped some curves.
* **There is no zone at test time.** Predicting curves outside where annotators would work costs nothing, but extra
  curves inside the zone count as spurious.

## Masks: an instance map, not just 0/1

The organisers' `tools/AGENTS.md` calls the masks "0/1" and says they carry no curve identity. In fact the pixel value is the curve number.
The PNG is single-channel (PIL mode `L`, uint8): the value is an id, not a brightness or a colour.

* **value *k*+1 = curve *k*** of the well's `curves` list, in 95 % of wells. In the other 5 % the values **skip
  numbers**: the mask's largest value is higher than the number of curves, apparently because curves were removed
  from the CSV after the mask was drawn. The order is kept, so curve *k* has a value ≥ *k*+1, not always *k*+1.
* 0 = background (0.7 % of pixels are curve pixels);
* where curves overlap, **the higher number wins**. 14 % of all labelled length shows another curve's number in the
  mask; 21 % of curves are more than half hidden and 7 % are hidden completely;
* lines are drawn **3 px wide**: the centre line ± 1.5 px. 99 % of a curve's mask pixels lie within 1.7 px of its
  polyline. That is narrower than the printed ink for about half the curves (ink is 2–8 px wide, median 4).

Measured on 1,800 wells (150 per batch) with `scripts/data_stats.py`.

So `mask > 0` gives the binary target. For anything that needs curve identity (`mask == k + 1`, per-curve
channels, embeddings), **rebuild the mask from the polylines** instead: that is exact, needs no guessing about
skipped numbers, and can keep the pixels of hidden curves.

## What the ground truth actually is (read this before generating synthetic data)

Each labelled curve is the **centre line of one printed log curve**, traced by a person, inside the tracks they chose
to work in. Measured on all of b12 (2,900+ curves, 34,914 gaps):

* **One curve = one printed line** (one log, e.g. gamma ray), in one colour and line style, followed down the well.
  Two lines of the same colour in different tracks are different curves.
* **A curve only moves downward.** Along every curve, `y` never decreases from one point to the next (0 exceptions).
  Sideways movement, such as a spike, appears as consecutive points with the same or nearly the same `y`. A curve is
  therefore a function of depth: at most one x per row, apart from horizontal segments.
* **Gaps (`null`) are short interruptions**, not jumps. Rows skipped by a gap: median 55 (5th–95th: 8–336). Sideways
  shift across a gap: median 1 px (95th: 16 px). Only 0.2 % of gaps jump more than half a track width, so wrap-around
  is **not** encoded as gap + jump. Gaps mark places where the printed line is missing or broken (dashes, faint ink,
  clipped spikes), and the curve resumes right below.
* **A curve can leave its zone rectangle.** Spikes are traced past the track edge, e.g. a curve in a track spanning
  x=55–366 reaching x=600. The metric simply ignores the part outside the zone.
* **Not every visible curve is labelled.** In the example well, a dotted green curve inside the zone has no label.
  Unlabelled printed curves are normal.
* **Accuracy:** labels sit close to the ink centre (measured on 600 wells with images). Per curve, the median
  distance from the label to the ink centre is 0.6 px, and 90 % of a curve's points are within 2 px (typical curve).
  The metric's 4 px tolerance is the 95th percentile of annotation error.
* **Curves overlap a lot**, in every batch alike (1,800 wells, 150 per batch). 27 % of all labelled length lies
  within 4 px of another labelled curve. 43 % of curves share more than 30 % of their length with another; 25 %
  share more than 90 %. Per well the median overlap is small (1.4 %), but 18 % of wells have more than half their
  labelled length overlapped.
  * The typical case is a **bundle**: 3–5 curves in different colours and dash styles (solid, dashed, dash-dot)
    running within a few px of each other. 87 % of overlapping pairs differ in ink colour; 13 % have the same
    ink colour.
  * **Identical labels exist.** 3 % of wells contain two labelled curves with exactly the same points, and 9 % contain
    pairs that follow each other within 4 px over at least 95 % of both. In the six examples we looked at, these
    are separate printed curves that coincide, where the annotator reused one trace. They are not mistakes: the
    metric counts each as its own curve, so keep both.

## What the scans look like

Measured with `scripts/data_stats.py`. Scan modes and sizes come from every scan on disk: 1,915 training scans
(b01–b03, b12) and all 1,000 test scans. Everything else comes from 150 random wells per set (images of b01–b03, b12
and test; curves and masks of all 12 batches). Raw tables are in `outputs/analysis/data_stats/`.

There are three kinds of scan:

* **RGB / RGBA: digital prints.** Most are clean renders: white paper, a grey or black grid, pure ink colours,
  sometimes anti-aliased.
* **Palette: colour-reduced scans.** At most 24 colours, so soft colours and fills turn into speckled (dithered)
  patterns.
* **Bilevel: black-and-white scans of paper logs.** Ragged line edges, heavy black grid lines, text labels and
  arrows over the tracks.

### Scan modes and alpha

| Mode (PIL) | Training | Test | What it is |
|---|---|---|---|
| `RGB` | 80.4 % | 56.9 % | 8-bit colour |
| `RGBA` | 9.2 % | 5.1 % | Same as RGB plus alpha. **Alpha is 255 everywhere** in all 77 RGBA scans checked (whole image), so dropping it loses nothing. |
| `1` (bilevel) | 5.5 % | **19.2 %** | 1 bit per pixel: black ink on white |
| `P` (palette) | 4.7 % | **18.4 %** | Indexed colour; median 23 colours used (5th–95th: 18–24, max 24) |
| `L` (grey) | 0.2 % | 0.4 % | 8-bit greyscale |

The four training batches on disk have 4–8 % bilevel and 3–6 % palette each. **The test set has 3–4 × more bilevel
and palette scans than training.**

### Paper and grid

* **Paper is pure white** (255, 255, 255) in 599 of 600 training scans and 148 of 150 test scans. The exceptions
  are lavender (238, 235, 250) and an aged brown paper (200, 152, 112), both rare. A median 80 % of pixels are
  exactly the paper colour, and 15 % differ from it noticeably (ink, grid, text, fills).
* **Grid:** in RGB scans, a vertical line every 40–50 px and a horizontal line every ~20 rows, with heavier major
  lines. Inside the annotated tracks the grid is grey (≈ (128, 128, 128)) in 61–72 % of training scans, black in
  24–27 %, and coloured (blue, green, orange, yellow) in the rest.
* **Test grids are darker:** across the whole page, black vertical grid lines in 47 % of test scans against 28 % of
  training (bilevel accounts for part of this; in RGB scans alone it is 41 % against 25 %).

### Curve ink

Measured where a curve has no other labelled curve within 8 px (80 % of curves have such stretches).

| Property | Value |
|---|---|
| Colour | black 33 %, blue 20 %, red 20 %, green 19 %, magenta/purple 3 %, orange/brown 2 %, grey 2 %, cyan 1 %, yellow 0.6 % |
| Exact values | Mostly pure: black (0, 0, 0), blue (0, 0, 255), red (255, 0, 0), green (0, 128, 0) or (0, 255, 0). Less often: navy (0, 0, 128), dark red (128, 32, 32), magenta (255, 0, 255), orange (255, 160, 64), cyan (0, 255, 255). |
| Colours per well | Median 3 colour names. **In 64 % of wells two labelled curves share a colour**, so colour alone does not identify a curve. 7 % of wells are all black (94 % of bilevel wells are). |
| Width | Median 4 px (5th–95th: 2–8, max 13), the same in every mode. The mask is always 3 px. |
| Style | 79 % solid (ink under ≥ 90 % of the labelled line), 21 % dashed or dotted (50–90 %); bilevel 30 % dashed. 42 % of curves also have `null` gaps. |
| Contrast | Strong: median largest channel difference from the paper is 255, 5th percentile 198. Faint curves (< 100) are 0.4 %. |

### Clutter and scan quality

* **Fills:** solid areas (at least 9 × 9 px of non-paper colour) cover more than 1 % of the page in 32 % of training
  scans and 28 % of test; coloured fills in 25 % and 17 %. Inside the annotated tracks they are rarer: 16 % solid,
  7 % coloured, so most fills lie outside the labelled tracks.
* **Text and marks:** depth numbers between tracks, curve names and scales, and in bilevel scans labels and arrows
  drawn across the tracks.
* **Rendering quality of RGB/RGBA scans**, from distinct colours in 3,000 random rows:

| Tier | Training | Test |
|---|---|---|
| Flat: ≤ 64 colours, crisp vector print | 33 % | 24 % |
| Anti-aliased: 65–4,096 colours, soft edges | 52 % | 63 % |
| Noisy: > 4,096 colours, scan or compression noise | 15 % | 13 % |

## Preparing training data (real or synthetic)

### Real data: do this when you build training sets offline

1. **Open with `.convert("RGB")`.** It drops alpha, which is always 255. Bilevel, palette and grey scans become
   ordinary RGB.
2. **Match the test's scan mix.** Oversample bilevel and palette wells about 3–4 ×, or convert RGB crops (threshold
   or dither to bilevel, quantise to ≤ 24 colours). Training has 10 % bilevel + palette; test has 38 %.
3. **Rebuild instance masks from the polylines** (3 px, in curve order, not across `null` gaps) whenever you need
   curve identity. The PNG's numbers skip in 5 % of wells, and 21 % of curves are mostly hidden under later ones.
   For a plain curve/background target, `mask > 0` is fine.
4. **Keep overlapping and identical labels.** A per-curve output has to allow two curves on the same pixels. Bundles
   are the most common hard case, not noise.
5. **Treat pixels outside the zone as unknown, not background.** Real curves there are unlabelled. Mask them out of
   the loss, or crop inside the zone.
6. **Nothing measured calls for dropping wells.** None of the 1,800 sampled wells has zero curves, and labels sit
   within ~2 px of the ink. The oddities are the skipped mask numbers (point 3) and the rare non-white paper.

### Synthetic data: match this

| Item | What to produce |
|---|---|
| Scan modes | The test mix: 57 % RGB, 19 % bilevel (black ink only, ragged 1-bit edges), 18 % palette (≤ 24 colours), 5 % RGBA with alpha 255. |
| Size | RGB uint8, H × W × 3. W 830–2,060 px (median 1,700). For crop training, 256–1,024 px tiles are enough. |
| Paper and grid | Pure white paper. Vertical grid lines every 40–50 px, horizontal every ~20 rows, heavier major lines. Grey (128) about 60 %, black about 30 %, coloured about 10 %; black in bilevel. Black track borders, depth numbers between tracks. |
| Curves | Several vertical tracks, 1–22 labelled curves per well (median 4). Colours black / blue / red / green in about 33 / 20 / 20 / 19 %, others rare, pure RGB values; reuse a colour within a well. Width 2–8 px (median 4). About 80 % solid and 20 % dashed or dotted. `y` never goes up; spikes are near-horizontal runs. |
| Overlap | Bundles of 3–5 curves within a few px, in different colours and dash styles; sometimes two curves exactly on top of each other. Aim for 27 % of labelled length within 4 px of another curve, concentrated in about a fifth of wells. |
| Clutter | Solid or coloured fills in about 30 % of pages (mostly outside the labelled tracks), text, unlabelled curves. |
| Rendering | Of RGB pages, as in test: about 25 % flat, 60 % anti-aliased, 15 % noisy. |
| `curves` | JSON list; each curve a list of `[x, y]` with `y` non-decreasing; decimals are fine; `null` between pieces where the drawn line is interrupted (keep x continuous across the gap). |
| `zone` | List of `[x0, y0, x1, y1]`: the tracks whose curves you label. To imitate real annotation, also draw some curves you do **not** label (outside the zone, and occasionally inside it). |
| Mask | uint8, same H × W as the image; 0 = background, curve *k* drawn as value *k*+1, 3 px wide (± 1.5 px around the centre line); draw in order so later curves overwrite earlier ones where they overlap; do not draw across `null` gaps. |

The polylines are the source of truth. If your generator writes `curves` and `zone`, the mask can be rendered from
them, so the three always agree.

## See also

* [GETTING_DATA.md](GETTING_DATA.md): downloading or extracting the data, and viewing a well or its mask.
* [SUBMISSION_AND_SCORING.md](SUBMISSION_AND_SCORING.md): submission format, checking it, scoring locally, results.
* `scripts/data_stats.py`: re-measures every number in this file's scan, ink, overlap and mask sections.
