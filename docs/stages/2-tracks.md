# Stage 2: find the tracks

[← Architecture](../ARCHITECTURE.md) · [All stages](README.md)

## Status

**Done: track finder v2, judged by eye on 60 wells (seeds 0 and 1, all scan modes).** Stage 2 now runs
**before** stage 1: images are removed, tracks are found, everything outside them is blanked, and only then is the
scan cleaned. `scripts/clean_cache.py` does this for every scan and writes each scan's tracks next to it. The first
version (`rogii.tracks`, below under [Version 1](#version-1-rogiitracks)) is kept for comparison.

```text
raw scan --> remove images (rogii.images) --> find tracks (rogii.tracks2) --> blank outside tracks + 25 px
         --> stage 1 cleaning, told where the tracks are --> outside set to pure white --> <id>.png + <id>.tracks.json
```

## Run it (version 2)

**Requirements.** As stage 1 ([Setup for every stage](README.md#setup-for-every-stage)). One core per scan; about
40 s for a 40,000-row scan, tracks and cleaning together. No GPU, no training.

**Data to download.** The raw scans (any training folder, or the test folders).

**Commands** (from the repo root).

```bash
python scripts/stage2_sheets.py --seed 0                        # contact sheets: 30 random wells, 6 a sheet
python scripts/stage2_sheets.py --seed 0 --ids c633715c 7d4a432d # chosen wells (any raw folder), same rows as --seed
python scripts/clean_cache.py --val --out outputs/clean_v3      # tracks + cut + cleaning, for training and inference
```

**Contact sheets** (`outputs/stage2_order/seed<N>_sheet<K>.png`, track files in `outputs/stage2_order/tracks/`). One
row per well, three panels over the same 1,200 rows: the raw scan with version 1's borders; the scan with images
removed (pink) and version 2's borders; the cut and cleaned scan, which is what the network sees. Wells are drawn per
scan mode (12 RGB, 4 RGBA, 7 bilevel, 7 palette): test has 3–4 × more bilevel and palette scans than training.

**Outputs of `clean_cache.py`:** `<out>/<raw folder>/<id>.png` (cleaned, white outside the tracks) and
`<id>.tracks.json` (the bands). `--no-cut` gives stage 1 alone (the original order).

### Which pixels are in a track

Later steps read the JSON, never the picture:

```python
from rogii import cut
lab = cut.labels("outputs/clean_v3/train_images_b01/0018ca82.tracks.json", H, W)   # int16 (H, W)
# k > 0: inside track k (left to right); 0: outside every track; -1: row kept whole (no long border found there)
inside = cut.inside(lab)        # bool, lab != 0
```

* Borders are interpolated row by row, so a skewed border is a slant, not steps. They ramp over half a block where
  neighbouring blocks differ by at most `CHAIN_TOL`, and step where the layout changes.
* Every track has both borders. A track that runs to the scan's edge has its border at $x = 0$ or $x = W - 1$: the
  rightmost track's right edge is the scan's last column when no ruling line was found there.
* The cleaned scan keeps `TRACK_PAD` = 25 px outside each border (spikes overshoot it); `cut.inside(lab, pad=25)`
  gives exactly the pixels kept.

## How version 2 works

`src/rogii/tracks2.py` (finder), `src/rogii/images.py` (image removal), `src/rogii/cut.py` (cut and clean). Each
parameter has a "symptom → which way to move it" note at the top of its file.

**1. Images out first** (`rogii.images`). Anything that is not curves, grid or text, and would look like ruling:

* photos and colour maps: solid at least 25 px both ways, dark on average, not one flat pale colour (a flat pale
  colour is a shaded track, kept);
* black blocks: solid at least 81 px both ways (a dense black curve bunches 25–60 px);
* striped image logs: vertical ink runs covering $\ge 15\,\%$ of every 31 px window, with no horizontal ruling;
* holes the image mask encloses (labels printed on an image log).

**2. Ruling per 400-row block.** As version 1, with these changes:

* ruling ink is measured from the local paper (median over 31 px), at darkness $\ge 15$: faint grey grids count,
  tinted paper does not;
* only **thin** horizontal runs are ruling (paper 4 px above and below): stripes and colour maps are not;
* bilevel scans bridge gaps up to 25 px (dashed grids); ruling is pooled with 1 block each side (2 on bilevel);
* a stretch ruled by only 1 line per block counts where $\ge 4$ vertical grid lines back it;
* stretches split at a depth-column gutter (a gap between vertical lines $\ge 2 \times$ its two even neighbours), and
  where the grid ends at a line on a stretch's first or last gap;
* an end with no vertical line under it moves out to the next line within 150 px, past a dense curve.

**3. Sustained borders over the whole scan.** Most borders run the whole scan, so a short one is noise (a near-vertical
curve, a text column, an image edge).

* Track ends of consecutive blocks join into borders within `CHAIN_TOL` = 35 px (skew; either line of a double
  border). Blocks are not merged first: a skewed border drifts a few px per block.
* A border is **long** if it covers $\ge \min(0.3\,H,\ 20{,}000)$ rows and is steady: mean move between blocks
  $\le 6$ px (label text edges wander 8–10 px).
* **Layout sections.** Where $\ge 2$ long borders end or start within 1,200 rows, the scan changes layout; each
  section ($\ge 4{,}000$ rows) gets its own long borders.
* Tracks are built from long borders only; a long border whose partner is short runs to the next long border or the
  scan's edge. A ruled area between long borders that no track covers becomes a track if ruled over
  $\ge 50\,\%$ of its rows (curve columns 0.67–0.92, a depth column 0.12). Border $x$ is the median over 7 blocks.
* A section with no long border is not trusted: kept whole (label $-1$).

**4. Cut and clean** (`rogii.cut`). Per strip of 6,000 rows with stage 1's margin: remove images, blank outside the
tracks + 25 px, `preprocessing.clean(tracks=…)` (horizontal grid must span 0.6 of the track, vertical grid must be
thin; the unruled-column and off-grid rules are skipped since the cut did that), set the outside to white again.

**Judged by eye (seeds 0 and 1, 60 wells).**

* **Fixed**:
  * `c633715c`: borders broken in two, now continuous slants (skew);
  * `7d4a432d`, `01eb41d9`: a border cut through a curve where the layout changes part way; now each section gets its
    own borders;
  * `38c0e812`: a text column's edge cut a curve (now must be steady);
  * `3dd625d6`: tinted paper read as ruling;
  * `0018ca82`, `20040336`, `461bc809`, `13c6c6de`: sparse grids, ends hidden by curves, depth columns, log-grid
    decades.
* **Open**:
  * `0434ddfb`: a perfectly straight black curve is faded by stage 1's vertical-grid rule (it is a vertical line);
  * `1b9f0ece`, `1f07ab91`: leftovers of image tracks;
  * `fef976a7`: where a thick curve covers the border line, the end moves 22 px out to aligned depth digits (no curve
    cut);
  * `55b966ac`: a grey strip at the right edge;
  * `03e8abe3`: black-block edges.

**Labelled curves outside the tracks** (40 training wells, before the fixes): 0.69 % of points, mostly 3
wells with a missed track; elsewhere $< 0.1\,\%$ past 10 px.

**To do.**

- [ ] Score the U-Net on scans cleaned this way (`outputs/clean_v3`) vs `--no-cut`, per scan mode.
- [ ] `0434ddfb`: a black curve 17 px beside a black major line stays straight for 100–525 rows at a time, stepping
      2–3 px sideways (`bent_runs` reads a small step as the line going on), so stage 1 fades its straight pieces as
      vertical grid. Tried, none safe yet:
      * pieces must be $\ge 1{,}000$ rows unbroken: keeps the curve (inked rows 0.60 → 0.96), but a faint palette grid
        also breaks into 300–970-row pieces (`1f4a701d`: 1.4 % of pixels left dark);
      * rows of pieces in the same column: curve 1,078–1,331, faint grid 852–3,257 of 6,000; they overlap;
      * only for pieces darker than the usual grid tone: no effect, since black lines are the usual tone on `0434ddfb`.

      Next idea: a stepped curve's pieces join end to end with a 1–6 px sideways offset; a grid line's never do.
- [ ] Dividers are not found in version 2; use version 1's as a soft cost if stage 4 needs them.
- [ ] Show the borders in the viewer (`python -m viewer`).

## Version 1 (`rogii.tracks`)

### Run it (version 1)

**Superseded by version 2** (above); kept for comparison and for its dividers. The training zones are not ground truth for track borders, so
the borders are checked by drawing them on scans (contact sheets, below), raw and cleaned side by side. Track files
for the 84 b12 val wells (from raw scans) are in `outputs/tracks/`.

**Requirements.** See [Setup for every stage](README.md#setup-for-every-stage) for Python and the data folder. One CPU core per well, 5–10 s a well; memory stays small (400 rows at a time). No
GPU, no training.

**Data to download.** The raw scans of the wells you want tracks for (any training folder, or the test folders). For
contact sheets, also their cleaned scans: a cache made by `scripts/clean_cache.py` (stage 1), `outputs/clean_v2` by
default. To compare with the zones: `train_curves_b01.csv`–`b03.csv` and `train_curves_b12.csv` (root files) and those
batches' images.

**Commands.** `rogii.tracks` runs from `src/`; the rest from the repo root.

```bash
cd src && python -m rogii.tracks --seed 0 && cd ..                   # contact sheet: 6 random wells, raw | cleaned
cd src && python -m rogii.tracks --seed 7 --n 4 --mode 1 P && cd ..  # 4 bilevel or palette wells
cd src && python -m rogii.tracks --ids f107033c fb5d9590 --zones && cd ..   # chosen wells, zone ticks drawn too
cd src && python -m rogii.tracks --write b12 && cd ..                # track files outputs/tracks/<id>.json (raw scans)
cd src && python -m rogii.tracks --write test_images_01 --cleaned && cd ..  # ... from the cleaned scans instead
python scripts/eval_tracks.py --ids b12:f3420edc b12:fb5d9590        # agreement with the zones (NOT accuracy)
python -m pytest tests/test_tracks.py                                # synthetic-log unit tests
```

**Contact sheets.** `python -m rogii.tracks` picks `--n` random wells (default 6) among those with a cleaned scan in
`--images` (default `outputs/clean_v2`) and their raw scan on disk. It runs `find_tracks` on the whole raw scan and on
the whole cleaned scan, then draws the same `--rows` rows (default 1,500, chosen at random between 10 % and 90 % of
the height) of each, side by side, at `--scale` (default 0.5). The same `--seed` gives the same wells and rows, as
long as the cache holds the same wells. Saved as `outputs/tracks/contact_seed<N>.png` (`contact_ids.png` with
`--ids`). Colours: green = track ends, orange = strong dividers, thin yellow = other dividers, blue tick at the left =
a new band starts, magenta (with `--zones`) = zone edge moved 25 px in. About 1 minute for 6 wells with 4 processes.

**Outputs:** `outputs/tracks/<id>.json` (format in [Data contracts](../ARCHITECTURE.md#data-contracts)) and the
contact sheets `outputs/tracks/contact_*.png`.

### How version 1 works

What `find_tracks(path)` does to one scan. Every step is in `src/rogii/tracks.py`; the numbers are the parameters at
the top of the file.

```mermaid
%%{init: {"themeVariables": {"fontSize": "18px"}, "flowchart": {"nodeSpacing": 40, "rankSpacing": 50, "padding": 16, "wrappingWidth": 340}}}%%
flowchart TD
    SCAN["Scan file, any mode<br/>(raw .tif or cleaned .png)"]
    BLOCK["Cut into blocks of 400 rows<br/>+ 100 rows of context above and below"]

    subgraph ONE["Each block: block_layout"]
        INK["Ink: darkest of R, G, B divided by the local paper colour<br/>(max filter at 1/8 size); ink if 40 or darker"]
        VR["Vertical runs: at least 150 rows,<br/>gaps up to 9 rows bridged, 1 px sideways drift allowed"]
        HR["Horizontal runs: at least 100 px,<br/>gaps up to 9 px bridged"]
        VL["Vertical lines: columns covered 80 % or more,<br/>at most 12 px wide, standing out from 3 px beside<br/>→ position x and weight = width × darkness"]
        RC["Ruled columns: crossed by 3 or more separate<br/>horizontal lines and 0.6 % of the rows"]
        ST["Ruled stretches: at least 60 px wide,<br/>gaps up to 15 px bridged"]
        SN["Snap each end to the nearest vertical line<br/>within 12 px → track [x_left, x_right]"]
        DV["Dividers: lines inside the track weighing<br/>1.3 × the track's median or more<br/>+ cues: top (heaviest?), spacing (grid changes?)"]
    end

    subgraph ALL["Whole scan: merge_blocks"]
        LONE["A lone block that differs from two neighbours<br/>which agree takes their layout (titles, labels)"]
        BAND["New band when any border moves more than 6 px<br/>from the band's first block (skewed scans drift)"]
        MED["Band borders = median over its blocks;<br/>a divider is kept if half the blocks have it"]
    end

    OUT["Bands: y0, y1, tracks, dividers<br/>→ outputs/tracks/id.json"]
    SHEET["Contact sheet: raw | cleaned,<br/>borders drawn, judged by eye"]

    SCAN --> BLOCK --> INK
    INK --> VR --> VL
    INK --> HR --> RC --> ST --> SN
    VL --> SN
    SN --> DV
    VL --> DV
    DV --> LONE --> BAND --> MED --> OUT
    OUT --> SHEET
```


**Purpose.** Find the vertical panels (tracks) that curves live in, so the path finder knows where a curve should stay.

**Inputs → outputs.**

* A scan file (any PIL mode). It is decoded once and handled 400 rows at a time, so memory stays small.
* → bands of rows with the same layout. Each band has its track borders `[x_left, x_right]` (int, scan columns), and
  the *dividers* inside them: lines heavier than the grid, which may split a track into sub-tracks.
* Saved as `outputs/tracks/<id>.json` (see [Data contracts](../ARCHITECTURE.md#data-contracts)).

**Method** (`src/rogii/tracks.py`, no training).

* **A track is a panel ruled with a grid.** Its horizontal grid lines run from its left border to its right border
  and stop there. The depth column, image logs and margins have no such lines. So:
  1. **Ink.** Paper flattened on the darkest channel at ⅛ size (stage 1's flatten, about 10 × cheaper), then ink
     $\ge 40$.
  2. **Ruled columns.** Horizontal runs $\ge 100$ px, with gaps up to 9 px bridged (dotted bilevel grids). A column is
     ruled if those runs cover $\ge 0.6\,\%$ of a block's rows **and** are at least 3 separate lines. With one line
     allowed, a single depth line across the depth column joined two tracks.
  3. **Tracks** are stretches of ruled columns at least 60 px wide, with gaps up to 15 px bridged.
  4. **Snap.** Each end of a track snaps to the nearest full-height vertical line within 12 px. A vertical line is a
     column covered $\ge 80\,\%$ by vertical runs $\ge 150$ rows, allowed to drift 1 px sideways. It must also stand
     out by 0.3 from the columns 3 px beside it (a solid fill is not a line) and be at most 12 px wide.
* **Dividers.** These are lines inside a track that weigh at least 1.3 × the track's median line, where
  weight = width × darkness. Each carries two cues:
  * *top*: its weight over the heaviest other line in the track;
  * *spacing*: the grid spacing on its wider side over that on its narrower side. A log grid next to a linear one gives
    more than 1.
  * `tracks.strong(d)` is true if $\text{top} \ge 1.15$ or $\text{spacing} \ge 1.5$.
* **Bands.** The layout is measured per block of 400 rows. A lone block that differs from two neighbours that agree
  takes their layout (a title across the tracks). A new band starts when any border moves more than 6 px from the
  band's **first** block. Comparing with the previous block instead let a skewed scan chain into one band. Borders
  are the median over the band's blocks. A divider is kept if at least half the blocks have it.

**Key parameters** (top of `src/rogii/tracks.py`, each with a "symptom → which way to move it" note).

| Parameter | Value | Note |
|---|---|---|
| `BLOCK`, `MARGIN` | 400 rows, 100 rows | Layout per block; context rows for the filters |
| `INK_THRESH` | 40 | As stage 1 |
| `V_LEN`, `V_GAP`, `V_SLACK`, `V_COVER`, `V_PEAK`, `V_MAX_W` | 150, 9, 1, 0.8, 0.3, 12 | Vertical lines |
| `H_LEN`, `H_GAP`, `H_TRACK`, `H_LINES`, `H_CLOSE` | 100, 9, 0.006, 3, 15 | Ruled columns |
| `MIN_TRACK_W`, `SNAP` | 60 px, 12 px | |
| `DIV_RATIO`, `DIV_TOP`, `DIV_SPACING` | 1.3, 1.15, 1.5 | Dividers listed / strong |
| `MERGE_TOL` | 6 px | Bands |

**How we test it: by eye.** Make contact sheets with a few seeds (`python -m rogii.tracks --seed N`), include
bilevel and palette wells (`--mode 1 P`), and look for:
* a track missed, or two tracks merged (across the depth column, or with an image log or colour image beside it);
* a track end on the wrong line, or not on a line at all;
* a grid line taken as a strong divider, or a clear sub-track line missed;
* many bands where the layout does not change (blue ticks), or a skewed scan whose borders drift off the lines;
* raw vs cleaned: does the cleaned scan keep the grid the finder needs?

Unit tests on a synthetic log are in `tests/test_tracks.py`: two tracks with a divider, a skewed scan and a dotted
bilevel grid.

* **Zones are not ground truth.** Annotators drew zones loosely and sometimes stopped them at an inner line, so the
  zone numbers below say how often the borders agree with the zones, not how often they are right. Checked by eye
 : `f107033c` clean; `f286a821` right (its zone stops at an inner divider); `fb5d9590` (bilevel) right,
  zone 25–60 px off; `f3420edc` wrong (an image log and a colour image are merged into the curve track).
* **How the zones are compared** (`scripts/eval_tracks.py`). Zone edges are often 25 px outside a border (median 25.0
  px over 200 edges, 93 % within 3 px), so the zone edge moved 25 px in is compared with the detected borders, within
  5 px. On skewed scans the zone is drawn around the drift, so each zone edge is compared with the outermost position
  of the detected border over its rows. Sets: 30 wells each from b01, b02 and b03, and the 84 b12 val wells.

**Agreement with the zones (v3, `outputs/tracks_eval/v3/`). Not accuracy.** Each figure is a share of zone edges
that a detected border matches: "track ends" counts the ends of detected tracks only; "+ strong dividers" also counts
`tracks.strong` dividers. "Near a zone edge" is the share of detected track ends inside a zone that lie within 5 px of
one of its edges, row by row (so a skewed scan scores low even where its borders are right).

| Wells | Zone edges | Track ends | + strong dividers | + any divider | Track ends near a zone edge |
|---|---|---|---|---|---|
| b01–b03 | 610 | 0.618 | 0.784 | 0.926 | 0.970 |
| b12 | 587 | 0.698 | 0.806 | 0.888 | 0.840 |
| b12 bilevel | 120 | 0.833 | 0.833 | | 0.420 |
| b12 palette | 120 | 0.708 | 0.750 | | 0.758 |

* **About a third of zone edges are inner lines, not track ends.** Which inner line an annotator split on varies:
  in `002c9114` it is one of three equal major lines; in `00280750` the heaviest; in `ff8cf893` where a log grid meets
  a linear one. The divider thresholds (`DIV_TOP`, `DIV_SPACING`) were picked by agreement with the zones, so treat
  them as unchecked until the contact sheets say otherwise. Use dividers as a soft cost, never a wall.
* **Labelled curves stay inside the detected tracks:** points more than 5 px outside every detected track are 0.1 %
  (b01–b03) and 1.4 % (b12). This only shows the tracks are not too narrow; a track that is too wide passes too.
* **Speed.** One core: 5 s for `002c9114` (80,000 rows) and 10 s for `00280750` (92,000 rows, many more lines).

**To do.**

- [x] `src/rogii/tracks.py`: ruled columns, vertical lines, snapping, dividers, bands.
- [x] Compare with the zone edges (`scripts/eval_tracks.py`): agreement only, not accuracy.
- [x] Measure how often labelled curves leave the detected tracks: 0.1–1.4 % of points.
- [x] Contact sheets for checking by eye: `python -m rogii.tracks --seed N`, raw and cleaned side by side.
- [ ] Judge the contact sheets (several seeds, all modes); decide raw or cleaned scans as input; record verdicts here.
- [ ] `f3420edc`: an image log and a colour image beside the curve track are taken into the track; keep only ruled
      columns with thin-line curves.
- [ ] Worst wells: `262a5b63`, `f505f7ee`, `f3420edc` (RGB). On `fb286385` (3,647 px wide) the zone offset is
      13–21 px, not 25.
- [ ] Palette: check by eye whether fills or coloured text create ruled stretches.
- [ ] Dividers: learn which lines annotators split on (LightGBM on line features, once it is installed), or let
      stage 4 decide from curve evidence.
- [ ] Run on the 1,000 test scans (`--write test_images_01`, `--write test_images_02`); check by eye on 2 per scan mode.
- [ ] Show the borders in the viewer (`python -m viewer`).
