# Error viewer

A local web page for finding out **where and why a model loses score**. It shows a well's scan, the model's
probability map and the curves it traced side by side, lists every error as a card ranked by how much score fixing
it would win, and lets the team write notes that everyone sees after a `git pull`.

In the viewer, **gt** means ground truth: the labelled curves.

* **b12 wells (84, have gt, scored):** the baseline's 60 validation wells plus the 24 bilevel/palette wells in
  `configs/val_b12_bilevel_palette.txt`. Each well has a score and error cards.
* **TEST wells (150, no gt, not scored):** 50 bilevel, 50 palette and 50 RGB scans from the test set
  (`configs/viewer_test_wells.txt`), because the test set has 3–4 × more bilevel and palette scans than training.
  The page turns amber and says so: there is no score and no error list, only the model's output and your notes.

## Open it

From the repo root:

```bash
.venv/bin/python -m viewer
```

This starts the server and opens <http://127.0.0.1:8766> in your browser. Leave the terminal open; **Ctrl+C** stops
it. (With the virtual environment activated, `python -m viewer` is the same.)

| You want to… | Run |
|---|---|
| Open it | `.venv/bin/python -m viewer` |
| Use another port, no browser tab | `.venv/bin/python -m viewer serve --port 8770 --no-browser`, then open <http://127.0.0.1:8770> |
| See the versions and their scores | `.venv/bin/python -m viewer list` |
| Pick up new code after `git pull` | Ctrl+C, run it again, reload the tab |
| Make every well open at once (scan and cleaned scan) | `nice -n 10 .venv/bin/python -m viewer tiles` (once; about 1 min a well, 2 processes, about 2 GB of memory each for the longest scans: `--procs 1` while other big jobs run). Ctrl+C stops it cleanly; run it again to carry on, and for wells cleaned since |

**How images load.** The page asks only for the 256 px tiles on screen, then the ring around them (half a screen
above and below, a tile either side) so a scroll finds them ready. The server reads each tile from the well's
**tile pack** (`outputs/viewer/cache/tiles/`): every tile at every zoom, already a PNG, so a tile takes a few ms and
nothing is decoded. A well with no pack yet decodes its whole scan for the first tile (2–6 s), as before, and writes
its pack in the background: from then on it opens at once. `tiles` writes the packs of all 234 wells ahead of time;
a pack is rewritten when its scan or cleaned scan changes.

If it says **port 8766 is already in use**, a viewer is already running: open <http://127.0.0.1:8766> and reload.
The server only answers on this machine (`127.0.0.1`); each person runs their own.

The address bar keeps the set, well, version, comparison and view (`?set=b12&well=…&v=…&y=…`), so a link takes a
teammate to the same spot if their viewer has the same versions.

## First time on a machine

**Copy someone's versions if you can.** It takes minutes. Running `setup` yourself takes about 2 hours of computer
time (unattended: you can leave it, or use the viewer on the b12 wells while it runs).

### Quickest: copy someone else's versions

Everything `setup` builds is in `outputs/viewer/versions/`, which is not in git: about 1.3 GB, almost all of it
probability maps. Whoever has it zips it:

```bash
(cd outputs/viewer && zip -qr ~/Desktop/viewer-versions.zip versions)
```

and sends it (Google Drive, AirDrop). You unpack it from the repo root and open the viewer:

```bash
mkdir -p outputs/viewer && unzip -q ~/Downloads/viewer-versions.zip -d outputs/viewer
.venv/bin/python -m viewer list      # the versions and their scores
.venv/bin/python -m viewer
```

You still need the competition scans in `data/raw/` (b12 and test, [GETTING_DATA.md](GETTING_DATA.md)): the viewer
draws them. You don't need the checkpoint, and you don't need `outputs/viewer/cache/` (it rebuilds itself).

### Or build them yourself: `setup`

`setup` runs the model over every scan to make its probability maps (the slow part), traces the curves from the maps,
and scores the b12 wells. You need:

1. The competition data in `data/raw/`: the **b12** batch (images and `train_curves_b12.csv`) and the **test
   images** with `sample_submission.csv` ([GETTING_DATA.md](GETTING_DATA.md)).
2. The project's `.venv`.
3. **`checkpoints/baseline_b01_132w.pt`**, which is not in git (`checkpoints/` is ignored): train it as in
   [GETTING_DATA.md](GETTING_DATA.md#getting-the-trained-model).

Then build the two starting versions:

```bash
caffeinate -i .venv/bin/python -m viewer setup     # caffeinate keeps the Mac awake until it finishes
```

| Step | Time on a Mac |
|---|---|
| Probability maps for the 84 b12 wells: copied from `outputs/probs_baseline_b01_132w/` if you have it, otherwise predicted | 0, or about 40 min |
| Curves and scores for `baseline_b01_132w`, then `baseline_mintrack2400` (the same maps with `MIN_TRACK` 2,400) | about 5 min |
| Maps and curves for the 150 test wells | about 1–1.5 h (long wells take several minutes each) |

Add `--skip-test` to stop after the b12 wells. Running `setup` again is safe: it skips wells that already have a map.
You can use the viewer while it runs; the test wells read **no curves yet** until their curves are written, at the
very end.

**Expected scores** after setup (also a check that your data and checkpoint match):

| Version | 60 val wells | 24 bilevel/palette | All 84 (what the viewer shows) |
|---|---|---|---|
| `baseline_b01_132w` | 0.4076 | 0.330 | 0.385 |
| `baseline_mintrack2400` | 0.459 | 0.422 | 0.449 |

## Where the versions come from

The line under the scores (4 in [the screenshot](#the-screen)) says where the selected version comes from. The two
that `setup` builds:

| Version | What it is |
|---|---|
| `baseline_b01_132w` | **The organisers' baseline method, trained by us.** The U-Net and post-processing from their notebook (`baseline/rogii-baseline-unet-2gpu-local.ipynb`, reproduced in `src/rogii/`), trained on an Apple-silicon Mac on 132 b01 wells, 14 epochs: `checkpoints/baseline_b01_132w.pt` (b01: the training batch; 132w: 132 wells). It is **not** the organisers' own model, which is the same recipe trained on 500 wells (about 0.42 on the public leaderboard). Every number in [BASELINE_ANALYSIS.md](BASELINE_ANALYSIS.md) comes from it. |
| `baseline_mintrack2400` | **Our post-processing change, not a new model.** The same maps as `baseline_b01_132w`, with `MIN_TRACK` raised from 100 to 2,400: traced pieces shorter than 2,400 skeleton pixels are dropped. The cheapest win in [BASELINE_ANALYSIS.md](BASELINE_ANALYSIS.md): +0.052 on the 60 val wells and +0.093 on the 24 bilevel/palette wells, no well worse. |

For a version you add, the line names what it was built from: the checkpoint, the base version and its settings, or
the curves file. Say who made it and how with `--note` (or **Where it comes from** in the page's form), for example
`--note "trained on b01–b11 on Kaggle, 30 epochs"`.

## The screen

![The viewer on a b12 well, its parts numbered](img/viewer_screen.png)

*`baseline_mintrack2400` against `baseline_b01_132w` on b12 well `f2c15f2a`, all four panes in the 2 × 2 layout, zoomed
in on a missed curve (gt 0). Pane 2 shows the model's skeleton lies on its ink (black all along the band); pane 3 shows
post-processing turned it into pred 0, mostly thin pieces the metric ignores, with spurs. (Taken before those pieces were
drawn red dotted.)*

| # | Part | What it is for |
|---|---|---|
| 1 | Set | b12 (has gt, scored) or TEST (no gt, not scored: the page turns amber). Key `t` |
| 2 | Version, vs | the version you look at, and one to compare it with |
| 3 | Score line | the version's score, its change against `vs`, per scan type, the test-mix estimate, per window, this well |
| 4 | Where it comes from | what the version was built from, and its note ([above](#where-the-versions-come-from)) |
| 5 | + Add version | build and score a new version |
| 6 | Wells | each well's score and change against `vs`; sort, or filter by id or scan type. Scrolls |
| 7 | Whole well | each window's score (red to green) and a yellow tick per error, gt errors left and pred errors right; click or drag to jump |
| 8 | Pane bar | show or hide each of the 4 panes, lay them out side by side or 2 × 2, or reset them |
| 9 | Pane settings | what the pane draws ([below](#the-panes)) |
| 10 | ⓘ colours | hover it to see what every colour in that pane means, for its current settings; click to keep it open |
| 11 | Pane 1: the result | the scan with each gt curve as a see-through band and each pred curve as a line, a colour and a label per curve; every error ringed in yellow and named |
| 12 | Pane 2: the model | the pred skeleton over `gt only`: black within 4 px of a gt curve, grey elsewhere. A band with no black is ink the model did not find |
| 13 | Pane 3: post-processing | the pred curves over the pred skeleton they were traced from: red dotted where the metric drops them, bare skeleton where post-processing dropped it |
| 14 | Pane 4 | the pred probability over the scan (hidden at first) |
| 15 | Window label | one 1,600-row scoring window: its score, pairs and spurious count |
| 16 | Readout | two fixed lines (so the panes never move): the curve under the pointer, its error and which card a click opens; then the zoom, row, column and well |
| 17 | Error list controls | this well or all wells, the order, a chip per error type with its count (hover for what it means, click to hide or show), and **Notes: all / with notes / without notes** |
| 18 | Error card | one error and its cost. Click it to fly every pane there, or click the error in a pane to open it; type a note in its box ([Notes](#notes)) |
| 19 | Notes bar | how many of your notes are not shared yet, and the **Share my notes** button that commits and pushes them |
| 20 | Dividers | drag to widen or narrow the wells list and the error list; double-click to reset |

**Top bar (1–5).** Switch between b12 and TEST (key `t`), pick a version, and optionally a second version to compare
against (`vs`). On b12 the score line gives:

* the version's mean well score, and its change against the `vs` version on the wells both have;
* the score per scan type (RGB, bilevel, palette) with the number of wells;
* the **test mix** estimate, the per-type scores weighted by their shares of the 1,000 test scans:
  $0.624\,S_{\text{RGB}} + 0.192\,S_{\text{bilevel}} + 0.184\,S_{\text{palette}}$;
* the mean pairs, missed and spurious curves per 1,600-row window, and the current well's score.

On TEST it reads **not scored (no gt)**.

**Left (6, 7).** The wells, sortable by id, score, change against `vs`, or scan mode; type `P`, `1` or `RGB` in the filter
to see one scan type. Below, the minimap shows the whole well with each window's score (red to green) and a tick per
error; click or drag on it to jump.

### The panes

Up to four panes pan and zoom together; side by side or 2 × 2, the same row of the scan is at the same height on
screen in every pane. Click a pane to select it (blue border). Each pane draws, from the bottom up:

| Setting | Choices |
|---|---|
| `image` | `none` (a plain white page, black under `pred prob`); `scan`; `cleaned scan` (what the next model is trained on, from `outputs/mixed_v3`: bilevel scans after stage 2 and stage 1, i.e. images removed, white outside the tracks, grid and noise faded; every other scan raw, labelled so in the legend; set `ROGII_CLEANED` to show another cache, e.g. `outputs/clean_v3` for every scan cleaned; a well not cleaned yet says so); `gt only` (a white page, each gt curve a band in its own colour, labelled gt 0, gt 1, …); `pred skeleton` (the pred skeleton black on white). Under `pred prob` the white pages turn black so the heat colours show. The slider beside it is the image's opacity: towards 0 it fades into that plain page (Space shows it at full strength). `band` (shown with `gt only`) sets how wide the gt bands are |
| `overlay` + slider | one prediction layer over the image, and its opacity: `none`, `pred prob` (heat colours, below) or `pred skeleton` (the centre line of the pixels at or above the version's threshold, 0.15 for the baselines; pink and thickened so it shows) |
| `curves` + `gt width` | the traced curves, which are what gets submitted and scored ([below](#the-curves)): `none`, `gt`, `pred`, `gt + pred`, `gt + pred + errors`; `gt width` (shown when the gt is drawn) sets how wide, up to ±4 px of the scan (the metric's tolerance) |
| `scored zone` | a solid orange frame around the area the metric scores; everything outside it is ignored |
| `tracks` | stage 2's track borders (from `<id>.tracks.json` beside the cleaned scan), dashed cyan: the cleaned scan keeps what is inside them (plus 25 px for spikes) and whitens the rest; rows where no tracks were found (kept whole) shaded grey. Only for wells already cleaned |
| `windows` | the 1,600-row scoring windows, with each window's score, pairs and spurious count |
| `ⓘ colours` | what every colour in the pane means, for its current settings |
| `adjust ▾` | the scan's contrast and brightness (faint ink), grey, and the curves' opacity |
| `×` | hide the pane (the pane bar shows it again) |

Hover a drop-down to see what its current choice shows. The four panes start as the three steps of finding a root
cause, plus one:

1. **the result:** the scan with `gt + pred + errors`: which curves cost score, and how;
2. **the model:** `gt only` with the `pred skeleton`: does the model's output lie on the gt ink?
3. **post-processing:** `pred skeleton` with the `pred` curves: did post-processing trace that ink into whole curves?
4. (hidden) the scan with `pred prob`: how sure the model was.

Your changes, the layout and the side panels' widths are kept in this browser; **reset panes** in the pane bar puts them
back. **Hold Space** to see the `vs` version (B) in place of the version (A), and let go to see A again: every
layer, curve and error ring switches, and a yellow label names the version drawn. **Hold H** to hide everything
over the image (Space does this too when no `vs` version is picked).

**The prediction against the gt.** With image `gt only` and overlay `pred skeleton`:

| Colour | Means |
|---|---|
| black | pred within 4 px of a gt curve, where it can count |
| grey | pred away from every gt curve: the model fired on other ink or paper |
| a band with no black on it | gt ink the model did not find |

The band is ±4 px around the gt curve (the metric's tolerance) to scale at zoom 1:2.7 and closer; zoomed further out it
stays 3 px wide, so it is then wider than the tolerance. The skeleton is the model's output before post-processing: a
gt curve can be black here and still have a **Missed** card, when post-processing dropped those pixels or cut them into
pieces too short to score (pane 3 shows which). Click grey skeleton for the error card nearest it.

**Why there is no pred mask layer.** The mask is only the probability at or above the threshold (0.15): `pred prob`
shows the same pixels and how sure the model was, the skeleton is what post-processing actually uses, and the threshold
barely moves the score (0.08–0.5 all within 0.01, [BASELINE_ANALYSIS.md](BASELINE_ANALYSIS.md)).

**`pred prob` colours**, how sure the model is that a pixel is curve. See-through below 0.5, solid from 0.5:

| Colour | Probability |
|---|---|
| dark red, faint | 0.1–0.3: unsure, but already kept by post-processing (threshold 0.15) |
| red to orange | 0.3–0.6: likely curve |
| yellow | 0.6–0.85: sure |
| white | 0.85–1: certain |

### The curves

| `curves` | Draws |
|---|---|
| `gt` | each gt curve as a thick line |
| `pred` | each pred curve exactly as submitted: a 2 px line in its colour where the metric scores it, red dotted (same width) where it drops it |
| `gt + pred` | gt as a wide see-through band, pred as a line on top |
| `gt + pred + errors` | the same, with every error ringed in yellow and named beside it (`missed · gt 0`, `spurious · pred 3`); click the ring or the name for its card |

Every curve has a colour and a label (`gt 0`, `pred 3`), the numbers the error cards use. There are six colours, so
on a busy page some repeat, but never on two curves within 60 px of each other, and the pred curves spread over all six
instead of piling onto one: each takes the colour fewest pred curves around it have (in its window and the ones above
and below), avoiding the gt curves' colours while it can and never taking the colour of a gt curve within 60 px. The
see-through gt band is a paler shade of its colour; pred lines are always at full strength. Hover a curve and the
readout names it.

**`gt width`** (beside `curves`, shown when the gt is drawn) sets how wide the gt is drawn, in pixels of the scan:
±1 to ±4 px around each gt curve. The far right, ±4 px, is the metric's tolerance, so a pred line inside the band is
close enough to count. The band is drawn to scale, but never under 2 px on screen, so zoomed out it is wider than the
tolerance; hover the slider for its width at the current zoom.

**`band`** (beside `image`, shown with `gt only`) sets how wide the gt bands on the `gt only` image are, 1–40 px on
screen. Far left (0) is the default: ±4 px, the metric's tolerance, to scale (never under 3 px; 2.5 px under
`pred prob`). The black/grey split of the pred skeleton always uses ±4 px, whatever the band.

**Red dotted: what the metric drops.** The zone is not the whole rule. The metric resamples every curve at 1 px, cuts
the well into 1,600-row windows, clips each curve to the zone inside each window, and then drops every run under 50 px
and any curve with under 50 px left in that window (`tools/metric.py`, `MIN_LEN`). `pred` draws what survives as a solid
line in the curve's colour and everything else as a red dotted line of the same width. That includes stretches outside
the zone, stubs cut off by the zone edge or a window line, and, above all, short pieces. A submitted curve is a list of
points with a gap (`null`) wherever the pen lifts; the baseline cuts its skeleton at every fork and keeps each bit
between two forks as a separate piece, so one curve can have thousands of pieces, and each counts only if it reaches
50 px on its own. A curve that is mostly red lies on the gt and still scores as missing. Hovering a pred curve gives
how many pieces it has and the share of its length the metric drops. On the baseline, 22 % of the drawn length is in pieces under 50 px
([BASELINE_ANALYSIS.md](BASELINE_ANALYSIS.md)). TEST wells have no zone, so there every pred line is drawn solid.
The split matches the metric to within 1 px (checked on 1,106 pred curves of 12 b12 wells).

### The error list

**Overall notes** sit at the top of the right panel, pinned above the cards ([Notes](#notes)).

**Right (b12): error cards (17–19)**, biggest cost first (or by depth), filterable by type with the chips, for this
well or for all wells (top 3,000). **Notes: with notes** shows only the cards that have a note, yours or a teammate's;
**without notes** only those nobody has written on yet. `j` / `k` and clicking in a pane follow the same filter. Clicking a card flies every pane to it. With a `vs` version, each card is marked
**new** (the other version doesn't have it) or **same**, and a **Fixed vs …** list shows the other version's errors
this one no longer has.

### Mouse and keys

| Action | Does |
|---|---|
| Drag | pan |
| Wheel | zoom around the pointer |
| Hover | the readout names the curve under the pointer, its pieces (pred), its error, and which card a click opens |
| Click an error | open its card on the right (b12), with the cursor in its note box (Enter or Esc leaves it): click the error's yellow ring or its name, a curve within 10 px with an error there, a pred line or pred skeleton with no error of its own (opens the error nearest it in that window, within 60 px), or else the error box around the point; types switched off in the chips are skipped |
| Alt+click | on an error, the same as a click (the note goes on its card); anywhere else, a note at that point |
| `j` / `k` | next / previous card |
| `+` / `-` | zoom in / out |
| `f` | fit the well's width |
| `1`–`3` | overlay of the selected pane: none, pred prob, pred skeleton |
| `t` | switch b12 ↔ TEST |
| Hold Space | show the `vs` version (B) in place of the version (A); let go for A. Without a `vs` version: the image alone |
| Hold H | show the image alone |
| Drag a divider (20) | resize the wells list or the error list; double-click to reset |

## Error types

The metric scores each 1,600-row window, then averages the windows of a well:

```math
S = \frac{\sum F}{\text{pairs} + \tfrac{1}{2}\,\text{missed} + \tfrac{1}{2}\,\text{spurious}}
```

Every gt or pred curve left without a pair in a window becomes a card ([SUBMISSION_AND_SCORING.md](SUBMISSION_AND_SCORING.md)
explains $F$ and pairing). The matching is the metric's own (`viewer/errors.py`, shared with `scripts/diagnose.py`).

| Card | Side | Means |
|---|---|---|
| Missed | gt | less than a third of it lies within 4 px of any prediction |
| Merged / bundled | gt | the prediction that covers it best is paired with another gt curve: two curves traced as one |
| Split | gt | covered, but by several pieces, none covering a third of it |
| Impure (mixed with grid/text) | gt | one piece covers it, but $F < 0.5$ because the piece also runs along other ink |
| Weak match | gt | paired, but with $F < 0.8$ |
| Spurious: duplicate piece | pred | half or more of it lies on a gt curve that is already paired |
| Spurious: flat | pred | at most 30 px tall: usually a grid line or text |
| Spurious: vertical line | pred | at least 100 px tall and nearly straight up and down: usually a grid line or track border |
| Spurious: other | pred | anything else |

**Cost** is the well score the fix would win: the window's new score minus its old score, divided by the well's
number of windows $n$. With $P$ pairs, $M$ missed and $X$ spurious curves in the window:

| Fix | New window score |
|---|---|
| Remove a spurious curve | $S' = \frac{\sum F}{P + \tfrac{1}{2}M + \tfrac{1}{2}(X - 1)}$ |
| Pair an unpaired gt curve perfectly | $S' = \frac{\sum F + 1}{P + 1 + \tfrac{1}{2}(M - 1) + \tfrac{1}{2}X}$ |
| Make a weak pair perfect | $S' = \frac{\sum F + 1 - F}{P + \tfrac{1}{2}M + \tfrac{1}{2}X}$ |

```math
\text{cost} = \frac{S' - S}{n}
```

## Notes

* **On a card:** type in its box; it saves as you type (0.6 s after you stop). **Enter** saves at once and leaves the
  box; **Ctrl+Enter** (⌘+Enter on a Mac, or Shift+Enter) starts a new line. Empty the box to delete the note.
* **Reuse a note:** as you type, a list under the box offers the notes already written on other cards (anyone's, any
  well) that contain every word typed, most used first. **↑ / ↓** pick one, **Enter** or a click puts it in the box.
* **On an error in a pane:** click it (its ring, its name, or a pred line near it): its card opens with the cursor in its
  note box.
* **On the whole well:** the **Overall notes** card at the top of the right panel, above the error cards. It stays put
  while the cards scroll. One note per well and version (b12 and TEST), saved as you type, with the same keys and the
  same ↑ / ↓ suggestions as a card. Teammates' overall notes on the well, from any version, show under it.
* **Anywhere else (b12 or TEST):** Alt+click a pane away from any error, pick the error type, and write: it saves as you type, the same keys
  work, and Enter or Esc closes the form. On TEST this is the only kind of note, and you choose the type yourself.
* Notes go to **`docs/viewer-notes/<your git user.name>.csv`**. The viewer only ever writes your own file, so pulls
  never conflict. Teammates' notes show read-only under their name.
* **To share yours**, click **Share my notes** in the notes bar (19). It shows while some of your notes are not
  committed or not pushed. The viewer commits your notes file, that file only (anything else you have staged or
  changed stays as it was), then runs `git push`. The push sends your branch, so any other local commits you have
  not pushed go with it. The bar then says what git did.
* **If someone pushed first**, the viewer pulls their commits (`git pull --rebase`) and pushes again. It does that
  only when nothing else in the repo is uncommitted. Otherwise your notes stay committed but not pushed, and the bar
  says to run `git pull --rebase` yourself, then click again. A pull that conflicts is undone, never left half done.
* **To see the others'**, `git pull` and reload the page.

Without the viewer, the same from a terminal (it reads your git name):

```bash
git add "docs/viewer-notes/$(git config user.name).csv" && git commit -m "Viewer notes ($(git config user.name))" && git push
```

If the push is refused because someone pushed first: `git pull --rebase --autostash && git push`.

A note on a gt curve follows that curve in every version; a note on a pred curve belongs to its version.
Columns: [viewer-notes/README.md](viewer-notes/README.md).

## Adding and scoring a version

A version is a model or a post-processing variant. Each is built in the background and scored on the b12 wells as
soon as it is done. From the page, use **+ Add version** (progress shows in the top bar and the page refreshes when
it finishes), or from a terminal:

```bash
# A post-processing change, reusing an existing version's maps: a few minutes
.venv/bin/python -m viewer add mintrack3000 --from-version baseline_b01_132w --set MIN_TRACK=3000

# A new checkpoint: about 30 s a well (84 b12 + 150 test wells: about 2 h)
.venv/bin/python -m viewer add mymodel --weights checkpoints/mymodel.pt --note "trained on b01-b11, 30 epochs"

# Curves you already have, e.g. from a Kaggle run (a CSV with id, curves; b12 and/or test ids)
.venv/bin/python -m viewer add kaggle_run --curves path/to/curves.csv --probs path/to/folder_of_npy_maps

# Score a version again (after changing the metric or error code)
.venv/bin/python -m viewer rescore mymodel
```

`--wells` picks the wells: `default` (84 b12 + 150 test), `b12`, `test`, or `all-b12` (all 415 b12 wells + test).
`--probs` is optional; without maps the probability and skeleton layers say **no maps for this version**.
Running `add` again on an existing version only fills in what is missing. Names: letters, digits, `_`, `.` and `-`.
`--note` says where the version comes from; it shows under the scores (4 in [the screenshot](#the-screen)).

Post-processing settings for `--set` (defaults from `src/rogii/postprocess.py`):

| Setting | Default | Meaning |
|---|---|---|
| `THRESHOLD` | 0.15 | probability at which a pixel counts as curve |
| `MIN_LINK` | 20 | skeleton pieces smaller than this many pixels are dropped before linking |
| `MIN_TRACK` | 100 | smallest curve kept, in pixels (2,400 scores better, see [BASELINE_ANALYSIS.md](BASELINE_ANALYSIS.md)) |
| `MAX_CURVES` | 300 | most curves per well (the metric's limit) |
| `GAP_MAX` | 1500 | largest gap, in rows, that linking bridges |
| `COL_MAX` | 110 | largest colour distance that linking accepts |

Versions added from the page run one at a time. A version built from a terminal shows its progress in
`outputs/viewer/jobs/<name>.json`, not in the page; reload the page when it is done.

## Where things live

| Path | What |
|---|---|
| `viewer/` | the code: `errors.py` (matching, cards), `versions.py` (building, scoring), `tiles.py` (images), `notes.py`, `server.py`, `page.html`, `__main__.py` (commands) |
| `outputs/viewer/versions/<name>/` | one version: `version.json` (where it comes from), `wells.json`, `curves/`, `probs/`, `scores.json`, `per_well.csv`, `errors.csv`, `windows.csv` (not in git) |
| `outputs/viewer/jobs/`, `outputs/viewer/cache/` | job progress and logs; overviews, scan modes, labels per well; `tiles/<scan or clean>/<set>_<id>.tiles` + `.idx.npz`, the tile packs (about the size of the scans: 4–5 GB for all wells; safe to delete, they rebuild) |
| `docs/viewer-notes/` | everyone's notes (in git) |
| `configs/viewer_test_wells.txt` | the 150 test wells |
| `tests/test_viewer/` | tests: `.venv/bin/python -m pytest tests -q` |

## When something is off

| Symptom | Fix |
|---|---|
| `port 8766 is already in use` | a viewer is already running: open <http://127.0.0.1:8766>, or use `--port` |
| A well says **no curves yet** | that version has no curves for it (yet). Progress: `cat outputs/viewer/jobs/<version>.json` |
| **no maps for this version** in a pane | the version was added from curves without maps; pick the `scan` layer |
| **not cleaned yet** with `cleaned scan` | the well is not in `outputs/mixed_v3` yet: run `scripts/clean_cache.py` ([stages/1-cleaning.md](stages/1-cleaning.md)) or pick `scan` |
| `cleaned scan` says **the viewer server is older than this page**, or every well says **not cleaned** | the viewer was started before you pulled: the page is re-read on every reload but the server is not. Restart it (Ctrl+C, `python -m viewer`) |
| Predicting is far slower than 30 s a well | the Mac went to sleep (run it under `caffeinate -i`), **Low Power Mode** is on (System Settings → Battery), or memory is short (close other apps; the viewer keeps the last 3 wells in memory, up to about 2 GB each for the longest) |
| The page doesn't show a change after `git pull` | restart the server (Ctrl+C, run again) and reload the tab |
| The panes look wrong or a pane is missing | **reset panes** in the pane bar, or show it again with its number there |
| `setup needs checkpoints/baseline_b01_132w.pt` | see [First time on a machine](#first-time-on-a-machine) |
