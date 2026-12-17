"""Step 1 starter: load, clean and tile a ROGII well-log scan.

Never move pixels (no resize, rotate or crop), because the submission
is scored in the scan's own [x, y] coordinates with a 4 px tolerance.

Run it:   python pipeline/preprocessing.py   -> outputs/preprocessing/compare.png
Score it: python pipeline/preproc_score.py   -> a number for "how good" (see that file)

Setup: pip install numpy opencv-python pillow matplotlib pandas
"""
import numpy as np
import cv2
from PIL import Image
import os
import sys

Image.MAX_IMAGE_PIXELS = None  # scans can be 100k+ rows tall


# ===========================================================================
# PARAMETERS: tune here. Functions read these when they run (not when the
# file loads), so preproc_score.py can change them and re-run.
#
# What "good" means: run `python pipeline/preproc_score.py`. It prints the
# separation score (AP, 0-1) on labelled wells: 1 = every labelled curve
# pixel is darker than every pixel that is not near a curve (grid, fills,
# text, paper). Compare it against "raw" (no preprocessing).
# `python pipeline/preproc_score.py --search 40` tries 40 random settings and
# prints the best block to paste here.
#
# By eye: change ONE value, run `python pipeline/preprocessing.py`, look at
# outputs/preprocessing/compare.png (raw | cleaned | changed per scan).
# Final word: the model's score (scripts/pp_sweep.py, scripts/diagnose.py) after
# retraining on preprocessed scans; the separation score is only a proxy.
# ===========================================================================
# Which steps clean() runs, in this order. Turn one off to see what it alone does.
DO_FLATTEN = True
DO_ISOLATE = True      # Idea 7: fills/photos out, off-grid out, grid faded, lines darker, paper white
DO_CONTRAST = True
DO_SHARPEN = False
DO_SPECKS = False
DO_AGED = True         # aged (brown/cream) paper only: speckle out, lines black. See "aged" below.

# --- Idea 2: flatten_background --------------------------------------------
# Look at rows: "aged brown paper", "lavender paper", "colour fills", "green grid".
# The paper colour is estimated as the brightest of the locally averaged paper within
# FLATTEN_K px (blur first, then max filter), so mottled paper (aged brown) is judged
# by its average, not its brightest speck. Done at 1/FLATTEN_SCALE size: fast.
# FLATTEN_K: max-filter width, px. Must stay wider than the widest line (2-8 px).
#   Lines look hollow or bleached               -> raise (lines thicker than K vanish).
#   Colour fills / wide bars change colour      -> raise above their width (e.g. 31, 61),
#                                                  but paper stains then even out less.
#   Shadows, stains or brown patches remain     -> lower (follows the paper more locally).
#   Large K is slow and needs a big tile margin (worked out for you, see TILE_MARGIN).
FLATTEN_K = 300
# FLATTEN_SIGMA: blur of the paper estimate; None = FLATTEN_K / 2.
#   Paper looks blotchy or blocky after flatten -> raise.
#   Gradual shading or stains remain            -> lower.
FLATTEN_SIGMA = None
# FLATTEN_PRE_BLUR: blur (px, at reduced size) before the max filter; 0 = old behaviour.
#   Mottled paper stays grey/speckled after flatten -> raise (3-4).
#   Thin faint lines on clean paper get lighter  -> lower (1).
FLATTEN_PRE_BLUR = 2
# FLATTEN_SCALE: work at 1/FLATTEN_SCALE size for the paper estimate (1 = full size, slow).
FLATTEN_SCALE = 4

# --- Idea 7: isolate_lines --------------------------------------------------
# Look at rows: "colour fills" (fills/photos gone), "faint grey curve" (photo strip
# gone, curve kept), "green grid" / "clean" (grid faded, curves where they cross kept),
# "bilevel" (black curves look like the black grid: check curves survive).
# INK_THRESH: how far from white (0-255, darkest channel) a pixel must be to count as
#   ink. Everything lighter becomes pure white paper.
#   Paper grain / stains left behind            -> raise (50-70).
#   Faint curves or line edges disappear        -> lower (20-30). Faintest labelled curve: 77.
INK_THRESH = 40
# INK_NOISE_K: on textured paper the threshold rises by INK_NOISE_K x the local median
#   ink (in INK_NOISE_BLOCK px blocks). Clean paper has median 0, so nothing changes there.
#   Paper texture still kept as ink (brown paper) -> raise (1.5).
#   Curves on textured paper broken up            -> lower (0.5); 0 = off.
INK_NOISE_K = 1.0
INK_NOISE_BLOCK = 64
# INK_THRESH_MAX: the raised threshold never goes above this, so ink this dark is always ink.
#   Without it a 64 px block more than half black (bilevel stipple fills: 186bf66c) gets
#   40 + 255 and turns white whole, curves in it too. 255 = pure black / pure colour only.
#   Dark curves lost on textured paper -> lower (200).
INK_THRESH_MAX = 255
# INK_NOISE_PCT: the noise is this percentile of each block, x 50 / INK_NOISE_PCT (so 50 =
#   the plain median). Lines that cover half a block (hatching + grid + curves, 5132abaa)
#   raised a median threshold to 63 and broke faint hatch lines into dashes; their blocks
#   keep white gaps, so a low percentile stays 0 there. Only on continuous-tone scans (grey,
#   RGB) that are not aged: dithered scans (palette, bilevel) print a stain as scattered dots
#   with white between, which only the median sees (8f875fcf), so they and aged paper keep 50.
#   Speckle back on textured paper -> raise (40-50). Faint lines dashed in dense blocks -> lower (20).
INK_NOISE_PCT = 30
# INK_HYST: faint pixels down to (threshold - INK_HYST) are kept too, IF they touch
#   ink above the threshold (hysteresis): faint tails and anti-aliased edges of curves
#   stay, lone faint specks go.
#   Faint curves still broken / thin            -> raise (25-30).
#   Faint halos or grain stuck to lines         -> lower (5-10); 0 = off.
INK_HYST = 20
# INK_NOISE_SOLID_AREA / INK_NOISE_SOLID_INK: ink blobs at least this big (px) and this dark on average are lines,
#   curves or text, not paper texture: they are left out of the noise estimate. A dense jagged curve fills its 64 px
#   blocks, so the median rose to the curve's own darkness and the curve stopped being ink: white holes in the blue
#   curve of f833b8da (an RGB log with few colours counts as dithered, so the plain median is used). Stains and
#   texture are specks or pale. Curves with holes on dense stretches -> lower AREA / INK. Texture kept -> raise. 0 = off.
INK_NOISE_SOLID_AREA = 200
INK_NOISE_SOLID_INK = 120
# BG_TO_WHITE: paint everything that is not ink pure white.
BG_TO_WHITE = True
# FILL_BY_COLOUR: shaded tracks, colour bands and panels are turned into paper by colour,
#   never by deleting a region. A fill is where a common colour forms solid blocks of at
#   least FILL_CORE x FILL_CORE px (gaps up to FILL_BRIDGE px, e.g. grid lines drawn over
#   it, bridged first), plus its pixels up to FILL_EDGE px beyond. No curve is that thick:
#   a thick wiggly curve passed an earlier density test and was wiped whole. Near a fill
#   every pixel is divided by the local fill colour (mean within FILL_WIN px), as flatten
#   divides by the paper: the fill turns white, a black curve on it stays black (its
#   tinted rim turns grey), a red curve stays red. Nothing is removed.
#   Colours darker than FILL_MAX_DARK (max channel below it: black, navy) are never fills;
#   nor colours under FILL_MIN_SHARE of the strip. Bands thinner than FILL_CORE keep their
#   colour (a 5 px yellow strip looks like a curve).
#   A shaded band or panel keeps its colour     -> lower FILL_CORE (11) or raise FILL_BRIDGE (7).
#   Parts of thick or bunched curves go pale    -> raise FILL_CORE (21) or lower FILL_BRIDGE (3)
FILL_BY_COLOUR = True
# UNFILL_FIRST: turn fills into paper on the raw scan, before flatten (not on aged paper).
#   Flatten's wide paper estimate spills the white paper beside a narrow panel into it, so a
#   flat grey panel came out as a ramp (241 -> 191 across 989d9497): no longer one colour, so
#   unfill missed it and the photo test erased it with the curve on it. On the raw scan the
#   panel is still one colour. Photos are still found on the scan flattened without this step
#   (unfilled, a photo breaks into speckle and is no longer one thick blob), and whether a
#   thick blob is one flat colour is judged on the raw scan.
#   Photos / colour maps left as speckle         -> check those rows; False = old order.
UNFILL_FIRST = True
FILL_CORE = 15
FILL_BRIDGE = 5
FILL_EDGE = 4
FILL_WIN = 31
# FILL_SOLID / FILL_MIN_AREA: a block must also be at least this share its own colour before
#   bridging (a fill under grid lines ~0.89; a tight bunch of curve wiggles less) and cover
#   at least this many px.  Curve bunches still go pale -> raise (0.9 / 3000).
FILL_SOLID = 0.85
FILL_MIN_AREA = 1500
FILL_TOL = 24
FILL_MAX_DARK = 80
FILL_MIN_SHARE = 0.002
# FILL_CORE_SHARE: ...and the solid blocks must make up at least this share of the region of their colour they sit
#   in (closed by FILL_BRIDGE). A fill is mostly solid (shaded panels 0.90-1.00, lithology patches 0.3-0.85); a bunch
#   of a dense jagged curve is a small solid part of one long thin stroke (f833b8da blue 0.11, yellow 0.04-0.21;
#   4190dbdf 0.12; 39a30763 0.17) and was turned into paper, punching white holes in the curve. Below 0.3 also: colour
#   maps (removed as photos anyway). Holes in dense curves -> raise (0.4). Fills keep their colour -> lower. 0 = off.
FILL_CORE_SHARE = 0.3
# REMOVE_FILLS / FILL_MIN_WIDTH: ink blobs at least this many px thick in both directions
#   (colour fills, photos, solid bars) are not lines: painted white. Keep it well above
#   the thickest curve (8 px): dense spike clusters and tight staircases are solid ink
#   10-25 px thick and get removed at 13 (seen on the lavender scan).
#   Fills or photo patches survive              -> lower (10-12).
#   Thick curves, dense spikes or black bars vanish -> raise (16-24).
REMOVE_FILLS = True
FILL_MIN_WIDTH = 25
# FILL_INK: a thick blob counts as a fill only if its average ink is at least this, so
#   photos and colour maps go while blotches of aged-paper texture (pale, 30-70) stay.
#   Paper stains removed together with curves   -> raise (100-120).
#   Pale photo / colour-map patches survive     -> lower (50-60).
FILL_INK = 80
# FILL_AS_PAPER: a fill that is one flat colour (a yellow / grey / blue shaded track) is
#   treated as paper: pixels of its colour turn white, curves drawn on it stay. Only patchy
#   fills (photos, colour maps) are removed. "Flat" = at least FILL_UNIFORM_SHARE of its
#   pixels within FILL_UNIFORM_TOL (0-255, any channel) of its median colour.
#   Measured share within 15: digital fills 0.81-0.96, colour-map blobs up to 0.70,
#   photos 0.0-0.4 (curves and grid lines on a fill count against it).
#   Curves on a shaded track vanish             -> lower FILL_UNIFORM_SHARE (0.65).
#   Bits of photos / colour maps left behind    -> raise it (0.8) or FILL_AS_PAPER = False.
FILL_AS_PAPER = True
FILL_UNIFORM_TOL = 15
FILL_UNIFORM_SHARE = 0.75
# REMOVE_OFFGRID / OFFGRID_REACH: ink blobs lying ENTIRELY farther than OFFGRID_REACH px
#   from a grid line are painted white (photos, logos, side notes). A blob that touches
#   the grid area anywhere is kept whole, so a curve wandering away from a detected line
#   is safe. Pieces up to OFFGRID_JOIN px apart count as one blob (dotted curves).
#   Applied only if the strip's grid area covers at least OFFGRID_MIN_COVER of it.
#   Parts of curves vanish                      -> raise OFFGRID_JOIN (15-25) or REACH.
#   Photos or text beside tracks survive        -> lower (25-40).
REMOVE_OFFGRID = True
OFFGRID_REACH = 100
OFFGRID_JOIN = 9
OFFGRID_MIN_COVER = 0.05
# GRID_COVER_REACH: ink in a column with no horizontal grid line within this many rows above
#   or below is painted white: curve tracks are ruled across, but image-log tracks (striped
#   acoustic waveforms: 0d2fb51b, 4f71f610, 49cfd8c7), the depth column's numbers and the
#   margins are not. Ruling = thin horizontal lines in a grid colour (h_grid with paper 4 px
#   above AND below; runs bridged across stripes are not). A non-grid ink blob
#   goes whole if most of it is unruled; GRID_COVER_SLACK px either side of a ruled column
#   count as ruled too (curves that overshoot a track edge). Applied only if the ruled area covers at least
#   GRID_COVER_MIN of the strip (scans without horizontal lines are left alone).
#   Curves outside the tracks vanish -> raise GRID_COVER_SLACK (20-40); 0 REACH = off.
#   Depth numbers / image tracks left in -> lower GRID_COVER_REACH (150).
GRID_COVER_REACH = 300
GRID_COVER_SLACK = 10
GRID_COVER_MIN = 0.3
# GRID_COVER_THIN: a horizontal grid run counts as ruling only if at least this share of it
#   within GRID_COVER_LEN px along its row is thin (paper 4 px above and below). Crossings make up the rest.
#   Image-log stripes still kept -> raise (0.7). Ruled tracks wiped -> lower (0.3).
GRID_COVER_THIN = 0.5
# GRID_COVER_LEN: grid-coloured horizontal lines this long count as ruling too (narrow tracks:
#   fd79d679's 60 and 120 px tracks were wiped at GRID_H_LEN = 150).
#   Narrow tracks wiped -> lower (25). Image tracks / depth column kept -> raise (60).
GRID_COVER_LEN = 40
# GRID_COVER_SOLID: an unbroken grid-coloured horizontal run this long is ruling even without
#   paper above and below (grid lines through stipple fills); stripe runs exist only once
#   their gaps are bridged. Not where 80 % of it has ink 4 px above, or below (solid blocks: 1b9f0ece).
#   Image tracks kept -> raise (120). Fills cut into -> lower (60). 0 = off.
GRID_COVER_SOLID = 80
# Grid lines = straight ink runs at least this long (px). Curves are wiggly, so they
#   rarely make runs this long, except flat stretches and horizontal spikes.
#   Spikes or flat curve stretches get faded    -> raise.
#   Short grid pieces are not faded             -> lower.
GRID_H_LEN = 150          # horizontal lines (tracks are 150-500 px wide)
GRID_V_LEN = 200          # vertical lines
GRID_GAP = 5              # bridge dashed grid lines with gaps up to this (bilevel scans)
# GRID_THIN_PX, GRID_THIN_SEG: bridging dashes (GRID_GAP) also joins a curve drawn as stacked
#   short strokes (1d190e14, 0a1dc88d) into long "lines". A run pixel is not grid if the ink
#   across it is wider than GRID_THIN_PX and unbroken along the line for under GRID_THIN_SEG px,
#   over most (GRID_THIN_SHARE) of the run within GRID_THIN_WIN px. Thin or unbroken = grid.
#   Stroked curves still faded -> lower GRID_THIN_PX (4). Dotted grid left dark -> raise it. 0 = off.
GRID_THIN_PX = 6
GRID_THIN_SEG = 8
GRID_THIN_SHARE = 0.5
GRID_THIN_WIN = 40
# BEND_REACH: a straight run whose line, this many px past both ends, has left the run's column
#   (row) and goes on to one side only (within BEND_SIDE px) is a curve's straight stretch,
#   not grid (the black curve on 8ae3d0b2). Grid lines run on, stop, or meet a line going both
#   ways. Straight curve stretches still faded -> raise BEND_SIDE (12). Grid lines left dark
#   where a curve touches their end -> lower BEND_SIDE (5). 0 = off.
BEND_REACH = 6
BEND_SIDE = 8
# GRID_COLOUR_TOL: grid colours are learnt per strip from the horizontal lines; a line
#   pixel is faded only if it is (a faint copy of) one of them, within this tolerance.
#   A coloured curve that runs straight keeps its colour, so it is not faded.
#   Black curves on a black grid cannot be told apart by colour.
#   Coloured flat stretches get faded           -> lower (25-35).
#   Parts of the grid are not faded             -> raise (60-80).
GRID_COLOUR_TOL = 45
# GRID_COLOURED_SHARE: grid colours must be grey/black, unless one colour makes up at
#   least this share of the long horizontal runs (a truly coloured grid, ~10 % of scans).
#   Stops a curve with long flat steps (e.g. blue) being taken for the grid.
#   A coloured grid is not faded               -> lower (0.3-0.4).
#   A coloured curve gets faded                 -> raise (0.7-0.9).
GRID_COLOURED_SHARE = 0.5
# GRID_FLAT_LEN: a horizontal run at least this long in ONE row (dashes bridged by GRID_GAP)
#   is grid whatever its colour, its rim of the same colour included. Catches coloured lines
#   that are too few to be a grid colour (the red depth lines across d364f4ba, 300-350 px).
#   Curves cross these lines (kept by GRID_PROTECT_PX). Step-shaped curves DO run flat this
#   far inside one track (40d6ab03: red steps 300+ px), hence GRID_FLAT_SPAN below.
#   Curves' horizontal spikes or flat steps get faded -> raise (400+). 0 = off.
#   Coloured horizontal lines still bright          -> lower (200), down to GRID_H_LEN.
GRID_FLAT_LEN = 300
# GRID_FLAT_SPAN: ...and only if that row's flat runs (+-2 rows, for skew) cover at least this
#   share of the scan's width in all: depth lines cross every track, a curve's step stays in one.
#   Curve steps still faded -> raise (0.7). Depth lines across part of the log missed -> lower.
GRID_FLAT_SPAN = 0.5
# GRID_OPACITY: how much of the grid is left: 0 = removed, 1 = untouched.
GRID_OPACITY = 0.15
# GRID_OPACITY_SAME: used instead for a grid colour that the curves also use (black grid +
#   black curves: bilevel, grey scans, many RGB). A curve lying on such a grid line
#   cannot be told from it, so the grid is only half faded and the curve stays visible.
#   A colour counts as shared when at least GRID_SAME_SHARE of the non-grid ink (curves,
#   text) has it.
#   Curves on grid lines (bilevel) too faint    -> raise (0.6-0.8).
#   Black grid still too strong                 -> lower (0.3).
GRID_OPACITY_SAME = 0.5
GRID_SAME_SHARE = 0.25
# GRID_PROTECT_PX: where a curve crosses a grid line (ink continues on both sides
#   within this many px), those grid pixels are kept, so the curve is not cut there.
#   For a grid colour the curves also use (GRID_OPACITY_SAME), grid pixels within
#   GRID_PROTECT_NEAR_PX of curve ink are kept: the curve may run along the line there.
#   Curves have small gaps where they cross grid lines -> raise (6-8).
#   Dots of grid survive next to curves         -> lower (2-3).
GRID_PROTECT_PX = 4
# GRID_PROTECT_NEAR_PX: for a shared grid colour, only grid pixels this close to curve ink are kept
#   (was GRID_PROTECT_PX). At 4 px every dash of a dashed curve kept a dark box of grid around it
#   (f5f09b2c) and the model read the stubs as curve: light model 0.975 -> 0.612. A curve lying
#   along a line is still half visible (GRID_OPACITY_SAME). Old behaviour: 4.
GRID_PROTECT_NEAR_PX = 1
# GRID_PROTECT_MIN_AREA: ink blobs smaller than this (px, after removing the grid) do not protect grid
#   next to them: speckle dots on palette scans cut long lines and borders into dark dashes (f27898ec).
#   Dotted curves with tiny dots get gaps where they cross grid -> lower (5). 0 = off.
GRID_PROTECT_MIN_AREA = 20
# BILEVEL_PROTECT_NEAR_PX, BILEVEL_PROTECT_MIN_AREA: used instead on bilevel scans (2 colours: curves and
#   grid both black). Alone, the narrow values lose a curve lying on a grid line (1b9f0ece) or sliding along
#   one (31812e58): proxy bilevel 0.412 -> 0.394. With BILEVEL_FOLLOW_GAP following the curve along the line
#   they win: 0.412 -> 0.439, 1b9f0ece 0.837 -> 0.861, and the dark stubs at crossings go. Old values: 4, 0.
#   GRID_TONE_TOL does nothing there: one tone.
BILEVEL_PROTECT_NEAR_PX = 1
BILEVEL_PROTECT_MIN_AREA = 20
# GRID_FOLLOW_GAP: a curve lying along a grid line of its own colour (bilevel: both black) touches the line
#   on one side only, here and there, as it wobbles off and back (1b9f0ece: a jagged curve on a vertical
#   line) or slides across it at a shallow slope (31812e58: above, then below). A curve crossing touches both
#   sides at one place, and is handled by GRID_PROTECT_PX. The line is kept dark between one-sided touches
#   at most this far apart (px along the line), so the curve can be followed across it. 0 = off.
#   BILEVEL_FOLLOW_GAP is used on bilevel scans. Curve stretches on grid lines faded -> raise (40 lost a
#   little, 120 a lot). Stretches of grid between ticks or labels stay dark -> lower.
#   Off on other scans: on 191674b2 (RGB) noisy ink beside the lines kept whole vertical lines dark
#   (proxy 0.168 -> 0.155), although tune AP rose 0.478 -> 0.483 overall.
GRID_FOLLOW_GAP = 0
BILEVEL_FOLLOW_GAP = 30
# GRID_FOLLOW_REACH: curve ink within this many px of a line touches it. GRID_FOLLOW_ACROSS: the widest
#   grid line (px); a touch on one edge counts across the whole line.
GRID_FOLLOW_REACH = 3
GRID_FOLLOW_ACROSS = 5
# GRID_FOLLOW_MIN_AREA: ink blobs (after removing the grid) smaller than this do not count as touches. Not
#   GRID_PROTECT_MIN_AREA: a curve on a line shows only as small bits poking out of it (1b9f0ece: 0.574 at
#   20, 0.805 at 12). Speckle near lines keeps grid dark (231aa07b) -> raise.
GRID_FOLLOW_MIN_AREA = 12
# GRID_TONE_TOL: a grid-line pixel this much darker (ink amount, 0-255) than its own line nearby
#   (mean over +-GRID_TONE_WIN px along the line) is something lying on the line, not the line:
#   a black dash of a curve on a grey grid row (f5f09b2c). It is kept, like a crossing.
#   Same-tone curves on same-tone grid cannot be told apart (left to GRID_OPACITY_SAME).
#   Darker blotches of the grid left dark -> raise (60). Curve dashes on grid lines faded -> lower (25). 0 = off.
GRID_TONE_TOL = 40
GRID_TONE_WIN = 40
# GRID_TONE_MIN_LEN: ...and the darker stretch must run at least this many px along the line: a dash lies
#   along it, a thin crossing line (not found as grid) only darkens 1-2 px (dots all over 3a931bc4).
GRID_TONE_MIN_LEN = 4
# GRID_STROKE_TOL: a straight run darker than the grid's usual tone (mean ink over the run more than this above
#   the median run pixel) with non-grid ink at ONE end, where the run stops, is a curve's flat stroke, not grid
#   (BEND_REACH needs a one-sided bend at both ends): a spike out of a curve, running on to a track border
#   (5132abaa, grey: grid ink 40-65, curve 146-179). A darker major line meets only grid at its ends.
#   Grey scans only (is_grey): on RGB it cut 1c3719a0 0.463 -> 0.396 on the proxy. Spikes reaching a border turn grey -> lower. Major lines left dark -> raise.
#   0 = off.
GRID_STROKE_TOL = 40
# GRID_V_LEN_SAME (aged scans only): a vertical grid line in the curves' one ink must run this long (px)
#   unbroken, not GRID_V_LEN: a steady curve or a dashed one (dashes bridged by GRID_GAP)
#   can run straight down for 200-300 px and was faded as grid. Grid lines span the strip.
#   Straight stretches of same-colour curves turn grey -> raise (800).
#   Same-colour vertical grid lines stay dark          -> lower (300).
GRID_V_LEN_SAME = 500
# GRID_V_OWN_COLOURS: vertical lines are faded only in the colours of the vertical runs (grey/black ones with at
#   least 5 % of them, plus a coloured grid that dominates the horizontal runs), not in every grid colour. Horizontal
#   major lines are often black where the vertical lines are grey: a black curve lying on a grey vertical line was then
#   taken for it and faded (6b41fbb2, 400 rows). Black faded is grey, never the reverse (matches_faded), so a black
#   curve no longer matches a grey line. Changed nothing else on 48 random scans. No help on bilevel scans (one
#   colour; see BILEVEL_FOLLOW_GAP). Tried: each line's own median colour. It broke dithered palette lines into
#   fragments (f640d25c), so the colours are per strip. Old behaviour: False.
GRID_V_OWN_COLOURS = True
# With tracks (clean(..., tracks=map), the new order: stage 2 cut the tracks first):
# GRID_H_SPAN: a horizontal grid line crosses its track border to border, so a horizontal run is grid only in rows
#   (+-1) where runs cover at least this share of the track's width. A curve's long flat spike does not (27b08b79,
#   bilevel: black spikes 200-600 px long were faded as grid). Spikes still faded -> raise (0.8). Grid lines broken
#   by labels left dark -> lower (0.4).
GRID_H_SPAN = 0.6
# GRID_V_THIN_PX: a vertical grid line has paper this far left and right (over GRID_THIN_SHARE of the run within
#   GRID_THIN_WIN rows). A column of solid ink through a dense jagged curve does not (55b966ac: a grey stripe through
#   the curve). Also with tracks: the cut has removed the unruled columns and off-grid blobs, so GRID_COVER_* and
#   REMOVE_OFFGRID are skipped (they took curve that wandered past the ruled columns: bd7502e1, 244a6f50).
GRID_V_THIN_PX = 4
# LINE_GAIN: make the remaining ink darker, keeping its hue: 1 = unchanged, 2 = twice
#   as far from white, but never past full strength in any channel (pure colours stay).
#   Faint curves still pale                     -> raise (2-3).
#   Anti-aliased edges become hard and jagged   -> lower (1-1.5).
LINE_GAIN = 1.8

# --- Aged paper (is_aged / aged_cleanup) ------------------------------------
# Only for scans whose paper is warm (brown, cream, pink): ~0.5 % of the test set and
# none of the training scans checked (0 of 600), so the model never saw such paper.
# They are made to look like training scans: speckle removed, lines black on white.
# Look at it with:  python pipeline/preprocessing.py aged
# AGED_WARM: paper counts as aged if red - blue of its colour >= this (white = 0,
#   cream ~25, brown 80-90). AGED_MIN_BLUE: blue must stay above this, so a yellow
#   fill (blue 0) is not taken for paper.
#   A white scan treated as aged             -> raise AGED_WARM (25).
#   A cream / pink aged scan not detected    -> lower (10).
AGED_WARM = 15
AGED_MIN_BLUE = 60
# AGED_FLATTEN_K / AGED_FLATTEN_SIGMA: aged paper is flattened with a median filter of
#   this width (px) and a blur of this sigma, in place of FLATTEN_K / FLATTEN_SIGMA. The
#   median is not fooled by the scanner bed beside the paper or by ink, so it can be
#   narrow and follow the darker band along a torn or browned edge.
#   A brown band left along the paper edge   -> lower (60-80 / 10).
#   Dense ink (thick curve clusters) fades   -> raise (200 / 40).
AGED_FLATTEN_K = 120
AGED_FLATTEN_SIGMA = 15
# AGED_MAX_WHITE: scanned aged paper has almost no truly white pixels (0-8 %); a digital
#   log with a grey or tinted panel has plenty (35 %+). Above this share: not aged.
AGED_MAX_WHITE = 0.15
# AGED_SPECK_AREA / AGED_SPECK_LEN / AGED_LINE_INK: a curve blob (ink not on the grid)
#   is paper speckle, painted white, only if it is small (under AREA px and its longest
#   side under LEN px) AND pale (no pixel reaches AGED_LINE_INK). Dots and dashes of a
#   curve are small but dark, so they stay; long faint curves stay because they are long.
#   Speckle left                             -> raise AREA / LEN (150 / 30) or LINE_INK (200).
#   Dots of a pale dotted curve vanish       -> lower LINE_INK (100) or AREA (20).
AGED_SPECK_AREA = 80
AGED_SPECK_LEN = 20
AGED_LINE_INK = 150
# AGED_BLACK: lines become grey-to-black by their ink amount x AGED_GAIN (colour dropped:
#   aged scans have one ink colour).  False = keep the ink colour.
AGED_BLACK = True
AGED_GAIN = 1.5

# --- Idea 3: boost_contrast (CLAHE) ----------------------------------------
# After isolate_lines the paper is pure white, so this mostly darkens lines.
# Look at rows: "faint grey curve" (want darker) vs "brown paper"/"lavender paper"
# (paper grain must not turn into speckle).
# CLAHE_CLIP: 1 = barely any boost, 2 = moderate, 4 = strong.
#   Paper turns speckled / noisy                -> lower (1.0-1.5).
#   Faint curve still pale                      -> raise (2-3), watch the paper rows.
CLAHE_CLIP = 3.0
# CLAHE_TILE_PX: CLAHE tile size, px. Keep well above the grid spacing (40-50 px).
#   Blotches or tile-shaped patches             -> raise (192, 256).
#   One faded area stays faint while the rest is fine -> lower (64-96).
CLAHE_TILE_PX = 128

# --- Idea 4: sharpen (unsharp mask) ----------------------------------------
# Zoom in on line edges in any colour scan; bilevel scans gain nothing from it.
# SHARPEN_SIGMA: size of the edges it sharpens; ~1 suits 2-8 px lines.
#   Halos get wide or double                    -> lower (0.5-0.8).
SHARPEN_SIGMA = 1.0
# SHARPEN_AMOUNT: strength; 0 = off.
#   White rims beside lines, noisy paper        -> lower (0.3-0.5).
#   Edges still soft                            -> raise (1.0), watch the halos.
SHARPEN_AMOUNT = 0.7

# --- Idea 5: remove_specks -------------------------------------------------
# Look at rows: "bilevel", "aged brown paper", "palette" (dithered dots).
# First measure dot sizes on a dotted curve: speck_sizes(crop).
# SPECK_MAX_AREA: blobs of this many px or fewer are painted white.
#   Dust still visible                          -> raise, but stay BELOW one dot of
#                                                  a dotted curve, or dotted curves vanish.
#   Dotted curves or ragged bilevel lines break -> lower.
SPECK_MAX_AREA = 2
# SPECK_INK_THRESH: grey level below which a pixel counts as ink.
#   Pale specks survive                         -> raise (220-230).
#   Faint curve dots get removed                -> lower (150-180).
SPECK_INK_THRESH = 200

# --- Idea 6: tiles (not a look-and-tweak setting) --------------------------
# TILE_HEIGHT: rows per strip given to the U-Net. Lower if the GPU runs out of memory.
TILE_HEIGHT = 1024
# TILE_OVERLAP: rows shared by neighbouring strips, so a curve at a strip edge is
#   also seen whole in the next one. Raise if predictions break at strip edges.
TILE_OVERLAP = 128
# TILE_MARGIN: extra rows cleaned above/below each strip, then cut off, so the
#   filters see the same neighbourhood at strip edges as in the middle.
#   None = worked out from the settings above (needed_margin()); a number forces it.
TILE_MARGIN = None

# Test run (python pipeline/preprocessing.py)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO, "data", "raw")
OUT_PATH = os.path.join(REPO, "outputs", "preprocessing", "compare.png")
CROP_H = 600              # rows shown per scan; lower if the PNG is too big to browse
CROP_AT = 0.5             # where the crop sits in the scan: 0 = top, 0.5 = middle, 1 = bottom
                          # (a scan's 4th value in TEST_SCANS overrides it, e.g. to find a header)
SHOW_DIFF = True          # third column: changed pixels, darker = bigger change
DIFF_GAIN = 4             # raise (8-16) if the changed column looks empty; lower if all black
# (label, folder under DATA_DIR, scan id[, CROP_AT for this scan]). Add your own
# problem scans here: the viewer (python -m viewer) is a good place to find them.
TEST_SCANS = [
    ("RGB clean, grey grid",        "train_images_b01", "0a2ef06b"),
    ("RGB green grid",              "train_images_b01", "106ff377"),
    ("RGB colour fills",            "train_images_b03", "35f3385b"),
    ("RGB faint grey curve",        "train_images_b02", "191674b2"),
    ("RGB lavender paper",          "train_images_b02", "2478695f"),
    ("RGB aged brown paper (test)", "test_images_01",   "006edb3a"),
    ("Palette (<= 24 colours)",     "train_images_b01", "0642457d"),
    ("Bilevel (black/white)",       "train_images_b12", "f04c9484"),
    ("Grey (mode L)",               "train_images_b03", "431d1ee5"),
]


def show(img, title=""):
    """Quick look at an image or a crop of one. Use it after every step."""
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 10))
    plt.imshow(img, cmap="gray" if img.ndim == 2 else None)
    plt.title(title)
    plt.axis("off")
    plt.show()


def save_side_by_side(before, after, path, labels=("before", "after"), gap=20):
    """Write before | after as one PNG at 1:1 pixels (no rescaling), each
    with a label bar on top. Open the file in VS Code: the tab refreshes
    every time the script rewrites it."""
    panels = []
    for img, label in zip((before, after), labels):
        bar = np.full((40, img.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
        panels.append(np.vstack([bar, img]))
    h = max(p.shape[0] for p in panels)
    panels = [np.pad(p, ((0, h - p.shape[0]), (0, 0), (0, 0)), constant_values=255) for p in panels]
    spacer = np.full((h, gap, 3), 200, np.uint8)     # grey strip between the two
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    Image.fromarray(np.hstack([panels[0], spacer, panels[1]])).save(path)
    print("saved", path)


# ---------------------------------------------------------------------------
# Idea 1: load the scan as plain RGB on white paper
# ---------------------------------------------------------------------------
def load_rgb(path, rows=None):
    """Return a uint8 array of shape (H, W, 3).

    rows=(y0, y1) loads only those rows (cropped before converting, so a
    100k-row scan does not need gigabytes of memory)."""
    img = Image.open(path)
    if rows is not None:
        img = img.crop((0, rows[0], img.width, rows[1]))
    rgba = img.convert("RGBA")                      # every scan -> 4 channels

    arr = np.array(rgba).astype(np.float32)          # (H, W, 4), floats so maths doesn't wrap
    rgb = arr[..., :3]                               # (H, W, 3) colour
    a = arr[..., 3:4] / 255.0                        # (H, W, 1) alpha in 0-1

    out = rgb * a + 255.0 * (1.0 - a)                # lay it on white paper
    return out.astype(np.uint8)                      # back to (H, W, 3) uint8


def ink_amount(rgb):
    """How far each pixel is from white: 255 - its darkest channel.
    0 = white paper, 255 = black or a full-strength colour (pure red, blue...)."""
    return 255 - np.minimum(np.minimum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])   # = rgb.min(axis=2), faster


# ---------------------------------------------------------------------------
# Idea 2: make the paper evenly white
# ---------------------------------------------------------------------------
def flatten_background(rgb, k=None, sigma=None, median=False):
    """Remove yellowing, shadows and uneven scanner light; keep ink colours.

    - shrink to 1/FLATTEN_SCALE (area average) and blur by FLATTEN_PRE_BLUR, so
      mottled paper is seen as its average colour, not its brightest speck
    - estimate the paper colour around each pixel: a max filter (dilate) wider
      than any line wipes out the ink
    - smooth that estimate with a Gaussian blur, scale back up
    - divide each channel by it and rescale to 0-255 (paper -> 255 per channel,
      so a yellow cast is removed while ink keeps its hue)
    median=True (aged paper): a median filter instead of the max filter. The max
    filter takes the near-white scanner bed beside the paper for paper, so a brown
    edge band stayed brown (and was then removed as a fill, curves and all); the
    median is the paper wherever bed and ink each fill under half the window.
    """
    k = FLATTEN_K if k is None else k
    sigma = (FLATTEN_SIGMA or k / 2) if sigma is None else sigma
    if rgb.size == 0:
        raise ValueError("empty image: check the crop rows (y0 must be < y1)")
    h, w = rgb.shape[:2]
    f = max(1, int(FLATTEN_SCALE))
    small = rgb if f == 1 else cv2.resize(rgb, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    if FLATTEN_PRE_BLUR > 0:
        small = cv2.GaussianBlur(small, (0, 0), FLATTEN_PRE_BLUR)
    kk = max(1, round(k / f))
    if median:
        paper = cv2.medianBlur(small, kk | 1)        # odd size; 8-bit allows any size
    else:
        paper = cv2.dilate(small, np.ones((kk, kk), np.uint8))
    paper = cv2.GaussianBlur(paper, (0, 0), max(sigma / f, 0.5))
    if f > 1:
        paper = cv2.resize(paper, (w, h), interpolation=cv2.INTER_LINEAR)
    out = rgb.astype(np.float32) / np.maximum(paper.astype(np.float32), 1.0) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Idea 3: make faint lines darker without changing their colour
# ---------------------------------------------------------------------------
def boost_contrast(rgb, clip_limit=None, tile_px=None):
    """CLAHE on the lightness channel only, so hues stay the same.

    The CLAHE grid is set in pixels (tile_px), not as a fixed 8x8 grid, so a
    1,024-row strip and the whole scan get tiles of the same size.
    """
    clip_limit = CLAHE_CLIP if clip_limit is None else clip_limit
    tile_px = CLAHE_TILE_PX if tile_px is None else tile_px
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    h, w = lab.shape[:2]
    grid = (max(1, round(w / tile_px)), max(1, round(h / tile_px)))  # (cols, rows)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid)
    lab[..., 0] = clahe.apply(np.ascontiguousarray(lab[..., 0]))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


# ---------------------------------------------------------------------------
# Idea 4: sharpen edges (try last; keep only if the score improves)
# ---------------------------------------------------------------------------
def sharpen(rgb, sigma=None, amount=None):
    """Unsharp mask: sharp = img + a * (img - blur(img)) = (1 + a) img - a blur.
    cv2.addWeighted saturates at 0 and 255, so nothing wraps."""
    sigma = SHARPEN_SIGMA if sigma is None else sigma
    amount = SHARPEN_AMOUNT if amount is None else amount
    blur = cv2.GaussianBlur(rgb, (0, 0), sigma)
    return cv2.addWeighted(rgb, 1.0 + amount, blur, -amount, 0)


# ---------------------------------------------------------------------------
# Idea 5: remove dust specks (careful: dotted curves are made of dots!)
# ---------------------------------------------------------------------------
def remove_specks(rgb, max_area=None, ink_thresh=None):
    """Paint ink blobs of at most max_area pixels white.
    Ink = grayscale darker than ink_thresh. Blobs are 8-connected."""
    max_area = SPECK_MAX_AREA if max_area is None else max_area
    ink_thresh = SPECK_INK_THRESH if ink_thresh is None else ink_thresh
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ink = (gray < ink_thresh).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] <= max_area
    small[0] = False                                 # label 0 is the background
    out = rgb.copy()
    out[small[labels]] = 255
    return out


def speck_sizes(rgb, ink_thresh=None):
    """Areas of all ink blobs, to choose max_area (e.g. np.bincount on a crop
    with a dotted curve: dots show up as a bump well above dust)."""
    ink_thresh = SPECK_INK_THRESH if ink_thresh is None else ink_thresh
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ink = (gray < ink_thresh).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    return stats[1:, cv2.CC_STAT_AREA]


# ---------------------------------------------------------------------------
# Idea 7: keep the lines, drop everything else
# ---------------------------------------------------------------------------
def long_lines(ink, length, gap, horizontal):
    """Ink pixels on straight horizontal (or vertical) runs at least `length` long.
    Dashes up to `gap` px apart are bridged first, so dashed grid lines count."""
    run = (1, length) if horizontal else (length, 1)
    bridge = (1, gap) if horizontal else (gap, 1)
    m = ink.astype(np.uint8)
    if gap > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones(bridge, np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones(run, np.uint8))
    return m.astype(bool) & ink


def thin_runs(run, ink, horizontal):
    """Drop run pixels that exist only by bridging stacked strokes: ink across the line wider
    than GRID_THIN_PX, and unbroken along it for under GRID_THIN_SEG px. Bridging dashes joins a
    curve drawn as stacked short strokes (1d190e14, 0a1dc88d) into "lines" hundreds of px long.
    Kept: thin lines (dotted too), and anything unbroken along the line (thick lines with ticks
    across, solid blocks). A pixel stays if GRID_THIN_SHARE of the run within GRID_THIN_WIN is ok."""
    k = GRID_THIN_PX + 1
    across = (k, 1) if horizontal else (1, k)        # (rows, cols) of a run across the line
    along = (1, GRID_THIN_SEG) if horizontal else (GRID_THIN_SEG, 1)
    m = ink.astype(np.uint8)
    wide = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones(across, np.uint8)).astype(bool)
    unbroken = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones(along, np.uint8)).astype(bool)
    ok = run & (~wide | unbroken)
    win = (2 * GRID_THIN_WIN + 1, 1) if horizontal else (1, 2 * GRID_THIN_WIN + 1)   # (w, h)
    n_ok = cv2.boxFilter(ok.astype(np.float32), -1, win, normalize=False, borderType=cv2.BORDER_CONSTANT)
    n_run = cv2.boxFilter(run.astype(np.float32), -1, win, normalize=False, borderType=cv2.BORDER_CONSTANT)
    return run & (n_ok >= GRID_THIN_SHARE * np.maximum(n_run, 1))


def bent_runs(run, ink, horizontal, dark=None):
    """Straight runs that bend away at an end: a curve's straight stretch, not grid.
    A run whose line, BEND_REACH px past BOTH ends, has left its own column (row) and carries on
    to one side only is a curve; grid lines run on, stop, or meet a line going both ways.
    Straight lines at right angles (>= 3 x BEND_SIDE: a narrow track's ruling at its corners)
    do not count as a bend."""
    if horizontal:
        return bent_runs(run.T, ink.T, False, None if dark is None else dark.T).T
    H, W = run.shape
    E, S = BEND_REACH, BEND_SIDE
    across = long_lines(ink, 3 * S, GRID_GAP, horizontal=True)
    side_ink = ink & ~cv2.dilate(across.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    hb = cv2.morphologyEx(run.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((max(GRID_GAP, 1), 1), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(hb, connectivity=8)
    bent = np.zeros(n, bool)
    dark_run = None
    if dark is not None and GRID_STROKE_TOL > 0 and run.any():
        on = run.ravel()
        cnt = np.bincount(lab.ravel()[on], minlength=n)
        dark_run = np.bincount(lab.ravel()[on], dark.ravel()[on].astype(np.float64), n) / np.maximum(cnt, 1)
        tone = float(np.median(dark[run])) + GRID_STROKE_TOL
    for i in range(1, n):
        x, y, w, h = st[i, :4]
        ends = touched = 0
        for r0, r1 in ((y - E, y), (y + h, y + h + E)):
            if r0 < 0 or r1 > H:
                break                                # at the strip edge: cannot tell
            f0, f1 = (max(y - 2 * E, 0), y - E + 1) if r0 < y else (y + h + E - 1, y + h + 2 * E)
            far = side_ink[f0:f1, max(x - 1, 0):x + w + 1].any()   # goes on (or the next dash starts);
                                                         # a line crossing there does not count
            win = side_ink[r0:r1]
            left = win[:, max(x - 1 - S, 0):max(x - 1, 0)].any()
            right = win[:, x + w + 1:x + w + 1 + S].any()
            ends += (not far) and left != right
            touched += (not far) and (left or right)
        bent[i] = ends == 2                          # grid lines meet a tick or a curve at one end at most
        if touched >= 1 and dark_run is not None:    # ...unless darker than the grid: a curve's spike, out of
            bent[i] |= dark_run[i] > tone            # a curve going on both ways, to a border (GRID_STROKE_TOL)
    return bent[lab] & run


def spans_track(h_run, tracks):
    """Pixels of h_run in rows (+-1) whose runs cover at least GRID_H_SPAN of their track's width. tracks: int map, 0
    outside, k = track k (borders without padding)."""
    K = int(tracks.max()) + 1
    if K <= 1:
        return h_run
    hr = cv2.dilate(h_run.astype(np.uint8), np.ones((3, 1), np.uint8)).astype(bool)
    rows = np.arange(h_run.shape[0])[:, None]
    idx = rows * K + tracks
    inside = tracks > 0
    width = np.bincount(idx[inside], minlength=h_run.shape[0] * K)
    cover = np.bincount(idx[inside & hr], minlength=h_run.shape[0] * K)
    ok = cover >= GRID_H_SPAN * np.maximum(width, 1)
    return h_run & ok[idx] & inside


def thin_vertical(v_run, ink):
    """Pixels of v_run with paper GRID_V_THIN_PX to the left and right over at least GRID_THIN_SHARE of the run within
    GRID_THIN_WIN rows: a line, not a column through a dense curve (55b966ac)."""
    k = GRID_V_THIN_PX
    left = np.zeros_like(ink); left[:, k:] = ink[:, :-k]
    right = np.zeros_like(ink); right[:, :-k] = ink[:, k:]
    thin = v_run & ~left & ~right
    win = (1, 2 * GRID_THIN_WIN + 1)
    n_thin = cv2.boxFilter(thin.astype(np.float32), -1, win, normalize=False, borderType=cv2.BORDER_CONSTANT)
    n_run = cv2.boxFilter(v_run.astype(np.float32), -1, win, normalize=False, borderType=cv2.BORDER_CONSTANT)
    return v_run & (n_thin >= GRID_THIN_SHARE * np.maximum(n_run, 1))


def _main_colours(px, max_colours=3, min_share=0.15):
    """[(colour, share)] of the commonest colours (binned 8 levels per channel)."""
    if len(px) < 200:
        return []
    code = (px[:, 0] // 32).astype(np.int32) * 64 + (px[:, 1] // 32) * 8 + (px[:, 2] // 32)
    counts = np.bincount(code, minlength=512)
    out = []
    for c in np.argsort(counts)[::-1][:max_colours]:
        if counts[c] < min_share * len(px):
            break
        out.append((np.median(px[code == c], axis=0), counts[c] / len(px)))
    return out


def _is_neutral(c, spread=40):
    return float(np.max(c) - np.min(c)) <= spread


def grid_colours(rgb, h_mask, v_mask):
    """Grid colours: the main grey/black colours of the long horizontal and
    vertical runs, plus a coloured one only if it dominates the horizontal runs
    (GRID_COLOURED_SHARE), so a curve's long flat steps don't count as grid."""
    out = []
    h_px = rgb[h_mask]
    for c, _ in _main_colours(h_px, max_colours=4, min_share=0.05):
        if _is_neutral(c):
            out.append(c)
        else:                                        # share of the runs in this colour at any
            share = matches_faded(h_px[None], [c], GRID_COLOUR_TOL).mean()   # strength (a dark
            if share >= GRID_COLOURED_SHARE:         # blue grid spreads over several bins)
                out.append(c)
    for c, _ in _main_colours(rgb[v_mask], max_colours=4, min_share=0.05):
        if _is_neutral(c):
            out.append(c)
    return out


def matches_faded(rgb, colours, tol):
    """True where a pixel is one of `colours` laid on white at any strength, so
    anti-aliased edges and faint copies of a grid colour match too.
    In "ink" terms (255 - pixel), the pixel must lie on the segment from white
    to the colour, within `tol` (0-255) in every channel.
    The answer depends on the colour only, so it is worked out once per distinct colour present and
    looked up (same arithmetic, same result; 5-10 x faster on a strip with far fewer colours than pixels)."""
    shape = rgb.shape[:2]
    px = rgb.reshape(-1, 3)
    code = (px[:, 0].astype(np.int32) << 16) | (px[:, 1].astype(np.int32) << 8) | px[:, 2]
    present = np.zeros(1 << 24, bool)
    present[code] = True
    uniq = np.flatnonzero(present)
    if len(uniq) * 4 > len(code):                    # nearly every pixel its own colour: no gain
        return _matches_faded_px(rgb, colours, tol)
    cols = np.stack([uniq >> 16, (uniq >> 8) & 255, uniq & 255], axis=1).astype(np.uint8)
    lut = np.zeros(1 << 24, bool)
    lut[uniq] = _matches_faded_px(cols[None], colours, tol)[0]
    return lut[code].reshape(shape)


def _matches_faded_px(rgb, colours, tol):
    """matches_faded, pixel by pixel."""
    v = 255.0 - rgb.astype(np.float32)
    match = np.zeros(rgb.shape[:2], bool)
    for c in colours:
        g = 255.0 - np.asarray(c, np.float32)
        n2 = float(g @ g)
        if n2 < 1:
            continue
        t = np.clip((v @ g) / n2, 0.0, 1.0)
        match |= np.abs(v - t[..., None] * g).max(axis=2) <= tol
    return match


def crossings(grid_part, other_ink, reach, horizontal):
    """Pixels of a horizontal (vertical) grid line where other ink continues both
    above and below (left and right) within `reach` px: a curve crossing it."""
    side = (1, 5) if horizontal else (5, 1)          # let a slanted curve shift 2 px
    r = cv2.dilate(other_ink.astype(np.uint8), np.ones(side, np.uint8)).astype(bool)
    before = np.zeros_like(r)
    after = np.zeros_like(r)
    for k in range(1, reach + 1):
        if horizontal:
            before[k:] |= r[:-k]
            after[:-k] |= r[k:]
        else:
            before[:, k:] |= r[:, :-k]
            after[:, :-k] |= r[:, k:]
    return grid_part & before & after


def follow_along(line, other, horizontal, gap):
    """Pixels of a horizontal (vertical) grid line lying between two one-sided touches of curve ink
    at most `gap` px apart along it: a curve lying on the line (see GRID_FOLLOW_GAP)."""
    if horizontal:
        return follow_along(line.T, other.T, False, gap).T
    R, A = GRID_FOLLOW_REACH, GRID_FOLLOW_ACROSS        # vertical line: sides are left and right
    left = np.zeros_like(line)
    right = np.zeros_like(line)
    for k in range(1, R + 1):                       # line pixels with curve ink k px to the left / right
        left[:, k:] |= other[:, :-k]
        right[:, :-k] |= other[:, k:]
    left &= line
    right &= line
    across = np.ones((1, 2 * A + 1), np.uint8)      # spread over the line's width
    along3 = np.ones((7, 1), np.uint8)              # +-3 px along: a crossing's two sides
    L = cv2.dilate(left.astype(np.uint8), across)
    Rt = cv2.dilate(right.astype(np.uint8), across)
    one = (L & ~cv2.dilate(Rt, along3)) | (Rt & ~cv2.dilate(L, along3))
    one = one.astype(bool) & line
    if not one.any():
        return one
    bridged = cv2.morphologyEx(one.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((gap + 1, 1), np.uint8))
    bridged = cv2.dilate(bridged, across).astype(bool)
    return bridged & line


def on_line_darker(line, dark, horizontal):
    """Pixels of a grid line more than GRID_TONE_TOL darker than the line's mean within GRID_TONE_WIN px
    along it: a curve's dash or stroke lying on the line (f5f09b2c: black dashes on a grey grid)."""
    win = (2 * GRID_TONE_WIN + 1, 1) if horizontal else (1, 2 * GRID_TONE_WIN + 1)    # (w, h)
    lf = line.astype(np.float32)
    s = cv2.boxFilter(dark.astype(np.float32) * lf, -1, win, normalize=False, borderType=cv2.BORDER_CONSTANT)
    n = cv2.boxFilter(lf, -1, win, normalize=False, borderType=cv2.BORDER_CONSTANT)
    darker = (line & (dark > s / np.maximum(n, 1) + GRID_TONE_TOL)).astype(np.uint8)
    if GRID_TONE_MIN_LEN > 1:
        k = (1, GRID_TONE_MIN_LEN) if horizontal else (GRID_TONE_MIN_LEN, 1)       # (rows, cols)
        darker = cv2.morphologyEx(darker, cv2.MORPH_OPEN, np.ones(k, np.uint8))
    return darker.astype(bool)


def ink_threshold(dark, pct=50):
    """Per-pixel ink threshold: INK_THRESH, raised on textured paper by
    INK_NOISE_K x the noise of each INK_NOISE_BLOCK block: its INK_NOISE_PCT percentile,
    scaled to a median (0 on clean paper, where lines leave white gaps in every block)."""
    if INK_NOISE_K <= 0:
        return np.full(dark.shape, float(INK_THRESH), np.float32)
    B = max(8, int(INK_NOISE_BLOCK))
    h, w = dark.shape
    H, W = -(-h // B) * B, -(-w // B) * B
    blocks = np.pad(dark, ((0, H - h), (0, W - w)), mode="edge")
    blocks = blocks.reshape(H // B, B, W // B, B).transpose(0, 2, 1, 3).reshape(H // B, W // B, -1)
    pct = min(max(pct, 1), 99)
    med = (np.percentile(blocks, pct, axis=2) * (50.0 / pct)).astype(np.float32)
    med = cv2.resize(med, (W, H), interpolation=cv2.INTER_LINEAR)[:h, :w]
    return np.minimum(INK_THRESH + INK_NOISE_K * med, INK_THRESH_MAX)


def find_ink(dark, pct=50):
    """Ink mask: pixels above the (noise-raised) threshold, plus fainter pixels
    down to threshold - INK_HYST that touch them (hysteresis)."""
    src = dark
    if INK_NOISE_SOLID_AREA > 0 and INK_NOISE_K > 0:     # lines, curves, text: not texture (f833b8da)
        n, lab, st, _ = cv2.connectedComponentsWithStats((dark >= INK_THRESH).astype(np.uint8), connectivity=8)
        if n > 1:
            mean = np.bincount(lab.ravel(), dark.ravel().astype(np.float64), n) / np.maximum(st[:, cv2.CC_STAT_AREA], 1)
            solid = (st[:, cv2.CC_STAT_AREA] >= INK_NOISE_SOLID_AREA) & (mean >= INK_NOISE_SOLID_INK)
            solid[0] = False
            if solid.any():
                src = np.where(solid[lab], 0, dark).astype(dark.dtype)
    t = ink_threshold(src, pct)
    strong = dark >= t
    if INK_HYST <= 0:
        return strong
    weak = (dark >= t - INK_HYST).astype(np.uint8)
    n, lab = cv2.connectedComponents(weak, connectivity=8)
    has_strong = np.zeros(n, bool)
    has_strong[np.unique(lab[strong])] = True
    has_strong[0] = False
    return has_strong[lab]


def fill_colours(rgb):
    """Candidate fill colours: common colours (binned 8 levels per channel, at least
    FILL_MIN_SHARE of the pixels) that are neither paper-white nor dark ink."""
    px = rgb[::2, ::2].reshape(-1, 3)
    code = (px[:, 0] // 32).astype(np.int32) * 64 + (px[:, 1] // 32) * 8 + (px[:, 2] // 32)
    counts = np.bincount(code, minlength=512)
    out = []
    for c in np.argsort(counts)[::-1][:16]:
        if counts[c] < FILL_MIN_SHARE * len(px):
            break
        col = np.median(px[code == c], axis=0)
        if col.min() >= 225 or col.max() < FILL_MAX_DARK:
            continue                                 # paper, or black / navy ink
        out.append(col)
    return out


def unfill(rgb, return_mask=False):
    """Turn fills (shaded tracks, colour bands, panels) into white paper by dividing
    by the local fill colour (see FILL_BY_COLOUR). Only recolours: no pixel is deleted."""
    fill = np.zeros(rgb.shape[:2], bool)
    bridge = np.ones((FILL_BRIDGE, FILL_BRIDGE), np.uint8)
    block = np.ones((FILL_CORE, FILL_CORE), np.uint8)
    edge = np.ones((2 * FILL_EDGE + 1,) * 2, np.uint8)
    px = np.ascontiguousarray(rgb)
    for c in fill_colours(rgb):
        # |pixel - c| <= FILL_TOL in every channel, in 8 bits: integer pixels, so the bounds round inwards
        lo = tuple(float(v) for v in np.clip(np.ceil(c - FILL_TOL), 0, 255))
        hi = tuple(float(v) for v in np.clip(np.floor(c + FILL_TOL), 0, 255))
        m = (cv2.inRange(px, lo, hi) > 0).astype(np.uint8)
        solid = cv2.morphologyEx(m, cv2.MORPH_CLOSE, bridge)   # grid lines drawn over the fill
        core = cv2.morphologyEx(solid, cv2.MORPH_OPEN, block)  # solid blocks: no curve is this thick
        n, lab, st, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
        if n > 1:                                    # and really solid (bunched curve wiggles leave
            own = np.bincount(lab.ravel(), m.ravel().astype(np.float64), n)   # paper in the gaps
            ok = (own / np.maximum(st[:, cv2.CC_STAT_AREA], 1) >= FILL_SOLID) & \
                 (st[:, cv2.CC_STAT_AREA] >= FILL_MIN_AREA)                    # the bridge closed)
            ok[0] = False
            core = ok[lab].astype(np.uint8)
            if FILL_CORE_SHARE > 0 and core.any():   # a curve bunch: small solid part of a long stroke
                ns, ls, ss, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
                cin = np.bincount(ls.ravel(), core.ravel().astype(np.float64), ns)
                fill_region = cin >= FILL_CORE_SHARE * np.maximum(ss[:, cv2.CC_STAT_AREA], 1)
                fill_region[0] = False
                core &= fill_region[ls].astype(np.uint8)
        if core.any():
            fill |= m.astype(bool) & cv2.dilate(core, edge).astype(bool)
    out = rgb
    if fill.any():
        f32 = rgb.astype(np.float32)
        w = fill.astype(np.float32)                  # local fill colour: mean of fill pixels around
        cnt = cv2.boxFilter(w, -1, (FILL_WIN, FILL_WIN), borderType=cv2.BORDER_REFLECT)
        bg = cv2.boxFilter(f32 * w[..., None], -1, (FILL_WIN, FILL_WIN), borderType=cv2.BORDER_REFLECT)
        near = cnt > 0.02
        bg = bg[near] / cnt[near, None]
        px = f32[near]
        bright = bg >= 64                            # channels the fill has: divide by them
        ratio = np.where(bright, np.minimum(px / np.maximum(bg, 1.0), 1.0), 1.0)
        r = ratio.min(axis=1, keepdims=True)         # how much the pixel darkens the fill
        new = np.where(bright, 255.0 * ratio, np.maximum(px, 255.0 * r))   # channels it lacks
        out = rgb.copy()
        out[near] = np.clip(new, 0, 255).astype(np.uint8)
    return (out, fill) if return_mask else out


def isolate_lines(rgb, return_masks=False, one_ink=False, photo_ref=None, flat_ref=None, noise_pct=50,
                  bilevel=False, grey=False, tracks=None):
    """Keep the curves, fade the grid, paint everything else white.

    1. ink  = pixels at least INK_THRESH from white (raised on textured paper,
       faint pixels touching ink kept: find_ink)
    0. fills turned into paper by colour (unfill), if FILL_BY_COLOUR
    2. fills / photos: ink blobs >= FILL_MIN_WIDTH thick both ways -> white; a flat
       one-colour fill (shaded track) is turned into paper instead, keeping the curves on it
    3. grid: long straight runs (GRID_H_LEN / GRID_V_LEN) whose colour is one of
       the grid colours (learnt from the horizontal runs), minus the pixels where
       a curve crosses them -> faded to GRID_OPACITY
    4. off-grid: ink blobs entirely farther than OFFGRID_REACH from the grid -> white
    5. paper (not ink) -> white; remaining ink darkened by LINE_GAIN
    one_ink=True (aged paper, printed in one ink): every long straight run is grid
    whatever its colour, treated as the curves' own colour (GRID_OPACITY_SAME).
    photo_ref: the image photos are found in (default rgb, before unfill); flat_ref: the
    image a thick blob is judged one flat colour on (default photo_ref). See UNFILL_FIRST.
    bilevel=True: bilevel protection (BILEVEL_PROTECT_*, BILEVEL_FOLLOW_GAP). grey=True: grey scan, darker
    strokes on grid rows are curve (GRID_STROKE_TOL).
    """
    near_px = BILEVEL_PROTECT_NEAR_PX if bilevel else GRID_PROTECT_NEAR_PX
    min_area = BILEVEL_PROTECT_MIN_AREA if bilevel else GRID_PROTECT_MIN_AREA
    follow = BILEVEL_FOLLOW_GAP if bilevel else GRID_FOLLOW_GAP
    rgb0 = rgb if photo_ref is None else photo_ref   # before unfill: photos are judged on these
    dark0 = ink_amount(rgb0)
    flat0 = rgb0 if flat_ref is None else flat_ref
    if FILL_BY_COLOUR:
        rgb = unfill(rgb)
    dark = ink_amount(rgb)
    ink = find_ink(dark, noise_pct)
    removed = np.zeros_like(ink)

    if REMOVE_FILLS and FILL_MIN_WIDTH > 1:
        sq = np.ones((FILL_MIN_WIDTH, FILL_MIN_WIDTH), np.uint8)
        solid = (dark0 >= INK_THRESH).astype(np.uint8)  # fixed threshold: a photo is found whole
        thick = cv2.morphologyEx(solid, cv2.MORPH_OPEN, sq)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(thick, connectivity=8)
        is_fill = np.zeros(n, bool)
        if n > 1:                                    # a fill must be dark on average; texture blotches are pale
            mean = np.bincount(lab.ravel(), dark0.ravel().astype(np.float64), n) / np.maximum(np.bincount(lab.ravel(), minlength=n), 1)
            is_fill = (mean >= FILL_INK) & (np.arange(n) > 0)
        k5 = np.ones((5, 5), np.uint8)
        for i in np.flatnonzero(is_fill) if (FILL_AS_PAPER or FILL_BY_COLOUR) else []:
            x, y, w, h = stats[i, :4]                # one flat colour (a shaded track)? then it is paper:
            box = (slice(max(0, y - 2), y + h + 2), slice(max(0, x - 2), x + w + 2))
            comp = lab[box] == i
            px = flat0[box][comp].astype(np.float32)
            med = np.median(px, axis=0)
            if np.mean(np.abs(px - med).max(axis=1) <= FILL_UNIFORM_TOL) < FILL_UNIFORM_SHARE:
                continue                             # patchy (photo, colour map): remove it below
            is_fill[i] = False                       # pixels of the fill colour -> paper; curves keep theirs
            if FILL_BY_COLOUR:
                continue                             # unfill has already recoloured it
            region = cv2.dilate(comp.astype(np.uint8), k5).astype(bool)
            near = matches_faded(rgb[box], [med], FILL_UNIFORM_TOL)   # incl. edges blending into white
            sub_ink = ink[box]                       # a view: writes go into ink. Recomputed, since the
            sub_ink[region] = (~near & (dark[box] >= INK_THRESH))[region]   # noise-raised threshold
        thick = is_fill[lab].astype(np.uint8)
        thick = cv2.dilate(thick, k5).astype(bool) & ink
        removed |= thick
        ink &= ~thick

    h_run = long_lines(ink, GRID_H_LEN, GRID_GAP, horizontal=True)
    v_run = long_lines(ink, GRID_V_LEN, GRID_GAP, horizontal=False)
    if tracks is not None:                           # grid as the tracks define it (new order, see GRID_H_SPAN)
        h_run = spans_track(h_run, tracks)
        v_run = thin_vertical(v_run, ink)
    if GRID_THIN_PX > 0:                             # stacked strokes and solid bars are not grid
        h_run = thin_runs(h_run, ink, horizontal=True)
        v_run = thin_runs(v_run, ink, horizontal=False)
    if BEND_REACH > 0:                               # a curve's straight stretch is not grid
        tone = dark if grey else None                # darker strokes: grey scans only (GRID_STROKE_TOL)
        h_bent = bent_runs(h_run, ink, horizontal=True, dark=tone)
        v_bent = bent_runs(v_run, ink, horizontal=False, dark=tone)
        h_run &= ~h_bent
        v_run &= ~v_bent
    colours = grid_colours(rgb, h_run, v_run)
    col_masks = [matches_faded(rgb, [c], GRID_COLOUR_TOL) & ink for c in colours]
    if one_ink:                                      # palette scans of aged paper: grid in many tints
        col_masks = [ink.copy()]
    grid_col = np.zeros_like(ink)
    for m in col_masks:
        grid_col |= m
    k3 = np.ones((3, 3), np.uint8)                   # take the lines' anti-aliased rims too
    h_grid = cv2.dilate(h_run.astype(np.uint8), k3).astype(bool) & grid_col
    v_col = grid_col
    if GRID_V_OWN_COLOURS and not one_ink:           # vertical lines in the vertical runs' own colours (6b41fbb2)
        v_cols = [c for c, _ in _main_colours(rgb[v_run], max_colours=4, min_share=0.05) if _is_neutral(c)]
        v_cols += [c for c in colours if not _is_neutral(c)]       # a coloured grid (dominates the horizontals)
        v_col = (matches_faded(rgb, v_cols, GRID_COLOUR_TOL) & ink) if v_cols else np.zeros_like(ink)
    v_grid = cv2.dilate(v_run.astype(np.uint8), k3).astype(bool) & v_col
    other_colour = ink & ~(h_grid | v_grid)          # for the shared-colour test, as before the flat rule
    if GRID_FLAT_LEN > 0:                            # long flat lines are grid in any colour
        flat = long_lines(ink, GRID_FLAT_LEN, GRID_GAP, horizontal=True) & ~h_grid
        # ~h_grid: lines already grid by colour stay out, else the curves crossing a dense
        # grid get into the line colours and the rim takes them (40d6ab03 lost 19k curve px)
        span = cv2.dilate(flat.astype(np.uint8), np.ones((5, 1), np.uint8)).sum(axis=1)
        flat &= (span >= GRID_FLAT_SPAN * flat.shape[1])[:, None]   # only lines across the log
        if flat.any():
            fc = [c for c, _ in _main_colours(rgb[flat], max_colours=6, min_share=0.01)]
            rim = cv2.dilate(flat.astype(np.uint8), k3).astype(bool) & ink
            rim &= matches_faded(rgb, fc, GRID_COLOUR_TOL) if fc else flat
            h_grid |= flat | rim
    grid = h_grid | v_grid
    other = ink & ~grid
    other_all = other
    if min_area > 0:                                 # specks don't protect grid (f27898ec)
        n, lab, st, _ = cv2.connectedComponentsWithStats(other.astype(np.uint8), connectivity=8)
        other = other & (st[:, cv2.CC_STAT_AREA] >= min_area)[lab]
    protect = (crossings(h_grid, other, GRID_PROTECT_PX, horizontal=True)
               | crossings(v_grid, other, GRID_PROTECT_PX, horizontal=False))
    if GRID_TONE_TOL > 0:                            # darker than its own line: lies on it (f5f09b2c)
        protect |= ((on_line_darker(h_grid, dark, True) & ~v_grid)       # where two grid lines cross,
                    | (on_line_darker(v_grid, dark, False) & ~h_grid))    # the darker one is not foreign
    grid &= ~protect
    # grid colours the curves use too (black on black): fade those only to GRID_OPACITY_SAME
    shared = np.zeros_like(ink)
    n_other = other_colour.sum()                     # flat lines left in: removing them tipped a
                                                     # grid colour over GRID_SAME_SHARE (d364f4ba)
    for m in col_masks:                              # do the curves (non-grid ink) use this colour?
        if n_other and (m & other_colour).sum() >= GRID_SAME_SHARE * n_other:
            shared |= m & grid
    if one_ink and shared.any() and GRID_V_LEN_SAME > GRID_V_LEN:  # aged, one ink: vertical lines must be longer
        v_long = long_lines(ink, GRID_V_LEN_SAME, GRID_GAP, horizontal=False)
        v_long = cv2.dilate(v_long.astype(np.uint8), k3).astype(bool)
        short_v = shared & v_grid & ~h_grid & ~v_long
        grid &= ~short_v
        shared &= ~short_v
    if shared.any() and near_px > 0:                 # same colour: keep grid touching curve ink,
        k = 2 * near_px + 1                          # since a curve may lie along the line there
        near = cv2.dilate(other.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
        protect |= shared & near
        grid &= ~protect
        shared &= ~protect

    if shared.any() and follow > 0:                  # a curve lying along a line of its own colour
        touch = other_all
        if GRID_FOLLOW_MIN_AREA > 0:
            n, lab, st, _ = cv2.connectedComponentsWithStats(touch.astype(np.uint8), connectivity=8)
            touch = touch & (st[:, cv2.CC_STAT_AREA] >= GRID_FOLLOW_MIN_AREA)[lab]
        fol = (follow_along(h_grid & shared, touch, True, follow)
               | follow_along(v_grid & shared, touch, False, follow))
        protect |= fol
        grid &= ~protect
        shared &= ~protect

    if REMOVE_OFFGRID and OFFGRID_REACH > 0 and tracks is None:   # with tracks, the cut did this
        k = 2 * OFFGRID_REACH + 1
        region = cv2.dilate((h_grid | v_grid).astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
        if region.mean() >= OFFGRID_MIN_COVER:       # no grid found: leave the strip alone
            j = max(1, OFFGRID_JOIN)                 # join dotted pieces into one blob
            joined = cv2.dilate(ink.astype(np.uint8), np.ones((j, j), np.uint8))
            n, lab = cv2.connectedComponents(joined, connectivity=8)
            touches = np.zeros(n, bool)
            touches[np.unique(lab[region & joined.astype(bool)])] = True
            off = ink & ~touches[lab]
            removed |= off
            ink &= ~off

    if GRID_COVER_REACH > 0 and tracks is None:                       # columns with no horizontal ruling nearby
        above = np.zeros_like(ink); above[4:] = ink[:-4]
        below = np.zeros_like(ink); below[:-4] = ink[4:]
        rule = h_grid | (long_lines(ink, GRID_COVER_LEN, GRID_GAP, horizontal=True) & grid_col)
        thin = rule & ~above & ~below                # a ruled line has paper above and below; a run
        win = (2 * GRID_COVER_LEN + 1, 1)            # bridged across stripes has ink both sides almost
        n_thin = cv2.boxFilter(thin.astype(np.float32), -1, win, normalize=False,   # all along. Judged
                               borderType=cv2.BORDER_CONSTANT)   # along the row, not per connected line:
        n_rule = cv2.boxFilter(rule.astype(np.float32), -1, win, normalize=False,   # a track's lines join
                               borderType=cv2.BORDER_CONSTANT)   # a stripe track's (1b9f0ece)
        thin = rule & (n_thin >= GRID_COVER_THIN * np.maximum(n_rule, 1))
        if GRID_COVER_SOLID > 0:                     # unbroken lines inside fills: stipple above and
            solid = long_lines(ink, GRID_COVER_SOLID, 1, horizontal=True) & grid_col  # below (186bf66c),
            box = lambda m: cv2.boxFilter(m.astype(np.float32), -1, win, normalize=False,     # not the
                                          borderType=cv2.BORDER_CONSTANT)  # inside or edge of a solid
            lim = 0.8 * np.maximum(box(solid), 1)                         # block: ink on neither side
            thin |= solid & (box(solid & above) < lim) & (box(solid & below) < lim)   # near all along
        near = cv2.boxFilter(thin.astype(np.float32), -1, (1, 2 * GRID_COVER_REACH + 1),
                             normalize=False, borderType=cv2.BORDER_CONSTANT) > 0.5
        if GRID_COVER_SLACK > 0:
            near = cv2.dilate(near.astype(np.uint8), np.ones((1, 2 * GRID_COVER_SLACK + 1), np.uint8)).astype(bool)
        if near.mean() >= GRID_COVER_MIN:            # grid-coloured lines only: dense stripes and
            ruling = h_grid | v_grid                 # dithering also make long runs once bridged
            free = (ink & ~ruling).astype(np.uint8)
            n, lab = cv2.connectedComponents(free, connectivity=8)
            total = np.bincount(lab.ravel(), minlength=n)
            outside = np.bincount(lab[~near], minlength=n)
            drop = outside * 2 >= total              # a blob goes whole if most of it is unruled
            drop[0] = False                          # (digits whole; a curve poking out stays)
            off = (drop[lab] & free.astype(bool)) | (ruling & ink & ~near)
            removed |= off
            ink &= ~off

    out = rgb.copy()
    out[removed] = 255
    if BG_TO_WHITE:
        out[~ink] = 255
    lines = ink & ~grid
    if LINE_GAIN != 1:                               # scale ink, capped so no channel overflows:
        v = 255.0 - out[lines].astype(np.float32)    # the ratio between channels (the hue) stays
        f = np.minimum(LINE_GAIN, 255.0 / np.maximum(v.max(axis=1, keepdims=True), 1.0))
        out[lines] = (255.0 - v * f).astype(np.uint8)
    for part, opacity in ((grid & ~shared, GRID_OPACITY), (shared, GRID_OPACITY_SAME)):
        if opacity < 1:
            v = (255.0 - out[part].astype(np.float32)) * opacity
            out[part] = (255.0 - v).astype(np.uint8)
    if return_masks:
        return out, dict(lines=lines, grid=grid, shared=shared, protect=protect, removed=removed)
    return out


# ---------------------------------------------------------------------------
# Put the ideas together, each one switchable
# ---------------------------------------------------------------------------
def paper_colour(rgb):
    """Median colour of the lighter half of the pixels (subsampled): the paper."""
    px = rgb[::4, ::4].reshape(-1, 3)
    lo = px.min(axis=1)
    return np.median(px[lo >= np.percentile(lo, 50)], axis=0)


def is_aged(rgb):
    """True if the paper is warm (brown / cream / pink): red - blue >= AGED_WARM,
    with blue >= AGED_MIN_BLUE so a yellow fill does not count, and under
    AGED_MAX_WHITE of pure white pixels (a digital log with a tinted panel). Raw scan."""
    r, g, b = paper_colour(rgb)
    white = np.mean(rgb[::4, ::4].min(axis=2) >= 245)
    return bool(r - b >= AGED_WARM and b >= AGED_MIN_BLUE and white < AGED_MAX_WHITE)


def is_grey(rgb):
    """True for a grey scan (every pixel R = G = B) with more than 2 tones (not bilevel). Raw scan."""
    px = rgb[::4, ::4]
    if not (np.array_equal(px[..., 0], px[..., 1]) and np.array_equal(px[..., 1], px[..., 2])):
        return False
    return len(np.unique(px[..., 0])) > 2


def is_dithered(rgb):
    """True for bilevel and colour-palette scans (<= 256 colours, not all grey): their
    tones are printed as scattered dots. Grey (mode L) and RGB scans are continuous; a clean
    digital RGB log with few colours counts as dithered, which only keeps the median. Raw scan."""
    px = rgb[::4, ::4].reshape(-1, 3).astype(np.int32)
    n = len(np.unique((px[:, 0] << 16) | (px[:, 1] << 8) | px[:, 2]))
    grey = bool(np.all(px[:, 0] == px[:, 1]) and np.all(px[:, 1] == px[:, 2]))
    return n <= 2 or (n <= 256 and not grey)


def is_bilevel(rgb):
    """True for a bilevel scan: two colours at most (black and white). Raw scan."""
    px = rgb[::4, ::4].reshape(-1, 3).astype(np.int32)
    return len(np.unique((px[:, 0] << 16) | (px[:, 1] << 8) | px[:, 2])) <= 2


def aged_cleanup(rgb, grid=None):
    """For aged paper, after isolate_lines: drop speckle blobs, make lines black.
    grid: isolate_lines' grid mask. Grid pixels are left as isolate_lines faded them
    (made grey, not darkened), and speckle touching the grid is no longer saved by
    the grid's length."""
    out = rgb.copy()
    grid = np.zeros(rgb.shape[:2], bool) if grid is None else grid
    dark = ink_amount(out)
    blob = ((dark > 0) & ~grid).astype(np.uint8)     # curve ink (paper is already 255)
    n, lab, st, _ = cv2.connectedComponentsWithStats(blob, connectivity=8)
    peak = np.zeros(n, np.int32)
    np.maximum.at(peak, lab.ravel(), dark.ravel().astype(np.int32))
    speck = (st[:, cv2.CC_STAT_AREA] < AGED_SPECK_AREA) & (peak < AGED_LINE_INK) & \
            (np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) < AGED_SPECK_LEN)
    speck[0] = False
    out[speck[lab]] = 255
    if AGED_BLACK:                                   # curves darkened, grid stays as faded
        v = ink_amount(out).astype(np.float32) * np.where(grid, 1.0, AGED_GAIN)
        out[:] = (255 - np.clip(v, 0, 255)).astype(np.uint8)[..., None]
    return out


def steps_on(flatten=None, isolate=None, contrast=None, sharp=None, specks=None, aged=False):
    """Names of the steps clean() will run, in order."""
    on = [("flatten", DO_FLATTEN if flatten is None else flatten),
          ("isolate", DO_ISOLATE if isolate is None else isolate),
          ("aged", aged),
          ("contrast", DO_CONTRAST if contrast is None else contrast),
          ("sharpen", DO_SHARPEN if sharp is None else sharp),
          ("specks", DO_SPECKS if specks is None else specks)]
    return [n for n, v in on if v]


def clean(rgb, flatten=None, isolate=None, contrast=None, sharp=None, specks=None, aged=None,
          dithered=None, bilevel=None, grey=None, tracks=None):
    """Run the steps in order, only those switched on (None = use DO_*).
    aged: None = detect on this image (is_aged) when DO_AGED; tiles() detects once
    per scan so every strip gets the same treatment. dithered: the same, for is_dithered
    (picks the ink-noise percentile, INK_NOISE_PCT); bilevel: the same, for is_bilevel (BILEVEL_PROTECT_*).
    Every step keeps the shape (H, W, 3): no pixel moves."""
    if aged is None:
        aged = DO_AGED and is_aged(rgb)
    if dithered is None:
        dithered = is_dithered(rgb)
    if bilevel is None:
        bilevel = is_bilevel(rgb)
    if grey is None:
        grey = is_grey(rgb)
    funcs = dict(flatten=flatten_background, isolate=isolate_lines, contrast=boost_contrast,
                 sharpen=sharpen, specks=remove_specks)
    if aged:
        funcs["flatten"] = lambda x: flatten_background(x, AGED_FLATTEN_K, AGED_FLATTEN_SIGMA, median=True)
    steps = steps_on(flatten, isolate, contrast, sharp, specks, aged)
    out, grid = rgb, None
    refs = dict(noise_pct=50 if dithered else INK_NOISE_PCT, bilevel=bilevel, grey=grey,   # see INK_NOISE_PCT
                tracks=tracks)
    if UNFILL_FIRST and FILL_BY_COLOUR and not aged and "isolate" in steps:
        refs.update(photo_ref=funcs["flatten"](rgb) if "flatten" in steps else rgb, flat_ref=rgb)
        out = unfill(rgb)                            # fills still one colour here (see UNFILL_FIRST)
    for name in steps:
        if name == "isolate" and aged:              # the aged step needs to know which ink is grid
            out, masks = isolate_lines(out, return_masks=True, one_ink=True)
            grid = masks["grid"]
        elif name == "isolate":
            out = isolate_lines(out, **refs)
        elif name == "aged":
            out = aged_cleanup(out, grid)
        else:
            out = funcs[name](out)
    return out


def needed_margin():
    """Rows a strip must be padded with so its edge rows come out as if the whole
    scan had been cleaned: the reach of each step switched on, added up."""
    m = 0
    steps = steps_on()
    if "flatten" in steps:
        m += (FLATTEN_K // 2 + int(3 * (FLATTEN_SIGMA or FLATTEN_K / 2))
              + int(3 * FLATTEN_PRE_BLUR * FLATTEN_SCALE) + 2 * FLATTEN_SCALE + 1)
    if "isolate" in steps:
        m += FILL_CORE + FILL_BRIDGE + FILL_EDGE + FILL_WIN if FILL_BY_COLOUR else 0
        m += (2 * FILL_MIN_WIDTH + 2 * GRID_GAP + max(GRID_V_LEN, GRID_V_LEN_SAME) + GRID_PROTECT_PX + GRID_TONE_WIN
              + max(GRID_FOLLOW_GAP, BILEVEL_FOLLOW_GAP) + OFFGRID_REACH
              + OFFGRID_JOIN + INK_NOISE_BLOCK + GRID_COVER_REACH + 6)
    if DO_AGED:
        m += AGED_SPECK_LEN
    if "contrast" in steps:
        m += CLAHE_TILE_PX
    if "sharpen" in steps:
        m += int(3 * SHARPEN_SIGMA) + 1
    return m


# ---------------------------------------------------------------------------
# Idea 6: cut the tall scan into overlapping strips for the U-Net
# ---------------------------------------------------------------------------
def tile_starts(n_rows, height=None, overlap=None):
    """Top rows of the strips: every (height - overlap) rows, and the last one
    moved up to end at the bottom of the scan, so every strip is full height
    (unless the whole scan is shorter than one strip)."""
    height = TILE_HEIGHT if height is None else height
    overlap = TILE_OVERLAP if overlap is None else overlap
    step = height - overlap
    if step <= 0:
        raise ValueError("overlap must be smaller than height")
    if n_rows <= height:
        return [0]
    starts = list(range(0, n_rows - height + 1, step))
    if starts[-1] + height < n_rows:
        starts.append(n_rows - height)
    return starts


def tiles(rgb, height=None, overlap=None, margin=None, **clean_kwargs):
    """Yield (y0, tile): full-width strips, cleaned one at a time.

    Each strip is cleaned with `margin` extra rows above and below, which are
    then cut off, so the filters behave the same at strip edges as in the
    middle. Row r of a tile is row y0 + r of the scan.
    """
    height = TILE_HEIGHT if height is None else height
    margin = (TILE_MARGIN if TILE_MARGIN is not None else needed_margin()) if margin is None else margin
    n_rows = rgb.shape[0]
    if "aged" not in clean_kwargs:                   # decide once for the whole scan
        clean_kwargs["aged"] = DO_AGED and is_aged(rgb)
    if "dithered" not in clean_kwargs:
        clean_kwargs["dithered"] = is_dithered(rgb)
    if "bilevel" not in clean_kwargs:
        clean_kwargs["bilevel"] = is_bilevel(rgb)
    if "grey" not in clean_kwargs:
        clean_kwargs["grey"] = is_grey(rgb)
    for y0 in tile_starts(n_rows, height, overlap):
        y1 = min(y0 + height, n_rows)
        a = max(0, y0 - margin)
        b = min(n_rows, y1 + margin)
        cleaned = clean(rgb[a:b], **clean_kwargs)
        yield y0, cleaned[y0 - a:y1 - a]


def clean_rows(path, y0, y1, margin=None):
    """Load and clean rows y0..y1 of a scan, with the tile margin around them,
    so the result is what tiles() would give for those rows."""
    margin = (TILE_MARGIN if TILE_MARGIN is not None else needed_margin()) if margin is None else margin
    with Image.open(path) as im:
        h = im.height
    a, b = max(0, y0 - margin), min(h, y1 + margin)
    raw = load_rgb(path, rows=(a, b))
    return raw[y0 - a:y1 - a], clean(raw)[y0 - a:y1 - a]


# ---------------------------------------------------------------------------
# Test: many kinds of scan, before | after (| diff), all in one image
# ---------------------------------------------------------------------------
def _label_bar(text, width, height=36):
    bar = np.full((height, width, 3), 255, np.uint8)
    cv2.putText(bar, text, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
    return bar


def _pad_to(img, h, w):
    return np.pad(img, ((0, h - img.shape[0]), (0, w - img.shape[1]), (0, 0)), constant_values=255)


def diff_image(before, after, gain=None):
    """White where nothing changed, darker where the cleaned pixel moved more."""
    gain = DIFF_GAIN if gain is None else gain
    d = np.abs(after.astype(np.int16) - before.astype(np.int16)).max(axis=2)
    d = np.clip(d * gain, 0, 255).astype(np.uint8)
    return np.repeat((255 - d)[..., None], 3, axis=2)


def compare_grid(rows, out_path, gap=16):
    """rows: list of (title, [(column label, image), ...]). One row per scan,
    columns side by side at 1:1 pixels; written as a single PNG."""
    n_cols = max(len(cols) for _, cols in rows)
    col_w = [max(cols[i][1].shape[1] for _, cols in rows if i < len(cols)) for i in range(n_cols)]
    total_w = sum(col_w) + gap * (n_cols - 1)
    blocks = []
    for title, cols in rows:
        h = max(img.shape[0] for _, img in cols) + 36
        panels = []
        for i, (lab, img) in enumerate(cols):
            panel = np.vstack([_label_bar(lab, img.shape[1]), img])
            panels.append(_pad_to(panel, h, col_w[i]))
            if i < n_cols - 1:
                panels.append(np.full((h, gap, 3), 200, np.uint8))
        title_bar = _label_bar(title, total_w, 44)
        title_bar[:4] = 0                             # black rule above each title, so it sits with its scan
        blocks += [title_bar, _pad_to(np.hstack(panels), h, total_w)]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    Image.fromarray(np.vstack(blocks)).save(out_path)
    print("saved", out_path)


def run_comparison(scans=None, out_path=None, crop_h=None, crop_at=None, show_diff=None):
    scans = TEST_SCANS if scans is None else scans
    out_path = OUT_PATH if out_path is None else out_path
    crop_h = CROP_H if crop_h is None else crop_h
    crop_at = CROP_AT if crop_at is None else crop_at
    show_diff = SHOW_DIFF if show_diff is None else show_diff
    if crop_h <= 0:
        raise ValueError("CROP_H must be > 0")
    after_label = "cleaned: " + (" + ".join(steps_on()) or "nothing switched on")
    rows = []
    for entry in scans:
        title, folder, scan_id = entry[:3]
        at = entry[3] if len(entry) > 3 else crop_at
        path = os.path.join(DATA_DIR, folder, scan_id + ".tif")
        with Image.open(path) as im:
            mode, (w, h) = im.mode, im.size
        y0 = int(round(min(max(at, 0.0), 1.0) * max(h - crop_h, 0)))
        y1 = min(h, y0 + crop_h)
        before, after = clean_rows(path, y0, y1)     # cleaned with margin, as in tiles()
        cols = [("raw", before), (after_label, after)]
        if show_diff:
            cols.append((f"changed (x{DIFF_GAIN})", diff_image(before, after)))
        aged = "  AGED" if DO_AGED and is_aged(before) else ""
        rows.append((f"{title}  |  {scan_id}  mode {mode}  {w}x{h}  rows {y0}-{y1}{aged}", cols))
        print(f"  {scan_id}: mode {mode}, rows {y0}-{y1}, "
              f"{np.mean(np.any(after != before, axis=2)):.1%} of pixels changed")
    compare_grid(rows, out_path)


# Test-set scans with unusual paper or backgrounds: python pipeline/preprocessing.py aged
AGED_SCANS = [
    ("brown paper",             "test_images_01", "006edb3a"),
    ("brown paper 2",           "test_images_01", "3553ce3c"),
    ("pink aged paper",         "test_images_02", "bb10c5b1"),
    ("cream paper (palette)",   "test_images_01", "3dd625d6"),
    ("yellowed patches (pal.)", "test_images_02", "8f875fcf"),
    ("yellow fill track",       "test_images_02", "9d1ed28e"),
    ("grey panel track",        "test_images_02", "989d9497"),
    ("light blue panel",        "test_images_02", "d364f4ba"),
]
AGED_OUT_PATH = os.path.join(os.path.dirname(OUT_PATH), "compare_aged.png")


def random_test_scans(seed=0, per_mode=2):
    """per_mode random test scans of each scan mode (1, L, P, RGB, RGBA), not already listed."""
    listed = {e[2] for e in TEST_SCANS + AGED_SCANS}
    by_mode = {}
    for folder in ("test_images_01", "test_images_02"):
        for f in sorted(os.listdir(os.path.join(DATA_DIR, folder))):
            if f.endswith(".tif") and f[:-4] not in listed:
                with Image.open(os.path.join(DATA_DIR, folder, f)) as im:
                    by_mode.setdefault(im.mode, []).append((folder, f[:-4]))
    rng = np.random.default_rng(seed)
    picks = []
    for mode in sorted(by_mode):
        items = by_mode[mode]
        for i in rng.choice(len(items), min(per_mode, len(items)), replace=False):
            picks.append((f"test {mode} (seed {seed})",) + items[i])
    return picks


TEST_OUT_PATH = os.path.join(os.path.dirname(OUT_PATH), "compare_test.png")


if __name__ == "__main__":
    if sys.argv[1:] == ["aged"]:
        run_comparison(AGED_SCANS, out_path=AGED_OUT_PATH, crop_h=500)
    elif sys.argv[1:2] == ["test"]:                  # python pipeline/preprocessing.py test [seed]
        seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        run_comparison(random_test_scans(seed), out_path=TEST_OUT_PATH, crop_h=500)
    else:
        run_comparison()
