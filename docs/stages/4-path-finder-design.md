# Stage 4 design: a path finder aimed at merged curves

[← Stage 4](4-path-finder.md) · [Architecture](../ARCHITECTURE.md)

The method (states, costs, the two-pass trick) is in [4-path-finder.md](4-path-finder.md)
and is not repeated here. This page says **what we build first, what we measure it against, and when a step counts as
done**.

## Why: the breaks are fixed, the merges are not

Stage 3 is frozen at `r18_v2`. Its maps through the current decoder (`postprocess.py` with `JOIN_PX` 10 and
`MIN_TRACK_PER_ROW` 0.25) score **0.6079** on 84 b12 wells (0.606 on the 60 val wells, 0.612 on the 24
bilevel/palette wells). `scripts/diagnose.py` on that result (`outputs/analysis/r18v2_fixed_*`):

| Labelled curves, per window | Share |
|---|---|
| Paired | 48.5 % |
| **Merged** with another curve | **37.3 %** |
| Impure (runs along other ink) | 8.6 % |
| Undetected | 4.9 % |
| Fragmented | 0.6 % |

Stage 4 was planned when fragmented curves were the main loss. The 10 px join has fixed them. A path finder on the
curve mask $p$ alone would trace a bundle of two curves once (or twice, as a duplicate), so it would tie the baseline,
not beat it. **The gain has to come from keeping each path on one curve through a bundle**: the ink colour, the style
maps, overlapping candidates, then the direction field.

## Goals, non-goals, anti-goals

* **Goal:** beat the baseline above on the same `r18_v2` maps, with the merged count falling from 1.68 per window.
* **Non-goals:** no training and no change to stage 3; no stage 5 (selection stays the `MIN_TRACK` rule, so the score
  change comes from the decoder alone); no test-set predictions until it beats the baseline locally.
* **Anti-goals:** a gain on the 60 val wells that loses on the 24 bilevel/palette wells (38 % of test); a lower merged
  count bought with more duplicate (`on_label`) or junk curves.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | The stage 4 to-do in order: $p$ only, then add style, colour, direction | Clean, but the first versions only tie the baseline; the gain comes late |
| B | Keep `postprocess.py`; run a small path finder only where one output curve covers a bundle | Fastest gain, but a patch on the decoder we mean to replace |
| **C** | **Full path finder; core on $p$ as a sanity check, then straight to colour, style and overlapping candidates** | **Chosen:** the planned stage, aimed where 37 % of curves are lost |

## Baseline and how we compare

* **Reference:** `outputs/unet3_r18_v2_fixed/` (0.6079). Every stage 4 version is decoded from the same maps
  (`outputs/probs_unet3_r18_v2/`, `outputs/unet/r18_v2/maps/`) and written as `submission_val.csv`, so `validate`,
  `diagnose.py` and the viewer work unchanged.
* **Report:** score on both sets; the mean per-well difference with its standard error and wells better / worse; the
  diagnose counts merged, impure, `on_label` and `other` per window.
* **Ceiling:** the current decoder on the true masks **redrawn from the polylines** (the given 3 px masks hide
  overlapped curves), with the fixes on. The old 0.637 had no fixes, so we measure it again.
  **Measured: 0.678 on the 60 val wells, 0.736 on the 24 bilevel/palette wells**, with only 4 curves per
  well: on perfect masks the current decoder still merges bundles. `r18_v2` is already at 0.606 / 0.612 of that.

## Milestones

Each ends with a number. Stop and rethink if a milestone misses its bar.

**Outcome: all milestones met except 4, which was measured and rejected.** On the 84 b12 validation
wells with `r18_v2` maps, against the old decoder's 0.606 (60 val) / 0.612 (24 bilevel-palette) on the same maps:

| Milestone | Result | 60 val | 24 bilevel-palette |
|---|---|---|---|
| 3. Candidates on $p$ | within 0.01 of the baseline: met | 0.640 | 0.723 |
| + spike detours (not in the plan; see below) | $+0.088 \pm 0.016$ / $+0.122 \pm 0.029$ | 0.694 | 0.733 |
| 4. Colour and style | **missed its bar; not adopted** | — | — |
| 5. Direction ($\alpha = 0.4$) | $+0.009 \pm 0.003$ / $+0.016 \pm 0.006$: met | **0.703** | **0.749** |

The path finder also clears the old decoder's ceiling on true masks redrawn from the polylines (0.678 / 0.736) on
both sets, which milestone 1 set as the thing to beat.

**Milestone 4 was the plan's centrepiece and it did not pay.** The colour term misses the two-standard-error bar: a
global $\gamma_c = 0.01$ costs $-0.066 \pm 0.036$ on the bilevel/palette wells, and gating it to RGB and RGBA leaves
$+0.015 \pm 0.014$ on all 84 — real but 1.1 SE. The style term was not swept at all: `r18_v2`'s style head scores
F1 0.14 on dashed and 0.38 on dotted, so it cannot separate what the term exists to separate. Both are written up in
[4-path-finder.md](4-path-finder.md#results-the-colour-term).

**What the plan did not anticipate, and what actually won: spike detours.** One $x$ per row cannot represent a curve
that shoots sideways and returns within a row or two, which is how RGBA scans are drawn; re-attaching each row's
sideways ink run as a there-and-back detour was worth $+0.088$ on the 60 val wells — six times the direction term and
the largest single gain on the branch. The design's assumption that merged curves were the whole problem was wrong:
the one-column-per-row representation was losing as much again, and no cost term could have recovered it.

1. **Measurements (no decoder yet).**
   * Gap statistics from the `null`s in the labels: gaps per labelled row, gap lengths, sideways shift across a gap.
     They give $g_{\text{enter}}$, $g_{\text{stay}}$, $G_{\text{null}}$, $G_{\max}$.
   * The ceiling above.
2. **Core kernel on $p$.** `src/rogii/decode/viterbi.py`: Numba, on and hidden states, two-pass capped sideways cost,
   traceback, gaps → `null`. Unit tests on made-up maps: a spike, a gap, two crossing lines (the path must keep its
   line through the crossing when the lines differ in colour). *Done when:* the tests pass and one well of 52,000 rows
   decodes one candidate in under a second.
3. **Candidates on $p$.** `starts.py` and `candidates.py`, `scripts/decode_sweep.py` (like `pp_sweep.py`).
   *Done when:* within 0.01 of the baseline on both sets. This is a sanity check, not the goal.
4. **Colour and style.** The pixel cost gains the style term $\gamma_s \lVert s_y(x) - s^\star \rVert_1$ and the colour
   term $\gamma_c\, d(I_y(x), c^\star)$ ($\gamma_c = 0$ on bilevel). *Done when:* above the baseline on both sets by
   more than two standard errors of the per-well difference, with merged per window down and `on_label` not up.
5. **Direction and track borders.** $\alpha > 0$ in the sideways cost; border cost $b$ from the stage 2 track files.
   Each measured on its own.
6. **Later, if the numbers ask:** per-curve volatility and instance embeddings, as in
   [4-path-finder.md](4-path-finder.md).

## Decisions made here (open to change)

* **Start points are split by colour and style.** A blob in a bundle holds two curves, and its median style or colour
  matches neither. So each start blob ($p \ge 0.15$, at least 50 px, per track) is split into groups by ink colour
  cluster and by dominant style. Each group of at least 50 px is one start, with that group's $s^\star$ and $c^\star$.
* **Duplicates** are merged only when $F \ge 0.9$ at 4 px **and** the colour and style match; the cheaper one is kept.
* **Selection** is the current rule (`MIN_TRACK`, `MIN_TRACK_PER_ROW`, at most 300 curves), unchanged until stage 5.
* **Maps are read one well at a time,** with memory mapping where possible: the style map of a tall well is over 200 MB.
* **Code layout** as proposed in [4-path-finder.md](4-path-finder.md): `src/rogii/decode/` and
  `scripts/decode_sweep.py`; Numba added to `requirements.txt`.

## Left to the builder

* Starting parameter values: the table in [4-path-finder.md](4-path-finder.md), then the gap costs from milestone 1.
* The colour distance $d$ and how colours are clustered within a blob.
* How many candidates per well are traced, and in what order.
