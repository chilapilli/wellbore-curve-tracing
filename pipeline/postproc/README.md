# Track 2A: metric-aware post-processing

Rules applied to stage 4's output (the decoder's curves), measured on the 84 b12 wells with `r18_v2` maps, paired by
well against the stage-4 reference `outputs/analysis/s4_repro_84` (all 84 0.7163, val60 0.7032, BP24 0.7491).

| File | What |
|---|---|
| `common.py` | wells, labels, reference; `WellScorer` (exact `tools/metric.py` numbers, F rows cached per curve); paired stats |
| `oracle.py` | counterfactual rescoring by error class → `outputs/analysis/oracle/counterfactual.{md,csv}` |
| `rules.py` | the rules, on submission curves only (no maps, no images) |
| `sweep.py` | scores every config of a group → `outputs/analysis/postproc/<group>_{per_well,summary}.csv` |
| `nested.py` | leave-one-well-out choice among a sweep's configs (honest number for a tuned parameter) |

```bash
.venv/bin/python -m pipeline.postproc.oracle
.venv/bin/python -m pipeline.postproc.sweep dedupe trim join select bridge     # 2 processes
.venv/bin/python -m pipeline.postproc.nested select --prefix select_thr
```

## What `tools/metric.py` does

* **Curves and nulls.** A `null` inside a curve splits it into parts. Parts are resampled separately (every
  $1$ px of arc length) and the gap between them is never drawn, but **all parts stay one curve**: one row and one
  column of the matching. So two pieces of one labelled curve written as one curve with a `null` between are matched
  as one prediction (recall adds up); written as two curves, one pairs and the other is spurious.
* **Windows.** The depth axis is cut into windows of $1{,}600$ rows aligned to multiples of $1{,}600$ (from
  $\lfloor y_{\min}^{\text{zone}} / 1600 \rfloor \cdot 1600$). Each window is matched on its own; a well scores the
  plain mean over the windows that hold at least one labelled curve (`weighted=False`). Windows without labels do
  not count, so predictions there are free.
* **Zone.** Rectangles $[x_0, y_0, x_1, y_1]$: grid columns in which an annotator traced at least one curve,
  within the labelled depth range. Labels and predictions are clipped to the zone (intersected with the window).
  Anything outside is ignored, spurious or not.
* **50 px minimum.** After clipping, every contiguous run of resampled points of one part that is inside the zone
  shorter than $50$ points (about $50$ px of arc length, not rows) is dropped; then a curve with under $50$ points
  left in the window is dropped altogether. This applies to labels too: a labelled curve with under $50$ px in a
  window is not in that window.
* **F of a pair.** Precision = share of the prediction's points within $\tau = 4$ px of the label's points; recall
  the other way round; $F = \frac{2PR}{P + R}$. $F$ of a pair depends on that pair alone.
* **Matching.** One-to-one, Hungarian (`linear_sum_assignment`) maximising $\sum F$, with $F < 0.5$ set to $0$; a
  pair counts only if $F \ge 0.5$.
* **Window score.**

```math
S = \frac{\sum F}{\text{pairs} + \tfrac12 \text{missed} + \tfrac12 \text{spurious}} = \frac{2 \sum F}{n_G + n_P}
```

  because $\text{pairs} + \tfrac12(n_G - \text{pairs}) + \tfrac12(n_P - \text{pairs}) = \tfrac12 (n_G + n_P)$. Every
  predicted curve present in a window adds $\tfrac12$ to the denominator whatever happens to it; it pays only if it
  pairs. Adding a curve that pairs with probability $q$ at $F$ raises the expected score iff $q F > S / 2$: with
  $S \approx 0.72$ and $F \approx 0.95$, iff $q \gtrsim 0.38$.
* **Limits.** 300 curves a well, 5,000,000 points a well, 2,000,000 px of travel per part: one violation rejects the
  submission.

Consequences for post-processing:

1. Dropping parts under 50 px changes nothing (the metric drops them itself); in the reference they are 0.004 % of
   the drawn length anyway.
2. Joining two curves only matters in windows that hold both. A join needs no line: a `null` is enough.
3. Whole-curve keep/drop is a per-curve decision for a per-window score: a curve paired in one window and spurious
   in another cannot be fixed by keeping or dropping it, only by cutting it.

## Counterfactual: where the points are

Full table: `outputs/analysis/oracle/counterfactual.md` (median pair $F = 0.965$). Gain on all 84 if every curve
of one class were fixed, per window:

| Class fixed | per window | $\Delta$ all 84 | $\Delta$ val60 | $\Delta$ BP24 |
|---|---|---|---|---|
| merged label → paired | 1.015 | $+0.087$ | $+0.093$ | $+0.073$ |
| weak pairs → $F = 1$ | | $+0.066$ | $+0.066$ | $+0.067$ |
| impure label → paired | 0.257 | $+0.032$ | $+0.038$ | $+0.018$ |
| spurious on-label curve removed | 0.418 | $+0.031$ | $+0.038$ | $+0.015$ |
| undetected label → paired | 0.202 | $+0.030$ | $+0.027$ | $+0.038$ |
| spurious off-label ("other") removed | 0.261 | $+0.017$ | $+0.016$ | $+0.018$ |
| fragmented label → paired | 0.017 | $+0.002$ | $+0.002$ | $+0.003$ |
| spurious flat / vertical removed | 0.025 | $+0.002$ | | |
| all spurious removed | 0.704 | $+0.053$ | $+0.059$ | $+0.038$ |
| everything | | $+0.211$ | $+0.224$ | $+0.178$ |

The points are in **merged** labels (two labels, one path) and in path quality, not in fragments or duplicates:

* Stage 4's curves never double each other: over 628 pairs of curves sharing $\ge 100$ rows (30 wells), the most rows
  within 4 px of each other was 8. Duplicate suppression and local trimming therefore change nothing.
* Fragments are 0.017 labels a window: joining is worth at most $+0.002$.
* Writing a curve twice (for merged labels) gains at most $+0.014$ with an oracle choosing the curve and loses
  $0.026$ a well for each wrong copy; no pool feature picks the right ones (best AUC 0.79). See counterfactual.md.
* The on-label spurious curves (0.42 a window) cannot be duplicates of another prediction (no two overlap). They lie
  mostly on labelled ink but pair with nothing: most likely paths that switch between overlapping labels (not
  checked curve by curve). Removing them needs a per-window or per-stretch decision, not a whole-curve rule.

## Results

Paired by well against the reference; $\pm$ one SE; better/worse wells on all 84. Test mix: $0.62$ RGB (+RGBA),
$0.19$ bilevel, $0.18$ palette. Gate: mean $> 2$ SE and better > worse on all 84, not clearly worse on BP24.
