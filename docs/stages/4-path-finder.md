# Stage 4: path finder (Viterbi)

[← Architecture](../ARCHITECTURE.md) · [All stages](README.md)

## Run it

**Status: done; used for the final submission.** It replaces the baseline's skeleton and linking. On the 84 b12 validation wells with
`r18_v2` maps it scores **0.703** on the 60 val wells and **0.749** on the 24 bilevel/palette wells, against the old
decoder's 0.606 / 0.612 on the same maps -- and above that decoder's ceiling on true masks redrawn from the polylines
(0.678 / 0.736). Cost: about 108 s a well on 8 CPUs.

```bash
# score a setting on the 60 val wells (default) or any id list
.venv/bin/python scripts/decode_sweep.py NAME --ids ids.txt --procs 3
# override any Params / Terms field or candidates.py constant
.venv/bin/python scripts/decode_sweep.py NAME --set alpha=0.4 MIN_TRACK=2400
```

It writes `outputs/analysis/<NAME>/submission_val.csv` and `per_well.csv` (the same shape as `scripts/pp_sweep.py`, so
`compare_runs.py`, `diagnose.py` and the viewer all read them) and appends a line to `outputs/analysis/results.txt`.
Each well is cached under `<NAME>/wells/`, so an interrupted run resumes -- **delete that directory whenever decoder
code changes**, or stale results are reused.

**Requirements.** See [Setup for every stage](README.md#setup-for-every-stage) for Python and the data folder. Also
Numba. CPU only.

**Data.** Probability maps from stage 3 (`outputs/probs_unet3_r18_v2/`, key `p`) and its direction and style maps
(`outputs/unet/r18_v2/maps/`, keys `dir`, `style`); track files from [stage 2](2-tracks.md);
`train_curves_b12.csv` for the ceiling test on true masks.

**What is on, and what is not.** `alpha_ink` 0.9 (sideways moves cheap across any ink) and `alpha` 0.4 (the direction
term) are defaults; spike detours are always on. The **colour** term (`gamma_c`) and the **style** term (`gamma_s`)
are **off**: see the two results sections below for colour, measured and rejected, and
[Next steps](#next-steps) for why style was not tried.

## How it works

**Purpose.** Turn the per-pixel evidence into whole curves, tracing each curve from top to bottom without breaking it
at weak spots or jumping to a neighbouring curve.

**Plain-language idea.** Walk down the scan one row at a time, keeping a finger on the curve. At each row you choose
where the finger goes:

* landing on a pixel the network doubts costs something;
* moving far sideways costs something;
* lifting the finger for a while (a gap) costs a fixed price per row.

*Viterbi* (dynamic programming) finds the **cheapest whole walk at once**, instead of deciding row by row. So one weak
row does not break the curve, and one bright neighbour does not pull it away. This works because labelled curves never
go upwards: a curve has at most one x per row.

**Inputs → outputs.**

* Maps from stage 3:
  * $p$: (H, W) uint8;
  * direction: (H, W, 2) int8;
  * styles: (H, W, 3) uint8.
* Optional inputs: the scan (H, W, 3) for ink colour, and the stage 2 track borders.
* → **candidate polylines**: for each well, a list of curves, each a list of `[x, y]` int points with `null` at gaps,
  plus the path's cost and its start.

**Method.**

1. **Start points.** Inside each track, find blobs of the mask ($p \ge 0.15$, connected pixels, at least 50 px). Each
   blob's top pixel is a start. The candidate's *reference style* $s^\star$ and *reference colour* $c^\star$ are the
   median over the blob.
2. **States per row.** Two kinds of state for every column $x$:
   * **on the curve at $x$**;
   * **hidden near $x$**: a gap, which keeps its column and drifts at most 1 px per row. Labels resume a median 1 px
     sideways after a gap (95th percentile: 16 px).
3. **Costs.** For pixel $x$ in row $y$:

```math
u_y(x) = -\log \max\big(p_y(x), \varepsilon\big) + \gamma_s \lVert s_y(x) - s^\star \rVert_1 + \gamma_c\, d\big(I_y(x), c^\star\big)
```

   * the first term is low where the network sees curve ink;
   * the second is low where the style matches the candidate's;
   * the third is low where the ink colour matches. Set $\gamma_c = 0$ on bilevel scans.

   Moving sideways from $x'$ to $x$ costs $\lambda$ per column crossed, up to a cap $c$. Each column $k$ crossed is
   cheaper where the line runs sideways there:

```math
J_y(x', x) = \min\Big(\sum_{k \text{ from } x' \text{ to } x} \lambda\,\big(1 - \alpha\, h_y(k)\big),\ \lambda c\Big),
\qquad h_y(k) = p_y(k)\,\frac{1 - \cos 2\theta_y(k)}{2}
```

   $h$ is 1 on ink that runs horizontally and 0 on vertical ink or paper. So a spike, a horizontal run of ink, is cheap
   to follow, while a sideways hop across paper to another curve is not. Crossing a track border adds a cost $b$.
4. **Recurrence** (one row at a time). $C^{\text{on}}_y(x)$ is the cheapest walk that ends on the curve at $x$ in row
   $y$; $C^{\text{hid}}_y(x)$ the cheapest that ends hidden there:

```math
C^{\text{on}}_y(x) = u_y(x) + \min\Big(\min_{x'} \big[C^{\text{on}}_{y-1}(x') + J_y(x', x)\big],\ C^{\text{hid}}_{y-1}(x) + g_{\text{leave}}\Big)
```

```math
C^{\text{hid}}_y(x) = g_{\text{stay}} + \min\Big(\min_{\lvert x - x' \rvert \le 1} C^{\text{hid}}_{y-1}(x'),\ C^{\text{on}}_{y-1}(x) + g_{\text{enter}}\Big)
```

   Store the best predecessor of every state, and trace back from the cheapest state at the end.
5. **Speed: the two-pass trick.** Trying every $x'$ for every $x$ costs $W^2$ per row. Because the jump cost adds up
   column by column, two sweeps give the same answer in $O(W)$: one left to right, $f(x) = \min\big(C(x), f(x-1) +
   w(x)\big)$, then one right to left. Then take the minimum with $\min_{x'} C(x') + \lambda c$ for the cap. This is
   the distance-transform method of Felzenszwalb and Huttenlocher. Write it in NumPy + Numba, limited to the track's
   columns. One candidate over 52,000 rows × 500 columns is 26 M updates, well under a second.
6. **Ending.** Stop when the walk has been hidden for more than $G_{\max}$ rows, or at the bottom of the scan. Cut off
   the trailing hidden rows.
7. **Gaps → `null`.** Hidden runs of at least $G_{\text{null}}$ rows become `null`. Shorter ones are bridged with a
   straight line, because the metric drops visible stretches under 50 px. Joining pieces ≤ 10 px apart alone was worth
   +0.090.
8. **Many candidates, overlaps allowed.** Trace from every start. Merge two candidates only if they are near-duplicates
   (F ≥ 0.9 with each other at 4 px) **and** have the same style; keep the cheaper one. Two curves on the same pixels
   with different styles are both kept, because bundles are the common hard case. Stage 5 makes the final choice.
9. **Gap costs from the data.** Read them as probabilities.
   * $g_{\text{enter}} = -\log r$, where $r$ is gaps per labelled row.
   * $g_{\text{stay}} = -\log\big(1 - 1/\bar L\big) + e_{\text{hid}}$, where $\bar L$ is the mean gap length (median 55
     rows; 95th percentile 336) and $e_{\text{hid}}$ is the price of one row without ink evidence.

**Key parameters** (starting guesses; tune on validation).

| Parameter | Start | Meaning |
|---|---|---|
| $\lambda$ | 0.5 per column | Sideways cost |
| $c$ (cap) | 40 px | Longest jump that costs more for being longer |
| $\alpha$ | 0.8 (0 until stage 3b exists) | How much cheaper sideways moves are on sideways ink |
| $\varepsilon$ | $10^{-3}$ | Floor on $p$, so $-\log p \le 6.9$ |
| $\gamma_s$, $\gamma_c$ | 1.0, 0.01 per colour unit ($\gamma_s$ needs the style maps, now in `outputs/unet/r18_v2/maps/`; $\gamma_c$ reads the scan, so it needs no stage 3 output; $\gamma_c = 0$ on bilevel) | Style and colour consistency |
| $b$ | 5 (or a wall) | Track-border crossing |
| $g_{\text{enter}}$, $g_{\text{stay}}$, $g_{\text{leave}}$ | from the label statistics | Gap costs |
| $G_{\text{null}}$, $G_{\max}$ | 20 rows, 400 rows | Shortest gap written as `null`; longest gap before the curve ends |
| Start blob size, duplicate F | 50 px, 0.9 | |

**How we test it.**

1. **On the true masks first** (the ceiling). Set $p$ to the redrawn label mask and compute the direction from the
   polylines. The baseline decoder scores 0.637 on these (0.717 on the bilevel/palette set); stage 4 must beat that.
2. **On the cached baseline maps** (`outputs/probs_baseline_b01_132w`, with $\alpha = \gamma_s = \gamma_c = 0$). It must
   beat 0.408, and then 0.561 (`MIN_TRACK` 2,400 + 10 px join).
3. `scripts/diagnose.py`: "fragmented" labelled curves and "extra piece on a label" predictions should fall.
4. The viewer (`python -m viewer add …`): look at the worst windows.

**Status: built.** Modules: `src/rogii/decode/viterbi.py` (Numba kernel and traceback),
`src/rogii/decode/starts.py`, `src/rogii/decode/candidates.py`, `src/rogii/decode/gaps.py`, and
`scripts/decode_sweep.py` (like `pp_sweep.py`, for tuning). Numba is required.

**Done.**

- [x] Measure the gap statistics from the `null`s in b01–b11: gaps per row, the distribution of gap lengths, and the
      sideways shift.
- [x] Viterbi kernel with on and hidden states and the two-pass jump cost; unit test it on synthetic curves (a spike,
      a gap, two crossing lines).
- [x] Start points and candidate merging.
- [x] Ceiling test on true masks; then on the cached baseline maps.
- [x] Tune $\lambda$, $c$, the gap costs and $G_{\text{null}}$ on the folds; confirm on b12.
- [x] Add the direction, style and colour terms once stage 3 gives those outputs. **Direction adopted** ($\alpha = 0.4$,
      $+0.011$); **colour measured and rejected**; **style not swept** (its head cannot separate dashed or dotted).
      See the two results sections below and [Next steps](#next-steps).
- [ ] **Not built, and `Terms.border` is a no-op placeholder** — do not sweep it expecting an effect. Traces are
      already confined to the start's track ± `TRACK_PAD` (20 px), which is why the cost was never needed. To build
      it: a cost from `outputs/tracks/` (stage 2), strong at track ends (spikes may overshoot), soft at
      `tracks.strong` dividers.

**To try, in rough order after the colour and direction sweeps** (see [Next steps](#next-steps) first: `SIDE_FLOOR` and
a brightness-invariant colour distance rank above both of these):

- [ ] **Per-curve volatility (Kalman-style sideways cost).** Treat each curve as a random walk in $x$ down the rows,
      with its own volatility $\sigma$: the sideways cost becomes $-\log$ of the step's probability, so jagged curves
      may jump far and smooth curves may not. Estimate $\sigma$ as the path is traced (recent sideways steps and the
      direction map), or per candidate from its start blob; use heavy-tailed steps (Laplace or Student-$t$), since
      logs spike. A Kalman filter on $(x, \dot x)$ is the same idea with a velocity term, and keeps a path straight
      through a crossing. Why: jaggedness ranges from under 0.25 to over 4 px per row ([stage 3, jagged
      curves](3-unet.md#jagged-curves-r18_mix)); one fixed $\lambda$ either stops spikes or lets smooth curves jump
      onto a neighbour. Judge it by `scripts/diagnose.py`: merged and impure per window, and $F$ of curves with
      $J > 2$.
- [ ] **Instance embedding from stage 3.** A per-pixel vector that is close for pixels of one curve and far for
      different curves (discriminative loss, De Brabandere et al., 2017), as one more cost term: low where the
      pixel's vector matches the candidate's. Try it only if the first stage 4's remaining errors are mostly swaps
      between curves of the same colour and style (count them first). Why: merged curves are the biggest loss (1.71
      per window for `r18_mix`; 61 % of them within 4 px of another curve,
      [stage 3](3-unet.md#where-r18_mix-loses-curves)). Limit: where two curves share the same pixels no single vector
      fits both, so it helps only where they separate.

### Close-up: one step of the path finder

How the path finder steps from one row to the next. Each row has two kinds of state per column $x$: **on the curve
at $x$**, or **hidden near $x$** (a gap: the line is missing but will resume close by). The boxes under
"Where the costs come from" show what each cost is made of.

```mermaid
%%{init: {"themeVariables": {"fontSize": "20px"}, "flowchart": {"nodeSpacing": 50, "rankSpacing": 70, "padding": 20, "wrappingWidth": 320}}}%%
flowchart TD
    START["Start points:<br/>top of each mask blob, per track<br/>(start row, column, the candidate's style and colour)"]

    subgraph ROWA["Row y − 1"]
        ONA["On the curve at x′"]
        HIDA["Hidden near x′<br/>(gap state, sticky)"]
    end

    subgraph ROWB["Row y"]
        ONB["On the curve at x"]
        HIDB["Hidden near x"]
    end

    subgraph COSTS["Where the costs come from"]
        P["Curve mask p (stage 3a)<br/>→ pixel cost −log p"]
        STY["Style maps (stage 3c)<br/>→ cost if the style differs from the candidate's"]
        COL["Ink colour in the scan (off on bilevel)<br/>→ cost if the colour differs from the candidate's"]
        DIR["Direction field (stage 3b)<br/>→ sideways moves cheaper where the line runs sideways"]
        TRK["Track borders (stage 2)<br/>→ crossing cost, or a wall"]
        NUL["Nulls in the training labels<br/>→ gap costs: enter, stay, leave"]
    end

    P ~~~ STY ~~~ COL ~~~ DIR ~~~ TRK ~~~ NUL

    START --> ONA
    ONA -->|"jump: λ × min(sideways px, cap)"| ONB
    ONA -->|"enter a gap"| HIDB
    HIDA -->|"stay hidden, drift ≤ 1 px"| HIDB
    HIDA -->|"leave the gap"| ONB

    P --> ONB
    STY --> ONB
    COL --> ONB
    DIR --> ONB
    TRK --> ONB
    NUL --> HIDB

    ROWB -->|"keep the best predecessor of every state; repeat to the bottom"| BACK["Trace back from the cheapest end:<br/>one x per row"]
    BACK -->|"long hidden runs become null"| CAND["Candidate polyline"]

    classDef cost fill:#fff7ed,stroke:#9a3412,color:#000
    class P,STY,COL,DIR,TRK,NUL cost
```

## Results: the colour term

`Terms.gamma_c` adds, per pixel, $\gamma_c$ times the distance of the scan's RGB from the start blob's median ink
colour, and also splits the candidate dedup/coverage key by colour group (`candidates.py:177`), so two
differently-coloured curves of one bundle both survive instead of one suppressing the other. Measured on the 30-well
dev sample (`dev30`, 3 bilevel + 27 colour wells), against spike detours with $\gamma_c = 0$:

| $\gamma_c$ | dev30 | change | missed/window | spurious/window | curves/well |
|---|---|---|---|---|---|
| 0 | 0.6922 | — | 1.54 | 0.68 | 8 |
| 0.005 | 0.6609 | $-0.031 \pm 0.035$ | 0.99 | 2.23 | 16 |
| **0.01** | **0.7144** | $+0.022 \pm 0.033$ | 1.33 | 0.79 | 10 |
| 0.02 | 0.6699 | $-0.022 \pm 0.037$ | 1.59 | 0.39 | 9 |

The term trades missed against spurious monotonically: the key split lets more candidates through, and the cost is
what suppresses the wrong-colour ones. Too weak and the split spawns junk the cost cannot cull; too strong and traces
will not follow their own curve. $\gamma_c = 0.01$ is where the two cross.

**On all 84 wells, a global $\gamma_c = 0.01$ is rejected**: val60 $0.694 \to 0.708$ ($+0.014 \pm 0.021$, 36/19), but
bilevel/palette 24 $0.733 \to 0.668$ ($-0.066 \pm 0.036$, 2/10). By mode: RGB $+0.022$ (46 wells), RGBA $+0.038$ (7),
**palette $-0.131$ (12)**, bilevel 0 (the term is off there by design). The dev sample held only 5 palette wells, one
of which (`ff8cf893`, our worst well at 0.243) was the set's biggest winner at $+0.39$; that masked a loss that is
consistent across all 12.

**Gated to RGB and RGBA it is positive but unproven.** The term is already mode-gated in `unary_for`, so palette and
bilevel wells decode bit-identically to the baseline and the gated score is exact, not an estimate: val60
$0.694 \to 0.716$ ($+0.021 \pm 0.019$, 36/17), bilevel/palette unchanged, all 84 $0.705 \to 0.721$
($+0.015 \pm 0.014$). That is 1.1 SE on val60 and nothing on bilevel/palette, so it fails the gain gate (≥ 0.01 and
≥ 2 SE on both sets) and **is not adopted**. `Terms.gamma_c` stays at 0.

**Why it underperforms, and what to try next.** The wells it breaks all fail the same way — curves vanish rather than
multiply, so the trace is dying mid-curve and being culled by `MIN_TRACK`:

| well | baseline | $\gamma_c = 0.01$ | curves emitted |
|---|---|---|---|
| `faebf28d` | 0.471 | **0.000** | 8 → 3 |
| `f5f09b2c` | 0.951 | 0.648 | 6 → **1** |
| `fce59a97` | 0.878 | 0.441 | 7 → 8 |
| `f33e487b` | 0.999 | 0.745 | 5 → 4 |

The cost is a Euclidean RGB distance,
$\lVert \mathbf{c} - \mathbf{c}^{*} \rVert_2$, which **conflates brightness with hue**. A curve's own anti-aliased
edge pixels, and any stretch printed lighter or crossing other ink, sit far from the median in RGB while being the
same ink, so the term penalises a curve for being itself. This is also why no single $\gamma_c$ works well: most of
the term's budget goes on brightness noise rather than on separating hues. It is the same failure that sank
hue-splitting before skeletonising in the baseline analysis, in a softer form.

Next thing to try: a **brightness-invariant** colour distance (compare hue and chroma, or normalise intensity out
before differencing), then re-sweep. It should remove the curve-killing mode, which would raise the mean and cut the
per-well variance now keeping the result under 2 SE; palette may come back into range too, since its quantisation
shifts brightness more than hue. Runs are in `outputs/analysis/s4_gc0050`, `s4_gc0100`, `s4_gc0200` (dev30) and
`s4_gc0100_84` (all 84).

## Results: the direction term (adopted)

`Terms.alpha` makes a sideways move cheaper where the model's direction map says the ink runs sideways. It is the
principled form of `alpha_ink`, which discounts sideways moves across *any* ink. On the 30-well dev sample:

| $\alpha$ | dev30 | change | bilevel | palette | RGB | RGBA |
|---|---|---|---|---|---|---|
| 0 | 0.6922 | — | — | — | — | — |
| **0.4** | **0.7050** | $+0.0128 \pm 0.0050$ (23/7) | $+0.046$ | $+0.013$ | $+0.012$ | $-0.008$ |
| 0.8 | 0.7045 | $+0.0123 \pm 0.0050$ (22/8) | $+0.047$ | $+0.011$ | $+0.011$ | $-0.008$ |

**The response is flat, and `SIDE_FLOOR` is why.** `side_for` computes
$\lambda \max\!\left(0.05,\, 1 - \alpha_{\text{ink}} q - \frac{\alpha}{2} q (1 - d/127)\right)$ with
$\alpha_{\text{ink}} = 0.9$, so on strong ink ($q \approx 1$) the bracket is already near $0.1$ and any
$\alpha \gtrsim 0.4$ drives it into the $0.05$ floor. The floor clamps the term, not $\alpha$; there is no peak to
sit beside. If more is wanted here, **`SIDE_FLOOR` is the parameter to move, not $\alpha$** — but it also governs
`alpha_ink`, the branch's biggest win, so that sweep carries risk.

**Confirmed on all 84 wells at $\alpha = 0.4$:**

| set | spike detours | $\alpha = 0.4$ | change | wells better |
|---|---|---|---|---|
| 60 val | 0.6941 | **0.7032** | $+0.0091 \pm 0.0028$ (3.3 SE) | 45/15 |
| 24 bilevel-palette | 0.7334 | **0.7491** | $+0.0157 \pm 0.0055$ (2.9 SE) | 20/4 |
| all 84 | 0.7053 | **0.7163** | $+0.0110 \pm 0.0030$ (3.7 SE) | 65/19 |

Test-mix weighted $+0.011$. By mode: bilevel $+0.020$ (17 wells), palette $+0.014$ (14), RGB $+0.009$ (46),
RGBA $-0.002$ (7, i.e. 0.15 SE). Unlike the colour term it gains **most on bilevel and palette**, which are 38 % of
the test set and the biggest test risk, and no well collapses — hence a standard error a sixth of the colour term's.

**Adopted**, `Terms.alpha` default $0 \to 0.4$, although val60's $+0.0091$ misses the gain gate's $\ge 0.01$ by
$0.0009$: the gate guards against noise, and at 3.3 SE with 65 of 84 wells better this is not noise, while all-84 and
test-mix weighted both clear it. Cost: 108 s a well against 70 s (+54 %), because every well now loads the direction
map. Runs: `outputs/analysis/s4_a040`, `s4_a080` (dev30), `s4_a040_84` (all 84).

## Results: further sweeps

All on the 30-well dev sample `outputs/analysis/ids_dev30.txt` (RGB 14, RGBA 3, palette 7, bilevel 6; seed 0;
baseline 0.6560 from `s4_repro_84`), paired by well. **None adopted: the final submission uses the defaults**
([FINAL_RUN.md](../FINAL_RUN.md)).

| Change | dev30 | Missed / spurious a window | Decode time | Verdict |
|---|---|---|---|---|
| `SIDE_FLOOR` 0.02 (from 0.05) | $+0.0027 \pm 0.0044$ (20/10) | 1.71 / 0.98 → 1.71 / 1.05 | the same | tie |
| `SIDE_FLOOR` 0.1 | $-0.0046 \pm 0.0048$ (9/21); bilevel $-0.024$ | 1.71 / 0.98 → 1.76 / 0.93 | | worse |
| colour `gamma_c` 0.25 + `XNEAR` 2 (26 wells) | $-0.166 \pm 0.037$ (5/17); palette $-0.39$ | 1.80 / 0.99 → **0.88** / **8.83** | 3.2 times | worse |

**The colour test answers an earlier question.** `XNEAR` (in `candidates.py`, default 0: off) is the repeat test across
keys that an earlier diagnosis proposed: drop a trace when at least `CONTAIN` of its rows lie within `XNEAR` px of a
longer trace of another colour group. It removed almost none of the extra curves, so they are not near-copies of
real ones. Colour separation works (missed curves halve) but produces separate wrong traces that only a selection
step could remove; that run (a stage 5 pool built with colour on) was not finished.

### Track 2D: embedding-gated decoding (built, off)

For the instance embedding of stage 3's `r34_full_e` (12 numbers a pixel, close along one curve, apart between
curves; `emb_idx`, `emb` and `mult` in its maps). Three switches, all off by default; with them off the decoder's
output is byte-identical (checked on 3 wells), and the default Viterbi kernel is unchanged:

* **`Terms.w_e`**: each pixel costs $w_e \max(0,\ \lVert e - \bar e \rVert - \texttt{EMB\_FREE})$ more, where
  $\bar e$ is the curve's reference: first the start's own vector (`Embeddings.anchor`), then, in a second trace
  (`EMB_PASSES` 2), the causal mean of the first path's last `EMB_RUN` 200 rows (`running_ref`). The free margin
  matters: costs are relative to stopping, and without it noise alone (a distance of about 1) ended every trace after
  one row.
* **`Terms.gate`**: ending a gap on a pixel more than `EMB_GATE` from $\bar e$ costs `gate` more. It uses a second,
  separately compiled kernel (`_viterbi_gated`, built from the default's source): a runtime flag in the shared kernel
  made every trace 3.5 times slower.
* **`Terms.share`**: ink the multiplicity map calls shared (`mult` at least `MULT_THR`) is not covered by a traced
  curve, so a second start can take it. That start's identity is the vector in its box farthest from the curves
  already traced there, and two near-duplicates are repeats only if their mean embeddings are within `EMB_SAME`.

`scripts/pseudo_emb.py` writes oracle maps from the labels (each curve a random vector of length 3, noise 0.3 a
dimension; `outputs/unet/gt_pseudo_emb/maps/`, dev30). `decode_sweep.py` reads `EMB` (default `MAPS`).

| Run | Result |
|---|---|
| Oracle (pseudo maps, `r18_v2` mask), `w_e` 1, `share` 1, one well (`f0c0bbef`) | 0.509 → **0.722**; missed 2.1 → 0.58 a window; 8 times slower under a load of 70 |
| Real `r34_full_e_ema` embeddings, spread on dev30 labelled curves | within a curve: median 0.47, 90th percentile 1.45; neighbours' means: median **1.39**, only 45 % above 1.5 |
| Real embeddings on dev30 (`r34` mask; and `r18_v2` mask + `r34` embeddings) | stopped at 1/30 when the run was frozen; first wells 1.7–2 times slower |

Next, after the deadline: finish those two dev runs; then make it fast (one pass, `EMB_PASSES` 1) and measure the
oracle on all of dev30 for the ceiling. The real embeddings are the limit: a neighbour is typically only 1.4 away.

## Submission limits (`tools/metric.py`)

One curve or one well over a limit makes the scorer raise `ParticipantVisibleError` and **reject the whole
submission**, so these are invariants, not preferences. `candidates.py` holds each with a margin:

| Limit | Metric | Guard here | Measured worst, 84 wells |
|---|---|---|---|
| Points a well | `MAX_POINTS` 5,000,000 | `MAX_POINTS` 4,500,000 | 650,227 |
| Travel a curve part | `MAX_CURVE_LENGTH` 2,000,000 | `MAX_TRAVEL` 1,800,000 | 1,797,065 |
| Curves a well | `MAX_CURVES` 300 | `MAX_CURVES` 300 | 46 |

The travel guard **binds on real data** -- the adopted run used 97.6 % of it -- and the margin is thinner than it
looks, because a detour is purely horizontal, so for a spike-heavy curve the Manhattan travel measured here equals
the Euclidean travel the metric measures. A curve over the cap sheds its shallowest spike detours (`SPIKE_SHED`)
and, if even a bare path is over, is **split into contiguous pieces** (`_split_travel`); a well over the point
budget sheds detours everywhere and then drops its shortest curves. Both are tested
(`test_a_bare_path_over_the_cap_is_split`, `test_points_per_well_stay_under_the_metric_cap`).

**Submission size, measured:** 84 wells is 146 MB of CSV, 38.3 MB gzipped (0.46 MB a well), so the
1,000 test wells are about 1.7 GB raw and 456 MB gzipped. Spike detours grew this 4.7x over the pre-spike decoder.
Check the competition's file-size limit before the first upload.

**Memory on test wells.** The mean test well is 98 M px, the same as the mean val well; the largest is 595 M px
against val's 364 M ($\times 1.63$), and our largest val well decodes. `find_starts` and the coverage masks still
allocate $O(H \cdot W)$ per well (~5 B/px in labelling, 2 B/px of coverage), and `--procs` defaults to 3 with no
guard, so the tail of the test set is the risk: slab-by-slab labelling, `CV_16U` labels and dropping `dir`'s unused
second channel are the fixes if a worker is killed.

## Next steps

Ranked by expected gain per hour of work, after the colour and direction sweeps.

1. **`SIDE_FLOOR`, not more cost terms.** $\alpha$ 0.4 and 0.8 differ by 0.0005 because `side_for`'s floor (0.05)
   clamps the sideways cost on strong ink before $\alpha$ bites. The floor is the binding constraint on the whole
   sideways mechanism, so it is where the headroom is -- and the risk: it also governs `alpha_ink`, which produced the
   branch's largest single gain (spike detours, $+0.088$). Sweep it alone, on the dev sample first, and confirm on all
   84 before believing it.
2. **A brightness-invariant colour distance.** The colour term's signal is the best of the three (87 % of overlapping
   curve pairs differ in ink colour) but the Euclidean RGB distance spends its budget on brightness noise and kills
   traces. See [Results: the colour term](#results-the-colour-term).
3. **The style term is not worth trying as the maps stand.** `r18_v2` scores style F1 0.93 solid but **0.14 dashed**
   and **0.38 dotted** ([stage 3](3-unet.md#experiment-log)), so the head has effectively learned "everything is
   solid" and separates nothing; worse, its targets are corrupted exactly at crossings, because overlapping curves
   lend each other ink and a dashed curve under a solid one reads as solid. Retrain the head before spending a sweep
   on the term.
4. **Where the score actually goes now.** Re-run `scripts/diagnose.py` on `outputs/analysis/s4_a040_84` and rank the
   worst wells: at the last check the remaining loss split roughly evenly between missed and spurious curves, with the
   worst wells being `ff8cf893` (0.243, 6.0 missed a window), `fe2dbcbc` (spurious), `f8987ec5` and `fb286385`. That
   diagnosis, not another cost term, should choose the next piece of work.
