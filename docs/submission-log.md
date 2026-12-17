# Submission log

One row per upload. Keep it short; link the run's folder for the detail.

## Reading a partial submission

The score is the mean over the scored test wells, and a well written `[]` scores 0 rather than being skipped
(`score_well` in `tools/metric.py` returns `None` only for a well with no annotated curve). So a submission covering
a random $K$ of the 1,000 scores about $K/1000$ of the real mean, recovered as

```math
\bar{s} = \text{LB} \times \frac{1000}{K}
```

**That factor is unbiased, not exact.** Two complications cancel and one does not:

* **Unscored wells cancel.** The divisor is the number of *scored* wells, not 1,000, but a random $K$ holds the same
  fraction of unscored wells, so the factor is unaffected.
* **A public subset cancels too.** If the public board scores only $m$ wells, about $0.1m$ of ours land in it and the
  $m$ divides out: $\mathbb{E}[\text{LB}] = \frac{K}{1000}\mu$ whatever $m$ is.
* **Sampling error does not cancel.** $\bar{s}$ is a sample mean. With a per-well SD of 0.22, its standard error is
  $0.22/\sqrt{K'}$, where $K'$ is how many of our wells the board actually scored -- $K$ only if the public board
  covers the whole test set.

So always quote $\bar{s}$ with its interval, and never write a bare "× 1000 / K" number as though it were the score.
A full run of all 1,000 wells has no sampling error, but it is also a different number from the private score.

| Name | Wells | Model | Decoder | Local val60 / bp24 | Public LB | Estimate $\bar{s}$ |
|---|---|---|---|---|---|---|
| `outputs/submissions/test100` | 100 of 1,000 (seed 0) | `unet3_r18_v2` | stage 4, `alpha` 0.4, spike detours | 0.703 / 0.749 | 0.0701 | **0.701, 95 % CI 0.66–0.74** (wider if the public board is a subset) |
| `outputs/final_run` | **all 1,000** | `unet3_r18_v2` | stage 4 defaults (frozen) | 0.703 / 0.749 | **0.6858** | 0.686 (no sampling error; rank about 316 of 548 on the public board at upload) |

## First upload: 100 wells

**The point of it:** no score of ours had ever met the leaderboard. Every number in the repo was 84 validation wells,
and nothing told us whether they meant anything outside those wells.

**Result: the leaderboard is consistent with local validation.** $\bar{s} = 0.701$ against a val60 of 0.703. The two
differ by 0.002, which is far inside the $\pm 0.022$ standard error -- so the right claim is that **no discrepancy is
detectable at this precision**, not that the agreement is good to 0.002. The test mix (38 % bilevel and palette,
against 11–14 % in training) costs no more than the weighting predicted, and nothing looks overfit to the validation
wells.

**What this cannot do.** At $\pm 0.022$ it cannot resolve the size of change we tune for: the direction term was
adopted on $+0.011$. For that the local 84-well loop is the *more* precise instrument, and cheaper. Use submissions
to check that the local loop is not lying, not to choose between settings.

**How wide is the interval, really?** It depends on how much of the test set the public board scores, which we have
not checked:

| public fraction | our wells it scored | SE | 95 % interval for a full run |
|---|---|---|---|
| 100 % | 100 | 0.022 | 0.658 – 0.744 |
| 50 % | 50 | 0.031 | 0.640 – 0.762 |
| 30 % | 30 | 0.040 | 0.622 – 0.780 |
| 20 % | 20 | 0.049 | 0.604 – 0.798 |

**Composition of the draw: checked, and clean.** The sample is 16 % bilevel / 21 % palette / 54 % RGB / 9 % RGBA
against the test set's 19.2 / 18.4 / 56.9 / 5.1. Weighting the local per-mode scores (bilevel 0.790, palette 0.668,
RGB 0.686, RGBA 0.832) by each mix gives 0.7121 against 0.7103: a bias of $+0.002$. The over-sampled RGBA and the
under-sampled bilevel are both strong modes and nearly cancel. Sample *size*, not composition, is the uncertainty.

**Read the raw 0.0701 with care.** It is about one tenth of the score because 900 wells were deliberately left `[]`,
so this file's leaderboard *position* means nothing. A full 1,000-well run costs about 62 h of decoding at the
measured 250 s/well and would put a number in the 0.66–0.74 range on the board for real -- a position, not a better
score.

**For reference:** the top of the board is about 0.90, so the gap is roughly 0.20 and wider than any interval above.
It is a modelling gap, not a submission-format one, and establishing that was the point of uploading. Next work is
where the loss is ([stage 4 next steps](stages/4-path-finder.md#next-steps),
[BASELINE_ANALYSIS](BASELINE_ANALYSIS.md)): rebuilt masks and a U-Net retrain for overlapping curves (76 % of
missed curves), then stage 5 selection (missed still runs 2× spurious, 1.49 against 0.70).

**Run detail:** 100/100 wells in three passes (76, then 23 of 24 retried, then 1), 6.9 h of decoding, 757 curves,
13.0 M points, 39 MB. The 24 first-pass failures were MPS out-of-memory, not bugs.

## Final run: all 1,000 wells

**Public LB 0.6858.** That is 0.015 under the 100-well estimate ($0.701 \pm 0.022$), inside its interval, and 0.017 under val60 0.703:
consistent with the test's extra bilevel curves (8.8 a well on test against 4.3 on val) costing a little.
Public board at upload: median 0.732, top 0.913, 307 of 548 teams at 0.70 or above.
