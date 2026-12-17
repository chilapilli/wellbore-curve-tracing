<div align="center">

# Wellbore Curve Tracing

**Turning 50,000-pixel-tall scanned well logs into clean, machine-readable curves**

*Kaggle · ROGII Wellbore Curve Tracing 2*

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-U--Net-EE4C2C?logo=pytorch&logoColor=white)
![Numba](https://img.shields.io/badge/Numba-Viterbi%20decoder-00A3E0)
![OpenCV](https://img.shields.io/badge/OpenCV-preprocessing-5C3EE8?logo=opencv&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-ranker-9ACD32)
![Tests](https://img.shields.io/badge/tests-182%20passing-2ea44f)

</div>

<table align="center">
<tr>
<td align="center"><b>0.686</b><br><sub>public leaderboard<br>(all 1,000 test wells)</sub></td>
<td align="center"><b>0.703</b><br><sub>local validation<br>(host baseline 0.408)</sub></td>
<td align="center"><b>+72 %</b><br><sub>over the organisers'<br>baseline</sub></td>
<td align="center"><b>0.749</b><br><sub>on the hardest scans<br>(black-and-white, palette)</sub></td>
</tr>
</table>

![Scan, U-Net probability map, our traced curves and the host baseline's, on four validation wells](docs/img/readme_examples.png)

<sub>Four held-out validation wells, one per scan type. Per well, left to right: the scan; our U-Net's per-pixel curve
probability; **our traced curves** (one colour per curve); the organisers' baseline. A colour change along a curve
means it was broken into separate pieces, which the metric punishes. Scores are the well's Curve-PQ (1.0 is
perfect). Made by [`scripts/readme_figures.py`](scripts/readme_figures.py).</sub>

---

## The problem

Oil and gas companies hold decades of **well logs on paper**: long strips with measurements (gamma ray, resistivity,
…) drawn as wiggly curves against depth. Each well is one scan, typically **52,000 × 1,700 px**, and the task is to
return every curve as a polyline of `[x, y]` points in scan pixels.

It is harder than it looks:

* **Scans differ a lot.** Colour, palette and 1-bit black-and-white scans; grids, text, stamps and photos; faded ink.
  The test set has **3–4 × more** black-and-white and palette scans than the training data.
* **Curves overlap, cross and spike sideways.** A curve can shoot across its track and back within a row or two.
* **The metric is strict.** Curve-PQ pairs each predicted curve with one labelled curve inside 1,600-row windows. A pair
  counts only if it lies within 4 px (F-score $F = \frac{2PR}{P+R} \ge 0.5$). Pieces shorter than 50 px are ignored.
  The score of a window is

```math
S = \frac{\sum_{\text{pairs}} F}{\text{pairs} + \tfrac{1}{2}\,\text{missed} + \tfrac{1}{2}\,\text{spurious}}
```

So **a curve broken into pieces, two curves merged, or an invented curve** all cost score, even when every pixel
is "right".

## Approach

Three-way split: a **neural network gives evidence at every pixel**, a **dynamic-programming decoder joins that
evidence into whole curves**, and a **filter keeps the curves a human would trace**.

```mermaid
flowchart LR
    A["Scan<br/>(.tif, any mode)"] --> B["Find tracks<br/>OpenCV: ruled borders"]
    B --> C["Clean<br/>bilevel scans only"]
    C --> D["U-Net, 3 heads<br/>p(curve) · direction · line style"]
    A --> D
    D --> E["Viterbi path finder<br/>Numba, O(W) per row"]
    B --> E
    E --> F["Choose curves<br/>length rule (LightGBM built)"]
    F --> G["submission.csv.zip"]

    classDef key fill:#ffe0c2,stroke:#c2410c,stroke-width:2px,color:#000
    class D,E key
```

| Stage | What it does | Key idea |
|---|---|---|
| **Tracks + cleaning** | Finds the vertical tracks from sustained ruled borders; removes grids, fills and photos from black-and-white scans | Never moves a pixel: every stage works in original scan coordinates |
| **U-Net** (PyTorch) | ResNet-18 encoder, three heads per pixel: curve probability, line direction $(\cos 2\theta, \sin 2\theta)$, solid / dashed / dotted | Training targets **redrawn from the label polylines**, not the given 3 px masks, which hide curves printed on top of each other |
| **Viterbi path finder** (Numba) | Walks down the scan one row at a time and finds the cheapest whole path for each curve, with explicit "hidden" states for gaps | A sideways move is cheap along horizontal ink and expensive across paper; **spike detours** let one path leave and return within a row |
| **Choose curves** | Drops short and spurious traces | A LightGBM ranker was built and cross-validated, but beat the simple rule by under 2 SE, so the rule ships |

The decoder in one line: for pixel $x$ in row $y$, the path pays $u_y(x) = -\log p_y(x)$ for landing on doubtful
pixels, plus a sideways cost that is discounted by horizontal ink,

```math
J_y(x', x) = \min\Big(\sum_{k=x'}^{x} \lambda\,\big(1 - \alpha\, h_y(k)\big),\ \lambda c\Big),
\qquad h_y(k) = p_y(k)\,\frac{1 - \cos 2\theta_y(k)}{2}
```

and a two-pass distance transform (Felzenszwalb–Huttenlocher) computes the minimum over all $x'$ in $O(W)$ rather
than $O(W^2)$ per row: well under a second per curve, about two minutes a well on 8 CPU cores. Full derivation:
[docs/stages/4-path-finder.md](docs/stages/4-path-finder.md).

## Results

**How the score was built up**, on the organisers' 60 validation wells (batch 12, never trained on):

| Step | Val score | Gain |
|---|---|---|
| Organisers' baseline: U-Net → skeleton → link pieces | 0.408 | |
| + post-processing fixes: drop short traces, join pieces ≤ 10 px apart | 0.561 | +0.153 |
| + our three-head U-Net on cleaned input, targets from polylines | 0.606 | +0.045 |
| + **Viterbi path finder** instead of skeleton and linking | **0.703** | **+0.097** |
| Same pipeline, the 24 hardest (bilevel/palette) wells | 0.749 | |
| **Kaggle public leaderboard, all 1,000 test wells** | **0.686** | |

The path finder scores above the old decoder's **ceiling**: even the *true* masks, decoded the old way, reach only
0.678.

**Validation you can trust.** Before spending ~60 machine-hours on the full test set, we uploaded a random 100 of the
1,000 wells. Scaling the leaderboard number back gives $\bar{s} = 0.701 \pm 0.022$ against a local 0.703: no
detectable gap. The full run then scored 0.686, inside that interval
([submission log](docs/submission-log.md)).

## Highlights

**Modelling**

* **Diagnosed before building.** A per-curve error breakdown of the baseline ([analysis](docs/BASELINE_ANALYSIS.md))
  showed the U-Net's map was continuous where the output broke: the loss was in the decoder, not the network. That
  pointed to replacing skeleton-and-linking with a global path search, the biggest single gain.
* **Spike detours: +0.088.** One `x` per row cannot represent a curve that shoots sideways and back within a row.
  Letting the path take a detour recovered more than any cost term.
* **Negative results kept.** Colour separation, a style term, a ResNet-34 on about 4 × the data (0.706 vs 0.716: more
  spurious curves), and a LightGBM selector were each measured and **not** adopted. The reasons are in
  [docs/stages/](docs/stages/README.md).

**Experimental practice**

* **Paired, per-well comparisons.** 60 wells give a standard error of 0.033 on a score, too wide to judge a small
  change. Differences between two versions on the *same* wells have a standard error of 0.009–0.019, so every
  decision is reported as mean difference ± SE with wells better / worse.
* **Validation that matches the test mix.** A second set of 24 bilevel/palette wells, per-scan-type scores, and a
  test-mix-weighted score $S = 0.62 S_{\text{RGB}} + 0.19 S_{\text{bilevel}} + 0.18 S_{\text{palette}}$.
* **Local scorer = leaderboard scorer.** Every number comes from the organisers' own `tools/metric.py`.

**Engineering**

* **Distributed final run without a cluster.** 1,000 wells × ~4 min each were split into ~2-hour units that three
  laptops claimed **through git commits**, with a hash check on the frozen code so no laptop could decode with a
  different version ([docs/FINAL_RUN.md](docs/FINAL_RUN.md), [scripts/final_run.py](scripts/final_run.py)).
* **182 unit tests**, including the Viterbi kernel on synthetic curves (spikes, gaps, crossings) and its $O(W)$
  jump cost against brute force.

## Error viewer

A local web app for seeing **where and why** a version loses score: scan, probability map and traced curves side by
side, with every error (missed, merged, split, spurious, …) as a card ranked by how much score fixing it would win.
It tiles 50,000-px scans so they pan and zoom smoothly, compares any two versions well by well, and keeps shared team
notes in git.

![The error viewer: final version against the host baseline on a palette well](docs/img/viewer_final.png)

<sub>The final version (0.716 on all 84 validation wells, +0.331 over the baseline) on a palette scan. Left: wells
with score and gain. Centre: scan with labels, predictions and errors ringed; labels alone; predictions alone. Right:
errors ranked by cost. Guide: [docs/VIEWER.md](docs/VIEWER.md).</sub>

```bash
python -m viewer setup   # once: score the versions and build the viewer's cache
python -m viewer         # opens http://127.0.0.1:8766
```

## Reproduce

The competition data cannot be redistributed, so it is downloaded from Kaggle. A GPU or Apple-silicon Mac (MPS) is
needed to train; everything after the U-Net runs on CPU.

**1. Set up**

```bash
git clone https://github.com/chilapilli/wellbore-curve-tracing.git && cd wellbore-curve-tracing
uv venv -p 3.12 .venv && uv pip install -r requirements.txt && source .venv/bin/activate
python -m pytest -q          # 182 tests, ~20 s
```

Accept the [competition rules](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing/rules) and save a
Kaggle API token in `~/.kaggle/access_token` ([docs/GETTING_DATA.md](docs/GETTING_DATA.md)).

**2. Data, tracks and cleaning** (stages 1–2)

Download the competition zip (~104 GB, *Download All* on the Data tab) to `data/rogii.zip`, then:

```bash
python scripts/extract.py --zip data/rogii.zip --images b01,b02,b03,b12   # 3 training batches + validation batch
python scripts/data_stats.py outputs/analysis/data_stats --sets b01 b02 b03 b12 --modes-only   # scan modes
python scripts/clean_cache.py --train b01,b02,b03,b12 --wells 0 --modes 1 --out outputs/mixed_v3
```

**3. Train the U-Net and score it** (stage 3, ~1.5 h on an M-series Mac)

```bash
python -m pipeline.unet.labels b01 b02 b03 b12
python -m pipeline.unet.train --name r18_v2 --batches b01,b02,b03 --gap 6 --gap-w 5 --steps 3000 --epoch-steps 250
python -m pipeline.unet.predict --ckpt checkpoints/unet3_r18_v2.pt --bp --maps 84 --score   # maps for the 84 val wells
```

**4. Decode and score validation** (stage 4)

```bash
mkdir -p outputs/analysis && cp configs/final_run/gap_stats.json outputs/analysis/   # gap costs of the final run
python scripts/decode_sweep.py s4_val60 --procs 3                                  # 60 val wells: 0.703
python scripts/decode_sweep.py s4_bp24 --ids configs/val_b12_bilevel_palette.txt   # 24 hard wells: 0.749
```

**5. Test submission** (stages 4–6; downloads each test scan as it goes, resumable)

```bash
python scripts/predict_test.py --n 1000 --out outputs/submissions/test1000   # --shard 0/3 etc. to split machines
python scripts/check_submission.py outputs/submissions/test1000/submission.csv.zip
kaggle competitions submit -c rogii-2-wellbore-curve-tracing -f outputs/submissions/test1000/submission.csv.zip -m "r18_v2 + stage 4"
```

Each stage page in [docs/stages/](docs/stages/README.md) has its full commands, options and timings.

## Repository layout

```text
src/rogii/          core library: track finding (tracks2, cut), image cleaning, I/O, baseline post-processing
  decode/           stage 4: Viterbi kernel, start points, candidates, gap model
  select/           stage 5: features, labels, LightGBM ranker
pipeline/unet/      stage 3: targets from polylines, model, losses, training, prediction
pipeline/postproc/  baseline post-processing and its sweeps
scripts/            command-line entry points: data, cleaning, training sweeps, decoding, submission
viewer/             the error viewer (Python server + one-page front end)
tests/              pytest suite (182 tests)
configs/            validation well lists, frozen final-run config
tools/              the organisers' metric and guide
baseline/           the organisers' baseline notebook
docs/               architecture, one page per stage, analysis, daily logs
```

## Limitations and next steps

The top of the leaderboard is about 0.91, so there is a real gap, and the error analysis says where it is:

* **Overlapping curves** are the largest loss: two curves printed on top of each other are traced as one. Turning
  every merged curve into a pair would add about **+0.09**. The next model would learn per-curve embeddings to tell
  them apart (built, not measured in time).
* **Missed curves still outnumber spurious ones 2 : 1** (1.49 vs 0.70 a window), so the selection step is too
  cautious, not too loose.
* More training data alone did not help: the ResNet-34 trained on b01–b11 lost to the ResNet-18 on b01–b03.

## Documentation

| Read | For |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How the stages fit together, data contracts, validation plan |
| [docs/stages/](docs/stages/README.md) | One page per stage: run it, method, results, to-do |
| [docs/BASELINE_ANALYSIS.md](docs/BASELINE_ANALYSIS.md) | Where the organisers' baseline loses score, with measurements |
| [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md) · [docs/GETTING_DATA.md](docs/GETTING_DATA.md) | The scans and labels; downloading them |
| [docs/SUBMISSION_AND_SCORING.md](docs/SUBMISSION_AND_SCORING.md) | Submission format and the metric, with pictures |
| [docs/submission-log.md](docs/submission-log.md) · [docs/FINAL_RUN.md](docs/FINAL_RUN.md) | Every upload; how the 1,000-well run was shared out |

---

<div align="center">
<sub>Team project by <b>chilapilli48</b> and <b>syeet06</b>. Code: <a href="LICENSE">MIT</a>.
Competition data © ROGII, CC BY-NC-SA 4.0: not included in this repository;
the figures in <code>docs/img/</code> contain crops of it and are shared under the same licence.</sub>
</div>
