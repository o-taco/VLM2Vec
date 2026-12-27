# Claims for the Goldilocks workshop paper (working notes)

Working notes, not paper text. Every number here is copied from the analysis output
(`analyze_goldilocks.py` on the reruns in the private HF repo `o-taco/early-exit-reruns`); if a number
changes, rerun the script and recopy. Do not hand-edit numbers.

## Protocol (fixed 2026-12-24, before any rerun result was seen)

- Runs: Qwen3-VL-2B (28 layers) x 3 seeds; 2B `no_agreement` ablation x 1 seed; Qwen3-VL-8B (36 layers) x 1 seed.
- Eval: 10 sets (7 MMEB classification + Visual7W, ScienceQA, A-OKVQA), 1000 rows each, SHA-256 split into
  200 dev + 800 test rows per set. All reported accuracies are **test rows only**, macro-averaged over the 10 sets.
- Every choice (fixed layer, exit thresholds) is made on dev rows only.
- Tolerance for "matches": 0.5 accuracy points. Budgets: 0.30-0.65 of the model's depth.
- 95% CIs: paired bootstrap over test questions, stratified by eval set, 2000 resamples.
- Single-seed arms (8B, no_agreement): CIs cover question sampling only, not training variance.

## Claim 1: a fixed exit at about 55% of depth matches the full model (on average)

Statement to defend: *with an answer head at every layer, a single exit layer chosen on dev rows matches
full-depth accuracy within 0.5 points, at about 55% of depth, for both 2B and 8B.*

| Model | Full depth | Dev-chosen layer | Fixed - full [95% CI] |
|---|---|---|---|
| 2B, 3 seeds | 67.8 | 15/28 (all seeds) | +0.1 [-0.4, +0.7] |
| 8B, 1 seed | 70.9 | 20/36 | +0.2 [-0.3, +0.8] |
| 2B no_agreement | 68.1 | 14/28 | -1.2 [-2.1, -0.5] (fails) |

Caveats (must appear in the paper):
- The no_agreement run fails: its dev rows picked layer 14, one layer before the plateau. Layer 16 would give
  +0.1, but that was looked up after seeing test results (post hoc), so it cannot be claimed. Picking the
  layer from 200 dev rows per set is not always reliable.
- It holds **on average**, not per dataset (2B, layer 15 minus full depth): ImageNet-A +4.9, VOC2007 +2.6,
  HatefulMemes +1.8; ScienceQA -2.5, N24News -2.0, A-OKVQA -1.0. See subclaim 1a.
- Novelty: "later layers are partly redundant" is known (e.g. ShortGPT; Gromov et al. 2024; Skean et al. 2025;
  verify citations). What's new here is the dev-only, tolerance-tested, multi-seed, two-model version, tied to
  where adaptive exits stop helping (claim 2).

### Subclaim 1a (exploratory): where accuracy peaks depends on what the dataset asks

Status: **exploratory**. The idea came from looking at the per-dataset test numbers above, so it cannot be
reported as confirmed.

Hypothesis: datasets that ask *what is in the image* do as well or better at the middle layers; datasets that
need *outside knowledge or reasoning* keep improving in later layers.

Grouping, fixed from what each task asks **before** computing anything below:

| Group | Sets | Why |
|---|---|---|
| Perception | VOC2007, ImageNet-A, ImageNet-R, ObjectNet, Visual7W | name the object / answer a grounded question about the visible scene |
| Knowledge / reasoning | A-OKVQA, ScienceQA, N24News, HatefulMemes | outside knowledge (A-OKVQA, ScienceQA), news context (N24News), reading meme text plus social judgment (HatefulMemes) |
| Excluded | Country211 | geolocation mixes both, and accuracy is near the floor (~16%) |

Note that HatefulMemes (reasoning group) gained at layer 15 and Visual7W (perception group) lost slightly, so the
grouping is not fitted to the result.

Pre-specified test (`dataset_layers.py`):
- Primary: (fixed - full) at each model's dev-chosen layer, averaged within each group; report perception minus
  reasoning with a paired, stratified bootstrap CI. 2B: mean over 3 seeds. 8B: separate check.
- Secondary (descriptive): per-dataset accuracy curve over layers and the layer where it peaks, with a bootstrap
  interval for the peak layer.
- 8B is a different model, but its per-dataset numbers were already seen, so it is not an independent test.

Results (`goldilocks_results/dataset_layers/dataset_layers.md`; run 2026-12-27):

| | 2B (3 seeds), layer 15 | 8B (1 seed), layer 20 |
|---|---|---|
| Perception mean gap | +1.0 [+0.4, +1.7] | +1.2 [+0.5, +1.9] |
| Reasoning mean gap | -0.9 [-1.9, +0.2] | -0.6 [-1.7, +0.4] |
| **Perception - reasoning** | **+1.9 [+0.6, +3.2]** | **+1.8 [+0.5, +3.2]** |

- Pre-specified primary test: positive in both models, CIs above 0.
- **Fragile** (leave-one-dataset-out, a post hoc robustness check): dropping ImageNet-A gives +0.9 [-0.4, +2.2]
  (2B) and +1.1 [-0.2, +2.4] (8B); dropping ScienceQA gives +1.4 [-0.1, +2.8] (2B) and +0.9 [-0.6, +2.5] (8B).
  Every other single drop keeps the CI above 0. So the group effect rests mostly on two datasets.
- Within-group exceptions: ObjectNet (perception) loses -1.7 at layer 15 in 2B, though it gains +1.4 in 8B;
  HatefulMemes (reasoning) gains in both (+1.8, +1.2; CIs include 0).
- Per-dataset peak layers have wide intervals (argmax over a flat curve is noisy); use them only descriptively.
  Clearest early peaks: ImageNet-A (2B 14 [12, 15]; 8B 18 [18, 20]), VOC2007 in 2B (13 [11, 14]),
  ImageNet-R in 8B (16 [15, 17]).

How to write it: an exploratory observation, e.g. "the average match hides a trade-off: perception-style
sets tend to do better at the middle layer and knowledge-heavy sets worse (+1.9 points between groups), but
the effect rests mainly on ImageNet-A and ScienceQA." Not a headline claim.

## Claim 2: the top-two margin rule beats a fixed exit only below about 55% of depth

Margin rule: at each layer, stop a question when (best answer prob - second-best answer prob) passes a
threshold chosen on dev rows. Compared with a fixed exit at the **same mean depth** (interpolated).

| 2B mean depth (of 28) | 8.4 | 11.4 | 14.3 | 15.6 | 17.1 |
|---|---|---|---|---|---|
| Margin - fixed | +3.3 [+2.6, +3.9] | +3.9 [+3.2, +4.6] | +0.7 [+0.1, +1.4] | unclear | -0.1 [-0.5, +0.3] |

8B: +4.9 / +4.8 / +1.3 at mean depths 11.0 / 14.7 / 18.2; unclear from 19.9.
Same crossover in both models: about 55% of depth, the point where claim 1's fixed cut reaches full accuracy.

Caveats:
- Mean depth is not wall-clock time. In a batch, every question waits for the slowest one.
  `latency_batched.json` measures this (pending).
- The 0.65 budget (2B) and 0.60-0.65 (8B) could not be matched on dev rows within 0.5 layers and are left out.

## Claim 3: the learned agreement head is not needed

Statement to defend: *the learned agreement exit head is never better than the free margin score at matched
depth, and is worse at most budgets.* Scope: this head design, not every possible learned exit head.

- Agreement gain minus margin gain (2B): -2.6, -1.7, -1.0, -0.5 at budgets 0.30/0.40/0.50/0.60; all CIs below 0.
- 8B: -2.7, -1.3, -1.1 at 0.30/0.40/0.50; -0.1 [-0.5, +0.4] at 0.60.
- Never significantly better at any budget, in either model.
- The margin rule's whole advantage over a fixed exit is 3-4 points, so losing 1-2.7 is a large share of it
  (budget 0.30, 2B: margin +3.3 vs agreement +0.6).
- Removing the head from training (no_agreement) doesn't hurt the margin rule: -0.1 to +0.6 points
  (single seed).

## Checks against the saved (pre-rerun) summaries

7 of 54 compared numbers differ by more than 0.5: all at the tau = 0.9 setting (mean depth moves by up to 0.96
layers), mostly seeds ...16 and ...17. Full-depth and fixed-layer numbers are all within 0.5. Use rerun numbers
only, and do not headline tau = 0.9. Paper 2's 2B numbers (69.35 / 68.36) do not match the repo's saved summary
(67.6) either; do not reuse them.

## Pending

- Training-domain calibration (`train_calibration_rows.pt`) and batched latency (`latency_batched.json`), from
  `rerun_extras.sh`.
