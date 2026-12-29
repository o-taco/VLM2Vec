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

## Training-domain calibration (no eval-set row used for any choice)

Source: `goldilocks_results/analysis_full/table_train_calibration_*.md`. Layer and thresholds chosen on 2000
held-out training-domain rows (A-OKVQA 1156, ScienceQA 432, CUB-200 412), then scored on the same test rows.

- Fixed exit: 2B picks layer 16 (per seed 15, 16, 16): +0.3 [-0.1, +0.8] vs full (matches). 8B picks 21/36:
  +0.5 [-0.0, +1.0] (matches). no_agreement picks 17: -0.1 [-0.6, +0.4]; lower bound misses the -0.5 tolerance
  by 0.1, so formally "not shown". The training-domain rows pick a slightly later, safer layer than dev rows.
- Margin still beats a fixed exit at its realized depth below the plateau (2B: +2.4 to +4.3 at depths 7.4-11.9).
  Against the hypothesis, 2B at depth 14.5: +0.4 [-0.2, +0.9], not shown (the hypothesis says "below about 15").
- Realized test depths land below the budgets (2B budget 0.50 gives depth 11.9, not 14.0): thresholds set on
  training-domain rows exit earlier on the eval sets. Report realized depth, not the budget.
- The agreement head is much worse here than with dev calibration: agreement gain minus margin gain is -4.0
  [-4.8, -3.1] at the tau = 0.90 target (2B) and -6.4 / -6.2 at budgets 0.30 / 0.40 (8B). At 8B budget 0.30 it is
  worse than a fixed exit (-1.4 [-2.3, -0.5]). This is the setting where the old paper's head did worst, and the
  rerun confirms it. Max-prob behaves like margin.

## Latency (re-timed 2026-12-27 on an uncapped A100 80GB PCIe, stock 300 W limit)

Source: `goldilocks_results/analysis_full/table_latency.md` (from `latency_batched.json`, 3 passes, median with
min-max). 2B seed ...15 and 8B; A-OKVQA (K=4) and ImageNet-R (K=200); batch 1/8/32; 64 questions each.
LoRA merged, CPU preprocessing excluded, image size 336 as in training.

Quality of the measurement:
- Passes agree closely (typically within 1-2% of the median; worst single setting 13%); fixed-exit time rises
  smoothly with depth.
- Exit layers identical in every pass; real early-exit code matches the offline replay on every check (1.0).
- The GPU reached its 300 W limit under load (throttle reason "SW power cap", clocks 1185-1350 of 1410 MHz). This
  is normal for the PCIe A100 at stock settings; say "A100 80GB PCIe, default power limit".
- The first pass (`latency_batched_single_pass.json`, kept on the Hub) was on a host capped at 100-125 W and is
  noisy. Do not use its numbers.

Findings:
- **The fixed cut gives a real, batch-independent speedup.** Fixed exit at the dev layer vs full depth:
  2B (layer 15): A-OKVQA 38.3 -> 28.0 ms/q at batch 1 (-27%), ImageNet-R 52.2 -> 35.7 (-32%), and -19 to -40% at
  batch 8/32. 8B (layer 20): A-OKVQA 46.4 -> 34.1 (-26%), ImageNet-R 149.2 -> 90.5 (-39%), 123.1 -> 71.1 at batch 32
  (-42%). Savings are larger with 200 candidates (decoder work dominates) and smaller with 4 (fixed costs such as
  the vision encoder dominate: 2B A-OKVQA is 17 ms/q even at layer 1).
- **At batch 1 the margin rule is faster than the fixed cut on ImageNet-R but not on A-OKVQA, and less accurate.**
  margin@0.4 vs fixed cut, ms/q: ImageNet-R 31.2 vs 35.7 (2B), 51.5 vs 90.5 (8B); A-OKVQA 30.3 vs 28.0 (2B),
  35.8 vs 34.1 (8B). Macro accuracy at budget 0.40 is also lower: 66.2 vs 67.9 (2B), 69.2 vs 71.1 (8B).
  (Corrected 2026-12-28: this used to say margin was faster at batch 1 in general.)
- **Under batching the margin rule loses its advantage, and can be slower than full depth.** A batch runs until its
  last question exits: 8B ImageNet-R margin@0.4 mean exit 8.2 but batch-32 halt at 29.5 of 36 -> 106.2 ms/q, slower
  than the fixed cut (71.1); margin@0.5 at batch 32 is 126.7 ms/q vs full 123.1. 2B A-OKVQA batch 32: margin 7.7-8.5
  vs fixed 6.6 vs full 8.2.
- **Per-layer checking has its own cost.** At batch 1, the dynamic rule is 8-32% slower than a fixed exit at its
  own mean depth (e.g. 2B A-OKVQA margin@0.4: 30.3 vs 24.2 ms/q at depth 9.9): the head runs at every layer and
  the host waits on each exit decision.
- **Against claim 3, note honestly:** the agreement head halts batches earlier than margin on ImageNet-R (8B batch
  32: halt depth 16.0 vs 29.5; 60.2 ms/q vs 106.2), so it is faster under batching there. It is also less accurate
  (budget 0.40 macro accuracy 67.5 vs margin 69.2 vs fixed cut 71.1), so the fixed cut still gives the best
  accuracy-latency trade-off at batch size > 1. Claim 3 is about accuracy at matched depth; do not stretch it to
  "the agreement head is never faster".

Paper message from latency: batch 1 -> an adaptive rule can cut more time on some workloads (ImageNet-R, not
A-OKVQA, at margin@0.4) if some accuracy loss is fine; batch 8+
-> a fixed cut at ~55% depth is the practical choice (full accuracy, 19-42% less time, no per-layer overhead).

## Exit-rule headroom: oracle and patience (post-protocol analysis, added 2026-12-27)

Source: `goldilocks_results/exit_bounds/exit_bounds.md` (`exit_bounds.py`; same split, bootstrap and
depth-matched fixed exit as the main analysis). These analyses were added after the locked protocol, so the
paper must say so. Definitions are in the script's docstring.

- **Label-aware oracle: too loose to use.** It reaches 81.8 (2B) / 83.9 (8B) by mean depth 3.9 / 4.9: early
  layers are often right by chance (2-choice sets). 18% / 16% of test questions are wrong at every layer.
  This was the first definition; it is reported only as one line, and the change is stated in the script.
- **Final-answer oracle (label-free):** exits each question once its answer equals the full-depth answer at
  every later layer. It matches full depth at mean depth 9.5 of 28 (2B) and 12.3 of 36 (8B). At that depth:
  margin -3.9 [-4.6, -3.3] (2B), -4.7 [-5.5, -3.9] (8B); agreement -6.3 / -6.8; fixed exit -7.6 / -10.8.
  Mean depth to come within 0.5 of full (test curve, point estimate, post hoc): 2B margin 13.0, agreement 17.0,
  fixed 15; 8B margin 16.2, agreement 19.2, fixed 19.
  - **Against a strong reading of claim 3:** at batch 1 there is real headroom (an ideal router would need
    ~9.5 layers, margin ~13). Neither margin nor our learned head captures it. So claim 3 stays scoped:
    our learned head does not beat margin; it does not show that no learned router could help at batch 1.
- **Batching removes even the oracle's advantage** (halt depth = largest exit layer in a batch; static
  batches within one eval set, 50 seeded shuffles):

  | Halt depth | 2B b1 / b8 / b32 | 8B b1 / b8 / b32 |
  |---|---|---|
  | Final-answer oracle | 9.5 / 20.2 / 25.7 | 12.3 / 25.3 / 32.6 |
  | Margin @0.40 | 11.4 / 18.9 / 23.0 | 14.7 / 24.4 / 30.0 |
  | Agreement @0.40 | 11.1 / 15.9 / 18.1 | 14.4 / 21.9 / 26.6 |
  | Fixed cut | 15 | 20 |

  At batch 8 and above, even a perfect per-question router halts later than the fixed cut. Caveat: this
  assumes static batches that run until the last question exits (as in our latency runs). Serving that
  refills exited slots with new questions would not pay this cost; we did not test that.
- **Patience (PABEE rule, training-free) is worse than margin at every matched budget**, both models:
  2B -2.3 / -3.4 / -2.5 / -1.2 at budgets 0.30-0.60, 8B -2.8 / -4.8 / -3.3 / -0.8 (all CIs below 0). It beats
  the fixed exit only at the shallowest budgets (2B +0.9 at depth 8.2, 8B +2.1 at 11.5). Integer k means
  some budgets miss the dev target by more than 0.5 layers; each comparison is still depth-matched.
