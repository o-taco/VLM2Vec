# Paper outline (Goldilocks workshop, ICLR 2027; 4 pages; due 2027-02-01)

Working notes for writing. Every number comes from `CLAIMS.md`, which cites the analysis outputs. Check the
call for papers yourself: whether references and the appendix count toward 4 pages, anonymity rules, and the
stated theme.

Working title: *"Just Right Depth: Every-Layer Answer Heads Make a Fixed Exit Hard to Beat"*.
Main message: simple beats learned.

## Abstract (~150 words)
- Problem: early exit in vision-language models usually needs a learned exit rule.
- What we did: an answer head at every layer of Qwen3-VL 2B and 8B; 10 eval sets; protocol fixed in advance.
- Findings: (1) a fixed cut at ~55% depth matches full accuracy; (2) the free margin rule beats it only below
  that depth; (3) a learned agreement head is never better than margin.
- Latency: under batching, adaptive exits lose most of their savings; the fixed cut is 19-42% faster.

## 1. Introduction (~0.6 page)
- Early exit saves compute; prior work adds learned exit heads and tuning. Is that needed?
- Setting: an answer head at every layer, so any layer can be the exit.
- Contributions (match CLAIMS.md 1-3 plus latency):
  1. Fixed cut at ~55% depth matches the full model (2B +0.1, 8B +0.2 points).
  2. Adaptive vs fixed at the same mean depth: margin wins by 3-5 points only below ~55%.
  3. No learned head needed: agreement is never better than margin; worse still with training-domain calibration.
  4. Measured latency at batch sizes 1/8/32.
- Rigor in one line: protocol fixed before the reruns, choices on dev rows only, results on test rows, 3 seeds,
  paired bootstrap CIs. (Answers the old "no seeds / no CIs / inconsistent tables" reviews.)

## 2. Setup (~0.8 page)
- Model: Qwen3-VL-2B (28 layers), 8B (36 layers); LoRA; answer head at every layer (FiLM probe), briefly.
- Training: 5-domain pool, 8,192 rows; 3 seeds (2B), 1 seed (8B).
- Eval: 10 sets (7 MMEB classification + Visual7W, ScienceQA, A-OKVQA), 1,000 rows each: 200 dev / 800 test.
  Same rows for every set (old paper: 1000 vs 800).
- Exit rules: fixed layer; margin (top-1 minus top-2 probability); max-prob; learned agreement head.
- Protocol box: "matches" = within 0.5 points; budgets 0.30-0.65 of depth; layer and thresholds from dev rows
  only; each adaptive rule compared with a fixed exit at the same mean depth (old review: different operating
  points); paired, set-stratified bootstrap, 2,000 resamples.

## 3. Results (~1.8 pages)
### 3.1 A fixed cut matches the full model
- **Fig. 1** (`fig1_depth.pdf`): (a) test accuracy by exit depth, 2B and 8B; (b) gap to full depth with CI bands,
  the +/-0.5 tolerance, and the dev-chosen layer (15/28, 20/36).
- **Table 1**: full depth, chosen layer, fixed - full [CI] for 2B, 8B, no_agreement.
- Caveats: no_agreement picked layer 14 and failed (-1.2); holds on average, not per set (one sentence on the
  exploratory perception vs reasoning pattern; it rests on ImageNet-A and ScienceQA).

### 3.2 Adaptive exits help only below the plateau
- **Fig. 2** (`fig2_matched_depth.pdf`): gain over a fixed exit at the same mean depth, margin vs agreement,
  2B and 8B, with CIs. Margin +3 to +7 early, ~0 from ~55% depth. Max-prob: one sentence.

### 3.3 The learned agreement head is not needed
- Fig. 2 already shows it under dev calibration. **Table 2**: agreement gain - margin gain per budget,
  dev calibration vs training-domain calibration (-4 to -6 points there). no_agreement ablation: removing the
  head from training does not hurt margin. State openly that training-domain calibration is where the old
  paper's head did worst.

### 3.4 Measured latency
- **Table 3**: batch 1 and 32 x {2B A-OKVQA, 8B ImageNet-R}: full, fixed cut, margin, batch halt depth.
- Fixed cut saves 19-42% at every batch size. At batch 1 margin is faster but ~2 points less accurate. Under
  batching the halt depth erases margin's saving; it can be slower than full depth. Per-layer checking costs
  8-32%. Honest note: agreement halts batches earlier on ImageNet-R (faster) but is less accurate.

## 4. Related work (~0.3 page)
Early exit / adaptive depth; redundancy of later layers (ShortGPT; Gromov et al. 2024); middle-layer
representations (Skean et al. 2025); early exit for VLMs. Our angle: do learned exit rules beat simple
baselines at matched depth, with measured latency? **Verify every citation** (named from memory).

## 5. Limitations and conclusion (~0.3 page)
- One seed for 8B and no_agreement; one model family; multiple-choice/classification only (scoring
  candidates, not generation); latency on one GPU type and two sets; dev-chosen layer can land one early;
  per-dataset pattern is exploratory.
- Conclusion: with every-layer heads, use a fixed cut at ~55% depth for batched serving; use margin only
  under a very tight budget at batch 1.

## Appendix (if allowed)
Per-dataset table, full training-domain calibration tables, full latency table, protocol details.

## Old review complaints -> where they are answered
| Old complaint | Answer |
|---|---|
| Inconsistent numbers across tables | All numbers from one script on the rerun data |
| No seeds or CIs | 3 seeds (2B), bootstrap CIs everywhere |
| Rules compared at different operating points | Matched-depth comparisons (3.2, 3.3) |
| No measured latency or batch sizes | 3.4 |
| Weak training-domain calibration hidden | Reported openly (3.3) |
| Unequal eval rows | 800 test rows per set |
| Overclaimed scope | 5, scoped claims |

## Regenerating figures and tables
```
python early_exit_probe/analyze_goldilocks.py --runs_dir ../goldilocks_results/hub --download \
    --repo o-taco/early-exit-reruns --out ../goldilocks_results/analysis_full
python early_exit_probe/make_goldilocks_figures.py --runs_dir ../goldilocks_results/hub \
    --analysis ../goldilocks_results/analysis_full/analysis.json --out ../goldilocks_results/figures \
    --bounds ../goldilocks_results/exit_bounds/exit_bounds.json
python early_exit_probe/exit_bounds.py --runs_dir ../goldilocks_results/hub --out ../goldilocks_results/exit_bounds
python early_exit_probe/make_paper_tables.py \
    --analysis ../goldilocks_results/analysis_full/analysis.json --out ../goldilocks_results/tables \
    --bounds ../goldilocks_results/exit_bounds/exit_bounds.json
```
(Run exit_bounds.py before the figure and table scripts that read its output.)
Tables: `table2_calibration.tex` (3.3), `table3_latency.tex` (3.4), `table4_headroom.tex` (oracle headroom), `tableA_latency_full.tex` (appendix). Fig. 2 now has (c) batch halt depth, plus patience and the oracle in (a, b).
LaTeX needs `\usepackage{booktabs}`.
