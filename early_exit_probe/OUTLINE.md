# Paper outline (Goldilocks workshop, ICLR 2027, main track, due 2027-02-01)

Numbers come from `CLAIMS.md` and the generated tables. If they change, regenerate; never hand-edit.

- **Format:** full paper, up to 8 pages; aim for 6-7. Short paper is 3-5 pages.
- **Write first:** everything marked **[CORE]**, about 5 pages. This can be submitted as a short paper.
- **Then add:** everything marked **[EXTRA]**, about 1.5-2 pages.
- **Working title:** *Just Right Depth: Every-Layer Answer Heads Make a Fixed Exit Hard to Beat*

**The question:** is it worth choosing an exit layer separately for each question, or is one fixed layer enough?

**The answer:** one fixed layer at about 55% of depth matches the full model on average. Adapting per question
helps only at shallower depths, and there a simple margin rule beats our learned exit head.

| Section | Pages |
|---|---|
| Abstract | 0.2 |
| 1. Introduction | 0.8 |
| 2. Related work | 0.6 |
| 3. Methodology | 1.1 |
| 4. Experiments | 0.9 |
| 5. Results | 2.7 |
| 6. Limitations and conclusion | 0.5 |
| **Total** | **6.8** |

---

## Abstract [CORE]
One or two sentences each:
1. **Problem:** early exit saves compute by stopping at a middle layer, but it needs a rule for when to stop.
2. **Goldilocks statement:** "This paper investigates early exit in vision-language models, with a focus on
   allocation: whether choosing an exit layer separately for each question beats using one fixed exit layer for
   all questions."
3. **What we did:** put a shared answer head after every layer of Qwen3-VL 2B and 8B, and compared exit rules at
   the same average depth on 10 datasets.
4. **Findings:** the fixed exit matches full depth on average at about 55% of the layers; margin beats a fixed
   exit only at shallower depths; the learned head never beats margin.
5. **Speed:** the fixed exit cuts GPU time per question by 19-42%, and batching removes much of margin's saving.

## 1. Introduction [CORE]
- **Paragraph 1, the problem:** vision-language models run every layer for every question, even easy ones.
- **Paragraph 2, the gap:** adaptive exits add a rule, and sometimes a trained head. They should be compared
  with a simple fixed exit at the same average depth.
- **Paragraph 3, what we do:** answer heads at every layer, so any layer can be the exit.
- **Paragraph 4, contributions:**
  1. A fixed exit at about 55% of depth matches full depth on average (2B +0.1 points, 8B +0.2).
  2. At matched depth, margin beats a fixed exit by about 3-5 points at 30-40% of depth, with no clear gain from
     about 55%.
  3. Our learned agreement head never beats margin at matched depth.
  4. Measured GPU time at batch sizes 1, 8 and 32 shows when the savings are real.
- Optional motivation: agents call models many times, so wasted layers add up. We do not test agents.

## 2. Related work [CORE]
End each paragraph with how this paper differs. Check that every citation exists and says what we claim.
- **Early exit:** DeeBERT, PABEE, Confident Adaptive Transformers, CALM, Fast yet Safe. *We test whether adapting
  beats a fixed exit at the same depth.*
- **Early exit in multimodal models:** MuE, MobiVQA, DEED. *We score a given set of choices and measure batched
  GPU time.*
- **Later layers being redundant:** ShortGPT, Gromov et al., Skean et al. *Already known, so do not claim it as
  new. We link it to when adaptive exits stop helping.*
- **Scoring choices and probing layers:** VLM2Vec, Belinkov, Tao et al. *We score all choices in one pass.*

The first, second and fourth groups can start from the "Easy and Efficient" bibliography. The third is not in
either old paper. Do not cite the rejected papers unless they are public; if they are, use the third person.

## 3. Methodology [CORE]
How the system works. Open by saying that the parts are not new and the contribution is the comparison.

**Figure 1: `fig_method.pdf`.** State in the caption that the adaptive exit positions are illustrative.

### 3.1 An answer at every layer
- The image, question and all choices go into one prompt.
- For each choice, take the hidden state at its last token and join it with the same state for the last choice,
  which has seen all the options.
- One small shared MLP, told the layer number (FiLM), scores each choice. The top score is that layer's answer.

### 3.2 Training
- The base model is frozen. We train LoRA adapters in the decoder, the MLP and its two heads.
- **Answer head:** learns the correct answer at every layer.
- **Agreement head:** learns whether a layer's answer matches the final layer's. This is not the same as being
  correct.
- The two heads learn from separate training rows.

### 3.3 Exit rules
| Rule | Stops when | Extra trained head? |
|---|---|---|
| Fixed | it reaches one preset layer | no |
| Margin | top probability minus second probability passes a threshold | no |
| Agreement | the agreement head's probability passes a threshold | yes |

- Fixed layer: the earliest one within 0.5 points of full depth on the dev rows.
- Adaptive thresholds: set per layer, so that enough of the questions exiting there already have the final
  layer's answer. Raising or lowering that target changes the average depth.

## 4. Experiments [CORE]
How we tested it. No results here.

- **Models:** Qwen3-VL-2B (28 layers, 3 seeds) and 8B (36 layers, 1 seed).
- **Training data:** 8,192 rows from A-OKVQA, CUB-200, ScienceQA, ImageNet and iNaturalist.
- **Evaluation data:** 10 sets, 1,000 rows each, split into 200 dev and 800 test.
  - Classification: N24News, HatefulMemes, VOC2007, ImageNet-A, ImageNet-R, ObjectNet, Country211
  - Question answering: A-OKVQA, Visual7W, ScienceQA
  - Say openly that A-OKVQA and ScienceQA are also training sources. Training uses their train splits;
    evaluation uses A-OKVQA validation and ScienceQA test.
- **Choices:** exit layers and thresholds come from dev rows, and scores from test rows.
- **Matched depth:** compare each adaptive rule with a fixed exit at the same average depth. Otherwise a rule can
  look better just because it uses more layers.
- **"Matches full depth":** the whole 95% confidence interval is above -0.5 points.
- **Confidence intervals:** paired bootstrap over test questions, 2,000 resamples. They do not cover differences
  between training runs.
- **Ablation:** 2B trained without the agreement loss, 1 seed.
- **Latency:** one A100 80GB PCIe, A-OKVQA (4 choices) and ImageNet-R (200 choices), 64 questions each, 3 passes,
  batch sizes 1, 8 and 32.
- **Timeline to state:** the main protocol was fixed before the reruns. Oracle, patience and per-dataset
  analyses were added later.

## 5. Results

### 5.1 A fixed exit matches full depth on average [CORE]
**Figure 2: `fig1_depth.pdf`. Table 1: `analysis_full/table_fixed_layer.tex`** (drop its post hoc last column).

| Model | Full | Fixed layer | Fixed minus full |
|---|---|---|---|
| 2B | 67.8 | 15/28 | +0.1 [-0.4, +0.7] |
| 8B | 70.9 | 20/36 | +0.2 [-0.3, +0.8] |
| 2B, no agreement loss | 68.1 | 14/28 | **-1.2 [-2.1, -0.5], fails** |

- Accuracy climbs, then flattens. This is the saturation part of the paper.
- Report the failure: 200 dev rows per set can pick a layer slightly too early.

### 5.2 Adapting helps only at shallower depths [CORE]
**Figure 3: `fig2_matched_depth.pdf`, panels (a) and (b).** Gain over a fixed exit at the same average depth:

| Depth budget | 2B margin | 2B agreement | 8B margin | 8B agreement |
|---|---|---|---|---|
| 30% | +3.3 | +0.6 | +4.9 | +2.2 |
| 40% | +3.9 | +2.2 | +4.8 | +3.6 |
| 50% | +0.7 | -0.3 | +1.3 | +0.2 |
| 60% | -0.1 | -0.7 | -0.2* | -0.3 |

\* Budget not matched within 0.5 layers on dev rows.

- Do not write "fixed always wins". Margin clearly wins at shallow depths.
- Explain why: once accuracy is flat, there is little left for a better exit rule to gain.

### 5.3 The learned head does not beat margin [CORE]
- Agreement trails margin by 2.6, 1.7, 1.0 and 0.5 points at the four budgets on 2B, and by 2.7, 1.3 and 1.1 at
  the first three on 8B. At 60% on 8B there is no clear difference.
- Training without the agreement loss does not clearly hurt margin at any of the four budgets (1 seed).
- Claim only that **our** learned head is not needed, not that every learned head is useless.

### 5.4 Speed depends on batch size [CORE]
**Table 2: `table3_latency.tex`. Figure 3, panel (c).**
- The fixed exit is 19-42% faster than full depth in every setting tested.
- **Batch size 1 is mixed.** At the 40% budget, margin is faster than the fixed exit on ImageNet-R (8B: 51.5 vs
  90.5 ms) but slower on A-OKVQA (8B: 35.8 vs 34.1 ms). It is also about 2 points less accurate overall.
- **At batch size 32, the fixed exit is faster than margin in all four model/dataset pairs.** A batch waits for its
  last question to exit. At the 50% budget, margin can even be slower than full depth.
- **Report this too:** on ImageNet-R at batch size 32 and the 40% budget, the agreement head is faster than the
  fixed exit (8B: 60.2 vs 71.1 ms), but less accurate overall (67.5 vs 71.1).

### 5.5 Setting exits without evaluation data [EXTRA]
**Table 3: `table2_calibration.tex`.** Layers and thresholds come from 2,000 held-out training-domain rows.
- The fixed exit still matches full depth: layer 16 on 2B (+0.3), layer 21 on 8B (+0.5).
- The agreement head falls further behind margin on 8B: -6.4 and -6.2 points at the 30% and 40% budgets.
- Say that thresholds move: the 50% budget on 2B gives an actual test depth of 11.9 layers, not 14.

### 5.6 How much better could an exit rule be? [EXTRA]
**Table 4: `table4_headroom.tex`.** Label as added after the protocol was fixed.
- **Oracle:** exits as soon as the answer will never change again. It needs the full model's answers, so it is a
  ceiling, not a usable method. It keeps full accuracy at average depth 9.5 of 28 (2B) and 12.3 of 36 (8B).
- So a better rule could still help at batch size 1. Neither of ours gets there.
- With static batches of 8 or more, even the oracle halts later than the fixed exit (2B: layer 20.2 vs 15).
- **Patience**, another rule with no trained head, is worse than margin at every matched budget.

### 5.7 The average hides differences between datasets [EXTRA, one short paragraph]
- At the fixed layer, ImageNet-A gains (2B +4.9, 8B +4.2) and ScienceQA loses (2B -2.4, 8B -3.4).
- Perception sets do better than reasoning sets by about 1.9 points, but this rests mainly on those two datasets.
- Call it exploratory. Full table in the appendix.

## 6. Limitations and conclusion [CORE]
**Limitations**
- One model family. One seed for 8B and for the ablation.
- Choosing from given answers only, not generating text.
- One learned head design.
- One GPU type, two latency datasets, and static batches. Serving that refills finished slots may differ.
- The match with full depth is an average, not a promise for each dataset.

**Conclusion**
- Try a fixed exit first: it is simple, and in our tests it kept average accuracy and saved time at every batch size.
- Consider margin when the depth budget is tight, some accuracy loss is acceptable and questions run one at a time.
- Compare any new exit rule with a fixed exit at the same depth, and measure batched time.

## Appendix
- Per-dataset results: `analysis_full/table_per_dataset.tex`, `dataset_layers/dataset_layers.md`
- Full latency: `tableA_latency_full.tex`
- Full calibration: `analysis_full/table_train_calibration_*.tex`
- Matched-depth tables with confidence intervals: `analysis_full/table_matched_depth_*.tex`
- Training settings, prompt format and row counts

---

## Writing order
1. Methodology and Figure 1
2. Experiments
3. Results 5.1-5.4
4. Related work
5. Introduction, limitations and conclusion
6. Abstract, last
7. The [EXTRA] sections

## Before submitting
- [ ] Do references and the appendix count toward the page limit?
- [ ] Is the workshop non-archival?
- [ ] Goldilocks statement is in the abstract or introduction
- [ ] No names, and no GitHub or Hugging Face links that show a username (PDF and any supplement)
- [ ] Every citation checked
- [ ] Every number matches the generated tables
- [ ] Any workshop or ICLR rule on disclosing AI use is followed

## Old review complaints and where they are answered
| Complaint | Answer |
|---|---|
| Numbers clash across tables | One analysis pipeline on the rerun data |
| No seeds or confidence intervals | Section 4: 3 seeds on 2B, intervals throughout |
| Rules compared at different depths | Sections 5.2-5.3: matched depth |
| No real latency or batch sizes | Section 5.4 |
| Agreement head is weak with training-data calibration | Section 5.5, reported openly |
| Different numbers of evaluation rows | Section 4: the same 800 test rows per set for every rule |
| Limited novelty | Section 3 says the contribution is the comparison |
| Claims too broad | Section 6 |

## Regenerating figures and tables
Run from the `VLM2Vec` folder, in this order:
```
python early_exit_probe/analyze_goldilocks.py --runs_dir ../goldilocks_results/hub --download \
    --repo o-taco/early-exit-reruns --out ../goldilocks_results/analysis_full
python early_exit_probe/exit_bounds.py --runs_dir ../goldilocks_results/hub --out ../goldilocks_results/exit_bounds
python early_exit_probe/make_goldilocks_figures.py --runs_dir ../goldilocks_results/hub \
    --analysis ../goldilocks_results/analysis_full/analysis.json --out ../goldilocks_results/figures \
    --bounds ../goldilocks_results/exit_bounds/exit_bounds.json
python early_exit_probe/make_paper_tables.py \
    --analysis ../goldilocks_results/analysis_full/analysis.json --out ../goldilocks_results/tables \
    --bounds ../goldilocks_results/exit_bounds/exit_bounds.json
python early_exit_probe/make_method_figure.py --out ../goldilocks_results/figures
```
Figures are in `goldilocks_results/figures`. `table2`-`table4` and `tableA` are in `goldilocks_results/tables`; paths
starting with `analysis_full/` or `dataset_layers/` are under `goldilocks_results`. File numbers do not match paper
numbers, so use LaTeX `\label` and `\ref`. LaTeX needs `\usepackage{booktabs}`.
