# How to read the benchmark figure

[简体中文](README_CN.md)

- **ICLR 2027 outcomes (0.73 AUC).** The 64 papers include nine withdrawals. Each bar shows the group’s mean competitiveness score on a 0–100 scale with T = 0.6. Proxy orals were accepted papers with unanimous full scores. Official presentation status was unconfirmed.
- **ICLR 2027 comparison (0.71 AUC).** This comparison uses only the 55 reviewed papers. The reviewer and committee ranges come from [simulations](modeled_reviewers.csv) based on 170 ratings. Each endpoint represents a different scoring method.
- **Model agreement (0.937).** In v4.1, Sol and Astra ranked the same 60 ICLR 2025 papers. Spearman’s ρ measures how closely their rankings agree. Each dot represents one paper.
- **Proxy oral vs. reject (0.80 AUC).** Of the 55 reviewed papers, this panel compares the 11 unanimous full-score accepts with the 22 rejects. P-Accept ranked the proxy oral higher in 193 of 242 pairs. Direct GPT won 203 pairs and tied two, giving it 204 points and 0.84 AUC.

[Earlier v4.1 results](../../v41/v41_cv_summary.json) · [Study summaries](../../../RESULTS.md)

## ICLR 2027 comparison

The first two comparisons include all 33 accepted papers. We give a pair one point if the accepted paper scores higher and half a point for a tie.

| Comparison | Papers | Credit | AUC |
|---|---:|---:|---:|
| Accept vs. reject | 55 | 512.5 / 726 | 0.706 |
| Accept vs. reject or withdrawal | 64 | 745 / 1,023 | 0.728 |
| Full-score accept vs. reject | 33 | 193 / 242 | 0.798 |

The nine withdrawals contribute 232.5 points across 297 additional pairs. No prediction changed. Authors can withdraw for many reasons, so the expanded AUC measures separation from the combined group. Only the 55 reviewed submissions have decision labels and ratings for the human comparison.

## Direct GPT comparison

Both workflows used GPT-6.3 Astra at medium effort. [Direct GPT](direct_gpt.csv) estimated acceptance in one call per blinded manuscript, including the available appendix, with a 33% prior. It saw no peers or reviewer data. [P-Accept](scores.csv) used ten peers and more inference per paper.

On the **55 reviewed papers**, P-Accept scored 0.706 AUC and Direct GPT scored 0.680. The order reversed on **proxy orals vs. rejects**, which excludes 22 other accepted papers. Comparing the 11 proxy orals with **all 44 remaining papers** gives 0.713 and 0.811 respectively.

The estimated differences are uncertain. For P-Accept minus Direct GPT, paired 95% bootstrap intervals were −0.105 to +0.153 on the 55-paper acceptance comparison and −0.200 to +0.091 on proxy orals vs. rejects. Both include zero. We resampled papers within each class 20,000 times with seed 27, using the same draws for both workflows.

## Scores and sample sizes

| Outcome | Papers | Original mean P(Accept) | Mean display score (0–100) |
|---|---:|---:|---:|
| Withdrawn | 9 | 19.4% | 17.2 |
| Rejected | 22 | 27.3% | 27.3 |
| Other accept | 22 | 39.4% | 41.6 |
| Proxy oral | 11 | 49.6% | 57.0 |

We chose **T = 0.6** after inspecting the results to spread out the bars. P-Accept now displays this as a competitiveness score out of 100. The score does not affect the verdict. Use the original [paper probabilities](scores.csv) for forecasts.

For each paper, take its original probability `p` and the prior `b = 0.330256`. Compute `100 × sigmoid(logit(b) + (logit(p) − logit(b)) / 0.6)` before averaging within each group. This preserves all 2,016 pairwise orderings, including ties under the benchmark tolerance. The figure rounds only the final group means. Its bar axis runs from 0 to 60 points.

Treating the transformed scores as probabilities would increase the Brier score from 0.205 to 0.232 and log loss from 0.591 to 0.678 on reviewed papers, weighting accepts and rejects to the study prior. Lower is better for both. The production estimates, AUCs and correlation calculations still use the original probabilities.

## What went into the figure?

- The 55 reviewed papers come from the first 11 complete blocks of a previously analyzed run. Each block contains two rejects, two other accepts and one full-score accept. We call the latter **proxy orals** because presentation status was unconfirmed. The original 60-paper run, including the final block, scored 0.686 AUC.
- We drew nine withdrawals from the same year's audited archive using a fixed hash order, excluding duplicates and existing targets and peers. The figure excludes three administrative rejections. The group sizes reflect the study design. They cannot estimate conference prevalence.
- P-Accept used GPT-6.3 Astra Medium, blinded text, Save mode, ten accepted ICLR 2027 peers per submission, one shuffle and six dimension rankings. The score uses the 04d6f6d pipeline with the d46c72f prior correction (0.330256), equal weights and the same consensus transformation throughout. This study used targeted appendix lookups and omitted Stage C. The README token budget is a planning scenario for the product, separate from this experiment.
- The [modeled benchmarks](modeled_reviewers.csv) come from the archived Bal-55 simulation using 170 official ratings, a noise ratio of 4.21 and an average of 3.1 reviews per paper. Range endpoints represent discrete 1–4 scoring and continuous scoring. They are not confidence intervals. The correlation is Spearman’s ρ with mean reviewer scores on the 55 reviewed papers.

## Reproduce the numbers

Run from the repository root with the project dependencies installed.

```sh
python experiments/check_v43_comparison.py
```

The script matches the [Direct GPT scores](direct_gpt.csv) by case ID, recomputes the paired intervals, means, AUCs and rating correlation from [anonymized scores](scores.csv) and checks both SVGs. The human simulations are aggregate inputs. A blank mean rating identifies a withdrawal with no rating used in this comparison.
