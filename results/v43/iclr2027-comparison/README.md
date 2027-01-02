# ICLR 2027 comparison

The same 33 accepted papers appear in both comparisons. We give a pair one point if the accepted paper scores higher and half a point for a tie.

| Comparison | Papers | Credit | AUC |
|---|---:|---:|---:|
| Accept vs. reject | 55 | 512.5 / 726 | 0.706 |
| Accept vs. reject or withdrawal | 64 | 745 / 1,023 | 0.728 |
| Full-score accept vs. reject | 33 | 193 / 242 | 0.798 |

The nine withdrawals contribute 232.5 points across 297 additional pairs. No prediction changed. Authors can withdraw for many reasons, so the expanded AUC measures separation from the combined group. Only the 55 reviewed submissions have decision labels and ratings for the human comparison.

## What went into the figure?

- The 55 reviewed papers come from the first 11 complete blocks of a previously analyzed run. Each block contains two rejects, two other accepts and one full-score accept. We call the latter **proxy orals** because presentation status was unconfirmed. The original 60-paper run, including the final block, scored 0.686 AUC.
- We drew nine withdrawals from the same year's audited archive using a fixed hash order, excluding duplicates and existing targets and peers. The figure excludes three administrative rejections. The group sizes reflect the study design. They cannot estimate conference prevalence.
- P-Accept used GPT-6.3 Astra Medium, blinded text, Save mode, ten accepted ICLR 2027 peers per submission, one shuffle and six dimension rankings. The score uses the 04d6f6d pipeline with the d46c72f prior correction (0.330256), equal weights and the same consensus transformation throughout. This study used targeted appendix lookups and omitted Stage C. The README token budget is a planning scenario for the product, separate from this experiment.
- The bar scale ends at 60% to make the four means easier to compare. Individual probabilities still range from 0% to 100%.
- The [modeled benchmarks](modeled_reviewers.csv) come from the archived Bal-55 simulation using 170 official ratings, a noise ratio of 4.21 and an average of 3.1 reviews per paper. Range endpoints represent discrete 1–4 scoring and continuous scoring. They are not confidence intervals. The correlation is Spearman’s ρ with mean reviewer scores on the 55 reviewed papers.

## Reproduce the numbers

Run from the repository root with the project dependencies installed.

```sh
python experiments/check_v43_comparison.py
```

The script recomputes the means, AUCs and rating correlation from [anonymized scores](scores.csv) and checks both SVGs. The human simulations are aggregate inputs. A blank mean rating identifies a withdrawal with no rating used in this comparison.
