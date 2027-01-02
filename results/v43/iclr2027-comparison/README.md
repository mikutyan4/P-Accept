# ICLR 2027 comparison

The top left panel shows mean P(Accept) by the recorded submission outcome. The top right panel compares how well two methods rank the **same 55 papers**. Both use GPT-6.3 Astra at medium effort with blinded text.

| Method | AUC | Credit across 726 pairs |
|---|---:|---:|
| Direct GPT | 0.680 | 493.5 |
| P-Accept | 0.706 | 512.5 |

A pair earns one point when the accepted paper ranks higher, half for a tie. The difference was +0.026 with a paired 95% bootstrap interval of −0.10 to +0.15. This sample leaves the ordering of the methods uncertain.

## Sample

- The 55 papers are the first 11 complete blocks from a previously analyzed 60-paper run. Each block contains two rejects, two ordinary accepts and one full-score accept. These full-score papers serve as **proxy orals**. The five papers in the last block are outside this comparison. P-Accept scored 0.686 AUC across all 60.
- We added nine withdrawals and three desk rejections from the same year's audited text archive, using the original ICLR 2025 chart's 3:1 ratio for these two categories. We sorted eligible papers within each group by a fixed hash before scoring, excluding duplicate texts and the original targets and peers. We used the first three complete blocks of four. The remaining subscription quota was insufficient for a fourth block at the observed cost, so we stopped scheduling further calls and excluded the unfinished block. The full sample is stratified and does not estimate conference prevalence.
- Withdrawals have no accept/reject verdict. Desk rejections may reflect administrative checks. Both groups appear only in the descriptive panel. Blank Direct GPT cells mean the method was not run for that paper. These scores describe the manuscripts without applying any desk penalty. With only three desk rejections, their mean is especially sensitive to individual papers.

## Scoring

**P-Accept** used ten matched accepted ICLR 2027 peers per paper, Save mode, a single blind shuffle, six ranking dimensions and targeted lookups in blinded appendices. The report probability uses the archived 04d6f6d ranking pipeline with the d46c72f prior correction (0.330256), equal weights and the same consensus transformation for every tier.

**Direct GPT** received one blinded manuscript per call with its available appendix and a 33% prior. It had no peers, reviews, tools or P-Accept outputs. See [the prompt](direct_gpt.json). This compares the two workflows at different inference budgets.

**Human benchmarks** come from the archived Bal-55 simulations based on 170 reviews. The [two estimates](modeled_reviewers.csv) use discrete 1–4 scores or continuous scores for one independent reviewer and a committee averaging 3.1 reviews per paper. The ranges reflect the scoring assumption. They are separate from the bootstrap interval above.

## Reproduce the comparison

Run the following from the repository root with NumPy installed.

```sh
python experiments/check_v43_comparison.py
```

The script reads [anonymized paper scores](scores.csv), resamples paired papers within each reviewed tier 20,000 times, and checks the numbers in both README figures. The bootstrap holds model outputs and peer panels fixed. Human estimates are supplied as aggregate inputs.
