# ICLR 2027 decision check

**The earlier ranking performance did not carry over to the fresh sample.** On 52 fresh submissions, the accepted paper scored higher in 50.8% of accepted–rejected pairs, counting ties as half. The 95% bootstrap interval for that rate was 34.5% to 66.5%. We used the probability of a single review outcome (`p_single_shot`) because each submission has one recorded decision.

| Run | Accepted | Mean forecast | AUC (95% interval) | Brier | Constant Brier | Rating correlation |
|---|---:|---:|---:|---:|---:|---:|
| Original v4.1 | 9/23 | 35.2% | 0.762 (0.529–0.937) | 0.196 | 0.253 | 0.565 |
| v4.3 replay, same papers | 9/23 | 41.7% | 0.754 (0.523–0.932) | 0.196 | 0.253 | 0.563 |
| v4.3 fresh | 15/52 | 42.3% | 0.508 (0.345–0.665) | 0.263 | 0.206 | 0.141 |
| v4.3 combined | 24/75 | 42.1% | 0.592 (0.458–0.720) | 0.243 | 0.220 | 0.274 |

The fresh forecasts averaged 42.3%, compared with 15/52 accepted (28.8%). The model’s Brier error exceeded the constant baseline by 0.058 on these papers (paired 95% interval −0.010 to +0.129). The intervals include both chance ranking and zero improvement in Brier error. These data provide little support for relying on the individual probabilities.

AUC measures ranking, with 0.5 for chance and 1 for perfect ordering. Brier is mean squared probability error, so lower is better. The constant prediction of 27.1% comes from the 23 separate calibration cases, using (6 + 0.5) / (23 + 1). Rating correlation is Spearman’s correlation with the mean reviewer score. [Aggregate results and intervals](../results/v43/iclr2027.json) include the paired difference in Brier score.

## What the rows mean

- **Original** records the archived GPT-6.3 Astra Medium predictions, including the six C3 pairwise verdicts.
- **Replay** uses the same 23 papers and peer assignments. We recomputed v4.3 scores from matching cached outputs, including the updated experimental-scale assessment. C1 and C2 remain. Because multiple changes occurred, the replay cannot isolate the effect of C3.
- **Fresh** covers previously unused cases from the frozen test split. This is the independent check on scoring.
- **Combined** counts each submission once, using the replay for the first 23. Those cases informed earlier development, so use the fresh row to judge generalization.

## How we ran it

1. We drew from archived ICLR 2027 submissions with usable blinded text and an accept or reject outcome. We kept withdrawals and desk rejections outside the test. We deduplicated manuscripts and divided them into a pilot and separate calibration and test sets. Blocks of 100 reflected the outcome mix of the eligible archive. The order within each block was fixed by a hash.
2. We reserved test positions 0–22 for the original cohort. We skipped positions 23–66 used in earlier experiments and continued from position 67. Only completed predictions count. Collection stopped for the quota reserve before we joined outcomes. We completed positions 67–118, including two successful retries. We excluded one partial case. No completed case failed the protocol checks.
3. Each draft faced ten topic-matched accepted ICLR 2026 papers from the same frozen pool of 2,609 eligible texts. We retained the earlier title-and-abstract TF-IDF matcher for comparability. The [new search has its own evaluation](peer-search.md).
4. We checked manuscript hashes, anonymous slots and blinding, masked calendar years and excluded reviewer text, decisions and source identifiers from the judging inputs. GPT-6.3 Astra ran at medium effort in Save mode, Stage 1 only, with one shuffle and no vision. We checkpointed each step and kept the original scoring parameters fixed.
5. We joined outcomes after collection and resampled submissions 1,000 times with replacement (seed 20261226). Intervals use the 2.5th and 97.5th percentiles. AUC omits resamples containing only one outcome. Repeated peer papers can make the uncertainty larger than these intervals suggest.

These results describe this text-only sample. They do not establish performance for the full PDF workflow, ICML, ACL or the new comparison defaults. We reproduced all 75 v4.3 forecasts from the checkpoints without model calls and verified the mapping from each anonymous submission to its recorded decision. The check of whether the reviewer ranks higher-tier peers above lower-tier peers passed on 11 fresh cases, warned on three and lacked contrasting tiers on 38. We kept all 52 in the analysis.
