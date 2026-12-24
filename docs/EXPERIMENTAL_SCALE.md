# Overfitting warning on the review card

This experimental v4.1 report indicator asks whether reported experiments are small compared with related papers. A warning cannot establish optimization against P-Accept, statistical overfitting, or AI authorship. Compact models and tightly scoped studies can legitimately trigger it.

The check reuses the primary evaluator’s existing Stage 1 descriptions and blinded texts. It makes no new model calls and changes no prompts, rankings, calibration, or verdicts. Markdown and both PDF renderers display the level. The JSON field `overfitting_warning.comparisons` records the candidate count, peer count, minimum, median, and level for each supported unit.

## Provisional thresholds

Only empirical and hybrid papers are eligible. Research areas must match after common terms are removed or share at least two remaining terms. Each unit needs three related papers reporting that unit. The largest supported count per paper and unit enters the comparison.

| Level | Candidate count for a given unit |
| --- | --- |
| High | At most one quarter of the peer median and strictly below every peer |
| Moderate | At most half of the peer median, unless High applies |
| Low | Above half of the peer median |

The highest warning across eligible units appears on page one. When no comparison qualifies, the field is null and the report omits the line. Older reports and page-limit rejections also omit it. Missing evidence never defaults to Low.

## Limitations

The extractor looks for explicit English counts of datasets, tasks, benchmarks, environments, queries, corpora, domains, tokens, windows, time points and model parameters. It skips common baseline and future-work descriptions. Counts must occur in the blinded source. For abbreviated parameter counts a matching quantity alone suffices because tables often separate column headers from values.

Matching words and units cannot fully establish task equivalence or distinguish every baseline, simulation, efficiency target or data split. Check the compared quantities before acting on an alert. The thresholds have not been calibrated against reader judgments.
