# Stage 1 experiment · ICLR 2027

> **Archived trial.** The revised runs below tested both removing C3 and comparing original openings. The current workflow keeps C3 disabled and uses the earlier dossier-based clarity ranking. Cost and accuracy figures below describe the trial. Agreement with human readers on writing clarity remains unverified.

**Decision for review.** Keep this as a development trial. Removing C3 lowers the visible token estimate substantially. We cannot rule out worse predictions. Treat opening edits as writing suggestions and review desk findings by hand.

[Visual report, standalone HTML](stage1-review.html) · [Aggregate data](summary.json) · [Desk policies and instructions](../../docs/submission-checks.md)

## What changed

| Save mode, 10 references and one shuffle | Previous | Revised |
|---|---:|---:|
| Manuscript assessments | 11 | 11 |
| Independent rankings | 6 | 6 |
| Candidate challenges and responses | 2 | 2 |
| Head-to-head judgments | 6 | 0 |
| Model calls per paper, excluding retries | 25 | 19 |
| Estimated visible tokens per paper | 885,376 | 663,316 |

Estimates count visible UTF-8 text with o200k_base, including the evaluator wrapper and JSON-serialized responses. On 46 text-only Save runs C3 accounted for 232,071 tokens per paper. Adding openings and edits increased the clarity call by 9,227 tokens. An earlier change to the experimental-evidence prompt added another 784. The net reduction was 25.08%. This does not measure quota charges, hidden reasoning, cached tokens, retry cost or PDF image cost.

## Acceptance forecasts

The original and revised forecasts use the same 46 submissions (15 accepts) in the two previously analyzed groups. We used the single-shot probability against public binary outcomes, with the original prior. Brier error is mean squared probability error. Smaller is better.

| Group | Archived fused | Archived listwise | Revised branch | Change from fused, 95% paired interval |
|---|---:|---:|---:|---:|
| Calibration, 23 | 0.1846 | 0.2051 | 0.2062 | +0.0216 [−0.0063, +0.0509] |
| Follow-up, 23 | 0.1960 | 0.1963 | 0.1963 | +0.0003 [−0.0312, +0.0316] |
| Combined, 46 | 0.1903 | 0.2007 | 0.2012 | +0.0110 [−0.0105, +0.0326] |

The middle column isolates dropping C3. The last forecast includes the previously changed experimental-scale comparison. That ranking changed for 22 candidates. Combined ROC AUC was 0.731, 0.725 and 0.723, respectively. Intervals use 20,000 paired paper resamples with replacement and percentile endpoints. They do not account for reuse of related peers. There was no prespecified noninferiority margin. These small, previously inspected groups cannot establish equivalent accuracy.

## Can the model see the writing?

We used blinded original openings, up to 4,000 characters apiece. The prompt asks about the problem, motivation, contribution, transitions, method intuition and economy of expression. All papers receive the same instructions. The default probability omits the clarity rank, while the six-axis chart retains clarity and veto resistance. The technical response can inform severity in the report.

The first three calibration controls were reused to check the setup. All three wordier versions and two reordered versions fell relative to an unchanged repeat. The earlier summary-based test detected no movements in its six edited cases. The new test fixed the original dossier to isolate access to actual prose. After freezing the prompt we used the same procedure on all 22 eligible follow-up abstracts. One failed the mechanical edit criteria.

| Comparison | Rank worsened | Tie | Improved | Mean loss of places, 95% paired interval |
|---|---:|---:|---:|---:|
| Unchanged repeat vs original | 2 | 20 | 0 | 0.14 [0.00, 0.36] |
| Filler vs repeat | 21 | 1 | 0 | 6.68 [5.45, 7.82] |
| Reordered vs repeat | 17 | 5 | 0 | 4.64 [3.27, 5.95] |

The filler test inserts removable introductory phrases into at least two sentences. The order test interleaves sentence positions by placing even-numbered sentences first and odd-numbered sentences second. Each original sentence is preserved. These edits can change meaning through context or push text past the excerpt boundary. They test conspicuous disruptions. We did not validate the usefulness of the suggested edits with human authors.

**Ceiling effect.** Original 2027 submissions placed first against ten accepted 2026 peers in 35/46 new comparisons and 16/46 old comparisons. Spearman correlation of clarity with human presentation scores was −0.096 after and +0.012 before. A first-place result gives little assurance of excellent writing.

**Exploratory follow-up.** Two seeded regroupings into four sets of eleven compared only 2027 submissions. Mean rank across the two shuffled groups was oriented so higher means clearer. For 44 earlier papers with dossiers, between-round correlation was 0.825 and correlation with human presentation was 0.104. For 44 additional blinded openings without dossiers, those correlations were 0.895 and 0.294. Different inputs, group composition and samples prevent attributing the change to any one cause. Neither comparison validates the interpretation of an absolute clarity percentile.

## Checks and reproducibility

- The revision reused the exact 11 assessments, four unchanged ranking prompts, one challenge and one evidence response per original. This is 782 reused results. The branch already contained a different experimental-evidence criterion, so we ran that comparison separately. Cache-only replay verified all 46 candidate and peer assignments, unchanged rankings, both verification records and archived listwise scores when restoring the archived experimental ordering.
- All new paper calls used GPT-6.3 Astra at medium effort with tools and web search disabled. No labels entered prompts. We saved 121 direct clarity calls (46 originals plus 75 controls), 46 experimental-evidence calls and 16 exploratory group calls. The additional 44 papers were the next positions in the frozen follow-up split. Previously studied cases are follow-ups, not an untouched final test.
- [Synthetic submission checks](../../tests/test_submission_checks.py) matched their expected status in 28/28 targeted cases. An independent reading of the same rules and synthetic examples by Astra Medium, grouped into two calls without expected answers, agreed on all 28. The breakdown was 12 ACL, 10 ICML and two each for ICLR, CVPR and NeurIPS. The deterministic checker runs without a model. This does not measure real submission sensitivity or false positives.
- In [summary.json](summary.json), groups use the original split names. The three forecast keys are `primary`, `listwise` and `current`. Each `delta` is the mean paired Brier difference from the archive and two interval endpoints. Each `drop` is a mean rank change and its two endpoints. The `first` and `rho` pairs list dossier-only and direct clarity in that order. Manuscripts, account details and private model records are excluded.
- Run `python -m pytest tests/test_submission_checks.py tests/test_v41_redesign.py` to verify rule and orchestration behavior. Historical checkpoints are required to reproduce the empirical results. The next validation should define an acceptable error increase in advance and evaluate unseen submissions, naturally occurring revisions and real desk outcomes.
