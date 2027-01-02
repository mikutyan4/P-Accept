# Prompt Templates (`v4_1` Active Suite)

This directory stores the prompt templates loaded by [`src/p_accept/rubric.py`](../src/p_accept/rubric.py) and [`src/p_accept/ranking.py`](../src/p_accept/ranking.py). Only the scoreless, physically decoupled **`v4_1`** prompt suite (`--pipeline v2 --prompt-version auto|v4_1`) is active at the CLI entrypoint.

## Active `v4_1` Prompt Suite

| File | Stage | Role |
| :--- | :---: | :--- |
| [`v41_stage_a_system.md`](v41_stage_a_system.md) | Stage A | Extracts a scoreless factual skeleton (soft overridable `routing_hypotheses`, Q1–Q4 epistemic lenses, P1–P3 counterfactuals, and 6-state + orthogonal `impact` evidence gaps). |
| [`v41_stage_a_user.md`](v41_stage_a_user.md) | Stage A | JSON schema and anonymized `{paper_text}` template with zero numeric ratings. |
| [`v41_stage_b_value_system.md`](v41_stage_b_value_system.md) | Stage B | Isolated **Value (`V | H=1`)** system prompt ranking `novelty` under conditional validity. |
| [`v41_stage_b_credibility_system.md`](v41_stage_b_credibility_system.md) | Stage B | Isolated **Credibility (`H`)** system prompt ranking `methodology`, `experiments`, `clarity`, and `veto_resistance`. |
| [`v41_stage_b_overall_system.md`](v41_stage_b_overall_system.md) | Stage B | Isolated **Overall** ranking system prompt without numeric relative scores. |
| [`v41_stage_c_user.md`](v41_stage_c_user.md) | Legacy replay only | Shared user template for scoreless `E[H * Delta V]` swapped (`A/B` and `B/A`) binary duels. |
| [`v41_stage_c_prosecutor_system.md`](v41_stage_c_prosecutor_system.md) | Stage C | **C1 Blind Prosecutor** raising targeted claim-challenge charges when conflict triggers fire. |
| [`v41_stage_c_defender_system.md`](v41_stage_c_defender_system.md) | Stage C | **C2 Evidence-Bound Defender** auditing charges under the strict `contradicted + thesis_fatal` invariant. |
| [`v41_stage_c_judge_system.md`](v41_stage_c_judge_system.md) | Legacy replay only | **C3 Judge** adjudicating isolated pairwise duels using reconciled findings. |

Run the active pipeline with:

```bash
p-accept evaluate --candidate draft.pdf --venue ICLR --year 2027 --out report.pdf
```

> [!NOTE]
> Legacy templates (`rubric_*.md`, `novelty_*.md`, `five_dimensions_*.md`, and `ruler_*.md`) remain in this directory for packaged-resource and regression tests. Legacy CLI routes (`--pipeline v1`, `v3_full_veto`, `v4_rubric`, `v4_ruler`, and `p-accept rubric`) are closed.

## Call for Community Specimens

Calibration quality depends on hard edge-case specimens. If you encounter:
- **False-negative original work** (such as dense theory papers, single-seed heavy-compute runs, or diagnostic studies misclassified by automated reviewers), or
- **False-positive auto-slop** (such as formula-heavy or table-stuffed manuscripts with polished exposition yet weak scientific contribution),

please **open a GitHub Issue** with anonymized metadata and venue outcomes so we can expand the benchmark suite.
