# P-Accept v4.1 Blinding Rules & Evaluation Prompt Specification

> **Active Route Policy:** Only `--pipeline v2 --prompt-version v4_1` (`auto` resolves to `v4_1`) is active at the CLI and Skill entrypoints. Legacy review routes (`--pipeline v1`, `v3_full_veto`, `v4_rubric`, `v4_ruler`, and standalone `p-accept rubric`) are closed.

## 1. Strict Zero-Leakage Blinding Rules (`src/p_accept/blind.py`)
Every manuscript (candidate and all $K$ prior-year accepted references) passes through identical sanitization before reaching any LLM:
- **Geometry-Aware PDF Extraction:** Removes page-1 proceedings banners and copyright boxes, plus top running headers (`y1 < 0.088 * height`) and bottom footers (`y0 > 0.915 * height`) on pages 2+, plus lines repeated across 3+ pages.
- **Identity & Metadata Stripping:** Strips PDF document metadata, title/author/affiliation/email preamble before `Abstract`, `Acknowledgments`, `Funding`, `Author Contributions`, and `References`. Scrubs verbatim titles and extracted author names.
- **Venue & Award Redaction:** Redacts conference names/acronyms (`ICLR`, `NeurIPS`, `ICML`, `ISCA`, `ASPLOS`, `MICRO`, `HPCA`, etc.), `Published as / Under review as`, `Best Paper`, `Oral`, `Spotlight`, `Artifact Evaluated`, `arXiv:XXXX.XXXXX`, DOIs, ISBNs, emails, and URLs (including line-wrapped URLs).
- **Appendix-Preserving Cohort Length Equalization:** `compute_equalized_cohort_budget(..., max_body_chars=70000, preserve_technical_appendix=True)` computes the cohort-matched character cap while explicitly preserving technical appendices, proofs, and theorem derivations when truncation is required.
- **Automated Leakage Audit:** Programmatically verifies zero regex matches for any leakage cue and renders blind-masked interior page montages (`page_m*.jpg`) before allowing evaluation to proceed.

## 2. Scoreless Physical V/H Isolation & Candidate Verification (`v4_1`)
All LLM calls execute in **strict offline mode** (zero tools, zero web search plugins, and `:online` models rejected). Prompt definitions live under `prompts/v41_*.md`.

### Stage A: Scoreless Factual Skeleton Extraction (`prompts/v41_stage_a_*.md`)
Each anonymized manuscript is distilled independently into a purely factual, scoreless JSON skeleton containing:
- `routing_hypotheses` (soft, `overridable_with_evidence=true`): `is_benchmark_paper`, `contribution_type` (`fallback_default | analytical_diagnostic_route | strict_novelty_ruler`), `evidence_paradigm` (`empirical | pure_theory | hybrid`), `compute_regime`.
- `prior_baseline_context`, scoped `claims`, P1 `internal_counterfactual_comparisons`, P2 `assumption_perturbation_audit`, P3 `causal_replacement_ablations`, `hype_and_scope_alignment`.
- `technical_validity_audit.evidence_gaps` with 6-state `status` (`supported | contradicted | unsupported | unobservable | scope_limited | not_applicable`) and orthogonal `impact` (`thesis_fatal | localized_caveat | none`), plus `visibility` metadata.

### Stage B: Physically Isolated V/H + Overall Ranking (`prompts/v41_stage_b_*.md`)
All $K+1$ anonymized skeletons are cryptographically shuffled $M=3$ times with fresh anonymous IDs (`Paper_01` ... `Paper_{K+1}`):
- **Physical Fork Separation:** Independent Value (`novelty`), Credibility (`methodology`, `experiments`, `clarity`, `veto_resistance`), and Overall (`overall`) system prompts isolate channels via read-then-fork KV caching without numeric scores (`has_rel_scores=False`).
- **Novelty-Weighted Plackett-Luce & Hodge Diagnostics:** Aggregates complete rankings using Hunter's MM with `V41_PL_DIM_WEIGHTS` (`novelty: 0.34`, `overall: 0.22`, `methodology: 0.17`, `experiments: 0.13`, `clarity: 0.08`, `veto_resistance: 0.06`), and computes discrete Helmholtz/Hodge gradient, curl (3-cycle), and harmonic energy diagnostics (`hodge_decompose`).

The clarity ranking compares the anonymized Stage A dossiers for exposition, precision of claims and assumptions, and completeness of technical details.

### Stage C / Candidate verification

C1 raises technical challenges against the candidate. C2 sees the neutral claims context and evidence, and must address each challenge exactly once. Checkpoints preserve the two responses. Historical judge templates remain for replay only.

## 3. Stage D / OpenReview calibration

The production score uses listwise features `r_overall`, `r_V`, `u_vh_harm`, `r_experiments` and `pl_margin`. Desk-check flags do not affect the probability. The six-axis profile still includes veto resistance from Stage B. C2 can affect the severity shown in the positioning verdict.
