Extract a **Scoreless Proposal Factual Skeleton & Riskiest-Assumption Schema** (`v4_1p`) for this anonymized research proposal / evidence ledger. Preserve explicit `evidence_status` tags verbatim, clip unverified magnitudes strictly to the pre-registered `min_effect_delta` (`delta`), and emit ZERO evaluator numeric grades, acceptance probabilities, or new algorithm/method suggestions.

Return ONLY a single valid JSON object with these exact keys (superset of `v41_stage_a_user.md`):

{
 "research_area": "3-6 word subfield tag",
 "paper_core_claim": "1-2 neutral third-person present-tense sentences stating the exact mechanism or hypothesis under test.",
 "routing_hypotheses": {
  "is_benchmark_paper": <bool>,
  "contribution_type": "<'fallback_default' | 'analytical_diagnostic_route' | 'strict_novelty_ruler'>",
  "evidence_paradigm": "<'empirical' | 'pure_theory' | 'hybrid'>",
  "compute_regime": "<'heavy_compute' | 'light_or_medium_compute' | 'not_applicable' | 'unknown'>",
  "rationale": "1-2 factual sentences supporting this soft routing hypothesis.",
  "overridable_with_evidence": true
 },
 "prior_baseline_context": {
  "prior_intuition": "What the strongest prior art B* or pre-paper expert consensus establishes.",
  "claimed_breakthrough_delta": "Concrete capability, bound, trade-off, or diagnostic insight at the pre-registered delta (never unverified upside above delta)."
 },
 "claims": [
  {
   "id": "C1",
   "statement": "Precise operational claim in third-person present tense with quantifiers and domain bounds.",
   "scope": "Intended datasets, scales, regimes, or formal conditions.",
   "assumptions": ["Explicit hypothesis or deployment precondition"],
   "dependencies": ["Claim IDs this claim presupposes (or [])"],
   "source_spans": ["proposal.md#L1-L5 or ledger://claims/C1"],
   "evidence_status": "<'planned' | 'preliminary' | 'measured'>"
  }
 ],
 "novelty_lenses": {
  "problem_necessity_and_consequence": "External core bottleneck vs. closed artificial puzzle or static bookkeeping (1-2 factual sentences).",
  "paradigm_and_structural_coupling": "Structural reframing or interdependent coupling vs. modular stacking or engineering amortization (1-2 factual sentences).",
  "pre_paper_insight_and_cross_synthesis": "Counter-intuitive shift vs. pre-paper consensus plus any cross-subfield synthesis (1-2 factual sentences).",
  "stress_frontier_vs_sandbox": "Harsh-regime boundaries vs. sanitized sandboxes and added burden locus vs. regime tolerance (1-2 factual sentences)."
 },
 "internal_counterfactual_comparisons": [
  {
   "claim_id": "C1",
   "baseline_type": "<'naive_one_line' | 'strong_prior' | 'stripped_core' | 'same_budget' | 'analytical_bound'>",
   "baseline_description": "Simplest or strongest comparable alternative under matched constraints.",
   "matched_constraints": "Dataset, budget, constraint parity, or diagnostic control status.",
   "metric": "Exact metric name or theoretical quantity",
   "baseline_value": "Exact reported baseline value or 'unknown'",
   "proposed_value": "Exact measured value if measured, or 'unknown' if unexecuted",
   "net_delta_summary": "Measured numeric delta if measured, or pre-registered delta target (never prose hype above delta).",
   "pareto_axes": {
    "quality_delta": "Metric delta or 'N/A'",
    "latency_log_ratio": "Speedup/latency ratio or 'N/A'",
    "compute_delta": "Compute delta or 'N/A'",
    "memory_delta": "Memory delta or 'N/A'",
    "robustness_delta": "OOD/stress delta or 'N/A'",
    "voi_exclusion_note": "For diagnostic/negative results: hypothesis class excluded (or 'N/A')"
   },
   "source_spans": ["ledger://experiments/E1"],
   "evidence_status": "<'planned' | 'preliminary' | 'measured'>"
  }
 ],
 "assumption_perturbation_audit": {
  "applicable": <bool>,
  "strictest_assumptions": ["Top 1-2 strictest hypotheses or protocol restrictions"],
  "origin": "<'exogenous_reality' | 'canonical_testbed' | 'self_manufactured_cap'>",
  "relaxation_delta_vs_baseline": "Conceptual behavior of both proposal and B* under small relaxation epsilon.",
  "boundary_scientific_value": "Whether assumption sensitivity exposes a genuine phase transition or artificial collapse."
 },
 "causal_replacement_ablations": [
  {
   "claim_id": "C1",
   "target": "Specific component, intervention, or hypothesis under test",
   "replacement_baseline": "Budget- and interface-equivalent alternative",
   "equivalent_budget_preserved": "<'yes' | 'no' | 'unknown'>",
   "observed_delta": "Measured delta or 'unknown'",
   "status": "<'supported' | 'contradicted' | 'unsupported' | 'unobservable' | 'scope_limited' | 'not_applicable'>",
   "source_spans": ["ledger://experiments/E1"]
  }
 ],
 "hype_and_scope_alignment": [
  {
   "claim_in_abstract": "Concrete headline claim",
   "supported_scope": "Exact scope substantiated by visible evidence (or intended scope if unexecuted)",
   "gap_evidence": "Mismatch between headline claim and target setup, or 'None observed'",
   "status": "<'supported' | 'contradicted' | 'unsupported' | 'unobservable' | 'scope_limited'>"
  }
 ],
 "technical_validity_audit": {
  "proof_and_logic_status": "Factual check of definitions, consistency, and stated assumptions.",
  "baseline_fairness_status": "Direct same-constraint parity vs. omitted rivals or mismatched foils.",
  "leakage_or_circularity_check": "Check for test leakage, metric tautology, or circular selection (or 'None observed').",
  "compute_and_artifact_status": "Expected burden locus relative to regime tolerance and artifact status.",
  "clarity_and_spec_status": "Clarity of research question, metric, intervention, and failure criterion.",
  "evidence_gaps": [
   {
    "claim_id": "C1",
    "status": "<'contradicted' | 'unsupported' | 'unobservable' | 'scope_limited'>",
    "impact": "<'thesis_fatal' | 'localized_caveat' | 'none'>",
    "causal_path": "Premise/gap -> intermediate claim -> affected headline claim",
    "detail": "1 crisp factual sentence and coordinate.",
    "source_spans": ["proposal.md#L1-L5"]
   }
  ]
 },
 "riskiest_assumptions": [
  {
   "assumption": "Exact assumption whose falsification flips the decision.",
   "depends_claims": ["C1"],
   "probe_kind": "<'pilot' | 'baseline' | 'counterexample'>",
   "cheapest_test": "Lowest-cost discriminating test (NO seed-only runs; NO new algorithm proposals).",
   "predictions": {
    "H0": "Confounder/artifact outcome",
    "H1": "Prevailing-consensus outcome",
    "H2": "Alternative-mechanism outcome"
   },
   "reconsider_if": "Concrete H0/H1 observation region that should trigger stopping or pivoting.",
   "cost_tier": "<'low' | 'med' | 'high'>"
  }
 ],
 "visibility": {
  "body_truncated": <bool>,
  "appendix_available": <bool>,
  "appendix_included": <bool>
 }
}

PROPOSAL / LEDGER TEXT:
{paper_text}
