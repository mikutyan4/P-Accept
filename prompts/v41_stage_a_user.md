Extract a **Scoreless Factual Skeleton & Counterfactual Evidence Schema** for this anonymized manuscript (and any attached blind-masked page images). Preserve all reported quantitative metrics, bounds, deltas, sample counts, and manuscript coordinates (`Sec. / Table / Fig. / App.`), while emitting ZERO evaluator numeric grades or verdict labels.

Return ONLY a single valid JSON object with these exact keys:

{
 "research_area": "3-6 word subfield tag",
 "paper_core_claim": "1-2 neutral, hype-stripped sentences stating exact mechanism and proven result.",
 "routing_hypotheses": {
  "is_benchmark_paper": <bool>,
  "contribution_type": "<'fallback_default' | 'analytical_diagnostic_route' | 'strict_novelty_ruler'>",
  "evidence_paradigm": "<'empirical' | 'pure_theory' | 'hybrid'>",
  "compute_regime": "<'heavy_compute' | 'light_or_medium_compute' | 'not_applicable' | 'unknown'>",
  "rationale": "1-2 factual sentences supporting this preliminary routing hypothesis (cite tested scale units if reported).",
  "overridable_with_evidence": true
 },
 "prior_baseline_context": {
  "prior_intuition": "What did the strongest prior art B_prior or pre-paper expert consensus establish before this work?",
  "claimed_breakthrough_delta": "Concrete capability, bound, Pareto trade-off, or scientific law claimed to change relative to prior consensus."
 },
  "claims": [
   {
    "id": "C1",
    "central": <bool: true for <=3 headline claims>,
    "statement": "Precise operational claim with exact quantifiers and domain bounds.",
    "scope": "Neutral factual summary of datasets, scales, architectures, or formal conditions where tested/proved.",
    "assumptions": ["Explicit hypothesis or deployment precondition"],
    "dependencies": ["Which claim IDs or modules this claim presupposes (or [])"],
    "source_spans": ["Sec. X", "Table Y", "Thm. Z"]
   }
  ],
 "novelty_lenses": {
  "problem_necessity_and_consequence": "External core bottleneck (capability, representation, learning dynamics, control, generalization, or foundational theory) vs. closed artificial puzzle/static post-hoc accounting, plus pre-paper consensus target (1-2 factual sentences).",
  "paradigm_and_structural_coupling": "Structural reframing or interdependent coupling (note Minimal Canonical isolation if deliberate) vs. modular stacking, textbook tabulation, or pure engineering amortization/benchmark cleanup (1-2 factual sentences).",
  "pre_paper_insight_and_cross_synthesis": "Counter-intuitive shift or first quantitative law vs. pre-paper consensus + any cross-subfield synthesis coupling two distinct areas (or 'Within single lineage'; 1-2 factual sentences).",
  "stress_frontier_vs_sandbox": "Harsh-regime boundaries (shift, adversarial, scale) vs. sanitized sandboxes, plus added burden locus vs. target regime tolerance and any optimistic-only cost reporting (1-2 factual sentences)."
 },
 "internal_counterfactual_comparisons": [
  {
   "claim_id": "C1",
   "baseline_type": "<'naive_one_line' | 'strong_prior' | 'stripped_core' | 'same_budget' | 'analytical_bound'>",
   "baseline_description": "Concrete simplest or strongest comparable alternative inside same problem.",
   "matched_constraints": "Dataset, budget, seed, and constraint parity (direct same-constraint rival, mismatched foil, diagnostic control, or novel-setting baseline).",
   "metric": "Exact metric name or theoretical quantity",
   "baseline_value": "Exact reported baseline value or 'unknown'",
   "proposed_value": "Exact reported proposed value or 'unknown'",
   "net_delta_summary": "Exact numeric delta or Pareto comparison (preserve signs, pp, ratios, CIs).",
   "pareto_axes": {
    "quality_delta": "Measured accuracy/metric delta (or 'N/A')",
    "latency_log_ratio": "Speedup/latency ratio (e.g. '2.5x faster', '0.9x') or 'N/A'",
    "compute_delta": "Training/inference FLOPs or GPU-hour delta or 'N/A'",
    "memory_delta": "VRAM/space delta or 'N/A'",
    "robustness_delta": "OOD/stress-regime delta or 'N/A'",
    "voi_exclusion_note": "For negative/impossibility results: what hypothesis class or strategy is excluded (or 'N/A')"
   },
   "source_spans": ["Table 1", "Fig. 2"]
  }
 ],
 "assumption_perturbation_audit": {
  "applicable": <bool>,
  "strictest_assumptions": ["Top 1-2 strictest hypotheses or protocol restrictions"],
  "origin": "<'exogenous_reality' | 'canonical_testbed' | 'self_manufactured_cap'>",
  "relaxation_delta_vs_baseline": "Behavior of BOTH method and baseline B* under small relaxation epsilon (note if any O(eps) bound is mechanical vs nontrivial).",
  "boundary_scientific_value": "Does assumption sensitivity expose a genuine phase transition/minimax threshold or artificial collapse?"
 },
 "causal_replacement_ablations": [
  {
   "claim_id": "C1",
   "target": "Specific component, lemma, or intervention under test",
   "replacement_baseline": "Budget- and interface-equivalent alternative tested",
   "equivalent_budget_preserved": "<'yes' | 'no' | 'unknown'>",
   "observed_delta": "Exact numerical change when replaced or removed",
   "status": "<'supported' | 'contradicted' | 'unsupported' | 'unobservable' | 'scope_limited' | 'not_applicable'>",
   "source_spans": ["Table 4"]
  }
 ],
 "hype_and_scope_alignment": [
  {
   "claim_in_abstract": "Concrete headline claim made in title/abstract",
   "supported_scope": "Exact scope substantiated in visible results/proofs",
   "gap_evidence": "Specific scope, probe-scope, or core-claim bottleneck-closure mismatch (surrogate slice vs. headline claim) or 'None observed'",
   "status": "<'supported' | 'contradicted' | 'unsupported' | 'unobservable' | 'scope_limited'>"
  }
 ],
  "technical_validity_audit": {
   "proof_and_logic_status": "Factual verification of formal theorems, definitions, and consistency (note any counterexamples or deferred omitted proofs with spans).",
   "baseline_fairness_status": "Same-constraint directness and parity vs. mismatched foils, internal-only dominance, omitted cited rivals, or relaxed win constraints (noting exempt diagnostic controls or novel settings).",
   "leakage_or_circularity_check": "Explicit check for test leakage, metric tautology, or circular selection (or 'None observed').",
   "compute_and_artifact_status": "Added burden locus (compute, runtime, resources, complexity, human effort), gain-per-cost under realistic vs. optimistic-only conditions relative to target regime tolerance (noting non-real-time/one-off/high-assurance or early capability-unlocking regimes), code availability ('public_repo'|'reconstructible_without_url'|'insufficient_spec'), missing specs, and deferred/unfinished headline evidence (earned compute only).",
   "clarity_and_spec_status": "Intuition-before-formalism quality, notation unambiguity, structural flow, and hyperparameter/pseudocode/protocol completeness.",
   "evidence_gaps": [
   {
    "claim_id": "C1",
    "status": "<'contradicted' | 'unsupported' | 'unobservable' | 'scope_limited'>",
    "impact": "<'thesis_fatal' | 'core_gap' | 'localized_caveat' | 'none'>",
    "causal_path": "Evidence -> Intermediate claim/mechanism -> Affected headline claim(s)",
    "detail": "1 crisp factual sentence stating the gap and coordinate (<=6 root causes: thesis_fatal>core_gap><=2 localized_caveat; omit non-blocking [UNREADABLE_GLYPH]).",
    "source_spans": ["Sec. 5.1"]
   }
  ]
 },
 "visibility": {
  "body_truncated": <bool>,
  "appendix_available": <bool>,
  "appendix_included": <bool>
 }
}

MANUSCRIPT TEXT:
{paper_text}
