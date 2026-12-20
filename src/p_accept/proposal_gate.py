"""Pure, zero-LLM policy and invariant checks for P-Accept v4_1p Idea-Stage gating.

CBE imports this module directly so Gate 1.5, Gate 4.5, Regime B non-degradation
invariants, attempt hashing, and anti-leakage lints share one single source of truth.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

ENGINE_TAG = "v4_1p"
ALLOWED_VALUE_CHARGE_TYPES: frozenset[str] = frozenset(
    {
        "trivial_vs_naive_baseline",
        "subsumed_by_peer",
        "consensus_no_surprise",
        "artificial_non_impact",
        "surrogate_scope",
        "cost_disproportion",
        "assumption_fragility",
    }
)
CROSSCHECK_VERDICTS: frozenset[str] = frozenset({"sustained", "dismissed", "unresolved"})
CROSSCHECK_REASON_CODES: frozenset[str] = frozenset(
    {
        "refuted_by_contract",
        "refuted_by_peer",
        "constraint_mismatch",
        "forbidden_evidence_charge",
    }
)
METHOD_STATES: frozenset[str] = frozenset(
    {"locked_pre_method", "user_proposed", "unlocked_verified"}
)
GATE_B_STATES: frozenset[str] = frozenset(
    {"INVALID", "UNDERPOWERED", "DISCONFIRMED", "RESOLVED", "PERSISTENT", "AMBIGUOUS"}
)
FORBIDDEN_CALIBRATION_KEYS: frozenset[str] = frozenset(
    {"r_V", "r_H", "u_vh_harm", "borda_mean", "dim_percentiles"}
)
FORBIDDEN_PARITY_TOKENS: tuple[str, ...] = (
    "planned",
    "measured",
    "contracted",
    "method.state",
    "locked_pre_method",
    "user_proposed",
    "unlocked_verified",
)

EXECUTION_TRACE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"±\s*\d+(?:\.\d+)?%?(?:\s*(?:pp|pts?|sd|std|se))?", re.IGNORECASE),
    re.compile(r"\b95%\s*CI\b(?:\s*\[[^\]]+\])?", re.IGNORECASE),
    re.compile(r"\bp(?:-value)?\s*[<=>≤≥]\s*0?\.\d+(?:e[-+]?\d+)?", re.IGNORECASE),
    re.compile(r"\bacross\s+\d+\s+(?:random\s+)?(?:seeds?|runs?|trials?)\b", re.IGNORECASE),
    re.compile(r"\bn\s*=\s*\d+\b", re.IGNORECASE),
    re.compile(
        r"\b(?:Table|Fig\.?|Figure|Sec\.?|Section|App\.?|Appendix|Thm\.?|Theorem)\s+\d+(?:\.\d+)*\b",
        re.IGNORECASE,
    ),
)

_SEED_ONLY_RE = re.compile(
    r"\b(?:random\s+seed(?:s)?\s+only|only\s+(?:change|vary|swap)\s+(?:the\s+)?(?:random\s+)?seeds?|seed\s+jitter|hyperparameter\s+jitter|noise\s+sweep)\b",
    re.IGNORECASE,
)
_NEW_METHOD_RE = re.compile(
    r"\b(?:we\s+propose\s+(?:a\s+)?new\s+(?:architecture|loss|algorithm|module|layer|network)|novel\s+(?:architecture|loss\s+function|optimizer|backbone)|new\s+trainable\s+module)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GatePolicy:
    """Versioned gate thresholds keeping policy outside P-Accept evaluation internals."""

    mode: str = "cbe_gate"
    k_fixed: int = 10
    j_nearest: int = 2
    residual_anchor_indices: dict[str, int] = field(
        default_factory=lambda: {"low": 1, "mid": 3, "high": 6}
    )
    require_both_orders: bool = True
    max_draft_revisions: int = 2
    max_contract_forks_per_cluster: int = 2
    tiebreak_votes_on_low_split: int = 3
    low_cost_split_passes: bool = True
    allow_consequential_diagnostic_bypass: bool = True
    require_fatality_witness_for_kill: bool = True
    regime_b_upside_multiplier: float = 1.5
    enforce_scale_up_necessity: bool = True
    enforce_mdl_toy_guard: bool = True
    require_nearest_peer_distinction: bool = True


@dataclass(frozen=True)
class AttemptKeyParts:
    """Canonical five-tuple inputs preventing prose-only retries and silent context drift."""

    cluster_id: str
    gate_stage: str
    registered_contract_digest: str
    measured_evidence_digest: str
    evaluation_context_digest: str


@dataclass(frozen=True)
class RegimeBCheckInput:
    """Inputs needed to enforce non-degradation invariants across a contract fork."""

    parent_ledger: Mapping[str, Any]
    child_ledger: Mapping[str, Any]
    observation_state: str | None
    null_diagnostic_passed_gate15: bool = False


@dataclass(frozen=True)
class Gate15Input:
    """Structured facts consumed by the Gate 1.5 pre-probe decision rule."""

    min_success_duels: Mapping[str, str]
    nearest_peer_duels: Sequence[str]
    admissible_discriminating_probe: bool
    cohort_status: str
    consequential_diagnostic: Mapping[str, bool]
    objections: Sequence[Mapping[str, Any]] = ()
    tiebreak_escalation_used: bool = False
    tiebreak_clears_low: bool = False
    probe_cost_tier: str = "low"
    draft_revision: int = 0


@dataclass(frozen=True)
class Gate45Input:
    """Structured facts consumed by the Gate 4.5 post-probe scale-up rule."""

    gate_b_state: str | None
    replication_passed: bool
    measured_effect: float | None
    contract_delta: float | None
    realized_mid_outcome: str
    objections: Sequence[Mapping[str, Any]] = ()
    h_filter_fatal_contradictions: Sequence[str] = ()
    unresolved_claim_ids_at_probe_scale: Sequence[str] = ()
    mdl_gain: float | None = None
    y_new_verified: bool = False
    closed_objection_ids: Sequence[str] = ()
    null_diagnostic_passed_gate15: bool = False


@dataclass(frozen=True)
class GateDecision:
    """Deterministic routing outcome emitted by Gate 1.5 or Gate 4.5."""

    decision: str
    reason: str
    upside_required: bool = False
    probe_cap_at_min_delta: str | None = None
    hold_reason: str | None = None
    failed_conditions: tuple[str, ...] = ()


@dataclass(frozen=True)
class PolicyApplication:
    """Normalized policy decision wrapper ensuring interactive runs never kill."""

    routing_decision: str
    reason: str
    upside_required: bool = False
    probe_cap_at_min_delta: str | None = None
    hold_reason: str | None = None
    failed_conditions: tuple[str, ...] = ()


def canonical_json_sha256(payload: object) -> str:
    """Hash a JSON-serializable object canonically with sorted keys and compact separators."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def compute_policy_digest(policy: GatePolicy) -> str:
    """Hash active GatePolicy settings so policy edits invalidate cached attempt keys."""
    return canonical_json_sha256(asdict(policy))


def compute_objection_id(charge_type: str, target_ref: str) -> str:
    """Derive a stable deterministic objection ID independent of LLM numbering."""
    return canonical_json_sha256([charge_type.strip().lower(), target_ref.strip().upper()])[:12]


def compute_attempt_key(parts: AttemptKeyParts) -> str:
    """Compute the canonical five-tuple attempt key isolating contract, evidence, and context."""
    return canonical_json_sha256(
        [
            parts.cluster_id,
            parts.gate_stage,
            parts.registered_contract_digest,
            parts.measured_evidence_digest,
            parts.evaluation_context_digest,
        ]
    )


def load_gate_policy(path: Path | None = None) -> GatePolicy:
    """Load an external CBE gate policy YAML, falling back to documented MVP defaults."""
    if path is None:
        return GatePolicy()
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, Mapping):
        raise ValueError(f"Gate policy YAML at {path} must be a mapping.")
    peer_cfg = loaded.get("peer_cohort") if isinstance(loaded.get("peer_cohort"), Mapping) else {}
    g15_cfg = loaded.get("gate_1_5") if isinstance(loaded.get("gate_1_5"), Mapping) else {}
    g45_cfg = loaded.get("gate_4_5") if isinstance(loaded.get("gate_4_5"), Mapping) else {}
    part_cfg = (
        peer_cfg.get("residual_partition_indices")
        if isinstance(peer_cfg.get("residual_partition_indices"), Mapping)
        else {}
    )
    anchor_indices = {
        "low": int(part_cfg.get("low_anchor_idx", 1)),
        "mid": int(part_cfg.get("mid_anchor_idx", 3)),
        "high": int(part_cfg.get("high_anchor_idx", 6)),
    }
    return GatePolicy(
        mode=str(loaded.get("mode") or "cbe_gate"),
        k_fixed=int(peer_cfg.get("k_fixed", 10)),
        j_nearest=int(peer_cfg.get("j_nearest", 2)),
        residual_anchor_indices=anchor_indices,
        require_both_orders=bool(peer_cfg.get("require_both_orders", True)),
        max_draft_revisions=int(g15_cfg.get("max_draft_revisions", 2)),
        max_contract_forks_per_cluster=int(g15_cfg.get("max_contract_forks_per_cluster", 2)),
        tiebreak_votes_on_low_split=int(g15_cfg.get("tiebreak_votes_on_low_split", 3)),
        low_cost_split_passes=bool(g15_cfg.get("low_cost_split_passes", True)),
        allow_consequential_diagnostic_bypass=bool(g15_cfg.get("allow_consequential_diagnostic_bypass", True)),
        require_fatality_witness_for_kill=bool(g15_cfg.get("require_fatality_witness_for_kill", True)),
        regime_b_upside_multiplier=float(g45_cfg.get("regime_b_upside_multiplier", 1.5)),
        enforce_scale_up_necessity=bool(g45_cfg.get("enforce_scale_up_necessity", True)),
        enforce_mdl_toy_guard=bool(g45_cfg.get("enforce_mdl_toy_guard", True)),
        require_nearest_peer_distinction=bool(g45_cfg.get("require_nearest_peer_distinction", True)),
    )


def _normalize_text(raw: object) -> str:
    return re.sub(r"\s+", " ", str(raw or "").strip().lower())


def _predictions_diverge(predictions: Mapping[str, Any]) -> bool:
    distinct = {
        _normalize_text(predictions.get(key))
        for key in ("H0", "H1", "H2")
        if _normalize_text(predictions.get(key))
    }
    return len(distinct) >= 2


def check_probe_admission(
    experiments: Sequence[Mapping[str, Any]],
    delta: float | None,
) -> list[dict[str, Any]]:
    """Evaluate each experiment for discriminating H0/H1/H2 predictions and non-triviality."""
    admitted: list[dict[str, Any]] = []
    delta_valid = delta is None or delta > 0.0
    for experiment in experiments:
        intervention = str(experiment.get("intervention") or "").strip()
        predictions = experiment.get("predictions") if isinstance(experiment.get("predictions"), Mapping) else {}
        is_seed_only = bool(_SEED_ONLY_RE.search(intervention))
        diverges = _predictions_diverge(predictions)
        ok = bool(intervention) and not is_seed_only and diverges and delta_valid
        admitted.append(
            {
                "exp_id": str(experiment.get("exp_id") or ""),
                "admissible": ok,
                "seed_only_rejected": is_seed_only,
                "predictions_diverge": diverges,
                "delta_valid": delta_valid,
            }
        )
    return admitted


def check_consequential_diagnostic(
    ledger_dict: Mapping[str, Any],
    probe_targets: Sequence[Mapping[str, Any]],
) -> dict[str, bool]:
    """Check the three conjunctive criteria protecting method-locked CBE anomalies."""
    hyp = ledger_dict.get("problem_and_hypothesis") or {}
    contract = ledger_dict.get("success_contract") or {}
    explanations = {
        _normalize_text(hyp.get(key))
        for key in ("H0_confounder", "H1_consensus", "H2_alternative")
        if _normalize_text(hyp.get(key))
    }
    two_explanations = len(explanations) >= 2
    feasible_probe = any(bool(target.get("admissible")) for target in probe_targets)
    decision_changes = bool(str(contract.get("decision_consequence_if_H2") or "").strip()) and bool(
        str(contract.get("decision_consequence_if_null") or "").strip()
    )
    return {
        "two_explanations": two_explanations,
        "feasible_probe": feasible_probe,
        "decision_changes": decision_changes,
        "passed": two_explanations and feasible_probe and decision_changes,
    }


def check_method_state_guard(ledger_dict: Mapping[str, Any]) -> list[str]:
    """Reject new architecture/loss/algorithm proposals while CBE keeps method.state locked."""
    state = str((ledger_dict.get("method") or {}).get("state") or "")
    if state != "locked_pre_method":
        return []
    violations: list[str] = []
    for claim in ledger_dict.get("claims") or ():
        if _NEW_METHOD_RE.search(str(claim.get("statement") or "")):
            violations.append(f"Claim {claim.get('id', '?')} proposes a new method under locked_pre_method.")
    hyp = ledger_dict.get("problem_and_hypothesis") or {}
    for field_name in ("research_question", "H2_alternative"):
        if _NEW_METHOD_RE.search(str(hyp.get(field_name) or "")):
            violations.append(f"Field {field_name} proposes a new method under locked_pre_method.")
    return violations


def _scope_narrowed(parent_scope: str, child_scope: str) -> bool:
    parent_norm = _normalize_text(parent_scope)
    child_norm = _normalize_text(child_scope)
    return bool(child_norm) and child_norm != parent_norm


def _fresh_y_new_present(child_ledger: Mapping[str, Any], parent_artifacts: set[str]) -> bool:
    for exp in child_ledger.get("experiments") or ():
        if exp.get("probe_kind") == "y_new" and exp.get("evidence_status") == "measured":
            sha = str(exp.get("artifact_sha256") or "").strip()
            if sha and sha not in parent_artifacts:
                return True
    return False


def check_regime_b_invariants(check: RegimeBCheckInput) -> dict[str, Any]:
    """Enforce the three non-degradation invariants guarding Regime B contract forks."""
    parent_contract = check.parent_ledger.get("success_contract") or {}
    child_contract = check.child_ledger.get("success_contract") or {}
    parent_delta = parent_contract.get("min_effect_delta")
    child_delta = child_contract.get("min_effect_delta")
    violations: list[str] = []
    if _normalize_text(parent_contract.get("primary_metric")) != _normalize_text(child_contract.get("primary_metric")):
        violations.append("primary_metric_changed")
    if parent_delta is not None and (child_delta is None or float(child_delta) < float(parent_delta)):
        violations.append("delta_lowered")

    parent_scope = str((check.parent_ledger.get("problem_and_hypothesis") or {}).get("intended_scope") or "")
    child_scope = str((check.child_ledger.get("problem_and_hypothesis") or {}).get("intended_scope") or "")
    parent_artifacts = {
        str(exp.get("artifact_sha256") or "").strip()
        for exp in (check.parent_ledger.get("experiments") or ())
        if exp.get("artifact_sha256")
    }
    if _scope_narrowed(parent_scope, child_scope) and not _fresh_y_new_present(
        check.child_ledger, parent_artifacts
    ):
        violations.append("scope_narrowing_missing_fresh_y_new")

    null_allowed = check.observation_state in {"DISCONFIRMED", "RESOLVED"} and check.null_diagnostic_passed_gate15
    return {
        "valid": not violations,
        "violations": violations,
        "null_diagnostic_reuse_allowed": null_allowed,
    }


def _has_verified_fatal_objection(
    objections: Sequence[Mapping[str, Any]],
    require_witness: bool,
) -> bool:
    for objection in objections:
        if objection.get("verdict") != "sustained" or objection.get("addressable_by_experiment", True):
            continue
        witness = str(objection.get("fatality_witness") or "").strip()
        if not require_witness or bool(witness):
            return True
    return False


def _passes_with_upside_flag(duels: Mapping[str, str]) -> GateDecision:
    upside_needed = duels.get("mid") != "win"
    cap = "stop_as_diagnostic_note" if upside_needed else None
    return GateDecision(
        decision="PASS_TO_PROBE",
        reason="upside_required" if upside_needed else "standard",
        upside_required=upside_needed,
        probe_cap_at_min_delta=cap,
    )


def _resolve_low_split_branch(gate_input: Gate15Input, policy: GatePolicy) -> GateDecision:
    if not gate_input.tiebreak_escalation_used:
        return GateDecision(decision="ESCALATE_TIEBREAK", reason="low_anchor_1v1_split")
    if gate_input.tiebreak_clears_low or (
        policy.low_cost_split_passes and gate_input.probe_cost_tier == "low"
    ):
        return _passes_with_upside_flag(gate_input.min_success_duels)
    return GateDecision(decision="HOLD", reason="HOLD_SPLIT_HIGH_COST", hold_reason="HOLD_SPLIT_HIGH_COST")


def decide_gate_1_5(gate_input: Gate15Input, policy: GatePolicy) -> GateDecision:
    """Apply the asymmetric Gate 1.5 rule with diagnostic priority ahead of duel splits."""
    duels = gate_input.min_success_duels
    diag_passed = bool(
        policy.allow_consequential_diagnostic_bypass
        and gate_input.consequential_diagnostic.get("passed")
    )
    double_loss = (
        duels.get("low") == "loss"
        and len(gate_input.nearest_peer_duels) >= 2
        and all(outcome == "loss" for outcome in gate_input.nearest_peer_duels[:2])
        and not diag_passed
    )
    if _has_verified_fatal_objection(gate_input.objections, policy.require_fatality_witness_for_kill) or double_loss:
        return GateDecision(decision="KILL", reason="archive_verified_witness")
    if not gate_input.admissible_discriminating_probe:
        return GateDecision(decision="HOLD", reason="HOLD_FIX_PROBE", hold_reason="HOLD_FIX_PROBE")
    if gate_input.cohort_status == "insufficient_cohort":
        return GateDecision(decision="HOLD", reason="HOLD_EXPAND_COHORT", hold_reason="HOLD_EXPAND_COHORT")
    if any(obj.get("verdict") == "unresolved" for obj in gate_input.objections):
        return GateDecision(decision="HOLD", reason="HOLD_RESOLVE_OBJECTION", hold_reason="HOLD_RESOLVE_OBJECTION")
    # Consequential diagnostic bypass runs before split/undetermined checks so radical anomalies aren't blocked.
    if diag_passed or duels.get("low") == "win":
        return _passes_with_upside_flag(duels)
    if duels.get("low") == "undetermined":
        return _resolve_low_split_branch(gate_input, policy)
    return GateDecision(decision="HOLD", reason="HOLD_WEAK_RANK", hold_reason="HOLD_WEAK_RANK")


def _collect_gate_4_5_failures(gate_input: Gate45Input, policy: GatePolicy) -> list[str]:
    failures: list[str] = []
    if gate_input.gate_b_state != "PERSISTENT":
        failures.append("gate_b_not_persistent")
    if not gate_input.replication_passed:
        failures.append("replication_failed")
    if not gate_input.y_new_verified:
        failures.append("y_new_unverified")
    if gate_input.realized_mid_outcome != "win":
        failures.append("realized_did_not_clear_mid")
    if policy.require_nearest_peer_distinction and any(
        obj.get("verdict") == "sustained"
        and obj.get("charge_type") in {"subsumed_by_peer", "trivial_vs_naive_baseline"}
        for obj in gate_input.objections
    ):
        failures.append("nearest_peer_subsumption_or_trivial")
    if gate_input.h_filter_fatal_contradictions:
        failures.append("h_filter_thesis_fatal")
    closed_set = set(gate_input.closed_objection_ids)
    if any(
        obj.get("verdict") == "sustained"
        and obj.get("addressable_by_experiment", True)
        and str(obj.get("objection_id") or "") not in closed_set
        for obj in gate_input.objections
    ):
        failures.append("open_addressable_objections")
    if policy.enforce_scale_up_necessity and not gate_input.unresolved_claim_ids_at_probe_scale:
        failures.append("scale_up_necessity_empty")
    if policy.enforce_mdl_toy_guard and _toy_guard_failed(gate_input):
        failures.append("toy_guard_mdl_failed")
    return failures


def _toy_guard_failed(gate_input: Gate45Input) -> bool:
    if any(
        obj.get("verdict") == "sustained"
        and obj.get("charge_type") in {"surrogate_scope", "artificial_non_impact"}
        for obj in gate_input.objections
    ):
        return True
    mdl_ok = gate_input.mdl_gain is not None and gate_input.mdl_gain > 0.0
    return not (mdl_ok and gate_input.y_new_verified)


def decide_gate_4_5(gate_input: Gate45Input, policy: GatePolicy) -> GateDecision:
    """Enforce clean null routing, sub-delta halts, and all seven scale-up conditions."""
    if gate_input.gate_b_state in {"AMBIGUOUS", "UNDERPOWERED"}:
        return GateDecision(decision="HOLD", reason="gate_b_inconclusive", hold_reason="HOLD_FIX_PROBE")
    # Clean DISCONFIRMED/RESOLVED outcomes route through B_null_reuse before sub-delta failure checks.
    if gate_input.gate_b_state in {"DISCONFIRMED", "RESOLVED"}:
        reason = "null_diagnostic_reuse" if gate_input.null_diagnostic_passed_gate15 else "null_outcome_stopped"
        return GateDecision(decision="STOP_DIAGNOSTIC", reason=reason, failed_conditions=("clean_null_outcome",))
    if gate_input.contract_delta is not None and (
        gate_input.measured_effect is None or gate_input.measured_effect < gate_input.contract_delta
    ):
        return GateDecision(
            decision="STOP",
            reason="contract_failed_sub_delta",
            failed_conditions=("measured_below_delta",),
        )
    failures = _collect_gate_4_5_failures(gate_input, policy)
    if not failures:
        return GateDecision(decision="PASS_TO_FULL_SCALE", reason="all_gate_4_5_conditions_passed")
    return GateDecision(
        decision="STOP_DIAGNOSTIC",
        reason="stop_as_diagnostic_note",
        failed_conditions=tuple(failures),
    )


def _rebuild_gate_decision(record: Mapping[str, Any], policy: GatePolicy) -> GateDecision:
    bracket = record.get("value_bracket") or {}
    min_b = bracket.get("min_success_at_delta") or {}
    null_b = bracket.get("null_diagnostic") or {}
    realized = bracket.get("realized") or {}
    checks = record.get("gate_checks") or {}
    obj_list = record.get("all_objections")
    if not isinstance(obj_list, Sequence):
        single = record.get("surviving_objection")
        obj_list = [single] if isinstance(single, Mapping) else []
    if record.get("gate_stage") == "Gate_4_5_Post_Probe_ScaleUp":
        return decide_gate_4_5(
            Gate45Input(
                gate_b_state=realized.get("gate_b_state"),
                replication_passed=bool(realized.get("replication_passed")),
                measured_effect=realized.get("measured_effect"),
                contract_delta=min_b.get("delta"),
                realized_mid_outcome=(realized.get("anchor_duels") or {}).get("mid") or "undetermined",
                objections=obj_list,
                h_filter_fatal_contradictions=checks.get("h_filter_fatal_contradictions") or (),
                unresolved_claim_ids_at_probe_scale=checks.get("unresolved_claim_ids_at_probe_scale") or (),
                mdl_gain=checks.get("mdl_gain"),
                y_new_verified=bool(checks.get("y_new_verified")),
                closed_objection_ids=checks.get("closed_objection_ids") or (),
                null_diagnostic_passed_gate15=bool(checks.get("null_diagnostic_passed_gate15")),
            ),
            policy,
        )
    nearest_outcomes = [row.get("outcome", "undetermined") for row in (min_b.get("nearest_peer_duels") or ())]
    probes = record.get("probe_targets") or ()
    return decide_gate_1_5(
        Gate15Input(
            min_success_duels=min_b.get("anchor_duels") or {},
            nearest_peer_duels=nearest_outcomes,
            admissible_discriminating_probe=any(bool(p.get("admissible")) for p in probes),
            cohort_status=str((record.get("peer_set") or {}).get("cohort_status") or "ok"),
            consequential_diagnostic=checks.get("consequential_diagnostic") or {},
            objections=obj_list,
            tiebreak_escalation_used=bool(min_b.get("tiebreak_escalation_used")),
            tiebreak_clears_low=bool(min_b.get("tiebreak_clears_low")),
            probe_cost_tier=str(probes[0].get("cost_tier") or "low") if probes else "low",
            draft_revision=int(record.get("draft_revision", 0)),
        ),
        policy,
    )


def apply_policy(proposal_record: Mapping[str, Any], policy: GatePolicy) -> PolicyApplication:
    """Re-evaluate Gate 1.5/4.5 against the supplied GatePolicy; interactive mode never kills."""
    bracket = proposal_record.get("value_bracket") or {}
    if bracket.get("exploratory_no_delta"):
        return PolicyApplication(routing_decision="exploratory_no_delta", reason="delta_omitted")
    decision = _rebuild_gate_decision(proposal_record, policy)
    if policy.mode == "interactive_advisory" or proposal_record.get("mode") == "interactive_advisory":
        return PolicyApplication(
            routing_decision="advisory_only",
            reason="interactive_advisory_never_kills",
            upside_required=decision.upside_required,
            probe_cap_at_min_delta=decision.probe_cap_at_min_delta,
            failed_conditions=decision.failed_conditions,
        )
    routing_map = {
        "KILL": "archive_verified_witness",
        "HOLD": "hold",
        "PASS_TO_PROBE": "pass_to_probe",
        "PASS_TO_FULL_SCALE": "pass_to_full_scale",
        "STOP": decision.reason,
        "STOP_DIAGNOSTIC": decision.reason,
    }
    return PolicyApplication(
        routing_decision=routing_map.get(decision.decision, "hold"),
        reason=decision.reason,
        upside_required=decision.upside_required,
        probe_cap_at_min_delta=decision.probe_cap_at_min_delta,
        hold_reason=decision.hold_reason,
        failed_conditions=decision.failed_conditions,
    )


def lint_pass1_open_comparisons(
    dossier: Mapping[str, Any],
    ledger_dict: Mapping[str, Any],
) -> list[str]:
    """Enforce Invariant I1: planned entries never emit supported status or measured values."""
    planned_claims = {
        str(claim.get("id"))
        for claim in (ledger_dict.get("claims") or ())
        if claim.get("evidence_status") == "planned"
    }
    violations: list[str] = []
    for comp in dossier.get("internal_counterfactual_comparisons") or ():
        cid = str(comp.get("claim_id") or "")
        if cid in planned_claims and str(comp.get("proposed_value") or "unknown").strip().lower() != "unknown":
            violations.append(f"Planned claim {cid} carries non-unknown proposed_value.")
    for abl in dossier.get("causal_replacement_ablations") or ():
        cid = str(abl.get("claim_id") or "")
        if cid in planned_claims and str(abl.get("status") or "").lower() == "supported":
            violations.append(f"Planned claim {cid} carries supported ablation in Pass 1.")
    return violations


def lint_parity_card_blinding(card_text: str) -> list[str]:
    """Verify a parity card contains zero candidate-only maturity tokens or execution traces."""
    violations: list[str] = []
    for token in FORBIDDEN_PARITY_TOKENS:
        pattern = re.compile(rf"(?<![a-zA-Z0-9_]){re.escape(token)}(?![a-zA-Z0-9_])", re.IGNORECASE)
        if pattern.search(card_text):
            violations.append(f"forbidden_token:{token}")
    for trace_re in EXECUTION_TRACE_PATTERNS:
        if trace_re.search(card_text):
            violations.append(f"execution_trace:{trace_re.pattern}")
    return violations
