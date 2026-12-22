"""Pure deterministic finite-state machine and durable event reducer for CBE."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from cbe.contracts import ContractError, ReconcileRequiredError
from cbe.enums import FsmState, GateB, OperatingMode
from cbe.state.budgets import OuterPolicy, ResourceSpend, check_resource_expenditure
from cbe.state.store import ClusterRuntime, RunState

_FATAL_GATE45_CONDITIONS: frozenset[str] = frozenset(
    {
        "h_filter_thesis_fatal",
        "nearest_peer_subsumption_or_trivial",
        "toy_guard_mdl_failed",
        "gate_b_not_persistent",
        "replication_failed",
        "y_new_unverified",
        "cbe_blocked_fatal",
    }
)
_DIAGNOSTIC_ONLY_CONDITIONS: frozenset[str] = frozenset(
    {"scale_up_necessity_empty", "realized_did_not_clear_mid", "envelope_ratchet_fallback_s11a"}
)
_TERMINAL_OR_DRIFT_STATES: frozenset[FsmState] = frozenset(
    {
        FsmState.CONTRACT_DRIFT_HALT,
        FsmState.T_DIAGNOSTIC_NOTE,
        FsmState.T_EXHAUSTED,
        FsmState.T_COMPLETED_SEALED,
    }
)
_WAIT_STATES: frozenset[FsmState] = frozenset(
    {FsmState.WAIT_HUMAN, FsmState.WAIT_WORKER, FsmState.RECONCILE}
)
_FULL_SCALE_STATES: frozenset[FsmState] = frozenset(
    {
        FsmState.S12_CONTRACT_LOCK,
        FsmState.S13_ARIS_SCALE,
        FsmState.S14_DRAFT_AND_AUDIT,
        FsmState.S15_GAP_ROUTER,
        FsmState.S16_SCIENCE_FREEZE,
        FsmState.S17_SEALED_EVAL,
    }
)
CHECKPOINT_LEGAL_VERBS: dict[str, frozenset[str]] = {
    "H1": frozenset({"proceed", "archive", "switch_cluster"}),
    "H2": frozenset({"scale_up", "scale_up_diagnostic_matrix", "stop_as_diagnostic_note", "archive", "switch_cluster"}),
    "H3": frozenset({"reopen_gate_4_5", "stop_as_diagnostic_note", "archive", "extend_1_round_signed"}),
    "H4": frozenset({"approve_sealed_evaluate", "abort"}),
}


@dataclass(frozen=True)
class DomainEvent:
    """Typed event driving one pure state transition."""

    kind: str
    payload: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TransitionOutcome:
    """Updated state snapshot plus explicit side-effect directives for the runner."""

    next_state: RunState
    directives: tuple[str, ...] = ()


def native_gate15_to_event(record: Mapping[str, Any]) -> DomainEvent:
    """Convert a native P-Accept Gate 1.5 record reading nested bracket and gate_checks."""
    bracket = record.get("value_bracket") or {}
    if bracket.get("exploratory_no_delta"):
        raise ContractError("Gate 1.5 exploratory_no_delta records cannot pass automated routing.")
    checks = record.get("gate_checks") or {}
    null_diag = bracket.get("null_diagnostic") or {}
    null_flag = bool(checks.get("null_diagnostic_passed_gate15"))
    low_anchor = (null_diag.get("anchor_duels") or {}).get("low")
    if null_flag and low_anchor not in {None, "win"}:
        raise ContractError(f"Inconsistent Gate 1.5 null diagnostic flag with low anchor={low_anchor!r}.")
    return DomainEvent(
        "GATE_1_5_RESULT",
        {
            "routing_decision": record["routing_decision"],
            "hold_reason": record.get("hold_reason"),
            "cache_hit": bool(record.get("cache_hit")),
            "upside_required": bool(bracket.get("upside_required")),
            "null_diagnostic_passed": null_flag,
        },
    )


def _extract_anchor_duels(record: Mapping[str, Any]) -> dict[str, str]:
    realized = (record.get("value_bracket") or {}).get("realized") or {}
    raw_duels = realized.get("anchor_duels") or {}
    if not isinstance(raw_duels, Mapping):
        return {}
    return {str(k): str(v) for k, v in raw_duels.items() if v is not None and str(v).strip()}


def native_gate45_to_event(
    record: Mapping[str, Any],
    *,
    existing_artifacts_cover_scope: bool = False,
) -> DomainEvent:
    """Convert a native P-Accept Gate 4.5 record preserving failed_conditions and anchor_duels."""
    failed = tuple(str(cond) for cond in (record.get("failed_conditions") or ()))
    return DomainEvent(
        "GATE_4_5_RESULT",
        {
            "routing_decision": record["routing_decision"],
            "hold_reason": record.get("hold_reason"),
            "failed_conditions": failed,
            "anchor_duels": _extract_anchor_duels(record),
            "existing_artifacts_cover_scope": existing_artifacts_cover_scope,
        },
    )


def _active_cluster(state: RunState) -> dict[str, Any]:
    if not state.active_cluster_id:
        raise ContractError(f"State {state.fsm_state.value} requires active_cluster_id.")
    cluster_entry = state.clusters.get(state.active_cluster_id)
    if cluster_entry is None:
        raise ContractError(f"Unknown active cluster {state.active_cluster_id!r}.")
    return cluster_entry


def _clear_reopen_state(cluster: dict[str, Any]) -> None:
    cluster["reopen_gate_4_5_active"] = False
    cluster["scale_execution_mode"] = "normal"


def _archive_to_select(state: RunState, cluster_status: str, *directives: str) -> TransitionOutcome:
    cluster = _active_cluster(state)
    cluster["status"] = cluster_status
    _clear_reopen_state(cluster)
    state.active_cluster_id = None
    state.fsm_state = FsmState.S2_PORTFOLIO_SELECT
    return TransitionOutcome(state, directives)


def _pause_human(state: RunState, checkpoint: str, *directives: str) -> TransitionOutcome:
    state.return_state = state.fsm_state
    state.pending_checkpoint = checkpoint
    state.fsm_state = FsmState.WAIT_HUMAN
    return TransitionOutcome(state, directives)


def _apply_expenditure(state: RunState, payload: Mapping[str, Any], policy: OuterPolicy) -> list[str]:
    state.budget_usd_spent += float(payload.get("delta_usd", 0.0))
    state.budget_gpu_hours_spent += float(payload.get("delta_gpu_hours", 0.0))
    state.budget_debug_gpu_seconds_spent += float(payload.get("delta_debug_gpu_seconds", 0.0))
    state.budget_tokens_spent += int(payload.get("delta_tokens", 0))
    effective_state = (
        state.return_state
        if state.fsm_state in _WAIT_STATES and state.return_state
        else state.fsm_state
    )
    is_full = (
        (effective_state in _FULL_SCALE_STATES)
        or (state.reopen_gate_4_5_used > 0)
        or any(
            bool(entry.get("contract_lock_sha256")) or bool(entry.get("reopen_gate_4_5_active"))
            for entry in state.clusters.values()
        )
    )
    return check_resource_expenditure(
        ResourceSpend(state.budget_usd_spent, state.budget_gpu_hours_spent, state.budget_debug_gpu_seconds_spent),
        policy,
        is_full_scale=is_full,
    )


def _on_init(state: RunState, event: DomainEvent, _policy: OuterPolicy) -> TransitionOutcome:
    if event.kind != "COMPAT_VERIFIED":
        raise ContractError(f"Invalid event {event.kind} for S0_INIT.")
    state.fsm_state = FsmState.S1_EXTRACT
    return TransitionOutcome(state, ("run_extract",))


def _on_extract(state: RunState, event: DomainEvent, policy: OuterPolicy) -> TransitionOutcome:
    if event.kind != "EXTRACT_DONE":
        raise ContractError(f"Invalid event {event.kind} for S1_EXTRACT.")
    state.extract_rounds_used += 1
    has_candidates = bool(event.payload.get("candidate_count", 0))
    if not has_candidates and state.extract_rounds_used >= policy.max_extract_rounds:
        state.fsm_state = FsmState.T_EXHAUSTED
        return TransitionOutcome(state, ("portfolio_exhausted",))
    state.fsm_state = FsmState.S2_PORTFOLIO_SELECT
    return TransitionOutcome(state, ("select_cluster",))


def _on_select(state: RunState, event: DomainEvent, policy: OuterPolicy) -> TransitionOutcome:
    if event.kind == "QUEUE_EMPTY":
        if state.extract_rounds_used < policy.max_extract_rounds:
            state.fsm_state = FsmState.S1_EXTRACT
            return TransitionOutcome(state, ("run_extract",))
        state.fsm_state = FsmState.T_EXHAUSTED
        return TransitionOutcome(state, ("portfolio_exhausted",))
    if event.kind != "CLUSTER_SELECTED":
        raise ContractError(f"Invalid event {event.kind} for S2_PORTFOLIO_SELECT.")
    if state.clusters_tried >= policy.max_clusters_tried:
        state.fsm_state = FsmState.T_EXHAUSTED
        return TransitionOutcome(state, ("max_clusters_reached",))
    cluster_id = str(event.payload["cluster_id"])
    if cluster_id in state.clusters:
        raise ContractError(f"Cluster {cluster_id!r} already exists; refusing to reset fork history.")
    runtime = ClusterRuntime(
        cluster_id=cluster_id,
        claim_expansion_enabled=bool(event.payload.get("claim_expansion_enabled", False)),
    )
    state.clusters[cluster_id] = runtime.__dict__
    state.active_cluster_id = cluster_id
    state.clusters_tried += 1
    state.fsm_state = FsmState.S3_GATE_1_5_PREP
    return TransitionOutcome(state, ("prepare_gate_1_5",))


def _on_gate15_prep(state: RunState, event: DomainEvent, _policy: OuterPolicy) -> TransitionOutcome:
    if event.kind != "LEDGER_READY":
        raise ContractError(f"Invalid event {event.kind} for S3_GATE_1_5_PREP.")
    state.fsm_state = FsmState.S4_GATE_1_5_EVAL
    return TransitionOutcome(state, ("evaluate_gate_1_5",))


def _resolve_gate15_hold(state: RunState, event: DomainEvent, policy: OuterPolicy) -> TransitionOutcome:
    cluster = _active_cluster(state)
    hold_reason = str(event.payload.get("hold_reason") or "")
    if hold_reason == "HOLD_WEAK_RANK":
        return _archive_to_select(state, "C_DEFERRED_HOLD", "record_deferred_weak_rank")
    if hold_reason == "HOLD_EXPAND_COHORT":
        if cluster["cohort_expansions_used"] >= policy.max_cohort_expansions:
            return _archive_to_select(state, "C_DEFERRED_HOLD", "cohort_expansion_exhausted")
        cluster["cohort_expansions_used"] += 1
        return TransitionOutcome(state, ("expand_cohort_and_rerun_gate_1_5",))
    if event.payload.get("cache_hit") or cluster["draft_revisions_used"] >= policy.max_draft_revisions:
        return _archive_to_select(state, "C_DEFERRED_HOLD", "hold_revision_stopped")
    cluster["draft_revisions_used"] += 1
    state.fsm_state = FsmState.S3_GATE_1_5_PREP
    return TransitionOutcome(state, ("structural_draft_revision",))


def _on_gate15_eval(state: RunState, event: DomainEvent, policy: OuterPolicy) -> TransitionOutcome:
    if event.kind != "GATE_1_5_RESULT":
        raise ContractError(f"Invalid event {event.kind} for S4_GATE_1_5_EVAL.")
    decision = str(event.payload["routing_decision"])
    cluster = _active_cluster(state)
    if decision == "archive_verified_witness":
        return _archive_to_select(state, "C_ARCHIVED_KILLED", "write_erl_fatality_witness")
    if decision == "hold":
        return _resolve_gate15_hold(state, event, policy)
    if decision == "pass_to_probe":
        cluster["sealed"] = True
        cluster["upside_required_at_g15"] = bool(event.payload.get("upside_required"))
        cluster["gate15_null_diagnostic_passed"] = bool(event.payload.get("null_diagnostic_passed"))
        state.fsm_state = FsmState.S5_SYNTHESIZE
        if state.mode is OperatingMode.INTERACTIVE_SCIENTIST:
            return _pause_human(state, "H1", "seal_epoch_1_5", "breakpoint_alpha_awaiting_pi")
        return TransitionOutcome(state, ("seal_epoch_1_5",))
    raise ContractError(f"Unsupported Gate 1.5 routing_decision: {decision!r}")


def _on_synthesize(state: RunState, event: DomainEvent, _policy: OuterPolicy) -> TransitionOutcome:
    if event.kind != "PROBE_SPEC_LOCKED":
        raise ContractError(f"Invalid event {event.kind} for S5_SYNTHESIZE.")
    state.fsm_state = FsmState.S6_S0_FLIGHT_CHECK
    return TransitionOutcome(state, ("run_s0_flight_check",))


def _on_s0_flight_check(state: RunState, event: DomainEvent, policy: OuterPolicy) -> TransitionOutcome:
    cluster = _active_cluster(state)
    if event.kind == "FLIGHT_OK":
        state.fsm_state = FsmState.S7_OBSERVE
        return TransitionOutcome(state, ("run_observe",))
    if event.kind != "ENV_ABORT":
        raise ContractError(f"Invalid event {event.kind} for S6_S0_FLIGHT_CHECK.")
    if cluster["setup_env_swaps_used"] >= policy.max_setup_env_swaps:
        if cluster.get("claim_expansion_active", False):
            return _route_expansion_attempt_failure(state, cluster, policy, "write_ecl_repo_defect_and_defer")
        return _archive_to_select(state, "C_DEFERRED_INFRA", "write_ecl_repo_defect_and_defer")
    cluster["setup_env_swaps_used"] += 1
    state.fsm_state = FsmState.S5_SYNTHESIZE
    return TransitionOutcome(state, ("write_ecl_repo_defect", "swap_backup_repo"))


def _budget_allows_compounding(state: RunState, event: DomainEvent, policy: OuterPolicy) -> bool:
    return (
        bool(event.payload.get("budget_headroom_ok", True))
        and state.budget_usd_spent < 0.70 * policy.llm_cost_usd_probe
        and state.budget_gpu_hours_spent < 0.70 * policy.probe_gpu_hours_cap
    )


def _anchor_duel_is_non_win(event: DomainEvent, stratum: str) -> bool:
    anchor_duels = event.payload.get("anchor_duels") or {}
    if not isinstance(anchor_duels, Mapping) or stratum not in anchor_duels:
        return False
    raw = anchor_duels.get(stratum)
    if raw is None or not str(raw).strip():
        return False
    return str(raw).strip().lower() != "win"


def _rounds_remaining(cluster: Mapping[str, Any], policy: OuterPolicy, round_cap: int) -> bool:
    max_rounds = min(round_cap, policy.max_test_expansion_forks)
    return (
        bool(cluster.get("claim_expansion_enabled", False))
        and not bool(cluster.get("reopen_gate_4_5_active", False))
        and int(cluster.get("claim_attempt_r", 0)) < max_rounds
        and int(cluster.get("test_expansion_forks_used", 0)) < policy.max_test_expansion_forks
    )


def _rescue_rounds_remaining(cluster: Mapping[str, Any], policy: OuterPolicy) -> bool:
    return _rounds_remaining(cluster, policy, 1)


def _compounding_rounds_remaining(cluster: Mapping[str, Any], policy: OuterPolicy) -> bool:
    return _rounds_remaining(cluster, policy, 2)


def _promote_best_to_s12(
    state: RunState, cluster: dict[str, Any], *extra_directives: str
) -> TransitionOutcome:
    cluster["claim_expansion_active"] = False
    cluster["reopen_gate_4_5_active"] = False
    cluster["scale_execution_mode"] = "normal"
    if cluster.get("operator_lock_sha256"):
        cluster["method_unlocked"] = True
    state.fsm_state = FsmState.S12_CONTRACT_LOCK
    directives = (*extra_directives, "promote_e_best_to_s12", "seal_epoch_4_5_and_4_8")
    if state.mode in {OperatingMode.INTERACTIVE_SCIENTIST, OperatingMode.SHADOW_AUTONOMOUS}:
        return _pause_human(state, "H2", *directives, "breakpoint_beta_awaiting_pi")
    return TransitionOutcome(state, directives)


def _begin_expansion_retry(state: RunState, cluster: dict[str, Any], *directives: str) -> TransitionOutcome:
    cluster["test_expansion_forks_used"] = int(cluster.get("test_expansion_forks_used", 0)) + 1
    cluster["contract_revision"] = int(cluster.get("contract_revision", 1)) + 1
    cluster["claim_attempt_r"] = int(cluster.get("claim_attempt_r", 0)) + 1
    cluster["claim_expansion_active"] = True
    cluster["method_unlocked"] = False
    state.fsm_state = FsmState.S5_SYNTHESIZE
    return TransitionOutcome(state, directives)


def _route_expansion_attempt_failure(
    state: RunState, cluster: dict[str, Any], policy: OuterPolicy, reason_directive: str
) -> TransitionOutcome:
    if cluster.get("mid_cleared_best", False):
        return _promote_best_to_s12(state, cluster, reason_directive)
    if _rescue_rounds_remaining(cluster, policy):
        return _begin_expansion_retry(state, cluster, reason_directive, "expand_claim_for_gate_4_5")
    cluster["claim_expansion_active"] = False
    cluster["method_unlocked"] = False
    _clear_reopen_state(cluster)
    state.fsm_state = FsmState.S11A_DIAG_NOTE
    return TransitionOutcome(state, (reason_directive, "strip_operator_t", "export_zero_gpu_diagnostic_note"))


def _on_observe_null(state: RunState, gate_b: GateB, event: DomainEvent, policy: OuterPolicy) -> TransitionOutcome:
    cluster = _active_cluster(state)
    null_directive = "write_ecl_and_erl_resolved" if gate_b is GateB.RESOLVED else "write_erl_disconfirmed_only"
    if cluster.get("claim_expansion_active", False):
        return _route_expansion_attempt_failure(state, cluster, policy, null_directive)
    directives = [null_directive]
    if cluster["gate15_null_diagnostic_passed"]:
        if cluster["scope_retreat_forks_used"] >= policy.max_scope_retreat_forks:
            directives.append("null_reuse_retreat_budget_exhausted")
            return _archive_to_select(state, f"C_ARCHIVED_{gate_b.value}", *directives)
        cluster["scope_retreat_forks_used"] += 1
        h0_class = str(event.payload.get("h0_class") or "")
        if h0_class and h0_class not in state.promoted_h0_classes:
            state.promoted_h0_classes.append(h0_class)
        state.fsm_state = FsmState.S10_GATE_4_5_EVAL
        directives.append("route_null_diagnostic_reuse_suppress_dup_q1")
        return TransitionOutcome(state, tuple(directives))
    directives.append("check_ecl_confounder_q1_promotion")
    return _archive_to_select(state, f"C_ARCHIVED_{gate_b.value}", *directives)


def _increment_probe_counter(cluster: dict[str, Any], keys: tuple[str, str], probe_id: str | None, limit: int) -> bool:
    map_key, flat_key = keys
    if probe_id:
        bucket = cluster.setdefault(map_key, {})
        used = int(bucket.get(probe_id, 0))
        if used >= limit:
            return False
        bucket[probe_id] = used + 1
    elif cluster[flat_key] >= limit:
        return False
    cluster[flat_key] += 1
    return True


def _on_observe_retry(state: RunState, gate_b: GateB, event: DomainEvent, policy: OuterPolicy) -> TransitionOutcome:
    cluster = _active_cluster(state)
    probe_id = str(event.payload["probe_id"]) if event.payload.get("probe_id") else None
    if gate_b is GateB.INVALID:
        if not _increment_probe_counter(cluster, ("debug_by_probe_id", "sci_debug_used"), probe_id, policy.max_sci_debug_retries):
            if cluster.get("claim_expansion_active", False):
                return _route_expansion_attempt_failure(state, cluster, policy, "sci_debug_exhausted")
            return _archive_to_select(state, "C_HALTED_INVALID", "sci_debug_exhausted")
        state.fsm_state = FsmState.S5_SYNTHESIZE
        return TransitionOutcome(state, ("debug_non_scientific_retry",))
    if gate_b is GateB.UNDERPOWERED:
        if not _increment_probe_counter(cluster, ("power_by_probe_id", "power_topup_used"), probe_id, policy.max_power_topups):
            if cluster.get("claim_expansion_active", False):
                return _route_expansion_attempt_failure(state, cluster, policy, "power_topup_exhausted")
            return _archive_to_select(state, "C_HALTED_UNDERPOWERED", "power_topup_exhausted")
        return TransitionOutcome(state, ("expand_sample_power_topup",))
    if cluster["split_probes_used"] >= policy.max_split_probes:
        if cluster.get("claim_expansion_active", False):
            return _route_expansion_attempt_failure(state, cluster, policy, "split_probe_exhausted")
        return _archive_to_select(state, "C_ARCHIVED_AMBIGUOUS", "split_probe_exhausted")
    if not event.payload.get("preregistered_split", False):
        if cluster["test_expansion_forks_used"] >= policy.max_test_expansion_forks:
            if cluster.get("claim_expansion_active", False):
                return _route_expansion_attempt_failure(state, cluster, policy, "split_fork_budget_exhausted")
            return _archive_to_select(state, "C_ARCHIVED_AMBIGUOUS", "split_fork_budget_exhausted")
        cluster["test_expansion_forks_used"] += 1
    cluster["split_probes_used"] += 1
    state.fsm_state = FsmState.S5_SYNTHESIZE
    return TransitionOutcome(state, ("synthesize_sharper_split_probe",))


def _on_observe(state: RunState, event: DomainEvent, policy: OuterPolicy) -> TransitionOutcome:
    if event.kind != "OBSERVATION_RECORDED":
        raise ContractError(f"Invalid event {event.kind} for S7_OBSERVE.")
    gate_b = GateB(str(event.payload["gate_b_state"]))
    _active_cluster(state)["last_gate_b_state"] = gate_b.value
    if gate_b in {GateB.INVALID, GateB.UNDERPOWERED, GateB.AMBIGUOUS}:
        return _on_observe_retry(state, gate_b, event, policy)
    if gate_b in {GateB.RESOLVED, GateB.DISCONFIRMED}:
        return _on_observe_null(state, gate_b, event, policy)
    if event.payload.get("sub_delta_positive"):
        cluster = _active_cluster(state)
        if cluster.get("claim_expansion_active", False):
            return _route_expansion_attempt_failure(state, cluster, policy, "write_erl_contract_failed_sub_delta")
        return _archive_to_select(state, "C_FAILED_SUB_DELTA", "write_erl_contract_failed_sub_delta")
    if not event.payload.get("replication_passed"):
        raise ContractError("PERSISTENT transition to S8_COMPRESS requires replication_passed=True.")
    state.fsm_state = FsmState.S8_COMPRESS
    return TransitionOutcome(state, ("run_bps_mdl_compress",))


def _on_compress(state: RunState, event: DomainEvent, policy: OuterPolicy) -> TransitionOutcome:
    if event.kind == "COMPRESS_FAILED":
        cluster = _active_cluster(state)
        if cluster.get("claim_expansion_active", False):
            return _route_expansion_attempt_failure(state, cluster, policy, "write_erl_compress_failed")
        return _archive_to_select(state, "C_ARCHIVED_COMPRESS_FAILED", "write_erl_compress_failed")
    if event.kind != "COMPRESS_VERIFIED":
        raise ContractError(f"Invalid event {event.kind} for S8_COMPRESS.")
    state.fsm_state = FsmState.S9_VERIFY_Y_NEW
    return TransitionOutcome(state, ("lock_and_run_y_new",))


def _on_verify_y_new(state: RunState, event: DomainEvent, policy: OuterPolicy) -> TransitionOutcome:
    cluster = _active_cluster(state)
    if event.kind == "Y_NEW_FAILED":
        if cluster.get("claim_expansion_active", False):
            return _route_expansion_attempt_failure(state, cluster, policy, "write_erl_y_new_failed")
        return _archive_to_select(state, "C_ARCHIVED_Y_NEW_FAILED", "write_erl_y_new_failed")
    if event.kind != "Y_NEW_VERIFIED":
        raise ContractError(f"Invalid event {event.kind} for S9_VERIFY_Y_NEW.")
    if cluster["reopen_gate_4_5_active"]:
        state.fsm_state = FsmState.S10_GATE_4_5_EVAL
        return TransitionOutcome(state, ("evaluate_gate_4_5_reopen",))
    directives = ["proceed_to_s9_5_m2m_prep"]
    if not event.payload.get("track_a_subset_ok", False):
        if cluster["test_expansion_forks_used"] >= policy.max_test_expansion_forks:
            if cluster.get("claim_expansion_active", False):
                return _route_expansion_attempt_failure(state, cluster, policy, "track_b_fork_budget_exhausted")
            return _archive_to_select(state, "C_ARCHIVED_FORK_EXHAUSTED", "track_b_fork_budget_exhausted")
        cluster["test_expansion_forks_used"] += 1
        cluster["contract_revision"] += 1
        directives.append("fork_track_b_y_new")
    state.fsm_state = FsmState.S9_5_M2M_PREP
    return TransitionOutcome(state, tuple(directives))


def _on_m2m_prep(state: RunState, event: DomainEvent, policy: OuterPolicy) -> TransitionOutcome:
    cluster = _active_cluster(state)
    if event.kind == "M2M_DIAGNOSTIC_ONLY":
        cluster["method_unlocked"] = False
        state.fsm_state = FsmState.S10_GATE_4_5_EVAL
        return TransitionOutcome(state, ("evaluate_gate_4_5_diagnostic",))
    if event.kind != "M2M_OPERATOR_LOCKED":
        raise ContractError(f"Invalid event {event.kind} for S9_5_M2M_PREP.")
    if cluster.get("claim_expansion_enabled", False):
        supplied_sha = event.payload.get("m2m_lock_sha256")
        existing_sha = cluster.get("operator_lock_sha256")
        if existing_sha:
            if supplied_sha != existing_sha:
                raise ContractError(
                    f"Operator lock digest mismatch on re-entry: {supplied_sha!r} != {existing_sha!r}."
                )
            cluster["method_unlocked"] = True
        else:
            cluster["contract_revision"] = int(cluster.get("contract_revision", 1)) + 1
            cluster["method_unlocked"] = True
            cluster["operator_lock_sha256"] = supplied_sha
        state.fsm_state = FsmState.S10_GATE_4_5_EVAL
        return TransitionOutcome(state, ("evaluate_gate_4_5_with_operator",))
    if cluster["test_expansion_forks_used"] >= policy.max_test_expansion_forks:
        return _archive_to_select(state, "C_ARCHIVED_FORK_EXHAUSTED", "m2m_fork_budget_exhausted")
    cluster["test_expansion_forks_used"] += 1
    cluster["contract_revision"] += 1
    cluster["method_unlocked"] = True
    cluster["operator_lock_sha256"] = event.payload.get("m2m_lock_sha256")
    state.fsm_state = FsmState.S10_GATE_4_5_EVAL
    return TransitionOutcome(state, ("evaluate_gate_4_5_with_operator",))


def _maybe_retry_expansion(
    state: RunState, cluster: dict[str, Any], event: DomainEvent, failed: frozenset[str], policy: OuterPolicy
) -> TransitionOutcome | None:
    if failed == frozenset({"open_addressable_objections"}):
        if cluster["objection_closure_retries_used"] < 1 and cluster["test_expansion_forks_used"] < policy.max_test_expansion_forks:
            cluster["objection_closure_retries_used"] += 1
            cluster["test_expansion_forks_used"] += 1
            state.fsm_state = FsmState.S5_SYNTHESIZE
            return TransitionOutcome(state, ("retry_open_addressable_objection_probe",))
        return _archive_to_select(state, "C_ARCHIVED_OPEN_OBJECTION", "write_erl_open_objection")
    if (
        failed == frozenset({"realized_did_not_clear_mid"})
        and not _anchor_duel_is_non_win(event, "low")
        and _rescue_rounds_remaining(cluster, policy)
    ):
        return _begin_expansion_retry(state, cluster, "expand_claim_for_gate_4_5")
    return None


def _route_stop_diagnostic(state: RunState, event: DomainEvent, policy: OuterPolicy) -> TransitionOutcome:
    cluster = _active_cluster(state)
    was_reopen = bool(cluster.get("reopen_gate_4_5_active", False))
    _clear_reopen_state(cluster)
    if cluster.get("mid_cleared_best", False) and cluster.get("claim_expansion_active", False) and not was_reopen:
        return _promote_best_to_s12(state, cluster, "stop_compounding_promote_e_best")
    failed = frozenset(str(cond) for cond in (event.payload.get("failed_conditions") or ()))
    if failed & _FATAL_GATE45_CONDITIONS:
        if cluster.get("claim_expansion_active", False):
            return _route_expansion_attempt_failure(state, cluster, policy, "write_erl_gate45_fatal")
        cluster["method_unlocked"] = False
        cluster["claim_expansion_active"] = False
        return _archive_to_select(state, "C_ARCHIVED_GATE45_FATAL", "write_erl_gate45_fatal")
    retried = _maybe_retry_expansion(state, cluster, event, failed, policy)
    if retried is not None:
        return retried
    cluster["claim_expansion_active"] = False
    if failed <= _DIAGNOSTIC_ONLY_CONDITIONS:
        cluster["method_unlocked"] = False
        state.fsm_state = FsmState.S11A_DIAG_NOTE
        return TransitionOutcome(state, ("strip_operator_t", "export_zero_gpu_diagnostic_note"))
    return _archive_to_select(state, "C_ARCHIVED_GATE45_STOP", "write_erl_gate45_stop")


def _on_gate45_eval(state: RunState, event: DomainEvent, policy: OuterPolicy) -> TransitionOutcome:
    if event.kind != "GATE_4_5_RESULT":
        raise ContractError(f"Invalid event {event.kind} for S10_GATE_4_5_EVAL.")
    cluster = _active_cluster(state)
    decision = str(event.payload["routing_decision"])
    if decision == "pass_to_full_scale":
        if not cluster["reopen_gate_4_5_active"]:
            cluster["mid_cleared_best"] = True
            ratchet_accepted = bool(event.payload.get("ratchet_accepted", True))
            if (
                _anchor_duel_is_non_win(event, "high")
                and ratchet_accepted
                and _budget_allows_compounding(state, event, policy)
                and _compounding_rounds_remaining(cluster, policy)
            ):
                return _begin_expansion_retry(state, cluster, "expand_claim_compound_to_high")
        cluster["claim_expansion_active"] = False
        is_fast_path = bool(cluster["reopen_gate_4_5_active"] and event.payload.get("existing_artifacts_cover_scope"))
        if is_fast_path:
            cluster["scale_execution_mode"] = "rebind_only"
            seal_directive = "seal_rev2_fast_path"
        else:
            cluster["reopen_gate_4_5_active"] = False
            cluster["scale_execution_mode"] = "normal"
            seal_directive = "seal_epoch_4_5_and_4_8"
        state.fsm_state = FsmState.S12_CONTRACT_LOCK
        if state.mode in {OperatingMode.INTERACTIVE_SCIENTIST, OperatingMode.SHADOW_AUTONOMOUS}:
            return _pause_human(state, "H2", seal_directive, "breakpoint_beta_awaiting_pi")
        return TransitionOutcome(state, (seal_directive,))
    if decision == "pass_diagnostic_matrix":
        cluster["claim_expansion_active"] = False
        cluster["method_unlocked"] = False
        cluster["reopen_gate_4_5_active"] = False
        cluster["scale_execution_mode"] = "diagnostic_matrix"
        state.fsm_state = FsmState.S12_CONTRACT_LOCK
        return TransitionOutcome(state, ("seal_diagnostic_matrix_contract",))
    if decision == "stop_as_diagnostic_note":
        return _route_stop_diagnostic(state, event, policy)
    if decision in {"hold", "null_diagnostic_reuse", "contract_failed_sub_delta", "null_outcome_stopped"}:
        if cluster.get("mid_cleared_best", False) and cluster.get("claim_expansion_active", False) and not cluster.get("reopen_gate_4_5_active", False):
            return _promote_best_to_s12(state, cluster, "stop_compounding_promote_e_best")
        if decision == "hold":
            _clear_reopen_state(cluster)
            state.fsm_state = FsmState.S7_OBSERVE
            return TransitionOutcome(state, ("return_to_observe_for_inconclusive_gate45",))
        if decision == "null_diagnostic_reuse":
            cluster["claim_expansion_active"] = False
            cluster["method_unlocked"] = False
            _clear_reopen_state(cluster)
            state.fsm_state = FsmState.S11A_DIAG_NOTE
            return TransitionOutcome(state, ("strip_operator_t", "export_zero_gpu_diagnostic_note"))
        return _archive_to_select(state, f"C_{decision.upper()}", "write_erl_gate45_stop")
    raise ContractError(f"Unsupported Gate 4.5 routing_decision: {decision!r}")


def _on_diag_note(state: RunState, event: DomainEvent, _policy: OuterPolicy) -> TransitionOutcome:
    if event.kind == "DIAG_NOTE_EXPORTED_STOP":
        state.fsm_state = FsmState.T_DIAGNOSTIC_NOTE
        return TransitionOutcome(state, ("diagnostic_note_complete",))
    if event.kind == "DIAG_NOTE_CONTINUE":
        return _archive_to_select(state, "C_DIAGNOSTIC_NOTE", "select_next_cluster")
    raise ContractError(f"Invalid event {event.kind} for S11A_DIAG_NOTE.")


def _on_contract_lock(state: RunState, event: DomainEvent, _policy: OuterPolicy) -> TransitionOutcome:
    if event.kind != "CONTRACT_LOCKED":
        raise ContractError(f"Invalid event {event.kind} for S12_CONTRACT_LOCK.")
    cluster = _active_cluster(state)
    cluster["contract_lock_sha256"] = event.payload.get("research_contract_sha256")
    state.fsm_state = FsmState.S13_ARIS_SCALE
    rebind = cluster.get("scale_execution_mode") == "rebind_only"
    directive = "rebind_result_to_claim_only" if rebind else "run_aris_experiment_bridge"
    return TransitionOutcome(state, (directive,))


def _on_aris_scale(state: RunState, event: DomainEvent, _policy: OuterPolicy) -> TransitionOutcome:
    if event.kind != "SCALE_BOUND":
        raise ContractError(f"Invalid event {event.kind} for S13_ARIS_SCALE.")
    cluster = _active_cluster(state)
    cluster["reopen_gate_4_5_active"] = False
    cluster["scale_execution_mode"] = "normal"
    state.fsm_state = FsmState.S14_DRAFT_AND_AUDIT
    return TransitionOutcome(state, ("run_manuscript_and_four_audits",))


def _on_draft_and_audit(state: RunState, event: DomainEvent, _policy: OuterPolicy) -> TransitionOutcome:
    if event.kind != "AUDITS_EMITTED":
        raise ContractError(f"Invalid event {event.kind} for S14_DRAFT_AND_AUDIT.")
    receipts = event.payload.get("receipt_digests")
    if not isinstance(receipts, Mapping) or len(receipts) < 4:
        raise ContractError("AUDITS_EMITTED requires 4 verified audit receipt digests.")
    state.fsm_state = FsmState.S15_GAP_ROUTER
    return TransitionOutcome(state, ("run_v41_evidence_gap_router",))


def _on_gap_reopen(state: RunState, policy: OuterPolicy) -> TransitionOutcome:
    cluster = _active_cluster(state)
    if state.reopen_gate_4_5_used >= policy.max_reopen_gate_4_5:
        return _pause_human(state, "H3", "escalate_h3_global_reopen_exhausted")
    if cluster["scope_retreat_forks_used"] >= policy.max_scope_retreat_forks:
        return _pause_human(state, "H3", "escalate_h3_retreat_exhausted")
    cluster["scope_retreat_forks_used"] += 1
    cluster["contract_revision"] += 1
    cluster["reopen_gate_4_5_active"] = True
    state.reopen_gate_4_5_used += 1
    state.fsm_state = FsmState.S9_VERIFY_Y_NEW
    return TransitionOutcome(state, ("run_fresh_e_ynew_rev2_on_narrowed_scope",))


def _on_gap_router(state: RunState, event: DomainEvent, policy: OuterPolicy) -> TransitionOutcome:
    if event.kind != "ROUTER_TICKETS":
        raise ContractError(f"Invalid event {event.kind} for S15_GAP_ROUTER.")
    route = str(event.payload["route"])
    if route == "gap_free":
        if event.payload.get("overflow_blocking"):
            return _pause_human(state, "H3", "escalate_h3_claims_overflow_unresolved")
        state.fsm_state = FsmState.S16_SCIENCE_FREEZE
        if state.mode in {OperatingMode.INTERACTIVE_SCIENTIST, OperatingMode.SHADOW_AUTONOMOUS}:
            return _pause_human(state, "H4", "build_science_freeze_manifest", "breakpoint_gamma_awaiting_pi")
        return TransitionOutcome(state, ("build_science_freeze_manifest",))
    if route == "reopen_gate_4_5":
        return _on_gap_reopen(state, policy)
    if route == "render_ticket":
        if state.visibility_recovery_used >= policy.max_visibility_recoveries:
            return _pause_human(state, "H3", "escalate_h3_visibility_exhausted")
        state.visibility_recovery_used += 1
        state.fsm_state = FsmState.S14_DRAFT_AND_AUDIT
        return TransitionOutcome(state, ("dispatch_render_ticket_and_recompile",))
    if state.router_rounds_used >= policy.max_router_rounds:
        return _pause_human(state, "H3", "escalate_h3_router_exhausted")
    state.router_rounds_used += 1
    route_targets = {
        "writer_ticket": (FsmState.S14_DRAFT_AND_AUDIT, "dispatch_writer_ticket_and_recompile"),
        "experiment_ticket": (FsmState.S13_ARIS_SCALE, "dispatch_experiment_ticket_to_s13"),
    }
    if route not in route_targets:
        raise ContractError(f"Unknown router dispatch route: {route!r}")
    state.fsm_state, directive = route_targets[route]
    return TransitionOutcome(state, (directive,))


def _on_science_freeze(state: RunState, event: DomainEvent, _policy: OuterPolicy) -> TransitionOutcome:
    if event.kind != "FREEZE_APPROVED":
        raise ContractError(f"Invalid event {event.kind} for S16_SCIENCE_FREEZE.")
    if not event.payload.get("science_freeze_sha256"):
        raise ContractError("FREEZE_APPROVED requires science_freeze_sha256.")
    state.fsm_state = FsmState.S17_SEALED_EVAL
    return TransitionOutcome(state, ("claim_and_execute_one_shot_sealed_evaluate",))


def _on_sealed_eval(state: RunState, event: DomainEvent, _policy: OuterPolicy) -> TransitionOutcome:
    if event.kind == "SEALED_EVAL_CLAIMED":
        if state.sealed_eval_invocations != 0:
            raise ContractError("Sealed evaluation was already consumed for this lineage.")
        state.sealed_eval_invocations = 1
        state.sealed_eval_status = "CLAIMED"
        state.sealed_eval_claim_sha256 = str(event.payload.get("claim_sha256") or "")
        return TransitionOutcome(state, ("sealed_eval_slot_claimed",))
    if event.kind == "SEALED_EVAL_STARTED":
        if state.sealed_eval_status != "CLAIMED":
            raise ContractError("SEALED_EVAL_STARTED requires CLAIMED state.")
        state.sealed_eval_status = "STARTED"
        return TransitionOutcome(state, ("sealed_eval_in_flight",))
    if event.kind == "SEALED_EVAL_COMPLETED":
        if not event.payload.get("receipt_sha256"):
            raise ContractError("SEALED_EVAL_COMPLETED requires verified receipt_sha256.")
        if state.sealed_eval_status not in {"CLAIMED", "STARTED"} and state.sealed_eval_invocations != 0:
            raise ContractError(f"Invalid sealed eval completion from status={state.sealed_eval_status!r}.")
        state.sealed_eval_invocations = 1
        state.sealed_eval_status = "COMPLETED"
        state.fsm_state = FsmState.T_COMPLETED_SEALED
        return TransitionOutcome(state, ("seal_terminal_sink",))
    raise ContractError(f"Invalid event {event.kind} for S17_SEALED_EVAL.")


def _override_cluster_action(state: RunState, action: str) -> TransitionOutcome:
    if action == "abort":
        if state.active_cluster_id:
            _clear_reopen_state(_active_cluster(state))
        state.fsm_state = FsmState.T_EXHAUSTED
        return TransitionOutcome(state, ("human_abort",))
    if action == "switch_cluster":
        cluster = _active_cluster(state)
        cluster["method_unlocked"] = False
        return _archive_to_select(state, "C_HUMAN_SWITCHED", "human_switch_cluster")
    if state.active_cluster_id:
        return _archive_to_select(state, "C_HUMAN_ARCHIVED", "human_archive")
    state.fsm_state = FsmState.T_EXHAUSTED
    return TransitionOutcome(state, ("human_archive",))


def _apply_human_override(state: RunState, event: DomainEvent, policy: OuterPolicy) -> TransitionOutcome:
    checkpoint = str(event.payload["checkpoint"])
    action = str(event.payload["action"])
    legal = CHECKPOINT_LEGAL_VERBS.get(checkpoint)
    if legal is None or action not in legal:
        raise ContractError(f"Illegal override action {action!r} for checkpoint {checkpoint!r}.")
    if state.pending_checkpoint != checkpoint:
        raise ContractError(f"Override checkpoint mismatch: got {checkpoint!r}, pending {state.pending_checkpoint!r}.")
    ret_state = state.return_state
    state.return_state = None
    state.pending_checkpoint = None
    if action in {"abort", "switch_cluster", "archive"}:
        return _override_cluster_action(state, action)
    if action == "scale_up_diagnostic_matrix":
        cluster = _active_cluster(state)
        cluster["method_unlocked"] = False
        cluster["reopen_gate_4_5_active"] = False
        cluster["scale_execution_mode"] = "diagnostic_matrix"
        state.fsm_state = FsmState.S12_CONTRACT_LOCK
        return TransitionOutcome(state, ("human_scale_up_diagnostic_matrix",))
    if action == "stop_as_diagnostic_note":
        if state.active_cluster_id:
            cluster = _active_cluster(state)
            cluster["method_unlocked"] = False
            _clear_reopen_state(cluster)
        state.fsm_state = FsmState.S11A_DIAG_NOTE
        return TransitionOutcome(state, ("strip_operator_t", "export_zero_gpu_diagnostic_note"))
    if action == "reopen_gate_4_5":
        state.fsm_state = FsmState.S15_GAP_ROUTER
        return _on_gap_reopen(state, policy)
    if ret_state is None:
        raise ContractError(f"{state.fsm_state.value} has no persisted return_state.")
    if action == "extend_1_round_signed":
        state.router_rounds_used = max(0, state.router_rounds_used - 1)
    state.fsm_state = ret_state
    return TransitionOutcome(state, (f"human_override_{action}",))


def _on_wait_state(state: RunState, event: DomainEvent, policy: OuterPolicy) -> TransitionOutcome:
    if event.kind == "HUMAN_OVERRIDE":
        return _apply_human_override(state, event, policy)
    if event.kind != "RESUME_FROM_WAIT":
        raise ContractError(f"Invalid event {event.kind} for {state.fsm_state.value}.")
    if state.return_state is None:
        raise ContractError(f"{state.fsm_state.value} has no persisted return_state.")
    state.fsm_state = state.return_state
    state.return_state = None
    state.pending_checkpoint = None
    return TransitionOutcome(state, ("resumed_from_wait",))


_STATE_HANDLERS = {
    FsmState.S0_INIT: _on_init,
    FsmState.S1_EXTRACT: _on_extract,
    FsmState.S2_PORTFOLIO_SELECT: _on_select,
    FsmState.S3_GATE_1_5_PREP: _on_gate15_prep,
    FsmState.S4_GATE_1_5_EVAL: _on_gate15_eval,
    FsmState.S5_SYNTHESIZE: _on_synthesize,
    FsmState.S6_S0_FLIGHT_CHECK: _on_s0_flight_check,
    FsmState.S7_OBSERVE: _on_observe,
    FsmState.S8_COMPRESS: _on_compress,
    FsmState.S9_VERIFY_Y_NEW: _on_verify_y_new,
    FsmState.S9_5_M2M_PREP: _on_m2m_prep,
    FsmState.S10_GATE_4_5_EVAL: _on_gate45_eval,
    FsmState.S11A_DIAG_NOTE: _on_diag_note,
    FsmState.S12_CONTRACT_LOCK: _on_contract_lock,
    FsmState.S13_ARIS_SCALE: _on_aris_scale,
    FsmState.S14_DRAFT_AND_AUDIT: _on_draft_and_audit,
    FsmState.S15_GAP_ROUTER: _on_gap_router,
    FsmState.S16_SCIENCE_FREEZE: _on_science_freeze,
    FsmState.S17_SEALED_EVAL: _on_sealed_eval,
    FsmState.WAIT_HUMAN: _on_wait_state,
    FsmState.WAIT_WORKER: _on_wait_state,
    FsmState.RECONCILE: _on_wait_state,
}


def _apply_global_event(next_state: RunState, domain_event: DomainEvent) -> TransitionOutcome | None:
    if domain_event.kind == "CONTRACT_DRIFT_DETECTED":
        next_state.return_state = next_state.fsm_state
        next_state.fsm_state = FsmState.CONTRACT_DRIFT_HALT
        next_state.last_seq += 1
        return TransitionOutcome(next_state, ("quarantine_and_halt",))
    if domain_event.kind in {"PAUSE_FOR_HUMAN", "PAUSE_FOR_WORKER", "PAUSE_FOR_RECONCILE"}:
        if next_state.fsm_state in _TERMINAL_OR_DRIFT_STATES or next_state.fsm_state in _WAIT_STATES:
            raise ContractError(f"Cannot pause from state {next_state.fsm_state.value}.")
        target_map = {
            "PAUSE_FOR_HUMAN": (FsmState.WAIT_HUMAN, str(domain_event.payload.get("checkpoint") or "H1")),
            "PAUSE_FOR_WORKER": (FsmState.WAIT_WORKER, None),
            "PAUSE_FOR_RECONCILE": (FsmState.RECONCILE, None),
        }
        next_state.return_state = next_state.fsm_state
        next_state.fsm_state, next_state.pending_checkpoint = target_map[domain_event.kind]
        next_state.last_seq += 1
        return TransitionOutcome(next_state, (f"entered_{next_state.fsm_state.value.lower()}",))
    return None


def transition(run_state: RunState, domain_event: DomainEvent, policy: OuterPolicy) -> TransitionOutcome:
    """Apply one pure deterministic event transition without mutating the input snapshot."""
    next_state = copy.deepcopy(run_state)
    if next_state.fsm_state in _TERMINAL_OR_DRIFT_STATES:
        raise ContractError(f"Terminal or halted state {next_state.fsm_state.value} accepts no transitions.")
    global_outcome = _apply_global_event(next_state, domain_event)
    if global_outcome is not None:
        global_outcome.next_state.last_directives = list(global_outcome.directives)
        return global_outcome
    handler = _STATE_HANDLERS.get(next_state.fsm_state)
    if handler is None:
        raise ContractError(f"Terminal or halted state {next_state.fsm_state.value} accepts no transitions.")
    exhausted = _apply_expenditure(next_state, domain_event.payload, policy)
    if exhausted:
        outcome = _pause_human(next_state, "H3", f"budget_exhausted:{','.join(exhausted)}")
    else:
        outcome = handler(next_state, domain_event, policy)
    outcome.next_state.last_seq += 1
    outcome.next_state.last_directives = list(outcome.directives)
    return outcome


def apply_event_dict(state: RunState, event: Mapping[str, Any], policy: OuterPolicy) -> RunState:
    """Deterministic RunStore reducer mapping durable JSONL events onto RunState."""
    event_type = str(event.get("event_type") or "")
    payload = event.get("payload") or {}
    if event_type == "RUN_INITIALIZED":
        return RunState.from_dict(payload)
    if event_type in {"GATE_RECORDED", "AUDIT_NOTE"}:
        return copy.deepcopy(state)
    if event_type == "HUMAN_OVERRIDE":
        if state.fsm_state is not FsmState.WAIT_HUMAN:
            raise ContractError(f"No pending WAIT_HUMAN checkpoint to override (current={state.fsm_state.value}).")
        return transition(state, DomainEvent("HUMAN_OVERRIDE", payload), policy).next_state
    if event_type == "FSM_EVENT":
        kind = str(payload.get("kind") or "")
        inner_payload = payload.get("payload") or {}
        return transition(state, DomainEvent(kind, inner_payload), policy).next_state
    raise ReconcileRequiredError(f"Unknown durable event_type in events.jsonl: {event_type!r}")
