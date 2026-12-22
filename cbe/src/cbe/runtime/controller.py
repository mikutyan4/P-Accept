"""Resumable outer-loop ResearchController and isolated multi-lineage CampaignController."""

from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from p_accept.evaluators.subagent import SubagentTasksPending
from p_accept.proposal_gate import canonical_json_sha256
from cbe.adapters.aris_wrapper import VerifiedArisCheckout
from cbe.contracts import (
    ContractError,
    IsolationViolationError,
    ReconcileRequiredError,
    UnverifiedExternalError,
    verify_p_accept_prompt_bundle,
)
from cbe.enums import ExitCode, FsmState, OperatingMode
from cbe.primitives.extract import ExtractQuery, is_engineering_noise
from cbe.manuscript.catalog import REQUIRED_AUDIT_RECEIPTS
from cbe.runtime.aris_bootstrap import ArisBootstrapOptions, resolve_or_bootstrap_aris
from cbe.runtime.autonomous_stages import (
    AUTONOMOUS_STAGE_STATES,
    AutonomousStageConfig,
    preflight_autonomous_run,
    run_autonomous_stage,
)
from cbe.runtime.config import (
    RuntimeConfig,
    FalsificationConfig,
    load_workspace_budget,
    write_exit_status,
)
from cbe.runtime.evaluators import AuthExpiredError, build_runtime_evaluator
from cbe.runtime.paper_wave_bridge import run_paper_s1_extract
from cbe.runtime.workspace_env import resolve_workspace_route
from cbe.runtime.workspace_loop import WorkspaceLoopRequest, run_workspace_falsification_loop
from cbe.runtime.hitl import (
    CheckpointGuardEvidence,
    DrainOutcome,
    InterruptController,
    drain_inbox_at_safe_point,
    evaluate_unattended_checkpoint,
    is_benchmark_sealed,
)
from cbe.runtime.journal import (
    ActualUsage,
    BudgetLedger,
    OperationJournal,
    OperationRecord,
    ReservationSpec,
    RunnerLease,
    compute_operation_id,
)
from cbe.runtime.stages import (
    _LINEAGE_ID_RE,
    StageOutcome,
    export_pending_subagent_tasks,
    extract_workspace_candidates,
    materialize_memory_intents,
)
from cbe.state.budgets import OuterPolicy
from cbe.state.fsm import CHECKPOINT_LEGAL_VERBS, apply_event_dict
from cbe.state.memory import EpistemicMemory
from cbe.state.store import RunState, RunStore, atomic_write_json

StageHandler = Callable[[RunState, "ControllerContext"], StageOutcome]
LineageRunner = Callable[[Path, "CampaignClusterSpec"], "ControllerResult"]

_TERMINAL_STATES = frozenset(
    {
        FsmState.T_COMPLETED_SEALED,
        FsmState.T_DIAGNOSTIC_NOTE,
        FsmState.T_EXHAUSTED,
        FsmState.CONTRACT_DRIFT_HALT,
    }
)
_FULL_SCALE_STATES = frozenset(
    {
        FsmState.S12_CONTRACT_LOCK,
        FsmState.S13_ARIS_SCALE,
        FsmState.S14_DRAFT_AND_AUDIT,
        FsmState.S15_GAP_ROUTER,
        FsmState.S16_SCIENCE_FREEZE,
        FsmState.S17_SEALED_EVAL,
    }
)
_HARD_MAX_SEALED_LINEAGES = 3
_DWELL_SLICE_SECONDS = 0.25
_HUMAN_OPTIN_FLAG_REL = Path("runtime") / "human_inbox_opt_in.flag"
_SCOPE_CHANGE_HOLD_REL = Path("runtime") / "scope_change_pending.json"
_SELECTED_CANDIDATES_REL = Path("workspace") / "selected_candidates.json"
_DEFAULT_RESERVATION_ESTIMATES: dict[FsmState, tuple[float, float, int]] = {
    FsmState.S4_GATE_1_5_EVAL: (0.01, 0.0, 100),
    FsmState.S10_GATE_4_5_EVAL: (0.01, 0.0, 100),
    FsmState.S15_GAP_ROUTER: (0.01, 0.0, 100),
    FsmState.S17_SEALED_EVAL: (0.05, 0.0, 500),
}


@dataclass(frozen=True)
class ControllerRunSpec:
    """Configuration and optional stage overrides for one ResearchController run."""

    run_dir: Path
    runtime_config: RuntimeConfig
    outer_policy: OuterPolicy
    stage_handlers: Mapping[FsmState, StageHandler] = field(default_factory=dict)
    aris_options: ArisBootstrapOptions | None = None
    require_aris: bool = False
    workspace_dir: Path | None = None
    deliverable: str = "paper"
    workspace_profile: str = "workspace-falsify"
    auto_seal: bool = False
    unattended_enabled: bool | None = None
    no_dwell: bool = False
    max_ticks: int | None = None
    benchmark_sealed: bool = False
    continue_run: bool = False
    target_p_accept: float | None = None
    evaluator_model: str | None = None
    evaluator_base_url: str | None = None
    evaluator_api_key: str | None = None
    evaluator_reasoning_effort: str | None = None
    stage_reservation_estimates: Mapping[FsmState, ReservationSpec] = field(default_factory=dict)
    dwell_sleep_fn: Callable[[float], None] = time.sleep
    research_model: str | None = None
    sealed_model: str | None = None
    custom_codex_config: Any = None
    refs_dir: Path | None = None
    sealed_refs_dir: Path | None = None
    executor_kind: str = "local"
    oci_image: str | None = None
    ssh_host: str | None = None
    ssh_remote_dir: str | None = None
    research_evaluator: Any = None
    domain1_evaluator: Any = None
    domain2_evaluator: Any = None
    manuscript_hooks: Any = None
    sealed_eval_cmd_runner: Any = None
    falsification_config: FalsificationConfig | None = None
    critic_evaluator: Any = None
    claim_expansion: bool = False


@dataclass(frozen=True)
class ControllerContext:
    """Per-tick execution services passed to deterministic or custom stage handlers."""

    run_dir: Path
    store: RunStore
    journal: OperationJournal
    budget: BudgetLedger
    lease: RunnerLease
    runtime_config: RuntimeConfig
    outer_policy: OuterPolicy
    interrupts: InterruptController
    verified_aris: VerifiedArisCheckout | None
    non_standard_aris_pin: bool
    workspace_dir: Path | None
    accepted_inbox: tuple[DrainOutcome, ...]


@dataclass(frozen=True)
class ControllerResult:
    """Structured terminal or paused outcome returned by ResearchController.run()."""

    exit_code: int
    reason: str
    final_state: FsmState
    ticks_executed: int
    p_accept: float | None = None
    target_met: bool | None = None
    receipt_path: Path | None = None


@dataclass(frozen=True)
class CampaignClusterSpec:
    """Independent candidate cluster assigned to a single isolated campaign lineage."""

    cluster_id: str
    lineage_id: str
    assumption_hash: str
    primary_claim_ids: tuple[str, ...]
    topic: str
    venue: str
    year: int


@dataclass(frozen=True)
class CampaignSpec:
    """Immutable pre-registered settings for an opt-in multi-lineage campaign."""

    campaign_dir: Path
    candidates: tuple[CampaignClusterSpec, ...]
    target_p_accept: float = 0.75
    max_sealed_lineages: int = 1
    max_lineages_started: int = 5
    allow_extended_lineages: bool = False
    global_budget_usd: float = 300.0
    global_budget_gpu_hours: float = 80.0
    switch_on_h4_park: bool = True
    benchmark_sealed: bool = False
    isolate_per_task: bool = True


@dataclass(frozen=True)
class CampaignOutcome:
    """Disclosed final outcome across every started lineage in a campaign."""

    exit_code: int
    termination_reason: str
    lineages: tuple[dict[str, Any], ...]
    disclosure_path: Path
    sidak_reference_threshold: float | None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_reducer(policy: OuterPolicy) -> Callable[[RunState, dict[str, Any]], RunState]:
    return lambda state, event: apply_event_dict(state, event, policy)


def _event_matches_operation(event: Mapping[str, Any], expected_op_id: str) -> bool:
    payload = event.get("payload")
    if not isinstance(payload, Mapping):
        return False
    inner = payload.get("payload")
    if isinstance(inner, Mapping) and inner.get("operation_id") == expected_op_id:
        return True
    return payload.get("operation_id") == expected_op_id


def _make_optimistic_reducer(
    expected_prev_seq: int,
    policy: OuterPolicy,
    expected_op_id: str,
) -> Callable[[RunState, dict[str, Any]], RunState]:
    def _reduce(cur: RunState, event: dict[str, Any]) -> RunState:
        if _event_matches_operation(event, expected_op_id) and cur.last_seq != expected_prev_seq:
            raise ReconcileRequiredError(
                f"Optimistic seq mismatch for operation {expected_op_id}: "
                f"expected last_seq={expected_prev_seq}, got {cur.last_seq}."
            )
        return apply_event_dict(cur, event, policy)

    return _reduce


def _read_run_id_without_mutation(store: RunStore) -> str:
    if store.state_path.is_file():
        return store.load_state().run_id
    for event in store.read_events_after(0):
        if event.get("event_type") == "RUN_INITIALIZED":
            return str(event["payload"]["run_id"])
    raise ContractError(f"No run_state.json or RUN_INITIALIZED event found in {store.run_dir}.")


def _build_workspace_caps(workspace_dir: Path | None) -> dict[str, float | int]:
    if workspace_dir is None:
        return {}
    ws_budget = load_workspace_budget(workspace_dir)
    if ws_budget is None:
        return {}
    caps: dict[str, float | int] = {}
    if ws_budget.usd_cap is not None:
        caps["usd"] = ws_budget.usd_cap
    if ws_budget.llm_tokens is not None:
        caps["tokens"] = ws_budget.llm_tokens
    if ws_budget.wall_sec_cap is not None:
        caps["wall_sec"] = ws_budget.wall_sec_cap
    return caps


def _build_budget_ledger(spec: ControllerRunSpec, journal: OperationJournal) -> BudgetLedger:
    acct = spec.runtime_config.accounting
    return BudgetLedger(
        journal=journal,
        policy=spec.outer_policy,
        max_tokens_total=acct.max_tokens_total,
        workspace_caps=_build_workspace_caps(spec.workspace_dir),
        reopen_subcaps=(acct.reopen_probe_usd_subcap, acct.reopen_probe_gpu_hours_subcap),
    )


def _is_sealed_mode(spec: ControllerRunSpec, state: RunState) -> bool:
    return (
        spec.benchmark_sealed
        or os.environ.get("CBE_BENCHMARK_MODE") == "1"
        or is_benchmark_sealed(spec.run_dir, state)
    )


def _has_non_empty_dir(path: Path) -> bool:
    return path.is_dir() and any(entry.is_file() for entry in path.rglob("*"))


def _enforce_benchmark_seal(spec: ControllerRunSpec, state: RunState) -> bool:
    if not _is_sealed_mode(spec, state):
        return False
    if state.mode is not OperatingMode.BOUNDED_AUTONOMOUS:
        raise IsolationViolationError(
            f"benchmark_sealed run requires BOUNDED_AUTONOMOUS mode, got {state.mode.value}."
        )
    if spec.target_p_accept is not None:
        raise IsolationViolationError("benchmark_sealed run forbids target_p_accept.")
    if _has_non_empty_dir(spec.run_dir / "inbox"):
        raise IsolationViolationError("benchmark_sealed run forbids files under inbox/.")
    if _has_non_empty_dir(spec.run_dir / "runtime" / "vault"):
        raise IsolationViolationError("benchmark_sealed run forbids files under runtime/vault/.")
    return True


def _resolve_aris_preflight(spec: ControllerRunSpec) -> tuple[VerifiedArisCheckout | None, bool]:
    if not spec.require_aris:
        return None, False
    base_opts = spec.aris_options or ArisBootstrapOptions(
        auto_install=spec.runtime_config.aris.auto_install,
        offline=spec.runtime_config.aris.offline,
        workspace_dir=spec.workspace_dir,
        benchmark_sealed=spec.benchmark_sealed,
    )
    opts = replace(
        base_opts,
        workspace_dir=base_opts.workspace_dir or spec.workspace_dir,
        benchmark_sealed=base_opts.benchmark_sealed or spec.benchmark_sealed,
    )
    verified, report = resolve_or_bootstrap_aris(opts)
    return verified, report.custom_local_pin


def _default_s0_init(_state: RunState, ctx: ControllerContext) -> StageOutcome:
    bundle = verify_p_accept_prompt_bundle()
    return StageOutcome("COMPAT_VERIFIED", {"prompt_bundle_sha256": bundle["prompt_bundle_sha256"]})


def _candidate_signature(candidate: Mapping[str, Any]) -> str:
    return f"{candidate.get('title', '')} {candidate.get('summary', '')}".strip()


def _filter_extract_candidates(candidates: list[dict[str, Any]], run_dir: Path) -> list[dict[str, Any]]:
    ecl_sigs = EpistemicMemory(run_dir).ecl_signatures()
    admitted: list[dict[str, Any]] = []
    for candidate in candidates:
        combined = _candidate_signature(candidate)
        if is_engineering_noise(combined):
            continue
        if str(candidate.get("title") or "").strip().lower() in ecl_sigs:
            continue
        admitted.append(candidate)
    return admitted


def _default_s1_extract(state: RunState, ctx: ControllerContext) -> StageOutcome:
    if ctx.workspace_dir is not None:
        raw_candidates = extract_workspace_candidates(ctx.workspace_dir)
        admitted = _filter_extract_candidates(raw_candidates, ctx.run_dir)
        payload: dict[str, Any] = {"candidates": admitted}
    else:
        cutoff = (state.year - 1) if state.year else 2025
        query = ExtractQuery(topic_text=state.topic or "", venue=state.venue or "", cutoff_year=cutoff)
        extracted = run_paper_s1_extract(query, ctx.run_dir, benchmark_sealed=is_benchmark_sealed(ctx.run_dir, state))
        admitted = _filter_extract_candidates(list(extracted["candidates"]), ctx.run_dir)
        payload = {**extracted, "candidates": admitted}
    out_path = ctx.run_dir / "workspace" / "extract_candidates.json"
    atomic_write_json(out_path, payload)
    return StageOutcome("EXTRACT_DONE", {"candidate_count": len(admitted)}, artifacts={"candidates": str(out_path)})


def _candidate_key(candidate: Mapping[str, Any]) -> str:
    paper_id = str(candidate.get("paper_id") or "").strip()
    return paper_id if paper_id else _candidate_signature(candidate)


def _load_selected_map(selected_path: Path) -> dict[str, str]:
    if not selected_path.is_file():
        return {}
    doc = json.loads(selected_path.read_text(encoding="utf-8"))
    if not isinstance(doc, Mapping):
        raise ContractError(f"Malformed selected candidates map in {selected_path}.")
    return {str(key): str(val) for key, val in doc.items()}


def _next_cluster_id(clusters: Mapping[str, Any]) -> str:
    next_idx = len(clusters) + 1
    while f"CL-{next_idx:03d}" in clusters:
        next_idx += 1
    return f"CL-{next_idx:03d}"


def _default_s2_select(state: RunState, ctx: ControllerContext, *, claim_expansion: bool = False) -> StageOutcome:
    candidates_path = ctx.run_dir / "workspace" / "extract_candidates.json"
    if not candidates_path.is_file():
        raise ContractError(f"Missing extracted candidates file: {candidates_path}")
    doc = json.loads(candidates_path.read_text(encoding="utf-8"))
    candidates = doc.get("candidates")
    if not isinstance(candidates, list):
        raise ContractError(f"Malformed candidates list in {candidates_path}.")
    selected_path = ctx.run_dir / _SELECTED_CANDIDATES_REL
    selected_map = _load_selected_map(selected_path)
    already_selected = {key for key, cid in selected_map.items() if cid in state.clusters}
    for candidate in candidates:
        key = _candidate_key(candidate)
        if key in already_selected:
            continue
        cluster_id = _next_cluster_id(state.clusters)
        selected_map[key] = cluster_id
        atomic_write_json(selected_path, selected_map)
        payload: dict[str, Any] = {"cluster_id": cluster_id}
        if claim_expansion:
            payload["claim_expansion_enabled"] = True
        return StageOutcome("CLUSTER_SELECTED", payload)
    return StageOutcome("QUEUE_EMPTY", {})


def _build_autonomous_config(spec: ControllerRunSpec) -> AutonomousStageConfig:
    offline = bool(spec.aris_options.offline) if spec.aris_options is not None else spec.runtime_config.aris.offline
    return AutonomousStageConfig(
        evaluator_model=spec.evaluator_model,
        research_model=spec.research_model,
        sealed_model=spec.sealed_model,
        evaluator_base_url=spec.evaluator_base_url,
        evaluator_api_key=spec.evaluator_api_key,
        evaluator_reasoning_effort=spec.evaluator_reasoning_effort,
        custom_codex_config=spec.custom_codex_config,
        refs_dir=spec.refs_dir,
        sealed_refs_dir=spec.sealed_refs_dir,
        executor_kind=spec.executor_kind,
        oci_image=spec.oci_image,
        ssh_host=spec.ssh_host,
        ssh_remote_dir=spec.ssh_remote_dir,
        deliverable=spec.deliverable,
        workspace_profile=spec.workspace_profile,
        auto_seal=spec.auto_seal,
        offline=offline,
        research_evaluator=spec.research_evaluator,
        domain1_evaluator=spec.domain1_evaluator,
        domain2_evaluator=spec.domain2_evaluator,
        manuscript_hooks=spec.manuscript_hooks,
        sealed_eval_cmd_runner=spec.sealed_eval_cmd_runner,
        falsification_config=spec.falsification_config,
        critic_evaluator=spec.critic_evaluator,
    )


_BUILTIN_STAGE_HANDLERS: dict[FsmState, StageHandler] = {
    FsmState.S0_INIT: _default_s0_init,
    FsmState.S1_EXTRACT: _default_s1_extract,
    FsmState.S2_PORTFOLIO_SELECT: _default_s2_select,
}


def _read_sealed_p_accept(run_dir: Path) -> tuple[float | None, Path | None]:
    report_path = run_dir / "sealed" / "normalized_report.json"
    if not report_path.is_file():
        return None, None
    doc = json.loads(report_path.read_text(encoding="utf-8"))
    calibration = doc.get("calibration") if isinstance(doc, Mapping) else None
    raw_score = calibration.get("p_accept") if isinstance(calibration, Mapping) else None
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        return None, report_path
    return float(raw_score), report_path


def _terminal_result(spec: ControllerRunSpec, state: RunState, ticks: int) -> ControllerResult:
    if state.fsm_state is FsmState.T_COMPLETED_SEALED:
        p_accept, receipt = _read_sealed_p_accept(spec.run_dir)
        target_met = (
            (p_accept >= spec.target_p_accept)
            if (p_accept is not None and spec.target_p_accept is not None)
            else None
        )
        write_exit_status(
            spec.run_dir, int(ExitCode.OK), "COMPLETED_SEALED",
            {"p_accept": p_accept, "target_met": target_met}, event_seq=state.last_seq,
        )
        return ControllerResult(int(ExitCode.OK), "COMPLETED_SEALED", state.fsm_state, ticks, p_accept, target_met, receipt)
    if state.fsm_state is FsmState.CONTRACT_DRIFT_HALT:
        write_exit_status(spec.run_dir, int(ExitCode.CONTRACT_DRIFT), "CONTRACT_DRIFT_HALT", event_seq=state.last_seq)
        return ControllerResult(int(ExitCode.CONTRACT_DRIFT), "CONTRACT_DRIFT_HALT", state.fsm_state, ticks)
    reason = "DIAGNOSTIC_NOTE" if state.fsm_state is FsmState.T_DIAGNOSTIC_NOTE else "EXHAUSTED"
    write_exit_status(spec.run_dir, int(ExitCode.OK), reason, event_seq=state.last_seq)
    return ControllerResult(int(ExitCode.OK), reason, state.fsm_state, ticks)


def _is_full_scale_state(state: RunState) -> bool:
    effective = state.return_state if state.return_state and state.fsm_state is FsmState.WAIT_HUMAN else state.fsm_state
    if effective in _FULL_SCALE_STATES or state.reopen_gate_4_5_used > 0:
        return True
    return any(
        bool(entry.get("contract_lock_sha256")) or bool(entry.get("reopen_gate_4_5_active"))
        for entry in state.clusters.values()
    )


def _read_json_mapping_safe(path: Path) -> Mapping[str, Any] | None:
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return doc if isinstance(doc, Mapping) else None


def _read_manifest_verified(run_dir: Path) -> bool:
    doc = _read_json_mapping_safe(run_dir / "sealed" / "science_freeze_manifest.json")
    return doc is not None and bool(doc.get("science_freeze_sha256"))


def _read_s15_clearance_verified(run_dir: Path) -> bool:
    clearance = _read_json_mapping_safe(run_dir / "runtime" / "router_clearance.json")
    build_manifest = _read_json_mapping_safe(run_dir / "manuscript" / "build_manifest.json")
    if clearance is None or build_manifest is None:
        return False
    cleared_sha = str(clearance.get("router_gap_free_pdf_sha256") or "")
    pdf_sha = str(build_manifest.get("manuscript_pdf_sha256") or "")
    if not cleared_sha or cleared_sha != pdf_sha:
        return False
    audits_dir = run_dir / "audits"
    return all((audits_dir / filename).is_file() for filename in REQUIRED_AUDIT_RECEIPTS)


def _probe_results_passed_if_present(run_dir: Path, cluster_id: str | None) -> bool:
    if not cluster_id:
        return True
    probe_dir = run_dir / "clusters" / cluster_id / "probe"
    for filename in ("mdl_result.json", "y_new_result.json"):
        path = probe_dir / filename
        if not path.is_file():
            continue
        doc = _read_json_mapping_safe(path)
        if doc is None or doc.get("passed") is not True:
            return False
    return True


def _build_checkpoint_guards(spec: ControllerRunSpec, state: RunState, non_standard_pin: bool) -> CheckpointGuardEvidence:
    cluster = state.clusters.get(state.active_cluster_id) if state.active_cluster_id else None
    exhausted = any(item.startswith("budget_exhausted:") for item in state.last_directives)
    max_tokens = spec.runtime_config.accounting.max_tokens_total
    tokens_ok = max_tokens is None or state.budget_tokens_spent < max_tokens
    budget_ok = (
        not exhausted
        and state.budget_usd_spent < spec.outer_policy.llm_cost_usd_full
        and state.budget_gpu_hours_spent < spec.outer_policy.full_scale_gpu_hours_cap
        and tokens_ok
    )
    freeze_verified = not exhausted and (
        _read_manifest_verified(spec.run_dir)
        or (state.return_state is FsmState.S16_SCIENCE_FREEZE and _read_s15_clearance_verified(spec.run_dir))
    )
    return CheckpointGuardEvidence(
        registered_probe_valid=bool(cluster and cluster.get("sealed")),
        replication_and_mdl_and_ynew_valid=(
            bool(cluster and cluster.get("last_gate_b_state") == "PERSISTENT")
            and _probe_results_passed_if_present(spec.run_dir, state.active_cluster_id)
        ),
        budget_sufficient=budget_ok,
        freeze_verified=freeze_verified,
        non_standard_aris_pin=non_standard_pin,
        auto_seal_explicit=spec.auto_seal,
        budget_exhausted_or_drift=exhausted,
        benchmark_sealed=_is_sealed_mode(spec, state),
    )


def _effective_unattended_policy(spec: ControllerRunSpec) -> Any:
    policy = spec.runtime_config.unattended
    if spec.unattended_enabled is not None:
        return replace(policy, enabled=spec.unattended_enabled)
    return policy


def _checkpoint_dwell_target(policy: Any, checkpoint: str) -> int:
    rule = {"H1": policy.h1, "H2": policy.h2, "H3": policy.h3, "H4": policy.h4}[checkpoint]
    return rule.dwell_seconds


def _wait_checkpoint_dwell(spec: ControllerRunSpec, interrupts: InterruptController, dwell_seconds: int) -> bool:
    remaining = float(dwell_seconds)
    while remaining > 0.0:
        if interrupts.should_park_safely(spec.run_dir):
            return False
        step = min(remaining, _DWELL_SLICE_SECONDS)
        spec.dwell_sleep_fn(step)
        remaining -= step
    return not interrupts.should_park_safely(spec.run_dir)


def _park_and_result(
    spec: ControllerRunSpec,
    state: RunState,
    ctx: ControllerContext,
    ticks: int,
) -> ControllerResult:
    InterruptController.park_run_safely(
        spec.run_dir, state, store=ctx.store, reason="pause_requested", active_operation_id=None
    )
    return ControllerResult(int(ExitCode.BUDGET_OR_INFRA_PAUSED), "USER_PAUSED", state.fsm_state, ticks)


def _has_scope_change_h3_hold(run_dir: Path, state: RunState) -> bool:
    if state.pending_checkpoint != "H3":
        return False
    return (run_dir / _SCOPE_CHANGE_HOLD_REL).is_file() or "scope_change_h3_hold" in state.last_directives


def _park_awaiting_human(spec: ControllerRunSpec, state: RunState, ticks: int, policy_reason: str) -> ControllerResult:
    is_budget = any(item.startswith("budget_exhausted:") for item in state.last_directives)
    code = int(ExitCode.BUDGET_OR_INFRA_PAUSED if is_budget else ExitCode.AWAITING_HUMAN)
    reason = "BUDGET_EXHAUSTED" if is_budget else "AWAITING_HUMAN"
    write_exit_status(
        spec.run_dir, code, reason,
        {"checkpoint": state.pending_checkpoint, "policy_reason": policy_reason},
        event_seq=state.last_seq,
    )
    return ControllerResult(code, reason, state.fsm_state, ticks)


def _resolve_human_wait(
    spec: ControllerRunSpec,
    state: RunState,
    ctx: ControllerContext,
    ticks: int,
) -> ControllerResult | None:
    if _has_scope_change_h3_hold(spec.run_dir, state):
        return _park_awaiting_human(spec, state, ticks, "H3_SCOPE_CHANGE_HOLD_PARK")
    policy = _effective_unattended_policy(spec)
    guards = _build_checkpoint_guards(spec, state, ctx.non_standard_aris_pin)
    dwell = float("inf") if spec.no_dwell else 0.0
    resolution = evaluate_unattended_checkpoint(state, policy, guards, dwell)
    if resolution.reason.endswith("_DWELL_PENDING") and state.pending_checkpoint:
        target_sec = _checkpoint_dwell_target(policy, state.pending_checkpoint)
        if not _wait_checkpoint_dwell(spec, ctx.interrupts, target_sec):
            return _park_and_result(spec, state, ctx, ticks)
        resolution = evaluate_unattended_checkpoint(state, policy, guards, float(target_sec))
    if resolution.should_park_exit_10:
        return _park_awaiting_human(spec, state, ticks, resolution.reason)
    ctx.store.commit_event("HUMAN_OVERRIDE", dict(resolution.payload or {}), _make_reducer(spec.outer_policy))
    return None


def _can_drain_inbox(spec: ControllerRunSpec, state: RunState, sealed: bool) -> bool:
    if sealed:
        return False
    if state.mode is OperatingMode.BOUNDED_AUTONOMOUS and not (spec.run_dir / _HUMAN_OPTIN_FLAG_REL).is_file():
        return False
    return True


def _load_accepted_envelope(run_dir: Path, input_id: str) -> dict[str, Any]:
    path = run_dir / "inbox" / "accepted" / f"{input_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _log_ignored_control_action(action: str, state: RunState, ctx: ControllerContext, reason: str) -> None:
    audit = {"kind": "control_action_ignored", "action": action, "fsm_state": state.fsm_state.value, "reason": reason}
    ctx.store.commit_event("AUDIT_NOTE", audit, _make_reducer(ctx.outer_policy))


def _apply_wait_human_control(action: str, state: RunState, ctx: ControllerContext) -> None:
    checkpoint = state.pending_checkpoint or ""
    if action not in CHECKPOINT_LEGAL_VERBS.get(checkpoint, frozenset()):
        _log_ignored_control_action(action, state, ctx, f"illegal_verb_for_{checkpoint or 'unknown'}")
        return
    payload = {"checkpoint": checkpoint, "action": action, "reason": "inbox_control", "signed_by": "human:inbox"}
    ctx.store.commit_event("HUMAN_OVERRIDE", payload, _make_reducer(ctx.outer_policy))
    if checkpoint == "H3":
        (ctx.run_dir / _SCOPE_CHANGE_HOLD_REL).unlink(missing_ok=True)


def _apply_control_action(
    action: str,
    state: RunState,
    ctx: ControllerContext,
) -> bool:
    if action == "pause" or state.fsm_state is FsmState.S17_SEALED_EVAL:
        return True
    if state.fsm_state in {FsmState.WAIT_WORKER, FsmState.RECONCILE}:
        _log_ignored_control_action(action, state, ctx, "only_pause_allowed_in_wait_or_reconcile")
        return False
    if action == "switch_cluster" and state.active_cluster_id is None:
        _log_ignored_control_action(action, state, ctx, "missing_active_cluster_id")
        return False
    if state.fsm_state is FsmState.WAIT_HUMAN:
        _apply_wait_human_control(action, state, ctx)
        return False
    checkpoint = "H4" if action == "abort" else "H1"
    if action not in CHECKPOINT_LEGAL_VERBS.get(checkpoint, frozenset()):
        _log_ignored_control_action(action, state, ctx, f"illegal_verb_for_{checkpoint}")
        return False
    reducer = _make_reducer(ctx.outer_policy)
    ctx.store.commit_event("FSM_EVENT", {"kind": "PAUSE_FOR_HUMAN", "payload": {"checkpoint": checkpoint}}, reducer)
    payload = {"checkpoint": checkpoint, "action": action, "reason": "inbox_control", "signed_by": "human:inbox"}
    ctx.store.commit_event("HUMAN_OVERRIDE", payload, reducer)
    return False


def _handle_reopen_directive(item: DrainOutcome, state: RunState, ctx: ControllerContext) -> bool:
    reducer = _make_reducer(ctx.outer_policy)
    if state.fsm_state is FsmState.S15_GAP_ROUTER:
        ctx.store.commit_event("FSM_EVENT", {"kind": "ROUTER_TICKETS", "payload": {"route": "reopen_gate_4_5"}}, reducer)
        return True
    if state.fsm_state in {FsmState.S12_CONTRACT_LOCK, FsmState.S13_ARIS_SCALE, FsmState.S14_DRAFT_AND_AUDIT}:
        atomic_write_json(
            ctx.run_dir / _SCOPE_CHANGE_HOLD_REL,
            {"reason": "scope_change_request", "directive": "reopen_gate_4_5", "input_id": item.input_id},
        )
        ctx.store.commit_event(
            "FSM_EVENT",
            {"kind": "PAUSE_FOR_HUMAN", "payload": {"checkpoint": "H3", "directive": "reopen_gate_4_5"}},
            reducer,
        )
        return True
    return False


def _apply_checkpoint_decision(
    item: DrainOutcome,
    state: RunState,
    ctx: ControllerContext,
) -> bool:
    payload = dict(_load_accepted_envelope(ctx.run_dir, item.input_id)["payload"])
    checkpoint = state.pending_checkpoint or ""
    if payload.get("checkpoint") != checkpoint:
        return False
    if payload.get("action") not in CHECKPOINT_LEGAL_VERBS.get(checkpoint, frozenset()):
        return False
    ctx.store.commit_event("HUMAN_OVERRIDE", payload, _make_reducer(ctx.outer_policy))
    if checkpoint == "H3":
        (ctx.run_dir / _SCOPE_CHANGE_HOLD_REL).unlink(missing_ok=True)
    return True


def _handle_single_accepted_item(
    item: DrainOutcome,
    spec: ControllerRunSpec,
    state: RunState,
    ctx: ControllerContext,
) -> tuple[bool, ControllerResult | None]:
    if item.kind == "control_command":
        env = _load_accepted_envelope(spec.run_dir, item.input_id)
        if _apply_control_action(str(env["payload"]["action"]), state, ctx):
            return True, _park_and_result(spec, state, ctx, 0)
        return True, None
    if item.kind == "checkpoint_decision" and state.fsm_state is FsmState.WAIT_HUMAN:
        return _apply_checkpoint_decision(item, state, ctx), None
    if item.directive == "reopen_gate_4_5":
        return _handle_reopen_directive(item, state, ctx), None
    if item.directive == "PAUSE_FOR_HUMAN(H3)":
        atomic_write_json(
            spec.run_dir / _SCOPE_CHANGE_HOLD_REL,
            {"reason": "scope_change_request", "directive": "PAUSE_FOR_HUMAN(H3)", "input_id": item.input_id},
        )
        ctx.store.commit_event("FSM_EVENT", {"kind": "PAUSE_FOR_HUMAN", "payload": {"checkpoint": "H3"}}, _make_reducer(spec.outer_policy))
        return True, None
    return False, None


def _handle_accepted_inbox(
    outcomes: list[DrainOutcome],
    spec: ControllerRunSpec,
    state: RunState,
    ctx: ControllerContext,
) -> tuple[bool, ControllerResult | None]:
    cur_state = state
    mutated = False
    for item in outcomes:
        if item.decision != "ACCEPTED":
            continue
        changed, stop_result = _handle_single_accepted_item(item, spec, cur_state, ctx)
        if stop_result is not None:
            return True, stop_result
        if changed:
            mutated = True
            cur_state = ctx.store.load_state()
            if cur_state.fsm_state in _TERMINAL_STATES:
                return True, None
    return mutated, None


def _compute_stage_op_id(state: RunState, deliverable: str) -> str:
    return compute_operation_id(
        {
            "run_id": state.run_id,
            "seq": state.last_seq,
            "state": state.fsm_state.value,
            "cluster_id": state.active_cluster_id or "",
            "deliverable": deliverable,
        }
    )


def _normalize_usage(outcome: StageOutcome) -> ActualUsage:
    if outcome.usage is not None:
        return outcome.usage
    return ActualUsage(
        usd=float(outcome.payload.get("delta_usd", 0.0)),
        gpu_hours=float(outcome.payload.get("delta_gpu_hours", 0.0)),
        tokens=int(outcome.payload.get("delta_tokens", 0)),
        wall_sec=0.0,
    )


def _prepare_event_payload(op_id: str, outcome: StageOutcome, usage: ActualUsage) -> dict[str, Any]:
    payload = dict(outcome.payload)
    payload["operation_id"] = op_id
    payload["delta_usd"] = usage.usd
    payload["delta_gpu_hours"] = usage.gpu_hours
    payload["delta_tokens"] = usage.tokens
    return payload


def _persist_stage_outcome(
    op_id: str,
    state: RunState,
    ctx: ControllerContext,
    outcome: StageOutcome,
) -> RunState:
    usage = _normalize_usage(outcome)
    prepared_payload = _prepare_event_payload(op_id, outcome, usage)
    for intent in outcome.memory_intents:
        ctx.journal.enqueue_memory_intent(intent)
    expected_seq = state.last_seq
    if outcome.artifacts.get("intermediate_events_committed") == "true":
        ctx.lease.assert_owner()
        expected_seq = ctx.store.load_state().last_seq
    prepared_doc = {
        "kind": outcome.event_kind,
        "payload": prepared_payload,
        "artifacts": dict(outcome.artifacts),
    }
    ctx.journal.mark_prepared(op_id, expected_seq, prepared_doc)
    reducer = _make_optimistic_reducer(expected_seq, ctx.outer_policy, op_id)
    next_state, event = ctx.store.commit_event("FSM_EVENT", {"kind": outcome.event_kind, "payload": prepared_payload}, reducer)
    ctx.journal.mark_committed(op_id, int(event["seq"]))
    materialize_memory_intents(ctx.run_dir, ctx.journal)
    return next_state


def _build_reservation_spec(op_id: str, state: RunState, spec: ControllerRunSpec) -> ReservationSpec:
    cluster = state.clusters.get(state.active_cluster_id) if state.active_cluster_id else None
    is_reopen = bool(cluster and cluster.get("reopen_gate_4_5_active"))
    reservation_id = f"res-{op_id[:12]}-{uuid.uuid4().hex[:8]}"
    template = spec.stage_reservation_estimates.get(state.fsm_state)
    if template is not None:
        return replace(
            template, reservation_id=reservation_id, operation_id=op_id,
            scope=state.fsm_state.value, is_full_scale=_is_full_scale_state(state), is_reopen_retreat=is_reopen,
        )
    est_usd, est_gpu, est_tokens = _DEFAULT_RESERVATION_ESTIMATES.get(state.fsm_state, (0.0, 0.0, 0))
    return ReservationSpec(
        reservation_id, op_id, state.fsm_state.value,
        usd=est_usd, gpu_hours=est_gpu, tokens=est_tokens,
        is_full_scale=_is_full_scale_state(state), is_reopen_retreat=is_reopen,
    )


def _execute_handler_with_budget(
    op_id: str,
    state: RunState,
    ctx: ControllerContext,
    spec: ControllerRunSpec,
) -> tuple[StageOutcome | None, ControllerResult | None]:
    handler = _select_stage_handler(spec, state.fsm_state)
    res_spec = _build_reservation_spec(op_id, state, spec)
    res_id = ctx.budget.reserve(res_spec)
    try:
        outcome = handler(state, ctx)
    except AuthExpiredError as exc:
        ctx.budget.release(res_id)
        write_exit_status(
            ctx.run_dir, int(ExitCode.BUDGET_OR_INFRA_PAUSED), "AUTH_EXPIRED",
            {"error": str(exc)}, event_seq=state.last_seq,
        )
        return None, ControllerResult(int(ExitCode.BUDGET_OR_INFRA_PAUSED), "AUTH_EXPIRED", state.fsm_state, 0)
    except SubagentTasksPending as exc:
        ctx.budget.release(res_id)
        domain = 2 if state.fsm_state is FsmState.S15_GAP_ROUTER else 1
        details = export_pending_subagent_tasks(
            exc, ctx.run_dir, domain=domain, model_spec=spec.evaluator_model or "subagent"
        )
        write_exit_status(
            ctx.run_dir, int(ExitCode.AWAITING_WORKER), "AWAITING_WORKER",
            details, event_seq=state.last_seq,
        )
        return None, ControllerResult(int(ExitCode.AWAITING_WORKER), "AWAITING_WORKER", state.fsm_state, 0)
    except ReconcileRequiredError as exc:
        ctx.budget.release(res_id)
        if state.fsm_state is not FsmState.S17_SEALED_EVAL:
            raise
        ctx.lease.assert_owner()
        cur_state = ctx.store.load_state()
        if cur_state.fsm_state not in _TERMINAL_STATES and cur_state.fsm_state is not FsmState.RECONCILE:
            reconciled_state, _ = ctx.store.commit_event(
                "FSM_EVENT",
                {"kind": "PAUSE_FOR_RECONCILE", "payload": {"reason": str(exc)}},
                _make_reducer(ctx.outer_policy),
            )
        else:
            reconciled_state = cur_state
        write_exit_status(
            ctx.run_dir, int(ExitCode.RECONCILE_REQUIRED), "RECONCILE_REQUIRED",
            {"error": str(exc)}, event_seq=reconciled_state.last_seq,
        )
        return None, ControllerResult(
            int(ExitCode.RECONCILE_REQUIRED), "RECONCILE_REQUIRED", reconciled_state.fsm_state, 0
        )
    except BaseException:
        ctx.budget.release(res_id)
        raise
    ctx.budget.settle(res_id, _normalize_usage(outcome))
    return outcome, None


def _select_stage_handler(spec: ControllerRunSpec, fsm_state: FsmState) -> StageHandler:
    if fsm_state in spec.stage_handlers:
        return spec.stage_handlers[fsm_state]
    if fsm_state is FsmState.S0_INIT:
        def _run_s0_with_preflight(st: RunState, ctx: ControllerContext) -> StageOutcome:
            auto_cfg = _build_autonomous_config(spec)
            s17_mocked_without_model = (
                FsmState.S17_SEALED_EVAL in spec.stage_handlers
                and not auto_cfg.effective_sealed_model()
            )
            if s17_mocked_without_model:
                auto_cfg = replace(auto_cfg, auto_seal=False)
            preflight_autonomous_run(
                st,
                ctx.run_dir,
                auto_cfg,
                verified_aris=ctx.verified_aris,
                benchmark_sealed=_is_sealed_mode(spec, st),
            )
            return _BUILTIN_STAGE_HANDLERS[FsmState.S0_INIT](st, ctx)
        return _run_s0_with_preflight
    if fsm_state is FsmState.S2_PORTFOLIO_SELECT:
        return lambda st, ctx: _default_s2_select(st, ctx, claim_expansion=spec.claim_expansion)
    if fsm_state in _BUILTIN_STAGE_HANDLERS:
        return _BUILTIN_STAGE_HANDLERS[fsm_state]
    if fsm_state in AUTONOMOUS_STAGE_STATES:
        auto_cfg = _build_autonomous_config(spec)
        return lambda st, ctx: run_autonomous_stage(st, ctx, auto_cfg)
    raise UnverifiedExternalError(
        f"No concrete stage handler wired for {fsm_state.value}; "
        "register a handler in stage_handlers or advance this stage via 'cbe step' / 'cbe gate'."
    )


def _replay_prepared_operation(
    row: OperationRecord,
    ctx: ControllerContext,
) -> tuple[RunState, dict[str, str]]:
    prepared = row.prepared or {}
    event_kind = str(prepared["kind"])
    event_payload = dict(prepared["payload"])
    raw_artifacts = prepared.get("artifacts")
    artifacts = {str(k): str(v) for k, v in raw_artifacts.items()} if isinstance(raw_artifacts, Mapping) else {}
    reducer = (
        _make_optimistic_reducer(row.expected_prev_seq, ctx.outer_policy, row.operation_id)
        if row.expected_prev_seq is not None
        else _make_reducer(ctx.outer_policy)
    )
    next_state, event = ctx.store.commit_event("FSM_EVENT", {"kind": event_kind, "payload": event_payload}, reducer)
    ctx.journal.mark_committed(row.operation_id, int(event["seq"]))
    materialize_memory_intents(ctx.run_dir, ctx.journal)
    return next_state, artifacts


def _find_pending_prepared(journal: OperationJournal) -> OperationRecord | None:
    for row in journal.list_incomplete_operations():
        if row.status == "PREPARED" and row.prepared is not None:
            return row
    return None


def _run_active_stage(
    spec: ControllerRunSpec,
    state: RunState,
    ctx: ControllerContext,
    ticks: int,
) -> tuple[RunState, ControllerResult | None]:
    prepared_row = _find_pending_prepared(ctx.journal)
    if prepared_row is not None and prepared_row.prepared is not None:
        next_state, _artifacts = _replay_prepared_operation(prepared_row, ctx)
        return next_state, None
    op_id = _compute_stage_op_id(state, spec.deliverable)
    _select_stage_handler(spec, state.fsm_state)
    if ctx.journal.get_operation(op_id) is None:
        ctx.journal.record_intent(op_id, state.fsm_state.value, "stage_tick", ctx.lease.generation)
    outcome, auth_pause = _execute_handler_with_budget(op_id, state, ctx, spec)
    if auth_pause is not None:
        return state, replace(auth_pause, ticks_executed=ticks)
    assert outcome is not None
    next_state = _persist_stage_outcome(op_id, state, ctx, outcome)
    return next_state, None


def _check_non_active_state(
    spec: ControllerRunSpec,
    state: RunState,
    ctx: ControllerContext,
    ticks: int,
) -> tuple[bool, ControllerResult | None]:
    if state.fsm_state in _TERMINAL_STATES:
        return True, _terminal_result(spec, state, ticks)
    if state.fsm_state is FsmState.WAIT_HUMAN:
        return True, _resolve_human_wait(spec, state, ctx, ticks)
    if state.fsm_state is FsmState.WAIT_WORKER:
        write_exit_status(spec.run_dir, int(ExitCode.AWAITING_WORKER), "AWAITING_WORKER", event_seq=state.last_seq)
        return True, ControllerResult(int(ExitCode.AWAITING_WORKER), "AWAITING_WORKER", state.fsm_state, ticks)
    if state.fsm_state is FsmState.RECONCILE:
        write_exit_status(spec.run_dir, int(ExitCode.RECONCILE_REQUIRED), "RECONCILE_REQUIRED", event_seq=state.last_seq)
        return True, ControllerResult(int(ExitCode.RECONCILE_REQUIRED), "RECONCILE_REQUIRED", state.fsm_state, ticks)
    return False, None


@dataclass(frozen=True)
class _LoopServices:
    store: RunStore
    journal: OperationJournal
    budget: BudgetLedger
    lease: RunnerLease
    interrupts: InterruptController
    verified_aris: VerifiedArisCheckout | None
    non_standard_pin: bool


class ResearchController:
    """Crash-safe, resumable supervisor driving the CBE outer-loop FSM."""

    def __init__(self, spec: ControllerRunSpec) -> None:
        self.spec = spec

    def _make_context(self, services: _LoopServices, accepted: tuple[DrainOutcome, ...] = ()) -> ControllerContext:
        return ControllerContext(
            run_dir=self.spec.run_dir,
            store=services.store,
            journal=services.journal,
            budget=services.budget,
            lease=services.lease,
            runtime_config=self.spec.runtime_config,
            outer_policy=self.spec.outer_policy,
            interrupts=services.interrupts,
            verified_aris=services.verified_aris,
            non_standard_aris_pin=services.non_standard_pin,
            workspace_dir=self.spec.workspace_dir,
            accepted_inbox=accepted,
        )

    def _recover_state(self, services: _LoopServices) -> RunState:
        reducer = _make_reducer(self.spec.outer_policy)
        services.journal.reconcile_prepared_with_wal(services.store)
        materialize_memory_intents(self.spec.run_dir, services.journal)
        with services.store.acquire_lock():
            state, _ = services.store.recover_locked(reducer)
        return state

    def _drain_tick_inbox(
        self, services: _LoopServices, state: RunState, sealed: bool, ticks: int
    ) -> tuple[RunState, bool, ControllerResult | None, tuple[DrainOutcome, ...]]:
        if not _can_drain_inbox(self.spec, state, sealed):
            return state, False, None, ()
        drained = drain_inbox_at_safe_point(
            self.spec.run_dir, state, store=services.store, journal=services.journal, policy=self.spec.outer_policy
        )
        if not drained:
            return state, False, None, ()
        refreshed = services.store.load_state()
        base_ctx = self._make_context(services)
        reloop, control_result = _handle_accepted_inbox(drained, self.spec, refreshed, base_ctx)
        if control_result is not None:
            control_result = replace(control_result, ticks_executed=ticks)
        accepted = tuple(item for item in drained if item.decision == "ACCEPTED")
        return services.store.load_state(), reloop, control_result, accepted

    def _prepare_tick(
        self, services: _LoopServices, ticks: int
    ) -> tuple[RunState, bool, ControllerResult | None, tuple[DrainOutcome, ...]]:
        state = self._recover_state(services)
        services.lease.assert_owner()
        services.lease.heartbeat()
        sealed = _enforce_benchmark_seal(self.spec, state)
        if state.fsm_state in _TERMINAL_STATES:
            return state, False, _terminal_result(self.spec, state, ticks), ()
        if services.interrupts.should_park_safely(self.spec.run_dir):
            return state, False, _park_and_result(self.spec, state, self._make_context(services), ticks), ()
        return self._drain_tick_inbox(services, state, sealed, ticks)

    def _run_loop(self, services: _LoopServices) -> ControllerResult:
        ticks = 0
        while True:
            state, reloop, stop, accepted = self._prepare_tick(services, ticks)
            if stop is not None:
                return stop
            if reloop:
                continue
            handled, wait_result = _check_non_active_state(self.spec, state, self._make_context(services, accepted), ticks)
            if wait_result is not None:
                return wait_result
            if handled:
                continue
            if self.spec.max_ticks is not None and ticks >= self.spec.max_ticks:
                return self._max_ticks_result(state, ticks)
            _, stop_result = _run_active_stage(self.spec, state, self._make_context(services, accepted), ticks)
            ticks += 1
            if stop_result is not None:
                return stop_result

    def _max_ticks_result(self, state: RunState, ticks: int) -> ControllerResult:
        write_exit_status(self.spec.run_dir, int(ExitCode.OK), "MAX_TICKS_REACHED", event_seq=state.last_seq)
        return ControllerResult(int(ExitCode.OK), "MAX_TICKS_REACHED", state.fsm_state, ticks)

    def _make_falsification_evaluator_factory(self, journal: OperationJournal) -> Callable[[str, int, str], Any] | None:
        if not (self.spec.research_model or self.spec.evaluator_model):
            return None

        def _factory(model_spec: str, domain: int, stage: str) -> Any:
            return build_runtime_evaluator(
                model_spec,
                journal=journal,
                domain=domain,
                base_url=self.spec.evaluator_base_url,
                api_key=self.spec.evaluator_api_key,
                reasoning_effort=self.spec.evaluator_reasoning_effort,
                custom_codex_config=self.spec.custom_codex_config,
                stage=stage,
            )

        return _factory

    def _run_workspace_falsification(self, services: _LoopServices, initial_state: RunState, run_id: str) -> ControllerResult:
        if self.spec.workspace_dir is None:
            raise ContractError("workspace-falsify route requires workspace_dir.")
        f_cfg = self.spec.falsification_config or FalsificationConfig()
        solver_model = self.spec.research_model or self.spec.evaluator_model
        sealed = _is_sealed_mode(self.spec, initial_state)
        req = WorkspaceLoopRequest(
            run_dir=self.spec.run_dir,
            workspace_dir=self.spec.workspace_dir,
            run_id=run_id,
            falsification_config=f_cfg,
            solver_model=solver_model,
            critic_model=f_cfg.critic_model,
            solver_evaluator=self.spec.research_evaluator,
            critic_evaluator=self.spec.critic_evaluator,
            benchmark_sealed=sealed,
            evaluator_factory=self._make_falsification_evaluator_factory(services.journal),
            budget=services.budget,
            interrupts=services.interrupts,
            base_state_seq=initial_state.last_seq,
            lease=services.lease,
            store=services.store,
        )
        try:
            res = run_workspace_falsification_loop(req)
        except AuthExpiredError as exc:
            write_exit_status(self.spec.run_dir, int(ExitCode.BUDGET_OR_INFRA_PAUSED), "AUTH_EXPIRED", {"error": str(exc)}, event_seq=initial_state.last_seq)
            return ControllerResult(int(ExitCode.BUDGET_OR_INFRA_PAUSED), "AUTH_EXPIRED", initial_state.fsm_state, 0)
        except ReconcileRequiredError as exc:
            write_exit_status(self.spec.run_dir, int(ExitCode.RECONCILE_REQUIRED), "RECONCILE_REQUIRED", {"error": str(exc)}, event_seq=initial_state.last_seq)
            return ControllerResult(int(ExitCode.RECONCILE_REQUIRED), "RECONCILE_REQUIRED", initial_state.fsm_state, 0)
        write_exit_status(
            self.spec.run_dir,
            res.exit_code,
            res.reason,
            {"receipt_path": str(res.delivery_receipt_path) if res.delivery_receipt_path else None, "early_accept": res.early_accept, "promoted": res.promoted},
            event_seq=initial_state.last_seq,
        )
        return ControllerResult(res.exit_code, res.reason, initial_state.fsm_state, res.round_index, receipt_path=res.delivery_receipt_path)

    def run(self) -> ControllerResult:
        """Acquire exclusive lease, recover WAL/journal state, and execute until stop condition."""
        store = RunStore(self.spec.run_dir)
        run_id = _read_run_id_without_mutation(store)
        interrupts = InterruptController()
        sig_ctx = interrupts if threading.current_thread() is threading.main_thread() else nullcontext()
        with sig_ctx, RunnerLease(self.spec.run_dir, run_id) as lease, OperationJournal(self.spec.run_dir) as journal:
            reducer = _make_reducer(self.spec.outer_policy)
            journal.reconcile_prepared_with_wal(store)
            journal.release_orphaned_reservations()
            materialize_memory_intents(self.spec.run_dir, journal)
            with store.acquire_lock():
                initial_state, _ = store.recover_locked(reducer)
            _enforce_benchmark_seal(self.spec, initial_state)
            if self.spec.continue_run:
                InterruptController.clear_pause_request(self.spec.run_dir)
                (self.spec.run_dir / "runtime" / "parked.json").unlink(missing_ok=True)
            verified_aris, non_standard_pin = _resolve_aris_preflight(self.spec)
            services = _LoopServices(
                store=store,
                journal=journal,
                budget=_build_budget_ledger(self.spec, journal),
                lease=lease,
                interrupts=interrupts,
                verified_aris=verified_aris,
                non_standard_pin=non_standard_pin,
            )
            route = resolve_workspace_route(
                self.spec.workspace_dir,
                deliverable=self.spec.deliverable,
                workspace_profile=self.spec.workspace_profile,
                engine=(self.spec.falsification_config.engine if self.spec.falsification_config else "auto"),
            )
            if route == "workspace-falsify":
                return self._run_workspace_falsification(services, initial_state, run_id)
            return self._run_loop(services)


def _require_positive_finite(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ContractError(f"{field_name} must be finite and > 0, got {value!r}.")


def _validate_campaign_spec(spec: CampaignSpec) -> None:
    if spec.benchmark_sealed or os.environ.get("CBE_BENCHMARK_MODE") == "1":
        raise IsolationViolationError("CampaignController is forbidden in benchmark_sealed mode.")
    if spec.max_sealed_lineages < 1:
        raise ContractError(f"max_sealed_lineages must be >= 1, got {spec.max_sealed_lineages}.")
    if spec.max_lineages_started < spec.max_sealed_lineages:
        raise ContractError(
            f"max_lineages_started ({spec.max_lineages_started}) must be >= max_sealed_lineages ({spec.max_sealed_lineages})."
        )
    if spec.max_sealed_lineages > _HARD_MAX_SEALED_LINEAGES and not spec.allow_extended_lineages:
        raise ContractError(
            f"max_sealed_lineages={spec.max_sealed_lineages} exceeds hard cap {_HARD_MAX_SEALED_LINEAGES}."
        )
    if not (0.0 < spec.target_p_accept <= 1.0):
        raise ContractError(f"target_p_accept must be in (0, 1], got {spec.target_p_accept}.")
    _require_positive_finite(spec.global_budget_usd, "global_budget_usd")
    _require_positive_finite(spec.global_budget_gpu_hours, "global_budget_gpu_hours")
    _validate_candidate_disjointness(spec.candidates)


def _validate_candidate_fields(cand: CampaignClusterSpec) -> None:
    if not _LINEAGE_ID_RE.match(cand.lineage_id):
        raise ContractError(f"Invalid lineage_id in campaign candidate: {cand.lineage_id!r}.")
    if not isinstance(cand.assumption_hash, str) or not cand.assumption_hash.strip():
        raise ContractError(f"Empty assumption_hash in campaign candidate {cand.lineage_id!r}.")
    if not cand.primary_claim_ids or any(not isinstance(cid, str) or not cid.strip() for cid in cand.primary_claim_ids):
        raise ContractError(f"primary_claim_ids must be non-empty in campaign candidate {cand.lineage_id!r}.")


def _validate_candidate_disjointness(candidates: tuple[CampaignClusterSpec, ...]) -> None:
    seen_lineages: set[str] = set()
    seen_clusters: set[str] = set()
    seen_assumptions: set[str] = set()
    seen_claims: set[str] = set()
    for cand in candidates:
        _validate_candidate_fields(cand)
        if cand.lineage_id in seen_lineages:
            raise ContractError(f"Duplicate lineage_id in campaign candidates: {cand.lineage_id!r}.")
        if cand.cluster_id in seen_clusters:
            raise ContractError(f"Duplicate cluster_id in campaign candidates: {cand.cluster_id!r}.")
        if cand.assumption_hash in seen_assumptions:
            raise ContractError(f"Duplicate assumption_hash in campaign candidates: {cand.assumption_hash!r}.")
        overlap = seen_claims.intersection(cand.primary_claim_ids)
        if overlap:
            raise ContractError(f"Overlapping primary_claim_ids in {cand.lineage_id}: {sorted(overlap)}.")
        if len(set(cand.primary_claim_ids)) != len(cand.primary_claim_ids):
            raise ContractError(f"Duplicate primary_claim_ids within {cand.lineage_id}.")
        seen_lineages.add(cand.lineage_id)
        seen_clusters.add(cand.cluster_id)
        seen_assumptions.add(cand.assumption_hash)
        seen_claims.update(cand.primary_claim_ids)


def _manifest_candidate_rows(candidates: tuple[CampaignClusterSpec, ...]) -> list[dict[str, Any]]:
    return [
        {
            "lineage_id": cand.lineage_id,
            "cluster_id": cand.cluster_id,
            "assumption_hash": cand.assumption_hash,
            "primary_claim_ids": list(cand.primary_claim_ids),
            "topic": cand.topic,
            "venue": cand.venue,
            "year": cand.year,
        }
        for cand in candidates
    ]


def _expected_manifest_fields(spec: CampaignSpec) -> dict[str, Any]:
    return {
        "candidates": _manifest_candidate_rows(spec.candidates),
        "target_p_accept": spec.target_p_accept,
        "max_sealed_lineages": spec.max_sealed_lineages,
        "max_lineages_started": spec.max_lineages_started,
        "global_budget_usd": spec.global_budget_usd,
        "global_budget_gpu_hours": spec.global_budget_gpu_hours,
    }


def _write_or_verify_manifest(spec: CampaignSpec) -> Path:
    manifest_path = spec.campaign_dir / "campaign_manifest.json"
    expected_fields = _expected_manifest_fields(spec)
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, expected_val in expected_fields.items():
            if existing.get(key) != expected_val:
                raise ContractError(f"Existing campaign_manifest.json field {key!r} differs from spec (mutation forbidden).")
        return manifest_path
    atomic_write_json(manifest_path, {"schema_version": "cbe.campaign_manifest.v1", **expected_fields, "created_utc": _utc_now_iso()})
    return manifest_path


def _load_existing_ledger(ledger_path: Path) -> list[dict[str, Any]]:
    if not ledger_path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for raw_line in ledger_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        if not isinstance(parsed, dict):
            raise ContractError(f"Malformed campaign ledger row in {ledger_path}.")
        entries.append(parsed)
    return entries


def _append_ledger_row(ledger_path: Path, entry: Mapping[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(dict(entry), sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    with ledger_path.open("ab") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _read_lineage_spend(lineage_dir: Path) -> tuple[float, float]:
    state_path = lineage_dir / "run_state.json"
    if not state_path.is_file():
        return 0.0, 0.0
    doc = json.loads(state_path.read_text(encoding="utf-8"))
    return float(doc.get("budget_usd_spent", 0.0)), float(doc.get("budget_gpu_hours_spent", 0.0))


def _classify_lineage_status(result: ControllerResult) -> str:
    if result.exit_code == int(ExitCode.RECONCILE_REQUIRED):
        return "RECONCILE_REQUIRED"
    if result.exit_code == int(ExitCode.ISOLATION_OR_FIREWALL_VIOLATION):
        return "ISOLATION_VIOLATION"
    if result.exit_code == int(ExitCode.AWAITING_HUMAN):
        return "H4_PARKED"
    if result.final_state is FsmState.T_COMPLETED_SEALED:
        return "COMPLETED_SEALED"
    if result.exit_code == 0:
        return result.reason
    return "FAILED"


def _compute_sidak_threshold(target_p_accept: float, max_sealed_lineages: int) -> float | None:
    if max_sealed_lineages <= 1:
        return None
    threshold = 1.0 - (1.0 - target_p_accept) ** (1.0 / max_sealed_lineages)
    return threshold if math.isfinite(threshold) else None


def _campaign_stop_decision(
    spec: CampaignSpec,
    result: ControllerResult,
    sealed_consumed: int,
    spend: tuple[float, float],
) -> tuple[int, str] | None:
    if result.exit_code == int(ExitCode.RECONCILE_REQUIRED):
        return int(ExitCode.RECONCILE_REQUIRED), "RECONCILE_REQUIRED"
    if result.exit_code == int(ExitCode.ISOLATION_OR_FIREWALL_VIOLATION):
        return int(ExitCode.ISOLATION_OR_FIREWALL_VIOLATION), "ISOLATION_VIOLATION"
    if result.p_accept is not None and result.p_accept >= spec.target_p_accept:
        return int(ExitCode.OK), "TARGET_MET"
    if sealed_consumed >= spec.max_sealed_lineages:
        return int(ExitCode.OK), "MAX_SEALED_LINEAGES_REACHED"
    global_usd, global_gpu = spend
    if global_usd >= spec.global_budget_usd or global_gpu >= spec.global_budget_gpu_hours:
        return int(ExitCode.BUDGET_OR_INFRA_PAUSED), "GLOBAL_BUDGET_EXHAUSTED"
    if result.exit_code == int(ExitCode.AWAITING_HUMAN) and not spec.switch_on_h4_park:
        return int(ExitCode.AWAITING_HUMAN), "AWAITING_HUMAN"
    return None


def _derive_claim_status(lineage_dir: Path, result: ControllerResult) -> str:
    if result.exit_code == int(ExitCode.RECONCILE_REQUIRED):
        return "RECONCILE"
    if result.exit_code == int(ExitCode.ISOLATION_OR_FIREWALL_VIOLATION):
        return "ISOLATION_VIOLATION"
    claim_path = lineage_dir / "sealed" / "sealed_eval.claim"
    if claim_path.is_file():
        doc = json.loads(claim_path.read_text(encoding="utf-8"))
        if isinstance(doc, Mapping) and doc.get("status"):
            return str(doc["status"])
    state_path = lineage_dir / "run_state.json"
    if state_path.is_file():
        state_doc = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(state_doc, Mapping) and state_doc.get("sealed_eval_status"):
            return str(state_doc["sealed_eval_status"])
    if result.final_state is FsmState.T_COMPLETED_SEALED:
        return "COMPLETED"
    return "NONE"


def _read_receipt_sha256(lineage_dir: Path, result: ControllerResult) -> str | None:
    target = result.receipt_path if (result.receipt_path and result.receipt_path.is_file()) else (lineage_dir / "sealed" / "normalized_report.json")
    if not target.is_file():
        return None
    doc = json.loads(target.read_text(encoding="utf-8"))
    if isinstance(doc, Mapping):
        return canonical_json_sha256(doc)
    return None


def _build_lineage_entry(
    cand: CampaignClusterSpec,
    lineage_dir: Path,
    result: ControllerResult,
    spend: tuple[float, float],
) -> dict[str, Any]:
    return {
        "lineage_id": cand.lineage_id,
        "cluster_id": cand.cluster_id,
        "status": _classify_lineage_status(result),
        "claim_status": _derive_claim_status(lineage_dir, result),
        "receipt_sha256": _read_receipt_sha256(lineage_dir, result),
        "exit_code": result.exit_code,
        "reason": result.reason,
        "final_state": result.final_state.value,
        "p_accept": result.p_accept,
        "usd_spent": spend[0],
        "gpu_hours_spent": spend[1],
        "recorded_utc": _utc_now_iso(),
    }


def _write_campaign_disclosure(
    spec: CampaignSpec,
    status: tuple[int, str],
    totals: tuple[int, float, float],
    entries: list[dict[str, Any]],
) -> CampaignOutcome:
    sidak = _compute_sidak_threshold(spec.target_p_accept, spec.max_sealed_lineages)
    disclosure_path = spec.campaign_dir / "campaign_disclosure.json"
    atomic_write_json(
        disclosure_path,
        {
            "schema_version": "cbe.campaign_disclosure.v1",
            "exit_code": status[0], "termination_reason": status[1],
            "target_p_accept": spec.target_p_accept, "max_sealed_lineages": spec.max_sealed_lineages,
            "sealed_consumed": totals[0], "sidak_reference_threshold": sidak,
            "global_usd_spent": totals[1], "global_gpu_hours_spent": totals[2],
            "lineages": entries, "written_utc": _utc_now_iso(),
        },
    )
    return CampaignOutcome(status[0], status[1], tuple(entries), disclosure_path, sidak)


def _entry_to_stop_result(entry: Mapping[str, Any]) -> ControllerResult:
    return ControllerResult(
        exit_code=int(entry.get("exit_code", 0)),
        reason=str(entry.get("reason") or ""),
        final_state=FsmState(str(entry.get("final_state", FsmState.T_EXHAUSTED.value))),
        ticks_executed=0,
        p_accept=float(entry["p_accept"]) if entry.get("p_accept") is not None else None,
    )


def _restore_ledger_totals(entries: list[dict[str, Any]]) -> tuple[int, float, float]:
    sealed = sum(
        1
        for row in entries
        if row.get("final_state") == FsmState.T_COMPLETED_SEALED.value or row.get("p_accept") is not None
    )
    usd = sum(float(row.get("usd_spent", 0.0)) for row in entries)
    gpu = sum(float(row.get("gpu_hours_spent", 0.0)) for row in entries)
    return sealed, usd, gpu


def _execute_one_lineage(
    cand: CampaignClusterSpec,
    campaign_dir: Path,
    ledger_path: Path,
    lineage_runner: LineageRunner,
) -> tuple[ControllerResult, dict[str, Any], tuple[float, float]]:
    lineage_dir = campaign_dir / "runs" / cand.lineage_id
    lineage_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = lineage_runner(lineage_dir, cand)
    except ReconcileRequiredError as exc:
        result = ControllerResult(int(ExitCode.RECONCILE_REQUIRED), f"RECONCILE_REQUIRED: {exc}", FsmState.RECONCILE, 0)
    except IsolationViolationError as exc:
        result = ControllerResult(
            int(ExitCode.ISOLATION_OR_FIREWALL_VIOLATION), f"ISOLATION_VIOLATION: {exc}", FsmState.CONTRACT_DRIFT_HALT, 0
        )
    spend = _read_lineage_spend(lineage_dir)
    entry = _build_lineage_entry(cand, lineage_dir, result, spend)
    _append_ledger_row(ledger_path, entry)
    return result, entry, spend


def _run_campaign_loop(
    spec: CampaignSpec,
    ledger_path: Path,
    entries: list[dict[str, Any]],
    lineage_runner: LineageRunner,
) -> CampaignOutcome:
    sealed_consumed, global_usd, global_gpu = _restore_ledger_totals(entries)
    recorded_ids = {str(row["lineage_id"]) for row in entries}
    status = (int(ExitCode.OK), "CANDIDATES_EXHAUSTED")
    for cand in spec.candidates[: spec.max_lineages_started]:
        if cand.lineage_id in recorded_ids:
            continue
        result, entry, spend = _execute_one_lineage(cand, spec.campaign_dir, ledger_path, lineage_runner)
        global_usd, global_gpu = global_usd + spend[0], global_gpu + spend[1]
        sealed_consumed += int(result.final_state is FsmState.T_COMPLETED_SEALED or result.p_accept is not None)
        entries.append(entry)
        recorded_ids.add(cand.lineage_id)
        stop = _campaign_stop_decision(spec, result, sealed_consumed, (global_usd, global_gpu))
        if stop is not None:
            status = stop
            break
    return _write_campaign_disclosure(spec, status, (sealed_consumed, global_usd, global_gpu), entries)


class CampaignController:
    """Opt-in multi-lineage orchestrator enforcing isolation, disjointness, and full disclosure."""

    def __init__(self, spec: CampaignSpec) -> None:
        self.spec = spec

    def run(self, lineage_runner: LineageRunner) -> CampaignOutcome:
        """Run independent candidate lineages sequentially until a stop rule triggers."""
        _validate_campaign_spec(self.spec)
        self.spec.campaign_dir.mkdir(parents=True, exist_ok=True)
        _write_or_verify_manifest(self.spec)
        ledger_path = self.spec.campaign_dir / "campaign_ledger.jsonl"
        entries = _load_existing_ledger(ledger_path)
        totals = _restore_ledger_totals(entries)
        prior_stop = (
            _campaign_stop_decision(self.spec, _entry_to_stop_result(entries[-1]), totals[0], (totals[1], totals[2]))
            if entries
            else None
        )
        if prior_stop is not None:
            return _write_campaign_disclosure(self.spec, prior_stop, totals, entries)
        return _run_campaign_loop(self.spec, ledger_path, entries, lineage_runner)
