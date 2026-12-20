"""Tests for RunStore recovery, concurrent locking, OT2 memory, budgets, and pure FSM."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from cbe.contracts import ContractDriftError, ContractError, ReconcileRequiredError
from cbe.enums import ExecutionPurpose, FsmState, GateB, OperatingMode
from cbe.state.budgets import ExecutionArtifactRef, OuterPolicy, admissible_scientific_artifacts, check_fork_budget
from cbe.state.fsm import (
    DomainEvent,
    apply_event_dict,
    native_gate15_to_event,
    native_gate45_to_event,
    transition,
)
from cbe.state.memory import ConfounderEntry, EpistemicMemory, RefutationEntry
from cbe.state.store import RunState, RunStore


def test_run_store_recovery_tail_repair_interior_corruption_and_concurrency(tmp_path: Path) -> None:
    policy = OuterPolicy()
    store = RunStore(tmp_path / "run1")
    store.ensure_layout()
    init_state = RunState("run1", "lin1", OperatingMode.INTERACTIVE_SCIENTIST, FsmState.S0_INIT, last_seq=1)
    store.append_event("RUN_INITIALIZED", init_state.to_dict(), seq=1)
    # Crash before initial run_state.json written, plus durable FSM event + torn tail.
    store.append_event("FSM_EVENT", {"kind": "COMPAT_VERIFIED", "payload": {}}, seq=2)
    with store.events_path.open("a", encoding="utf-8") as handle:
        handle.write('{"seq": 3, "trunc')
    with store.acquire_lock():
        recovered, replayed = store.recover_locked(lambda cur, ev: apply_event_dict(cur, ev, policy))
    assert replayed == 1
    assert recovered.fsm_state is FsmState.S1_EXTRACT and recovered.last_seq == 2

    # Concurrent atomic commits produce unique contiguous sequences.
    errors: list[Exception] = []
    barrier = threading.Barrier(2)

    def _worker(tag: str) -> None:
        try:
            barrier.wait()
            store.commit_event("AUDIT_NOTE", {"tag": tag}, lambda cur, ev: apply_event_dict(cur, ev, policy))
        except (ContractError, OSError, RuntimeError, ValueError) as exc:  # pragma: no cover - test assertion
            errors.append(exc)

    t1 = threading.Thread(target=_worker, args=("a",))
    t2 = threading.Thread(target=_worker, args=("b",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert not errors
    assert store.load_state().last_seq == 4

    # Interior corruption raises ReconcileRequiredError.
    corrupt_store = RunStore(tmp_path / "corrupt")
    corrupt_store.ensure_layout()
    corrupt_store.events_path.write_text('{"seq": 1, "bad\n{"seq": 2, "event_type": "RUN_INITIALIZED", "payload": {}}\n', encoding="utf-8")
    with pytest.raises(ReconcileRequiredError, match="Interior"):
        corrupt_store.read_events_after(0)

    # Corrupt content-addressed artifact is detected by rehash.
    digest = store.put_artifact(b"raw-bytes")
    dest = store.artifacts_dir / digest[:2] / digest
    dest.chmod(0o644)
    dest.write_bytes(b"tampered!")
    with pytest.raises(ContractDriftError, match="Corrupt content-addressed"):
        store.put_artifact(b"raw-bytes")


def test_ecl_erl_ot2_split_mismatch_guard_and_dedup(tmp_path: Path) -> None:
    memory = EpistemicMemory(tmp_path)
    smuggled = RefutationEntry("r0", "CL-1", "hash-a", "D1", "DISCONFIRMED", "w", "sha0")
    conf = ConfounderEntry("c0", "protocol_confounder", "prep_bug", "sig0", ("P1",), ("P1",), "sha0")
    with pytest.raises(ContractError, match="mismatch"):
        memory.record_gate_b_negative(GateB.RESOLVED, smuggled, conf)

    ref = RefutationEntry("r1", "CL-1", "hash-a", "D1", "DISCONFIRMED", "witness", "sha1")
    with pytest.raises(ContractError, match="OT2"):
        memory.record_gate_b_negative(GateB.DISCONFIRMED, ref, conf)
    memory.record_gate_b_negative(GateB.DISCONFIRMED, ref)
    assert memory.ecl_signatures() == frozenset()

    from p_accept.proposal_gate import canonical_json_sha256

    resolved_ref = RefutationEntry("r2", "CL-2", canonical_json_sha256("assm x"), "D1", "RESOLVED", "w", "sha2")
    resolved_conf = ConfounderEntry("c2", "protocol_confounder", "split_mismatch", "sig2", ("P1", "P2", "P3"), ("P1", "P2", "P3"), "sha2")
    memory.record_gate_b_negative(GateB.RESOLVED, resolved_ref, resolved_conf)
    memory.record_gate_b_negative(GateB.RESOLVED, resolved_ref, resolved_conf)
    assert len(memory.ecl_path.read_text(encoding="utf-8").splitlines()) == 1
    assert memory.is_blocked_by_erl("assm x", "D1") is True
    assert memory.is_blocked_by_erl("assm x", "D2") is False
    promotions = memory.find_confounder_promotions(min_high_tier_papers=3)
    assert len(promotions) == 1 and promotions[0]["h0_class"] == "split_mismatch"


def test_admissible_scientific_artifacts_excludes_debug() -> None:
    artifacts = [
        ExecutionArtifactRef("a1", ExecutionPurpose.DEBUG, True, True),
        ExecutionArtifactRef("a2", ExecutionPurpose.PRIMARY, True, True),
        ExecutionArtifactRef("a3", ExecutionPurpose.REPLICATION, False, True),
    ]
    assert [ref.artifact_sha256 for ref in admissible_scientific_artifacts(artifacts)] == ["a2"]


def test_fsm_nested_gate15_gate45_routing_and_wait_guards() -> None:
    policy = OuterPolicy()
    state = RunState("r", "l", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S2_PORTFOLIO_SELECT)
    state = transition(state, DomainEvent("CLUSTER_SELECTED", {"cluster_id": "CL-1"}), policy).next_state
    with pytest.raises(ContractError, match="already exists"):
        s2_dup = RunState("r", "l", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S2_PORTFOLIO_SELECT, clusters=state.clusters)
        transition(s2_dup, DomainEvent("CLUSTER_SELECTED", {"cluster_id": "CL-1"}), policy)

    state = transition(state, DomainEvent("LEDGER_READY"), policy).next_state
    g15_evt = native_gate15_to_event({
        "routing_decision": "pass_to_probe",
        "value_bracket": {"upside_required": True, "null_diagnostic": {"anchor_duels": {"low": "win"}}},
        "gate_checks": {"null_diagnostic_passed_gate15": True},
    })
    s5 = transition(state, g15_evt, policy).next_state
    assert s5.clusters["CL-1"]["upside_required_at_g15"] is True
    assert s5.clusters["CL-1"]["gate15_null_diagnostic_passed"] is True

    # Nested pause is forbidden; terminal state rejects pause.
    paused = transition(s5, DomainEvent("PAUSE_FOR_HUMAN", {"checkpoint": "H1"}), policy).next_state
    with pytest.raises(ContractError, match="Cannot pause"):
        transition(paused, DomainEvent("PAUSE_FOR_WORKER"), policy)
    with pytest.raises(ContractError, match="Terminal or halted"):
        transition(RunState("r", "l", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.T_COMPLETED_SEALED), DomainEvent("PAUSE_FOR_HUMAN"), policy)

    # Gate 4.5 fatal failure archives to ERL instead of S11A; sole open_addressable_objections retries S5.
    s10 = RunState("r", "l", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S10_GATE_4_5_EVAL, active_cluster_id="CL-1", clusters=s5.clusters)
    fatal = transition(s10, native_gate45_to_event({"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["h_filter_thesis_fatal"]}), policy)
    assert fatal.next_state.fsm_state is FsmState.S2_PORTFOLIO_SELECT
    assert fatal.next_state.clusters["CL-1"]["status"] == "C_ARCHIVED_GATE45_FATAL"
    retry_obj = transition(s10, native_gate45_to_event({"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["open_addressable_objections"]}), policy)
    assert retry_obj.next_state.fsm_state is FsmState.S5_SYNTHESIZE
    diag = transition(s10, native_gate45_to_event({"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["scale_up_necessity_empty"]}), policy)
    assert diag.next_state.fsm_state is FsmState.S11A_DIAG_NOTE
    held = transition(s10, native_gate45_to_event({"routing_decision": "hold", "hold_reason": "HOLD_FIX_PROBE"}), policy)
    assert held.next_state.fsm_state is FsmState.S7_OBSERVE


def test_fsm_reopen_persists_rebind_through_s13_and_budgets_enforce() -> None:
    policy = OuterPolicy()
    state = RunState("r", "l", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S7_OBSERVE, active_cluster_id="CL-1", clusters={"CL-1": {"status": "active", "contract_revision": 1, "sealed": True, "draft_revisions_used": 0, "test_expansion_forks_used": 0, "scope_retreat_forks_used": 0, "reopen_gate_4_5_active": False, "scale_execution_mode": "normal", "objection_closure_retries_used": 0, "cohort_expansions_used": 0, "setup_env_swaps_used": 0, "sci_debug_used": 0, "power_topup_used": 0, "split_probes_used": 0, "upside_required_at_g15": False, "gate15_null_diagnostic_passed": False, "method_unlocked": False}})
    s8 = transition(state, DomainEvent("OBSERVATION_RECORDED", {"gate_b_state": "PERSISTENT", "replication_passed": True}), policy).next_state
    s9 = transition(s8, DomainEvent("COMPRESS_VERIFIED"), policy).next_state
    s9_5 = transition(s9, DomainEvent("Y_NEW_VERIFIED", {"track_a_subset_ok": False}), policy).next_state
    assert s9_5.fsm_state is FsmState.S9_5_M2M_PREP
    assert s9_5.clusters["CL-1"]["test_expansion_forks_used"] == 1
    s10 = transition(s9_5, DomainEvent("M2M_OPERATOR_LOCKED"), policy).next_state
    assert s10.clusters["CL-1"]["test_expansion_forks_used"] == 2
    with pytest.raises(ContractError):
        check_fork_budget(s10.clusters["CL-1"], "test_expansion", policy)

    s12 = transition(s10, DomainEvent("GATE_4_5_RESULT", {"routing_decision": "pass_to_full_scale"}), policy).next_state
    s13 = transition(s12, DomainEvent("CONTRACT_LOCKED"), policy).next_state
    s14 = transition(s13, DomainEvent("SCALE_BOUND"), policy).next_state
    s15 = transition(s14, DomainEvent("AUDITS_EMITTED", {"receipt_digests": {"a": "1", "b": "2", "c": "3", "d": "4"}}), policy).next_state
    # Overflow blocks gap_free.
    overflow_pause = transition(s15, DomainEvent("ROUTER_TICKETS", {"route": "gap_free", "overflow_blocking": True}), policy)
    assert overflow_pause.next_state.fsm_state is FsmState.WAIT_HUMAN and overflow_pause.next_state.pending_checkpoint == "H3"

    reopen_s9 = transition(s15, DomainEvent("ROUTER_TICKETS", {"route": "reopen_gate_4_5"}), policy).next_state
    reopen_s10 = transition(reopen_s9, DomainEvent("Y_NEW_VERIFIED"), policy).next_state
    fast_s12 = transition(reopen_s10, DomainEvent("GATE_4_5_RESULT", {"routing_decision": "pass_to_full_scale", "existing_artifacts_cover_scope": True}), policy).next_state
    # Survive full JSON snapshot round-trip into S13 rebind_only without retraining!
    reloaded = RunState.from_dict(fast_s12.to_dict())
    fast_s13 = transition(reloaded, DomainEvent("CONTRACT_LOCKED", {}), policy)
    assert "rebind_result_to_claim_only" in fast_s13.directives
    s14_after = transition(fast_s13.next_state, DomainEvent("SCALE_BOUND"), policy).next_state
    assert s14_after.clusters["CL-1"]["reopen_gate_4_5_active"] is False

    # Budget exhaustion pauses to WAIT_HUMAN instead of ignoring spend.
    over_budget = transition(s14_after, DomainEvent("AUDITS_EMITTED", {"receipt_digests": {"a": "1", "b": "2", "c": "3", "d": "4"}, "delta_usd": 999.0}), policy)
    assert over_budget.next_state.fsm_state is FsmState.WAIT_HUMAN
    assert any(d.startswith("budget_exhausted:") for d in over_budget.directives)


    # Budget exhaustion pauses to WAIT_HUMAN instead of ignoring spend.
    over_budget = transition(s14_after, DomainEvent("AUDITS_EMITTED", {"receipt_digests": {"a": "1", "b": "2", "c": "3", "d": "4"}, "delta_usd": 999.0}), policy)
    assert over_budget.next_state.fsm_state is FsmState.WAIT_HUMAN
    assert any(d.startswith("budget_exhausted:") for d in over_budget.directives)


def test_hitl_breakpoints_all_modes_override_verbs_and_seq_gap(tmp_path: Path) -> None:
    policy = OuterPolicy()
    # Non-contiguous event sequence fails closed during replay.
    gap_store = RunStore(tmp_path / "gap")
    gap_store.ensure_layout()
    init_gap = RunState("g", "lg", OperatingMode.INTERACTIVE_SCIENTIST, FsmState.S0_INIT, last_seq=1)
    gap_store.append_event("RUN_INITIALIZED", init_gap.to_dict(), seq=1)
    gap_store.append_event("FSM_EVENT", {"kind": "COMPAT_VERIFIED", "payload": {}}, seq=3)
    with pytest.raises(ReconcileRequiredError, match="Non-contiguous"):
        with gap_store.acquire_lock():
            gap_store.recover_locked(lambda cur, ev: apply_event_dict(cur, ev, policy))

    # interactive_scientist auto-pauses at H1, H2, and H4.
    s0 = RunState("hi", "lhi", OperatingMode.INTERACTIVE_SCIENTIST, FsmState.S2_PORTFOLIO_SELECT)
    s3 = transition(s0, DomainEvent("CLUSTER_SELECTED", {"cluster_id": "CL-1"}), policy).next_state
    s4 = transition(s3, DomainEvent("LEDGER_READY"), policy).next_state
    h1 = transition(s4, DomainEvent("GATE_1_5_RESULT", {"routing_decision": "pass_to_probe"}), policy)
    assert h1.next_state.fsm_state is FsmState.WAIT_HUMAN and h1.next_state.pending_checkpoint == "H1"
    assert "seal_epoch_1_5" in h1.directives and "breakpoint_alpha_awaiting_pi" in h1.directives

    # Reject wrong checkpoint and non-WAIT_HUMAN override.
    with pytest.raises(ContractError, match="No pending WAIT_HUMAN"):
        apply_event_dict(s4, {"event_type": "HUMAN_OVERRIDE", "payload": {"checkpoint": "H1", "action": "proceed"}}, policy)
    with pytest.raises(ContractError, match="mismatch"):
        transition(h1.next_state, DomainEvent("HUMAN_OVERRIDE", {"checkpoint": "H2", "action": "scale_up"}), policy)

    # switch_cluster clears method_unlocked and archives to S2.
    switched = transition(h1.next_state, DomainEvent("HUMAN_OVERRIDE", {"checkpoint": "H1", "action": "switch_cluster"}), policy)
    assert switched.next_state.fsm_state is FsmState.S2_PORTFOLIO_SELECT
    assert switched.next_state.clusters["CL-1"]["method_unlocked"] is False

    # H1 proceed -> S5 -> ... -> H2 scale_up_diagnostic_matrix -> S12 -> ... -> H4 abort -> T_EXHAUSTED.
    s5 = transition(h1.next_state, DomainEvent("HUMAN_OVERRIDE", {"checkpoint": "H1", "action": "proceed"}), policy).next_state
    s6 = transition(s5, DomainEvent("PROBE_SPEC_LOCKED"), policy).next_state
    s7 = transition(s6, DomainEvent("FLIGHT_OK"), policy).next_state
    s8 = transition(s7, DomainEvent("OBSERVATION_RECORDED", {"gate_b_state": "PERSISTENT", "replication_passed": True}), policy).next_state
    s9 = transition(s8, DomainEvent("COMPRESS_VERIFIED"), policy).next_state
    s9_5 = transition(s9, DomainEvent("Y_NEW_VERIFIED", {"track_a_subset_ok": True}), policy).next_state
    s10 = transition(s9_5, DomainEvent("M2M_OPERATOR_LOCKED"), policy).next_state
    h2 = transition(s10, DomainEvent("GATE_4_5_RESULT", {"routing_decision": "pass_to_full_scale"}), policy)
    assert h2.next_state.fsm_state is FsmState.WAIT_HUMAN and h2.next_state.pending_checkpoint == "H2"
    assert "seal_epoch_4_5_and_4_8" in h2.directives
    s12_dm = transition(h2.next_state, DomainEvent("HUMAN_OVERRIDE", {"checkpoint": "H2", "action": "scale_up_diagnostic_matrix"}), policy).next_state
    assert s12_dm.fsm_state is FsmState.S12_CONTRACT_LOCK
    assert s12_dm.clusters["CL-1"]["method_unlocked"] is False
    assert s12_dm.clusters["CL-1"]["scale_execution_mode"] == "diagnostic_matrix"

    s13 = transition(s12_dm, DomainEvent("CONTRACT_LOCKED"), policy).next_state
    s14 = transition(s13, DomainEvent("SCALE_BOUND"), policy).next_state
    s15 = transition(s14, DomainEvent("AUDITS_EMITTED", {"receipt_digests": {"a": "1", "b": "2", "c": "3", "d": "4"}}), policy).next_state
    h4 = transition(s15, DomainEvent("ROUTER_TICKETS", {"route": "gap_free"}), policy)
    assert h4.next_state.fsm_state is FsmState.WAIT_HUMAN and h4.next_state.pending_checkpoint == "H4"
    assert "build_science_freeze_manifest" in h4.directives
    aborted = transition(h4.next_state, DomainEvent("HUMAN_OVERRIDE", {"checkpoint": "H4", "action": "abort"}), policy).next_state
    assert aborted.fsm_state is FsmState.T_EXHAUSTED

    # H3 extend_1_round_signed decrements router_rounds_used; stop_as_diagnostic_note enters S11A.
    s15_max = RunState("r3", "l3", OperatingMode.INTERACTIVE_SCIENTIST, FsmState.S15_GAP_ROUTER, active_cluster_id="CL-1", router_rounds_used=policy.max_router_rounds, clusters=s15.clusters)
    h3 = transition(s15_max, DomainEvent("ROUTER_TICKETS", {"route": "writer_ticket"}), policy).next_state
    assert h3.fsm_state is FsmState.WAIT_HUMAN and h3.pending_checkpoint == "H3"
    ext = transition(h3, DomainEvent("HUMAN_OVERRIDE", {"checkpoint": "H3", "action": "extend_1_round_signed"}), policy).next_state
    assert ext.fsm_state is FsmState.S15_GAP_ROUTER and ext.router_rounds_used == policy.max_router_rounds - 1
    diag = transition(h3, DomainEvent("HUMAN_OVERRIDE", {"checkpoint": "H3", "action": "stop_as_diagnostic_note"}), policy).next_state
    assert diag.fsm_state is FsmState.S11A_DIAG_NOTE and diag.clusters["CL-1"]["method_unlocked"] is False

    # shadow_autonomous skips H1 pause yet pauses at H2; bounded_autonomous flows through both.
    sh_s4 = RunState("sh", "lsh", OperatingMode.SHADOW_AUTONOMOUS, FsmState.S4_GATE_1_5_EVAL, active_cluster_id="CL-1", clusters=s4.clusters)
    assert transition(sh_s4, DomainEvent("GATE_1_5_RESULT", {"routing_decision": "pass_to_probe"}), policy).next_state.fsm_state is FsmState.S5_SYNTHESIZE
    ba_s15 = RunState("ba", "lba", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S15_GAP_ROUTER, active_cluster_id="CL-1", clusters=s15.clusters)
    assert transition(ba_s15, DomainEvent("ROUTER_TICKETS", {"route": "gap_free"}), policy).next_state.fsm_state is FsmState.S16_SCIENCE_FREEZE

    # Terminal state cannot be overwritten by CONTRACT_DRIFT_DETECTED.
    term = RunState("tm", "ltm", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.T_COMPLETED_SEALED)
    with pytest.raises(ContractError, match="Terminal"):
        transition(term, DomainEvent("CONTRACT_DRIFT_DETECTED"), policy)

    # Reopen flags clear on non-rebind exits (fatal Gate 4.5, diagnostic note, switch_cluster).
    reopen_clusters = {"CL-1": {**s10.clusters["CL-1"], "reopen_gate_4_5_active": True, "scale_execution_mode": "rebind_only"}}
    s10_re = RunState("re", "lre", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S10_GATE_4_5_EVAL, active_cluster_id="CL-1", clusters=reopen_clusters)
    fatal_re = transition(s10_re, native_gate45_to_event({"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["h_filter_thesis_fatal"]}), policy).next_state
    assert fatal_re.clusters["CL-1"]["reopen_gate_4_5_active"] is False and fatal_re.clusters["CL-1"]["scale_execution_mode"] == "normal"
    diag_re = transition(s10_re, native_gate45_to_event({"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["scale_up_necessity_empty"]}), policy).next_state
    assert diag_re.clusters["CL-1"]["reopen_gate_4_5_active"] is False and diag_re.clusters["CL-1"]["scale_execution_mode"] == "normal"
