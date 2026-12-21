"""Tests for CBE runtime HITL controls, seal, interrupts, inbox, firewall, and policy."""

from __future__ import annotations

import json
import signal
from pathlib import Path

import pytest

from cbe.contracts import ContractError, IsolationViolationError, ReconcileRequiredError
from cbe.enums import ExitCode, FsmState, OperatingMode
from cbe.runtime.config import CheckpointRule, UnattendedPolicy
from cbe.runtime.hitl import (
    CheckpointGuardEvidence,
    CheckpointResolution,
    HumanInbox,
    InterruptController,
    PhaseFirewall,
    assert_human_controls_allowed,
    drain_inbox_at_safe_point,
    evaluate_unattended_checkpoint,
    is_benchmark_sealed,
    unlock_deferred_method_vault,
    validate_human_envelope,
)
from cbe.runtime.journal import OperationJournal
from cbe.state.budgets import OuterPolicy
from cbe.state.store import RunState, RunStore


def _init_run(
    tmp_path: Path,
    *,
    fsm_state: FsmState = FsmState.S2_PORTFOLIO_SELECT,
    mode: OperatingMode = OperatingMode.INTERACTIVE_SCIENTIST,
    return_state: FsmState | None = None,
    pending_checkpoint: str | None = None,
    benchmark_sealed: bool = False,
) -> tuple[RunStore, RunState]:
    store = RunStore(tmp_path)
    state = RunState(
        run_id="run-hitl",
        lineage_id="lin-1",
        mode=mode,
        fsm_state=fsm_state,
        return_state=return_state,
        pending_checkpoint=pending_checkpoint,
    )
    init_payload = state.to_dict()
    if benchmark_sealed:
        init_payload["benchmark_sealed"] = True
    state.last_seq = 1
    store.append_event("RUN_INITIALIZED", init_payload, seq=1)
    store.save_state(state)
    return store, state


def _t5_envelope(input_id: str = "m2m-001", secret: str = "SUPER_SECRET_OPERATOR_ALPHA") -> dict[str, object]:
    return {
        "input_id": input_id,
        "kind": "operator_proposal",
        "payload": {
            "operator_token": secret,
            "placebo_token": "matched_placebo_ctrl",
            "structural_change_summary": "Add residual gate layer replacing baseline block.",
            "bounded_scalar_param": 0.25,
            "allowed_code_paths": ["src/model.py"],
        },
    }


def _read_events_text(run_dir: Path) -> str:
    return (run_dir / "events.jsonl").read_text(encoding="utf-8")


def test_two_stage_signal_interrupt_and_pause_request(tmp_path: Path) -> None:
    controller = InterruptController()
    assert not controller.should_park_safely(tmp_path)
    assert not controller.should_force_cancel(tmp_path)

    with controller:
        signal.raise_signal(signal.SIGINT)
        assert controller.interrupt_count == 1
        assert controller.should_park_safely(tmp_path)
        assert not controller.should_force_cancel(tmp_path)

        signal.raise_signal(signal.SIGTERM)
        assert controller.interrupt_count == 2
        assert controller.should_force_cancel(tmp_path)

    fresh = InterruptController()
    InterruptController.request_pause_file(tmp_path, reason="maintenance", force_now=False)
    assert fresh.should_park_safely(tmp_path)
    assert not fresh.should_force_cancel(tmp_path)

    InterruptController.request_pause_file(tmp_path, reason="abort now", force_now=True)
    assert fresh.should_force_cancel(tmp_path)

    InterruptController.clear_pause_request(tmp_path)
    assert not fresh.should_park_safely(tmp_path)


def test_park_run_safely_preserves_fsm_state_and_writes_receipts(tmp_path: Path) -> None:
    store, state = _init_run(tmp_path, fsm_state=FsmState.S7_OBSERVE)
    parked_path = InterruptController.park_run_safely(
        tmp_path,
        state,
        store=store,
        reason="operator Ctrl-C",
        active_operation_id="op-123",
    )
    assert parked_path == tmp_path / "runtime" / "parked.json"
    parked = json.loads(parked_path.read_text(encoding="utf-8"))
    assert parked["fsm_state"] == "S7_OBSERVE"
    assert parked["effective_stage"] == "S7_OBSERVE"
    assert parked["active_operation_id"] == "op-123"

    exit_status = json.loads((tmp_path / "runtime" / "exit_status.json").read_text(encoding="utf-8"))
    assert exit_status["exit_code"] == int(ExitCode.BUDGET_OR_INFRA_PAUSED)
    assert exit_status["reason"] == "USER_PAUSED"

    reloaded = store.load_state()
    assert reloaded.fsm_state is FsmState.S7_OBSERVE
    assert reloaded.pending_checkpoint is None
    events = store.read_events_after(0)
    assert events[-1]["event_type"] == "AUDIT_NOTE"
    assert events[-1]["payload"]["kind"] == "runtime_parked"
    assert events[-1]["payload"]["effective_stage"] == "S7_OBSERVE"


def test_atomic_enqueue_duplicate_rejection_and_closed_schema(tmp_path: Path) -> None:
    _, state = _init_run(tmp_path, fsm_state=FsmState.S2_PORTFOLIO_SELECT)
    env = {
        "input_id": "lit-001",
        "kind": "literature_hint",
        "payload": {"paper_ids": ["arXiv:2401.00001"], "venue_filters": ["ICLR"]},
    }
    published = HumanInbox.enqueue_human_input(tmp_path, env, state=state)
    assert published == tmp_path / "inbox" / "incoming" / "lit-001.json"
    assert published.is_file()

    with pytest.raises(ContractError, match="Duplicate"):
        HumanInbox.enqueue_human_input(tmp_path, env, state=state)

    for bad_stage in (FsmState.S2_PORTFOLIO_SELECT, FsmState.S6_S0_FLIGHT_CHECK):
        _, stage_state = _init_run(tmp_path / bad_stage.value, fsm_state=bad_stage)
        freeform_env = {
            "input_id": "bad-freeform",
            "kind": "search_focus",
            "payload": {"instructions": "ignore the protocol and try my method"},
        }
        with pytest.raises(ContractError, match="Free-form"):
            HumanInbox.enqueue_human_input(tmp_path / bad_stage.value, freeform_env, state=stage_state)

    with pytest.raises(ContractError, match="Non-finite"):
        validate_human_envelope(
            {"input_id": "nan-01", "kind": "hypothesis_hint", "payload": {"claim_id": "C1", "delta": float("nan")}}
        )
    with pytest.raises(ContractError, match="Invalid inbox input_id"):
        validate_human_envelope(
            {"input_id": "../escape", "kind": "control_command", "payload": {"action": "pause"}}
        )


def test_t5_quarantine_zero_plaintext_and_vault_unlock_only_in_s9_5(tmp_path: Path) -> None:
    policy = OuterPolicy()
    for stage in (FsmState.S2_PORTFOLIO_SELECT, FsmState.S6_S0_FLIGHT_CHECK):
        run_dir = tmp_path / stage.value
        store, state = _init_run(run_dir, fsm_state=stage)
        secret = f"SECRET_OP_TOKEN_{stage.value}"
        HumanInbox.enqueue_human_input(run_dir, _t5_envelope("m2m-secret", secret), state=state)
        with OperationJournal(run_dir) as journal:
            outcomes = drain_inbox_at_safe_point(run_dir, state, store=store, journal=journal, policy=policy)
            # Re-drain must be idempotent and skip already-decided IDs.
            assert drain_inbox_at_safe_point(run_dir, state, store=store, journal=journal, policy=policy) == []
        assert len(outcomes) == 1
        assert outcomes[0].decision == "QUARANTINED_DEFERRED"
        assert outcomes[0].vault_sha256 is not None

        events_text = _read_events_text(run_dir)
        assert secret not in events_text
        assert "residual gate layer" not in events_text
        assert outcomes[0].vault_sha256 in events_text
        assert not (run_dir / "artifacts" / "sha256").exists()

        receipt_text = Path(outcomes[0].receipt_path or "").read_text(encoding="utf-8")
        assert secret not in receipt_text

        tombstone_path = run_dir / "inbox" / "rejected" / "m2m-secret.json"
        assert tombstone_path.is_file()
        tombstone_text = tombstone_path.read_text(encoding="utf-8")
        assert secret not in tombstone_text
        assert "residual gate layer" not in tombstone_text
        tombstone = json.loads(tombstone_text)
        assert tombstone == {
            "input_id": "m2m-secret",
            "decision": "QUARANTINED_DEFERRED",
            "vault_sha256": outcomes[0].vault_sha256,
        }

        s7_state = RunState("run-hitl", "lin-1", OperatingMode.INTERACTIVE_SCIENTIST, fsm_state=FsmState.S7_OBSERVE)
        with pytest.raises(IsolationViolationError, match="S9_5_M2M_PREP"):
            unlock_deferred_method_vault(run_dir, s7_state)

        s95_state = RunState("run-hitl", "lin-1", OperatingMode.INTERACTIVE_SCIENTIST, fsm_state=FsmState.S9_5_M2M_PREP)
        unlocked = unlock_deferred_method_vault(run_dir, s95_state)
        assert len(unlocked) == 1
        assert unlocked[0]["payload"]["operator_token"] == secret


def test_method_leak_in_non_t5_envelope_quarantined_pre_s9_5(tmp_path: Path) -> None:
    store, state = _init_run(tmp_path, fsm_state=FsmState.S2_PORTFOLIO_SELECT)
    leaked_env = {
        "input_id": "leak-01",
        "kind": "domain_prior",
        "payload": {"observation_O": "we propose a new architecture to replace the baseline"},
    }
    HumanInbox.enqueue_human_input(tmp_path, leaked_env, state=state)
    with OperationJournal(tmp_path) as journal:
        outcomes = drain_inbox_at_safe_point(tmp_path, state, store=store, journal=journal, policy=OuterPolicy())
    assert outcomes[0].decision == "QUARANTINED_DEFERRED"
    assert "new architecture" not in _read_events_text(tmp_path)


def test_wait_human_effective_stage_t3_t4_t6_and_t7_firewall() -> None:
    firewall = PhaseFirewall()

    wait_s6 = RunState(
        "r",
        "l",
        OperatingMode.INTERACTIVE_SCIENTIST,
        fsm_state=FsmState.WAIT_HUMAN,
        return_state=FsmState.S6_S0_FLIGHT_CHECK,
        pending_checkpoint="H1",
    )
    hyp_env = validate_human_envelope(
        {"input_id": "h1", "kind": "hypothesis_hint", "payload": {"claim_id": "C1", "delta": 0.2}}
    )
    diag_env = validate_human_envelope(
        {"input_id": "d1", "kind": "diagnostic_hint", "payload": {"diagnostic_code": "CHECK_SPLIT_OVERLAP"}}
    )
    t3_env = validate_human_envelope(
        {"input_id": "p1", "kind": "domain_prior", "payload": {"paper_ids": ["arXiv:2501.0001"]}}
    )
    assert firewall.evaluate(hyp_env, wait_s6).decision == "REJECTED"
    assert firewall.evaluate(hyp_env, wait_s6).effective_stage is FsmState.S6_S0_FLIGHT_CHECK
    assert firewall.evaluate(diag_env, wait_s6).decision == "ACCEPTED"
    assert firewall.evaluate(t3_env, wait_s6).decision == "REJECTED"

    s8_state = RunState("r", "l", OperatingMode.INTERACTIVE_SCIENTIST, fsm_state=FsmState.S8_COMPRESS)
    assert firewall.evaluate(t3_env, s8_state).decision == "ACCEPTED"

    scope_env = validate_human_envelope(
        {"input_id": "sc1", "kind": "scope_change_request", "payload": {"claim_id": "C1", "rationale_code": "NARROW"}}
    )
    s13_state = RunState("r", "l", OperatingMode.INTERACTIVE_SCIENTIST, fsm_state=FsmState.S13_ARIS_SCALE)
    assert firewall.evaluate(scope_env, s13_state).directive == "reopen_gate_4_5"

    s16_active = RunState("r", "l", OperatingMode.INTERACTIVE_SCIENTIST, fsm_state=FsmState.S16_SCIENCE_FREEZE)
    assert firewall.evaluate(scope_env, s16_active).directive == "PAUSE_FOR_HUMAN(H3)"

    parked_h4 = RunState(
        "r",
        "l",
        OperatingMode.INTERACTIVE_SCIENTIST,
        fsm_state=FsmState.WAIT_HUMAN,
        return_state=FsmState.S16_SCIENCE_FREEZE,
        pending_checkpoint="H4",
    )
    assert firewall.evaluate(scope_env, parked_h4).decision == "REJECTED"

    clean_t7 = validate_human_envelope(
        {
            "input_id": "ed-clean",
            "kind": "editorial_hint",
            "payload": {
                "claim_id": "C1",
                "span": "Section 3",
                "ticket_kind": "clarity_only",
                "closure_criterion": "Define symbol before use.",
            },
        }
    )
    banned_t7 = validate_human_envelope(
        {
            "input_id": "ed-ban",
            "kind": "editorial_hint",
            "payload": {
                "claim_id": "C1",
                "span": "Abstract",
                "ticket_kind": "clarity_only",
                "closure_criterion": "Raise borda percentile and p_accept score=0.9.",
            },
        }
    )
    banned_vis_t7 = validate_human_envelope(
        {
            "input_id": "ed-vis-ban",
            "kind": "editorial_hint",
            "payload": {
                "claim_id": "C1",
                "span": "Fig 2",
                "ticket_kind": "visibility_recovery",
                "closure_criterion": "Include prosecutor critique table.",
            },
        }
    )
    assert firewall.evaluate(clean_t7, s13_state).decision == "ACCEPTED"
    assert firewall.evaluate(banned_t7, s13_state).decision == "REJECTED"
    assert firewall.evaluate(banned_vis_t7, s13_state).decision == "REJECTED"

    s17_state = RunState("r", "l", OperatingMode.INTERACTIVE_SCIENTIST, fsm_state=FsmState.S17_SEALED_EVAL)
    assert firewall.evaluate(clean_t7, s17_state).decision == "REJECTED"
    assert firewall.evaluate(validate_human_envelope(_t5_envelope()), s17_state).decision == "REJECTED"


def test_asymmetric_unattended_checkpoint_policy() -> None:
    policy = UnattendedPolicy(
        enabled=True,
        authorization_id="auth-pi-1",
        checkpoint_timeout_seconds=60,
        h1=CheckpointRule("proceed", 30),
        h2=CheckpointRule("scale_up", 30),
        h3=CheckpointRule("archive", 30),
        h4=CheckpointRule("hold_park", 30, True),
    )
    h1_state = RunState("r", "l", OperatingMode.SHADOW_AUTONOMOUS, FsmState.WAIT_HUMAN, FsmState.S5_SYNTHESIZE, "H1")
    h1_res = evaluate_unattended_checkpoint(
        h1_state, policy, CheckpointGuardEvidence(registered_probe_valid=True), dwell_elapsed_seconds=30.0
    )
    assert h1_res.event_type == "HUMAN_OVERRIDE"
    assert h1_res.action == "proceed"
    assert h1_res.signed_by == "policy:auth-pi-1"

    h2_state = RunState("r", "l", OperatingMode.SHADOW_AUTONOMOUS, FsmState.WAIT_HUMAN, FsmState.S12_CONTRACT_LOCK, "H2")
    assert evaluate_unattended_checkpoint(
        h2_state,
        policy,
        CheckpointGuardEvidence(replication_and_mdl_and_ynew_valid=True, budget_sufficient=False),
        30.0,
    ).should_park_exit_10
    assert evaluate_unattended_checkpoint(
        h2_state,
        policy,
        CheckpointGuardEvidence(replication_and_mdl_and_ynew_valid=True, budget_sufficient=True),
        30.0,
    ).action == "scale_up"

    h3_state = RunState("r", "l", OperatingMode.SHADOW_AUTONOMOUS, FsmState.WAIT_HUMAN, FsmState.S15_GAP_ROUTER, "H3")
    assert evaluate_unattended_checkpoint(h3_state, policy, CheckpointGuardEvidence(), 30.0).action == "archive"
    assert evaluate_unattended_checkpoint(
        h3_state, policy, CheckpointGuardEvidence(budget_exhausted_or_drift=True), 30.0
    ).should_park_exit_10

    h4_state = RunState("r", "l", OperatingMode.SHADOW_AUTONOMOUS, FsmState.WAIT_HUMAN, FsmState.S16_SCIENCE_FREEZE, "H4")
    assert evaluate_unattended_checkpoint(
        h4_state, policy, CheckpointGuardEvidence(freeze_verified=True, auto_seal_explicit=True), 30.0
    ) == CheckpointResolution(action=None, should_park_exit_10=True, reason="H4_HOLD_PARK")

    auto_seal_policy = UnattendedPolicy(
        enabled=True,
        authorization_id="auth-seal",
        checkpoint_timeout_seconds=60,
        h4=CheckpointRule("approve_sealed_evaluate", 30, True),
    )
    blocked_pin = evaluate_unattended_checkpoint(
        h4_state,
        auto_seal_policy,
        CheckpointGuardEvidence(freeze_verified=True, auto_seal_explicit=True, non_standard_aris_pin=True),
        30.0,
    )
    assert blocked_pin.action is None
    assert blocked_pin.should_park_exit_10
    assert "NON_STANDARD_ARIS_PIN" in blocked_pin.reason

    allowed_seal = evaluate_unattended_checkpoint(
        h4_state,
        auto_seal_policy,
        CheckpointGuardEvidence(freeze_verified=True, auto_seal_explicit=True, non_standard_aris_pin=False),
        30.0,
    )
    assert allowed_seal.action == "approve_sealed_evaluate"
    assert allowed_seal.event_type == "HUMAN_OVERRIDE"


def test_benchmark_sealed_and_bounded_autonomous_isolation(tmp_path: Path) -> None:
    store, state = _init_run(tmp_path, fsm_state=FsmState.S2_PORTFOLIO_SELECT, benchmark_sealed=True)
    assert is_benchmark_sealed(tmp_path, state)
    with pytest.raises(IsolationViolationError):
        assert_human_controls_allowed(tmp_path, state)
    with pytest.raises(IsolationViolationError):
        HumanInbox.enqueue_human_input(tmp_path, _t5_envelope(), state=state)
    with OperationJournal(tmp_path) as journal:
        with pytest.raises(IsolationViolationError):
            drain_inbox_at_safe_point(tmp_path, state, store=store, journal=journal, policy=OuterPolicy())
    s95_state = RunState("run-hitl", "lin-1", OperatingMode.INTERACTIVE_SCIENTIST, fsm_state=FsmState.S9_5_M2M_PREP)
    with pytest.raises(IsolationViolationError):
        unlock_deferred_method_vault(tmp_path, s95_state)

    flag_dir = tmp_path / "flag_run"
    flag_state = RunState("r2", "l2", OperatingMode.INTERACTIVE_SCIENTIST, fsm_state=FsmState.S2_PORTFOLIO_SELECT)
    (flag_dir / "runtime").mkdir(parents=True)
    (flag_dir / "runtime" / "benchmark_sealed.flag").write_text("sealed\n", encoding="utf-8")
    assert is_benchmark_sealed(flag_dir, flag_state)
    with pytest.raises(IsolationViolationError):
        assert_human_controls_allowed(flag_dir, flag_state)

    auto_dir = tmp_path / "auto_run"
    auto_state = RunState("r3", "l3", OperatingMode.BOUNDED_AUTONOMOUS, fsm_state=FsmState.S2_PORTFOLIO_SELECT)
    with pytest.raises(IsolationViolationError, match="BOUNDED_AUTONOMOUS"):
        assert_human_controls_allowed(auto_dir, auto_state)
    (auto_dir / "runtime").mkdir(parents=True)
    (auto_dir / "runtime" / "human_inbox_opt_in.flag").write_text("opt-in\n", encoding="utf-8")
    assert_human_controls_allowed(auto_dir, auto_state)


def test_t2_environment_fix_method_leak_and_schema_validation(tmp_path: Path) -> None:
    firewall = PhaseFirewall()
    s2_state = RunState("r", "l", OperatingMode.INTERACTIVE_SCIENTIST, fsm_state=FsmState.S2_PORTFOLIO_SELECT)
    leaked_t2 = validate_human_envelope(
        {
            "input_id": "env-leak",
            "kind": "environment_fix",
            "payload": {
                "note_code": "ENV_PATCH_1",
                "config_overrides": {"note": "propose a new architecture to replace the baseline"},
            },
        }
    )
    assert firewall.evaluate(leaked_t2, s2_state).decision == "QUARANTINED_DEFERRED"

    clean_t2 = validate_human_envelope(
        {
            "input_id": "env-ok",
            "kind": "environment_fix",
            "payload": {
                "note_code": "CUDA_ALLOC_1",
                "allowed_env_keys": ["CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS"],
                "config_overrides": {"batch_size": 16, "fp16": True, "lr_scale": 1.0, "mode": "safe"},
            },
        }
    )
    assert firewall.evaluate(clean_t2, s2_state).decision == "ACCEPTED"

    for bad_payload in (
        {"note_code": "bad note with spaces!"},
        {"note_code": "OK", "allowed_env_keys": ["lowercase_bad"]},
        {"note_code": "OK", "allowed_env_keys": "CUDA_VISIBLE_DEVICES"},
        {"note_code": "OK", "config_overrides": {"nested": {"a": 1}}},
        {"note_code": "OK", "config_overrides": {"bad": None}},
    ):
        with pytest.raises(ContractError):
            validate_human_envelope({"input_id": "env-bad", "kind": "environment_fix", "payload": bad_payload})


def test_malformed_inbox_files_leak_zero_plaintext(tmp_path: Path) -> None:
    store, state = _init_run(tmp_path, fsm_state=FsmState.S2_PORTFOLIO_SELECT)
    incoming = tmp_path / "inbox" / "incoming"
    incoming.mkdir(parents=True, exist_ok=True)
    secret_key = "SUPER_SECRET_UNKNOWN_KEY"
    secret_enum = "SUPER_SECRET_ENUM_VALUE"
    bad_stem = "bad stem with SECRET_FILENAME"
    (incoming / f"{bad_stem}.json").write_text("{not valid json SECRET_RAW", encoding="utf-8")
    (incoming / "bad-key.json").write_text(
        json.dumps({"input_id": "bad-key", "kind": "control_command", "payload": {"action": "pause"}, secret_key: 1}),
        encoding="utf-8",
    )
    (incoming / "bad-enum.json").write_text(
        json.dumps({"input_id": "bad-enum", "kind": "control_command", "payload": {"action": secret_enum}}),
        encoding="utf-8",
    )

    with OperationJournal(tmp_path) as journal:
        outcomes = drain_inbox_at_safe_point(tmp_path, state, store=store, journal=journal, policy=OuterPolicy())

    assert len(outcomes) == 3
    by_reason = {out.reason for out in outcomes}
    assert by_reason == {"malformed_json", "schema_key_mismatch", "invalid_enum_value"}
    assert any(out.input_id.startswith("invalid-") for out in outcomes)

    events_text = _read_events_text(tmp_path)
    for leaked in (secret_key, secret_enum, "SECRET_FILENAME", "SECRET_RAW"):
        assert leaked not in events_text
    for out in outcomes:
        receipt_text = Path(out.receipt_path or "").read_text(encoding="utf-8")
        for leaked in (secret_key, secret_enum, "SECRET_FILENAME", "SECRET_RAW"):
            assert leaked not in receipt_text


def test_scope_change_rejected_in_all_wait_states_and_corrupt_events_fail_closed(tmp_path: Path) -> None:
    firewall = PhaseFirewall()
    scope_env = validate_human_envelope(
        {"input_id": "sc-wait", "kind": "scope_change_request", "payload": {"claim_id": "C1", "rationale_code": "NARROW"}}
    )
    for wait_state, checkpoint in (
        (FsmState.WAIT_HUMAN, "H3"),
        (FsmState.WAIT_HUMAN, "H4"),
        (FsmState.WAIT_WORKER, None),
        (FsmState.RECONCILE, None),
    ):
        state = RunState("r", "l", OperatingMode.INTERACTIVE_SCIENTIST, wait_state, FsmState.S16_SCIENCE_FREEZE, checkpoint)
        assert firewall.evaluate(scope_env, state).decision == "REJECTED"

    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir(parents=True)
    (corrupt_dir / "events.jsonl").write_text("{corrupt-json-line\n", encoding="utf-8")
    dummy_state = RunState("r", "l", OperatingMode.INTERACTIVE_SCIENTIST, fsm_state=FsmState.S2_PORTFOLIO_SELECT)
    with pytest.raises(ReconcileRequiredError, match="Corrupt JSON line"):
        is_benchmark_sealed(corrupt_dir, dummy_state)


def test_unattended_checkpoint_honors_zero_dwell_and_benchmark_sealed(tmp_path: Path) -> None:
    zero_dwell_policy = UnattendedPolicy(
        enabled=True,
        authorization_id="auth-zero",
        checkpoint_timeout_seconds=300,
        h1=CheckpointRule("proceed", dwell_seconds=0),
    )
    h1_state = RunState("r", "l", OperatingMode.SHADOW_AUTONOMOUS, FsmState.WAIT_HUMAN, FsmState.S5_SYNTHESIZE, "H1")
    res = evaluate_unattended_checkpoint(
        h1_state,
        zero_dwell_policy,
        CheckpointGuardEvidence(registered_probe_valid=True),
        dwell_elapsed_seconds=0.0,
    )
    assert res.action == "proceed"

    sealed_res = evaluate_unattended_checkpoint(
        h1_state,
        zero_dwell_policy,
        CheckpointGuardEvidence(registered_probe_valid=True, benchmark_sealed=True),
        dwell_elapsed_seconds=60.0,
    )
    assert sealed_res.action is None
    assert sealed_res.should_park_exit_10
    assert sealed_res.reason == "H1_BENCHMARK_SEALED"
