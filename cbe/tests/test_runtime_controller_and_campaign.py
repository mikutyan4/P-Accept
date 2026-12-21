"""End-to-end tests for ResearchController and CampaignController."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from cbe.contracts import ContractError, IsolationViolationError, ReconcileRequiredError, UnverifiedExternalError
from cbe.enums import ExitCode, FsmState, GateB, OperatingMode
from cbe.runtime.config import (
    CheckpointRule,
    RuntimeConfig,
    UnattendedPolicy,
)
from cbe.runtime.controller import (
    CampaignClusterSpec,
    CampaignController,
    CampaignSpec,
    ControllerContext,
    ControllerResult,
    ControllerRunSpec,
    ResearchController,
)
from cbe.runtime.evaluators import AuthExpiredError
from cbe.runtime.hitl import HumanInbox, InterruptController
from cbe.runtime.journal import ActualUsage, MemoryIntent, OperationJournal, ReservationSpec, compute_operation_id
from cbe.runtime.stages import StageOutcome
from cbe.state.budgets import OuterPolicy
from cbe.state.fsm import apply_event_dict
from cbe.state.store import RunState, RunStore, atomic_write_json


def _init_run(
    run_dir: Path,
    *,
    mode: OperatingMode = OperatingMode.INTERACTIVE_SCIENTIST,
    run_id: str = "run-001",
    lineage_id: str = "lin-001",
    benchmark_sealed: bool = False,
) -> RunStore:
    store = RunStore(run_dir)
    store.ensure_layout()
    state = RunState(
        run_id=run_id,
        lineage_id=lineage_id,
        mode=mode,
        last_seq=1,
        venue="ICLR",
        year=2025,
        topic="calibration",
    )
    payload = state.to_dict()
    if benchmark_sealed:
        payload["benchmark_sealed"] = True
    store.append_event("RUN_INITIALIZED", payload, seq=1)
    store.save_state(state)
    return store


def _make_workspace(workspace_dir: Path, *, usd_cap: float = 12.0, tokens: int = 50000) -> Path:
    lit_dir = workspace_dir / "literature"
    lit_dir.mkdir(parents=True, exist_ok=True)
    (lit_dir / "note_a.md").write_text("# Contrastive Drift\nObserved drop under shift.\n", encoding="utf-8")
    (lit_dir / "note_b.md").write_text("# Broken Dataloader\nCUDA version mismatch pip install crash.\n", encoding="utf-8")
    atomic_write_json(
        workspace_dir / "budget.json",
        {"usd_cap": usd_cap, "llm_tokens": tokens, "wall_sec_cap": 600.0},
    )
    return workspace_dir


def _full_pipeline_handlers(
    *,
    sealed_p_accept: float = 0.82,
    inbox_capture: list[str] | None = None,
    on_s2: Any = None,
) -> dict[FsmState, Any]:
    receipts = {"a": "sha-a", "b": "sha-b", "c": "sha-c", "d": "sha-d"}

    def _s3(_state: RunState, ctx: ControllerContext) -> StageOutcome:
        if inbox_capture is not None:
            inbox_capture.extend(item.input_id for item in ctx.accepted_inbox)
        return StageOutcome("LEDGER_READY", {}, usage=ActualUsage(usd=0.5, gpu_hours=0.1, tokens=100))

    def _s2_wrapped(state: RunState, ctx: ControllerContext) -> StageOutcome:
        if on_s2 is not None:
            on_s2(state, ctx)
        return StageOutcome("CLUSTER_SELECTED", {"cluster_id": "CL-001"}, usage=ActualUsage(usd=0.2, gpu_hours=0.0, tokens=40))

    def _s17(_state: RunState, ctx: ControllerContext) -> StageOutcome:
        atomic_write_json(
            ctx.run_dir / "sealed" / "normalized_report.json",
            {"calibration": {"p_accept": sealed_p_accept}},
        )
        return StageOutcome(
            "SEALED_EVAL_COMPLETED",
            {"receipt_sha256": "deadbeef" * 8},
            usage=ActualUsage(usd=1.0, gpu_hours=0.5, tokens=500),
        )

    def _s16(_state: RunState, ctx: ControllerContext) -> StageOutcome:
        atomic_write_json(
            ctx.run_dir / "sealed" / "science_freeze_manifest.json",
            {"science_freeze_sha256": "freeze123"},
        )
        return StageOutcome("FREEZE_APPROVED", {"science_freeze_sha256": "freeze123"})

    handlers: dict[FsmState, Any] = {
        FsmState.S3_GATE_1_5_PREP: _s3,
        FsmState.S4_GATE_1_5_EVAL: lambda _s, _c: StageOutcome(
            "GATE_1_5_RESULT", {"routing_decision": "pass_to_probe"}, usage=ActualUsage(usd=0.4, gpu_hours=0.0, tokens=80)
        ),
        FsmState.S5_SYNTHESIZE: lambda _s, _c: StageOutcome("PROBE_SPEC_LOCKED", {}),
        FsmState.S6_S0_FLIGHT_CHECK: lambda _s, _c: StageOutcome("FLIGHT_OK", {}),
        FsmState.S7_OBSERVE: lambda _s, _c: StageOutcome(
            "OBSERVATION_RECORDED",
            {"gate_b_state": GateB.PERSISTENT.value, "replication_passed": True},
            usage=ActualUsage(usd=0.6, gpu_hours=0.4, tokens=120),
        ),
        FsmState.S8_COMPRESS: lambda _s, _c: StageOutcome("COMPRESS_VERIFIED", {}),
        FsmState.S9_VERIFY_Y_NEW: lambda _s, _c: StageOutcome("Y_NEW_VERIFIED", {"track_a_subset_ok": True}),
        FsmState.S9_5_M2M_PREP: lambda _s, _c: StageOutcome("M2M_OPERATOR_LOCKED", {"m2m_lock_sha256": "abc123"}),
        FsmState.S10_GATE_4_5_EVAL: lambda _s, _c: StageOutcome(
            "GATE_4_5_RESULT", {"routing_decision": "pass_to_full_scale"}, usage=ActualUsage(usd=0.3, gpu_hours=0.0, tokens=90)
        ),
        FsmState.S12_CONTRACT_LOCK: lambda _s, _c: StageOutcome("CONTRACT_LOCKED", {"research_contract_sha256": "lock123"}),
        FsmState.S13_ARIS_SCALE: lambda _s, _c: StageOutcome(
            "SCALE_BOUND", {}, usage=ActualUsage(usd=2.0, gpu_hours=1.5, tokens=1000)
        ),
        FsmState.S14_DRAFT_AND_AUDIT: lambda _s, _c: StageOutcome("AUDITS_EMITTED", {"receipt_digests": receipts}),
        FsmState.S15_GAP_ROUTER: lambda _s, _c: StageOutcome("ROUTER_TICKETS", {"route": "gap_free"}),
        FsmState.S16_SCIENCE_FREEZE: _s16,
        FsmState.S17_SEALED_EVAL: _s17,
    }
    if on_s2 is not None:
        handlers[FsmState.S2_PORTFOLIO_SELECT] = _s2_wrapped
    return handlers


def _unattended_config(*, auto_seal_rule: bool = False, auth_id: str = "pi-standing-1") -> RuntimeConfig:
    h4_rule = (
        CheckpointRule("approve_sealed_evaluate", dwell_seconds=0, require_explicit_sealed_authorization=True)
        if auto_seal_rule
        else CheckpointRule("hold_park", dwell_seconds=0, require_explicit_sealed_authorization=True)
    )
    return RuntimeConfig(
        unattended=UnattendedPolicy(
            enabled=True,
            authorization_id=auth_id,
            checkpoint_timeout_seconds=0,
            h1=CheckpointRule("proceed", dwell_seconds=0),
            h2=CheckpointRule("scale_up", dwell_seconds=0),
            h3=CheckpointRule("archive", dwell_seconds=0),
            h4=h4_rule,
        )
    )


def _read_events(run_dir: Path) -> list[dict[str, Any]]:
    lines = (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _make_campaign_candidates(count: int, *, overlap_claim: bool = False) -> tuple[CampaignClusterSpec, ...]:
    items: list[CampaignClusterSpec] = []
    for idx in range(1, count + 1):
        claim_id = "C-SHARED" if overlap_claim else f"C-{idx}"
        items.append(
            CampaignClusterSpec(
                cluster_id=f"CL-{idx:03d}",
                lineage_id=f"lin-{idx:03d}",
                assumption_hash=f"hash-{idx:03d}",
                primary_claim_ids=(claim_id,),
                topic="calibration",
                venue="ICLR",
                year=2025,
            )
        )
    return tuple(items)


def test_unattended_full_loop_h4_hold_park_then_auto_seal(tmp_path: Path) -> None:
    ws_dir = _make_workspace(tmp_path / "ws")
    run_dir = tmp_path / "run_hold"
    store = _init_run(run_dir, mode=OperatingMode.INTERACTIVE_SCIENTIST)
    handlers = _full_pipeline_handlers(sealed_p_accept=0.84)

    hold_result = ResearchController(
        ControllerRunSpec(
            run_dir=run_dir,
            runtime_config=_unattended_config(auto_seal_rule=False),
            outer_policy=OuterPolicy(),
            stage_handlers=handlers,
            workspace_dir=ws_dir,
            auto_seal=False,
            no_dwell=True,
            target_p_accept=0.75,
        )
    ).run()

    assert hold_result.exit_code == int(ExitCode.AWAITING_HUMAN)
    assert hold_result.reason == "AWAITING_HUMAN"
    assert hold_result.final_state is FsmState.WAIT_HUMAN
    parked_state = store.load_state()
    assert parked_state.pending_checkpoint == "H4"

    events = _read_events(run_dir)
    overrides = [ev for ev in events if ev["event_type"] == "HUMAN_OVERRIDE"]
    assert len(overrides) == 2
    assert {ev["payload"]["checkpoint"] for ev in overrides} == {"H1", "H2"}
    assert all(ev["payload"]["signed_by"] == "policy:pi-standing-1" for ev in overrides)
    assert all(ev["payload"].get("kind") != "RESUME_FROM_WAIT" for ev in events)

    atomic_write_json(
        run_dir / "sealed" / "science_freeze_manifest.json",
        {"science_freeze_sha256": "freeze123"},
    )
    final_result = ResearchController(
        ControllerRunSpec(
            run_dir=run_dir,
            runtime_config=_unattended_config(auto_seal_rule=True),
            outer_policy=OuterPolicy(),
            stage_handlers=handlers,
            workspace_dir=ws_dir,
            auto_seal=True,
            no_dwell=True,
            target_p_accept=0.75,
        )
    ).run()

    assert final_result.exit_code == int(ExitCode.OK)
    assert final_result.reason == "COMPLETED_SEALED"
    assert final_result.final_state is FsmState.T_COMPLETED_SEALED
    assert final_result.p_accept == pytest.approx(0.84)
    assert final_result.target_met is True
    assert final_result.receipt_path is not None and final_result.receipt_path.is_file()

    final_state = store.load_state()
    with OperationJournal(run_dir) as journal:
        row = journal.connection.execute(
            "SELECT SUM(usd_settled), SUM(gpu_hours_settled), SUM(tokens_settled) "
            "FROM budget_reservations WHERE status = 'SETTLED'"
        ).fetchone()
    assert final_state.budget_usd_spent == pytest.approx(float(row[0]))
    assert final_state.budget_gpu_hours_spent == pytest.approx(float(row[1]))
    assert final_state.budget_tokens_spent == int(row[2])


def test_pause_inject_and_resume_delivers_inbox_input(tmp_path: Path) -> None:
    ws_dir = _make_workspace(tmp_path / "ws")
    run_dir = tmp_path / "run_pause"
    store = _init_run(run_dir, mode=OperatingMode.INTERACTIVE_SCIENTIST)
    captured: list[str] = []

    def _pause_during_s2(_state: RunState, ctx: ControllerContext) -> None:
        InterruptController.request_pause_file(ctx.run_dir, reason="operator_check")

    paused = ResearchController(
        ControllerRunSpec(
            run_dir=run_dir,
            runtime_config=_unattended_config(auto_seal_rule=True),
            outer_policy=OuterPolicy(),
            stage_handlers=_full_pipeline_handlers(on_s2=_pause_during_s2),
            workspace_dir=ws_dir,
            auto_seal=True,
            no_dwell=True,
        )
    ).run()

    assert paused.exit_code == int(ExitCode.BUDGET_OR_INFRA_PAUSED)
    assert paused.reason == "USER_PAUSED"
    assert paused.final_state is FsmState.S3_GATE_1_5_PREP
    assert (run_dir / "runtime" / "parked.json").is_file()
    assert store.load_state().fsm_state is FsmState.S3_GATE_1_5_PREP

    HumanInbox.enqueue_human_input(
        run_dir,
        {
            "input_id": "prior-001",
            "kind": "domain_prior",
            "payload": {"paper_ids": ["P1"], "observation_O": "Calibration shift in early layers"},
        },
        state=store.load_state(),
    )

    atomic_write_json(
        run_dir / "sealed" / "science_freeze_manifest.json",
        {"science_freeze_sha256": "freeze123"},
    )
    still_paused = ResearchController(
        ControllerRunSpec(
            run_dir=run_dir,
            runtime_config=_unattended_config(auto_seal_rule=True),
            outer_policy=OuterPolicy(),
            stage_handlers=_full_pipeline_handlers(inbox_capture=captured),
            workspace_dir=ws_dir,
            auto_seal=True,
            no_dwell=True,
        )
    ).run()
    assert still_paused.exit_code == int(ExitCode.BUDGET_OR_INFRA_PAUSED)
    assert still_paused.reason == "USER_PAUSED"
    assert still_paused.ticks_executed == 0
    assert still_paused.final_state is FsmState.S3_GATE_1_5_PREP
    assert (run_dir / "runtime" / "pause.request").is_file()
    assert (run_dir / "runtime" / "parked.json").is_file()

    resumed = ResearchController(
        ControllerRunSpec(
            run_dir=run_dir,
            runtime_config=_unattended_config(auto_seal_rule=True),
            outer_policy=OuterPolicy(),
            stage_handlers=_full_pipeline_handlers(inbox_capture=captured),
            workspace_dir=ws_dir,
            auto_seal=True,
            no_dwell=True,
            continue_run=True,
        )
    ).run()

    assert resumed.exit_code == int(ExitCode.OK)
    assert resumed.final_state is FsmState.T_COMPLETED_SEALED
    assert "prior-001" in captured
    assert (run_dir / "inbox" / "accepted" / "prior-001.json").is_file()
    assert (run_dir / "inbox" / "receipts" / "prior-001.json").is_file()
    assert not (run_dir / "runtime" / "pause.request").exists()
    assert not (run_dir / "runtime" / "parked.json").exists()


def test_workspace_delivery_benchmark_sealed_and_isolation(tmp_path: Path) -> None:
    ws_dir = _make_workspace(tmp_path / "ws", usd_cap=7.5, tokens=12345)
    run_dir = tmp_path / "run_ws"
    _init_run(run_dir, mode=OperatingMode.BOUNDED_AUTONOMOUS, benchmark_sealed=True)

    def _s3_deliver(_state: RunState, _ctx: ControllerContext) -> StageOutcome:
        return StageOutcome(
            "LEDGER_READY",
            {},
            usage=ActualUsage(usd=0.25, gpu_hours=0.0, tokens=200),
            artifacts={"workspace_delivered": "true", "promoted": "true"},
        )

    result = ResearchController(
        ControllerRunSpec(
            run_dir=run_dir,
            runtime_config=RuntimeConfig(),
            outer_policy=OuterPolicy(),
            stage_handlers={FsmState.S3_GATE_1_5_PREP: _s3_deliver},
            workspace_dir=ws_dir,
            deliverable="workspace",
            workspace_profile="workspace-discovery",
            benchmark_sealed=True,
        )
    ).run()

    assert result.exit_code == int(ExitCode.OK)
    assert result.reason == "WORKSPACE_DELIVERED"
    assert result.final_state is FsmState.S4_GATE_1_5_EVAL
    assert result.receipt_path is not None and result.receipt_path.name == "workspace_delivery_receipt.json"
    receipt = json.loads(result.receipt_path.read_text(encoding="utf-8"))
    assert receipt["sealed_eval_completed"] is False
    assert receipt["terminal_state"] == "WORKSPACE_DELIVERED"
    assert receipt["promoted"] is True
    assert receipt["budget_summary"]["effective_caps_probe"]["usd"] == pytest.approx(7.5)
    assert receipt["budget_summary"]["effective_caps_probe"]["tokens"] == 12345

    extracted = json.loads((run_dir / "workspace" / "extract_candidates.json").read_text(encoding="utf-8"))
    assert len(extracted["candidates"]) == 1
    assert extracted["candidates"][0]["title"] == "Contrastive Drift"

    inbox_file = run_dir / "inbox" / "incoming" / "bad.json"
    inbox_file.parent.mkdir(parents=True, exist_ok=True)
    inbox_file.write_text("{}", encoding="utf-8")
    with pytest.raises(IsolationViolationError):
        ResearchController(
            ControllerRunSpec(
                run_dir=run_dir,
                runtime_config=RuntimeConfig(),
                outer_policy=OuterPolicy(),
                workspace_dir=ws_dir,
                benchmark_sealed=True,
            )
        ).run()


def test_unwired_stage_and_auth_expired_and_prepared_replay(tmp_path: Path) -> None:
    ws_dir = _make_workspace(tmp_path / "ws")
    unwired_dir = tmp_path / "run_unwired"
    _init_run(unwired_dir, mode=OperatingMode.BOUNDED_AUTONOMOUS)
    with pytest.raises(UnverifiedExternalError):
        ResearchController(
            ControllerRunSpec(
                run_dir=unwired_dir,
                runtime_config=RuntimeConfig(),
                outer_policy=OuterPolicy(),
                workspace_dir=ws_dir,
            )
        ).run()

    auth_dir = tmp_path / "run_auth"
    _init_run(auth_dir, mode=OperatingMode.BOUNDED_AUTONOMOUS)

    def _auth_fail(_state: RunState, _ctx: ControllerContext) -> StageOutcome:
        raise AuthExpiredError("HTTP 401 token expired")

    auth_res = ResearchController(
        ControllerRunSpec(
            run_dir=auth_dir,
            runtime_config=RuntimeConfig(),
            outer_policy=OuterPolicy(),
            stage_handlers={FsmState.S0_INIT: _auth_fail},
        )
    ).run()
    assert auth_res.exit_code == int(ExitCode.BUDGET_OR_INFRA_PAUSED)
    assert auth_res.reason == "AUTH_EXPIRED"
    with OperationJournal(auth_dir) as journal:
        row = journal.connection.execute("SELECT status FROM budget_reservations").fetchone()
    assert row[0] == "RELEASED"

    replay_dir = tmp_path / "run_replay"
    replay_store = _init_run(replay_dir, mode=OperatingMode.BOUNDED_AUTONOMOUS, run_id="run-rep")
    state = replay_store.load_state()
    op_id = compute_operation_id(
        {"run_id": state.run_id, "seq": state.last_seq, "state": state.fsm_state.value, "cluster_id": "", "deliverable": "paper"}
    )
    with OperationJournal(replay_dir) as journal:
        journal.record_intent(op_id, "S0_INIT", "stage_tick", 1)
        journal.mark_prepared(op_id, state.last_seq, {"kind": "COMPAT_VERIFIED", "payload": {"operation_id": op_id, "delta_usd": 0.0}})
    calls = {"s0": 0}

    def _should_not_run(_state: RunState, _ctx: ControllerContext) -> StageOutcome:
        calls["s0"] += 1
        return StageOutcome("COMPAT_VERIFIED", {})

    replay_res = ResearchController(
        ControllerRunSpec(
            run_dir=replay_dir,
            runtime_config=RuntimeConfig(),
            outer_policy=OuterPolicy(),
            stage_handlers={FsmState.S0_INIT: _should_not_run},
            max_ticks=1,
        )
    ).run()
    assert replay_res.reason == "MAX_TICKS_REACHED"
    assert calls["s0"] == 0
    assert replay_store.load_state().fsm_state is FsmState.S1_EXTRACT


def test_campaign_controller_stop_rules_disjointness_and_sidak(tmp_path: Path) -> None:
    cands = _make_campaign_candidates(3)

    # Default max_sealed_lineages=1 stops after first sealed lineage.
    default_dir = tmp_path / "camp_default"
    seen_default: list[str] = []

    def _run_default(lineage_dir: Path, cand: CampaignClusterSpec) -> ControllerResult:
        seen_default.append(cand.lineage_id)
        atomic_write_json(lineage_dir / "run_state.json", {"budget_usd_spent": 10.0, "budget_gpu_hours_spent": 1.0})
        return ControllerResult(0, "COMPLETED_SEALED", FsmState.T_COMPLETED_SEALED, 5, p_accept=0.52)

    default_out = CampaignController(CampaignSpec(campaign_dir=default_dir, candidates=cands)).run(_run_default)
    assert seen_default == ["lin-001"]
    assert default_out.termination_reason == "MAX_SEALED_LINEAGES_REACHED"
    assert default_out.sidak_reference_threshold is None

    # max_sealed_lineages=2 reaches TARGET_MET on lineage #2 and computes Sidak threshold.
    target_dir = tmp_path / "camp_target"
    scores = {"lin-001": 0.55, "lin-002": 0.82, "lin-003": 0.99}
    seen_target: list[str] = []

    def _run_target(lineage_dir: Path, cand: CampaignClusterSpec) -> ControllerResult:
        seen_target.append(cand.lineage_id)
        atomic_write_json(lineage_dir / "run_state.json", {"budget_usd_spent": 15.0, "budget_gpu_hours_spent": 2.0})
        return ControllerResult(0, "COMPLETED_SEALED", FsmState.T_COMPLETED_SEALED, 6, p_accept=scores[cand.lineage_id])

    target_out = CampaignController(
        CampaignSpec(campaign_dir=target_dir, candidates=cands, target_p_accept=0.75, max_sealed_lineages=2)
    ).run(_run_target)
    assert seen_target == ["lin-001", "lin-002"]
    assert target_out.termination_reason == "TARGET_MET"
    expected_sidak = 1.0 - (1.0 - 0.75) ** (1.0 / 2.0)
    assert target_out.sidak_reference_threshold == pytest.approx(expected_sidak)
    disclosure = json.loads(target_out.disclosure_path.read_text(encoding="utf-8"))
    assert len(disclosure["lineages"]) == 2
    assert math.isclose(disclosure["sidak_reference_threshold"], expected_sidak)

    # Reordering existing manifest is forbidden.
    with pytest.raises(ContractError):
        CampaignController(
            CampaignSpec(campaign_dir=target_dir, candidates=(cands[1], cands[0], cands[2]), max_sealed_lineages=2)
        ).run(_run_target)

    # H4_PARKED switches to next independent lineage; RECONCILE halts immediately.
    switch_dir = tmp_path / "camp_switch"

    def _run_switch(_lineage_dir: Path, cand: CampaignClusterSpec) -> ControllerResult:
        if cand.lineage_id == "lin-001":
            return ControllerResult(10, "AWAITING_HUMAN", FsmState.WAIT_HUMAN, 4)
        return ControllerResult(6, "RECONCILE_REQUIRED", FsmState.RECONCILE, 3)

    switch_out = CampaignController(
        CampaignSpec(campaign_dir=switch_dir, candidates=cands, max_sealed_lineages=2, switch_on_h4_park=True)
    ).run(_run_switch)
    assert switch_out.exit_code == 6
    assert switch_out.termination_reason == "RECONCILE_REQUIRED"
    assert [row["status"] for row in switch_out.lineages] == ["H4_PARKED", "RECONCILE_REQUIRED"]

    # Validation checks: overlap, extended cap, benchmark_sealed block.
    with pytest.raises(ContractError):
        CampaignController(
            CampaignSpec(campaign_dir=tmp_path / "camp_dup", candidates=_make_campaign_candidates(2, overlap_claim=True))
        ).run(_run_default)
    with pytest.raises(ContractError):
        CampaignController(
            CampaignSpec(campaign_dir=tmp_path / "camp_ext", candidates=cands, max_sealed_lineages=4)
        ).run(_run_default)
    with pytest.raises(IsolationViolationError):
        CampaignController(
            CampaignSpec(campaign_dir=tmp_path / "camp_sealed", candidates=cands, benchmark_sealed=True)
        ).run(_run_default)


def test_controller_auth_resume_seal_and_control_safety(tmp_path: Path) -> None:
    # CRITICAL #1: Resume after AUTH_EXPIRED does not collide on reservation_id.
    auth_dir = tmp_path / "run_auth_resume"
    _init_run(auth_dir, mode=OperatingMode.BOUNDED_AUTONOMOUS)
    attempts = {"count": 0}

    def _s0_flaky(_s: RunState, _c: ControllerContext) -> StageOutcome:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise AuthExpiredError("token expired")
        return StageOutcome("COMPAT_VERIFIED", {})

    r1 = ResearchController(
        ControllerRunSpec(auth_dir, RuntimeConfig(), OuterPolicy(), stage_handlers={FsmState.S0_INIT: _s0_flaky})
    ).run()
    assert r1.reason == "AUTH_EXPIRED"
    r2 = ResearchController(
        ControllerRunSpec(auth_dir, RuntimeConfig(), OuterPolicy(), stage_handlers={FsmState.S0_INIT: _s0_flaky}, max_ticks=1)
    ).run()
    assert r2.reason == "MAX_TICKS_REACHED"
    assert attempts["count"] == 2
    with OperationJournal(auth_dir) as journal:
        statuses = [row[0] for row in journal.connection.execute("SELECT status FROM budget_reservations ORDER BY rowid").fetchall()]
    assert statuses == ["RELEASED", "SETTLED"]

    # CRITICAL #2: benchmark_sealed rejects target_p_accept and ignores empty inbox subdirs.
    sealed_dir = tmp_path / "run_sealed_empty"
    _init_run(sealed_dir, mode=OperatingMode.BOUNDED_AUTONOMOUS)
    (sealed_dir / "inbox" / "incoming").mkdir(parents=True)
    with pytest.raises(IsolationViolationError, match="target_p_accept"):
        ResearchController(
            ControllerRunSpec(sealed_dir, RuntimeConfig(), OuterPolicy(), benchmark_sealed=True, target_p_accept=0.8)
        ).run()
    ok_empty = ResearchController(
        ControllerRunSpec(
            sealed_dir, RuntimeConfig(), OuterPolicy(),
            stage_handlers={FsmState.S0_INIT: lambda _s, _c: StageOutcome("COMPAT_VERIFIED", {})},
            benchmark_sealed=True, max_ticks=1,
        )
    ).run()
    assert ok_empty.reason == "MAX_TICKS_REACHED"

    # CRITICAL #3: S17 abort only pauses; WAIT_WORKER ignores non-pause; WAIT_HUMAN H4 ignores illegal verb.
    s17_dir = tmp_path / "run_s17_ctrl"
    s17_store = _init_run(s17_dir, mode=OperatingMode.INTERACTIVE_SCIENTIST)
    s17_store.save_state(RunState("r-s17", "l-s17", OperatingMode.INTERACTIVE_SCIENTIST, FsmState.S17_SEALED_EVAL, last_seq=1))
    HumanInbox.enqueue_human_input(
        s17_dir, {"input_id": "ctl-abort-s17", "kind": "control_command", "payload": {"action": "abort"}},
        state=s17_store.load_state(),
    )
    s17_res = ResearchController(ControllerRunSpec(s17_dir, RuntimeConfig(), OuterPolicy())).run()
    assert s17_res.reason == "USER_PAUSED"
    assert s17_store.load_state().fsm_state is FsmState.S17_SEALED_EVAL

    ww_dir = tmp_path / "run_ww_ctrl"
    ww_store = _init_run(ww_dir, mode=OperatingMode.INTERACTIVE_SCIENTIST)
    ww_store.save_state(RunState("r-ww", "l-ww", OperatingMode.INTERACTIVE_SCIENTIST, FsmState.WAIT_WORKER, return_state=FsmState.S7_OBSERVE, last_seq=1))
    HumanInbox.enqueue_human_input(
        ww_dir, {"input_id": "ctl-abort-ww", "kind": "control_command", "payload": {"action": "abort"}},
        state=ww_store.load_state(),
    )
    ww_res = ResearchController(ControllerRunSpec(ww_dir, RuntimeConfig(), OuterPolicy())).run()
    assert ww_res.reason == "AWAITING_WORKER"
    assert ww_store.load_state().fsm_state is FsmState.WAIT_WORKER

    h4_dir = tmp_path / "run_h4_ctrl"
    h4_store = _init_run(h4_dir, mode=OperatingMode.INTERACTIVE_SCIENTIST)
    h4_store.save_state(
        RunState("r-h4", "l-h4", OperatingMode.INTERACTIVE_SCIENTIST, FsmState.WAIT_HUMAN, return_state=FsmState.S16_SCIENCE_FREEZE, pending_checkpoint="H4", last_seq=1)
    )
    HumanInbox.enqueue_human_input(
        h4_dir, {"input_id": "ctl-sw-h4", "kind": "control_command", "payload": {"action": "switch_cluster"}},
        state=h4_store.load_state(),
    )
    h4_res = ResearchController(ControllerRunSpec(h4_dir, _unattended_config(auto_seal_rule=True), OuterPolicy(), auto_seal=True, no_dwell=True)).run()
    assert h4_res.reason == "AWAITING_HUMAN"  # Also proves MAJOR #12: missing science_freeze_manifest.json parks!
    assert h4_store.load_state().fsm_state is FsmState.WAIT_HUMAN


def test_controller_wal_order_optimistic_seq_and_workspace_replay(tmp_path: Path) -> None:
    # CRITICAL #4 + MAJOR #13: memory_intents persisted BEFORE commit; PREPARED scanned across seq & replays workspace receipt.
    ws_dir = _make_workspace(tmp_path / "ws_replay")
    run_dir = tmp_path / "run_wal_order"
    store = _init_run(run_dir, mode=OperatingMode.BOUNDED_AUTONOMOUS)
    state = RunState("run-001", "lin-001", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S3_GATE_1_5_PREP, last_seq=2, active_cluster_id="CL-001", clusters={"CL-001": {}})
    store.save_state(state)
    op_id = compute_operation_id({"op": "prepared-s3-old-seq"})
    with OperationJournal(run_dir) as journal:
        journal.record_intent(op_id, "S3_GATE_1_5_PREP", "stage_tick", 1)
        journal.enqueue_memory_intent(
            MemoryIntent(
                "mi-1", "CL-001", "env_abort",
                {"record_id": "ecl-wal", "kind": "repo_defect", "h0_class": "env", "normalized_signature": "wal sig",
                 "source_papers": ["P1"], "high_tier_papers": ["P1"], "artifact_sha256": "a" * 64},
            )
        )
        journal.mark_prepared(
            op_id, 2,
            {"kind": "LEDGER_READY", "payload": {"operation_id": op_id, "delta_usd": 0.0},
             "artifacts": {"workspace_delivered": "true", "promoted": "true"}},
        )
    res = ResearchController(
        ControllerRunSpec(run_dir, RuntimeConfig(), OuterPolicy(), workspace_dir=ws_dir, deliverable="workspace")
    ).run()
    assert res.reason == "WORKSPACE_DELIVERED"
    assert res.receipt_path is not None and res.receipt_path.is_file()
    with OperationJournal(run_dir) as journal:
        assert journal.pending_memory_intents() == []

    # Optimistic seq mismatch raises ReconcileRequiredError without poisoning events.jsonl.
    stale_dir = tmp_path / "run_stale_seq"
    stale_store = _init_run(stale_dir, mode=OperatingMode.BOUNDED_AUTONOMOUS, run_id="run-stale")
    stale_op = compute_operation_id({"op": "stale"})
    with OperationJournal(stale_dir) as journal:
        journal.record_intent(stale_op, "S0_INIT", "stage_tick", 1)
        journal.mark_prepared(stale_op, 0, {"kind": "COMPAT_VERIFIED", "payload": {"operation_id": stale_op, "delta_usd": 0.0}})
    with pytest.raises(ReconcileRequiredError, match="Optimistic seq mismatch"):
        ResearchController(ControllerRunSpec(stale_dir, RuntimeConfig(), OuterPolicy())).run()
    assert len(_read_events(stale_dir)) == 1
    assert stale_store.load_state().fsm_state is FsmState.S0_INIT


def test_controller_reopen_h3_hold_s2_monotonic_and_reservation_estimates(tmp_path: Path) -> None:
    # MAJOR #6/#7: reopen_gate_4_5 in S15 emits ROUTER_TICKETS; in S13 parks at H3 and ignores unattended auto-archive.
    s13_dir = tmp_path / "run_s13_reopen"
    s13_store = _init_run(s13_dir, mode=OperatingMode.INTERACTIVE_SCIENTIST)
    s13_store.save_state(
        RunState("r-s13", "l-s13", OperatingMode.INTERACTIVE_SCIENTIST, FsmState.S13_ARIS_SCALE, last_seq=1, active_cluster_id="CL-001", clusters={"CL-001": {}})
    )
    HumanInbox.enqueue_human_input(
        s13_dir, {"input_id": "sc-1", "kind": "scope_change_request", "payload": {"claim_id": "C1", "rationale_code": "SCOPE_SHIFT"}},
        state=s13_store.load_state(),
    )
    res_s13 = ResearchController(
        ControllerRunSpec(s13_dir, _unattended_config(auto_seal_rule=True), OuterPolicy(), no_dwell=True)
    ).run()
    assert res_s13.exit_code == int(ExitCode.AWAITING_HUMAN)
    assert s13_store.load_state().pending_checkpoint == "H3"
    assert (s13_dir / "runtime" / "scope_change_pending.json").is_file()

    # MINOR #18: _default_s2_select assigns monotonically unique cluster IDs across rounds.
    s2_dir = tmp_path / "run_s2_mono"
    s2_store = _init_run(s2_dir, mode=OperatingMode.BOUNDED_AUTONOMOUS)
    s2_store.save_state(RunState("r-s2", "l-s2", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S2_PORTFOLIO_SELECT, last_seq=1, clusters={"CL-001": {}}))
    atomic_write_json(s2_dir / "workspace" / "extract_candidates.json", {"candidates": [{"paper_id": "ws:new1", "title": "New", "summary": "s"}]})
    s2_res = ResearchController(ControllerRunSpec(s2_dir, RuntimeConfig(), OuterPolicy(), max_ticks=1)).run()
    assert s2_res.reason == "MAX_TICKS_REACHED"
    assert s2_store.load_state().active_cluster_id == "CL-002"

    # MINOR #19: stage_reservation_estimates blocks dispatch when cap exceeded.
    ws_tiny = _make_workspace(tmp_path / "ws_tiny", usd_cap=1.0, tokens=100)
    res_dir = tmp_path / "run_res_cap"
    _init_run(res_dir, mode=OperatingMode.BOUNDED_AUTONOMOUS)
    with pytest.raises(ContractError, match="Insufficient usd budget"):
        ResearchController(
            ControllerRunSpec(
                res_dir, RuntimeConfig(), OuterPolicy(), workspace_dir=ws_tiny,
                stage_reservation_estimates={FsmState.S0_INIT: ReservationSpec("tpl", "op", "S0_INIT", usd=5.0)},
            )
        ).run()


def test_campaign_controller_validation_resume_and_error_disclosure(tmp_path: Path) -> None:
    cands = _make_campaign_candidates(3)

    # Validation defects (MAJOR #8).
    with pytest.raises(ContractError, match="max_lineages_started"):
        CampaignController(CampaignSpec(tmp_path / "c1", cands, max_sealed_lineages=2, max_lineages_started=1)).run(lambda _d, _c: ControllerResult(0, "OK", FsmState.T_EXHAUSTED, 0))
    with pytest.raises(ContractError, match="global_budget_usd"):
        CampaignController(CampaignSpec(tmp_path / "c2", cands, global_budget_usd=float("nan"))).run(lambda _d, _c: ControllerResult(0, "OK", FsmState.T_EXHAUSTED, 0))
    bad_cand = CampaignClusterSpec("CL-1", "bad/id", "h1", ("C1",), "t", "ICLR", 2025)
    with pytest.raises(ContractError, match="Invalid lineage_id"):
        CampaignController(CampaignSpec(tmp_path / "c3", (bad_cand,))).run(lambda _d, _c: ControllerResult(0, "OK", FsmState.T_EXHAUSTED, 0))

    # Manifest rejects mutated scalar fields + resume skips already-recorded lineages + includes claim_status/receipt_sha256.
    camp_dir = tmp_path / "camp_resume"
    seen: list[str] = []

    def _run_resume(lineage_dir: Path, cand: CampaignClusterSpec) -> ControllerResult:
        seen.append(cand.lineage_id)
        atomic_write_json(lineage_dir / "run_state.json", {"budget_usd_spent": 12.0, "budget_gpu_hours_spent": 1.0, "sealed_eval_status": "COMPLETED"})
        receipt = lineage_dir / "sealed" / "normalized_report.json"
        atomic_write_json(receipt, {"calibration": {"p_accept": 0.6}})
        return ControllerResult(0, "COMPLETED_SEALED", FsmState.T_COMPLETED_SEALED, 5, p_accept=0.6, receipt_path=receipt)

    out1 = CampaignController(CampaignSpec(camp_dir, cands, target_p_accept=0.8, max_sealed_lineages=1)).run(_run_resume)
    assert out1.lineages[0]["claim_status"] == "COMPLETED"
    assert isinstance(out1.lineages[0]["receipt_sha256"], str) and len(out1.lineages[0]["receipt_sha256"]) == 64

    with pytest.raises(ContractError, match="target_p_accept"):
        CampaignController(CampaignSpec(camp_dir, cands, target_p_accept=0.9, max_sealed_lineages=1)).run(_run_resume)

    out2 = CampaignController(CampaignSpec(camp_dir, cands, target_p_accept=0.8, max_sealed_lineages=1)).run(_run_resume)
    assert seen == ["lin-001"]
    assert out2.termination_reason == "MAX_SEALED_LINEAGES_REACHED"

    # ReconcileRequiredError / IsolationViolationError persist ledger + disclosure before halting with exit 6/7.
    for exc, expected_code, expected_claim in (
        (ReconcileRequiredError("boom-rec"), 6, "RECONCILE"),
        (IsolationViolationError("boom-iso"), 7, "ISOLATION_VIOLATION"),
    ):
        err_dir = tmp_path / f"camp_err_{expected_code}"

        def _boom(_d: Path, _c: CampaignClusterSpec, _e: Exception = exc) -> ControllerResult:
            raise _e

        out_err = CampaignController(CampaignSpec(err_dir, cands)).run(_boom)
        assert out_err.exit_code == expected_code
        assert out_err.lineages[0]["claim_status"] == expected_claim
        assert out_err.disclosure_path.is_file()
        assert (err_dir / "campaign_ledger.jsonl").is_file()


def test_s9_5_builtin_unseals_vault_and_writes_operator_lock(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_s95_vault"
    store = _init_run(run_dir, mode=OperatingMode.INTERACTIVE_SCIENTIST, run_id="r-s95")
    state = RunState(
        "r-s95", "l-s95", OperatingMode.INTERACTIVE_SCIENTIST,
        FsmState.S9_5_M2M_PREP, last_seq=1, active_cluster_id="CL-001",
        clusters={"CL-001": {"cluster_id": "CL-001", "test_expansion_forks_used": 0, "contract_revision": 1}},
    )
    store.save_state(state)
    vault_path = run_dir / "runtime" / "vault" / "deferred_method_vault.jsonl"
    vault_path.parent.mkdir(parents=True, exist_ok=True)
    vault_path.write_text(
        json.dumps({
            "input_id": "op-1",
            "kind": "operator_proposal",
            "effective_stage": "S3_GATE_1_5_PREP",
            "payload": {
                "operator_token": "GATED_NORM_OP",
                "placebo_token": "SHUFFLED_NORM_PLACEBO",
                "structural_change_summary": "Variance-gated rescaling",
            },
        }) + "\n",
        encoding="utf-8",
    )
    res = ResearchController(
        ControllerRunSpec(run_dir, RuntimeConfig(), OuterPolicy(), max_ticks=1)
    ).run()
    assert res.exit_code == int(ExitCode.OK)
    assert res.reason == "MAX_TICKS_REACHED"
    next_state = store.load_state()
    assert next_state.fsm_state is FsmState.S10_GATE_4_5_EVAL
    lock_path = run_dir / "clusters" / "CL-001" / "m2m_operator_lock.json"
    assert lock_path.is_file()
    lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
    assert lock_doc["operator_token"] == "GATED_NORM_OP"
    assert lock_doc["placebo_token"] == "SHUFFLED_NORM_PLACEBO"
    assert next_state.clusters["CL-001"]["operator_lock_sha256"] == lock_doc["lock_sha256"]
    assert next_state.clusters["CL-001"]["method_unlocked"] is True


def test_workspace_full_fails_closed_before_unlock_and_s13(tmp_path: Path) -> None:
    ws_dir = _make_workspace(tmp_path / "ws_full")
    run_dir = tmp_path / "run_ws_full"
    _init_run(run_dir, mode=OperatingMode.BOUNDED_AUTONOMOUS, run_id="r-wsfull")

    def _s3_premature_full(_state: RunState, _ctx: ControllerContext) -> StageOutcome:
        return StageOutcome(
            "LEDGER_READY", {},
            artifacts={"workspace_delivered": "true", "promoted": "true"},
        )

    with pytest.raises(ContractError, match="workspace-full delivery requires post-S9_5 unlock and S13 completion"):
        ResearchController(
            ControllerRunSpec(
                run_dir=run_dir,
                runtime_config=RuntimeConfig(),
                outer_policy=OuterPolicy(),
                stage_handlers={FsmState.S3_GATE_1_5_PREP: _s3_premature_full},
                workspace_dir=ws_dir,
                deliverable="workspace",
                workspace_profile="workspace-full",
            )
        ).run()
    assert not (run_dir / "workspace_delivery_receipt.json").exists()


def test_controller_catches_subagent_pending_exports_tasks_and_releases_budget(tmp_path: Path) -> None:
    from p_accept.evaluators.subagent import SubagentTasksPending

    run_dir = tmp_path / "run_ctrl_sub"
    store = _init_run(run_dir, mode=OperatingMode.BOUNDED_AUTONOMOUS, run_id="r-ctrl-sub")
    store.save_state(
        RunState(
            "r-ctrl-sub", "l-ctrl-sub", OperatingMode.BOUNDED_AUTONOMOUS,
            FsmState.S4_GATE_1_5_EVAL, last_seq=1, active_cluster_id="CL-001",
            clusters={"CL-001": {"cluster_id": "CL-001"}},
        )
    )

    def _raise_wave(_state: RunState, _ctx: ControllerContext) -> StageOutcome:
        raise SubagentTasksPending(
            stage="proposal_stage_a",
            tasks=[{
                "cache_key": "ck-1",
                "stage": "proposal_stage_a",
                "result_field": "parsed",
                "system_prompt": "sys",
                "user_prompt": "usr",
            }],
        )

    res = ResearchController(
        ControllerRunSpec(
            run_dir, RuntimeConfig(), OuterPolicy(),
            stage_handlers={FsmState.S4_GATE_1_5_EVAL: _raise_wave},
            evaluator_model="subagent",
        )
    ).run()
    assert res.exit_code == int(ExitCode.AWAITING_WORKER)
    assert res.reason == "AWAITING_WORKER"
    tasks_path = run_dir / "caches" / "domain1_proposal_check" / "tasks.json"
    assert tasks_path.is_file()
    ex = json.loads((run_dir / "runtime" / "exit_status.json").read_text(encoding="utf-8"))
    assert ex["exit_code"] == 3 and ex["event_seq"] == 1
    assert ex["details"]["tasks_path"] == str(tasks_path)
    with OperationJournal(run_dir) as journal:
        row = journal.connection.execute("SELECT status FROM budget_reservations").fetchone()
    assert row[0] == "RELEASED"
