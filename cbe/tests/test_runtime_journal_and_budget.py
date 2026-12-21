"""Tests for RunnerLease, OperationJournal WAL recovery, BudgetLedger, and watchdog."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from cbe.contracts import ContractError
from cbe.enums import FsmState, OperatingMode
from cbe.runtime.journal import (
    ActualUsage,
    BudgetLedger,
    InboxDecision,
    MemoryIntent,
    OperationJournal,
    ReservationSpec,
    RunnerLease,
    ThreeClockWatchdog,
    compute_operation_id,
    inspect_active_runner_lease,
)
from cbe.state.budgets import OuterPolicy
from cbe.state.fsm import apply_event_dict
from cbe.state.store import RunState, RunStore, atomic_write_json


def _open_fd_count() -> int:
    return len(os.listdir("/dev/fd"))


def _init_run_store(run_dir: Path, run_id: str = "run-wal") -> RunStore:
    store = RunStore(run_dir)
    store.ensure_layout()
    init_state = RunState(run_id, "lin-1", OperatingMode.INTERACTIVE_SCIENTIST, FsmState.S0_INIT, last_seq=1)
    store.append_event("RUN_INITIALIZED", init_state.to_dict(), seq=1)
    return store


def test_runner_lease_blocks_competing_owner_and_increments_generation(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_lease"
    assert inspect_active_runner_lease(run_dir) is None

    with RunnerLease(run_dir, "r1", ttl_seconds=30.0) as lease1:
        assert lease1.generation == 1
        assert lease1.lease_id
        lease1.heartbeat(active_operation_id="op-alpha")
        lease1.assert_owner()

        inspected = inspect_active_runner_lease(run_dir)
        assert inspected is not None
        assert inspected["lease_id"] == lease1.lease_id
        assert inspected["active_operation_id"] == "op-alpha"
        assert inspected["state"] == "RUNNING"

        with pytest.raises(ContractError, match=lease1.lease_id):
            RunnerLease(run_dir, "r1").acquire()

    assert inspect_active_runner_lease(run_dir) is None
    released_meta = json.loads((run_dir / "runner.lease.json").read_text(encoding="utf-8"))
    assert released_meta["state"] == "RELEASED"

    with RunnerLease(run_dir, "r1") as lease2:
        assert lease2.generation == 2
        assert lease2.lease_id != lease1.lease_id


def test_runner_lease_stale_heartbeat_never_steals_active_flock_and_releases_fds(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_stale"
    before_fds = _open_fd_count()

    with RunnerLease(run_dir, "r-stale", ttl_seconds=5.0) as active_lease:
        stale_meta = json.loads(active_lease.lease_path.read_text(encoding="utf-8"))
        stale_meta["heartbeat_utc"] = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
        atomic_write_json(active_lease.lease_path, stale_meta)

        with pytest.raises(ContractError, match=str(os.getpid())):
            RunnerLease(run_dir, "r-stale").acquire()

        assert inspect_active_runner_lease(run_dir) is not None

    assert _open_fd_count() == before_fds


def test_operation_journal_wal_first_recovery_marks_committed_without_duplicates(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_crash"
    store = _init_run_store(run_dir)
    policy = OuterPolicy()
    op_direct = compute_operation_id({"stage": "S1", "kind": "extract", "n": 1})
    op_nested = compute_operation_id({"stage": "S1", "kind": "extract", "n": 2})
    op_uncommitted = compute_operation_id({"stage": "S1", "kind": "extract", "n": 3})

    with OperationJournal(run_dir) as journal:
        journal.record_intent(op_direct, "S1", "extract", lease_generation=1)
        journal.mark_dispatched(op_direct, {"remote_id": "job-1"})
        journal.mark_prepared(op_direct, expected_prev_seq=1, prepared_payload={"step": 1})

        journal.record_intent(op_nested, "S1", "extract", lease_generation=1)
        journal.mark_prepared(op_nested, expected_prev_seq=2, prepared_payload={"step": 2})

        journal.record_intent(op_uncommitted, "S1", "extract", lease_generation=1)
        journal.mark_prepared(op_uncommitted, expected_prev_seq=3, prepared_payload={"step": 3})

        # Simulate crash AFTER WAL commit BEFORE journal.mark_committed().
        store.commit_event("AUDIT_NOTE", {"operation_id": op_direct}, lambda cur, ev: apply_event_dict(cur, ev, policy))
        store.commit_event(
            "AUDIT_NOTE",
            {"kind": "NESTED", "payload": {"operation_id": op_nested}},
            lambda cur, ev: apply_event_dict(cur, ev, policy),
        )
        events_before = store.read_events_after(0)

    with OperationJournal(run_dir) as recovered_journal:
        reconciled = recovered_journal.reconcile_prepared_with_wal(store)
        assert sorted(reconciled) == sorted([op_direct, op_nested])
        assert recovered_journal.get_operation(op_direct).status == "COMMITTED"
        assert recovered_journal.get_operation(op_direct).receipt["event_seq"] == 2
        assert recovered_journal.get_operation(op_direct).receipt["remote_id"] == "job-1"
        assert recovered_journal.get_operation(op_nested).status == "COMMITTED"
        assert recovered_journal.get_operation(op_nested).receipt["event_seq"] == 3
        incomplete = recovered_journal.list_incomplete_operations()
        assert [rec.operation_id for rec in incomplete] == [op_uncommitted]
        # Zero duplicate WAL events created during recovery.
        assert len(store.read_events_after(0)) == len(events_before)
        # Second reconciliation is a pure no-op.
        assert recovered_journal.reconcile_prepared_with_wal(store) == []


def test_budget_ledger_reservations_settlement_release_and_workspace_caps(tmp_path: Path) -> None:
    policy = OuterPolicy(llm_cost_usd_probe=30.0, llm_cost_usd_full=100.0, probe_gpu_hours_cap=4.0, cluster_wall_clock_hours=2.0)
    with OperationJournal(tmp_path / "run_budget") as journal:
        ledger = BudgetLedger(
            journal,
            policy,
            max_tokens_total=1000,
            workspace_caps={"usd": 20.0, "tokens": 600, "wall_sec": 300.0},
        )
        res1 = ledger.reserve(ReservationSpec("res-1", "op-1", "probe", usd=15.0, gpu_hours=2.0, tokens=400, wall_sec=200.0))
        with pytest.raises(ContractError, match="usd"):
            ledger.reserve(ReservationSpec("res-over", "op-2", "probe", usd=6.0))
        with pytest.raises(ContractError, match="tokens"):
            ledger.reserve(ReservationSpec("res-tok", "op-3", "probe", tokens=250))
        with pytest.raises(ContractError, match="wall_sec"):
            ledger.reserve(ReservationSpec("res-wall", "op-4", "probe", wall_sec=150.0))

        # Settling frees unused headroom.
        ledger.settle(res1, ActualUsage(usd=5.0, gpu_hours=0.5, tokens=100, wall_sec=50.0))
        res2 = ledger.reserve(ReservationSpec("res-2", "op-5", "probe", usd=15.0, gpu_hours=1.0, tokens=500, wall_sec=250.0))
        # Exact boundary release frees entire reservation.
        ledger.release(res2)
        with pytest.raises(ContractError, match="not found"):
            ledger.release(res2)

        summary = ledger.summary()
        assert summary["settled"] == {"usd": 5.0, "gpu_hours": 0.5, "tokens": 100, "wall_sec": 50.0}
        assert summary["reserved"] == {"usd": 0.0, "gpu_hours": 0.0, "tokens": 0, "wall_sec": 0.0}
        assert summary["active_reservations"] == 0
        assert summary["effective_caps_probe"]["usd"] == 20.0
        assert summary["effective_caps_full"]["usd"] == 20.0
        assert summary["effective_caps_probe"]["tokens"] == 600
        assert summary["effective_caps_probe"]["wall_sec"] == 300.0


def test_budget_ledger_reopen_subcap_blocks_runaway_retreat_spend(tmp_path: Path) -> None:
    policy = OuterPolicy(llm_cost_usd_probe=50.0, llm_cost_usd_full=100.0, probe_gpu_hours_cap=10.0)
    with OperationJournal(tmp_path / "run_reopen") as journal:
        ledger = BudgetLedger(journal, policy, reopen_subcaps=(10.0, 1.0))
        first = ledger.reserve(
            ReservationSpec("ro-1", "op-ro1", "reopen", usd=7.0, gpu_hours=0.6, is_reopen_retreat=True)
        )
        ledger.settle(first, ActualUsage(usd=6.0, gpu_hours=0.6))

        with pytest.raises(ContractError, match="reopen_gate_4_5 usd"):
            ledger.reserve(
                ReservationSpec("ro-2", "op-ro2", "reopen", usd=4.5, gpu_hours=0.2, is_reopen_retreat=True)
            )
        with pytest.raises(ContractError, match="reopen_gate_4_5 gpu_hours"):
            ledger.reserve(
                ReservationSpec("ro-3", "op-ro3", "reopen", usd=2.0, gpu_hours=0.5, is_reopen_retreat=True)
            )
        # Exact remaining reopen headroom succeeds.
        ok = ledger.reserve(
            ReservationSpec("ro-4", "op-ro4", "reopen", usd=4.0, gpu_hours=0.4, is_reopen_retreat=True)
        )
        assert ok == "ro-4"


def test_wave_cache_inbox_decisions_memory_intents_and_watchdog(tmp_path: Path) -> None:
    with OperationJournal(tmp_path / "run_aux") as journal:
        journal.put_wave_cache("dig-1", domain=2, stage="S4", response={"verdict": "ok"})
        journal.put_wave_cache("dig-1", domain=2, stage="S4", response={"verdict": "overwrite-ignored"})
        assert journal.get_wave_cache("dig-1") == {"verdict": "ok"}
        assert journal.get_wave_cache("missing") is None

        assert not journal.has_inbox_decision("in-1")
        journal.record_inbox_decision(InboxDecision("in-1", "approve", "S3", "sha-in", "sha-proj"))
        journal.record_inbox_decision(InboxDecision("in-1", "reject", "S3", "sha-in", "sha-proj"))
        assert journal.has_inbox_decision("in-1")

        intent = MemoryIntent("mi-1", "cluster-a", "promote_h0", {"class_name": "seed_drift"})
        journal.enqueue_memory_intent(intent)
        journal.enqueue_memory_intent(intent)
        pending = journal.pending_memory_intents()
        assert len(pending) == 1
        assert pending[0].payload == {"class_name": "seed_drift"}
        journal.mark_memory_intent_applied("mi-1")
        assert journal.pending_memory_intents() == []

    watchdog = ThreeClockWatchdog(
        lease_ttl_seconds=60.0,
        operation_stall_seconds=30.0,
        hard_deadline_monotonic=200.0,
    )
    assert watchdog.check_deadlines(100.0, now_monotonic=120.0) is None
    assert watchdog.check_deadlines(100.0, now_monotonic=130.0) == "operation_stalled"
    assert watchdog.check_deadlines(195.0, now_monotonic=200.0) == "hard_deadline_exceeded"


def test_budget_ledger_probe_vs_full_cap_and_duplicate_guards(tmp_path: Path) -> None:
    policy = OuterPolicy(llm_cost_usd_probe=10.0, llm_cost_usd_full=25.0, probe_gpu_hours_cap=2.0, full_scale_gpu_hours_cap=8.0)
    with OperationJournal(tmp_path / "run_scale") as journal:
        journal.record_intent("op-dup", "S1", "extract", lease_generation=1)
        with pytest.raises(ContractError, match="already exists"):
            journal.record_intent("op-dup", "S1", "extract", lease_generation=1)

        ledger = BudgetLedger(journal, policy)
        with pytest.raises(ContractError, match="usd"):
            ledger.reserve(ReservationSpec("p-over", "op-1", "probe", usd=15.0, is_full_scale=False))
        full_id = ledger.reserve(ReservationSpec("f-ok", "op-2", "full", usd=15.0, is_full_scale=True))
        assert full_id == "f-ok"
        with pytest.raises(ContractError, match="already exists"):
            ledger.reserve(ReservationSpec("f-ok", "op-3", "full", usd=1.0, is_full_scale=True))
