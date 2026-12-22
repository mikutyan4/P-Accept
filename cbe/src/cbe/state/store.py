"""Crash-safe event-sourced store with fsync, tail repair, atomic snapshots, and locking."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cbe.contracts import ContractDriftError, ContractError, ReconcileRequiredError
from cbe.enums import FsmState, OperatingMode


@dataclass
class ClusterRuntime:
    """Per-cluster counters tracking pre-seal revisions, forks, and fast-path mode."""

    cluster_id: str
    status: str = "active"
    contract_revision: int = 1
    sealed: bool = False
    draft_revisions_used: int = 0
    test_expansion_forks_used: int = 0
    scope_retreat_forks_used: int = 0
    reopen_gate_4_5_active: bool = False
    scale_execution_mode: str = "normal"
    objection_closure_retries_used: int = 0
    cohort_expansions_used: int = 0
    setup_env_swaps_used: int = 0
    sci_debug_used: int = 0
    power_topup_used: int = 0
    split_probes_used: int = 0
    debug_by_probe_id: dict[str, int] = field(default_factory=dict)
    power_by_probe_id: dict[str, int] = field(default_factory=dict)
    upside_required_at_g15: bool = False
    gate15_null_diagnostic_passed: bool = False
    method_unlocked: bool = False
    operator_lock_sha256: str | None = None
    contract_lock_sha256: str | None = None
    claim_expansion_enabled: bool = False
    claim_attempt_r: int = 0
    claim_expansion_active: bool = False
    mid_cleared_best: bool = False


@dataclass
class RunState:
    """Serializable authoritative snapshot of one CBE outer-loop run."""

    run_id: str
    lineage_id: str
    mode: OperatingMode
    fsm_state: FsmState = FsmState.S0_INIT
    return_state: FsmState | None = None
    pending_checkpoint: str | None = None
    last_seq: int = 0
    active_cluster_id: str | None = None
    venue: str | None = None
    year: int | None = None
    topic: str | None = None
    aris_lock_path: str | None = None
    extract_rounds_used: int = 0
    clusters_tried: int = 0
    sealed_eval_invocations: int = 0
    sealed_eval_status: str = "NONE"
    sealed_eval_claim_sha256: str | None = None
    reopen_gate_4_5_used: int = 0
    router_rounds_used: int = 0
    visibility_recovery_used: int = 0
    budget_usd_spent: float = 0.0
    budget_gpu_hours_spent: float = 0.0
    budget_debug_gpu_seconds_spent: float = 0.0
    budget_tokens_spent: int = 0
    last_directives: list[str] = field(default_factory=list)
    promoted_h0_classes: list[str] = field(default_factory=list)
    clusters: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "cbe.run_state.v1",
            "run_id": self.run_id,
            "lineage_id": self.lineage_id,
            "mode": self.mode.value,
            "fsm_state": self.fsm_state.value,
            "return_state": self.return_state.value if self.return_state else None,
            "pending_checkpoint": self.pending_checkpoint,
            "last_seq": self.last_seq,
            "active_cluster_id": self.active_cluster_id,
            "venue": self.venue,
            "year": self.year,
            "topic": self.topic,
            "aris_lock_path": self.aris_lock_path,
            "extract_rounds_used": self.extract_rounds_used,
            "clusters_tried": self.clusters_tried,
            "sealed_eval_invocations": self.sealed_eval_invocations,
            "sealed_eval_status": self.sealed_eval_status,
            "sealed_eval_claim_sha256": self.sealed_eval_claim_sha256,
            "reopen_gate_4_5_used": self.reopen_gate_4_5_used,
            "router_rounds_used": self.router_rounds_used,
            "visibility_recovery_used": self.visibility_recovery_used,
            "budget_usd_spent": self.budget_usd_spent,
            "budget_gpu_hours_spent": self.budget_gpu_hours_spent,
            "budget_debug_gpu_seconds_spent": self.budget_debug_gpu_seconds_spent,
            "budget_tokens_spent": self.budget_tokens_spent,
            "last_directives": list(self.last_directives),
            "promoted_h0_classes": list(self.promoted_h0_classes),
            "clusters": dict(self.clusters),
        }

    @classmethod
    def from_dict(cls, raw_state: Mapping[str, Any]) -> RunState:
        try:
            raw_ret = raw_state.get("return_state")
            return cls(
                run_id=str(raw_state["run_id"]),
                lineage_id=str(raw_state["lineage_id"]),
                mode=OperatingMode(str(raw_state["mode"])),
                fsm_state=FsmState(str(raw_state["fsm_state"])),
                return_state=FsmState(str(raw_ret)) if raw_ret else None,
                pending_checkpoint=raw_state.get("pending_checkpoint"),
                last_seq=int(raw_state.get("last_seq", 0)),
                active_cluster_id=raw_state.get("active_cluster_id"),
                venue=raw_state.get("venue"),
                year=int(raw_state["year"]) if raw_state.get("year") is not None else None,
                topic=raw_state.get("topic"),
                aris_lock_path=raw_state.get("aris_lock_path"),
                extract_rounds_used=int(raw_state.get("extract_rounds_used", 0)),
                clusters_tried=int(raw_state.get("clusters_tried", 0)),
                sealed_eval_invocations=int(raw_state.get("sealed_eval_invocations", 0)),
                sealed_eval_status=str(raw_state.get("sealed_eval_status", "NONE")),
                sealed_eval_claim_sha256=raw_state.get("sealed_eval_claim_sha256"),
                reopen_gate_4_5_used=int(raw_state.get("reopen_gate_4_5_used", 0)),
                router_rounds_used=int(raw_state.get("router_rounds_used", 0)),
                visibility_recovery_used=int(raw_state.get("visibility_recovery_used", 0)),
                budget_usd_spent=float(raw_state.get("budget_usd_spent", 0.0)),
                budget_gpu_hours_spent=float(raw_state.get("budget_gpu_hours_spent", 0.0)),
                budget_debug_gpu_seconds_spent=float(raw_state.get("budget_debug_gpu_seconds_spent", 0.0)),
                budget_tokens_spent=int(raw_state.get("budget_tokens_spent", 0)),
                last_directives=list(raw_state.get("last_directives") or ()),
                promoted_h0_classes=list(raw_state.get("promoted_h0_classes") or ()),
                clusters=dict(raw_state.get("clusters") or {}),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ReconcileRequiredError(f"Malformed RunState snapshot: {exc}") from exc


def _fsync_directory(directory: Path) -> None:
    dir_fd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def atomic_write_json(target_path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write JSON with fsync + rename so crashes never truncate state."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=target_path.parent, suffix=".tmp", delete=False) as tmp_file:
            temp_path = Path(tmp_file.name)
            tmp_file.write(encoded)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(temp_path, target_path)
        _fsync_directory(target_path.parent)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _atomic_write_bytes(dest_path: Path, raw_bytes: bytes) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=dest_path.parent, suffix=".tmp", delete=False) as tmp_file:
            temp_path = Path(tmp_file.name)
            tmp_file.write(raw_bytes)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.chmod(temp_path, 0o444)
        os.replace(temp_path, dest_path)
        _fsync_directory(dest_path.parent)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


EventReducer = Callable[[RunState, dict[str, Any]], RunState]


class RunStore:
    """Single-run persistent store managing events.jsonl, run_state.json, and artifacts."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.events_path = run_dir / "events.jsonl"
        self.state_path = run_dir / "run_state.json"
        self.lock_path = run_dir / ".run.lock"
        self.artifacts_dir = run_dir / "artifacts" / "sha256"

    def ensure_layout(self) -> None:
        """Create standard isolated cache and artifact directories for a run."""
        for subdir in (
            self.artifacts_dir,
            self.run_dir / "clusters",
            self.run_dir / "workspace",
            self.run_dir / "audits",
            self.run_dir / "caches" / "domain1_proposal_check",
            self.run_dir / "caches" / "domain2_evidence_router",
            self.run_dir / "caches" / "domain3_sealed_eval",
        ):
            subdir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def acquire_lock(self) -> Iterator[None]:
        """Hold an exclusive advisory lock preventing concurrent writers on one run."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _repair_torn_tail_locked(self) -> list[dict[str, Any]]:
        if not self.events_path.is_file():
            return []
        raw_bytes = self.events_path.read_bytes()
        lines = raw_bytes.splitlines(keepends=True)
        parsed_events: list[dict[str, Any]] = []
        valid_byte_len = 0
        for idx, raw_line in enumerate(lines):
            stripped = raw_line.strip()
            if not stripped:
                valid_byte_len += len(raw_line)
                continue
            try:
                parsed = json.loads(stripped.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                is_last = idx == len(lines) - 1
                if not is_last:
                    raise ReconcileRequiredError(f"Interior JSONL corruption at line {idx + 1}: {exc}") from exc
                break
            if not isinstance(parsed, dict) or "seq" not in parsed or "event_type" not in parsed:
                if idx != len(lines) - 1:
                    raise ReconcileRequiredError(f"Malformed interior event schema at line {idx + 1}.")
                break
            parsed_events.append(parsed)
            valid_byte_len += len(raw_line)
        if valid_byte_len < len(raw_bytes):
            with self.events_path.open("r+b") as log_file:
                log_file.truncate(valid_byte_len)
                log_file.flush()
                os.fsync(log_file.fileno())
        elif raw_bytes and not raw_bytes.endswith(b"\n"):
            with self.events_path.open("ab") as log_file:
                log_file.write(b"\n")
                log_file.flush()
                os.fsync(log_file.fileno())
        return parsed_events

    def _append_event_locked(self, event_type: str, payload: Mapping[str, Any], seq: int) -> dict[str, Any]:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        record = {"seq": seq, "event_type": event_type, "payload": dict(payload)}
        line = (json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        with self.events_path.open("ab") as log_file:
            log_file.write(line)
            log_file.flush()
            os.fsync(log_file.fileno())
        _fsync_directory(self.run_dir)
        return record

    def append_event(self, event_type: str, payload: Mapping[str, Any], seq: int) -> dict[str, Any]:
        """Append one durable fsync'd event line after repairing any torn tail."""
        self._repair_torn_tail_locked()
        return self._append_event_locked(event_type, payload, seq)

    def read_events_after(self, min_seq: int) -> list[dict[str, Any]]:
        """Read valid events strictly after min_seq, rejecting interior corruption."""
        all_events = self._repair_torn_tail_locked()
        return [ev for ev in all_events if int(ev.get("seq", 0)) > min_seq]

    def _bootstrap_or_load_locked(self, all_events: list[dict[str, Any]]) -> RunState:
        if self.state_path.is_file():
            return self.load_state()
        init_event = next((ev for ev in all_events if ev.get("event_type") == "RUN_INITIALIZED"), None)
        if init_event is None:
            raise ContractError(f"No run_state.json or RUN_INITIALIZED event found in {self.run_dir}.")
        state = RunState.from_dict(init_event["payload"])
        state.last_seq = int(init_event["seq"])
        return state

    def recover_locked(self, reducer: EventReducer) -> tuple[RunState, int]:
        """Replay every unapplied durable event into RunState (call while holding lock)."""
        all_events = self._repair_torn_tail_locked()
        state = self._bootstrap_or_load_locked(all_events)
        unapplied = [ev for ev in all_events if int(ev["seq"]) > state.last_seq]
        expected_seq = state.last_seq + 1
        for event in unapplied:
            event_seq = int(event["seq"])
            if event_seq != expected_seq:
                raise ReconcileRequiredError(
                    f"Non-contiguous event seq in events.jsonl: expected {expected_seq}, got {event_seq}."
                )
            state = reducer(state, event)
            state.last_seq = event_seq
            expected_seq += 1
        if unapplied or not self.state_path.is_file():
            self.save_state(state)
        return state, len(unapplied)

    def commit_event(self, event_type: str, payload: Mapping[str, Any], reducer: EventReducer) -> tuple[RunState, dict[str, Any]]:
        """Validate transition before appending so rejected events never poison events.jsonl."""
        with self.acquire_lock():
            state, _ = self.recover_locked(reducer)
            next_seq = state.last_seq + 1
            candidate_event = {"seq": next_seq, "event_type": event_type, "payload": dict(payload)}
            updated = reducer(state, candidate_event)
            updated.last_seq = next_seq
            event = self._append_event_locked(event_type, payload, seq=next_seq)
            self.save_state(updated)
            return updated, event

    def next_seq(self) -> int:
        """Return next strictly monotonic sequence number across state and repaired log."""
        all_events = self._repair_torn_tail_locked()
        base_seq = self.load_state().last_seq if self.state_path.is_file() else 0
        max_logged = max((int(ev.get("seq", 0)) for ev in all_events), default=base_seq)
        return max(base_seq, max_logged) + 1

    def save_state(self, state: RunState) -> None:
        atomic_write_json(self.state_path, state.to_dict())

    def load_state(self) -> RunState:
        try:
            raw_state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ReconcileRequiredError(f"Corrupt run_state.json at {self.state_path}: {exc}") from exc
        if not isinstance(raw_state, Mapping):
            raise ReconcileRequiredError(f"run_state.json must be a JSON object: {self.state_path}")
        return RunState.from_dict(raw_state)

    def put_artifact(self, raw_bytes: bytes) -> str:
        """Persist immutable content-addressed bytes atomically and verify existing content."""
        digest = hashlib.sha256(raw_bytes).hexdigest()
        dest_path = self.artifacts_dir / digest[:2] / digest
        if dest_path.exists():
            actual_sha = hashlib.sha256(dest_path.read_bytes()).hexdigest()
            if actual_sha != digest:
                raise ContractDriftError(f"Corrupt content-addressed artifact {dest_path}: {actual_sha} != {digest}")
            return digest
        _atomic_write_bytes(dest_path, raw_bytes)
        return digest
