"""Crash-safe runner lease, WAL-first operation journal, budget ledger, and watchdog."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import math
import os
import socket
import sqlite3
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cbe.contracts import ContractError
from cbe.state.budgets import OuterPolicy
from cbe.state.store import RunStore, atomic_write_json

_LEASE_SCHEMA_VERSION = "cbe.runner_lease.v1"
_LEASE_LOCK_NAME = ".runner.lock"
_LEASE_META_NAME = "runner.lease.json"
_JOURNAL_REL_PATH = Path("runtime") / "execution.sqlite3"
_BUSY_TIMEOUT_MS = 5000
_VALID_RESERVATION_KEYS = frozenset({"usd", "gpu_hours", "tokens", "wall_sec"})

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS operations (
    operation_id TEXT PRIMARY KEY,
    stage TEXT NOT NULL,
    op_kind TEXT NOT NULL,
    lease_generation INTEGER NOT NULL,
    status TEXT NOT NULL,
    expected_prev_seq INTEGER,
    prepared_json TEXT,
    receipt_json TEXT,
    updated_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS budget_reservations (
    reservation_id TEXT PRIMARY KEY,
    operation_id TEXT NOT NULL,
    scope TEXT NOT NULL,
    usd_reserved REAL NOT NULL,
    gpu_hours_reserved REAL NOT NULL,
    tokens_reserved INTEGER NOT NULL,
    usd_settled REAL NOT NULL,
    gpu_hours_settled REAL NOT NULL,
    tokens_settled INTEGER NOT NULL,
    status TEXT NOT NULL,
    updated_utc TEXT NOT NULL,
    wall_sec_reserved REAL NOT NULL DEFAULT 0.0,
    wall_sec_settled REAL NOT NULL DEFAULT 0.0,
    is_reopen_retreat INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS wave_cache (
    task_digest TEXT PRIMARY KEY,
    domain INTEGER NOT NULL,
    stage TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS inbox_decisions (
    input_id TEXT PRIMARY KEY,
    decision TEXT NOT NULL,
    effective_stage TEXT NOT NULL,
    input_sha256 TEXT NOT NULL,
    projection_sha256 TEXT NOT NULL,
    decided_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memory_intents (
    intent_id TEXT PRIMARY KEY,
    cluster_id TEXT NOT NULL,
    intent_kind TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    applied INTEGER NOT NULL DEFAULT 0
);
"""


_TOTALS_SQL = """
SELECT
    COALESCE(SUM(CASE WHEN status = 'SETTLED' THEN usd_settled ELSE 0 END), 0.0) AS s_usd,
    COALESCE(SUM(CASE WHEN status = 'SETTLED' THEN gpu_hours_settled ELSE 0 END), 0.0) AS s_gpu,
    COALESCE(SUM(CASE WHEN status = 'SETTLED' THEN tokens_settled ELSE 0 END), 0) AS s_tok,
    COALESCE(SUM(CASE WHEN status = 'SETTLED' THEN wall_sec_settled ELSE 0 END), 0.0) AS s_wall,
    COALESCE(SUM(CASE WHEN status = 'RESERVED' THEN usd_reserved ELSE 0 END), 0.0) AS r_usd,
    COALESCE(SUM(CASE WHEN status = 'RESERVED' THEN gpu_hours_reserved ELSE 0 END), 0.0) AS r_gpu,
    COALESCE(SUM(CASE WHEN status = 'RESERVED' THEN tokens_reserved ELSE 0 END), 0) AS r_tok,
    COALESCE(SUM(CASE WHEN status = 'RESERVED' THEN wall_sec_reserved ELSE 0 END), 0.0) AS r_wall,
    COALESCE(SUM(CASE WHEN is_reopen_retreat = 1 AND status = 'SETTLED' THEN usd_settled
                      WHEN is_reopen_retreat = 1 AND status = 'RESERVED' THEN usd_reserved ELSE 0 END), 0.0) AS ro_usd,
    COALESCE(SUM(CASE WHEN is_reopen_retreat = 1 AND status = 'SETTLED' THEN gpu_hours_settled
                      WHEN is_reopen_retreat = 1 AND status = 'RESERVED' THEN gpu_hours_reserved ELSE 0 END), 0.0) AS ro_gpu,
    COALESCE(SUM(CASE WHEN status = 'RESERVED' THEN 1 ELSE 0 END), 0) AS active_count
FROM budget_reservations
"""

_INSERT_RESERVATION_SQL = """
INSERT INTO budget_reservations
    (reservation_id, operation_id, scope, usd_reserved, gpu_hours_reserved,
     tokens_reserved, usd_settled, gpu_hours_settled, tokens_settled, status,
     updated_utc, wall_sec_reserved, wall_sec_settled, is_reopen_retreat)
VALUES (?, ?, ?, ?, ?, ?, 0.0, 0.0, 0, 'RESERVED', ?, ?, 0.0, ?)
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_operation_id(parts: Mapping[str, Any]) -> str:
    """Return canonical SHA-256 hex digest identifying one logical operation."""
    return hashlib.sha256(_canonical_json(dict(parts)).encode("utf-8")).hexdigest()


def _read_lease_payload(lease_path: Path) -> dict[str, Any] | None:
    """Return parsed lease JSON, or None when absent or unreadable/corrupt."""
    try:
        parsed = json.loads(lease_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _is_flock_contention(exc: OSError) -> bool:
    return isinstance(exc, BlockingIOError) or exc.errno in (errno.EAGAIN, errno.EACCES)


def _format_owner_details(owner: dict[str, Any] | None) -> str:
    if owner is None:
        return "pid=unknown host=unknown lease_id=unknown"
    pid = owner.get("pid", "unknown")
    host = owner.get("host", "unknown")
    lease_id = owner.get("lease_id", "unknown")
    return f"pid={pid} host={host} lease_id={lease_id}"


def _require_non_negative_float(raw_value: Any, field_name: str) -> float:
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        raise ContractError(f"{field_name} must be a finite non-negative number, got {raw_value!r}.")
    numeric = float(raw_value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ContractError(f"{field_name} must be a finite non-negative number, got {raw_value!r}.")
    return numeric


def _require_non_negative_int(raw_value: Any, field_name: str) -> int:
    if isinstance(raw_value, bool) or not isinstance(raw_value, int) or raw_value < 0:
        raise ContractError(f"{field_name} must be a non-negative integer, got {raw_value!r}.")
    return raw_value


def _decode_json_object(raw_text: str | None) -> dict[str, Any] | None:
    if raw_text is None:
        return None
    parsed = json.loads(raw_text)
    if not isinstance(parsed, dict):
        raise ContractError(f"Expected JSON object in journal row, got {type(parsed).__name__}.")
    return parsed


def _extract_wal_operation_id(event: Mapping[str, Any]) -> str | None:
    payload = event.get("payload")
    if not isinstance(payload, Mapping):
        return None
    direct_id = payload.get("operation_id")
    if isinstance(direct_id, str) and direct_id:
        return direct_id
    nested = payload.get("payload")
    if isinstance(nested, Mapping):
        nested_id = nested.get("operation_id")
        if isinstance(nested_id, str) and nested_id:
            return nested_id
    return None


def inspect_active_runner_lease(run_dir: Path) -> dict[str, Any] | None:
    """Return active lease metadata if an OS flock is held, else None."""
    lock_path = run_dir / _LEASE_LOCK_NAME
    if not lock_path.exists():
        return None
    lock_fd = os.open(str(lock_path), os.O_RDONLY)
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if _is_flock_contention(exc):
                return _read_lease_payload(run_dir / _LEASE_META_NAME) or {"active": True}
            raise
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        return None
    finally:
        os.close(lock_fd)


class RunnerLease:
    """Exclusive OS-flock lease with monotonic generations; never steals stale heartbeats."""

    def __init__(self, run_dir: Path, run_id: str, ttl_seconds: float = 120.0) -> None:
        self.run_dir = run_dir
        self.run_id = run_id
        self.ttl_seconds = _require_non_negative_float(ttl_seconds, "ttl_seconds")
        self.lock_path = run_dir / _LEASE_LOCK_NAME
        self.lease_path = run_dir / _LEASE_META_NAME
        self.pid = os.getpid()
        self.host = socket.gethostname()
        self.lease_id = ""
        self.generation = 0
        self._lock_fd: int | None = None
        self._active_operation_id: str | None = None

    def __enter__(self) -> RunnerLease:
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _build_metadata(self, state: str, active_operation_id: str | None) -> dict[str, Any]:
        return {
            "schema_version": _LEASE_SCHEMA_VERSION,
            "run_id": self.run_id,
            "lease_id": self.lease_id,
            "generation": self.generation,
            "pid": self.pid,
            "host": self.host,
            "heartbeat_utc": _utc_now_iso(),
            "ttl_seconds": self.ttl_seconds,
            "active_operation_id": active_operation_id,
            "state": state,
        }

    def _next_generation(self) -> int:
        prior = _read_lease_payload(self.lease_path)
        if prior is None:
            return 1
        raw_gen = prior.get("generation", 0)
        if isinstance(raw_gen, bool) or not isinstance(raw_gen, int) or raw_gen < 0:
            raise ContractError(f"Invalid prior lease generation in {self.lease_path}: {raw_gen!r}.")
        return raw_gen + 1

    def _open_and_lock(self) -> int:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        lock_fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(lock_fd)
            if _is_flock_contention(exc):
                owner = _format_owner_details(_read_lease_payload(self.lease_path))
                raise ContractError(f"Runner lease already held on {self.run_dir} ({owner}).") from exc
            raise
        return lock_fd

    def acquire(self) -> None:
        """Acquire non-blocking exclusive flock and publish a new monotonic generation."""
        if self._lock_fd is not None:
            raise ContractError(f"RunnerLease already acquired for {self.run_dir}.")
        self._lock_fd = self._open_and_lock()
        try:
            self.generation = self._next_generation()
            self.lease_id = uuid.uuid4().hex
            self._active_operation_id = None
            atomic_write_json(self.lease_path, self._build_metadata("RUNNING", None))
        except BaseException:
            self.close()
            raise

    def assert_owner(self) -> None:
        """Verify this instance still holds the lock and matches on-disk lease metadata."""
        if self._lock_fd is None:
            raise ContractError(f"RunnerLease is not held for {self.run_dir}.")
        current = _read_lease_payload(self.lease_path)
        if current is None:
            raise ContractError(f"Runner lease metadata missing or corrupt at {self.lease_path}.")
        if (
            current.get("lease_id") != self.lease_id
            or current.get("generation") != self.generation
            or current.get("state") != "RUNNING"
        ):
            raise ContractError(f"Runner lease ownership lost on {self.run_dir}.")

    def heartbeat(self, active_operation_id: str | None = None) -> None:
        """Refresh lease heartbeat timestamp after verifying current ownership."""
        self.assert_owner()
        self._active_operation_id = active_operation_id
        atomic_write_json(self.lease_path, self._build_metadata("RUNNING", active_operation_id))

    def close(self) -> None:
        """Mark lease RELEASED when still owned and always unlock/close the lock FD."""
        if self._lock_fd is None:
            return
        lock_fd = self._lock_fd
        self._lock_fd = None
        try:
            current = _read_lease_payload(self.lease_path)
            if self.lease_id and current is not None:
                if current.get("lease_id") == self.lease_id and current.get("generation") == self.generation:
                    atomic_write_json(self.lease_path, self._build_metadata("RELEASED", self._active_operation_id))
        finally:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(lock_fd)


@dataclass(frozen=True)
class OperationRecord:
    """Typed snapshot of one row in the operations journal table."""

    operation_id: str
    stage: str
    op_kind: str
    lease_generation: int
    status: str
    expected_prev_seq: int | None
    prepared: dict[str, Any] | None
    receipt: dict[str, Any] | None
    updated_utc: str


@dataclass(frozen=True)
class InboxDecision:
    """Recorded resolution for one operator inbox input."""

    input_id: str
    decision: str
    effective_stage: str
    input_sha256: str
    projection_sha256: str


@dataclass(frozen=True)
class MemoryIntent:
    """Idempotent epistemic-memory mutation intent persisted before replay."""

    intent_id: str
    cluster_id: str
    intent_kind: str
    payload: Mapping[str, Any]
    applied: bool = False


@dataclass(frozen=True)
class ReservationSpec:
    """Pre-dispatch worst-case resource reservation request."""

    reservation_id: str
    operation_id: str
    scope: str
    usd: float = 0.0
    gpu_hours: float = 0.0
    tokens: int = 0
    wall_sec: float = 0.0
    is_full_scale: bool = False
    is_reopen_retreat: bool = False


@dataclass(frozen=True)
class ActualUsage:
    """Observed post-dispatch resource usage settled against an open reservation."""

    usd: float = 0.0
    gpu_hours: float = 0.0
    tokens: int = 0
    wall_sec: float = 0.0


def _row_to_operation(row: sqlite3.Row) -> OperationRecord:
    return OperationRecord(
        operation_id=str(row["operation_id"]),
        stage=str(row["stage"]),
        op_kind=str(row["op_kind"]),
        lease_generation=int(row["lease_generation"]),
        status=str(row["status"]),
        expected_prev_seq=int(row["expected_prev_seq"]) if row["expected_prev_seq"] is not None else None,
        prepared=_decode_json_object(row["prepared_json"]),
        receipt=_decode_json_object(row["receipt_json"]),
        updated_utc=str(row["updated_utc"]),
    )


def _row_to_memory_intent(row: sqlite3.Row) -> MemoryIntent:
    return MemoryIntent(
        intent_id=str(row["intent_id"]),
        cluster_id=str(row["cluster_id"]),
        intent_kind=str(row["intent_kind"]),
        payload=_decode_json_object(row["payload_json"]) or {},
        applied=bool(row["applied"]),
    )


class OperationJournal:
    """SQLite WAL journal tracking operations, reservations, caches, inbox, and memory intents."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.db_path = run_dir / _JOURNAL_REL_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=_BUSY_TIMEOUT_MS / 1000.0, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        try:
            self._configure_database()
        except BaseException:
            self._conn.close()
            raise

    def _configure_database(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
        self._conn.executescript(_SCHEMA_SQL)

    def __enter__(self) -> OperationJournal:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    @contextmanager
    def write_transaction(self) -> Iterator[sqlite3.Connection]:
        """Run an immediate write transaction so concurrent checks serialize atomically."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield self._conn
            self._conn.execute("COMMIT")
        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def record_intent(self, op_id: str, stage: str, op_kind: str, lease_generation: int) -> None:
        """Insert a new INTENT row, failing on duplicate operation_id."""
        now_utc = _utc_now_iso()
        try:
            self._conn.execute(
                "INSERT INTO operations "
                "(operation_id, stage, op_kind, lease_generation, status, updated_utc) "
                "VALUES (?, ?, ?, ?, 'INTENT', ?)",
                (op_id, stage, op_kind, lease_generation, now_utc),
            )
        except sqlite3.IntegrityError as exc:
            raise ContractError(f"Operation intent already exists: {op_id}") from exc

    def get_operation(self, op_id: str) -> OperationRecord | None:
        """Return one operation record by ID, or None if absent."""
        row = self._conn.execute("SELECT * FROM operations WHERE operation_id = ?", (op_id,)).fetchone()
        return _row_to_operation(row) if row is not None else None

    def mark_dispatched(self, op_id: str, receipt: Mapping[str, Any]) -> None:
        """Transition an operation to DISPATCHED with its dispatch receipt."""
        cursor = self._conn.execute(
            "UPDATE operations SET status = 'DISPATCHED', receipt_json = ?, updated_utc = ? "
            "WHERE operation_id = ?",
            (_canonical_json(dict(receipt)), _utc_now_iso(), op_id),
        )
        if cursor.rowcount == 0:
            raise ContractError(f"Unknown operation_id for mark_dispatched: {op_id}")

    def mark_prepared(self, op_id: str, expected_prev_seq: int, prepared_payload: Mapping[str, Any]) -> None:
        """Transition an operation to PREPARED prior to appending its WAL event."""
        cursor = self._conn.execute(
            "UPDATE operations SET status = 'PREPARED', expected_prev_seq = ?, "
            "prepared_json = ?, updated_utc = ? WHERE operation_id = ?",
            (expected_prev_seq, _canonical_json(dict(prepared_payload)), _utc_now_iso(), op_id),
        )
        if cursor.rowcount == 0:
            raise ContractError(f"Unknown operation_id for mark_prepared: {op_id}")

    def mark_committed(self, op_id: str, event_seq: int) -> None:
        """Transition an operation to COMMITTED, recording event_seq in its receipt."""
        with self.write_transaction() as conn:
            row = conn.execute("SELECT receipt_json FROM operations WHERE operation_id = ?", (op_id,)).fetchone()
            if row is None:
                raise ContractError(f"Unknown operation_id for mark_committed: {op_id}")
            receipt = _decode_json_object(row["receipt_json"]) or {}
            receipt["event_seq"] = event_seq
            conn.execute(
                "UPDATE operations SET status = 'COMMITTED', receipt_json = ?, updated_utc = ? "
                "WHERE operation_id = ?",
                (_canonical_json(receipt), _utc_now_iso(), op_id),
            )

    def list_incomplete_operations(self) -> list[OperationRecord]:
        """Return every operation whose status is not COMMITTED."""
        rows = self._conn.execute(
            "SELECT * FROM operations WHERE status != 'COMMITTED' ORDER BY updated_utc, operation_id"
        ).fetchall()
        return [_row_to_operation(row) for row in rows]

    def reconcile_prepared_with_wal(self, store: RunStore) -> list[str]:
        """Mark PREPARED rows COMMITTED when matching operation_id already exists in WAL."""
        prepared_rows = self._conn.execute(
            "SELECT operation_id FROM operations WHERE status = 'PREPARED' ORDER BY operation_id"
        ).fetchall()
        if not prepared_rows:
            return []
        wal_seq_by_op = self._index_wal_operations(store)
        reconciled: list[str] = []
        for row in prepared_rows:
            op_id = str(row["operation_id"])
            if op_id in wal_seq_by_op:
                self.mark_committed(op_id, wal_seq_by_op[op_id])
                reconciled.append(op_id)
        return reconciled

    def _index_wal_operations(self, store: RunStore) -> dict[str, int]:
        wal_seq_by_op: dict[str, int] = {}
        for event in store.read_events_after(0):
            op_id = _extract_wal_operation_id(event)
            if op_id is not None:
                wal_seq_by_op[op_id] = int(event["seq"])
        return wal_seq_by_op

    def get_wave_cache(self, task_digest: str) -> dict[str, Any] | None:
        """Return cached wave response JSON by digest, or None if not cached."""
        row = self._conn.execute(
            "SELECT response_json FROM wave_cache WHERE task_digest = ?",
            (task_digest,),
        ).fetchone()
        return _decode_json_object(row["response_json"]) if row is not None else None

    def put_wave_cache(self, task_digest: str, domain: int, stage: str, response: Mapping[str, Any]) -> None:
        """Persist a wave response once per task_digest (immutable first-write dedup)."""
        self._conn.execute(
            "INSERT OR IGNORE INTO wave_cache (task_digest, domain, stage, response_json, created_utc) "
            "VALUES (?, ?, ?, ?, ?)",
            (task_digest, domain, stage, _canonical_json(dict(response)), _utc_now_iso()),
        )

    def record_inbox_decision(self, decision: InboxDecision) -> None:
        """Persist an inbox decision idempotently by input_id."""
        self._conn.execute(
            "INSERT OR IGNORE INTO inbox_decisions "
            "(input_id, decision, effective_stage, input_sha256, projection_sha256, decided_utc) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                decision.input_id,
                decision.decision,
                decision.effective_stage,
                decision.input_sha256,
                decision.projection_sha256,
                _utc_now_iso(),
            ),
        )

    def has_inbox_decision(self, input_id: str) -> bool:
        """Return True when a decision for input_id has already been recorded."""
        row = self._conn.execute(
            "SELECT 1 FROM inbox_decisions WHERE input_id = ?",
            (input_id,),
        ).fetchone()
        return row is not None

    def enqueue_memory_intent(self, intent: MemoryIntent) -> None:
        """Enqueue an epistemic-memory intent idempotently by intent_id."""
        self._conn.execute(
            "INSERT OR IGNORE INTO memory_intents "
            "(intent_id, cluster_id, intent_kind, payload_json, applied) "
            "VALUES (?, ?, ?, ?, 0)",
            (intent.intent_id, intent.cluster_id, intent.intent_kind, _canonical_json(dict(intent.payload))),
        )

    def pending_memory_intents(self) -> list[MemoryIntent]:
        """Return unapplied memory intents in deterministic intent_id order."""
        rows = self._conn.execute(
            "SELECT * FROM memory_intents WHERE applied = 0 ORDER BY intent_id"
        ).fetchall()
        return [_row_to_memory_intent(row) for row in rows]

    def mark_memory_intent_applied(self, intent_id: str) -> None:
        """Mark one memory intent applied after replay."""
        cursor = self._conn.execute(
            "UPDATE memory_intents SET applied = 1 WHERE intent_id = ?",
            (intent_id,),
        )
        if cursor.rowcount == 0:
            raise ContractError(f"Unknown intent_id for mark_memory_intent_applied: {intent_id}")

    def release_orphaned_reservations(self) -> int:
        """Release RESERVED rows left behind by a crashed runner before the loop starts."""
        cursor = self._conn.execute(
            "UPDATE budget_reservations SET status = 'RELEASED', updated_utc = ? WHERE status = 'RESERVED'",
            (_utc_now_iso(),),
        )
        return int(cursor.rowcount)


def _validate_workspace_caps(workspace_caps: Mapping[str, float | int] | None) -> dict[str, float | int]:
    if not workspace_caps:
        return {}
    unknown = sorted(set(workspace_caps.keys()) - _VALID_RESERVATION_KEYS)
    if unknown:
        raise ContractError(f"Unsupported workspace budget cap key(s): {unknown}")
    validated: dict[str, float | int] = {}
    for key, raw_cap in workspace_caps.items():
        if key == "tokens":
            validated[key] = _require_non_negative_int(raw_cap, f"workspace_caps.{key}")
        else:
            validated[key] = _require_non_negative_float(raw_cap, f"workspace_caps.{key}")
    return validated


def _min_cap(policy_cap: float | int | None, workspace_cap: float | int | None) -> float | int | None:
    if policy_cap is None:
        return workspace_cap
    if workspace_cap is None:
        return policy_cap
    return min(policy_cap, workspace_cap)


def _validate_reservation_spec(spec: ReservationSpec) -> None:
    _require_non_negative_float(spec.usd, "spec.usd")
    _require_non_negative_float(spec.gpu_hours, "spec.gpu_hours")
    _require_non_negative_int(spec.tokens, "spec.tokens")
    _require_non_negative_float(spec.wall_sec, "spec.wall_sec")


def _validate_actual_usage(usage: ActualUsage) -> None:
    _require_non_negative_float(usage.usd, "usage.usd")
    _require_non_negative_float(usage.gpu_hours, "usage.gpu_hours")
    _require_non_negative_int(usage.tokens, "usage.tokens")
    _require_non_negative_float(usage.wall_sec, "usage.wall_sec")


class BudgetLedger:
    """Atomic pre-dispatch budget reservation, settlement, and reopen sub-cap ledger."""

    # clean-code-guard exception: caller contract specifies these 5 init parameters;
    # revisit trigger: wrap max_tokens_total/workspace_caps/reopen_subcaps into a BudgetConfig DTO.
    def __init__(
        self,
        journal: OperationJournal,
        policy: OuterPolicy,
        max_tokens_total: int | None = None,
        workspace_caps: Mapping[str, float | int] | None = None,
        reopen_subcaps: tuple[float, float] = (10.0, 1.0),
    ) -> None:
        self.journal = journal
        self.policy = policy
        self.max_tokens_total = (
            _require_non_negative_int(max_tokens_total, "max_tokens_total")
            if max_tokens_total is not None
            else None
        )
        self.workspace_caps = _validate_workspace_caps(workspace_caps)
        self.reopen_usd_cap = _require_non_negative_float(reopen_subcaps[0], "reopen_subcaps.usd")
        self.reopen_gpu_cap = _require_non_negative_float(reopen_subcaps[1], "reopen_subcaps.gpu_hours")

    def _effective_caps(self, is_full_scale: bool) -> dict[str, float | int | None]:
        policy_usd = self.policy.llm_cost_usd_full if is_full_scale else self.policy.llm_cost_usd_probe
        policy_gpu = self.policy.full_scale_gpu_hours_cap if is_full_scale else self.policy.probe_gpu_hours_cap
        policy_wall_sec = self.policy.cluster_wall_clock_hours * 3600.0
        return {
            "usd": _min_cap(policy_usd, self.workspace_caps.get("usd")),
            "gpu_hours": _min_cap(policy_gpu, self.workspace_caps.get("gpu_hours")),
            "tokens": _min_cap(self.max_tokens_total, self.workspace_caps.get("tokens")),
            "wall_sec": _min_cap(policy_wall_sec, self.workspace_caps.get("wall_sec")),
        }

    def _query_totals(self, conn: sqlite3.Connection) -> dict[str, Any]:
        row = conn.execute(_TOTALS_SQL).fetchone()
        return {
            "settled": {"usd": float(row["s_usd"]), "gpu_hours": float(row["s_gpu"]), "tokens": int(row["s_tok"]), "wall_sec": float(row["s_wall"])},
            "reserved": {"usd": float(row["r_usd"]), "gpu_hours": float(row["r_gpu"]), "tokens": int(row["r_tok"]), "wall_sec": float(row["r_wall"])},
            "reopen_committed": {"usd": float(row["ro_usd"]), "gpu_hours": float(row["ro_gpu"])},
            "active_reservations": int(row["active_count"]),
        }

    def _check_headroom(self, spec: ReservationSpec, totals: Mapping[str, Any]) -> None:
        caps = self._effective_caps(spec.is_full_scale)
        requested = {"usd": spec.usd, "gpu_hours": spec.gpu_hours, "tokens": spec.tokens, "wall_sec": spec.wall_sec}
        for dim in ("usd", "gpu_hours", "tokens", "wall_sec"):
            cap = caps[dim]
            if cap is None:
                continue
            committed = totals["settled"][dim] + totals["reserved"][dim]
            if requested[dim] > cap - committed:
                raise ContractError(
                    f"Insufficient {dim} budget for {spec.reservation_id}: "
                    f"need {requested[dim]}, remaining {cap - committed} (cap={cap})."
                )
        if spec.is_reopen_retreat:
            self._check_reopen_headroom(spec, totals["reopen_committed"])

    def _check_reopen_headroom(self, spec: ReservationSpec, reopen_committed: Mapping[str, float]) -> None:
        rem_usd = self.reopen_usd_cap - reopen_committed["usd"]
        if spec.usd > rem_usd:
            raise ContractError(
                f"Insufficient reopen_gate_4_5 usd sub-budget for {spec.reservation_id}: "
                f"need {spec.usd}, remaining {rem_usd} (subcap={self.reopen_usd_cap})."
            )
        rem_gpu = self.reopen_gpu_cap - reopen_committed["gpu_hours"]
        if spec.gpu_hours > rem_gpu:
            raise ContractError(
                f"Insufficient reopen_gate_4_5 gpu_hours sub-budget for {spec.reservation_id}: "
                f"need {spec.gpu_hours}, remaining {rem_gpu} (subcap={self.reopen_gpu_cap})."
            )

    def _insert_reservation_row(self, conn: sqlite3.Connection, spec: ReservationSpec) -> None:
        params = (
            spec.reservation_id,
            spec.operation_id,
            spec.scope,
            spec.usd,
            spec.gpu_hours,
            spec.tokens,
            _utc_now_iso(),
            spec.wall_sec,
            1 if spec.is_reopen_retreat else 0,
        )
        try:
            conn.execute(_INSERT_RESERVATION_SQL, params)
        except sqlite3.IntegrityError as exc:
            raise ContractError(f"Reservation already exists: {spec.reservation_id}") from exc

    def reserve(self, spec: ReservationSpec) -> str:
        """Atomically reserve worst-case budget before dispatching an operation."""
        _validate_reservation_spec(spec)
        with self.journal.write_transaction() as conn:
            self._check_headroom(spec, self._query_totals(conn))
            self._insert_reservation_row(conn, spec)
        return spec.reservation_id

    def settle(self, reservation_id: str, usage: ActualUsage) -> None:
        """Record actual usage on an active reservation and free unused headroom."""
        _validate_actual_usage(usage)
        cursor = self.journal.connection.execute(
            "UPDATE budget_reservations SET "
            "usd_settled = ?, gpu_hours_settled = ?, tokens_settled = ?, wall_sec_settled = ?, "
            "status = 'SETTLED', updated_utc = ? "
            "WHERE reservation_id = ? AND status = 'RESERVED'",
            (usage.usd, usage.gpu_hours, usage.tokens, usage.wall_sec, _utc_now_iso(), reservation_id),
        )
        if cursor.rowcount == 0:
            raise ContractError(f"Active reservation not found for settle: {reservation_id}")

    def release(self, reservation_id: str) -> None:
        """Release an unused active reservation after safe cancellation."""
        cursor = self.journal.connection.execute(
            "UPDATE budget_reservations SET status = 'RELEASED', updated_utc = ? "
            "WHERE reservation_id = ? AND status = 'RESERVED'",
            (_utc_now_iso(), reservation_id),
        )
        if cursor.rowcount == 0:
            raise ContractError(f"Active reservation not found for release: {reservation_id}")

    def summary(self) -> dict[str, Any]:
        """Return settled, active reserved, reopen sub-cap, and effective cap totals."""
        totals = self._query_totals(self.journal.connection)
        totals["effective_caps_probe"] = self._effective_caps(is_full_scale=False)
        totals["effective_caps_full"] = self._effective_caps(is_full_scale=True)
        totals["reopen_subcaps"] = {"usd": self.reopen_usd_cap, "gpu_hours": self.reopen_gpu_cap}
        return totals


@dataclass(frozen=True)
class ThreeClockWatchdog:
    """Tracks lease TTL, per-operation stall limit, and absolute hard deadline."""

    lease_ttl_seconds: float
    operation_stall_seconds: float
    hard_deadline_monotonic: float

    def check_deadlines(self, last_progress_monotonic: float, *, now_monotonic: float | None = None) -> str | None:
        """Return the violated deadline reason, or None while within bounds."""
        now = time.monotonic() if now_monotonic is None else now_monotonic
        if now >= self.hard_deadline_monotonic:
            return "hard_deadline_exceeded"
        if now - last_progress_monotonic >= self.operation_stall_seconds:
            return "operation_stalled"
        return None
