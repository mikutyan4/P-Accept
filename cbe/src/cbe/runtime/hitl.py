"""Human-in-the-loop controls, benchmark seal, cooperative interrupts, inbox, and firewall."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import signal
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from p_accept.proposal_gate import check_method_state_guard

from cbe.contracts import (
    _BANNED_WRITER_TOKENS_RE,
    ContractError,
    IsolationViolationError,
    ReconcileRequiredError,
    WriterTicket,
    validate_writer_ticket_firewall,
)
from cbe.enums import ExitCode, FsmState, OperatingMode, TicketKind
from cbe.primitives.probe_engine import _OPERATOR_LEAK_RE
from cbe.runtime.config import CheckpointRule, UnattendedPolicy, write_exit_status
from cbe.runtime.journal import InboxDecision, OperationJournal
from cbe.state.budgets import OuterPolicy
from cbe.state.fsm import CHECKPOINT_LEGAL_VERBS, apply_event_dict
from cbe.state.store import RunState, RunStore, atomic_write_json

_SEAL_FLAG_REL = Path("runtime") / "benchmark_sealed.flag"
_HUMAN_OPTIN_FLAG_REL = Path("runtime") / "human_inbox_opt_in.flag"
_PAUSE_REQUEST_REL = Path("runtime") / "pause.request"
_PARKED_REL = Path("runtime") / "parked.json"
_VAULT_REL = Path("runtime") / "vault" / "deferred_method_vault.jsonl"
_INBOX_SUBDIRS = ("incoming", "accepted", "rejected", "receipts")

_INPUT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_ENV_VAR_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
_SAFE_NOTE_CODE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")
_NEW_METHOD_RE = re.compile(
    r"\b(new architecture|propose[ds]? (?:a |an )?(?:method|loss|module|layer|algorithm|regularizer)|"
    r"novel (?:architecture|loss|module)|replace the baseline)\b",
    re.IGNORECASE,
)

_ENVELOPE_REQUIRED_KEYS = frozenset({"input_id", "kind", "payload"})
_ENVELOPE_ALLOWED_KEYS = frozenset({"input_id", "kind", "payload", "submitted_utc", "submitted_by"})
_FORBIDDEN_FREEFORM_KEYS = frozenset(
    {"instructions", "prompt", "free_text", "system_prompt", "raw_text", "message", "command_text"}
)
_CONTROL_ACTIONS = frozenset({"pause", "abort", "switch_cluster", "archive"})
_DIAGNOSTIC_CODES = frozenset(
    {
        "CHECK_SPLIT_OVERLAP",
        "VERIFY_SEED_INDEPENDENCE",
        "CHECK_PREPROCESSING_MATCH",
        "CHECK_DATA_LEAKAGE",
        "CHECK_METRIC_DIRECTION",
        "INSPECT_BASELINE_REPRO",
    }
)
_EDITORIAL_TICKET_KINDS = frozenset(
    {"clarity_only", "scope_narrowing_allowed", "proof_or_logic_fix", "visibility_recovery"}
)
_T3_ALLOWED_KEYS = frozenset(
    {"paper_ids", "venue_filters", "observation_O", "challenged_expectation_E", "scope_constraints"}
)

_KIND_SCHEMAS: dict[str, tuple[str, frozenset[str], frozenset[str]]] = {
    "control_command": ("T1", frozenset({"action"}), frozenset({"action"})),
    "environment_fix": ("T2", frozenset({"note_code"}), frozenset({"allowed_env_keys", "config_overrides", "note_code"})),
    "domain_prior": ("T3", frozenset(), _T3_ALLOWED_KEYS),
    "literature_hint": ("T3", frozenset(), _T3_ALLOWED_KEYS),
    "search_focus": ("T3", frozenset(), _T3_ALLOWED_KEYS),
    "hypothesis_hint": (
        "T4",
        frozenset({"claim_id"}),
        frozenset({"claim_id", "metric", "delta", "h0_confounder", "h1_consensus", "h2_alternative"}),
    ),
    "diagnostic_hint": ("T4", frozenset({"diagnostic_code"}), frozenset({"diagnostic_code", "probe_id", "artifact_refs"})),
    "operator_proposal": (
        "T5",
        frozenset({"operator_token", "placebo_token", "structural_change_summary"}),
        frozenset(
            {
                "operator_token",
                "placebo_token",
                "structural_change_summary",
                "bounded_scalar_param",
                "allowed_code_paths",
            }
        ),
    ),
    "scope_change_request": (
        "T6",
        frozenset({"claim_id", "rationale_code"}),
        frozenset({"claim_id", "datasets", "regimes", "rationale_code"}),
    ),
    "checkpoint_decision": (
        "T6",
        frozenset({"checkpoint", "action", "reason", "signed_by"}),
        frozenset({"checkpoint", "action", "reason", "signed_by"}),
    ),
    "editorial_hint": (
        "T7",
        frozenset({"claim_id", "span", "ticket_kind", "closure_criterion"}),
        frozenset({"claim_id", "span", "ticket_kind", "closure_criterion"}),
    ),
}

_WAIT_STATES = frozenset({FsmState.WAIT_HUMAN, FsmState.WAIT_WORKER, FsmState.RECONCILE})
_TERMINAL_OR_DRIFT_STATES = frozenset(
    {
        FsmState.CONTRACT_DRIFT_HALT,
        FsmState.T_DIAGNOSTIC_NOTE,
        FsmState.T_EXHAUSTED,
        FsmState.T_COMPLETED_SEALED,
    }
)
_PRE_PROBE_STATES = frozenset(
    {
        FsmState.S0_INIT,
        FsmState.S1_EXTRACT,
        FsmState.S2_PORTFOLIO_SELECT,
        FsmState.S3_GATE_1_5_PREP,
        FsmState.S4_GATE_1_5_EVAL,
    }
)
_PROBE_EARLY_STATES = frozenset(
    {FsmState.S5_SYNTHESIZE, FsmState.S6_S0_FLIGHT_CHECK, FsmState.S7_OBSERVE}
)
_PROBE_LATE_STATES = frozenset({FsmState.S8_COMPRESS, FsmState.S9_VERIFY_Y_NEW})
_PROBE_VERIFY_STATES = _PROBE_EARLY_STATES | _PROBE_LATE_STATES
_QUARANTINE_METHOD_STATES = _PRE_PROBE_STATES | _PROBE_VERIFY_STATES | frozenset({FsmState.S11A_DIAG_NOTE})
_POST_PROBE_SCALE_STATES = frozenset(
    {
        FsmState.S12_CONTRACT_LOCK,
        FsmState.S13_ARIS_SCALE,
        FsmState.S14_DRAFT_AND_AUDIT,
        FsmState.S15_GAP_ROUTER,
        FsmState.S16_SCIENCE_FREEZE,
    }
)
_SEALED_OR_TERMINAL_STATES = frozenset({FsmState.S17_SEALED_EVAL}) | _TERMINAL_OR_DRIFT_STATES


@dataclass(frozen=True)
class ValidatedEnvelope:
    """Closed-schema human input envelope accepted past the inbox syntax boundary."""

    input_id: str
    kind: str
    type_group: str
    payload: Mapping[str, Any]
    submitted_utc: str | None = None
    submitted_by: str | None = None


@dataclass(frozen=True)
class FirewallVerdict:
    """Phase-firewall routing decision for one validated inbox envelope."""

    decision: str
    reason: str
    effective_stage: FsmState
    directive: str | None = None
    sanitized_projection: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class DrainOutcome:
    """Receipt summary returned for each inbox file processed at a safe point."""

    input_id: str
    kind: str
    decision: str
    effective_stage: str
    reason: str
    directive: str | None = None
    vault_sha256: str | None = None
    receipt_path: str | None = None


@dataclass(frozen=True)
class CheckpointGuardEvidence:
    """Verified preconditions gating unattended overrides at H1-H4."""

    registered_probe_valid: bool = False
    replication_and_mdl_and_ynew_valid: bool = False
    budget_sufficient: bool = False
    freeze_verified: bool = False
    non_standard_aris_pin: bool = False
    auto_seal_explicit: bool = False
    budget_exhausted_or_drift: bool = False
    benchmark_sealed: bool = False


@dataclass(frozen=True)
class CheckpointResolution:
    """Outcome of evaluating an unattended timeout policy while at WAIT_HUMAN."""

    action: str | None
    should_park_exit_10: bool
    reason: str
    checkpoint: str | None = None
    signed_by: str | None = None
    event_type: str | None = None
    payload: Mapping[str, Any] | None = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(dict(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _fsync_dir(directory: Path) -> None:
    dir_fd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _parse_json_mapping_bytes(raw_bytes: bytes, source_label: str) -> Mapping[str, Any]:
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"Malformed JSON file at {source_label}: {exc}") from exc
    if not isinstance(parsed, Mapping):
        raise ContractError(f"Expected JSON object at {source_label}.")
    return parsed


def _check_finite_json(value: Any, location: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ContractError(f"Non-finite float at {location}: {value!r}")
    if isinstance(value, Mapping):
        for key, entry in value.items():
            _check_finite_json(entry, f"{location}.{key}")
    elif isinstance(value, (list, tuple)):
        for idx, entry in enumerate(value):
            _check_finite_json(entry, f"{location}[{idx}]")


def _extract_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        items: list[str] = []
        for entry in value.values():
            items.extend(_extract_strings(entry))
        return items
    if isinstance(value, (list, tuple)):
        items = []
        for entry in value:
            items.extend(_extract_strings(entry))
        return items
    return []


def resolve_effective_stage(state: RunState) -> FsmState:
    """Resolve the underlying pipeline stage when paused in WAIT_* or RECONCILE."""
    if state.fsm_state in _WAIT_STATES and state.return_state is not None:
        return state.return_state
    return state.fsm_state


def _events_mark_benchmark_sealed(events_path: Path) -> bool:
    if not events_path.is_file():
        return False
    for raw_line in events_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            event = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ReconcileRequiredError(f"Corrupt JSON line in events ledger {events_path}: {exc}") from exc
        if isinstance(event, Mapping) and event.get("event_type") == "RUN_INITIALIZED":
            payload = event.get("payload")
            if isinstance(payload, Mapping) and payload.get("benchmark_sealed") is True:
                return True
    return False


def is_benchmark_sealed(run_dir: Path, state: RunState) -> bool:
    """Return True when the run carries a sealed benchmark flag or init event."""
    if (run_dir / _SEAL_FLAG_REL).exists():
        return True
    if _events_mark_benchmark_sealed(run_dir / "events.jsonl"):
        return True
    return False


def _dir_has_entries(path: Path) -> bool:
    if not path.exists():
        return False
    return any(path.iterdir())


def _verify_sealed_dirs_absent_or_empty(run_dir: Path) -> None:
    for rel_dir in (Path("inbox"), Path("runtime") / "vault"):
        target = run_dir / rel_dir
        if target.exists() and any(item.is_file() for item in target.rglob("*")):
            raise IsolationViolationError(f"Benchmark-sealed run forbids files under {rel_dir}.")
        if _dir_has_entries(target):
            non_empty = [p for p in target.iterdir() if not p.is_dir() or _dir_has_entries(p)]
            if non_empty:
                raise IsolationViolationError(f"Benchmark-sealed run requires empty/absent {rel_dir}.")


def assert_human_controls_allowed(run_dir: Path, state: RunState) -> None:
    """Block all human inbox/vault operations on sealed benchmarks or unopted autonomous runs."""
    if is_benchmark_sealed(run_dir, state):
        _verify_sealed_dirs_absent_or_empty(run_dir)
        raise IsolationViolationError("Human controls are forbidden on benchmark_sealed runs.")
    if state.mode is OperatingMode.BOUNDED_AUTONOMOUS and not (run_dir / _HUMAN_OPTIN_FLAG_REL).is_file():
        raise IsolationViolationError(
            "BOUNDED_AUTONOMOUS run forbids human inbox without explicit non-benchmark opt-in flag."
        )


def _read_pause_force_now(pause_path: Path) -> bool:
    try:
        parsed = json.loads(pause_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return False
    return isinstance(parsed, Mapping) and parsed.get("force_now") is True


def _write_park_artifacts(
    run_dir: Path,
    state: RunState,
    reason: str,
    active_operation_id: str | None,
) -> Path:
    effective_stage = resolve_effective_stage(state)
    parked_path = run_dir / _PARKED_REL
    parked_payload = {
        "reason": reason,
        "fsm_state": state.fsm_state.value,
        "effective_stage": effective_stage.value,
        "pending_checkpoint": state.pending_checkpoint,
        "active_operation_id": active_operation_id,
        "parked_utc": _utc_now_iso(),
    }
    atomic_write_json(parked_path, parked_payload)
    write_exit_status(
        run_dir,
        int(ExitCode.BUDGET_OR_INFRA_PAUSED),
        "USER_PAUSED",
        details=parked_payload,
        event_seq=state.last_seq,
    )
    return parked_path


class InterruptController:
    """Two-stage cooperative signal handler performing zero I/O inside signal delivery."""

    def __init__(self) -> None:
        self.interrupt_count: int = 0
        self.last_signal: int | None = None
        self._previous_handlers: dict[int, Any] = {}

    def _on_signal(self, signum: int, _frame: Any) -> None:
        # Signal handlers must stay async-signal-safe: atomic counter update only.
        self.interrupt_count += 1
        self.last_signal = signum

    def install(self) -> None:
        """Install SIGINT and SIGTERM handlers, saving originals for restoration."""
        for sig in (signal.SIGINT, signal.SIGTERM):
            if sig not in self._previous_handlers:
                self._previous_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, self._on_signal)

    def restore(self) -> None:
        """Restore prior signal handlers installed before this controller."""
        for sig, prev in list(self._previous_handlers.items()):
            signal.signal(sig, prev)
            del self._previous_handlers[sig]

    def __enter__(self) -> InterruptController:
        self.install()
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self.restore()

    @staticmethod
    def request_pause_file(run_dir: Path, *, reason: str, force_now: bool = False) -> Path:
        """Atomically publish runtime/pause.request for cooperative safe-point parking."""
        if not reason.strip():
            raise ContractError("Pause request reason must be non-empty.")
        target = run_dir / _PAUSE_REQUEST_REL
        atomic_write_json(
            target,
            {"reason": reason.strip(), "force_now": bool(force_now), "requested_utc": _utc_now_iso()},
        )
        return target

    @staticmethod
    def clear_pause_request(run_dir: Path) -> None:
        """Remove any pending pause.request file if present."""
        (run_dir / _PAUSE_REQUEST_REL).unlink(missing_ok=True)

    def should_park_safely(self, run_dir: Path) -> bool:
        """Return True on first interrupt signal or when pause.request exists."""
        return self.interrupt_count >= 1 or (run_dir / _PAUSE_REQUEST_REL).is_file()

    def should_force_cancel(self, run_dir: Path) -> bool:
        """Return True on second interrupt signal or pause.request with force_now=True."""
        return self.interrupt_count >= 2 or _read_pause_force_now(run_dir / _PAUSE_REQUEST_REL)

    # clean-code-guard exception: caller contract specifies these 5 parameters;
    # revisit trigger: bundle reason/active_operation_id into a ParkRequest dataclass.
    @staticmethod
    def park_run_safely(
        run_dir: Path,
        state: RunState,
        *,
        store: RunStore,
        reason: str,
        active_operation_id: str | None = None,
    ) -> Path:
        """Persist parked.json, exit_status(5, USER_PAUSED), and AUDIT_NOTE keeping fsm_state intact."""
        if not reason.strip():
            raise ContractError("Park reason must be non-empty.")
        effective_stage = resolve_effective_stage(state)
        parked_path = _write_park_artifacts(run_dir, state, reason.strip(), active_operation_id)
        policy = OuterPolicy()
        audit_payload = {
            "kind": "runtime_parked",
            "reason": reason.strip(),
            "effective_stage": effective_stage.value,
            "active_operation_id": active_operation_id,
        }
        store.commit_event("AUDIT_NOTE", audit_payload, lambda s, ev: apply_event_dict(s, ev, policy))
        return parked_path


def _validate_environment_fix_payload(payload: Mapping[str, Any]) -> None:
    note_code = payload.get("note_code")
    if not isinstance(note_code, str) or not _SAFE_NOTE_CODE_RE.match(note_code):
        raise ContractError("Illegal environment_fix note_code format.")
    env_keys = payload.get("allowed_env_keys")
    if env_keys is not None:
        if not isinstance(env_keys, list) or not all(
            isinstance(key, str) and _ENV_VAR_NAME_RE.match(key) for key in env_keys
        ):
            raise ContractError("Illegal environment_fix allowed_env_keys.")
    overrides = payload.get("config_overrides")
    if overrides is not None:
        if not isinstance(overrides, dict) or not all(
            isinstance(key, str) and key and isinstance(val, (str, int, float, bool))
            for key, val in overrides.items()
        ):
            raise ContractError("Illegal environment_fix config_overrides.")


def _validate_kind_payload(kind: str, payload: Mapping[str, Any]) -> None:
    if kind == "environment_fix":
        _validate_environment_fix_payload(payload)
        return
    if kind == "control_command" and payload.get("action") not in _CONTROL_ACTIONS:
        raise ContractError("Illegal control_command action.")
    if kind == "diagnostic_hint" and payload.get("diagnostic_code") not in _DIAGNOSTIC_CODES:
        raise ContractError("Illegal diagnostic_hint diagnostic_code.")
    if kind == "editorial_hint" and payload.get("ticket_kind") not in _EDITORIAL_TICKET_KINDS:
        raise ContractError("Illegal editorial_hint ticket_kind.")
    if kind == "checkpoint_decision":
        checkpoint = payload.get("checkpoint")
        action = payload.get("action")
        legal = CHECKPOINT_LEGAL_VERBS.get(str(checkpoint))
        if legal is None or action not in legal:
            raise ContractError("Illegal checkpoint_decision.")


def _validate_envelope_header(envelope: Mapping[str, Any]) -> tuple[str, str, Mapping[str, Any]]:
    _check_finite_json(envelope, "envelope")
    unknown_top = sorted(set(envelope.keys()) - _ENVELOPE_ALLOWED_KEYS)
    missing_top = sorted(_ENVELOPE_REQUIRED_KEYS - set(envelope.keys()))
    if unknown_top or missing_top:
        raise ContractError(f"Envelope key mismatch: missing={missing_top}, unknown={unknown_top}.")
    input_id, kind, payload = envelope["input_id"], envelope["kind"], envelope["payload"]
    if not isinstance(input_id, str) or not _INPUT_ID_RE.match(input_id):
        raise ContractError(f"Invalid inbox input_id: {input_id!r}.")
    if not isinstance(kind, str) or kind not in _KIND_SCHEMAS:
        raise ContractError(f"Unsupported inbox kind: {kind!r}.")
    if not isinstance(payload, Mapping):
        raise ContractError("Envelope payload must be a JSON object.")
    return input_id, kind, payload


def _validate_payload_keys(kind: str, payload: Mapping[str, Any]) -> str:
    type_group, required_keys, allowed_keys = _KIND_SCHEMAS[kind]
    forbidden = sorted(set(payload.keys()) & _FORBIDDEN_FREEFORM_KEYS)
    if forbidden:
        raise ContractError(f"Free-form key(s) forbidden in {kind} payload: {forbidden}.")
    unknown = sorted(set(payload.keys()) - allowed_keys)
    missing = sorted(required_keys - set(payload.keys()))
    if unknown or missing:
        raise ContractError(f"Payload key mismatch for {kind}: missing={missing}, unknown={unknown}.")
    _validate_kind_payload(kind, payload)
    return type_group


def validate_human_envelope(envelope: Mapping[str, Any]) -> ValidatedEnvelope:
    """Strictly validate closed-schema JSON envelope and reject free-form prompt keys."""
    if not isinstance(envelope, Mapping):
        raise ContractError("Human inbox envelope must be a JSON object.")
    input_id, kind, payload = _validate_envelope_header(envelope)
    type_group = _validate_payload_keys(kind, payload)
    return ValidatedEnvelope(
        input_id=input_id,
        kind=kind,
        type_group=type_group,
        payload=dict(payload),
        submitted_utc=str(envelope["submitted_utc"]) if envelope.get("submitted_utc") is not None else None,
        submitted_by=str(envelope["submitted_by"]) if envelope.get("submitted_by") is not None else None,
    )


def detect_method_leak(payload: Mapping[str, Any]) -> bool:
    """Detect proposed method/operator text combining probe, regex, and proposal_gate checks."""
    text_fragments = _extract_strings(payload)
    joined = " ".join(text_fragments)
    if _OPERATOR_LEAK_RE.search(joined) or _NEW_METHOD_RE.search(joined):
        return True
    synthetic_ledger = {
        "method": {"state": "locked_pre_method"},
        "claims": [{"id": f"inp_{idx}", "statement": frag} for idx, frag in enumerate(text_fragments)],
    }
    return bool(check_method_state_guard(synthetic_ledger))


def _append_vault_record(run_dir: Path, entry: Mapping[str, Any]) -> str:
    vault_path = run_dir / _VAULT_REL
    vault_path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(vault_path.parent, 0o700)
    encoded = (_canonical_json(entry) + "\n").encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()
    flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY
    file_fd = os.open(str(vault_path), flags, 0o600)
    try:
        os.write(file_fd, encoded)
        os.fsync(file_fd)
    finally:
        os.close(file_fd)
    _fsync_dir(vault_path.parent)
    return digest


def unlock_deferred_method_vault(run_dir: Path, state: RunState) -> list[dict[str, Any]]:
    """Read quarantined method proposals ONLY while actively in S9_5_M2M_PREP."""
    if is_benchmark_sealed(run_dir, state):
        raise IsolationViolationError("Deferred method vault is forbidden on benchmark_sealed runs.")
    if state.fsm_state is not FsmState.S9_5_M2M_PREP:
        raise IsolationViolationError(
            f"Deferred method vault may only unlock in S9_5_M2M_PREP, got {state.fsm_state.value}."
        )
    vault_path = run_dir / _VAULT_REL
    if not vault_path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for raw_line in vault_path.read_text(encoding="utf-8").splitlines():
        if raw_line.strip():
            entries.append(dict(json.loads(raw_line)))
    return entries


def _ensure_inbox_layout(run_dir: Path) -> dict[str, Path]:
    inbox_root = run_dir / "inbox"
    paths = {name: inbox_root / name for name in _INBOX_SUBDIRS}
    for subdir in paths.values():
        subdir.mkdir(parents=True, exist_ok=True)
    return paths


def _check_no_existing_id(paths: Mapping[str, Path], input_id: str) -> None:
    filename = f"{input_id}.json"
    for bucket in ("incoming", "accepted", "rejected"):
        if (paths[bucket] / filename).exists():
            raise ContractError(f"Duplicate inbox input_id already exists in {bucket}: {input_id}.")


def _publish_no_clobber(target_dir: Path, target_name: str, encoded: bytes) -> Path:
    target_path = target_dir / target_name
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=target_dir, suffix=".tmp", delete=False) as tmp_file:
            temp_path = Path(tmp_file.name)
            os.chmod(temp_path, 0o600)
            tmp_file.write(encoded)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        try:
            # os.link guarantees atomic no-clobber publication on POSIX filesystems.
            os.link(temp_path, target_path)
        except FileExistsError as exc:
            raise ContractError(f"Duplicate inbox input_id race detected: {target_name}.") from exc
        temp_path.unlink()
        temp_path = None
        _fsync_dir(target_dir)
        return target_path
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


class HumanInbox:
    """Atomic, closed-schema human inbox backed by POSIX hard-link no-clobber publish."""

    @staticmethod
    def enqueue_human_input(run_dir: Path, envelope: Mapping[str, Any], *, state: RunState) -> Path:
        """Validate and atomically publish one human envelope into inbox/incoming/."""
        assert_human_controls_allowed(run_dir, state)
        validated = validate_human_envelope(envelope)
        paths = _ensure_inbox_layout(run_dir)
        _check_no_existing_id(paths, validated.input_id)
        encoded = (json.dumps(dict(envelope), indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        return _publish_no_clobber(paths["incoming"], f"{validated.input_id}.json", encoded)


def _reject_verdict(stage: FsmState, reason: str) -> FirewallVerdict:
    return FirewallVerdict(decision="REJECTED", reason=reason, effective_stage=stage)


def _accept_verdict(
    env: ValidatedEnvelope,
    stage: FsmState,
    reason: str,
    directive: str | None = None,
) -> FirewallVerdict:
    return FirewallVerdict(
        decision="ACCEPTED",
        reason=reason,
        effective_stage=stage,
        directive=directive,
        sanitized_projection={"input_id": env.input_id, "kind": env.kind, "payload": dict(env.payload)},
    )


def _evaluate_method_gate(env: ValidatedEnvelope, stage: FsmState) -> FirewallVerdict | None:
    if env.type_group == "T5":
        if stage in _QUARANTINE_METHOD_STATES:
            return FirewallVerdict(
                decision="QUARANTINED_DEFERRED",
                reason="method_proposal_quarantined_pre_s9_5",
                effective_stage=stage,
            )
        if stage is FsmState.S9_5_M2M_PREP:
            return _accept_verdict(env, stage, "method_proposal_unlocked_s9_5")
        return _reject_verdict(stage, "method_proposal_closed_in_stage")
    if stage in _QUARANTINE_METHOD_STATES and detect_method_leak(env.payload):
        return FirewallVerdict(
            decision="QUARANTINED_DEFERRED",
            reason="method_leak_detected_pre_s9_5",
            effective_stage=stage,
        )
    return None


def _evaluate_t3(env: ValidatedEnvelope, stage: FsmState) -> FirewallVerdict:
    if stage in _PRE_PROBE_STATES:
        return _accept_verdict(env, stage, "t3_accepted_pre_probe")
    if stage in _PROBE_LATE_STATES:
        return _accept_verdict(env, stage, "t3_accepted_m2_ynew_candidate")
    return _reject_verdict(stage, "t3_blocked_in_stage")


def _evaluate_t4(env: ValidatedEnvelope, stage: FsmState) -> FirewallVerdict:
    if stage in _PRE_PROBE_STATES:
        return _accept_verdict(env, stage, "t4_accepted_pre_probe")
    if stage in _PROBE_VERIFY_STATES:
        if env.kind == "diagnostic_hint":
            return _accept_verdict(env, stage, "diagnostic_hint_accepted")
        return _reject_verdict(stage, "hypothesis_hint_mutation_blocked_in_s5_s9")
    return _reject_verdict(stage, "t4_blocked_in_stage")


def _evaluate_t6(env: ValidatedEnvelope, state: RunState, stage: FsmState) -> FirewallVerdict:
    if env.kind == "checkpoint_decision":
        is_matching = (
            state.fsm_state is FsmState.WAIT_HUMAN
            and env.payload["checkpoint"] == state.pending_checkpoint
        )
        if is_matching:
            return _accept_verdict(env, stage, "checkpoint_decision_accepted")
        return _reject_verdict(stage, "checkpoint_decision_mismatch")
    if state.fsm_state in _WAIT_STATES:
        return _reject_verdict(stage, "nested_pause_rejected_while_in_wait_state")
    if stage is FsmState.S16_SCIENCE_FREEZE:
        return _accept_verdict(env, stage, "scope_change_requests_h3_pause", directive="PAUSE_FOR_HUMAN(H3)")
    if stage in _POST_PROBE_SCALE_STATES:
        return _accept_verdict(env, stage, "scope_change_reopens_gate_4_5", directive="reopen_gate_4_5")
    return _reject_verdict(stage, "scope_change_blocked_in_stage")


def _evaluate_t7(env: ValidatedEnvelope, stage: FsmState) -> FirewallVerdict:
    if stage not in _POST_PROBE_SCALE_STATES:
        return _reject_verdict(stage, "editorial_hint_blocked_outside_s12_s16")
    raw_kind = str(env.payload["ticket_kind"])
    claim_id = str(env.payload["claim_id"])
    span = str(env.payload["span"])
    closure = str(env.payload["closure_criterion"])
    if raw_kind == "visibility_recovery":
        serialized = f"{claim_id} {span} {closure}"
        if _BANNED_WRITER_TOKENS_RE.search(serialized):
            return _reject_verdict(stage, "writer_ticket_firewall_blocked")
        return _accept_verdict(env, stage, "visibility_editorial_hint_accepted")
    ticket = WriterTicket(TicketKind(raw_kind), claim_id, span, closure)
    try:
        validate_writer_ticket_firewall(ticket)
    except IsolationViolationError:
        return _reject_verdict(stage, "writer_ticket_firewall_blocked")
    return _accept_verdict(env, stage, "editorial_hint_accepted")


class PhaseFirewall:
    """7-type by 4-zone epistemic firewall preventing pre-M2M and post-freeze leakage."""

    def evaluate(self, envelope: ValidatedEnvelope, state: RunState) -> FirewallVerdict:
        """Classify one validated envelope against the state's resolved effective stage."""
        stage = resolve_effective_stage(state)
        if stage in _TERMINAL_OR_DRIFT_STATES:
            return _reject_verdict(stage, "terminal_or_drift_state_rejects_all")
        if envelope.type_group == "T1":
            return _accept_verdict(envelope, stage, "control_command_accepted")
        if stage in _SEALED_OR_TERMINAL_STATES:
            return _reject_verdict(stage, "sealed_eval_rejects_non_control_input")
        method_verdict = _evaluate_method_gate(envelope, stage)
        if method_verdict is not None:
            return method_verdict
        if envelope.type_group == "T2":
            return _accept_verdict(envelope, stage, "environment_fix_accepted")
        if envelope.type_group == "T3":
            return _evaluate_t3(envelope, stage)
        if envelope.type_group == "T4":
            return _evaluate_t4(envelope, stage)
        if envelope.type_group == "T6":
            return _evaluate_t6(envelope, state, stage)
        return _evaluate_t7(envelope, stage)


def _move_envelope(src_path: Path, dest_dir: Path) -> None:
    os.replace(src_path, dest_dir / src_path.name)
    _fsync_dir(dest_dir)
    _fsync_dir(src_path.parent)


def _write_receipt(receipts_dir: Path, outcome: DrainOutcome) -> str:
    receipt_path = receipts_dir / f"{outcome.input_id}.json"
    atomic_write_json(
        receipt_path,
        {
            "input_id": outcome.input_id,
            "kind": outcome.kind,
            "decision": outcome.decision,
            "effective_stage": outcome.effective_stage,
            "reason": outcome.reason,
            "directive": outcome.directive,
            "vault_sha256": outcome.vault_sha256,
            "recorded_utc": _utc_now_iso(),
        },
    )
    return str(receipt_path)


def _commit_inbox_audit(store: RunStore, audit_payload: Mapping[str, Any], policy: OuterPolicy) -> None:
    store.commit_event("AUDIT_NOTE", audit_payload, lambda s, ev: apply_event_dict(s, ev, policy))


@dataclass(frozen=True)
class _DrainDeps:
    run_dir: Path
    state: RunState
    store: RunStore
    journal: OperationJournal
    policy: OuterPolicy
    paths: Mapping[str, Path]


def _handle_quarantined_item(
    deps: _DrainDeps, env: ValidatedEnvelope, verdict: FirewallVerdict, input_sha: str
) -> str:
    vault_entry = {
        "input_id": env.input_id,
        "kind": env.kind,
        "effective_stage": verdict.effective_stage.value,
        "payload": dict(env.payload),
        "quarantined_utc": _utc_now_iso(),
    }
    vault_sha = _append_vault_record(deps.run_dir, vault_entry)
    deps.journal.record_inbox_decision(
        InboxDecision(env.input_id, verdict.decision, verdict.effective_stage.value, input_sha, vault_sha)
    )
    # Zero plaintext payload enters events.jsonl before S9_5_M2M_PREP.
    audit = {
        "kind": "human_input_decision",
        "input_id": env.input_id,
        "input_kind": env.kind,
        "decision": "quarantined_deferred",
        "vault_sha256": vault_sha,
    }
    _commit_inbox_audit(deps.store, audit, deps.policy)
    return vault_sha


def _standard_audit_payload(
    env: ValidatedEnvelope, verdict: FirewallVerdict, projection_sha: str
) -> dict[str, Any]:
    return {
        "kind": "human_input_decision",
        "input_id": env.input_id,
        "input_kind": env.kind,
        "decision": verdict.decision.lower(),
        "effective_stage": verdict.effective_stage.value,
        "reason": verdict.reason,
        "directive": verdict.directive,
        "projection_sha256": projection_sha,
    }


def _handle_standard_item(
    deps: _DrainDeps, env: ValidatedEnvelope, verdict: FirewallVerdict, input_sha: str
) -> str:
    projection = verdict.sanitized_projection or {
        "input_id": env.input_id,
        "kind": env.kind,
        "decision": verdict.decision,
        "reason": verdict.reason,
        "effective_stage": verdict.effective_stage.value,
    }
    projection_sha = deps.store.put_artifact(_canonical_json(projection).encode("utf-8"))
    deps.journal.record_inbox_decision(
        InboxDecision(env.input_id, verdict.decision, verdict.effective_stage.value, input_sha, projection_sha)
    )
    audit = _standard_audit_payload(env, verdict, projection_sha)
    deps.store.commit_event("AUDIT_NOTE", audit, lambda s, ev: apply_event_dict(s, ev, deps.policy))
    return projection_sha


def _classify_envelope_error(exc: ContractError) -> str:
    msg = str(exc)
    if "Malformed JSON" in msg or "Expected JSON object" in msg:
        return "malformed_json"
    if "key mismatch" in msg.lower() or "Free-form key" in msg:
        return "schema_key_mismatch"
    if "Illegal " in msg or "Unsupported inbox kind" in msg:
        return "invalid_enum_value"
    return "invalid_envelope"


def _reject_malformed_file(deps: _DrainDeps, src_path: Path, raw_bytes: bytes, error_code: str) -> DrainOutcome:
    input_sha = hashlib.sha256(raw_bytes).hexdigest()
    input_id = src_path.stem if _INPUT_ID_RE.match(src_path.stem) else f"invalid-{input_sha[:16]}"
    stage = resolve_effective_stage(deps.state).value
    redacted = {"input_id": input_id, "decision": "REJECTED", "reason": error_code, "input_sha256": input_sha}
    projection_sha = deps.store.put_artifact(_canonical_json(redacted).encode("utf-8"))
    deps.journal.record_inbox_decision(InboxDecision(input_id, "REJECTED", stage, input_sha, projection_sha))
    audit = {**redacted, "kind": "human_input_decision", "input_kind": "invalid", "decision": "rejected"}
    _commit_inbox_audit(deps.store, audit, deps.policy)
    os.replace(src_path, deps.paths["rejected"] / f"{input_id}.json")
    _fsync_dir(deps.paths["rejected"])
    _fsync_dir(src_path.parent)
    base = DrainOutcome(input_id=input_id, kind="invalid", decision="REJECTED", effective_stage=stage, reason=error_code)
    return DrainOutcome(**{**base.__dict__, "receipt_path": _write_receipt(deps.paths["receipts"], base)})


def _write_quarantine_tombstone(
    deps: _DrainDeps, src_path: Path, input_id: str, vault_sha: str
) -> None:
    tombstone = {
        "input_id": input_id,
        "decision": "QUARANTINED_DEFERRED",
        "vault_sha256": vault_sha,
    }
    atomic_write_json(deps.paths["rejected"] / f"{input_id}.json", tombstone)
    src_path.unlink(missing_ok=True)
    _fsync_dir(src_path.parent)


def _finalize_outcome(
    deps: _DrainDeps, src_path: Path, env: ValidatedEnvelope, verdict: FirewallVerdict
) -> DrainOutcome:
    dest_dir = deps.paths["accepted"] if verdict.decision == "ACCEPTED" else deps.paths["rejected"]
    _move_envelope(src_path, dest_dir)
    return DrainOutcome(
        input_id=env.input_id,
        kind=env.kind,
        decision=verdict.decision,
        effective_stage=verdict.effective_stage.value,
        reason=verdict.reason,
        directive=verdict.directive,
    )


def _apply_firewall_verdict(
    deps: _DrainDeps, src_path: Path, env: ValidatedEnvelope, input_sha: str
) -> DrainOutcome:
    verdict = PhaseFirewall().evaluate(env, deps.state)
    if verdict.decision == "QUARANTINED_DEFERRED":
        vault_sha = _handle_quarantined_item(deps, env, verdict, input_sha)
        _write_quarantine_tombstone(deps, src_path, env.input_id, vault_sha)
        return DrainOutcome(
            env.input_id, env.kind, verdict.decision, verdict.effective_stage.value,
            verdict.reason, verdict.directive, vault_sha,
        )
    _handle_standard_item(deps, env, verdict, input_sha)
    return _finalize_outcome(deps, src_path, env, verdict)


def _drain_single_file(deps: _DrainDeps, src_path: Path) -> DrainOutcome | None:
    raw_bytes = src_path.read_bytes()
    input_sha = hashlib.sha256(raw_bytes).hexdigest()
    safe_stem = src_path.stem if _INPUT_ID_RE.match(src_path.stem) else f"invalid-{input_sha[:16]}"
    try:
        env = validate_human_envelope(_parse_json_mapping_bytes(raw_bytes, safe_stem))
    except ContractError as exc:
        if deps.journal.has_inbox_decision(safe_stem):
            return None
        return _reject_malformed_file(deps, src_path, raw_bytes, _classify_envelope_error(exc))
    if deps.journal.has_inbox_decision(env.input_id):
        return None
    base = _apply_firewall_verdict(deps, src_path, env, input_sha)
    return DrainOutcome(**{**base.__dict__, "receipt_path": _write_receipt(deps.paths["receipts"], base)})


# clean-code-guard exception: caller contract specifies these 5 parameters;
# revisit trigger: replace store/journal/policy with a RuntimeServices dataclass.
def drain_inbox_at_safe_point(
    run_dir: Path,
    state: RunState,
    *,
    store: RunStore,
    journal: OperationJournal,
    policy: OuterPolicy,
) -> list[DrainOutcome]:
    """Snapshot sorted inbox/incoming/*.json, apply PhaseFirewall, audit, and issue receipts."""
    assert_human_controls_allowed(run_dir, state)
    incoming_dir = run_dir / "inbox" / "incoming"
    if not incoming_dir.is_dir():
        return []
    paths = _ensure_inbox_layout(run_dir)
    deps = _DrainDeps(run_dir, state, store, journal, policy, paths)
    outcomes: list[DrainOutcome] = []
    for src_path in sorted(incoming_dir.glob("*.json")):
        outcome = _drain_single_file(deps, src_path)
        if outcome is not None:
            outcomes.append(outcome)
    return outcomes


def _override_resolution(
    checkpoint: str,
    action: str,
    auth_id: str,
    reason: str,
) -> CheckpointResolution:
    signed_by = f"policy:{auth_id}"
    return CheckpointResolution(
        action=action,
        should_park_exit_10=False,
        reason=reason,
        checkpoint=checkpoint,
        signed_by=signed_by,
        event_type="HUMAN_OVERRIDE",
        payload={"checkpoint": checkpoint, "action": action, "reason": reason, "signed_by": signed_by},
    )


def _park_resolution(reason: str) -> CheckpointResolution:
    return CheckpointResolution(action=None, should_park_exit_10=True, reason=reason)


def _rule_for_checkpoint(policy: UnattendedPolicy, checkpoint: str) -> CheckpointRule:
    mapping = {"H1": policy.h1, "H2": policy.h2, "H3": policy.h3, "H4": policy.h4}
    if checkpoint not in mapping:
        raise ContractError(f"Unsupported WAIT_HUMAN checkpoint: {checkpoint!r}.")
    return mapping[checkpoint]


def _resolve_h1(rule: CheckpointRule, guards: CheckpointGuardEvidence, auth_id: str) -> CheckpointResolution:
    if rule.on_timeout == "proceed" and guards.registered_probe_valid:
        return _override_resolution("H1", "proceed", auth_id, "H1_UNATTENDED_PROCEED")
    if rule.on_timeout == "abort":
        return _override_resolution("H1", "abort", auth_id, "H1_UNATTENDED_ABORT")
    return _park_resolution("H1_HOLD_PARK")


def _resolve_h2(rule: CheckpointRule, guards: CheckpointGuardEvidence, auth_id: str) -> CheckpointResolution:
    if rule.on_timeout == "scale_up" and guards.replication_and_mdl_and_ynew_valid and guards.budget_sufficient:
        return _override_resolution("H2", "scale_up", auth_id, "H2_UNATTENDED_SCALE_UP")
    if rule.on_timeout == "stop_as_diagnostic_note":
        return _override_resolution("H2", "stop_as_diagnostic_note", auth_id, "H2_UNATTENDED_DIAGNOSTIC_NOTE")
    return _park_resolution("H2_HOLD_PARK")


def _resolve_h3(rule: CheckpointRule, guards: CheckpointGuardEvidence, auth_id: str) -> CheckpointResolution:
    if guards.budget_exhausted_or_drift:
        return _park_resolution("H3_BUDGET_OR_DRIFT_HOLD_PARK")
    if rule.on_timeout in {"stop_as_diagnostic_note", "archive"}:
        return _override_resolution("H3", rule.on_timeout, auth_id, f"H3_UNATTENDED_{rule.on_timeout.upper()}")
    return _park_resolution("H3_HOLD_PARK")


def _resolve_h4(rule: CheckpointRule, guards: CheckpointGuardEvidence, auth_id: str) -> CheckpointResolution:
    if rule.on_timeout == "abort":
        return _override_resolution("H4", "abort", auth_id, "H4_UNATTENDED_ABORT")
    if rule.on_timeout != "approve_sealed_evaluate":
        return _park_resolution("H4_HOLD_PARK")
    if guards.non_standard_aris_pin:
        return _park_resolution("H4_BLOCKED_NON_STANDARD_ARIS_PIN")
    can_auto_seal = (
        rule.require_explicit_sealed_authorization
        and guards.auto_seal_explicit
        and guards.freeze_verified
    )
    if can_auto_seal:
        return _override_resolution("H4", "approve_sealed_evaluate", auth_id, "H4_UNATTENDED_AUTO_SEAL")
    return _park_resolution("H4_HOLD_PARK")


def evaluate_unattended_checkpoint(
    state: RunState,
    unattended_policy: UnattendedPolicy,
    guards: CheckpointGuardEvidence,
    dwell_elapsed_seconds: float,
) -> CheckpointResolution:
    """Apply asymmetric standing-authorization rules at WAIT_HUMAN; never emit RESUME_FROM_WAIT."""
    if state.fsm_state is not FsmState.WAIT_HUMAN:
        raise ContractError(f"evaluate_unattended_checkpoint requires WAIT_HUMAN, got {state.fsm_state.value}.")
    checkpoint = state.pending_checkpoint or ""
    rule = _rule_for_checkpoint(unattended_policy, checkpoint)
    if guards.benchmark_sealed:
        return _park_resolution(f"{checkpoint}_BENCHMARK_SEALED")
    if not unattended_policy.enabled:
        return _park_resolution(f"{checkpoint}_UNATTENDED_DISABLED")
    timeout = rule.dwell_seconds if rule.dwell_seconds is not None else unattended_policy.checkpoint_timeout_seconds
    if dwell_elapsed_seconds < timeout:
        return _park_resolution(f"{checkpoint}_DWELL_PENDING")
    resolvers = {"H1": _resolve_h1, "H2": _resolve_h2, "H3": _resolve_h3, "H4": _resolve_h4}
    return resolvers[checkpoint](rule, guards, unattended_policy.authorization_id)


__all__ = [
    "CheckpointGuardEvidence",
    "CheckpointResolution",
    "DrainOutcome",
    "FirewallVerdict",
    "HumanInbox",
    "InterruptController",
    "PhaseFirewall",
    "ValidatedEnvelope",
    "assert_human_controls_allowed",
    "detect_method_leak",
    "drain_inbox_at_safe_point",
    "evaluate_unattended_checkpoint",
    "is_benchmark_sealed",
    "resolve_effective_stage",
    "unlock_deferred_method_vault",
    "validate_human_envelope",
]
