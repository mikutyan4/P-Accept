"""Runtime stage services for Gates 1.5/4.5, Router scheduling, Sealed Eval, and memory replay."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import subprocess
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from p_accept.dossier import TechnicalDossier
from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore
from p_accept.evaluators.subagent import SubagentTasksPending, export_subagent_tasks
from p_accept.proposal import (
    PeerCardRecord,
    ProposalLedger,
    load_proposal_ledger_yaml,
    parse_proposal_markdown,
)
from p_accept.proposal_gate import (
    GatePolicy,
    apply_policy,
    canonical_json_sha256,
    compute_policy_digest,
    load_gate_policy,
)

from cbe.adapters.evidence_gap_router import (
    ManuscriptProjection,
    RouterBundle,
    RouterContext,
    extract_router_dossier,
    route_evidence_gaps,
    run_manuscript_c1_c2,
)
from cbe.adapters.paccept_gate import (
    GATE_1_5_STAGE,
    GATE_4_5_STAGE,
    GateCallInput,
    M2MOperatorLock,
    evaluate_gate,
)
from cbe.adapters.sealed_evaluate import (
    EvaluationClaimRequest,
    FinalEvaluationSpec,
    ScienceFreezeRequest,
    build_science_freeze_manifest,
    build_sealed_evaluate_command,
    claim_one_shot_evaluation,
    transition_claim_status,
    verify_sealed_evaluation_receipt,
)
from cbe.contracts import (
    ContractError,
    GateExecutionContext,
    IsolationViolationError,
    ReconcileRequiredError,
    load_strict_gate_policy,
    verify_p_accept_prompt_bundle,
)
from cbe.enums import GateB
from cbe.manuscript.pipeline import verify_pdf_and_tex_freshness
from cbe.runtime.evaluators import WaveBroker
from cbe.runtime.journal import ActualUsage, MemoryIntent, OperationJournal
from cbe.state.fsm import DomainEvent, native_gate15_to_event, native_gate45_to_event
from cbe.state.memory import ConfounderEntry, EpistemicMemory, RefutationEntry
from cbe.state.store import atomic_write_json

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_LINEAGE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,63}$")
_MIN_SEALED_REFS = 10
_MAX_WAVE_ROUNDS = 8

WaveWorkerFn = Callable[[Mapping[str, Any]], dict[str, Any]]
EvalCmdRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]


@dataclass(frozen=True)
class StageOutcome:
    """Normalized stage result handed back to the supervisor commit path."""

    event_kind: str
    payload: dict[str, Any]
    usage: ActualUsage | None = None
    memory_intents: tuple[MemoryIntent, ...] = ()
    artifacts: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class GateExecutionRequest:
    """Bundled inputs for one Domain 1 Gate 1.5 or Gate 4.5 stage execution."""

    run_dir: Path
    cluster_id: str
    gate_stage: str
    ledger: ProposalLedger
    peers: tuple[PeerCardRecord, ...]
    evaluator: BaseOfflineEvaluator
    gate_policy_path: Path
    context: GateExecutionContext
    previous_record: Mapping[str, Any] | None = None
    operator_lock: M2MOperatorLock | None = None
    existing_artifacts_cover_scope: bool = False
    wave_worker_fn: WaveWorkerFn | None = None
    checkpoint_filename: str = "d1.jsonl"


@dataclass(frozen=True)
class RouterExecutionRequest:
    """Bundled inputs for one Domain 2 Evidence-Gap Router scheduling pass."""

    run_dir: Path
    projection: ManuscriptProjection
    manuscript_excerpt: str
    evaluator: BaseOfflineEvaluator
    router_context: RouterContext
    manuscript_pdf_sha256: str
    wave_worker_fn: WaveWorkerFn | None = None


@dataclass(frozen=True)
class SealedEvalRequest:
    """Bundled inputs for Domain 3 Science Freeze preflight and one-shot evaluation."""

    run_dir: Path
    spec: FinalEvaluationSpec
    audits_dir: Path
    manuscript_dir: Path
    expected_tex_tree_sha256: str
    expected_pdf_sha256: str
    research_contract_sha256: str
    portfolio_lineage_summary: list[dict[str, Any]]
    registry_dir: Path
    router_gap_free_pdf_sha256: str
    non_standard_aris_pin: bool = False
    run_eval_cmd: EvalCmdRunner | None = None
    timeout_s: float = 1800.0


@dataclass(frozen=True)
class _WaveLoopSpec:
    domain: int
    checkpoint_path: Path
    wave_root: Path
    worker_fn: WaveWorkerFn | None


def _run_with_waves(
    step_fn: Callable[[CheckpointStore], Any],
    spec: _WaveLoopSpec,
    journal: OperationJournal,
) -> Any:
    broker = WaveBroker()
    checkpoint = CheckpointStore(spec.checkpoint_path)
    for round_idx in range(_MAX_WAVE_ROUNDS):
        try:
            return step_fn(checkpoint)
        except SubagentTasksPending as exc:
            if spec.worker_fn is None or round_idx == _MAX_WAVE_ROUNDS - 1:
                raise
            wave_dir = spec.wave_root / f"{exc.stage}_r{round_idx}"
            broker.execute_wave(
                exc.tasks,
                domain=spec.domain,
                checkpoint=checkpoint,
                worker_fn=spec.worker_fn,
                journal=journal,
                wave_dir=wave_dir,
            )
            checkpoint = CheckpointStore(spec.checkpoint_path)
    raise ContractError("Wave execution loop exited without result.")


def _hydrate_and_verify_gate_record(
    raw_record: Mapping[str, Any],
    policy: GatePolicy,
) -> dict[str, Any]:
    vetted = dict(raw_record)
    replayed = apply_policy(vetted, policy)
    expected_native = vetted.get("native_routing_decision", vetted.get("routing_decision"))
    if replayed.routing_decision != expected_native:
        raise ContractError(
            f"Gate policy replay mismatch: {replayed.routing_decision!r} != {expected_native!r}."
        )
    # P-Accept's _assemble_proposal_record omits failed_conditions; hydrate from apply_policy (H-03).
    vetted["failed_conditions"] = list(replayed.failed_conditions)
    return vetted


def _gate_record_to_event(
    vetted_record: Mapping[str, Any],
    req: GateExecutionRequest,
) -> DomainEvent:
    if req.gate_stage == GATE_1_5_STAGE:
        return native_gate15_to_event(vetted_record)
    if req.gate_stage == GATE_4_5_STAGE:
        return native_gate45_to_event(
            vetted_record,
            existing_artifacts_cover_scope=req.existing_artifacts_cover_scope,
        )
    raise ContractError(f"Unsupported gate_stage: {req.gate_stage!r}")


def _invoke_gate_once(
    req: GateExecutionRequest,
    native_policy: GatePolicy,
    checkpoint: CheckpointStore,
) -> dict[str, Any]:
    call = GateCallInput(
        ledger=req.ledger, peers=req.peers, evaluator=req.evaluator, checkpoint=checkpoint,
        policy=native_policy, context=req.context, gate_stage=req.gate_stage,
        previous_record=req.previous_record, operator_lock=req.operator_lock,
    )
    return evaluate_gate(call, store=None)


class GateService:
    """Executes Domain 1 Gate 1.5/4.5 calls with H-03 hydration and H-06 store isolation."""

    @staticmethod
    def expand_peer_cohort(
        candidates: Sequence[PeerCardRecord],
        *,
        k_fixed: int = 10,
    ) -> tuple[PeerCardRecord, ...]:
        """Deduplicate candidate peers by paper_id and return an exact k_fixed cohort."""
        if k_fixed < 1:
            raise ContractError(f"k_fixed must be >= 1, got {k_fixed}.")
        unique: list[PeerCardRecord] = []
        seen_ids: set[str] = set()
        for peer in candidates:
            if peer.paper_id in seen_ids:
                continue
            seen_ids.add(peer.paper_id)
            unique.append(peer)
            if len(unique) == k_fixed:
                break
        if len(unique) < k_fixed:
            raise ContractError(
                f"Insufficient unique peers after deduplication: got {len(unique)}, require {k_fixed}."
            )
        return tuple(unique)

    @staticmethod
    def run_gate(
        req: GateExecutionRequest,
        journal: OperationJournal,
    ) -> tuple[dict[str, Any], DomainEvent]:
        """Validate policy, run isolated P-Accept gate (store=None), hydrate, and persist."""
        load_strict_gate_policy(req.gate_policy_path)
        native_policy = load_gate_policy(req.gate_policy_path)
        wave_spec = _WaveLoopSpec(
            domain=1,
            checkpoint_path=req.run_dir / "caches" / "domain1_proposal_check" / req.checkpoint_filename,
            wave_root=req.run_dir / "waves" / "domain1" / req.cluster_id / req.gate_stage,
            worker_fn=req.wave_worker_fn,
        )
        raw_record = _run_with_waves(lambda ck: _invoke_gate_once(req, native_policy, ck), wave_spec, journal)
        vetted = _hydrate_and_verify_gate_record(raw_record, native_policy)
        out_path = req.run_dir / "clusters" / req.cluster_id / f"{req.gate_stage}_record.json"
        atomic_write_json(out_path, vetted)
        return vetted, _gate_record_to_event(vetted, req)


def _serialize_ticket(ticket: Any) -> dict[str, Any]:
    raw = asdict(ticket)
    if "ticket_type" in raw and hasattr(raw["ticket_type"], "value"):
        raw["ticket_type"] = raw["ticket_type"].value
    return raw


def _write_ticket_batch(run_dir: Path, route_name: str, tickets: Sequence[Any]) -> tuple[dict[str, Any], dict[str, str]]:
    (run_dir / "runtime" / "router_clearance.json").unlink(missing_ok=True)
    tickets_path = run_dir / "runtime" / "pending_tickets.json"
    atomic_write_json(
        tickets_path,
        {"route": route_name, "batch_size": len(tickets), "tickets": [_serialize_ticket(item) for item in tickets]},
    )
    return {"route": route_name, "batch_size": len(tickets)}, {"pending_tickets": str(tickets_path)}


def _schedule_bundle_batch(
    run_dir: Path,
    bundle: RouterBundle,
    manuscript_pdf_sha256: str,
) -> tuple[dict[str, Any], dict[str, str]]:
    if bundle.reopen_gate_4_5:
        (run_dir / "runtime" / "router_clearance.json").unlink(missing_ok=True)
        return {"route": "reopen_gate_4_5"}, {}
    for route_name, tickets in (
        ("render_ticket", bundle.render_tickets),
        ("experiment_ticket", bundle.experiment_tickets),
        ("writer_ticket", bundle.writer_tickets),
    ):
        if tickets:
            return _write_ticket_batch(run_dir, route_name, tickets)
    if bundle.overflow_blocking:
        (run_dir / "runtime" / "router_clearance.json").unlink(missing_ok=True)
        return {"route": "gap_free", "overflow_blocking": True}, {}
    (run_dir / "runtime" / "pending_tickets.json").unlink(missing_ok=True)
    clearance_path = run_dir / "runtime" / "router_clearance.json"
    atomic_write_json(clearance_path, {"router_gap_free_pdf_sha256": manuscript_pdf_sha256})
    return {"route": "gap_free", "overflow_blocking": False}, {"router_clearance": str(clearance_path)}


class RouterScheduler:
    """Executes Domain 2 v4_1 Evidence-Gap Router with 6-level same-class batch priority."""

    @staticmethod
    def run_router(
        req: RouterExecutionRequest,
        journal: OperationJournal,
    ) -> tuple[RouterBundle, StageOutcome]:
        """Run Stage A + C1/C2 on isolated D2 cache and emit prioritized batch outcome."""
        if not _HEX64_RE.match(req.manuscript_pdf_sha256):
            raise ContractError("manuscript_pdf_sha256 must be a 64-hex digest.")
        checkpoint_path = req.run_dir / "caches" / "domain2_evidence_router" / "d2.jsonl"
        wave_root = req.run_dir / "waves" / "domain2" / req.projection.paper_key
        wave_spec = _WaveLoopSpec(2, checkpoint_path, wave_root, req.wave_worker_fn)
        dossier = _run_with_waves(
            lambda ck: extract_router_dossier(req.projection, req.evaluator, ck),
            wave_spec,
            journal,
        )
        c1_c2 = _run_with_waves(
            lambda ck: run_manuscript_c1_c2(dossier, req.manuscript_excerpt, req.evaluator, ck),
            wave_spec,
            journal,
        )
        bundle = route_evidence_gaps(dossier, c1_c2["resolutions"], req.router_context)
        payload, artifacts = _schedule_bundle_batch(req.run_dir, bundle, req.manuscript_pdf_sha256)
        return bundle, StageOutcome(event_kind="ROUTER_TICKETS", payload=payload, artifacts=artifacts)


def _extract_verified_references(raw_report: Mapping[str, Any]) -> Any:
    protocol_audit = raw_report.get("protocol_audit")
    audit_refs = protocol_audit.get("references") if isinstance(protocol_audit, Mapping) else None
    pool_refs = raw_report.get("reference_pool")
    direct_refs = raw_report.get("references")
    if pool_refs is not None and audit_refs is not None and pool_refs != audit_refs:
        raise ContractError("Sealed report reference_pool disagrees with protocol_audit.references.")
    if direct_refs is not None and pool_refs is not None and direct_refs != pool_refs:
        raise ContractError("Sealed report references disagrees with reference_pool.")
    if direct_refs is not None and audit_refs is not None and direct_refs != audit_refs:
        raise ContractError("Sealed report references disagrees with protocol_audit.references.")
    if direct_refs is not None:
        return direct_refs
    if audit_refs is not None:
        return audit_refs
    return pool_refs


def _validate_candidate_path(raw_report: Mapping[str, Any], frozen_pdf_path: Path) -> None:
    raw_candidate = raw_report.get("candidate")
    if not isinstance(raw_candidate, str) or not raw_candidate.strip():
        raise ContractError("Sealed report is missing a valid non-empty 'candidate' path.")
    if Path(raw_candidate).resolve() != frozen_pdf_path.resolve():
        raise ContractError(
            f"Sealed report candidate path mismatch: {raw_candidate!r} != {str(frozen_pdf_path)!r}."
        )


class ReceiptNormalizer:
    """Adapts native p-accept evaluate JSON reports without mutating or weakening verification."""

    @staticmethod
    def normalize_sealed_report(
        raw_report: Mapping[str, Any],
        *,
        frozen_pdf_path: Path,
        verified_execution_pdf_sha256: str,
    ) -> dict[str, Any]:
        """Validate reference/candidate parity, normalize schema keys, and verify receipt."""
        if not _HEX64_RE.match(verified_execution_pdf_sha256):
            raise ContractError("verified_execution_pdf_sha256 must be a 64-hex digest.")
        _validate_candidate_path(raw_report, frozen_pdf_path)
        normalized = dict(raw_report)
        refs = _extract_verified_references(raw_report)
        if refs is not None:
            normalized["references"] = list(refs) if isinstance(refs, Sequence) and not isinstance(refs, (str, bytes)) else refs
        normalized["candidate_pdf_sha256"] = verified_execution_pdf_sha256
        verify_sealed_evaluation_receipt(
            normalized,
            expected_candidate_sha256=verified_execution_pdf_sha256,
        )
        return normalized


def _validate_lineage_id(lineage_id: str) -> None:
    if not _LINEAGE_ID_RE.match(lineage_id):
        raise ContractError(
            f"Invalid lineage_id {lineage_id!r}; must match {_LINEAGE_ID_RE.pattern}."
        )


def _assert_registry_outside_run(registry_dir: Path, run_dir: Path) -> None:
    resolved_reg = registry_dir.resolve()
    resolved_run = run_dir.resolve()
    if resolved_reg == resolved_run or resolved_run in resolved_reg.parents:
        raise IsolationViolationError(
            f"Authoritative registry_dir {registry_dir} must live outside run_dir {run_dir}."
        )


def _verify_refs_directory(refs_dir: Path) -> None:
    if not refs_dir.is_dir():
        raise ContractError(f"Sealed refs_dir not found: {refs_dir}")
    ref_files = [
        entry
        for entry in refs_dir.iterdir()
        if entry.is_file() and not entry.name.startswith(".") and entry.suffix.lower() == ".pdf"
    ]
    if len(ref_files) < _MIN_SEALED_REFS:
        raise ContractError(
            f"Sealed refs_dir must contain >= {_MIN_SEALED_REFS} PDF reference files, got {len(ref_files)}."
        )


@contextmanager
def _registry_flock(registry_dir: Path) -> Iterator[None]:
    registry_dir.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(str(registry_dir / ".registry.lock"), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


def _build_receipt_envelope(
    normalized: dict[str, Any],
    claim_sha256: str,
) -> dict[str, Any]:
    return {
        "receipt_sha256": canonical_json_sha256(normalized),
        "p_accept": float(normalized["calibration"]["p_accept"]),
        "claim_sha256": claim_sha256,
        "normalized_report": normalized,
    }


def _immutable_claim_digest(claim_doc: Mapping[str, Any]) -> str:
    required_keys = ("lineage_id", "manifest_sha256", "research_contract_sha256", "manuscript_pdf_sha256")
    missing = [key for key in required_keys if key not in claim_doc]
    if missing:
        raise ReconcileRequiredError(f"Sealed claim missing required binding field(s): {missing}")
    return canonical_json_sha256({key: claim_doc[key] for key in required_keys})


def _read_json_object_strict(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise ReconcileRequiredError(f"Missing {label} at {path}.")
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReconcileRequiredError(f"Corrupt {label} at {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ReconcileRequiredError(f"{label} must be a JSON object at {path}.")
    return parsed


def _load_json_object_for_probe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _try_harvest_existing_report(req: SealedEvalRequest) -> tuple[dict[str, Any], dict[str, Any]] | None:
    candidates = (
        req.spec.out_report_md.with_suffix(".json"),
        req.run_dir / "sealed" / "raw_report.json",
    )
    for raw_path in candidates:
        raw_doc = _load_json_object_for_probe(raw_path)
        if raw_doc is None:
            continue
        try:
            normalized = ReceiptNormalizer.normalize_sealed_report(
                raw_doc,
                frozen_pdf_path=req.spec.manuscript_pdf,
                verified_execution_pdf_sha256=req.expected_pdf_sha256,
            )
            return raw_doc, normalized
        except ContractError:
            continue
    return None


def _persist_sealed_reports(
    run_dir: Path,
    raw_report: Mapping[str, Any],
    normalized: Mapping[str, Any],
) -> None:
    sealed_dir = run_dir / "sealed"
    atomic_write_json(sealed_dir / "raw_report.json", dict(raw_report))
    atomic_write_json(sealed_dir / "normalized_report.json", dict(normalized))


def _verify_claim_bindings(req: SealedEvalRequest, claim_doc: Mapping[str, Any]) -> None:
    if claim_doc.get("manuscript_pdf_sha256") != req.expected_pdf_sha256:
        raise ReconcileRequiredError(
            f"Sealed claim manuscript_pdf_sha256 mismatch: "
            f"{claim_doc.get('manuscript_pdf_sha256')!r} != {req.expected_pdf_sha256!r}."
        )
    if claim_doc.get("research_contract_sha256") != req.research_contract_sha256:
        raise ReconcileRequiredError(
            f"Sealed claim research_contract_sha256 mismatch: "
            f"{claim_doc.get('research_contract_sha256')!r} != {req.research_contract_sha256!r}."
        )


def _verify_manifest_bindings(req: SealedEvalRequest, manifest: Mapping[str, Any]) -> None:
    if manifest.get("manuscript_pdf_sha256") != req.expected_pdf_sha256:
        raise ContractError(
            f"Freeze manifest manuscript_pdf_sha256 mismatch: "
            f"{manifest.get('manuscript_pdf_sha256')!r} != {req.expected_pdf_sha256!r}."
        )
    if manifest.get("research_contract_sha256") != req.research_contract_sha256:
        raise ContractError(
            f"Freeze manifest research_contract_sha256 mismatch: "
            f"{manifest.get('research_contract_sha256')!r} != {req.research_contract_sha256!r}."
        )


def _resolve_existing_claim(
    req: SealedEvalRequest,
    registry_lock: Path,
) -> dict[str, Any]:
    claim_doc = _read_json_object_strict(registry_lock, "sealed claim file")
    _verify_claim_bindings(req, claim_doc)
    status = str(claim_doc.get("status") or "")
    claim_sha = _immutable_claim_digest(claim_doc)
    if status == "COMPLETED":
        norm_doc = _read_json_object_strict(req.run_dir / "sealed" / "normalized_report.json", "normalized_report.json")
        verify_sealed_evaluation_receipt(norm_doc, expected_candidate_sha256=req.expected_pdf_sha256)
        return _build_receipt_envelope(norm_doc, claim_sha)
    if status == "STARTED":
        harvested = _try_harvest_existing_report(req)
        if harvested is not None:
            raw_doc, normalized = harvested
            _persist_sealed_reports(req.run_dir, raw_doc, normalized)
            transition_claim_status(registry_lock, "COMPLETED")
            return _build_receipt_envelope(normalized, claim_sha)
        transition_claim_status(registry_lock, "RECONCILE")
        raise ReconcileRequiredError("STARTED sealed claim has no valid report on disk.")
    if status == "CLAIMED":
        transition_claim_status(registry_lock, "RECONCILE")
    raise ReconcileRequiredError(f"Sealed claim requires reconciliation (status={status!r}).")


def _invoke_sealed_command(req: SealedEvalRequest, cmd: list[str]) -> dict[str, Any]:
    try:
        if req.run_eval_cmd is not None:
            proc = req.run_eval_cmd(cmd)
        else:
            proc = subprocess.run(
                cmd, shell=False, capture_output=True, text=True, check=False, timeout=req.timeout_s
            )
    except subprocess.TimeoutExpired as exc:
        raise ReconcileRequiredError(f"p-accept evaluate timed out after {req.timeout_s}s.") from exc
    if proc.returncode != 0:
        raise ReconcileRequiredError(
            f"p-accept evaluate failed (rc={proc.returncode}): {proc.stderr[-500:]}"
        )
    report_path = req.spec.out_report_md.with_suffix(".json")
    return _read_json_object_strict(report_path, "sealed JSON report")


def _transition_reconcile_on_error(registry_dir: Path, registry_lock: Path) -> None:
    with _registry_flock(registry_dir):
        if not registry_lock.is_file():
            return
        doc = _read_json_object_strict(registry_lock, "sealed claim file")
        if doc.get("status") in {"CLAIMED", "STARTED"}:
            transition_claim_status(registry_lock, "RECONCILE")


def _execute_and_normalize_once(req: SealedEvalRequest) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_report = _invoke_sealed_command(req, build_sealed_evaluate_command(req.spec))
    normalized = ReceiptNormalizer.normalize_sealed_report(
        raw_report,
        frozen_pdf_path=req.spec.manuscript_pdf,
        verified_execution_pdf_sha256=req.expected_pdf_sha256,
    )
    return raw_report, normalized


def _run_claimed_evaluation(
    req: SealedEvalRequest,
    registry_lock: Path,
    claim_sha: str,
    callbacks: tuple[Callable[[str], None] | None, Callable[[], None] | None],
) -> dict[str, Any]:
    on_claimed, on_started = callbacks
    if on_claimed is not None:
        on_claimed(claim_sha)
    with _registry_flock(req.registry_dir):
        transition_claim_status(registry_lock, "STARTED")
    if on_started is not None:
        on_started()
    try:
        raw_report, normalized = _execute_and_normalize_once(req)
    except (ContractError, IsolationViolationError, OSError, subprocess.TimeoutExpired) as exc:
        _transition_reconcile_on_error(req.registry_dir, registry_lock)
        raise ReconcileRequiredError(f"Sealed evaluation entered RECONCILE: {exc}") from exc
    except ReconcileRequiredError:
        _transition_reconcile_on_error(req.registry_dir, registry_lock)
        raise
    _persist_sealed_reports(req.run_dir, raw_report, normalized)
    with _registry_flock(req.registry_dir):
        transition_claim_status(registry_lock, "COMPLETED")
    return _build_receipt_envelope(normalized, claim_sha)


def _assemble_freeze_manifest(req: SealedEvalRequest) -> dict[str, Any]:
    manifest = build_science_freeze_manifest(
        ScienceFreezeRequest(
            lineage_id=req.spec.lineage_id, audits_dir=req.audits_dir,
            manuscript_pdf_sha256=req.expected_pdf_sha256,
            portfolio_lineage_summary=req.portfolio_lineage_summary,
            research_contract_sha256=req.research_contract_sha256,
            manuscript_pdf_path=req.spec.manuscript_pdf, router_cleared=True,
        )
    )
    if req.non_standard_aris_pin:
        body = {k: v for k, v in manifest.items() if k != "science_freeze_sha256"}
        body["non_standard_aris_pin"] = True
        body["science_freeze_sha256"] = canonical_json_sha256(body)
        return body
    return manifest


def _claim_slot_locked(req: SealedEvalRequest, manifest: Mapping[str, Any]) -> tuple[Path, str]:
    claimed_path = claim_one_shot_evaluation(
        EvaluationClaimRequest(
            lineage_id=req.spec.lineage_id, manifest_sha256=str(manifest["science_freeze_sha256"]),
            sealed_dir=req.run_dir / "sealed", registry_dir=req.registry_dir,
            research_contract_sha256=req.research_contract_sha256,
            manuscript_pdf_sha256=req.expected_pdf_sha256, run_dir=req.run_dir,
        )
    )
    return claimed_path, _immutable_claim_digest(_read_json_object_strict(claimed_path, "sealed claim file"))


class SealedEvalSupervisor:
    """Enforces 4-way S16 freshness and single-shot S17 sealed evaluation with crash recovery."""

    @staticmethod
    def preflight_science_freeze(req: SealedEvalRequest) -> dict[str, Any]:
        """Run all freshness, vision, page-limit, refs, and registry checks prior to claiming."""
        _validate_lineage_id(req.spec.lineage_id)
        if req.expected_pdf_sha256 != req.router_gap_free_pdf_sha256:
            raise ContractError(
                f"Router clearance mismatch: {req.expected_pdf_sha256} != {req.router_gap_free_pdf_sha256}."
            )
        verify_pdf_and_tex_freshness(
            req.manuscript_dir, req.spec.manuscript_pdf, req.expected_tex_tree_sha256,
            req.expected_pdf_sha256, req.audits_dir, req.research_contract_sha256,
        )
        build_sealed_evaluate_command(req.spec)
        _verify_refs_directory(req.spec.refs_dir)
        _assert_registry_outside_run(req.registry_dir, req.run_dir)
        manifest = _assemble_freeze_manifest(req)
        atomic_write_json(req.run_dir / "sealed" / "science_freeze_manifest.json", manifest)
        return manifest

    @staticmethod
    def execute_sealed_evaluation(
        req: SealedEvalRequest,
        manifest: Mapping[str, Any],
        *,
        on_claimed: Callable[[str], None] | None = None,
        on_started: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Execute at most one sealed p-accept evaluate invocation; never retry."""
        _validate_lineage_id(req.spec.lineage_id)
        _verify_manifest_bindings(req, manifest)
        _assert_registry_outside_run(req.registry_dir, req.run_dir)
        registry_lock = req.registry_dir / f"{req.spec.lineage_id}.claim"
        with _registry_flock(req.registry_dir):
            if registry_lock.is_file():
                return _resolve_existing_claim(req, registry_lock)
            claimed_path, claim_sha = _claim_slot_locked(req, manifest)
        return _run_claimed_evaluation(req, claimed_path, claim_sha, (on_claimed, on_started))


def _parse_markdown_candidate(md_path: Path, workspace_root: Path) -> dict[str, Any]:
    if md_path.is_symlink():
        raise IsolationViolationError(f"Refusing symlink in workspace literature: {md_path}")
    resolved_root = workspace_root.resolve()
    resolved_file = md_path.resolve()
    if resolved_root not in resolved_file.parents:
        raise IsolationViolationError(f"Workspace file escapes workspace_dir: {md_path}")
    lines = [line.strip() for line in resolved_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    title = md_path.stem
    summary = ""
    for line in lines:
        if line.startswith("#") and title == md_path.stem:
            title = line.lstrip("#").strip() or md_path.stem
            continue
        if not line.startswith("#") and not summary:
            summary = line
    rel_posix = resolved_file.relative_to(resolved_root).as_posix()
    return {
        "paper_id": f"ws:{canonical_json_sha256(rel_posix)[:12]}",
        "title": title,
        "summary": summary,
        "source_path": rel_posix,
        "tier": "workspace_local",
        "evidence_status": "planned",
    }


def extract_workspace_candidates(workspace_dir: Path) -> list[dict[str, Any]]:
    """Mechanically extract candidate records from workspace literature without global presets."""
    if not workspace_dir.is_dir():
        raise ContractError(f"Workspace directory not found: {workspace_dir}")
    sources: list[Path] = []
    lit_dir = workspace_dir / "literature"
    if lit_dir.is_dir():
        sources.extend(sorted(lit_dir.glob("*.md")))
    program_md = workspace_dir / "program.md"
    if program_md.is_file():
        sources.append(program_md)
    return [_parse_markdown_candidate(path, workspace_dir) for path in sources]


def _build_confounder(raw: Mapping[str, Any]) -> ConfounderEntry:
    return ConfounderEntry(
        record_id=str(raw["record_id"]),
        kind=str(raw["kind"]),
        h0_class=str(raw["h0_class"]),
        normalized_signature=str(raw["normalized_signature"]),
        source_papers=tuple(str(item) for item in (raw.get("source_papers") or ())),
        high_tier_papers=tuple(str(item) for item in (raw.get("high_tier_papers") or ())),
        artifact_sha256=str(raw["artifact_sha256"]),
    )


def _build_refutation(raw: Mapping[str, Any], cluster_id: str) -> RefutationEntry:
    return RefutationEntry(
        record_id=str(raw["record_id"]),
        cluster_id=cluster_id,
        assumption_hash=str(raw["assumption_hash"]),
        distribution_digest=str(raw["distribution_digest"]),
        gate_b_state=str(raw["gate_b_state"]),
        fatality_witness=str(raw["fatality_witness"]),
        artifact_sha256=str(raw["artifact_sha256"]),
    )


def _apply_single_memory_intent(memory: EpistemicMemory, intent: MemoryIntent) -> None:
    payload = intent.payload
    kind = intent.intent_kind
    if kind in {"env_abort", "record_env_abort"}:
        memory.record_env_abort(_build_confounder(payload))
        return
    if kind in {"gate_b_negative", "record_gate_b_negative"}:
        gate_b = GateB(str(payload["gate_b_state"]))
        refutation = _build_refutation(payload["refutation"], intent.cluster_id)
        raw_conf = payload.get("confounder")
        confounder = _build_confounder(raw_conf) if isinstance(raw_conf, Mapping) else None
        memory.record_gate_b_negative(gate_b, refutation, confounder)
        return
    if kind in {"kill_or_failure", "record_kill_or_failure"}:
        memory.record_kill_or_failure(_build_refutation(payload, intent.cluster_id))
        return
    raise ContractError(f"Unsupported memory intent_kind: {kind!r}")


def materialize_memory_intents(run_dir: Path, journal: OperationJournal) -> int:
    """Apply pending SQLite memory intents to ECL/ERL preserving pre-transition cluster_id."""
    pending = journal.pending_memory_intents()
    if not pending:
        return 0
    memory = EpistemicMemory(run_dir)
    for intent in pending:
        _apply_single_memory_intent(memory, intent)
        journal.mark_memory_intent_applied(intent.intent_id)
    return len(pending)


def export_pending_subagent_tasks(
    exc: SubagentTasksPending,
    run_dir: Path,
    *,
    domain: int,
    model_spec: str,
) -> dict[str, Any]:
    """Export blinded subagent tasks.json into the domain-isolated cache directory."""
    if domain == 2:
        subagent_dir = run_dir / "caches" / "domain2_evidence_router"
        checkpoint_path = subagent_dir / "d2.jsonl"
    else:
        subagent_dir = run_dir / "caches" / "domain1_proposal_check"
        checkpoint_path = subagent_dir / "d1.jsonl"
    tasks_path = export_subagent_tasks(
        exc.tasks,
        subagent_dir=subagent_dir,
        stage=exc.stage,
        checkpoint_path=checkpoint_path,
        model_spec=model_spec,
    )
    return {
        "stage": exc.stage,
        "tasks_path": str(tasks_path),
        "checkpoint_path": str(checkpoint_path),
        "task_count": len(exc.tasks),
    }


def load_ledger_from_file(
    ledger_path: Path,
    *,
    venue: str,
    year: int,
    cluster_id: str | None,
) -> ProposalLedger:
    """Load a ProposalLedger from YAML or Markdown using run metadata."""
    suffix = ledger_path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        return load_proposal_ledger_yaml(ledger_path)
    if suffix == ".md":
        return parse_proposal_markdown(
            ledger_path.read_text(encoding="utf-8"),
            venue=venue,
            year=year,
            cluster_id=cluster_id,
        )
    raise ContractError(f"Unsupported ledger file extension: {ledger_path.suffix!r} (use .yaml/.yml/.md).")


def load_peers_from_file(peers_path: Path) -> tuple[PeerCardRecord, ...]:
    """Load a non-empty peer dossier cohort from JSON."""
    raw = json.loads(peers_path.read_text(encoding="utf-8"))
    rows = raw.get("peers") if isinstance(raw, dict) else raw
    if not isinstance(rows, list) or not rows:
        raise ContractError(f"Peers file must contain a non-empty JSON array: {peers_path}")
    return tuple(
        PeerCardRecord(
            paper_id=str(item["paper_id"]),
            title=str(item["title"]),
            dossier=TechnicalDossier(
                paper_key=str(item.get("paper_key") or item["paper_id"]),
                model=str(item.get("model") or "preset"),
                dossier=dict(item["dossier"]),
            ),
        )
        for item in rows
    )


def load_operator_lock_file(lock_path: Path | None) -> M2MOperatorLock | None:
    """Load an M2MOperatorLock JSON file when provided and verify its digest."""
    if lock_path is None:
        return None
    raw = json.loads(lock_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or not raw.get("operator_token") or not raw.get("placebo_token"):
        raise ContractError(f"Malformed operator lock at {lock_path}.")
    op_tok = str(raw["operator_token"])
    pl_tok = str(raw["placebo_token"])
    computed_sha = canonical_json_sha256({"operator_token": op_tok, "placebo_token": pl_tok})
    supplied_sha = raw.get("lock_sha256")
    if supplied_sha is not None and str(supplied_sha) != computed_sha:
        raise ContractError(
            f"Operator lock digest mismatch at {lock_path}: {supplied_sha!r} != {computed_sha!r}."
        )
    return M2MOperatorLock(op_tok, pl_tok, computed_sha)


def build_gate_execution_context(
    gate_policy_path: Path,
    peers_path: Path,
    model: str,
    *,
    seed: int = 42,
    profile: str = "standard",
) -> GateExecutionContext:
    """Assemble a digest-bound GateExecutionContext for Domain 1 calls."""
    bundle = verify_p_accept_prompt_bundle()
    native_digest = compute_policy_digest(load_gate_policy(gate_policy_path))
    full_sha = hashlib.sha256(gate_policy_path.read_bytes()).hexdigest()
    peers_sha = hashlib.sha256(peers_path.read_bytes()).hexdigest()
    return GateExecutionContext(
        p_accept_commit="frozen-v4.1",
        prompt_bundle_sha256=bundle["prompt_bundle_sha256"],
        profile=profile,
        seed=seed,
        evaluator_identity=(model,),
        peer_manifest_sha256=peers_sha,
        native_policy_digest=native_digest,
        full_policy_sha256=full_sha,
    )
