"""Domain 3 Science Freeze manifest and O_CREAT|O_EXCL one-shot p-accept evaluate."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from p_accept.cli import lookup_venue_page_limit
from p_accept.proposal_gate import canonical_json_sha256

from cbe.contracts import ContractError, IsolationViolationError
from cbe.manuscript.catalog import verify_four_freeze_receipts

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_VALID_CLAIM_TRANSITIONS: dict[str, frozenset[str]] = {
    "CLAIMED": frozenset({"STARTED", "RECONCILE"}),
    "STARTED": frozenset({"COMPLETED", "RECONCILE"}),
}


@dataclass(frozen=True)
class FinalEvaluationSpec:
    """Frozen inputs authorizing a single Domain 3 calibrated manuscript evaluation."""

    lineage_id: str
    manuscript_pdf: Path
    refs_dir: Path
    venue: str
    year: int
    ref_year: int
    model: str
    model_supports_vision: bool
    checkpoint_path: Path
    out_report_md: Path
    seed: int = 42
    reasoning_effort: str = "medium"
    reviewed_page_limit_exception: bool = False


def _infer_model_supports_vision(model: str) -> bool:
    normalized = model.strip().lower()
    if normalized.startswith("claude"):
        return False
    if normalized.startswith(("codex", "gpt-", "gemini", "o3", "o4")):
        return True
    return False


def build_sealed_evaluate_command(spec: FinalEvaluationSpec) -> list[str]:
    """Build exact standard-protocol command with real vision check and venue page limit."""
    if not spec.model_supports_vision or not _infer_model_supports_vision(spec.model):
        raise IsolationViolationError(
            f"Final standard-protocol evaluation requires a real vision-capable model; {spec.model!r} is ineligible."
        )
    page_limit = lookup_venue_page_limit(spec.venue, year=spec.year)
    if page_limit is None and not spec.reviewed_page_limit_exception:
        raise ContractError(f"No configured page limit for {spec.venue} {spec.year}; supply reviewed_page_limit_exception.")
    cmd = [
        "p-accept", "evaluate",
        "--candidate", str(spec.manuscript_pdf), "--refs-dir", str(spec.refs_dir),
        "--venue", spec.venue, "--year", str(spec.year), "--ref-year", str(spec.ref_year),
        "--pipeline", "v2", "--prompt-version", "v4_1", "--token-mode", "standard",
        "--ref-selection", "topic_matched", "--k", "10", "--permutations", "3",
        "--seed", str(spec.seed), "--model", spec.model,
    ]
    if spec.model.strip().lower().startswith("codex"):
        cmd.extend(["--codex-reasoning-effort", spec.reasoning_effort])
    cmd.extend([
        "--no-oral", "--checkpoint", str(spec.checkpoint_path),
        "--out", str(spec.out_report_md), "--no-pdf",
    ])
    if page_limit is not None:
        cmd.extend(["--main-page-limit", str(page_limit)])
    return cmd


def _fsync_dir(directory: Path) -> None:
    dir_fd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _create_exclusive_claim(lock_path: Path, payload: Mapping[str, Any]) -> None:
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(lock_path), flags, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(payload), sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    _fsync_dir(lock_path.parent)


@dataclass(frozen=True)
class EvaluationClaimRequest:
    """Immutable binding inputs for claiming the sole lineage evaluation slot."""

    lineage_id: str
    manifest_sha256: str
    sealed_dir: Path
    registry_dir: Path
    research_contract_sha256: str = ""
    manuscript_pdf_sha256: str = ""
    run_dir: Path | None = None


@dataclass(frozen=True)
class ScienceFreezeRequest:
    """Inputs verified and hashed into the immutable Science Freeze manifest."""

    lineage_id: str
    audits_dir: Path
    manuscript_pdf_sha256: str
    portfolio_lineage_summary: list[dict[str, Any]]
    research_contract_sha256: str
    manuscript_pdf_path: Path | None = None
    router_cleared: bool = True


def _assert_external_registry(registry_dir: Path, forbidden_roots: tuple[Path, ...]) -> None:
    resolved_reg = registry_dir.resolve()
    for root in forbidden_roots:
        resolved_root = root.resolve()
        if resolved_reg == resolved_root or resolved_root in resolved_reg.parents:
            raise IsolationViolationError(
                f"Authoritative registry_dir {registry_dir} must live outside run/sealed directory {root}."
            )


def claim_one_shot_evaluation(req: EvaluationClaimRequest) -> Path:
    """Atomically consume the single evaluation slot: external registry_lock BEFORE local_lock."""
    forbidden = (req.sealed_dir, req.run_dir) if req.run_dir is not None else (req.sealed_dir,)
    _assert_external_registry(req.registry_dir, forbidden)
    req.sealed_dir.mkdir(parents=True, exist_ok=True)
    req.registry_dir.mkdir(parents=True, exist_ok=True)
    safe_lineage = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in req.lineage_id)
    registry_lock = req.registry_dir / f"{safe_lineage}.claim"
    local_lock = req.sealed_dir / "sealed_eval.claim"
    claim_doc = {
        "lineage_id": req.lineage_id,
        "manifest_sha256": req.manifest_sha256,
        "research_contract_sha256": req.research_contract_sha256,
        "manuscript_pdf_sha256": req.manuscript_pdf_sha256,
        "status": "CLAIMED",
    }
    try:
        _create_exclusive_claim(registry_lock, claim_doc)
    except FileExistsError as exc:
        raise IsolationViolationError(f"Sealed evaluation already claimed for lineage {req.lineage_id!r}.") from exc
    try:
        _create_exclusive_claim(local_lock, claim_doc)
    except FileExistsError as exc:
        raise IsolationViolationError(f"Local sealed evaluation slot already exists at {local_lock}.") from exc
    return registry_lock


def transition_claim_status(registry_lock: Path, new_status: str) -> dict[str, Any]:
    """Persist CLAIMED -> STARTED -> COMPLETED | RECONCILE transitions atomically."""
    doc = json.loads(registry_lock.read_text(encoding="utf-8"))
    current = str(doc.get("status") or "")
    allowed = _VALID_CLAIM_TRANSITIONS.get(current, frozenset())
    if new_status not in allowed:
        raise ContractError(f"Illegal sealed claim transition {current!r} -> {new_status!r}.")
    doc["status"] = new_status
    tmp_path = registry_lock.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(doc, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, registry_lock)
    _fsync_dir(registry_lock.parent)
    return doc


def verify_sealed_evaluation_receipt(
    report_payload: Mapping[str, Any],
    *,
    expected_candidate_sha256: str | None = None,
) -> None:
    """Assert unqualified STANDARD PROTOCOL VERIFIED, K=10 references, and non-bool p_accept."""
    if report_payload.get("prompt_version") != "v4_1":
        raise ContractError(f"Expected prompt_version='v4_1', got {report_payload.get('prompt_version')!r}.")
    receipt = report_payload.get("protocol_audit") or {}
    status_label = str(receipt.get("status_label") or "")
    if status_label != "STANDARD PROTOCOL VERIFIED":
        raise ContractError(f"Expected unqualified 'STANDARD PROTOCOL VERIFIED', got {status_label!r}.")
    for field_name in (
        "compliant", "vision", "independent_dims", "pairwise",
        "bidirectional_pairwise", "noise_scaling", "blinding_audit_passed", "offline_isolated",
    ):
        if receipt.get(field_name) is not True:
            raise ContractError(f"Sealed protocol receipt field {field_name!r} is not True.")
    if receipt.get("token_mode") != "standard" or receipt.get("k_refs") != 10 or receipt.get("permutations") != 3:
        raise ContractError("Sealed protocol receipt drifted from standard K=10/M=3 schedule.")
    if receipt.get("deviations") != [] or receipt.get("override_reason") is not None:
        raise ContractError("Sealed protocol receipt contains unauthorized deviations or overrides.")
    refs = report_payload.get("references")
    if not isinstance(refs, list) or len(refs) != 10 or any(not entry for entry in refs):
        raise ContractError("Sealed evaluation receipt must include exactly 10 non-empty reference entries.")
    if expected_candidate_sha256 is not None:
        actual_cand = str(report_payload.get("candidate_pdf_sha256") or "")
        if actual_cand != expected_candidate_sha256:
            raise ContractError("Sealed evaluation candidate_pdf_sha256 does not match frozen manuscript.")
    prob = (report_payload.get("calibration") or {}).get("p_accept")
    if isinstance(prob, bool) or not isinstance(prob, (int, float)) or not math.isfinite(float(prob)) or not (0.0 <= float(prob) <= 1.0):
        raise ContractError(f"Invalid calibrated p_accept value: {prob!r}.")


def build_science_freeze_manifest(req: ScienceFreezeRequest) -> dict[str, Any]:
    """Assemble immutable Science Freeze manifest binding PDF, contract, 4 audits, and portfolio."""
    if not _HEX64_RE.match(req.manuscript_pdf_sha256) or not _HEX64_RE.match(req.research_contract_sha256):
        raise ContractError("Science Freeze requires 64-hex manuscript_pdf_sha256 and research_contract_sha256.")
    if req.manuscript_pdf_path is not None:
        actual_pdf_sha = hashlib.sha256(req.manuscript_pdf_path.read_bytes()).hexdigest()
        if actual_pdf_sha != req.manuscript_pdf_sha256:
            raise ContractError(f"Manuscript PDF bytes mismatch: {actual_pdf_sha} != {req.manuscript_pdf_sha256}.")
    if not req.portfolio_lineage_summary:
        raise ContractError("Science Freeze requires non-empty portfolio_lineage_summary disclosure.")
    if not req.router_cleared:
        raise ContractError("Science Freeze cannot be built while Domain 2 router gaps remain open.")
    receipts = verify_four_freeze_receipts(
        req.audits_dir, req.manuscript_pdf_sha256, research_contract_sha256=req.research_contract_sha256,
    )
    manifest = {
        "schema_version": "cbe.science_freeze_manifest.v1",
        "lineage_id": req.lineage_id,
        "manuscript_pdf_sha256": req.manuscript_pdf_sha256,
        "research_contract_sha256": req.research_contract_sha256,
        "router_cleared": True,
        "factual_audits": {name: canonical_json_sha256(doc) for name, doc in sorted(receipts.items())},
        "portfolio_lineage_summary": req.portfolio_lineage_summary,
    }
    manifest["science_freeze_sha256"] = canonical_json_sha256(manifest)
    return manifest
