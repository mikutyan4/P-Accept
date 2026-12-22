"""Offline verified_bib_catalog.json, deterministic figure manifest, and four-receipt check."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from p_accept.proposal_gate import canonical_json_sha256

from cbe.contracts import ContractError

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_ALLOWED_PROOF_VERDICTS: frozenset[str] = frozenset({"PASS", "FAIL", "NOT_APPLICABLE"})


@dataclass(frozen=True)
class ProofAuditReceiptSpec:
    """Inputs for emitting a deterministic PDF+contract-bound PROOF_AUDIT.json."""

    audits_dir: Path
    verdict: str
    manuscript_pdf_sha256: str
    research_contract_sha256: str
    notes: str = ""

REQUIRED_AUDIT_RECEIPTS: tuple[str, ...] = (
    "PAPER_CLAIM_AUDIT.json",
    "CITATION_AUDIT.json",
    "INTEGRITY_FORENSICS.json",
    "PROOF_AUDIT.json",
)
_PASSING_AUDIT_VERDICTS: frozenset[str] = frozenset({"PASS", "NOT_APPLICABLE"})
_TEX_COMMENT_RE = re.compile(r"(?<!\\)%[^\n]*")
_CITE_KEY_RE = re.compile(r"\\(?:no)?cite[a-zA-Z*]*\s*(?:\[[^\]]*\]\s*){0,2}\{([^}]+)\}")


def build_verified_bib_catalog(
    preset_papers: Sequence[Mapping[str, Any]],
    extra_entries: Sequence[Mapping[str, Any]] = (),
) -> dict[str, dict[str, Any]]:
    """Build deterministic offline ground-truth catalog rejecting conflicting duplicate keys."""
    catalog: dict[str, dict[str, Any]] = {}
    for entry in (*preset_papers, *extra_entries):
        cite_key = str(entry.get("cite_key") or entry.get("id") or "").strip()
        title = str(entry.get("title") or "").strip()
        if not cite_key or not title:
            continue
        normalized = {
            "cite_key": cite_key,
            "title": title,
            "venue": str(entry.get("venue") or ""),
            "year": entry.get("year"),
            "source_origin": str(entry.get("source_origin") or "verified_catalog"),
        }
        for optional_key in ("author", "doi"):
            raw_opt = str(entry.get(optional_key) or "").strip()
            if raw_opt:
                normalized[optional_key] = raw_opt
        if cite_key in catalog:
            existing = catalog[cite_key]
            if existing["title"] != normalized["title"] or existing["year"] != normalized["year"]:
                raise ContractError(f"Conflicting duplicate catalog entry for cite_key={cite_key!r}.")
            continue
        catalog[cite_key] = normalized
    return dict(sorted(catalog.items()))


def verify_offline_citations(latex_text: str, catalog: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Verify every uncommented LaTeX citation (including optional bracket args) in catalog."""
    cleaned_tex = _TEX_COMMENT_RE.sub("", latex_text)
    cited_keys: list[str] = []
    for raw_group in _CITE_KEY_RE.findall(cleaned_tex):
        for piece in raw_group.split(","):
            key = piece.strip()
            if key and key not in cited_keys:
                cited_keys.append(key)
    missing_keys = [key for key in cited_keys if key not in catalog]
    return {
        "audit_skill": "citation-audit",
        "verdict": "PASS" if not missing_keys else "FAIL",
        "cited_count": len(cited_keys),
        "missing_keys": missing_keys,
        "catalog_sha256": canonical_json_sha256(catalog),
    }


def build_figure_manifest(
    artifact_paths: Sequence[Path],
    *,
    base_dir: Path | None = None,
) -> dict[str, str]:
    """Hash plotting scripts and outputs using collision-free relative POSIX keys."""
    manifest: dict[str, str] = {}
    for artifact in sorted(artifact_paths, key=lambda path: str(path)):
        if not artifact.is_file():
            raise ContractError(f"Missing figure artifact: {artifact}")
        rel_key = artifact.resolve().relative_to(base_dir.resolve()).as_posix() if base_dir else artifact.as_posix()
        if rel_key in manifest:
            raise ContractError(f"Duplicate figure manifest key: {rel_key}")
        manifest[rel_key] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    return manifest


def emit_proof_audit_receipt(spec: ProofAuditReceiptSpec) -> Path:
    """Emit PROOF_AUDIT.json bound to PDF and contract (NOT_APPLICABLE for non-theory clusters)."""
    if spec.verdict not in _ALLOWED_PROOF_VERDICTS:
        raise ContractError(f"Invalid PROOF_AUDIT verdict {spec.verdict!r}; allowed={sorted(_ALLOWED_PROOF_VERDICTS)}.")
    if not _HEX64_RE.match(spec.manuscript_pdf_sha256) or not _HEX64_RE.match(spec.research_contract_sha256):
        raise ContractError("PROOF_AUDIT requires 64-hex manuscript_pdf_sha256 and research_contract_sha256.")
    spec.audits_dir.mkdir(parents=True, exist_ok=True)
    out_path = spec.audits_dir / "PROOF_AUDIT.json"
    receipt = {
        "audit_skill": "proof-audit",
        "verdict": spec.verdict,
        "manuscript_pdf_sha256": spec.manuscript_pdf_sha256,
        "research_contract_sha256": spec.research_contract_sha256,
        "notes": spec.notes.strip(),
    }
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path


def verify_four_freeze_receipts(
    audits_dir: Path,
    manuscript_pdf_sha256: str,
    *,
    research_contract_sha256: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Require all four Science Freeze receipts to pass and match current PDF/contract hashes."""
    verified: dict[str, dict[str, Any]] = {}
    for filename in REQUIRED_AUDIT_RECEIPTS:
        receipt_path = audits_dir / filename
        if not receipt_path.is_file():
            raise ContractError(f"Missing required Science Freeze audit receipt: {receipt_path}")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if not isinstance(receipt, Mapping):
            raise ContractError(f"Audit receipt {filename} must be a JSON object.")
        verdict = str(receipt.get("verdict") or "")
        if verdict not in _PASSING_AUDIT_VERDICTS:
            raise ContractError(f"Audit receipt {filename} did not pass (verdict={verdict!r}).")
        if str(receipt.get("manuscript_pdf_sha256") or "") != manuscript_pdf_sha256:
            raise ContractError(f"Stale audit receipt {filename}: manuscript_pdf_sha256 mismatch.")
        if research_contract_sha256 is not None:
            if str(receipt.get("research_contract_sha256") or "") != research_contract_sha256:
                raise ContractError(f"Stale audit receipt {filename}: research_contract_sha256 mismatch.")
        verified[filename] = dict(receipt)
    return verified
