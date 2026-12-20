"""Orthogonal negative epistemic memory separating ECL confounders from ERL refutations."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from p_accept.proposal_gate import canonical_json_sha256

from cbe.contracts import ContractError
from cbe.enums import GateB

HIGH_TIERS: frozenset[str] = frozenset({"award", "oral", "spotlight"})


@dataclass(frozen=True)
class ConfounderEntry:
    """Measurement/environment fact stored globally in ECL without statistical penalty."""

    record_id: str
    kind: str
    h0_class: str
    normalized_signature: str
    source_papers: tuple[str, ...]
    high_tier_papers: tuple[str, ...]
    artifact_sha256: str


@dataclass(frozen=True)
class RefutationEntry:
    """Empirical hypothesis refutation stored in ERL enforcing Split-Evidence Hygiene."""

    record_id: str
    cluster_id: str
    assumption_hash: str
    distribution_digest: str
    gate_b_state: str
    fatality_witness: str
    artifact_sha256: str


def _append_unique_jsonl(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record_id = str(entry.get("record_id") or "")
    existing = _read_jsonl(path)
    if record_id and any(str(row.get("record_id") or "") == record_id for row in existing):
        return
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    seen_ids: set[str] = set()
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parsed = json.loads(line)
        rec_id = str(parsed.get("record_id") or "")
        if rec_id and rec_id in seen_ids:
            continue
        if rec_id:
            seen_ids.add(rec_id)
        rows.append(parsed)
    return rows


class EpistemicMemory:
    """Manages ECL and ERL with strict OT2 separation (DISCONFIRMED never enters ECL)."""

    def __init__(self, run_dir: Path) -> None:
        self.ecl_path = run_dir / "ecl_confounders.jsonl"
        self.erl_path = run_dir / "erl_refutations.jsonl"

    def record_env_abort(self, entry: ConfounderEntry) -> None:
        """Record S0 repository/environment breakage into ECL only (zero ERL stigma)."""
        if entry.kind != "repo_defect":
            raise ContractError(f"S0 env abort must use kind='repo_defect', got {entry.kind!r}.")
        _append_unique_jsonl(self.ecl_path, asdict(entry))

    def record_gate_b_negative(
        self,
        gate_b_state: GateB,
        refutation: RefutationEntry,
        confounder: ConfounderEntry | None = None,
    ) -> None:
        """Enforce OT2 split: RESOLVED writes ECL+ERL; DISCONFIRMED writes ERL only."""
        if refutation.gate_b_state != gate_b_state.value:
            raise ContractError(
                f"Refutation gate_b_state mismatch: embedded {refutation.gate_b_state!r} != {gate_b_state.value!r}."
            )
        if gate_b_state is GateB.RESOLVED:
            if confounder is None or confounder.kind != "protocol_confounder":
                raise ContractError("RESOLVED outcome requires a protocol_confounder ECL entry.")
            if confounder.artifact_sha256 != refutation.artifact_sha256:
                raise ContractError("RESOLVED ECL and ERL entries must bind the same artifact_sha256.")
            _append_unique_jsonl(self.ecl_path, asdict(confounder))
            _append_unique_jsonl(self.erl_path, asdict(refutation))
            return
        if gate_b_state is GateB.DISCONFIRMED:
            if confounder is not None:
                raise ContractError("DISCONFIRMED outcome must never write to ECL (OT2 violation).")
            _append_unique_jsonl(self.erl_path, asdict(refutation))
            return
        raise ContractError(f"Unsupported negative Gate B state for memory write: {gate_b_state.value}")

    def record_kill_or_failure(self, refutation: RefutationEntry) -> None:
        """Record Gate 1.5 kill, sub-delta halt, or Compress/Y_new failure in ERL."""
        _append_unique_jsonl(self.erl_path, asdict(refutation))

    def ecl_signatures(self) -> frozenset[str]:
        return frozenset(str(entry["normalized_signature"]) for entry in _read_jsonl(self.ecl_path))

    def is_blocked_by_erl(self, assumption_text: str, distribution_digest: str) -> bool:
        """Reject derivative hypotheses re-testing a refuted assumption on the same D1."""
        target_hash = canonical_json_sha256(assumption_text.strip().lower())
        return any(
            entry["assumption_hash"] == target_hash and entry["distribution_digest"] == distribution_digest
            for entry in _read_jsonl(self.erl_path)
        )

    def find_confounder_promotions(
        self,
        *,
        min_high_tier_papers: int = 3,
        suppressed_h0_classes: frozenset[str] = frozenset(),
    ) -> list[dict[str, Any]]:
        """Promote H0 confounder classes explaining >= min_high_tier_papers into Q1 candidates."""
        papers_by_h0: dict[str, set[str]] = {}
        for entry in _read_jsonl(self.ecl_path):
            if entry.get("kind") != "protocol_confounder":
                continue
            h0_cls = str(entry["h0_class"])
            if h0_cls in suppressed_h0_classes:
                continue
            bucket = papers_by_h0.setdefault(h0_cls, set())
            bucket.update(str(pid) for pid in entry.get("high_tier_papers") or ())
        promotions: list[dict[str, Any]] = []
        for h0_cls, high_tier_set in sorted(papers_by_h0.items()):
            if len(high_tier_set) >= min_high_tier_papers:
                promotions.append(
                    {
                        "h0_class": h0_cls,
                        "entry_type": "consequential_diagnostic",
                        "supported_high_tier_papers": sorted(high_tier_set),
                    }
                )
        return promotions
