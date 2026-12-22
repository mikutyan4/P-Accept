"""Adaptive claim expansion control: alpha-spending, Holm step-down, ratchet, cache, and OT2."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from p_accept.proposal_gate import canonical_json_sha256

from cbe.contracts import ContractError
from cbe.enums import GateB
from cbe.runtime.journal import MemoryIntent
from cbe.state.store import atomic_write_json

REGIME_A_CACHE_SCHEMA = "cbe.v1.regime_a_cache"
VERIFIED_ENVELOPE_SCHEMA = "cbe.v1.verified_claim_envelope"
REGIME_A_CACHE_REL_PATH = Path("caches") / "domain1_proposal_check" / "regime_a_cache.json"
_ALLOWED_DIRECTIONS = frozenset({"positive", "negative"})
_ALLOWED_OT2_OUTCOMES = frozenset({"RESOLVED_BY_CONFOUNDER", "DISCONFIRMED_ON_Y_NEW"})
_DEFAULT_CONFOUNDER_ALPHA = 0.05
_ENVELOPE_KEYS = frozenset(
    {"schema_version", "cluster_id", "primary_metric_sha256", "round_r", "claims", "gate45_score", "envelope_sha256"}
)


@dataclass(frozen=True)
class ClaimTestInput:
    """Single pre-committed one-sided claim hypothesis test input."""

    claim_id: str
    expected_direction: str
    observed_effect: float
    p_value: float
    null_margin: float = 0.0


@dataclass(frozen=True)
class ClaimTestVerdict:
    """Outcome for one claim evaluated under directional Holm-Bonferroni step-down."""

    claim_id: str
    accepted: bool
    threshold_alpha: float
    direction_matched: bool
    reason: str


@dataclass(frozen=True)
class HolmStepDownResult:
    """Result bundle for one adaptive claim-expansion round."""

    round_r: int
    alpha_r: float
    accepted_claim_ids: tuple[str, ...]
    rejected_claim_ids: tuple[str, ...]
    verdicts: tuple[ClaimTestVerdict, ...]


@dataclass(frozen=True)
class VerifiedClaimReceipt:
    """Immutable receipt binding one accepted claim to its evidence digest."""

    claim_id: str
    effect: float
    p_value: float
    artifact_sha256: str
    round_r: int


@dataclass(frozen=True)
class VerifiedClaimEnvelope:
    """Content-hashed envelope of monotonically accepted claims for a cluster."""

    cluster_id: str
    primary_metric_sha256: str
    round_r: int
    claims: tuple[VerifiedClaimReceipt, ...]
    gate45_score: float
    envelope_sha256: str


@dataclass(frozen=True)
class ExpansionProposal:
    """Candidate claim-expansion step checked against the parent envelope ratchet."""

    round_r: int
    primary_metric_sha256: str
    parent_c1_reverified_effect: float
    new_claims: tuple[VerifiedClaimReceipt, ...]
    gate45_regime_b_score: float
    forks_remaining: int


@dataclass(frozen=True)
class RatchetDecision:
    """Monotonic ratchet decision preserving parent envelope on any failure."""

    accepted: bool
    active_envelope: VerifiedClaimEnvelope
    fallback_route: str | None
    reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class Ot2OutcomeInput:
    """Negative Gate B outcome routed into epistemic memory under strict OT2 isolation."""

    cluster_id: str
    outcome_kind: str
    h0_class: str
    assumption_sig: str
    regime_sig: str
    artifact_sha256: str
    confounder_z_pvalue: float | None = None


def _require_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{name} must be a non-empty string, got {value!r}.")
    return value


def _require_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractError(f"{name} must be a non-negative integer, got {value!r}.")
    return value


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{name} must be a finite number, got {value!r}.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ContractError(f"{name} must be finite, got {value!r}.")
    return numeric


def _require_probability(value: Any, name: str) -> float:
    numeric = _require_finite_float(value, name)
    if not (0.0 <= numeric <= 1.0):
        raise ContractError(f"{name} must lie in [0, 1], got {value!r}.")
    return numeric


def _require_alpha_total(alpha_total: float) -> float:
    numeric = _require_finite_float(alpha_total, "alpha_total")
    if not (0.0 < numeric < 0.5):
        raise ContractError(f"alpha_total must satisfy 0 < alpha_total < 0.5, got {alpha_total!r}.")
    return numeric


def round_alpha_budget(alpha_total: float, round_r: int, max_forks: int = 2) -> float:
    """Return truncated-geometric alpha budget summing exactly to alpha_total."""
    alpha = _require_alpha_total(alpha_total)
    forks = _require_non_negative_int(max_forks, "max_forks")
    round_idx = _require_non_negative_int(round_r, "round_r")
    if round_idx > forks:
        raise ContractError(f"round_r={round_idx} exceeds max_forks={forks}.")
    exponent = round_idx + 1 if round_idx < forks else forks
    return alpha / float(2**exponent)


def _validate_claim_input(item: ClaimTestInput) -> None:
    _require_non_empty_str(item.claim_id, "claim_id")
    if item.expected_direction not in _ALLOWED_DIRECTIONS:
        raise ContractError(f"Invalid expected_direction: {item.expected_direction!r}.")
    _require_finite_float(item.observed_effect, "observed_effect")
    _require_probability(item.p_value, "p_value")
    margin = _require_finite_float(item.null_margin, "null_margin")
    if margin < 0.0:
        raise ContractError(f"null_margin must be >= 0, got {item.null_margin!r}.")


def _directional_effective_p(item: ClaimTestInput) -> tuple[float, bool]:
    if item.expected_direction == "positive" and item.observed_effect <= item.null_margin:
        return 1.0, False
    if item.expected_direction == "negative" and item.observed_effect >= -item.null_margin:
        return 1.0, False
    return float(item.p_value), True


def _prepare_holm_entries(
    claims: Sequence[ClaimTestInput],
) -> list[tuple[float, int, ClaimTestInput, bool]]:
    seen_ids: set[str] = set()
    entries: list[tuple[float, int, ClaimTestInput, bool]] = []
    for idx, item in enumerate(claims):
        _validate_claim_input(item)
        if item.claim_id in seen_ids:
            raise ContractError(f"Duplicate claim_id in Holm evaluation: {item.claim_id!r}.")
        seen_ids.add(item.claim_id)
        p_eff, matched = _directional_effective_p(item)
        entries.append((p_eff, idx, item, matched))
    entries.sort(key=lambda row: (row[0], row[1]))
    return entries


def _step_verdict(
    entry: tuple[float, int, ClaimTestInput, bool],
    threshold: float,
    chain_broken: bool,
) -> tuple[ClaimTestVerdict, bool]:
    p_eff, _, item, matched = entry
    if not matched:
        return ClaimTestVerdict(item.claim_id, False, threshold, False, "SIGN_REVERSAL_REJECTED"), True
    if chain_broken:
        return ClaimTestVerdict(item.claim_id, False, threshold, True, "HOLM_STEP_DOWN_HALTED"), True
    if p_eff > threshold:
        return ClaimTestVerdict(item.claim_id, False, threshold, True, "P_VALUE_ABOVE_THRESHOLD"), True
    return ClaimTestVerdict(item.claim_id, True, threshold, True, "ACCEPTED"), False


def evaluate_holm_claims(
    claims: Sequence[ClaimTestInput],
    round_r: int,
    alpha_total: float = 0.05,
    max_forks: int = 2,
) -> HolmStepDownResult:
    """Apply directional one-sided screening and Holm-Bonferroni step-down for round_r."""
    alpha_r = round_alpha_budget(alpha_total, round_r, max_forks)
    ordered = _prepare_holm_entries(claims)
    verdicts: list[ClaimTestVerdict] = []
    chain_broken = False
    count = len(ordered)
    for rank, entry in enumerate(ordered):
        threshold = alpha_r / float(count - rank)
        verdict, chain_broken = _step_verdict(entry, threshold, chain_broken)
        verdicts.append(verdict)
    accepted = tuple(v.claim_id for v in verdicts if v.accepted)
    rejected = tuple(v.claim_id for v in verdicts if not v.accepted)
    return HolmStepDownResult(round_r, alpha_r, accepted, rejected, tuple(verdicts))


def _validate_receipt(receipt: VerifiedClaimReceipt) -> None:
    _require_non_empty_str(receipt.claim_id, "receipt.claim_id")
    _require_finite_float(receipt.effect, "receipt.effect")
    _require_probability(receipt.p_value, "receipt.p_value")
    _require_non_empty_str(receipt.artifact_sha256, "receipt.artifact_sha256")
    _require_non_negative_int(receipt.round_r, "receipt.round_r")


def _receipt_to_dict(receipt: VerifiedClaimReceipt) -> dict[str, Any]:
    return {
        "claim_id": receipt.claim_id,
        "effect": float(receipt.effect),
        "p_value": float(receipt.p_value),
        "artifact_sha256": receipt.artifact_sha256,
        "round_r": receipt.round_r,
    }


def _envelope_body(env_fields: tuple[str, str, int, tuple[VerifiedClaimReceipt, ...], float]) -> dict[str, Any]:
    cluster_id, metric_sha, round_r, claims, score = env_fields
    return {
        "schema_version": VERIFIED_ENVELOPE_SCHEMA,
        "cluster_id": cluster_id,
        "primary_metric_sha256": metric_sha,
        "round_r": round_r,
        "claims": [_receipt_to_dict(item) for item in claims],
        "gate45_score": float(score),
    }


def _validate_unique_receipts(claims: Sequence[VerifiedClaimReceipt]) -> tuple[VerifiedClaimReceipt, ...]:
    claim_tuple = tuple(claims)
    if not claim_tuple:
        raise ContractError("VerifiedClaimEnvelope requires at least one claim receipt.")
    seen: set[str] = set()
    for receipt in claim_tuple:
        _validate_receipt(receipt)
        if receipt.claim_id in seen:
            raise ContractError(f"Duplicate claim_id in envelope: {receipt.claim_id!r}.")
        seen.add(receipt.claim_id)
    return claim_tuple


def _assemble_envelope(
    cluster_id: str,
    primary_metric_sha256: str,
    claims: tuple[VerifiedClaimReceipt, ...],
    score_and_round: tuple[float, int],
) -> VerifiedClaimEnvelope:
    gate45_score, round_r = score_and_round
    body = _envelope_body((cluster_id, primary_metric_sha256, round_r, claims, gate45_score))
    digest = canonical_json_sha256(body)
    return VerifiedClaimEnvelope(cluster_id, primary_metric_sha256, round_r, claims, float(gate45_score), digest)


def build_verified_envelope(
    cluster_id: str,
    primary_metric_sha256: str,
    claims: Sequence[VerifiedClaimReceipt],
    gate45_score: float,
) -> VerifiedClaimEnvelope:
    """Build a content-hashed VerifiedClaimEnvelope from validated claim receipts."""
    cid = _require_non_empty_str(cluster_id, "cluster_id")
    metric_sha = _require_non_empty_str(primary_metric_sha256, "primary_metric_sha256")
    claim_tuple = _validate_unique_receipts(claims)
    score = _require_finite_float(gate45_score, "gate45_score")
    round_r = max(item.round_r for item in claim_tuple)
    return _assemble_envelope(cid, metric_sha, claim_tuple, (score, round_r))


def _verify_envelope_integrity(env: VerifiedClaimEnvelope) -> None:
    if not env.claims:
        raise ContractError("Parent VerifiedClaimEnvelope has no claims.")
    fields = (env.cluster_id, env.primary_metric_sha256, env.round_r, env.claims, env.gate45_score)
    expected = canonical_json_sha256(_envelope_body(fields))
    if env.envelope_sha256 != expected:
        raise ContractError(f"VerifiedClaimEnvelope digest mismatch: {env.envelope_sha256} != {expected}.")


def _collect_ratchet_reasons(
    parent: VerifiedClaimEnvelope,
    proposal: ExpansionProposal,
    regression_tol: float,
) -> list[str]:
    reasons: list[str] = []
    if proposal.primary_metric_sha256 != parent.primary_metric_sha256:
        reasons.append("PRIMARY_METRIC_DRIFT")
    if proposal.parent_c1_reverified_effect < parent.claims[0].effect - regression_tol:
        reasons.append("PARENT_CLAIM_DEGRADED")
    if not proposal.new_claims:
        reasons.append("NO_NEW_VERIFIED_CLAIMS")
    if proposal.gate45_regime_b_score <= parent.gate45_score:
        reasons.append("REGIME_B_NO_GAIN")
    return reasons


def _validate_proposal(proposal: ExpansionProposal, regression_tol: float) -> float:
    tol = _require_finite_float(regression_tol, "regression_tol")
    if tol < 0.0:
        raise ContractError(f"regression_tol must be >= 0, got {regression_tol!r}.")
    _require_non_negative_int(proposal.round_r, "proposal.round_r")
    _require_finite_float(proposal.parent_c1_reverified_effect, "proposal.parent_c1_reverified_effect")
    _require_finite_float(proposal.gate45_regime_b_score, "proposal.gate45_regime_b_score")
    if isinstance(proposal.forks_remaining, bool) or not isinstance(proposal.forks_remaining, int):
        raise ContractError(f"proposal.forks_remaining must be an int, got {proposal.forks_remaining!r}.")
    return tol


def ratchet_claim_envelope(
    parent: VerifiedClaimEnvelope,
    proposal: ExpansionProposal,
    *,
    regression_tol: float = 1e-6,
) -> RatchetDecision:
    """Atomically accept a strictly improving expansion or preserve parent unchanged."""
    _verify_envelope_integrity(parent)
    tol = _validate_proposal(proposal, regression_tol)
    reasons = _collect_ratchet_reasons(parent, proposal, tol)
    if reasons:
        route = "S11A_DIAG_NOTE" if proposal.forks_remaining <= 0 else "RETRY_EXPANSION"
        return RatchetDecision(False, parent, route, tuple(reasons))
    merged_claims = _validate_unique_receipts((*parent.claims, *proposal.new_claims))
    merged_round = max(parent.round_r, proposal.round_r, *(item.round_r for item in proposal.new_claims))
    merged = _assemble_envelope(
        parent.cluster_id, parent.primary_metric_sha256, merged_claims, (proposal.gate45_regime_b_score, merged_round)
    )
    return RatchetDecision(True, merged, None, ())


def save_verified_envelope(path: Path, env: VerifiedClaimEnvelope) -> None:
    """Persist a verified claim envelope atomically after digest verification."""
    _verify_envelope_integrity(env)
    payload = _envelope_body((env.cluster_id, env.primary_metric_sha256, env.round_r, env.claims, env.gate45_score))
    payload["envelope_sha256"] = env.envelope_sha256
    atomic_write_json(path, payload)


def _parse_receipt_mapping(raw: Any) -> VerifiedClaimReceipt:
    if not isinstance(raw, Mapping):
        raise ContractError("Envelope claim entry must be a mapping.")
    try:
        receipt = VerifiedClaimReceipt(
            claim_id=str(raw["claim_id"]),
            effect=float(raw["effect"]),
            p_value=float(raw["p_value"]),
            artifact_sha256=str(raw["artifact_sha256"]),
            round_r=_require_non_negative_int(raw["round_r"], "receipt.round_r"),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError(f"Malformed VerifiedClaimReceipt in envelope: {exc}") from exc
    _validate_receipt(receipt)
    return receipt


def _decode_json_dict(path: Path, label: str) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"Malformed JSON in {label} at {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ContractError(f"{label} at {path} must be a JSON object.")
    return raw


def load_verified_envelope(path: Path) -> VerifiedClaimEnvelope:
    """Load and cryptographically verify a persisted VerifiedClaimEnvelope."""
    raw = _decode_json_dict(path, "VerifiedClaimEnvelope")
    if set(raw.keys()) != _ENVELOPE_KEYS or raw.get("schema_version") != VERIFIED_ENVELOPE_SCHEMA:
        raise ContractError(f"Invalid VerifiedClaimEnvelope schema at {path}.")
    raw_claims = raw.get("claims")
    if not isinstance(raw_claims, list):
        raise ContractError("Envelope claims must be a list.")
    claims = _validate_unique_receipts([_parse_receipt_mapping(item) for item in raw_claims])
    env = VerifiedClaimEnvelope(
        cluster_id=_require_non_empty_str(raw["cluster_id"], "cluster_id"),
        primary_metric_sha256=_require_non_empty_str(raw["primary_metric_sha256"], "primary_metric_sha256"),
        round_r=_require_non_negative_int(raw["round_r"], "round_r"),
        claims=claims,
        gate45_score=_require_finite_float(raw["gate45_score"], "gate45_score"),
        envelope_sha256=_require_non_empty_str(raw["envelope_sha256"], "envelope_sha256"),
    )
    _verify_envelope_integrity(env)
    return env


class RegimeACache:
    """Atomic JSON cache storing Gate 4.5 Regime A records across expansion forks."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path

    @classmethod
    def for_run_dir(cls, run_dir: Path) -> RegimeACache:
        """Bind cache to the standard domain-1 proposal-check cache path."""
        return cls(run_dir / REGIME_A_CACHE_REL_PATH)

    def _entry_key(self, cluster_id: str, anchor_sha256: str) -> str:
        cid = _require_non_empty_str(cluster_id, "cluster_id")
        anchor = _require_non_empty_str(anchor_sha256, "anchor_sha256")
        return f"{cid}:{anchor}"

    def _load_entries(self) -> dict[str, dict[str, Any]]:
        if not self.cache_path.is_file():
            return {}
        raw = _decode_json_dict(self.cache_path, "RegimeACache")
        if raw.get("schema_version") != REGIME_A_CACHE_SCHEMA:
            raise ContractError(f"Unsupported RegimeACache schema_version: {raw.get('schema_version')!r}.")
        entries = raw.get("entries")
        if not isinstance(entries, dict):
            raise ContractError("RegimeACache entries must be a JSON object.")
        return entries

    def get(self, cluster_id: str, anchor_sha256: str) -> dict[str, Any] | None:
        """Return cached Regime A record copy, or None on cache miss."""
        entries = self._load_entries()
        record = entries.get(self._entry_key(cluster_id, anchor_sha256))
        return dict(record) if isinstance(record, Mapping) else None

    def put(self, cluster_id: str, anchor_sha256: str, record: Mapping[str, Any]) -> None:
        """Atomically persist one Regime A record keyed by cluster_id:anchor_sha256."""
        if not isinstance(record, Mapping):
            raise ContractError("RegimeACache record must be a mapping.")
        entries = self._load_entries()
        entries[self._entry_key(cluster_id, anchor_sha256)] = dict(record)
        atomic_write_json(self.cache_path, {"schema_version": REGIME_A_CACHE_SCHEMA, "entries": entries})


def _validate_ot2_outcome(outcome: Ot2OutcomeInput) -> None:
    _require_non_empty_str(outcome.cluster_id, "outcome.cluster_id")
    if outcome.outcome_kind not in _ALLOWED_OT2_OUTCOMES:
        raise ContractError(f"Unsupported OT2 outcome_kind: {outcome.outcome_kind!r}.")
    _require_non_empty_str(outcome.h0_class, "outcome.h0_class")
    _require_non_empty_str(outcome.assumption_sig, "outcome.assumption_sig")
    _require_non_empty_str(outcome.regime_sig, "outcome.regime_sig")
    _require_non_empty_str(outcome.artifact_sha256, "outcome.artifact_sha256")
    if outcome.confounder_z_pvalue is not None:
        _require_probability(outcome.confounder_z_pvalue, "outcome.confounder_z_pvalue")


def _resolve_ot2_state(outcome: Ot2OutcomeInput) -> tuple[bool, str, str]:
    if outcome.outcome_kind == "DISCONFIRMED_ON_Y_NEW":
        return False, GateB.DISCONFIRMED.value, "disconfirmed_on_y_new"
    z_p = outcome.confounder_z_pvalue
    if z_p is not None and z_p <= _DEFAULT_CONFOUNDER_ALPHA:
        return True, GateB.RESOLVED.value, "confounder_verified"
    return False, GateB.DISCONFIRMED.value, "confounder_unverified_downgraded"


def _ot2_digest(
    outcome: Ot2OutcomeInput, assumption_hash: str, gate_b_state: str, witness: str
) -> str:
    return canonical_json_sha256(
        {
            "cluster_id": outcome.cluster_id,
            "gate_b_state": gate_b_state,
            "assumption_hash": assumption_hash,
            "distribution_digest": outcome.regime_sig,
            "artifact_sha256": outcome.artifact_sha256,
            "witness": witness,
        }
    )


def _ot2_confounder_dict(outcome: Ot2OutcomeInput, digest: str) -> dict[str, Any]:
    sig = f"{outcome.h0_class.strip().lower()}:{outcome.assumption_sig.strip().lower()}"
    return {
        "record_id": f"ecl-{digest[:16]}",
        "kind": "protocol_confounder",
        "h0_class": outcome.h0_class,
        "normalized_signature": sig,
        "source_papers": [],
        "high_tier_papers": [],
        "artifact_sha256": outcome.artifact_sha256,
    }


def route_ot2_negative_outcome(outcome: Ot2OutcomeInput) -> MemoryIntent:
    """Emit an OT2-isolated MemoryIntent keeping DISCONFIRMED out of ECL."""
    _validate_ot2_outcome(outcome)
    is_resolved, gate_b_state, witness = _resolve_ot2_state(outcome)
    assumption_hash = canonical_json_sha256(outcome.assumption_sig.strip().lower())
    digest = _ot2_digest(outcome, assumption_hash, gate_b_state, witness)
    refutation = {
        "record_id": f"erl-{digest[:16]}",
        "assumption_hash": assumption_hash,
        "distribution_digest": outcome.regime_sig,
        "gate_b_state": gate_b_state,
        "fatality_witness": witness,
        "artifact_sha256": outcome.artifact_sha256,
    }
    payload: dict[str, Any] = {"gate_b_state": gate_b_state, "refutation": refutation}
    if is_resolved:
        payload["confounder"] = _ot2_confounder_dict(outcome, digest)
    return MemoryIntent(f"ot2-{digest[:24]}", outcome.cluster_id, "gate_b_negative", payload)
