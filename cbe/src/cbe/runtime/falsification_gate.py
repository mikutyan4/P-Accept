"""Wave commit-reveal, LORO/MDL significance gate, ticket adjudication, and ratchet."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from p_accept.proposal_gate import canonical_json_sha256

from cbe.contracts import ContractError, IsolationViolationError
from cbe.runtime.coverage_and_calibration import CalibrationResult, CoverageReport
from cbe.state.store import atomic_write_json

_ALLOWED_LOSS_KINDS = frozenset({"mse", "cross_entropy", "nll"})
COMMIT_DOMAIN_TAG = "cbe.confirm.v1"
FORBIDDEN_TICKET_KEYS = frozenset(
    {
        "expected_y",
        "expected_output",
        "expected_value",
        "expected_answer",
        "shell",
        "command",
        "bash",
        "exec",
        "cmd",
    }
)


class EvidenceScope(str, Enum):
    """Data-access scope tier for an evaluation wave."""

    EXPLORE = "EXPLORE"
    CHALLENGE = "CHALLENGE"
    CONFIRM = "CONFIRM"


class GateVerdict(str, Enum):
    """Final monotonic ratchet verdict for a candidate."""

    PROMOTE_TO_CHAMPION = "PROMOTE_TO_CHAMPION"
    RETAIN_CHAMPION = "RETAIN_CHAMPION"
    ROLLBACK_TO_CHAMPION = "ROLLBACK_TO_CHAMPION"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class TicketStatus(str, Enum):
    """Adjudication outcome for a falsifier ticket."""

    INVALID = "INVALID"
    FLAKY = "FLAKY"
    SHARED_FAILURE = "SHARED_FAILURE"
    REFUTED = "REFUTED"
    VERIFIED_REGRESSION = "VERIFIED_REGRESSION"
    VERIFIED_CONTRACT_FAILURE = "VERIFIED_CONTRACT_FAILURE"


class TicketSeverity(str, Enum):
    """Impact classification for an adjudicated falsifier ticket."""

    BLOCK = "BLOCK"
    REPAIR = "REPAIR"
    ADVISORY = "ADVISORY"


@dataclass(frozen=True)
class WaveCommitRequest:
    """Inputs for creating a cryptographic Wave-3 commitment before oracle reveal."""

    wave_id: str
    candidate_sha256: str
    x3_points: tuple[Any, ...]
    scope: EvidenceScope = EvidenceScope.CONFIRM
    commit_dir: Path | None = None


@dataclass(frozen=True)
class WaveCommitment:
    """Immutable pre-reveal commitment binding candidate digest and X_3 queries."""

    wave_id: str
    scope: EvidenceScope
    candidate_sha256: str
    x3_canonical_sha256: str
    nonce: str
    commit_merkle_root: str
    n_points: int
    schema_version: str = "cbe.v1.wave_commitment"

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "wave_id": self.wave_id,
            "scope": self.scope.value,
            "candidate_sha256": self.candidate_sha256,
            "x3_canonical_sha256": self.x3_canonical_sha256,
            "commit_merkle_root": self.commit_merkle_root,
            "n_points": self.n_points,
        }


@dataclass(frozen=True)
class MdlCheckResult:
    """BIC / MDL complexity floor evaluation between incumbent and candidate."""

    passed: bool
    delta_nll: float
    bic_floor: float
    mdl_delta_bits: float
    delta_eff_params: float
    n_eval: int


@dataclass(frozen=True)
class SignificanceRequest:
    """Inputs for paired sign-flip superiority, boundary CV, and MDL checks."""

    incumbent_losses: np.ndarray
    candidate_losses: np.ndarray
    min_effect: float = 0.0
    alpha_total: float = 0.05
    attempt_k: int = 1
    max_attempts: int = 3
    slab_ids: np.ndarray | None = None
    boundary_tol: float = 0.05
    delta_eff_params: float = 0.0
    n_permutations: int = 4096
    seed: int = 0
    incumbent_nll_sum: float | None = None
    candidate_nll_sum: float | None = None
    loss_kind: str = "mse"


@dataclass(frozen=True)
class SignificanceResult:
    """Outcome of paired permutation, boundary slab, and MDL checks."""

    passed: bool
    status: str
    p_value: float
    alpha_k: float
    mean_improvement: float
    boundary_ratio: float | None
    mdl_passed: bool
    mdl_delta_bits: float
    reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class FalsificationTicket:
    """Validated declarative falsifier ticket (never carries expected outputs)."""

    ticket_id: str
    category: str
    adversarial_queries: tuple[Mapping[str, Any], ...]
    invariant_kind: str | None
    summary: str
    valid: bool
    status: TicketStatus | None
    reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class TicketOutcomeSet:
    """Deterministic repetition outcomes for one system on a falsifier ticket."""

    passed_reps: tuple[bool, ...]
    contract_violations: tuple[str, ...] = ()
    numeric_errors: tuple[float, ...] = ()
    regression_tol: float = 1e-6


@dataclass(frozen=True)
class TicketAdjudication:
    """Controller verdict for a single falsifier ticket."""

    ticket_id: str
    status: TicketStatus
    severity: TicketSeverity
    kept: bool
    reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class HygieneReport:
    """Repository cleanliness and source audit result."""

    dirty_count: int
    source_audit_passed: bool
    reason_codes: tuple[str, ...] = ()


@dataclass(frozen=True)
class PromotionGateRequest:
    """Full evidence bundle evaluated by the monotonic Champion Ratchet."""

    candidate_sha256: str
    champion_sha256: str
    candidate_score: float
    champion_score: float
    hygiene: HygieneReport
    coverage: CoverageReport
    calibration: CalibrationResult
    significance: SignificanceResult
    adjudications: tuple[TicketAdjudication, ...] = ()
    round_index: int = 1
    baseline_sha256: str = ""


@dataclass(frozen=True)
class PromotionReceipt:
    """Immutable receipt persisted atomically after promotion gate evaluation."""

    verdict: GateVerdict
    promoted: bool
    active_champion_sha256: str
    active_champion_score: float
    candidate_sha256: str
    prior_champion_sha256: str
    round_index: int
    hygiene_passed: bool
    coverage_passed: bool
    calibration_passed: bool
    significance_status: str
    blocking_ticket_ids: tuple[str, ...]
    reason_codes: tuple[str, ...]
    receipt_sha256: str
    schema_version: str = "cbe.v1.promotion_receipt"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "verdict": self.verdict.value,
            "promoted": self.promoted,
            "active_champion_sha256": self.active_champion_sha256,
            "active_champion_score": self.active_champion_score,
            "candidate_sha256": self.candidate_sha256,
            "prior_champion_sha256": self.prior_champion_sha256,
            "round_index": self.round_index,
            "hygiene_passed": self.hygiene_passed,
            "coverage_passed": self.coverage_passed,
            "calibration_passed": self.calibration_passed,
            "significance_status": self.significance_status,
            "blocking_ticket_ids": list(self.blocking_ticket_ids),
            "reason_codes": list(self.reason_codes),
            "receipt_sha256": self.receipt_sha256,
        }


def _to_json_native(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_to_json_native(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _to_json_native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_native(v) for v in value]
    return value


def _compute_commit_root(nonce: str, payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    prefix = f"{COMMIT_DOMAIN_TAG}|{nonce}|".encode("utf-8")
    return hashlib.sha256(prefix + encoded).hexdigest()


def compute_wave3_budget(
    b_max: int, n_12: int, *, explore_frac: float = 0.75, min_wave3: int = 4
) -> int:
    """Compute reserved Wave-3 confirmation budget enforcing exploration caps."""
    if b_max <= 0 or n_12 < 0 or n_12 >= b_max:
        return 0
    if not (0.0 < explore_frac <= 1.0) or min_wave3 < 0:
        raise ContractError("Invalid explore_frac or min_wave3.")
    explore_cap = math.floor(explore_frac * b_max)
    remaining = b_max - n_12
    floor_target = min(min_wave3, remaining)
    reserve_frac = 1.0 - explore_frac
    effective_n12 = min(n_12, explore_cap) if explore_cap > 0 else n_12
    proportional = math.ceil(reserve_frac * effective_n12)
    return int(min(remaining, max(floor_target, proportional)))


def create_wave_commitment(req: WaveCommitRequest) -> WaveCommitment:
    """Create a cryptographic SHA-256 commit record prior to Wave-3 oracle reveal."""
    if not req.wave_id.strip() or not req.candidate_sha256.strip():
        raise ContractError("wave_id and candidate_sha256 must be non-empty.")
    x3_sha = canonical_json_sha256(_to_json_native(req.x3_points))
    nonce = secrets.token_hex(32)
    payload = {
        "wave_id": req.wave_id,
        "scope": req.scope.value,
        "candidate_sha256": req.candidate_sha256,
        "x3_canonical_sha256": x3_sha,
        "n_points": len(req.x3_points),
    }
    root = _compute_commit_root(nonce, payload)
    commitment = WaveCommitment(req.wave_id, req.scope, req.candidate_sha256, x3_sha, nonce, root, len(req.x3_points))
    if req.commit_dir is not None:
        atomic_write_json(req.commit_dir / f"{req.wave_id}.commitment.json", commitment.to_public_dict())
        atomic_write_json(req.commit_dir / f"{req.wave_id}.nonce.json", {"wave_id": req.wave_id, "nonce": nonce})
    return commitment


def verify_wave_commitment(
    commitment: WaveCommitment, observed_candidate_sha: str, observed_x3: Sequence[Any]
) -> None:
    """Verify candidate digest, X_3 canonical hash, and Merkle root; fail closed."""
    if not hmac.compare_digest(observed_candidate_sha, commitment.candidate_sha256):
        raise IsolationViolationError("Wave commitment violation: candidate_sha256 mismatch.")
    observed_x3_sha = canonical_json_sha256(_to_json_native(list(observed_x3)))
    if not hmac.compare_digest(observed_x3_sha, commitment.x3_canonical_sha256):
        raise IsolationViolationError("Wave commitment violation: X_3 canonical hash mismatch.")
    payload = {
        "wave_id": commitment.wave_id,
        "scope": commitment.scope.value,
        "candidate_sha256": observed_candidate_sha,
        "x3_canonical_sha256": observed_x3_sha,
        "n_points": len(observed_x3),
    }
    expected_root = _compute_commit_root(commitment.nonce, payload)
    if not hmac.compare_digest(expected_root, commitment.commit_merkle_root):
        raise IsolationViolationError("Wave commitment violation: Merkle root mismatch.")


def build_loro_splits(X: np.ndarray, n_slabs: int = 5) -> np.ndarray:
    """Partition samples into contiguous quantile slabs along top principal axis."""
    matrix = np.asarray(X, dtype=np.float64)
    if matrix.ndim != 2 or not np.all(np.isfinite(matrix)):
        raise ContractError("X must be a finite 2D array.")
    n_samples = matrix.shape[0]
    if n_slabs < 2 or n_samples < n_slabs:
        raise ContractError("n_slabs must be >= 2 and <= number of samples.")
    centered = matrix - np.mean(matrix, axis=0)
    stds = np.std(centered, axis=0)
    scaled = centered / np.where(stds > 1e-12, stds, 1.0)
    _, _, vt = np.linalg.svd(scaled, full_matrices=False)
    proj = scaled @ vt[0]
    order = np.argsort(proj, kind="mergesort")
    slabs = np.empty(n_samples, dtype=np.int64)
    for rank, idx in enumerate(order):
        slabs[idx] = (rank * n_slabs) // n_samples
    return slabs


def alpha_for_attempt(alpha_total: float, attempt_k: int, max_attempts: int = 3) -> float:
    """Compute alpha-spending budget ``alpha_total / 2**k`` and reject extra attempts."""
    if not (0.0 < alpha_total < 1.0) or attempt_k < 1 or max_attempts < 1:
        raise ContractError("Invalid alpha_total, attempt_k, or max_attempts.")
    if attempt_k > max_attempts:
        raise ContractError(f"Attempt {attempt_k} exceeds max_attempts={max_attempts}.")
    return alpha_total / float(2**attempt_k)


def _compute_mse_mdl_gain(
    inc_sum: float, cand_sum: float, n_obs: int, dp_pos: float
) -> tuple[float, bool, float]:
    mse_inc = max(float(inc_sum) / n_obs, 0.0)
    mse_cand = max(float(cand_sum) / n_obs, 0.0)
    eps = max(1e-30, 1e-12 * max(mse_inc, mse_cand))
    gain = 0.5 * n_obs * math.log((mse_inc + eps) / (mse_cand + eps))
    bic_floor = 0.5 * dp_pos * math.log(max(n_obs, 2))
    passed = gain > bic_floor if dp_pos > 0.0 else mse_cand <= mse_inc
    return gain, passed, bic_floor


# clean-code-guard exception: preserves legacy 4-arg positional signature while adding optional loss_kind.
def compute_mdl_delta_bits(
    incumbent_nll_sum: float, candidate_nll_sum: float, delta_eff_params: float, n_eval: int, *, loss_kind: str = "nll"
) -> MdlCheckResult:
    """Compare loss reduction against the BIC/MDL complexity floor."""
    if loss_kind not in _ALLOWED_LOSS_KINDS:
        raise ContractError(f"Unsupported loss_kind: {loss_kind!r}")
    n_obs = max(int(n_eval), 1)
    n_safe = max(n_obs, 2)
    dp_pos = max(float(delta_eff_params), 0.0)
    if loss_kind == "mse":
        delta_nll, passed, bic_floor = _compute_mse_mdl_gain(incumbent_nll_sum, candidate_nll_sum, n_obs, dp_pos)
    else:
        delta_nll = float(incumbent_nll_sum) - float(candidate_nll_sum)
        bic_floor = 0.5 * dp_pos * math.log(n_safe)
        passed = delta_nll > bic_floor
    return MdlCheckResult(passed, delta_nll, bic_floor, (bic_floor - delta_nll) / math.log(2.0), float(delta_eff_params), n_safe)


def compute_scale_invariant_mdl(
    incumbent_losses: np.ndarray,
    candidate_losses: np.ndarray,
    delta_eff_params: float,
    *,
    loss_kind: str = "mse",
) -> MdlCheckResult:
    """Compute scale-invariant BIC/MDL check directly from per-sample loss arrays."""
    inc = np.asarray(incumbent_losses, dtype=np.float64)
    cand = np.asarray(candidate_losses, dtype=np.float64)
    if inc.ndim != 1 or cand.shape != inc.shape or inc.size < 1:
        raise ContractError("Losses must be non-empty aligned 1D arrays.")
    return compute_mdl_delta_bits(
        float(np.sum(inc)), float(np.sum(cand)), delta_eff_params, int(inc.size), loss_kind=loss_kind
    )


def _paired_sign_flip_p(diffs: np.ndarray, n_permutations: int, seed: int) -> float:
    n_units = diffs.size
    obs = float(np.mean(diffs))
    if n_units <= 12:
        n_total = 1 << n_units
        bits = (np.arange(n_total, dtype=np.uint32)[:, None] >> np.arange(n_units, dtype=np.uint32)) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        perm_means = (signs @ diffs) / float(n_units)
        return float(np.sum(perm_means >= obs - 1e-15) / n_total)
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_permutations, n_units))
    perm_means = (signs @ diffs) / float(n_units)
    return float((1 + int(np.sum(perm_means >= obs - 1e-15))) / (n_permutations + 1))


def _check_boundary_slabs(
    inc_losses: np.ndarray, cand_losses: np.ndarray, slab_ids: np.ndarray | None, tol: float
) -> tuple[bool, float | None]:
    if slab_ids is None:
        return True, None
    slabs = np.asarray(slab_ids, dtype=np.int64)
    if slabs.shape != inc_losses.shape:
        raise ContractError("slab_ids shape must match losses shape.")
    outer = (slabs == int(np.min(slabs))) | (slabs == int(np.max(slabs)))
    inc_b = float(np.mean(inc_losses[outer]))
    cand_b = float(np.mean(cand_losses[outer]))
    if inc_b > 0.0:
        ratio = cand_b / inc_b
        return cand_b <= (1.0 + tol) * inc_b, ratio
    if inc_b < 0.0:
        return cand_b <= inc_b + tol * abs(inc_b), cand_b / inc_b
    return cand_b <= tol, None


@dataclass(frozen=True)
class _SignificanceSummary:
    mean_imp: float
    min_effect: float
    p_val: float
    alpha_k: float
    boundary_ok: bool
    mdl_ok: bool


def evaluate_significance(req: SignificanceRequest) -> SignificanceResult:
    """Run paired sign-flip test, outer-slab non-blowup check, and MDL floor."""
    inc = np.asarray(req.incumbent_losses, dtype=np.float64)
    cand = np.asarray(req.candidate_losses, dtype=np.float64)
    if inc.ndim != 1 or cand.shape != inc.shape or inc.size < 1:
        raise ContractError("Losses must be non-empty aligned 1D arrays.")
    alpha_k = alpha_for_attempt(req.alpha_total, req.attempt_k, req.max_attempts)
    raw_improvement = inc - cand
    mean_imp = float(np.mean(raw_improvement))
    p_val = _paired_sign_flip_p(raw_improvement - req.min_effect, req.n_permutations, req.seed)
    boundary_ok, boundary_ratio = _check_boundary_slabs(inc, cand, req.slab_ids, req.boundary_tol)
    mdl_res = _evaluate_optional_mdl(req, inc, cand)
    summary = _SignificanceSummary(mean_imp, req.min_effect, p_val, alpha_k, boundary_ok, mdl_res.passed)
    reasons = _significance_reasons(summary)
    status = _classify_significance_status(summary)
    return SignificanceResult(status == "PASS", status, p_val, alpha_k, mean_imp, boundary_ratio, mdl_res.passed, mdl_res.mdl_delta_bits, reasons)


def _evaluate_optional_mdl(
    req: SignificanceRequest, inc: np.ndarray, cand: np.ndarray
) -> MdlCheckResult:
    inc_sum = req.incumbent_nll_sum if req.incumbent_nll_sum is not None else float(np.sum(inc))
    cand_sum = req.candidate_nll_sum if req.candidate_nll_sum is not None else float(np.sum(cand))
    if req.delta_eff_params <= 0.0:
        return MdlCheckResult(True, inc_sum - cand_sum, 0.0, (cand_sum - inc_sum) / math.log(2.0), req.delta_eff_params, inc.size)
    return compute_mdl_delta_bits(inc_sum, cand_sum, req.delta_eff_params, inc.size, loss_kind=req.loss_kind)


def _significance_reasons(summary: _SignificanceSummary) -> tuple[str, ...]:
    reasons: list[str] = []
    if not summary.boundary_ok:
        reasons.append("BOUNDARY_SLAB_BLOWUP")
    if not summary.mdl_ok:
        reasons.append("MDL_COMPLEXITY_FLOOR_FAILED")
    if summary.mean_imp <= summary.min_effect:
        reasons.append("INSUFFICIENT_EFFECT_SIZE")
    if summary.p_val > summary.alpha_k:
        reasons.append("P_VALUE_ABOVE_ALPHA_K")
    return tuple(reasons)


def _classify_significance_status(summary: _SignificanceSummary) -> str:
    if not summary.boundary_ok or not summary.mdl_ok:
        return "REJECT"
    if summary.p_val <= summary.alpha_k and summary.mean_imp > summary.min_effect:
        return "PASS"
    if summary.mean_imp <= 0.0:
        return "REJECT"
    return "INCONCLUSIVE"


def _contains_forbidden_key(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        for key, child in obj.items():
            if str(key).lower() in FORBIDDEN_TICKET_KEYS or _contains_forbidden_key(child):
                return True
    elif isinstance(obj, (list, tuple)):
        return any(_contains_forbidden_key(item) for item in obj)
    return False


def _extract_ticket_queries(raw: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    raw_queries = raw.get("adversarial_queries", ())
    if not isinstance(raw_queries, Sequence) or isinstance(raw_queries, (str, bytes)):
        return ()
    return tuple(q for q in raw_queries if isinstance(q, Mapping))


def validate_falsifier_ticket(raw: Mapping[str, Any]) -> FalsificationTicket:
    """Validate declarative falsifier ticket schema and reject forbidden assertions."""
    ticket_id = str(raw.get("ticket_id", "")).strip()
    category = str(raw.get("category", "")).strip()
    summary = str(raw.get("summary", "")).strip()
    queries = _extract_ticket_queries(raw)
    inv_kind = str(raw["invariant_kind"]).strip() if raw.get("invariant_kind") else None
    reasons: list[str] = []
    if not ticket_id or not category:
        reasons.append("MISSING_TICKET_IDENTITY")
    if _contains_forbidden_key(raw):
        reasons.append("FORBIDDEN_ASSERTION_OR_COMMAND")
    if not queries and not inv_kind:
        reasons.append("PROSE_ONLY_TICKET")
    if reasons:
        return FalsificationTicket(ticket_id, category, queries, inv_kind, summary, False, TicketStatus.INVALID, tuple(reasons))
    return FalsificationTicket(ticket_id, category, queries, inv_kind, summary, True, None, ())


def _adjudicate_numeric_diff(
    base_out: TicketOutcomeSet, cand_out: TicketOutcomeSet
) -> tuple[bool, TicketSeverity]:
    if not base_out.numeric_errors or not cand_out.numeric_errors:
        return False, TicketSeverity.ADVISORY
    delta = float(np.mean(cand_out.numeric_errors)) - float(np.mean(base_out.numeric_errors))
    if delta > cand_out.regression_tol:
        return True, TicketSeverity.REPAIR
    if delta > 0.0:
        return True, TicketSeverity.ADVISORY
    return False, TicketSeverity.ADVISORY


def adjudicate_ticket(
    ticket: FalsificationTicket,
    *,
    baseline_outcomes: TicketOutcomeSet,
    candidate_outcomes: TicketOutcomeSet,
) -> TicketAdjudication:
    """Adjudicate a falsifier ticket across repeated incumbent vs candidate runs."""
    if not ticket.valid or ticket.status == TicketStatus.INVALID:
        return TicketAdjudication(ticket.ticket_id, TicketStatus.INVALID, TicketSeverity.ADVISORY, False, ticket.reason_codes)
    if not baseline_outcomes.passed_reps or not candidate_outcomes.passed_reps:
        return TicketAdjudication(ticket.ticket_id, TicketStatus.INVALID, TicketSeverity.ADVISORY, False, ("EMPTY_OUTCOMES",))
    if len(set(baseline_outcomes.passed_reps)) > 1 or len(set(candidate_outcomes.passed_reps)) > 1:
        return TicketAdjudication(ticket.ticket_id, TicketStatus.FLAKY, TicketSeverity.ADVISORY, False, ("NON_DETERMINISTIC_REPS",))
    return _adjudicate_deterministic(ticket.ticket_id, baseline_outcomes, candidate_outcomes)


def _adjudicate_deterministic(
    ticket_id: str, base_out: TicketOutcomeSet, cand_out: TicketOutcomeSet
) -> TicketAdjudication:
    base_ok = base_out.passed_reps[0]
    cand_ok = cand_out.passed_reps[0]
    if not base_ok and not cand_ok:
        return TicketAdjudication(ticket_id, TicketStatus.SHARED_FAILURE, TicketSeverity.ADVISORY, False, ("SHARED_BASELINE_FAILURE",))
    if cand_out.contract_violations and not base_out.contract_violations:
        return TicketAdjudication(ticket_id, TicketStatus.VERIFIED_CONTRACT_FAILURE, TicketSeverity.BLOCK, True, cand_out.contract_violations)
    regressed, severity = _adjudicate_numeric_diff(base_out, cand_out)
    if regressed:
        return TicketAdjudication(ticket_id, TicketStatus.VERIFIED_REGRESSION, severity, True, ("NUMERIC_REGRESSION",))
    if cand_ok:
        return TicketAdjudication(ticket_id, TicketStatus.REFUTED, TicketSeverity.ADVISORY, False, ("CANDIDATE_PASSED",))
    return TicketAdjudication(ticket_id, TicketStatus.VERIFIED_REGRESSION, TicketSeverity.REPAIR, True, ("CANDIDATE_ONLY_FAILURE",))


def filter_verified_tickets(
    adjudications: Sequence[TicketAdjudication],
) -> tuple[list[TicketAdjudication], bool]:
    """Drop non-falsifying tickets and report early-accept eligibility."""
    kept_statuses = {TicketStatus.VERIFIED_REGRESSION, TicketStatus.VERIFIED_CONTRACT_FAILURE}
    surviving = [adj for adj in adjudications if adj.kept and adj.status in kept_statuses]
    return surviving, len(surviving) == 0


def _collect_gate_reasons(
    req: PromotionGateRequest, blocking_ids: tuple[str, ...]
) -> tuple[bool, tuple[str, ...]]:
    hygiene_ok = req.hygiene.dirty_count == 0 and req.hygiene.source_audit_passed
    reasons: list[str] = []
    if not hygiene_ok:
        reasons.extend(req.hygiene.reason_codes or ("HYGIENE_FAILED",))
    if not req.coverage.passed:
        reasons.extend(req.coverage.reason_codes)
    if not req.calibration.passed:
        reasons.extend(req.calibration.reason_codes)
    if not req.significance.passed:
        reasons.extend(req.significance.reason_codes)
    if blocking_ids:
        reasons.append("BLOCKING_FALSIFIER_TICKET")
    if req.candidate_score < req.champion_score:
        reasons.append("SCORE_REGRESSION_VS_CHAMPION")
    return hygiene_ok, tuple(dict.fromkeys(reasons))


def _non_sig_blockers(req: PromotionGateRequest, hygiene_ok: bool, blocking_ids: tuple[str, ...]) -> tuple[bool, bool]:
    non_sig_ok = hygiene_ok and req.coverage.passed and req.calibration.passed and not blocking_ids
    must_rollback = any((not hygiene_ok, not req.calibration.passed, bool(blocking_ids), req.candidate_score < req.champion_score, req.significance.status == "REJECT"))
    return non_sig_ok, must_rollback


def _choose_verdict(
    req: PromotionGateRequest, hygiene_ok: bool, blocking_ids: tuple[str, ...]
) -> tuple[GateVerdict, bool, str, float]:
    non_sig_ok, must_rollback = _non_sig_blockers(req, hygiene_ok, blocking_ids)
    score_ok = req.candidate_score >= req.champion_score
    if non_sig_ok and score_ok and req.significance.passed and req.significance.status == "PASS":
        return GateVerdict.PROMOTE_TO_CHAMPION, True, req.candidate_sha256, req.candidate_score
    if non_sig_ok and score_ok and req.significance.status == "INCONCLUSIVE":
        return GateVerdict.INSUFFICIENT_EVIDENCE, False, req.champion_sha256, req.champion_score
    verdict = GateVerdict.ROLLBACK_TO_CHAMPION if must_rollback else GateVerdict.RETAIN_CHAMPION
    return verdict, False, req.champion_sha256, req.champion_score


def _receipt_core_dict(
    req: PromotionGateRequest,
    verdict_tuple: tuple[GateVerdict, bool, str, float],
    gate_flags: tuple[bool, tuple[str, ...], tuple[str, ...]],
) -> dict[str, Any]:
    verdict, promoted, active_sha, active_score = verdict_tuple
    hygiene_ok, blocking_ids, reasons = gate_flags
    return {
        "schema_version": "cbe.v1.promotion_receipt", "verdict": verdict.value,
        "promoted": promoted, "active_champion_sha256": active_sha,
        "active_champion_score": active_score, "candidate_sha256": req.candidate_sha256,
        "prior_champion_sha256": req.champion_sha256, "round_index": req.round_index,
        "hygiene_passed": hygiene_ok, "coverage_passed": req.coverage.passed,
        "calibration_passed": req.calibration.passed, "significance_status": req.significance.status,
        "blocking_ticket_ids": list(blocking_ids), "reason_codes": list(reasons),
    }


def evaluate_promotion_gate(req: PromotionGateRequest) -> PromotionReceipt:
    """Evaluate all promotion gates and apply the monotonic Champion Ratchet."""
    surviving, _ = filter_verified_tickets(req.adjudications)
    blocking_ids = tuple(t.ticket_id for t in surviving if t.severity == TicketSeverity.BLOCK)
    hygiene_ok, reasons = _collect_gate_reasons(req, blocking_ids)
    verdict_tuple = _choose_verdict(req, hygiene_ok, blocking_ids)
    verdict, promoted, active_sha, active_score = verdict_tuple
    core = _receipt_core_dict(req, verdict_tuple, (hygiene_ok, blocking_ids, reasons))
    return PromotionReceipt(
        verdict, promoted, active_sha, active_score, req.candidate_sha256,
        req.champion_sha256, req.round_index, hygiene_ok, req.coverage.passed,
        req.calibration.passed, req.significance.status, blocking_ids, reasons,
        canonical_json_sha256(core),
    )


def write_promotion_receipt(path: Path, receipt: PromotionReceipt) -> None:
    """Persist a promotion receipt atomically with fsync."""
    atomic_write_json(path, receipt.to_dict())
