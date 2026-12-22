"""Domain-general subspace coverage, quantile calibration, and decision derivation."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from cbe.contracts import ContractError

BoundsSpec = tuple[tuple[float, float] | None, ...]
PIT_ALPHA_REF = 0.05
STATIC_FITTED_PIT_MIN = 0.01
MAX_DECISION_JSON_BYTES = 4096
NARROW_SPAN_THRESHOLD = 0.15
CONSTANT_STD_TOL = 1e-8
COLLINEAR_SV_RATIO_TOL = 1e-4
LOW_VARIANCE_SV_RATIO = 1e-2
COVERAGE_LOW_BOUND = 0.45
COVERAGE_HIGH_BOUND = 0.995
COVERAGE_P_THRESHOLD = 1e-3
DATA_COUPLE_DIFF_TOL = 1e-12
BOUNDS_OVERFLOW_MULT = 1000.0
NOMINAL_INTERVAL_PROB = 0.80


class AxisActivity(str, Enum):
    """Identification status for a single input dimension."""

    ACTIVE = "ACTIVE"
    UNKNOWN = "UNKNOWN"
    STRUCTURALLY_FIXED = "STRUCTURALLY_FIXED"


@dataclass(frozen=True)
class CoverageRequest:
    """Inputs for active-dimension and SVD subspace coverage analysis."""

    query_matrix: np.ndarray
    dim_names: tuple[str, ...]
    bounds: BoundsSpec = ()
    structurally_fixed: frozenset[str] = frozenset()


@dataclass(frozen=True)
class AxisCoverage:
    """Coverage classification for one input dimension."""

    name: str
    activity: AxisActivity
    unique_count: int
    span_ratio: float | None
    reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class CoverageReport:
    """Summary of per-axis identification and subspace rank diagnostics."""

    passed: bool
    n_samples: int
    n_dims: int
    axes: tuple[AxisCoverage, ...]
    constant_axes: tuple[str, ...]
    narrow_span_axes: tuple[str, ...]
    effective_rank: float
    singular_value_ratio: float
    collinear_probes: bool
    reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class QuantileCheckResult:
    """Structural validation outcome for a single quantile forecast row."""

    valid: bool
    reason_codes: tuple[str, ...]
    dispersion_80: float | None


@dataclass(frozen=True)
class CalibrationRequest:
    """Inputs for quantile structural, CRPS baseline, coverage, and coupling checks."""

    y_true: np.ndarray
    q_pred: np.ndarray
    y_point_pred: np.ndarray | None = None
    train_residuals: np.ndarray | None = None
    tau_grid: np.ndarray | None = None
    baseline_tol: float = 1e-9
    perturbed_q_pred: np.ndarray | None = None
    target_delta_nonzero: bool = False
    physical_bounds: tuple[float, float] | None = None
    allow_static_fitted: bool = False


@dataclass(frozen=True)
class CalibrationResult:
    """Outcome of proper-score calibration and anti-magic-constant verification."""

    passed: bool
    structural_valid: bool
    candidate_crps: float
    baseline_crps: float
    signed_proper_score: float
    coverage_80: float
    coverage_binomial_p: float
    data_coupled: bool | None
    reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class DecisionItem:
    """Specification for one deterministic threshold-based decision."""

    item_id: str
    action_type: str
    threshold: float
    cost_c: float
    weight: float = 1.0
    prior_d0: float = 0.50


@dataclass(frozen=True)
class DecisionRequest:
    """Batch request for the 4-step deterministic decision derivation."""

    items: tuple[DecisionItem, ...]
    quantiles_by_item: Mapping[str, Sequence[float]]
    decision_direction: str
    confidence_scale: float = 1.0
    temperature: float = 0.10
    tau_grid: np.ndarray | None = None
    calibration_n: int = 0
    pit_pvalue: float | None = None
    calibration_passed: bool = True
    ood_weights: Mapping[str, float] | None = None
    laplace_kappa: float = 2.0


@dataclass(frozen=True)
class DecisionResult:
    """Bounded, re-parsed decision values derived from quantile forecasts."""

    decisions: dict[str, float]
    probabilities: dict[str, float]
    canonical_json_bytes: int
    passed: bool
    reason_codes: tuple[str, ...]


def _resolve_tau_grid(count: int, tau_grid: np.ndarray | None) -> np.ndarray:
    if tau_grid is None:
        return np.linspace(0.01, 0.99, count, dtype=np.float64)
    grid = np.asarray(tau_grid, dtype=np.float64)
    if grid.ndim != 1 or grid.size != count or not np.all(np.isfinite(grid)):
        raise ContractError("tau_grid must be a finite 1D array matching quantile count.")
    if np.any(grid <= 0.0) or np.any(grid >= 1.0) or np.any(np.diff(grid) <= 0.0):
        raise ContractError("tau_grid must be strictly increasing inside (0, 1).")
    return grid


def _coerce_matrix_2d(query_matrix: np.ndarray, dim_names: tuple[str, ...]) -> np.ndarray:
    matrix = np.asarray(query_matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 1:
        raise ContractError("query_matrix must be a non-empty 2D array.")
    if not np.all(np.isfinite(matrix)):
        raise ContractError("query_matrix must contain only finite values.")
    if len(dim_names) != matrix.shape[1]:
        raise ContractError("dim_names length must match query_matrix columns.")
    return matrix


def _normalize_bounds(bounds: BoundsSpec, n_dims: int) -> BoundsSpec:
    if not bounds:
        return tuple(None for _ in range(n_dims))
    if len(bounds) != n_dims:
        raise ContractError("bounds length must match dim_names length.")
    for pair in bounds:
        if pair is None:
            continue
        low, high = pair
        if not (math.isfinite(low) and math.isfinite(high)) or low > high:
            raise ContractError(f"Invalid bounds pair: {pair!r}")
    return bounds


def _axis_span_ratio(col: np.ndarray, bound: tuple[float, float] | None) -> float | None:
    if bound is None or bound[1] <= bound[0]:
        return None
    return float((np.max(col) - np.min(col)) / (bound[1] - bound[0]))


def _classify_axis(
    name: str,
    col: np.ndarray,
    bound: tuple[float, float] | None,
    structurally_fixed: frozenset[str],
) -> AxisCoverage:
    unique_count = int(np.unique(col).size)
    if name in structurally_fixed or (bound is not None and bound[0] == bound[1]):
        return AxisCoverage(name, AxisActivity.STRUCTURALLY_FIXED, unique_count, 0.0, ())
    reasons: list[str] = []
    span_ratio = _axis_span_ratio(col, bound)
    scale = max(abs(float(np.median(col))), 1.0)
    if unique_count < min(3, col.size) or float(np.std(col)) / scale < CONSTANT_STD_TOL:
        reasons.append("CONSTANT_AXIS")
        activity = AxisActivity.UNKNOWN
    else:
        activity = AxisActivity.ACTIVE
    if span_ratio is not None and span_ratio < NARROW_SPAN_THRESHOLD:
        reasons.append("NARROW_SPAN")
    return AxisCoverage(name, activity, unique_count, span_ratio, tuple(reasons))


def _robustly_scale_matrix(matrix: np.ndarray) -> np.ndarray:
    medians = np.median(matrix, axis=0)
    centered = matrix - medians
    q75, q25 = np.percentile(centered, [75, 25], axis=0)
    iqr = q75 - q25
    stds = np.std(centered, axis=0)
    scales = np.where(iqr > CONSTANT_STD_TOL, iqr, np.where(stds > CONSTANT_STD_TOL, stds, 1.0))
    return centered / scales


def _svd_subspace_metrics(matrix: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
    n_samples, n_dims = matrix.shape
    scaled = _robustly_scale_matrix(matrix)
    _, raw_sv, vt = np.linalg.svd(scaled, full_matrices=True)
    singular_values = np.zeros(n_dims, dtype=np.float64)
    singular_values[: min(n_samples, n_dims)] = raw_sv[:n_dims]
    energy = float(np.sum(singular_values * singular_values))
    if energy <= 0.0:
        return 0.0, 0.0, singular_values, vt
    probs = (singular_values * singular_values) / energy
    pos = probs[probs > 0.0]
    effective_rank = float(math.exp(-float(np.sum(pos * np.log(pos)))))
    sv_ratio = float(singular_values[-1] / singular_values[0]) if singular_values[0] > 0.0 else 0.0
    return effective_rank, sv_ratio, singular_values, vt


def _compute_svd_flags(matrix: np.ndarray) -> tuple[float, float, bool]:
    n_samples, n_dims = matrix.shape
    eff_rank, sv_ratio, _, _ = _svd_subspace_metrics(matrix)
    collinear = n_samples >= 2 * n_dims and (
        sv_ratio < COLLINEAR_SV_RATIO_TOL or eff_rank < n_dims - 0.5
    )
    return eff_rank, sv_ratio, collinear


def compute_coverage(req: CoverageRequest) -> CoverageReport:
    """Classify per-axis identification and detect collinear query subspaces."""
    matrix = _coerce_matrix_2d(req.query_matrix, req.dim_names)
    bounds = _normalize_bounds(req.bounds, matrix.shape[1])
    axes = tuple(
        _classify_axis(req.dim_names[j], matrix[:, j], bounds[j], req.structurally_fixed)
        for j in range(matrix.shape[1])
    )
    const_axes = tuple(a.name for a in axes if "CONSTANT_AXIS" in a.reason_codes)
    narrow_axes = tuple(a.name for a in axes if "NARROW_SPAN" in a.reason_codes)
    eff_rank, sv_ratio, collinear = _compute_svd_flags(matrix)
    reasons = _collect_coverage_reasons(const_axes, narrow_axes, collinear)
    return CoverageReport(
        not reasons, matrix.shape[0], matrix.shape[1], axes, const_axes, narrow_axes, eff_rank, sv_ratio, collinear, reasons
    )


def _collect_coverage_reasons(
    constant_axes: tuple[str, ...], narrow_axes: tuple[str, ...], collinear: bool
) -> tuple[str, ...]:
    reasons: list[str] = []
    if constant_axes:
        reasons.append("CONSTANT_AXIS")
    if narrow_axes:
        reasons.append("NARROW_SPAN")
    if collinear:
        reasons.append("COLLINEAR_PROBES")
    return tuple(reasons)


def _clip_to_bounds(point: np.ndarray, bounds: BoundsSpec) -> np.ndarray:
    clipped = point.copy()
    for j, pair in enumerate(bounds):
        if pair is not None:
            clipped[j] = float(np.clip(clipped[j], pair[0], pair[1]))
    return clipped


def _axis_step(center_val: float, bound: tuple[float, float] | None) -> float:
    if bound is None:
        return 1.0
    low, high = bound
    if high <= low:
        return 0.0
    dist_high = high - center_val
    dist_low = center_val - low
    return 0.35 * dist_high if dist_high >= dist_low else -0.35 * dist_low


def _direction_probes(
    matrix: np.ndarray, bounds: BoundsSpec, constant_idx: list[int]
) -> list[np.ndarray]:
    center = np.median(matrix, axis=0)
    probes: list[np.ndarray] = []
    for idx in constant_idx:
        point = center.copy()
        point[idx] += _axis_step(float(center[idx]), bounds[idx])
        probes.append(_clip_to_bounds(point, bounds))
    _, _, sv, vt = _svd_subspace_metrics(matrix)
    max_sv = float(sv[0]) if sv.size else 0.0
    scales = np.array([max(float(np.std(matrix[:, j])), 1.0) for j in range(matrix.shape[1])])
    for k in range(sv.size):
        if max_sv > 0.0 and sv[k] / max_sv < LOW_VARIANCE_SV_RATIO:
            step = vt[k] * scales
            probes.append(_clip_to_bounds(center + step, bounds))
    return probes


def _sample_candidate_pool(
    matrix: np.ndarray, bounds: BoundsSpec, rng: np.random.Generator, pool_size: int
) -> np.ndarray:
    n_dims = matrix.shape[1]
    lows = np.array([b[0] if b is not None else float(np.min(matrix[:, j]) - 1.0) for j, b in enumerate(bounds)])
    highs = np.array([b[1] if b is not None else float(np.max(matrix[:, j]) + 1.0) for j, b in enumerate(bounds)])
    highs = np.where(highs > lows, highs, lows + 1e-6)
    return rng.uniform(lows, highs, size=(pool_size, n_dims))


def _maximin_probes(
    existing: np.ndarray, bounds: BoundsSpec, count: int, seed: int
) -> list[np.ndarray]:
    if count <= 0:
        return []
    rng = np.random.default_rng(seed)
    pool = _sample_candidate_pool(existing, bounds, rng, max(64, count * 32))
    chosen: list[np.ndarray] = []
    anchor = existing.copy()
    for _ in range(count):
        dists = np.linalg.norm(pool[:, None, :] - anchor[None, :, :], axis=2)
        min_dists = np.min(dists, axis=1)
        pick = _clip_to_bounds(pool[int(np.argmax(min_dists))], bounds)
        chosen.append(pick)
        anchor = np.vstack([anchor, pick[None, :]])
    return chosen


def suggest_orthogonal_probes(
    query_matrix: np.ndarray,
    dim_names: tuple[str, ...],
    bounds: BoundsSpec = (),
    n_probes: int = 4,
    seed: int = 0,
) -> list[dict[str, float]]:
    """Suggest domain-valid probes targeting constant axes, low-SV directions, and gaps."""
    matrix = _coerce_matrix_2d(query_matrix, dim_names)
    norm_bounds = _normalize_bounds(bounds, matrix.shape[1])
    if n_probes <= 0:
        return []
    report = compute_coverage(CoverageRequest(matrix, dim_names, norm_bounds))
    constant_idx = [j for j, name in enumerate(dim_names) if name in set(report.constant_axes)]
    targeted = _direction_probes(matrix, norm_bounds, constant_idx)[:n_probes]
    anchor = np.vstack([matrix, *targeted]) if targeted else matrix
    points = (targeted + _maximin_probes(anchor, norm_bounds, n_probes - len(targeted), seed))[:n_probes]
    return [dict(zip(dim_names, map(float, pt), strict=True)) for pt in points]


def _has_real_non_bool_values(quantiles: Sequence[float]) -> bool:
    for item in quantiles:
        if isinstance(item, bool) or not isinstance(item, (int, float, np.number)):
            return False
        if isinstance(item, (np.bool_, complex, np.complexfloating)):
            return False
        if not math.isfinite(float(item)):
            return False
    return True


def _check_physical_bounds(
    arr: np.ndarray, physical_bounds: tuple[float, float] | None
) -> str | None:
    if physical_bounds is None:
        return None
    low, high = physical_bounds
    if not (math.isfinite(low) and math.isfinite(high)) or high <= low:
        return "INVALID_PHYSICAL_BOUNDS"
    span = high - low
    if float(arr.min()) < low - BOUNDS_OVERFLOW_MULT * span or float(arr.max()) > high + BOUNDS_OVERFLOW_MULT * span:
        return "PHYSICAL_BOUNDS_OVERFLOW"
    if float(arr.min()) < low or float(arr.max()) > high:
        return "OUTSIDE_PHYSICAL_BOUNDS"
    return None


def _check_quantile_shape_and_bounds(
    arr: np.ndarray, physical_bounds: tuple[float, float] | None
) -> tuple[float, list[str]]:
    reasons: list[str] = []
    if arr.size >= 2 and np.any(np.diff(arr) < 0.0):
        reasons.append("QUANTILE_NON_MONOTONE")
    lo_idx, hi_idx = int(round(0.10 * (arr.size - 1))), int(round(0.90 * (arr.size - 1)))
    dispersion = float(arr[hi_idx] - arr[lo_idx]) if arr.size >= 2 else 0.0
    if dispersion <= 0.0:
        reasons.append("QUANTILE_ZERO_DISPERSION")
    bounds_reason = _check_physical_bounds(arr, physical_bounds)
    if bounds_reason is not None:
        reasons.append(bounds_reason)
    return dispersion, reasons


def validate_quantiles(
    quantiles: Sequence[float],
    *,
    expected_count: int = 99,
    physical_bounds: tuple[float, float] | None = None,
) -> QuantileCheckResult:
    """Validate finiteness, monotonicity, dispersion, and physical bounds of quantiles."""
    if len(quantiles) != expected_count:
        return QuantileCheckResult(False, ("QUANTILE_LENGTH_MISMATCH",), None)
    if not _has_real_non_bool_values(quantiles):
        return QuantileCheckResult(False, ("QUANTILE_NON_FINITE",), None)
    arr = np.array([float(v) for v in quantiles], dtype=np.float64)
    dispersion, reasons = _check_quantile_shape_and_bounds(arr, physical_bounds)
    return QuantileCheckResult(not reasons, tuple(reasons), dispersion)


def pinball_crps(
    y_true: np.ndarray, q_pred: np.ndarray, tau_grid: np.ndarray | None = None
) -> np.ndarray:
    """Compute exact discrete Pinball CRPS per sample (lower is better)."""
    targets = np.asarray(y_true, dtype=np.float64)
    preds = np.asarray(q_pred, dtype=np.float64)
    if targets.ndim != 1 or preds.ndim != 2 or preds.shape[0] != targets.shape[0]:
        raise ContractError("y_true must be (n,) and q_pred must be (n, M).")
    n_quantiles = preds.shape[1]
    taus = _resolve_tau_grid(n_quantiles, tau_grid)
    indicator = (targets[:, None] < preds).astype(np.float64)
    return (2.0 / n_quantiles) * np.sum((indicator - taus[None, :]) * (preds - targets[:, None]), axis=1)


def signed_pinball_score(
    y_true: np.ndarray, q_pred: np.ndarray, tau_grid: np.ndarray | None = None
) -> np.ndarray:
    """Return proper score ``-pinball_crps`` where higher is better."""
    return -pinball_crps(y_true, q_pred, tau_grid)


def empirical_residual_baseline(
    y_point_pred: np.ndarray, residuals: np.ndarray, tau_grid: np.ndarray | None = None
) -> np.ndarray:
    """Build homoscedastic quantile baseline ``y_hat_i + Quantile_tau(residuals)``."""
    points = np.asarray(y_point_pred, dtype=np.float64)
    res = np.asarray(residuals, dtype=np.float64)
    if points.ndim != 1 or res.ndim != 1 or res.size < 1:
        raise ContractError("y_point_pred and residuals must be non-empty 1D arrays.")
    taus = _resolve_tau_grid(99, tau_grid) if tau_grid is None else _resolve_tau_grid(tau_grid.size, tau_grid)
    res_quantiles = np.quantile(res, taus)
    return points[:, None] + res_quantiles[None, :]


def _log_binom_pmf(k: int, n: int, prob: float) -> float:
    log_c = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    return log_c + k * math.log(prob) + (n - k) * math.log(1.0 - prob)


def _two_sided_binomial_p(successes: int, trials: int, prob: float) -> float:
    if trials <= 0:
        return 1.0
    if trials <= 200:
        obs_p = math.exp(_log_binom_pmf(successes, trials, prob))
        total = sum(
            math.exp(_log_binom_pmf(j, trials, prob))
            for j in range(trials + 1)
            if math.exp(_log_binom_pmf(j, trials, prob)) <= obs_p + 1e-12
        )
        return float(min(max(total, 0.0), 1.0))
    std = math.sqrt(trials * prob * (1.0 - prob))
    z_score = abs(successes - trials * prob) / std
    return float(min(max(math.erfc(z_score / math.sqrt(2.0)), 0.0), 1.0))


def _check_all_quantile_rows(
    q_pred: np.ndarray, physical_bounds: tuple[float, float] | None
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    for row in q_pred:
        res = validate_quantiles(row.tolist(), expected_count=q_pred.shape[1], physical_bounds=physical_bounds)
        if not res.valid:
            reasons.extend(res.reason_codes)
            return False, list(dict.fromkeys(reasons))
    return True, reasons


def _check_data_coupling(
    req: CalibrationRequest,
    preds: np.ndarray,
    *,
    static_override_ok: bool = False,
) -> tuple[bool | None, str | None]:
    if req.perturbed_q_pred is None or not req.target_delta_nonzero:
        return None, None
    perturbed = np.asarray(req.perturbed_q_pred, dtype=np.float64)
    if perturbed.shape != preds.shape:
        raise ContractError("perturbed_q_pred shape must match q_pred shape.")
    if float(np.max(np.abs(preds - perturbed))) < DATA_COUPLE_DIFF_TOL:
        if req.allow_static_fitted and static_override_ok:
            return False, None
        return False, "UNFITTED_MAGIC_CONSTANT"
    return True, None


def _baseline_crps(
    req: CalibrationRequest, targets: np.ndarray, preds: np.ndarray, taus: np.ndarray
) -> float:
    point_pred = req.y_point_pred if req.y_point_pred is not None else preds[:, preds.shape[1] // 2]
    residuals = req.train_residuals if req.train_residuals is not None else (targets - point_pred)
    base_q = empirical_residual_baseline(point_pred, residuals, taus)
    return float(np.mean(pinball_crps(targets, base_q, taus)))


def _coerce_calibration_inputs(req: CalibrationRequest) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    targets = np.asarray(req.y_true, dtype=np.float64)
    preds = np.asarray(req.q_pred, dtype=np.float64)
    if targets.ndim != 1 or preds.ndim != 2 or targets.size != preds.shape[0] or targets.size < 1:
        raise ContractError("y_true (n,) and q_pred (n, M) must be non-empty and aligned.")
    return targets, preds, _resolve_tau_grid(preds.shape[1], req.tau_grid)


def assess_calibration(req: CalibrationRequest) -> CalibrationResult:
    """Audit quantile structure, CRPS vs empirical baseline, coverage, and data coupling."""
    targets, preds, taus = _coerce_calibration_inputs(req)
    structural_ok, reasons = _check_all_quantile_rows(preds, req.physical_bounds)
    cand_crps = float(np.mean(pinball_crps(targets, preds, taus)))
    base_crps = _baseline_crps(req, targets, preds, taus)
    if cand_crps > base_crps + req.baseline_tol:
        reasons.append("CALIBRATION_WORSE_THAN_EMPIRICAL_BASELINE")
    cov, p_val = _interval_coverage_stats(targets, preds, taus)
    if (cov < COVERAGE_LOW_BOUND or cov > COVERAGE_HIGH_BOUND) and p_val < COVERAGE_P_THRESHOLD:
        reasons.append("SEVERE_MISCALIBRATION")
    static_ok = cand_crps < base_crps and p_val >= STATIC_FITTED_PIT_MIN
    coupled, couple_reason = _check_data_coupling(req, preds, static_override_ok=static_ok)
    if couple_reason is not None:
        reasons.append(couple_reason)
    unique_reasons = tuple(dict.fromkeys(reasons))
    return CalibrationResult(not unique_reasons, structural_ok, cand_crps, base_crps, -cand_crps, cov, p_val, coupled, unique_reasons)


def _interval_coverage_stats(
    targets: np.ndarray, preds: np.ndarray, taus: np.ndarray
) -> tuple[float, float]:
    lo_idx = int(np.argmin(np.abs(taus - 0.10)))
    hi_idx = int(np.argmin(np.abs(taus - 0.90)))
    covered = (targets >= preds[:, lo_idx]) & (targets <= preds[:, hi_idx])
    hits = int(np.sum(covered))
    return float(hits / targets.size), _two_sided_binomial_p(hits, int(targets.size), NOMINAL_INTERVAL_PROB)


def _stable_sigmoid(margin: float) -> float:
    if margin >= 0.0:
        z = math.exp(-margin)
        return 1.0 / (1.0 + z)
    z = math.exp(margin)
    return z / (1.0 + z)


def _clamp_decision(value: float) -> float:
    return round(min(max(value, 0.0), 1.0), 6)


def _apply_calibration_shrinkage(p_raw: float, item: DecisionItem, req: DecisionRequest) -> float:
    w_pit = (
        min(1.0, math.sqrt(max(req.pit_pvalue, 0.0) / PIT_ALPHA_REF))
        if req.pit_pvalue is not None
        else 1.0
    )
    raw_ood = req.ood_weights.get(item.item_id, 1.0) if req.ood_weights is not None else 1.0
    w_ood = min(max(float(raw_ood), 0.0), 1.0)
    scale = min(max(req.confidence_scale, 0.0), 1.0)
    if req.calibration_n > 0:
        n_eff = w_pit * w_ood * float(req.calibration_n) * scale
        denom = n_eff + req.laplace_kappa
        return (n_eff * p_raw + item.prior_d0 * req.laplace_kappa) / denom if denom > 0.0 else item.prior_d0
    return item.prior_d0 + scale * w_pit * w_ood * (p_raw - item.prior_d0)


def _derive_single_decision(
    item: DecisionItem,
    quantiles: Sequence[float] | None,
    req: DecisionRequest,
) -> tuple[float, float, str | None]:
    if item.action_type not in {"deploy", "sunset"}:
        raise ContractError(f"Unsupported action_type: {item.action_type!r}")
    if req.confidence_scale <= 0.0 or not req.calibration_passed:
        return _clamp_decision(item.prior_d0), item.prior_d0, None
    if quantiles is None:
        return _clamp_decision(item.prior_d0), item.prior_d0, "MISSING_QUANTILES"
    check = validate_quantiles(quantiles, expected_count=len(quantiles))
    if not check.valid:
        return _clamp_decision(item.prior_d0), item.prior_d0, check.reason_codes[0]
    f_minus = float(np.mean(np.asarray(quantiles, dtype=np.float64) < item.threshold))
    prob = 1.0 - f_minus if req.decision_direction == "higher_than_threshold" else f_minus
    net_edge = (1.0 if item.action_type == "deploy" else -1.0) * (prob - item.cost_c)
    d_star = _apply_calibration_shrinkage(_stable_sigmoid(net_edge / req.temperature), item, req)
    return _clamp_decision(d_star), prob, None


def _reparse_and_verify_decisions(decisions: dict[str, float]) -> tuple[int, tuple[str, ...]]:
    encoded = json.dumps(decisions, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    reasons: list[str] = []
    if len(encoded) > MAX_DECISION_JSON_BYTES:
        reasons.append("DECISION_JSON_TOO_LARGE")
    reparsed = json.loads(encoded.decode("utf-8"))
    for key, raw_val in reparsed.items():
        if not isinstance(raw_val, (int, float)) or isinstance(raw_val, bool):
            reasons.append(f"NON_NUMERIC_DECISION:{key}")
        elif not (0.0 <= float(raw_val) <= 1.0):
            reasons.append(f"DECISION_OUT_OF_BOUNDS:{key}")
    return len(encoded), tuple(reasons)


def _validate_decision_request(req: DecisionRequest) -> None:
    if req.decision_direction not in {"higher_than_threshold", "lower_than_threshold"}:
        raise ContractError(f"Invalid decision_direction: {req.decision_direction!r}")
    if not (0.0 <= req.confidence_scale <= 1.0) or req.temperature <= 0.0:
        raise ContractError("confidence_scale must be in [0, 1] and temperature must be > 0.")
    if req.calibration_n < 0 or not math.isfinite(req.laplace_kappa) or req.laplace_kappa < 0.0:
        raise ContractError("calibration_n must be >= 0 and laplace_kappa must be finite and >= 0.")
    if req.pit_pvalue is not None and not math.isfinite(req.pit_pvalue):
        raise ContractError("pit_pvalue must be finite when provided.")


def derive_decisions(req: DecisionRequest) -> DecisionResult:
    """Apply left-limit CDF, net edge, and Jeffreys/Laplace calibration shrinkage."""
    _validate_decision_request(req)
    decisions: dict[str, float] = {}
    probabilities: dict[str, float] = {}
    reasons: list[str] = []
    for item in req.items:
        d_val, prob, err = _derive_single_decision(item, req.quantiles_by_item.get(item.item_id), req)
        decisions[item.item_id] = d_val
        probabilities[item.item_id] = prob
        if err is not None:
            reasons.append(err)
    byte_len, guard_reasons = _reparse_and_verify_decisions(decisions)
    all_reasons = tuple(dict.fromkeys([*reasons, *guard_reasons]))
    return DecisionResult(decisions, probabilities, byte_len, not all_reasons, all_reasons)
