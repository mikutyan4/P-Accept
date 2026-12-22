"""Domain-general CBE v1 wave-based Solver <-> Executable Falsification Gate loop."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cbe.contracts import ContractError, ReconcileRequiredError
from cbe.enums import ExecutionPurpose, ExitCode
from cbe.runtime.config import FalsificationConfig, load_workspace_budget, validate_falsification_config
from cbe.runtime.coverage_and_calibration import (
    CalibrationRequest,
    CalibrationResult,
    CoverageReport,
    CoverageRequest,
    DecisionItem,
    DecisionRequest,
    assess_calibration,
    compute_coverage,
    derive_decisions,
    suggest_orthogonal_probes,
    validate_quantiles,
)
from cbe.runtime.executors import JobSpec, PosixSubprocessBase, PosixWorkspaceExecutor
from cbe.runtime.falsification_gate import (
    EvidenceScope,
    FalsificationTicket,
    GateVerdict,
    HygieneReport,
    PromotionGateRequest,
    PromotionReceipt,
    SignificanceRequest,
    SignificanceResult,
    TicketAdjudication,
    TicketOutcomeSet,
    WaveCommitment,
    WaveCommitRequest,
    adjudicate_ticket,
    build_loro_splits,
    compute_wave3_budget,
    create_wave_commitment,
    evaluate_promotion_gate,
    evaluate_significance,
    filter_verified_tickets,
    validate_falsifier_ticket,
    verify_wave_commitment,
    write_promotion_receipt,
)
from cbe.runtime.hitl import InterruptController
from cbe.runtime.journal import ActualUsage, ReservationSpec
from cbe.runtime.workspace_env import (
    HoldoutVaultSpec,
    LabBroker,
    LabBrokerConfig,
    LabQueryRequest,
    PublicationReceipt,
    ReplayOracleCheckRequest,
    ReplayOracleCheckResult,
    SourceAuditResult,
    StagedEvalResult,
    Wave3ScoreRequest,
    WorkspaceContext,
    WorkspaceSnapshot,
    _normalize_candidate_filename,
    _prepare_staging_dir,
    audit_workspace_source,
    create_snapshot,
    estimate_effective_param_delta,
    evaluate_staged,
    inspect_workspace,
    publish_baseline_abstain,
    publish_verified,
    restore_unsplit_dev_bundle,
    run_replay_oracle_check,
    score_wave3_confirm,
    seal_unsplit_holdout,
)
from cbe.state.store import atomic_write_json

_SOLVER_SYSTEM_PROMPT = (
    "You are an autonomous scientific solver. Return ONLY a single JSON object with keys: "
    "'method_source' (string, valid Python for src/method.py), optional 'probe_designs' "
    "(list of JSON dicts), optional 'effective_params_delta' (number), optional 'force_promote_reason' (string)."
)
_FALSIFIER_SYSTEM_PROMPT = (
    "You are an adversarial, prose-blind verifier. Return ONLY a single JSON object with key "
    "'tickets' (list of objects with 'ticket_id', 'category', 'adversarial_queries', 'invariant_kind', 'summary'). "
    "Never include expected_y, expected_output, shell, command, bash, exec, or cmd keys."
)
_MAX_GATE_ATTEMPTS = 3
_DEFAULT_DEV_BUDGET = 12.0
_DEFAULT_REGRESS_TOL = 1e-6
_MIN_CONFIDENCE_SCALE = 0.25
_MAX_CONFIDENCE_SCALE = 0.85
_TARGET_NOISE_DELTA = 0.25
_DATA_COUPLE_TOL = 1e-12
_BOUND_PAIRS = (("low", "high"), ("min", "max"))

_TICKET_RUNNER_SCRIPT = r"""
import importlib.util, json, math, sys
from pathlib import Path
import numpy as np

_TARGET_KEYS = ("y", "target", "labels")

def _load_mod(src_dir: Path):
    sys.path.insert(0, str(src_dir))
    spec = importlib.util.spec_from_file_location("method", str(src_dir / "method.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod

def _unwrap_scalar(arr):
    return arr.item() if isinstance(arr, np.ndarray) and arr.ndim == 0 else arr

def _attach_grouped(mapping: dict, source_text: str):
    groups = {}
    for key, arr in list(mapping.items()):
        if not isinstance(arr, np.ndarray) or arr.ndim < 1 or "_" not in key:
            continue
        parts = key.split("_")
        for cut in range(1, len(parts)):
            base, sub = "_".join(parts[:cut]), "_".join(parts[cut:])
            if base not in mapping and (f'"{base}"' in source_text or f"'{base}'" in source_text):
                groups.setdefault(base, []).append((sub, arr))
    for base, items in groups.items():
        if len(items) >= 2 and items[0][1].shape[0] > 0 and all(a.shape[0] == items[0][1].shape[0] for _, a in items):
            mapping[base] = [{sub: a[i] for sub, a in items} for i in range(items[0][1].shape[0])]

def _split_bundle(bundle: dict, source_text: str):
    if any(k.startswith("train_") or k.startswith("eval_") for k in bundle):
        train_raw = {k[6:]: _unwrap_scalar(v) for k, v in bundle.items() if k.startswith("train_")}
        eval_raw = {k[5:]: _unwrap_scalar(v) for k, v in bundle.items() if k.startswith("eval_")}
        _attach_grouped(train_raw, source_text)
        _attach_grouped(eval_raw, source_text)
    else:
        train_raw, eval_raw = dict(bundle), dict(bundle)
    eval_target = next((eval_raw[t] for t in _TARGET_KEYS if t in eval_raw), None)
    eval_inputs = {k: v for k, v in eval_raw.items() if k not in _TARGET_KEYS}
    return train_raw, eval_inputs, eval_target

def _all_finite(obj) -> bool:
    if isinstance(obj, bool):
        return True
    if isinstance(obj, (int, float, np.floating, np.integer)):
        return math.isfinite(float(obj))
    if isinstance(obj, np.ndarray):
        return bool(np.all(np.isfinite(obj))) if obj.dtype.kind in "fiu" else True
    if isinstance(obj, dict):
        return all(_all_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_all_finite(v) for v in obj)
    return True

def _check_quantiles(vals, inv_kind: str, cfg: dict, violations: list, errs: list) -> bool:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2 or not np.all(np.isfinite(arr)):
        violations.append("QUANTILE_NON_FINITE"); errs.append(1.0); return False
    if inv_kind in {"", "monotonicity", "monotone_quantiles"} and np.any(np.diff(arr) < 0.0):
        violations.append("QUANTILE_NON_MONOTONE"); errs.append(float(np.max(-np.diff(arr)))); return False
    if float(arr[-1] - arr[0]) <= 0.0:
        violations.append("QUANTILE_ZERO_DISPERSION"); errs.append(1.0); return False
    pb = cfg.get("physical_bounds")
    if inv_kind == "physical_bounds" and isinstance(pb, list) and len(pb) == 2:
        if float(arr.min()) < float(pb[0]) or float(arr.max()) > float(pb[1]):
            return False
    if inv_kind == "bounded_extrapolation" and float(np.max(np.abs(arr))) > 10.0 * float(cfg.get("data_scale", 1.0)):
        return False
    return True

def _check_permutation(mod, train_bundle, eval_inputs, seed, pred) -> bool:
    raw = pred.get("predictions", pred.get("y_pred")) if isinstance(pred, dict) else None
    if raw is None:
        return True
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[0] < 2:
        return True
    n = arr.shape[0]
    keys = [k for k, v in eval_inputs.items() if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n]
    if not keys:
        return True
    perm = np.arange(n - 1, -1, -1)
    p_in = {k: (v[perm] if k in keys else v) for k, v in eval_inputs.items()}
    p_out = mod.fit_and_evaluate(dict(train_bundle), p_in, seed)
    p_arr = np.asarray(p_out.get("predictions", p_out.get("y_pred")), dtype=np.float64)
    return bool(p_arr.shape == arr.shape and np.allclose(p_arr, arr[perm], rtol=1e-4, atol=1e-5))

def _run_once(stage_dir: Path, cfg: dict) -> dict:
    violations, errs, inv_ok = [], [], True
    src_text = (stage_dir / "src" / "method.py").read_text(encoding="utf-8") if (stage_dir / "src" / "method.py").is_file() else ""
    npz_path = stage_dir / "data" / "dev_bundle.npz"
    bundle = {}
    if npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as arc:
            bundle = {k: arc[k] for k in arc.files}
    train_b, eval_in, eval_y = _split_bundle(bundle, src_text)
    y_ref = eval_y if isinstance(eval_y, np.ndarray) and eval_y.size else np.array([1.0])
    cfg["data_scale"] = max(float(np.nanmax(np.abs(y_ref))) if y_ref.dtype.kind in "fiu" else 1.0, 1.0)
    inv_kind = str(cfg.get("invariant_kind") or "")
    try:
        mod = _load_mod(stage_dir / "src")
        pred = mod.fit_and_evaluate(dict(train_b), dict(eval_in), int(cfg.get("seed", 0)))
        if not _all_finite(pred):
            violations.append("NON_FINITE_OUTPUT"); errs.append(1.0)
        if inv_kind == "permutation_invariance" and not _check_permutation(mod, train_b, eval_in, int(cfg.get("seed", 0)), pred):
            inv_ok = False
        for q in cfg.get("queries", []):
            if hasattr(mod, "predict_regime") and not _check_quantiles(mod.predict_regime(q), inv_kind, cfg, violations, errs):
                inv_ok = False
    except Exception as exc:
        violations.append(f"EXECUTION_ERROR:{type(exc).__name__}"); errs.append(1.0)
    return {"passed": inv_ok and not violations, "violations": sorted(set(violations)), "errors": errs}

def main():
    stage_dir = Path(sys.argv[1])
    cfg = json.loads((stage_dir / "ticket_cfg.json").read_text(encoding="utf-8"))
    (stage_dir / "ticket_out.json").write_text(json.dumps(_run_once(stage_dir, cfg)), encoding="utf-8")

if __name__ == "__main__":
    main()
"""


class _BudgetExhaustedSignal(Exception):
    """Internal control signal raised when BudgetLedger denies a reservation."""


@dataclass(frozen=True)
class WorkspaceLoopRequest:
    """Inputs for one complete CBE v1 wave-based workspace execution."""

    run_dir: Path
    workspace_dir: Path
    run_id: str
    falsification_config: FalsificationConfig
    solver_model: str | None = None
    critic_model: str | None = None
    solver_evaluator: Any = None
    critic_evaluator: Any = None
    benchmark_sealed: bool = False
    evaluator_factory: Callable[[str, int, str], Any] | None = None
    budget: Any = None
    interrupts: Any = None
    executor: PosixWorkspaceExecutor | None = None
    wave_dev_budget: float | None = None
    base_state_seq: int | None = None
    lease: Any = None
    store: Any = None


@dataclass(frozen=True)
class WorkspaceLoopResult:
    """Final machine-readable outcome of a CBE v1 workspace run."""

    exit_code: int
    reason: str
    promoted: bool
    early_accept: bool
    round_index: int
    baseline_sha256: str
    champion_sha256: str
    final_tree_sha256: str
    dirty_count: int
    alpha_spent: float
    queries_used: int
    state_path: Path
    promotion_receipt_path: Path | None = None
    publication_receipt_path: Path | None = None
    delivery_receipt_path: Path | None = None
    decisions_path: Path | None = None


@dataclass(frozen=True)
class _BundleArrays:
    X: np.ndarray | None
    y: np.ndarray | None
    ood_y_true: np.ndarray | None
    dim_names: tuple[str, ...]
    bounds: tuple[tuple[float, float] | None, ...]
    physical_bounds: tuple[float, float] | None


@dataclass(frozen=True)
class _JsonPrompt:
    system_prompt: str
    user_prompt: str
    scope: str
    max_tokens: int = 2048


@dataclass(frozen=True)
class _LoopContext:
    req: WorkspaceLoopRequest
    f_cfg: FalsificationConfig
    state_dir: Path
    staging_root: Path
    snapshots_root: Path
    ws_ctx: WorkspaceContext
    broker: LabBroker | None
    dev_budget: float
    baseline_snapshot: WorkspaceSnapshot
    baseline_src: dict[str, str]
    baseline_eval: StagedEvalResult
    baseline_losses: np.ndarray
    bundle: _BundleArrays
    solver_model_name: str
    critic_model_name: str | None
    vault: HoldoutVaultSpec | None = None


@dataclass
class _ChampionState:
    snapshot: WorkspaceSnapshot
    src: dict[str, str]
    eval_res: StagedEvalResult
    losses: np.ndarray
    score: float
    round_index: int = 0
    candidate_sha256: str = ""
    alpha_spent: float = 0.0
    queries_used: int = 0
    early_accept: bool = False
    promoted_any: bool = False
    last_p_value: float = 1.0
    last_cal_n: int = 0
    last_pit_pvalue: float | None = None
    last_cal_passed: bool = True
    last_force_promote: bool = False
    last_candidate_snapshot: WorkspaceSnapshot | None = None
    diagnostic_tickets: list[dict[str, Any]] = field(default_factory=list)
    surviving_tickets: list[TicketAdjudication] = field(default_factory=list)
    verified_adv_queries: list[dict[str, Any]] = field(default_factory=list)
    last_promotion_receipt: PromotionReceipt | None = None
    last_promotion_path: Path | None = None
    last_gate_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class _CandidateBundle:
    src: dict[str, str]
    snapshot: WorkspaceSnapshot
    eval_res: StagedEvalResult
    losses: np.ndarray
    score: float
    audit: SourceAuditResult
    replay: ReplayOracleCheckResult | None
    coverage: CoverageReport
    calibration: CalibrationResult
    significance: SignificanceResult


@dataclass(frozen=True)
class _FalsifierOutcome:
    adjudications: tuple[TicketAdjudication, ...]
    surviving: list[TicketAdjudication]
    verified_queries: list[dict[str, Any]]
    early_accept_eligible: bool
    tickets_path: Path


@dataclass(frozen=True)
class _Wave3Outcome:
    queries_executed: int
    ok: bool
    reason_codes: tuple[str, ...]
    tier: str = "B"
    scored: bool = False


@dataclass(frozen=True)
class _RoundInputs:
    round_index: int
    coverage: CoverageReport
    prior_losses: np.ndarray
    prior_residuals: np.ndarray | None
    surviving_tickets: list[TicketAdjudication]
    visible_history: list[dict[str, Any]]
    diagnostic_tickets: list[dict[str, Any]] = field(default_factory=list)


def _parse_bound_pair(val: Any) -> tuple[float, float] | None:
    if isinstance(val, Mapping):
        for lo_k, hi_k in _BOUND_PAIRS:
            if lo_k in val and hi_k in val:
                return _coerce_bound_floats(val[lo_k], val[hi_k])
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)) and len(val) == 2:
        return _coerce_bound_floats(val[0], val[1])
    return None


def _coerce_bound_floats(raw_lo: Any, raw_hi: Any) -> tuple[float, float] | None:
    if isinstance(raw_lo, bool) or isinstance(raw_hi, bool):
        return None
    if not isinstance(raw_lo, (int, float)) or not isinstance(raw_hi, (int, float)):
        return None
    lo, hi = float(raw_lo), float(raw_hi)
    return (lo, hi) if math.isfinite(lo) and math.isfinite(hi) and lo <= hi else None


def _extract_lab_schema_dims(lab_budget: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[tuple[float, float] | None, ...]]:
    schema = lab_budget.get("design_schema")
    if isinstance(schema, Mapping) and schema:
        names = tuple(sorted(str(k) for k in schema))
        return names, tuple(_parse_bound_pair(schema[n]) for n in names)
    example = lab_budget.get("design_example")
    if isinstance(example, Mapping) and example:
        names = tuple(sorted(str(k) for k, v in example.items() if not isinstance(v, bool) and isinstance(v, (int, float))))
        return names, ()
    return (), ()


def _parse_sequence_dims(raw_dims: Sequence[Any], task_spec: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[tuple[float, float] | None, ...]]:
    names = tuple(str(n) for n in raw_dims)
    raw_bounds = task_spec.get("design_bounds") or ()
    bounds = tuple(_parse_bound_pair(b) for b in raw_bounds) if len(raw_bounds) == len(names) else ()
    return names, bounds


def _extract_design_space(task_spec: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[tuple[float, float] | None, ...]]:
    raw_dims = task_spec.get("design_dims") or task_spec.get("design_space")
    if isinstance(raw_dims, Mapping) and raw_dims:
        names = tuple(sorted(str(k) for k in raw_dims))
        return names, tuple(_parse_bound_pair(raw_dims[n]) for n in names)
    if isinstance(raw_dims, Sequence) and not isinstance(raw_dims, (str, bytes)) and raw_dims:
        return _parse_sequence_dims(raw_dims, task_spec)
    lab_budget = task_spec.get("lab_budget")
    return _extract_lab_schema_dims(lab_budget) if isinstance(lab_budget, Mapping) else ((), ())


def _infer_feature_matrix(arc: Any) -> np.ndarray | None:
    if "X" in arc.files:
        return np.asarray(arc["X"], dtype=np.float64)
    for prefix in ("eval_", "train_", ""):
        for key in sorted(arc.files):
            if not key.startswith(prefix) or key.endswith(("_y", "_target", "_labels")) or key in {"y", "target", "labels"}:
                continue
            arr = arc[key]
            if arr.ndim == 2 and np.issubdtype(arr.dtype, np.floating) and np.all(np.isfinite(arr)):
                return np.asarray(arr, dtype=np.float64)
    return None


def _read_npz_arrays(npz_path: Path) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    if not npz_path.is_file() or npz_path.is_symlink():
        return None, None, None
    with np.load(npz_path, allow_pickle=False) as arc:
        x_arr = _infer_feature_matrix(arc)
        y_key = next((k for k in ("eval_y", "train_y", "y") if k in arc.files), None)
        y_arr = np.asarray(arc[y_key], dtype=np.float64) if y_key else None
        ood_key = next((k for k in ("ood_y_true", "q_y_true") if k in arc.files), None)
        ood_y = np.asarray(arc[ood_key], dtype=np.float64) if ood_key else None
    return x_arr, y_arr, ood_y


def _load_bundle_arrays(workspace_dir: Path, task_spec: Mapping[str, Any]) -> _BundleArrays:
    x_arr, y_arr, ood_y = _read_npz_arrays(workspace_dir / "data" / "dev_bundle.npz")
    dim_names, bounds = _extract_design_space(task_spec)
    if not dim_names and x_arr is not None and x_arr.ndim == 2:
        dim_names = tuple(f"x{i}" for i in range(x_arr.shape[1]))
    return _BundleArrays(x_arr, y_arr, ood_y, dim_names, bounds, _parse_bound_pair(task_spec.get("physical_bounds")))


def _coerce_numeric_1d(raw: Any) -> np.ndarray | None:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or not raw:
        return None
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw):
        return None
    arr = np.asarray([float(v) for v in raw], dtype=np.float64)
    return arr if np.all(np.isfinite(arr)) else None


def _extract_scalar_loss(preds: Mapping[str, Any]) -> np.ndarray:
    for key in ("loss", "dev_loss", "mse", "score"):
        val = preds.get(key)
        if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val)):
            return np.asarray([float(val)], dtype=np.float64)
    return np.asarray([float("inf")], dtype=np.float64)


def _extract_target_array(eval_res: StagedEvalResult, bundle: _BundleArrays) -> np.ndarray | None:
    if eval_res.eval_targets is not None:
        arr = _coerce_numeric_1d(eval_res.eval_targets)
        if arr is not None:
            return arr
    return bundle.y if bundle.y is not None and bundle.y.ndim == 1 else None


def _validated_ndarray(arr: np.ndarray) -> np.ndarray | None:
    if arr.ndim < 1 or arr.size == 0 or arr.dtype.kind not in "fiu":
        return None
    out = arr.astype(np.float64, copy=False)
    return out if np.all(np.isfinite(out)) else None


def _coerce_numeric_array(raw: Any) -> np.ndarray | None:
    if isinstance(raw, np.ndarray):
        return _validated_ndarray(raw)
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or not raw:
        return None
    try:
        return _validated_ndarray(np.asarray(raw))
    except (TypeError, ValueError):
        return None


def _extract_any_target_array(eval_res: StagedEvalResult, bundle: _BundleArrays) -> np.ndarray | None:
    arr = _coerce_numeric_array(eval_res.eval_targets)
    return arr if arr is not None else _coerce_numeric_array(bundle.y)


def _cross_entropy_losses(logits: np.ndarray, targets: np.ndarray) -> np.ndarray | None:
    if logits.ndim != 2 or targets.ndim != 1 or logits.shape[0] != targets.shape[0] or logits.shape[1] < 2:
        return None
    if not np.all(np.equal(np.floor(targets), targets)):
        return None
    idx = targets.astype(np.int64)
    if np.any(idx < 0) or np.any(idx >= logits.shape[1]):
        return None
    max_l = np.max(logits, axis=1)
    log_z = max_l + np.log(np.sum(np.exp(logits - max_l[:, None]), axis=1))
    return log_z - logits[np.arange(logits.shape[0]), idx]


def _compute_paired_losses(eval_res: StagedEvalResult, bundle: _BundleArrays, preds: Mapping[str, Any], task_spec: Mapping[str, Any]) -> np.ndarray | None:
    raw_p = preds.get("predictions") if "predictions" in preds else preds.get("y_pred")
    y_pred, y_true = _coerce_numeric_array(raw_p), _extract_any_target_array(eval_res, bundle)
    if y_true is None or y_pred is None:
        return None
    if y_pred.shape == y_true.shape and y_pred.ndim >= 1:
        diff = y_pred - y_true
        elem = np.abs(diff) if task_spec.get("loss_fn") == "mae" else diff * diff
        return np.mean(elem, axis=tuple(range(1, y_pred.ndim))) if y_pred.ndim > 1 else elem
    return _cross_entropy_losses(y_pred, y_true)


def _extract_losses(eval_res: StagedEvalResult, bundle: _BundleArrays, task_spec: Mapping[str, Any]) -> np.ndarray:
    if task_spec.get("evaluation_mode") == "control_batch":
        ok = eval_res.ok and eval_res.policy_ready is True and eval_res.control_actions is not None
        return np.asarray([0.0 if ok else float("inf")], dtype=np.float64)
    preds = eval_res.predictions or {}
    explicit = next((arr for k in ("per_sample_losses", "losses") if (arr := _coerce_numeric_1d(preds.get(k))) is not None), None)
    if explicit is not None:
        return explicit
    paired = _compute_paired_losses(eval_res, bundle, preds, task_spec)
    return paired if paired is not None else _extract_scalar_loss(preds)


def _compute_score(losses: np.ndarray) -> float:
    return float("-inf") if losses.size == 0 or not np.all(np.isfinite(losses)) else -float(np.mean(losses))


def _resolve_dev_budget(req: WorkspaceLoopRequest, ws_ctx: WorkspaceContext) -> float:
    if req.wave_dev_budget is not None:
        return float(req.wave_dev_budget)
    lab_budget = ws_ctx.task_spec.get("lab_budget")
    if isinstance(lab_budget, Mapping):
        raw_dev = lab_budget.get("dev_budget")
        if not isinstance(raw_dev, bool) and isinstance(raw_dev, (int, float)) and math.isfinite(float(raw_dev)) and float(raw_dev) > 0:
            return float(raw_dev)
    ws_budget = load_workspace_budget(ws_ctx.workspace_dir)
    if ws_budget is not None and ws_budget.c_lab_cap is not None:
        return float(ws_budget.c_lab_cap)
    return _DEFAULT_DEV_BUDGET


def _create_broker_if_active(req: WorkspaceLoopRequest, f_cfg: FalsificationConfig, ws_ctx: WorkspaceContext) -> tuple[LabBroker | None, float]:
    dev_budget = _resolve_dev_budget(req, ws_ctx)
    if not ws_ctx.has_lab_cli:
        return None, dev_budget
    return LabBroker(LabBrokerConfig(req.workspace_dir, req.run_dir, dev_budget, f_cfg.wave_max_explore_frac)), dev_budget


def _vault_eval_kwargs(ctx: _LoopContext | None) -> dict[str, Any]:
    if ctx is None or ctx.vault is None or not ctx.vault.masked:
        return {}
    return {"vault_bundle_path": ctx.vault.vault_dir / "dev_bundle.npz", "holdout_indices": ctx.vault.holdout_indices}


def _init_loop_context(req: WorkspaceLoopRequest, vault: HoldoutVaultSpec | None = None) -> _LoopContext:
    f_cfg = validate_falsification_config(req.falsification_config, solver_model=req.solver_model, benchmark_sealed=req.benchmark_sealed)
    state_dir = req.run_dir / "falsification"
    staging_root, snapshots_root = state_dir / "staging", state_dir / "snapshots"
    staging_root.mkdir(parents=True, exist_ok=True)
    snapshots_root.mkdir(parents=True, exist_ok=True)
    ws_ctx = inspect_workspace(req.workspace_dir)
    baseline_snapshot = create_snapshot(req.workspace_dir, snapshots_root)
    v_kw = {"vault_bundle_path": vault.vault_dir / "dev_bundle.npz", "holdout_indices": vault.holdout_indices} if (vault and vault.masked) else {}
    baseline_eval = evaluate_staged(req.workspace_dir, ws_ctx.src_files, staging_root, **v_kw)
    bundle = _load_bundle_arrays(req.workspace_dir, ws_ctx.task_spec)
    broker, dev_budget = _create_broker_if_active(req, f_cfg, ws_ctx)
    solver_name = req.solver_model or getattr(req.solver_evaluator, "model", None) or "unknown"
    critic_name = None if f_cfg.falsifier_mode == "off" else (f_cfg.critic_model or req.critic_model or solver_name)
    return _LoopContext(
        req, f_cfg, state_dir, staging_root, snapshots_root, ws_ctx, broker, dev_budget,
        baseline_snapshot, dict(ws_ctx.src_files), baseline_eval, _extract_losses(baseline_eval, bundle, ws_ctx.task_spec),
        bundle, solver_name, critic_name, vault,
    )


def _write_solver_state(ctx: _LoopContext, champ: _ChampionState, dirty_count: int) -> Path:
    state_path = ctx.state_dir / "solver_state.json"
    doc = {
        "schema_version": "cbe.v1.solver_state", "run_id": ctx.req.run_id,
        "falsifier_mode": ctx.f_cfg.falsifier_mode, "solver_model": ctx.solver_model_name,
        "critic_model": ctx.critic_model_name, "round_index": champ.round_index,
        "baseline_sha256": ctx.baseline_snapshot.tree_sha256, "champion_sha256": champ.snapshot.tree_sha256,
        "candidate_sha256": champ.candidate_sha256, "alpha_total": ctx.f_cfg.alpha,
        "alpha_spent": round(champ.alpha_spent, 10), "queries_used": champ.queries_used,
        "early_accept": champ.early_accept, "rollback_on_fail": ctx.f_cfg.rollback_on_fail,
        "workspace_dirty_count": dirty_count,
    }
    atomic_write_json(state_path, doc)
    return state_path


def _summarize_arrays(ctx: _LoopContext) -> dict[str, dict[str, Any]]:
    return {key: asdict(val) for key, val in sorted(ctx.ws_ctx.dev_bundle_summary.items())}


def _summarize_losses(losses: np.ndarray) -> dict[str, Any]:
    finite = losses[np.isfinite(losses)]
    if finite.size == 0:
        return {"count": int(losses.size), "finite_count": 0, "mean": None, "max": None}
    return {"count": int(losses.size), "finite_count": int(finite.size), "mean": float(np.mean(finite)), "max": float(np.max(finite))}


def _public_coverage_dict(report: CoverageReport) -> dict[str, Any]:
    return {
        "passed": report.passed, "n_samples": report.n_samples, "n_dims": report.n_dims,
        "constant_axes": list(report.constant_axes), "narrow_span_axes": list(report.narrow_span_axes),
        "effective_rank": report.effective_rank, "singular_value_ratio": report.singular_value_ratio,
        "collinear_probes": report.collinear_probes, "reason_codes": list(report.reason_codes),
    }


def _verified_ticket_summary(tickets: Sequence[TicketAdjudication]) -> list[dict[str, Any]]:
    return [
        {"ticket_id": t.ticket_id, "status": t.status.value, "severity": t.severity.value, "reason_codes": list(t.reason_codes)}
        for t in tickets
    ]


def _compact_value(val: Any, *, max_list: int = 8) -> Any:
    if isinstance(val, list) and len(val) > max_list:
        return {"_len": len(val), "head": [_compact_value(v, max_list=max_list) for v in val[:4]], "tail": [_compact_value(v, max_list=max_list) for v in val[-2:]]}
    if isinstance(val, Mapping):
        return {str(k): _compact_value(v, max_list=max_list) for k, v in val.items()}
    return val


def _compact_task_spec(task_spec: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in task_spec.items() if k not in {"decision_items", "quantile_grid"}}
    if isinstance(task_spec.get("decision_items"), list):
        out["decision_items_count"] = len(task_spec["decision_items"])
    return out


def _compact_visible_history(history: Sequence[Mapping[str, Any]], *, max_rows: int = 24) -> list[dict[str, Any]]:
    tail = history[-max_rows:] if len(history) > max_rows else history
    return [{"wave": r.get("wave"), "design": r.get("design"), "response": _compact_value(r.get("response"))} for r in tail]


def _build_solver_prompt(ctx: _LoopContext, champ: _ChampionState, r_in: _RoundInputs) -> str:
    payload = {
        "round_index": r_in.round_index, "program_md": ctx.ws_ctx.program_md, "task": _compact_task_spec(ctx.ws_ctx.task_spec),
        "literature": ctx.ws_ctx.literature, "src_files": champ.src, "dev_bundle_summary": _summarize_arrays(ctx),
        "baseline_losses": _summarize_losses(ctx.baseline_losses), "prior_losses": _summarize_losses(r_in.prior_losses),
        "prior_residuals": _summarize_losses(r_in.prior_residuals) if r_in.prior_residuals is not None else None,
        "visible_history": _compact_visible_history(r_in.visible_history), "coverage": _public_coverage_dict(r_in.coverage),
        "verified_tickets": [*_verified_ticket_summary(r_in.surviving_tickets), *r_in.diagnostic_tickets],
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _parse_json_response(resp: Any, scope: str) -> dict[str, Any]:
    parsed = getattr(resp, "parsed", None)
    if not isinstance(parsed, dict):
        raw_text = str(getattr(resp, "raw_text", "") or "")
        parsed = json.loads(raw_text) if raw_text.strip() else {}
    if not isinstance(parsed, dict):
        raise ContractError(f"{scope} evaluator must return a JSON object.")
    return parsed


def _reserve_budget_or_signal(budget: Any, res_id: str, scope: str) -> None:
    try:
        budget.reserve(ReservationSpec(res_id, res_id, scope, tokens=512))
    except ContractError as exc:
        msg = str(exc).lower()
        if "budget" in msg or "cap" in msg or "limit" in msg:
            raise _BudgetExhaustedSignal(str(exc)) from exc
        raise


def _call_metered_json(evaluator: Any, prompt: _JsonPrompt, ctx: _LoopContext) -> dict[str, Any]:
    budget = ctx.req.budget
    res_id = f"v1-{prompt.scope}-{uuid.uuid4().hex[:8]}" if budget is not None else None
    if res_id is not None:
        _reserve_budget_or_signal(budget, res_id, prompt.scope)
    started = time.monotonic()
    try:
        resp = evaluator.complete_json(prompt.system_prompt, prompt.user_prompt, temperature=0.0, max_tokens=prompt.max_tokens)
    except BaseException:
        if res_id is not None:
            budget.release(res_id)
        raise
    if res_id is not None:
        meta = getattr(resp, "metadata", None) or {}
        toks = int(getattr(resp, "prompt_tokens", 0)) + int(getattr(resp, "completion_tokens", 0))
        usd = float(meta.get("usd", 0.0)) if not isinstance(meta.get("usd"), bool) else 0.0
        budget.settle(res_id, ActualUsage(usd=usd, tokens=toks, wall_sec=max(0.0, time.monotonic() - started)))
    return _parse_json_response(resp, prompt.scope)


def _resolve_solver_evaluator(ctx: _LoopContext, round_index: int) -> Any:
    if ctx.req.solver_evaluator is not None:
        return ctx.req.solver_evaluator
    if ctx.req.evaluator_factory is not None:
        return ctx.req.evaluator_factory(ctx.solver_model_name, 1, f"v1_solver_r{round_index}")
    raise ContractError("No solver evaluator configured for workspace-falsify loop.")


def _resolve_critic_evaluator(ctx: _LoopContext, round_index: int) -> Any:
    if ctx.req.critic_evaluator is not None:
        return ctx.req.critic_evaluator
    if ctx.req.evaluator_factory is not None and ctx.critic_model_name is not None:
        return ctx.req.evaluator_factory(ctx.critic_model_name, 2, f"v1_falsifier_r{round_index}")
    raise ContractError(f"No critic evaluator configured for falsifier_mode={ctx.f_cfg.falsifier_mode!r}.")


def _extract_solver_action(raw: Mapping[str, Any], fallback_src: Mapping[str, str]) -> tuple[dict[str, str], list[dict[str, Any]], float, bool]:
    src = dict(fallback_src)
    method_source = raw.get("method_source")
    if isinstance(method_source, str) and method_source.strip():
        src["method.py"] = method_source
    raw_probes = raw.get("probe_designs")
    probes = [dict(p) for p in raw_probes if isinstance(p, Mapping)] if isinstance(raw_probes, list) else []
    raw_dp = raw.get("effective_params_delta", 0.0)
    delta_p = 0.0 if isinstance(raw_dp, bool) or not isinstance(raw_dp, (int, float)) else float(raw_dp)
    return src, probes, delta_p, bool(str(raw.get("force_promote_reason") or "").strip())


def _passing_coverage() -> CoverageReport:
    return CoverageReport(True, 0, 0, (), (), (), 0.0, 1.0, False, ())


def _rows_to_matrix(rows: Sequence[Mapping[str, Any]], dim_names: tuple[str, ...]) -> np.ndarray | None:
    if not rows or not dim_names:
        return None
    matrix: list[list[float]] = []
    for row in rows:
        vals: list[float] = []
        for name in dim_names:
            raw_v = row.get(name)
            if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)) or not math.isfinite(float(raw_v)):
                return None
            vals.append(float(raw_v))
        matrix.append(vals)
    return np.asarray(matrix, dtype=np.float64)


def _broker_design_matrix(ctx: _LoopContext, *, visible_only: bool) -> tuple[np.ndarray | None, tuple[str, ...]]:
    if ctx.broker is None:
        return None, ctx.bundle.dim_names
    rows = ctx.broker.solver_visible_history() if visible_only else ctx.broker.all_history()
    designs = [r["design"] for r in rows if isinstance(r.get("design"), Mapping)]
    dim_names = ctx.bundle.dim_names or (tuple(sorted(designs[0])) if designs else ())
    return _rows_to_matrix(designs, dim_names), dim_names


def _compute_current_coverage(ctx: _LoopContext, *, visible_only: bool = False) -> CoverageReport:
    mat, dim_names = _broker_design_matrix(ctx, visible_only=visible_only)
    if mat is not None:
        return compute_coverage(CoverageRequest(mat, dim_names, ctx.bundle.bounds))
    if ctx.bundle.X is not None and ctx.bundle.X.ndim == 2 and ctx.bundle.dim_names:
        return compute_coverage(CoverageRequest(ctx.bundle.X, ctx.bundle.dim_names, ctx.bundle.bounds))
    return _passing_coverage()


def _execute_explore_probes(ctx: _LoopContext, probes: Sequence[Mapping[str, Any]], round_index: int) -> int:
    if ctx.broker is None or not probes or round_index > ctx.f_cfg.wave_budget:
        return 0
    wave = "wave1" if round_index == 1 else "wave2"
    executed = 0
    for design in probes:
        if ctx.broker.explore_queries_used >= ctx.broker.max_explore_queries:
            break
        ctx.broker.query(LabQueryRequest(design=design, wave=wave, scope=EvidenceScope.EXPLORE))
        executed += 1
    return executed


def _snapshot_candidate_src(ctx: _LoopContext, candidate_src: Mapping[str, str]) -> tuple[WorkspaceSnapshot, SourceAuditResult]:
    raw_cap = ctx.ws_ctx.task_spec.get("diff_cap_bytes")
    diff_cap = int(raw_cap) if not isinstance(raw_cap, bool) and isinstance(raw_cap, int) and raw_cap > 0 else None
    with tempfile.TemporaryDirectory(prefix="cand_snap_", dir=ctx.snapshots_root.parent) as tmp_str:
        stage_ws = Path(tmp_str)
        src_dir = stage_ws / "src"
        src_dir.mkdir(parents=True, exist_ok=True)
        for name, code in candidate_src.items():
            (src_dir / _normalize_candidate_filename(name)).write_text(code, encoding="utf-8")
        return create_snapshot(stage_ws, ctx.snapshots_root), audit_workspace_source(stage_ws, ctx.baseline_snapshot, diff_cap_bytes=diff_cap)


def _check_quantiles_structural(quantiles: Mapping[str, list[float]], phys_bounds: tuple[float, float] | None) -> CalibrationResult:
    reasons: list[str] = []
    for key in sorted(quantiles):
        res = validate_quantiles(quantiles[key], expected_count=99, physical_bounds=phys_bounds)
        if not res.valid:
            reasons.extend(res.reason_codes)
    unique_reasons = tuple(dict.fromkeys(reasons))
    return CalibrationResult(not unique_reasons, not unique_reasons, 0.0, 0.0, 0.0, 0.80, 1.0, None, unique_reasons)


def _split_holdout_calibration(
    y_true: np.ndarray, q_arr: np.ndarray, y_pt: np.ndarray | None, holdout_frac: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    n = y_true.size
    if n < 4 or y_pt is None or y_pt.size != n:
        return y_true, q_arr, y_pt, None
    n_hold = max(1, int(round(n * holdout_frac)))
    if n - n_hold < 2:
        return y_true, q_arr, y_pt, None
    cut = n - n_hold
    return y_true[cut:], q_arr[cut:], y_pt[cut:], (y_true[:cut] - y_pt[:cut])


def _has_fitted_param_artifacts(src_files: Mapping[str, str]) -> bool:
    import ast as _ast

    for code in src_files.values():
        try:
            tree = _ast.parse(code)
        except SyntaxError:
            continue
        for node in _ast.walk(tree):
            if isinstance(node, (_ast.List, _ast.Tuple)) and len(node.elts) >= 4:
                if all(isinstance(e, _ast.Constant) and isinstance(e.value, float) for e in node.elts):
                    return True
    return False


def _extract_coupling_flag(ctx: _LoopContext, cand_src: Mapping[str, str], eval_res: StagedEvalResult) -> tuple[bool | None, str | None]:
    base_q = eval_res.decision_quantiles or eval_res.quantiles
    if not base_q or ctx.bundle.y is None:
        return None, None
    pert = evaluate_staged(ctx.req.workspace_dir, cand_src, ctx.staging_root, target_noise_delta=_TARGET_NOISE_DELTA, check_padding=False, **_vault_eval_kwargs(ctx))
    pert_q = pert.decision_quantiles or pert.quantiles
    if not pert_q:
        return None, None
    max_diff = max((float(np.max(np.abs(np.asarray(base_q[k]) - np.asarray(pert_q[k])))) for k in set(base_q) & set(pert_q)), default=0.0)
    return (False, "UNFITTED_MAGIC_CONSTANT") if max_diff < _DATA_COUPLE_TOL else (True, None)


def _attach_coupling_result(res: CalibrationResult, coupling: tuple[bool | None, str | None], *, allow_static_fitted: bool) -> CalibrationResult:
    coupled, err = coupling
    if err is None:
        return CalibrationResult(res.passed, res.structural_valid, res.candidate_crps, res.baseline_crps, res.signed_proper_score, res.coverage_80, res.coverage_binomial_p, coupled, res.reason_codes)
    if allow_static_fitted and res.candidate_crps < res.baseline_crps and res.coverage_binomial_p >= 0.01:
        return CalibrationResult(res.passed, res.structural_valid, res.candidate_crps, res.baseline_crps, res.signed_proper_score, res.coverage_80, res.coverage_binomial_p, coupled, res.reason_codes)
    reasons = tuple(dict.fromkeys([*res.reason_codes, err]))
    return CalibrationResult(False, res.structural_valid, res.candidate_crps, res.baseline_crps, res.signed_proper_score, res.coverage_80, res.coverage_binomial_p, False, reasons)


def _calibrate_q_pred(ctx: _LoopContext, eval_res: StagedEvalResult, *, allow_static_fitted: bool) -> CalibrationResult | None:
    preds = eval_res.predictions or {}
    y_true, q_raw = _extract_target_array(eval_res, ctx.bundle), preds.get("q_pred")
    if y_true is None or not isinstance(q_raw, list) or not q_raw:
        return None
    q_arr = np.asarray(q_raw, dtype=np.float64)
    if q_arr.ndim != 2 or q_arr.shape[0] != y_true.size:
        return None
    y_pt = _coerce_numeric_1d(preds.get("predictions") if "predictions" in preds else preds.get("y_pred"))
    y_ev, q_ev, yp_ev, tr_res = _split_holdout_calibration(y_true, q_arr, y_pt, ctx.f_cfg.holdout_fraction)
    return assess_calibration(CalibrationRequest(y_ev, q_ev, y_point_pred=yp_ev, train_residuals=tr_res, physical_bounds=ctx.bundle.physical_bounds, allow_static_fitted=allow_static_fitted))


def _calibrate_ood_or_structural(ctx: _LoopContext, eval_res: StagedEvalResult, *, allow_static_fitted: bool) -> CalibrationResult:
    if eval_res.quantiles and ctx.bundle.ood_y_true is not None and len(eval_res.quantiles) == ctx.bundle.ood_y_true.size:
        q_arr = np.asarray([eval_res.quantiles[k] for k in sorted(eval_res.quantiles)], dtype=np.float64)
        return assess_calibration(CalibrationRequest(ctx.bundle.ood_y_true, q_arr, physical_bounds=ctx.bundle.physical_bounds, allow_static_fitted=allow_static_fitted))
    base_q = eval_res.decision_quantiles or eval_res.quantiles
    return _check_quantiles_structural(base_q, ctx.bundle.physical_bounds) if base_q else CalibrationResult(True, True, 0.0, 0.0, 0.0, 0.80, 1.0, None, ())


def _evaluate_calibration_for_bundle(ctx: _LoopContext, cand_src: Mapping[str, str], eval_res: StagedEvalResult) -> CalibrationResult:
    allow_static = bool((ctx.broker is not None and ctx.broker.explore_queries_used > 0) or _has_fitted_param_artifacts(cand_src))
    cal = _calibrate_q_pred(ctx, eval_res, allow_static_fitted=allow_static) or _calibrate_ood_or_structural(ctx, eval_res, allow_static_fitted=allow_static)
    return _attach_coupling_result(cal, _extract_coupling_flag(ctx, cand_src, eval_res), allow_static_fitted=allow_static)


def _evaluate_replay_if_active(ctx: _LoopContext, candidate_src: Mapping[str, str]) -> ReplayOracleCheckResult | None:
    if ctx.broker is None:
        return None
    hist = ctx.broker.solver_visible_history()
    if len(hist) < 2:
        return None
    rep_a = tuple(r["response"] for r in hist[:1] if isinstance(r.get("response"), Mapping))
    rep_b = tuple(r["response"] for r in hist[1:2] if isinstance(r.get("response"), Mapping))
    if not rep_a or not rep_b:
        return None
    return run_replay_oracle_check(ctx.req.workspace_dir, candidate_src, ctx.staging_root, ReplayOracleCheckRequest(rep_a, rep_b))


def _detect_loss_kind(eval_res: StagedEvalResult, bundle: _BundleArrays) -> str:
    preds = eval_res.predictions or {}
    y_pred = _coerce_numeric_array(preds.get("predictions") if "predictions" in preds else preds.get("y_pred"))
    y_true = _extract_any_target_array(eval_res, bundle)
    if y_pred is not None and y_true is not None and _cross_entropy_losses(y_pred, y_true) is not None and y_pred.shape != y_true.shape:
        return "cross_entropy"
    return "mse"


def _compute_significance(ctx: _LoopContext, champ_losses: np.ndarray, cand_losses: np.ndarray, meta: tuple[int, float, str]) -> SignificanceResult:
    attempt_k, delta_eff_params, loss_kind = meta
    if champ_losses.shape != cand_losses.shape or champ_losses.size < 1:
        return SignificanceResult(False, "REJECT", 1.0, 0.0, 0.0, None, False, 0.0, ("LOSS_SHAPE_MISMATCH",))
    if not np.all(np.isfinite(cand_losses)):
        return SignificanceResult(False, "REJECT", 1.0, 0.0, float("-inf"), None, False, 0.0, ("NON_FINITE_CANDIDATE_LOSS",))
    slabs = build_loro_splits(ctx.bundle.X, n_slabs=min(5, cand_losses.size)) if (
        ctx.bundle.X is not None and ctx.bundle.X.ndim == 2 and ctx.bundle.X.shape[0] == cand_losses.size and cand_losses.size >= 2
    ) else None
    return evaluate_significance(SignificanceRequest(
        incumbent_losses=champ_losses, candidate_losses=cand_losses, alpha_total=ctx.f_cfg.alpha,
        attempt_k=min(attempt_k, _MAX_GATE_ATTEMPTS), max_attempts=_MAX_GATE_ATTEMPTS,
        slab_ids=slabs, delta_eff_params=delta_eff_params, loss_kind=loss_kind,
    ))


def _evaluate_candidate_bundle(ctx: _LoopContext, champ: _ChampionState, candidate_src: dict[str, str], meta: tuple[int, float]) -> _CandidateBundle:
    attempt_k, explicit_dp = meta
    snap, audit = _snapshot_candidate_src(ctx, candidate_src)
    eval_res = evaluate_staged(ctx.req.workspace_dir, candidate_src, ctx.staging_root, **_vault_eval_kwargs(ctx))
    losses = _extract_losses(eval_res, ctx.bundle, ctx.ws_ctx.task_spec)
    est_dp = estimate_effective_param_delta(ctx.baseline_src, candidate_src, diff_bytes=audit.diff_bytes)
    delta_eff = max(explicit_dp, est_dp)
    replay = _evaluate_replay_if_active(ctx, candidate_src)
    coverage = _compute_current_coverage(ctx, visible_only=True)
    calibration = _evaluate_calibration_for_bundle(ctx, candidate_src, eval_res)
    sig = _compute_significance(ctx, champ.losses, losses, (attempt_k, delta_eff, _detect_loss_kind(eval_res, ctx.bundle)))
    return _CandidateBundle(candidate_src, snap, eval_res, losses, _compute_score(losses), audit, replay, coverage, calibration, sig)


def _falsifier_metrics_dict(ctx: _LoopContext, bundle: _CandidateBundle) -> dict[str, Any]:
    return {
        "baseline_mean_loss": _summarize_losses(ctx.baseline_losses)["mean"],
        "candidate_mean_loss": _summarize_losses(bundle.losses)["mean"],
        "mean_improvement": bundle.significance.mean_improvement,
        "significance_status": bundle.significance.status, "p_value": bundle.significance.p_value,
        "alpha_k": bundle.significance.alpha_k, "calibration_passed": bundle.calibration.passed,
        "calibration_reasons": list(bundle.calibration.reason_codes),
        "coverage_passed": bundle.coverage.passed, "coverage_reasons": list(bundle.coverage.reason_codes),
    }


def _build_falsifier_prompt(ctx: _LoopContext, bundle: _CandidateBundle) -> str:
    # Prose-blind firewall: zero Solver reasoning/explanation, zero CONFIRM rows, zero credentials.
    visible = _compact_visible_history(ctx.broker.solver_visible_history()) if ctx.broker is not None else []
    payload = {
        "program_md": ctx.ws_ctx.program_md, "task": _compact_task_spec(ctx.ws_ctx.task_spec),
        "baseline_method_py": ctx.baseline_src.get("method.py", ""),
        "candidate_method_py": bundle.src.get("method.py", ""),
        "metrics": _falsifier_metrics_dict(ctx, bundle),
        "coverage": _public_coverage_dict(bundle.coverage), "visible_history": visible,
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _execute_ticket_sandbox(ctx: _LoopContext, src_files: Mapping[str, str], ticket: FalsificationTicket, seed: int) -> tuple[bool, tuple[str, ...], tuple[float, ...]]:
    with tempfile.TemporaryDirectory(prefix="tkt_", dir=ctx.staging_root) as stage_str, tempfile.TemporaryDirectory(prefix="tktt_", dir=ctx.staging_root) as tmp_str:
        stage_dir = Path(stage_str)
        _prepare_staging_dir(ctx.req.workspace_dir, src_files, stage_dir)
        (stage_dir / "_ticket_runner.py").write_text(_TICKET_RUNNER_SCRIPT, encoding="utf-8")
        pb = list(ctx.bundle.physical_bounds) if ctx.bundle.physical_bounds is not None else None
        tkt_cfg = {"seed": seed, "invariant_kind": ticket.invariant_kind or "", "physical_bounds": pb, "queries": [dict(q) for q in ticket.adversarial_queries]}
        atomic_write_json(stage_dir / "ticket_cfg.json", tkt_cfg)
        spec = JobSpec(f"ticket-{ticket.ticket_id}", (sys.executable, "-I", str(stage_dir / "_ticket_runner.py"), str(stage_dir)), stage_dir, ExecutionPurpose.DEBUG, 30.0, {}, Path(tmp_str))
        job = PosixSubprocessBase().run_subprocess(spec)
        out_path = stage_dir / "ticket_out.json"
        if job.timed_out or job.returncode != 0 or not out_path.is_file():
            return False, (f"SANDBOX_RC_{job.returncode}",), (1.0,)
        doc = json.loads(out_path.read_text(encoding="utf-8"))
        return bool(doc.get("passed")), tuple(str(v) for v in doc.get("violations", ())), tuple(float(e) for e in doc.get("errors", ()))


def _collect_ticket_outcomes(ctx: _LoopContext, src_files: Mapping[str, str], ticket: FalsificationTicket) -> TicketOutcomeSet:
    rep0 = _execute_ticket_sandbox(ctx, src_files, ticket, seed=0)
    rep1 = _execute_ticket_sandbox(ctx, src_files, ticket, seed=1)
    return TicketOutcomeSet((rep0[0], rep1[0]), tuple(dict.fromkeys([*rep0[1], *rep1[1]])), (*rep0[2], *rep1[2]), _DEFAULT_REGRESS_TOL)


def _write_ticket_audit(state_dir: Path, round_index: int, adjudications: Sequence[TicketAdjudication], surviving: Sequence[TicketAdjudication]) -> Path:
    path = state_dir / "falsifier" / f"tickets_k{round_index}.json"
    atomic_write_json(path, {
        "schema_version": "cbe.v1.falsifier_tickets", "round_index": round_index,
        "surviving_ids": [t.ticket_id for t in surviving],
        "adjudications": [{"ticket_id": a.ticket_id, "status": a.status.value, "severity": a.severity.value, "kept": a.kept, "reason_codes": list(a.reason_codes)} for a in adjudications],
    })
    return path


def _adjudicate_raw_ticket(ctx: _LoopContext, champ: _ChampionState, bundle: _CandidateBundle, item: Mapping[str, Any]) -> tuple[TicketAdjudication, list[dict[str, Any]]]:
    ticket = validate_falsifier_ticket(item)
    if not ticket.valid:
        return adjudicate_ticket(ticket, baseline_outcomes=TicketOutcomeSet(()), candidate_outcomes=TicketOutcomeSet(())), []
    adj = adjudicate_ticket(ticket, baseline_outcomes=_collect_ticket_outcomes(ctx, champ.src, ticket), candidate_outcomes=_collect_ticket_outcomes(ctx, bundle.src, ticket))
    return adj, ([dict(q) for q in ticket.adversarial_queries] if adj.kept else [])


def _run_falsifier_stage(ctx: _LoopContext, champ: _ChampionState, bundle: _CandidateBundle, round_index: int) -> _FalsifierOutcome:
    if ctx.f_cfg.falsifier_mode == "off":
        return _FalsifierOutcome((), [], [], True, _write_ticket_audit(ctx.state_dir, round_index, (), ()))
    prompt = _JsonPrompt(_FALSIFIER_SYSTEM_PROMPT, _build_falsifier_prompt(ctx, bundle), f"v1_falsifier_r{round_index}", max_tokens=1024)
    raw = _call_metered_json(_resolve_critic_evaluator(ctx, round_index), prompt, ctx)
    raw_tickets = raw.get("tickets") if isinstance(raw.get("tickets"), list) else []
    pairs = [_adjudicate_raw_ticket(ctx, champ, bundle, it) for it in raw_tickets if isinstance(it, Mapping)]
    adjudications, verified_queries = [p[0] for p in pairs], [q for p in pairs for q in p[1]]
    surviving, early_eligible = filter_verified_tickets(adjudications)
    return _FalsifierOutcome(tuple(adjudications), surviving, verified_queries, early_eligible, _write_ticket_audit(ctx.state_dir, round_index, adjudications, surviving))


def _build_wave3_points(ctx: _LoopContext, n_3: int, adv_queries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    reserved_adv = min(len(adv_queries), max(1, n_3 // 2)) if adv_queries else 0
    points: list[dict[str, Any]] = [dict(q) for q in adv_queries[:reserved_adv]]
    orth_slots = n_3 - len(points)
    mat, dim_names = _broker_design_matrix(ctx, visible_only=False)
    base_mat = mat if mat is not None else ctx.bundle.X
    if orth_slots > 0 and base_mat is not None and base_mat.ndim == 2 and base_mat.shape[1] == len(dim_names):
        points.extend(suggest_orthogonal_probes(base_mat, dim_names, ctx.bundle.bounds, n_probes=orth_slots))
    extra = [dict(q) for q in adv_queries[reserved_adv : reserved_adv + max(0, n_3 - len(points))]]
    return (points + extra)[:n_3]


def _reload_commitment_from_disk(waves_dir: Path, wave_id: str) -> WaveCommitment:
    pub = json.loads((waves_dir / f"{wave_id}.commitment.json").read_text(encoding="utf-8"))
    nonce_doc = json.loads((waves_dir / f"{wave_id}.nonce.json").read_text(encoding="utf-8"))
    return WaveCommitment(
        str(pub["wave_id"]), EvidenceScope(str(pub["scope"])), str(pub["candidate_sha256"]),
        str(pub["x3_canonical_sha256"]), str(nonce_doc["nonce"]), str(pub["commit_merkle_root"]), int(pub["n_points"]),
    )


def _prefilter_wave3_points(broker: LabBroker, points: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    valid: list[dict[str, Any]] = []
    for pt in points:
        try:
            chk = broker.dry_run(pt)
        except ContractError:
            continue
        if chk.get("valid") is False:
            continue
        valid.append(dict(pt))
    return valid


def _execute_wave3_queries(broker: LabBroker, x3_points: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    records: list[dict[str, Any]] = []
    for pt in x3_points:
        try:
            resp = broker.query(LabQueryRequest(pt, "wave3", EvidenceScope.CONFIRM))
        except ContractError:
            return records, False
        records.append({"design": dict(pt), "response": resp})
    return records, True


def _run_wave3_commit_reveal(ctx: _LoopContext, champ: _ChampionState, bundle: _CandidateBundle, adv_queries: Sequence[Mapping[str, Any]]) -> _Wave3Outcome:
    if ctx.broker is None:
        return _Wave3Outcome(0, True, (), tier="B", scored=False)
    n_12 = ctx.broker.wave_counts["wave1"] + ctx.broker.wave_counts["wave2"]
    n_3 = compute_wave3_budget(int(ctx.dev_budget), n_12, explore_frac=ctx.f_cfg.wave_max_explore_frac)
    raw_pts = _build_wave3_points(ctx, n_3, adv_queries) if n_3 > 0 else []
    x3_points = _prefilter_wave3_points(ctx.broker, raw_pts) if raw_pts else []
    if not x3_points:
        return _Wave3Outcome(0, True, (), tier="B", scored=False)
    waves_dir, wave_id = ctx.state_dir / "waves", f"wave3_r{champ.round_index}"
    created = create_wave_commitment(WaveCommitRequest(wave_id, bundle.snapshot.tree_sha256, tuple(x3_points), EvidenceScope.CONFIRM, waves_dir))
    atomic_write_json(waves_dir / "wave_commitment.json", created.to_public_dict())
    verify_wave_commitment(_reload_commitment_from_disk(waves_dir, wave_id), bundle.snapshot.tree_sha256, x3_points)
    records, ok = _execute_wave3_queries(ctx.broker, x3_points)
    if not ok:
        return _Wave3Outcome(len(records), False, ("WAVE3_CONFIRM_FAILED",), tier="B", scored=False)
    med = float(np.median(bundle.losses)) if bundle.losses.size and np.all(np.isfinite(bundle.losses)) else None
    sc = score_wave3_confirm(Wave3ScoreRequest(ctx.req.workspace_dir, bundle.src, champ.src, ctx.staging_root, tuple(records), holdout_median_loss=med))
    return _Wave3Outcome(len(records), sc.passed, sc.reason_codes, tier=sc.tier, scored=sc.scored)


def _build_hygiene_report(bundle: _CandidateBundle, wave3: _Wave3Outcome) -> HygieneReport:
    reasons = list(bundle.audit.violations)
    passed = bundle.audit.passed and wave3.ok
    reasons.extend(wave3.reason_codes)
    if bundle.eval_res.padding_check_passed is False:
        passed = False; reasons.append("PADDING_INVARIANCE_FAILED")
    if bundle.replay is not None and not (bundle.replay.ok and bundle.replay.exhausted_fallback_ok and bundle.replay.oracle_sensitive):
        passed = False; reasons.append("REPLAY_ORACLE_FAILED")
    return HygieneReport(0, passed, tuple(dict.fromkeys(reasons)))


def _advance_champion(champ: _ChampionState, bundle: _CandidateBundle) -> None:
    champ.snapshot, champ.src, champ.eval_res = bundle.snapshot, bundle.src, bundle.eval_res
    champ.losses, champ.score, champ.promoted_any = bundle.losses, bundle.score, True
    champ.last_p_value = bundle.significance.p_value
    champ.last_cal_n = int(bundle.losses.size)
    champ.last_pit_pvalue = bundle.calibration.coverage_binomial_p
    champ.last_cal_passed = bundle.calibration.passed


def _record_gate_outcome(champ: _ChampionState, receipt: PromotionReceipt, receipt_path: Path, falsifier: _FalsifierOutcome) -> None:
    champ.last_promotion_receipt, champ.last_promotion_path = receipt, receipt_path
    champ.last_gate_reasons, champ.surviving_tickets = receipt.reason_codes, falsifier.surviving
    champ.verified_adv_queries = falsifier.verified_queries


def _unprobed_axis_tickets(ctx: _LoopContext, cov: CoverageReport) -> list[dict[str, Any]]:
    if not cov.constant_axes:
        return []
    bmap = dict(zip(ctx.bundle.dim_names, ctx.bundle.bounds)) if ctx.bundle.bounds else {}
    return [{"ticket_id": f"unprobed_{a}", "category": "UNPROBED_ACTIVE_AXIS", "axes": [a], "bounds": list(bmap[a]) if bmap.get(a) else None} for a in cov.constant_axes]


def _apply_promotion_decision(ctx: _LoopContext, champ: _ChampionState, bundle: _CandidateBundle, gate_inputs: tuple[_FalsifierOutcome, _Wave3Outcome]) -> bool:
    falsifier, wave3 = gate_inputs
    # Coverage MUST stay strictly over EXPLORE so Wave-3 CONFIRM never launders an unprobed axis.
    gate_cov = _compute_current_coverage(ctx, visible_only=True)
    champ.diagnostic_tickets = _unprobed_axis_tickets(ctx, gate_cov)
    gate_req = PromotionGateRequest(bundle.snapshot.tree_sha256, champ.snapshot.tree_sha256, bundle.score, champ.score, _build_hygiene_report(bundle, wave3), gate_cov, bundle.calibration, bundle.significance, falsifier.adjudications, champ.round_index, ctx.baseline_snapshot.tree_sha256)
    receipt = evaluate_promotion_gate(gate_req)
    receipt_path = ctx.state_dir / "promotion_receipt.json"
    write_promotion_receipt(receipt_path, receipt)
    _record_gate_outcome(champ, receipt, receipt_path, falsifier)
    if receipt.verdict != GateVerdict.PROMOTE_TO_CHAMPION:
        return False
    _advance_champion(champ, bundle)
    if falsifier.early_accept_eligible:
        champ.early_accept = True
    return falsifier.early_accept_eligible


def _compute_residuals(ctx: _LoopContext, champ: _ChampionState) -> np.ndarray | None:
    y_true = _extract_target_array(champ.eval_res, ctx.bundle)
    if y_true is None or not champ.eval_res.predictions:
        return None
    raw_p = champ.eval_res.predictions.get("predictions") if "predictions" in champ.eval_res.predictions else champ.eval_res.predictions.get("y_pred")
    y_pred = _coerce_numeric_1d(raw_p)
    return (y_true - y_pred) if (y_pred is not None and y_pred.size == y_true.size) else None


def _run_one_round(ctx: _LoopContext, champ: _ChampionState, round_index: int) -> bool:
    champ.round_index = round_index
    if ctx.req.lease is not None:
        ctx.req.lease.heartbeat()
    r_in = _RoundInputs(round_index, _compute_current_coverage(ctx, visible_only=True), champ.losses, _compute_residuals(ctx, champ), champ.surviving_tickets, ctx.broker.solver_visible_history() if ctx.broker else [], champ.diagnostic_tickets)
    raw_solver = _call_metered_json(_resolve_solver_evaluator(ctx, round_index), _JsonPrompt(_SOLVER_SYSTEM_PROMPT, _build_solver_prompt(ctx, champ, r_in), f"v1_solver_r{round_index}", max_tokens=4096), ctx)
    cand_src, probes, delta_p, force_promote = _extract_solver_action(raw_solver, champ.src)
    champ.queries_used += _execute_explore_probes(ctx, probes, round_index)
    bundle = _evaluate_candidate_bundle(ctx, champ, cand_src, (round_index, delta_p))
    champ.candidate_sha256, champ.last_candidate_snapshot = bundle.snapshot.tree_sha256, bundle.snapshot
    champ.alpha_spent += bundle.significance.alpha_k
    champ.last_force_promote = force_promote
    falsifier = _run_falsifier_stage(ctx, champ, bundle, round_index)
    wave3 = _run_wave3_commit_reveal(ctx, champ, bundle, falsifier.verified_queries)
    champ.queries_used += wave3.queries_executed
    should_stop = _apply_promotion_decision(ctx, champ, bundle, (falsifier, wave3))
    _write_solver_state(ctx, champ, dirty_count=0)
    return should_stop


def _parse_decision_items(raw_items: Any) -> tuple[DecisionItem, ...]:
    if not isinstance(raw_items, list) or not raw_items:
        return ()
    return tuple(
        DecisionItem(str(r["item_id"]), str(r.get("action_type", "deploy")), float(r["threshold"]), float(r.get("cost_c", 0.5)), float(r.get("weight", 1.0)), float(r.get("prior_d0", 0.50)))
        for r in raw_items if isinstance(r, Mapping) and "item_id" in r and "threshold" in r
    )


def _item_ood_weight(payload: Mapping[str, Any], bmap: Mapping[str, tuple[float, float] | None]) -> float:
    exc = 0.0
    for key, pair in bmap.items():
        val = payload.get(key)
        if pair is None or isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        exc = max(exc, max(0.0, pair[0] - float(val), float(val) - pair[1]) / max(pair[1] - pair[0], 1e-6))
    return float(min(1.0, math.exp(-exc)))


def _compute_ood_weights(ctx: _LoopContext) -> dict[str, float]:
    raw_items = ctx.ws_ctx.task_spec.get("decision_items")
    if not isinstance(raw_items, list) or not ctx.bundle.bounds:
        return {}
    bmap = dict(zip(ctx.bundle.dim_names, ctx.bundle.bounds))
    return {str(r["item_id"]): _item_ood_weight(r.get("query_payload") or {}, bmap) for r in raw_items if isinstance(r, Mapping) and "item_id" in r}


def _derive_task_decisions(ctx: _LoopContext, champ: _ChampionState) -> tuple[dict[str, float] | None, Path | None]:
    items = _parse_decision_items(ctx.ws_ctx.task_spec.get("decision_items"))
    if not items:
        return None, None
    is_baseline = champ.snapshot.tree_sha256 == ctx.baseline_snapshot.tree_sha256
    scale = 0.0 if is_baseline else min(_MAX_CONFIDENCE_SCALE, max(_MIN_CONFIDENCE_SCALE, 1.0 - champ.last_p_value))
    q_map = {it.item_id: champ.eval_res.decision_quantiles[it.item_id] for it in items if it.item_id in champ.eval_res.decision_quantiles}
    direction = str(ctx.ws_ctx.task_spec.get("decision_direction") or "higher_than_threshold")
    dec_req = DecisionRequest(items, q_map, direction, confidence_scale=scale, calibration_n=champ.last_cal_n, pit_pvalue=champ.last_pit_pvalue, calibration_passed=champ.last_cal_passed, ood_weights=_compute_ood_weights(ctx))
    dec_res = derive_decisions(dec_req)
    summary_path = ctx.state_dir / "decisions_summary.json"
    atomic_write_json(summary_path, {"decisions": dec_res.decisions, "confidence_scale": scale, "passed": dec_res.passed, "reason_codes": list(dec_res.reason_codes)})
    return dec_res.decisions, summary_path


def _build_loop_result(ctx: _LoopContext, champ: _ChampionState, pub_receipt: PublicationReceipt, paths: tuple[Path, Path, Path | None]) -> WorkspaceLoopResult:
    state_path, delivery_path, decisions_path = paths
    return WorkspaceLoopResult(
        int(ExitCode.OK), "WORKSPACE_DELIVERED", champ.promoted_any or pub_receipt.promoted,
        champ.early_accept, champ.round_index, ctx.baseline_snapshot.tree_sha256,
        champ.snapshot.tree_sha256, pub_receipt.final_tree_sha256, pub_receipt.dirty_count,
        champ.alpha_spent, champ.queries_used, state_path, champ.last_promotion_path,
        ctx.state_dir / "publication_receipt.json", delivery_path, decisions_path,
    )


def _choose_publish_snapshot(ctx: _LoopContext, champ: _ChampionState) -> WorkspaceSnapshot:
    if not ctx.f_cfg.rollback_on_fail and not ctx.req.benchmark_sealed and champ.last_candidate_snapshot is not None:
        return champ.last_candidate_snapshot
    return champ.snapshot


def _execute_publish(ctx: _LoopContext, champ: _ChampionState) -> tuple[PublicationReceipt, Path | None]:
    target_snap = _choose_publish_snapshot(ctx, champ)
    is_base = target_snap.tree_sha256 == ctx.baseline_snapshot.tree_sha256
    if is_base and ctx.f_cfg.rollback_on_fail:
        return publish_baseline_abstain(ctx.req.workspace_dir, ctx.req.run_dir, ctx.baseline_snapshot, final=ctx.f_cfg.workspace_final, executor=ctx.req.executor), None
    decisions, decisions_path = _derive_task_decisions(ctx, champ)
    rec = publish_verified(ctx.req.workspace_dir, ctx.req.run_dir, target_snap, ctx.baseline_snapshot, decisions=decisions, force_promote=False if is_base else champ.last_force_promote, final=ctx.f_cfg.workspace_final, executor=ctx.req.executor)
    return rec, decisions_path


def _publish_and_finalize(ctx: _LoopContext, champ: _ChampionState) -> WorkspaceLoopResult:
    pub_receipt, decisions_path = _execute_publish(ctx, champ)
    if pub_receipt.dirty_count != 0:
        raise ReconcileRequiredError(f"Workspace dirty after publication (dirty_count={pub_receipt.dirty_count}).")
    state_path = _write_solver_state(ctx, champ, pub_receipt.dirty_count)
    delivery_path = PosixWorkspaceExecutor(ctx.req.run_dir).write_workspace_delivery_receipt(ctx.req.run_dir, ctx.req.workspace_dir, profile="workspace-falsify", promoted=champ.promoted_any or pub_receipt.promoted, budget_summary=ctx.req.budget.summary() if ctx.req.budget is not None else {})
    return _build_loop_result(ctx, champ, pub_receipt, (state_path, delivery_path, decisions_path))


def _paused_result(ctx: _LoopContext, champ: _ChampionState, *, reason: str = "USER_PAUSED") -> WorkspaceLoopResult:
    if ctx.req.store is not None:
        InterruptController.park_run_safely(ctx.req.run_dir, ctx.req.store.load_state(), store=ctx.req.store, reason=reason.lower())
    state_path = _write_solver_state(ctx, champ, dirty_count=0)
    return WorkspaceLoopResult(
        int(ExitCode.BUDGET_OR_INFRA_PAUSED), reason, False, False, champ.round_index,
        ctx.baseline_snapshot.tree_sha256, champ.snapshot.tree_sha256, champ.snapshot.tree_sha256,
        0, champ.alpha_spent, champ.queries_used, state_path,
    )


def _run_rounds_loop(ctx: _LoopContext, champ: _ChampionState) -> WorkspaceLoopResult | None:
    max_rounds = min(1 + ctx.f_cfg.max_falsifier_rounds, _MAX_GATE_ATTEMPTS)
    for round_index in range(1, max_rounds + 1):
        if ctx.req.interrupts is not None and ctx.req.interrupts.should_park_safely(ctx.req.run_dir):
            return _paused_result(ctx, champ, reason="USER_PAUSED")
        try:
            if _run_one_round(ctx, champ, round_index):
                return None
        except _BudgetExhaustedSignal:
            return _paused_result(ctx, champ, reason="BUDGET_EXHAUSTED")
    return None


def run_workspace_falsification_loop(req: WorkspaceLoopRequest) -> WorkspaceLoopResult:
    """Execute the CBE v1 wave-based Solver <-> Executable Falsification Gate loop."""
    f_cfg = validate_falsification_config(req.falsification_config, solver_model=req.solver_model, benchmark_sealed=req.benchmark_sealed)
    vault = seal_unsplit_holdout(req.workspace_dir, req.run_dir / "falsification" / "holdout_vault", f_cfg.holdout_fraction, seed=0)
    try:
        ctx = _init_loop_context(req, vault=vault)
        champ = _ChampionState(ctx.baseline_snapshot, dict(ctx.baseline_src), ctx.baseline_eval, ctx.baseline_losses, _compute_score(ctx.baseline_losses))
        paused = _run_rounds_loop(ctx, champ)
    finally:
        restore_unsplit_dev_bundle(req.workspace_dir, vault)
    return paused if paused is not None else _publish_and_finalize(ctx, champ)
