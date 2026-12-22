"""Stateless 3-function bundle harness, confirm registry, shift guard, and S5-S9 runners."""

from __future__ import annotations

import ast
import hashlib
import hmac
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from p_accept.proposal_gate import canonical_json_sha256

from cbe.contracts import ContractError, IsolationViolationError
from cbe.primitives.probe_engine import _OPERATOR_LEAK_RE
from cbe.runtime.executors import LocalSandboxExecutor, OCIExecutor, SSHExecutor
from cbe.runtime.falsification_gate import (
    MdlCheckResult,
    SignificanceRequest,
    build_loro_splits,
    compute_scale_invariant_mdl,
    evaluate_significance,
)
from cbe.runtime.sandbox_harness import (
    run_isolated_python_harness,
    validate_untrusted_python_source,
)
from cbe.runtime.workspace_env import estimate_effective_param_delta
from cbe.state.store import atomic_write_json

REQUIRED_BUNDLE_FUNCTIONS: tuple[str, ...] = ("generate_split", "fit_models", "predict_models")
REQUIRED_MODEL_IDS: tuple[str, ...] = ("M0", "M1", "M2")
CONFIRM_REGISTRY_SCHEMA = "cbe.v1.confirm_registry"
STATIC_VAULT_SCHEMA = "cbe.v1.static_vault"
WAVE_COMMITMENT_SCHEMA = "cbe.v1.wave_commitment"
QUARANTINE_SCHEMA = "cbe.v1.deferred_method_quarantine"

_ALLOWED_LOSS_KINDS = frozenset({"mse", "cross_entropy", "nll"})
_FORBIDDEN_TARGET_KEYS = frozenset({"y", "y_confirm", "target", "targets", "label", "labels"})
_NON_PARAM_KEYS = frozenset(
    {
        "metric", "metrics", "loss", "losses", "mse", "nll", "mdl", "p_value",
        "score", "scores", "accuracy", "r2", "reported_loss", "reported_metric",
        "reported_mse", "reported_mdl", "fake_metric", "fake_loss", "fake_mse",
    }
)
_LOWER_DIRECTIONS = frozenset({"lower_is_better", "less_than", "lt", "<", "decrease", "lower", "m2_lt_m1"})
_HIGHER_DIRECTIONS = frozenset({"higher_is_better", "greater_than", "gt", ">", "increase", "higher", "m2_gt_m1"})
_LORO_SLABS = 5
_INT_FLOAT_EXACT_LIMIT = 1 << 53
_QUANTIZE_SWITCH = 1e15

_BUNDLE_RUNNER_SCRIPT = """import json
import bundle_module

def _to_native(val):
    if hasattr(val, 'tolist'):
        return val.tolist()
    if hasattr(val, 'item') and not isinstance(val, (bytes, bytearray)):
        return val.item()
    if isinstance(val, dict):
        return {str(k): _to_native(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_native(v) for v in val]
    return val

with open('_bundle_input.json', 'r', encoding='utf-8') as _fh:
    _req = json.load(_fh)
_mode = _req['mode']
if _mode == 'generate_split':
    _out = bundle_module.generate_split(_req['split_tag'], _req['seed'], _req['regime_spec'])
elif _mode == 'fit_models':
    _out = bundle_module.fit_models(_req['train_data'])
elif _mode == 'predict_models':
    _out = bundle_module.predict_models(_req['fitted_state'], _req['x_only'])
else:
    raise ValueError(f'Unknown mode: {_mode}')
with open(_CBE_RESULT_PATH, 'w', encoding='utf-8') as _out_fh:
    json.dump({'output': _to_native(_out)}, _out_fh, sort_keys=True)
"""


@dataclass(frozen=True)
class BundleValidationResult:
    """Validation and pre-method quarantine result for a stateless bundle."""

    valid: bool
    filename: str
    bundle_sha256: str
    top_level_functions: tuple[str, ...]
    quarantined: bool
    quarantine_payload: dict[str, Any] | None


@dataclass(frozen=True)
class BundleExploreRequest:
    """Inputs for isolated S5-S8 explore, 5-slab LORO, and scale-invariant MDL."""

    work_dir: Path
    bundle_source: str
    registry_path: Path
    regime_spec: Mapping[str, Any]
    explore_seed: int = 101
    pre_method: bool = True
    loss_kind: str = "mse"
    executor: LocalSandboxExecutor | OCIExecutor | SSHExecutor | None = None
    filename: str = "experiment_bundle.py"


@dataclass(frozen=True)
class BundleExploreResult:
    """Deterministic S5-S8 outputs and fitted state passed into S9 blind confirm."""

    ok: bool
    n_samples: int
    m0_losses: tuple[float, ...]
    m1_losses: tuple[float, ...]
    m2_losses: tuple[float, ...]
    x_explore: np.ndarray
    explore_row_uids: tuple[str, ...]
    fitted_state: dict[str, Any]
    mdl_m2_vs_m1: MdlCheckResult
    mdl_m1_vs_m0: MdlCheckResult
    delta_eff_params: float
    coverage_matrix: tuple[tuple[float, ...], ...]
    artifact_sha256: str
    error: str | None = None


@dataclass(frozen=True)
class ConfirmClaimSpec:
    """Pre-committed claim envelope for one blind S9 Y_new confirmation round."""

    claim_id: str
    round_r: int
    metric_fn_sha256: str
    inequality_direction: str
    null_margin_tau0: float
    shifted_regime: Mapping[str, Any]
    commit_dir: Path
    alpha_r: float = 0.025
    shift_bounds: tuple[float, float] = (0.10, 0.95)


@dataclass(frozen=True)
class BundleConfirmRequest:
    """Inputs for target-stripped S9 blind Y_new confirmation."""

    work_dir: Path
    bundle_source: str
    fitted_state: Mapping[str, Any]
    explore_result: BundleExploreResult
    confirm_spec: ConfirmClaimSpec
    registry_path: Path
    controller_secret: bytes
    executor: LocalSandboxExecutor | OCIExecutor | SSHExecutor | None = None
    pre_method: bool = True
    filename: str = "experiment_bundle.py"
    loss_kind: str = "mse"


@dataclass(frozen=True)
class BundleConfirmResult:
    """Blind confirmation outcome with pre-prediction commitment digest."""

    passed: bool
    claim_id: str
    round_r: int
    directional_effect: float
    p_value: float
    alpha_r: float
    ks_shift: float
    n_confirm: int
    commitment_sha256: str
    artifact_sha256: str
    reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class _SplitData:
    x_2d: np.ndarray
    x_raw: list[Any]
    y_arr: np.ndarray
    sample_ids: list[str]
    design_queries: list[Any] | None


@dataclass(frozen=True)
class _SubprocessSpec:
    step_dir: Path
    operation_id: str
    payload: Mapping[str, Any]
    executor: LocalSandboxExecutor | OCIExecutor | SSHExecutor | None


@dataclass(frozen=True)
class _ExploreStats:
    losses: dict[str, np.ndarray]
    fitted_state: dict[str, Any]
    mdl_m2_vs_m1: MdlCheckResult
    mdl_m1_vs_m0: MdlCheckResult
    delta_eff_params: float
    coverage_matrix: tuple[tuple[float, ...], ...]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _to_json_native(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_to_json_native(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _to_json_native(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_native(item) for item in value]
    return value


def _write_exclusive_json(target: Path, payload: Mapping[str, Any], error_msg: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    try:
        fd = os.open(str(target), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise IsolationViolationError(error_msg) from exc
    with os.fdopen(fd, "wb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())


def _node_leak_text(node: ast.AST) -> str | None:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.arg):
        return node.arg
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _scan_operator_leaks(source: str, tree: ast.AST) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for line_no, line in enumerate(source.splitlines(), start=1):
        if _OPERATOR_LEAK_RE.search(line):
            _record_leak_hit(hits, seen, line_no, "regex_operator_token")
    for node in ast.walk(tree):
        text = _node_leak_text(node)
        if text is not None and _OPERATOR_LEAK_RE.search(text):
            _record_leak_hit(hits, seen, int(getattr(node, "lineno", 0)), "ast_operator_token")
    return hits


def _record_leak_hit(
    hits: list[dict[str, Any]], seen: set[tuple[int, str]], line_no: int, kind: str
) -> None:
    key = (line_no, kind)
    if key not in seen:
        seen.add(key)
        hits.append({"line": line_no, "kind": kind})


def _build_quarantine_payload(
    source: str, filename: str, bundle_sha: str, hits: list[dict[str, Any]]
) -> dict[str, Any]:
    token_types = sorted({hit["kind"] for hit in hits})
    line_numbers = sorted({hit["line"] for hit in hits})
    return {
        "schema_version": QUARANTINE_SCHEMA,
        "filename": filename,
        "bundle_sha256": bundle_sha,
        "match_count": len(hits),
        "token_types": token_types,
        "line_numbers": line_numbers,
        "quarantined_source": source,
        "event_summary": {"quarantined": True, "bundle_sha256": bundle_sha, "match_count": len(hits)},
    }


def validate_bundle_source(
    source: str, *, pre_method: bool, filename: str = "experiment_bundle.py"
) -> BundleValidationResult:
    """Validate 3-function stateless bundle contract and quarantine pre-method leaks."""
    if pre_method and Path(filename).name.lower() == "method_bundle.py":
        raise IsolationViolationError("method_bundle.py is forbidden while pre_method=True.")
    validate_untrusted_python_source(source, forbid_operator_leaks=False)
    tree = ast.parse(source, filename=filename)
    top_funcs = tuple(node.name for node in tree.body if isinstance(node, ast.FunctionDef))
    missing = [name for name in REQUIRED_BUNDLE_FUNCTIONS if name not in top_funcs]
    if missing:
        raise ContractError(f"Bundle {filename} missing required top-level function(s): {missing}")
    bundle_sha = _sha256_text(source)
    if not pre_method:
        return BundleValidationResult(True, filename, bundle_sha, top_funcs, False, None)
    hits = _scan_operator_leaks(source, tree)
    if hits:
        payload = _build_quarantine_payload(source, filename, bundle_sha, hits)
        return BundleValidationResult(False, filename, bundle_sha, top_funcs, True, payload)
    return BundleValidationResult(True, filename, bundle_sha, top_funcs, False, None)


def _require_clean_bundle(source: str, pre_method: bool, filename: str) -> str:
    validation = validate_bundle_source(source, pre_method=pre_method, filename=filename)
    if validation.quarantined:
        count = validation.quarantine_payload["match_count"] if validation.quarantine_payload else 0
        raise IsolationViolationError(
            f"Bundle quarantined before execution (sha256={validation.bundle_sha256[:12]}, matches={count})."
        )
    return validation.bundle_sha256


def _quantize_real(value: int | float | np.integer | np.floating) -> str:
    if isinstance(value, (int, np.integer)) and abs(int(value)) >= _INT_FLOAT_EXACT_LIMIT:
        return f"i:{int(value)}"
    num = float(value)
    if not math.isfinite(num):
        raise ContractError(f"Non-finite numeric value in row_uid computation: {value!r}")
    if abs(num) >= _QUANTIZE_SWITCH:
        return f"{num:.9e}"
    quantized = round(num, 9)
    return f"{0.0 if quantized == 0.0 else quantized:.9f}"


def _canonicalize_value(value: Any) -> Any:
    if isinstance(value, bool) or isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return _quantize_real(value)
    if isinstance(value, np.ndarray):
        return [_canonicalize_value(item) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {str(key): _canonicalize_value(val) for key, val in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonicalize_value(item) for item in value]
    return value


def compute_row_uids(x_rows: Sequence[Any]) -> tuple[str, ...]:
    """Compute SHA-256 content digests per row with 1e-9 float quantization."""
    rows: Sequence[Any] = x_rows.tolist() if isinstance(x_rows, np.ndarray) else x_rows
    uids: list[str] = []
    for row in rows:
        canon = _canonicalize_value(row)
        encoded = json.dumps(canon, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        uids.append(hashlib.sha256(encoded).hexdigest())
    return tuple(uids)


def _validate_uids(row_uids: Sequence[str], label: str) -> list[str]:
    if not row_uids:
        raise ContractError(f"{label} must be non-empty.")
    cleaned = [str(uid) for uid in row_uids]
    if any(not uid for uid in cleaned):
        raise ContractError(f"{label} contains empty row_uid.")
    return cleaned


class CumulativeConfirmRegistry:
    """Persistent content-hashed row_uid registry enforcing explore/confirm disjointness."""

    def __init__(self, registry_path: Path) -> None:
        self.registry_path = Path(registry_path)
        self._explore_uids: list[str] = []
        self._confirm_by_round: dict[str, list[str]] = {}
        self._load()

    @property
    def explore_uids(self) -> tuple[str, ...]:
        return tuple(self._explore_uids)

    @property
    def confirm_by_round(self) -> dict[str, tuple[str, ...]]:
        return {key: tuple(vals) for key, vals in self._confirm_by_round.items()}

    def _load(self) -> None:
        if not self.registry_path.is_file():
            return
        raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
        if raw.get("schema_version") != CONFIRM_REGISTRY_SCHEMA:
            raise ContractError(f"Unexpected confirm registry schema: {raw.get('schema_version')!r}")
        self._explore_uids = [str(u) for u in raw.get("explore_uids", ())]
        self._confirm_by_round = {str(k): [str(u) for u in v] for k, v in dict(raw.get("confirm_by_round", {})).items()}

    def _persist(self) -> None:
        payload = {
            "schema_version": CONFIRM_REGISTRY_SCHEMA,
            "explore_uids": self._explore_uids,
            "confirm_by_round": self._confirm_by_round,
        }
        atomic_write_json(self.registry_path, payload)

    def register_explore(self, row_uids: Sequence[str]) -> None:
        """Record explore-split row_uids atomically, rejecting overlap with confirmed rows."""
        self._load()
        cleaned = _validate_uids(row_uids, "explore row_uids")
        prior_confirm = set().union(*self._confirm_by_round.values()) if self._confirm_by_round else set()
        overlap = set(cleaned) & prior_confirm
        if overlap:
            raise IsolationViolationError(f"Explore split overlaps {len(overlap)} prior confirm row_uid(s).")
        self._explore_uids = sorted(set(self._explore_uids) | set(cleaned))
        self._persist()

    def verify_and_register_confirm(self, round_r: int, row_uids: Sequence[str]) -> None:
        """Fail closed on duplicate rows, reused rounds, or overlap with explore/prior rounds."""
        if isinstance(round_r, bool) or not isinstance(round_r, int) or round_r < 0:
            raise ContractError(f"round_r must be a non-negative integer, got {round_r!r}")
        self._load()
        round_key = str(round_r)
        if round_key in self._confirm_by_round:
            raise IsolationViolationError(f"Confirm round {round_r} is already registered.")
        cleaned = _validate_uids(row_uids, "confirm row_uids")
        uid_set = set(cleaned)
        if len(uid_set) != len(cleaned):
            raise IsolationViolationError(f"Confirm round {round_r} contains duplicate quantized rows.")
        prior = set(self._explore_uids).union(*self._confirm_by_round.values()) if self._confirm_by_round else set(self._explore_uids)
        overlap = uid_set & prior
        if overlap:
            raise IsolationViolationError(f"Confirm round {round_r} overlaps {len(overlap)} prior row_uid(s).")
        self._confirm_by_round[round_key] = sorted(uid_set)
        self._persist()


def preslice_static_holdout(
    n_samples: int, vault_path: Path, seed: int = 0
) -> dict[str, list[int]]:
    """Deterministically partition 0..n-1 into disjoint 60/20/10/10 vault slices."""
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 10:
        raise ContractError("Static holdout requires integer n_samples >= 10 for 60/20/10/10 split.")
    n_r0 = max(1, (n_samples * 20) // 100)
    n_r1 = max(1, (n_samples * 10) // 100)
    n_r2 = max(1, (n_samples * 10) // 100)
    n_exp = n_samples - n_r0 - n_r1 - n_r2
    perm = [int(i) for i in np.random.default_rng(seed).permutation(n_samples).tolist()]
    slices = {
        "explore": sorted(perm[:n_exp]),
        "confirm_r0": sorted(perm[n_exp : n_exp + n_r0]),
        "confirm_r1": sorted(perm[n_exp + n_r0 : n_exp + n_r0 + n_r1]),
        "confirm_r2": sorted(perm[n_exp + n_r0 + n_r1 :]),
    }
    doc = {"schema_version": STATIC_VAULT_SCHEMA, "n_samples": n_samples, "seed": int(seed), "slices": slices, "consumed_rounds": []}
    _write_exclusive_json(Path(vault_path), doc, f"Static vault already exists: {vault_path}")
    return slices


def unseal_static_confirm_slice(vault_path: Path, round_r: int) -> list[int]:
    """Atomically unseal one pre-sliced confirm partition strictly once."""
    if isinstance(round_r, bool) or not isinstance(round_r, int) or round_r not in (0, 1, 2):
        raise ContractError(f"Static holdout round_r must be 0, 1, or 2; got {round_r!r}")
    path = Path(vault_path)
    if not path.is_file():
        raise ContractError(f"Static vault file missing: {path}")
    marker = path.parent / f"{path.stem}.confirm_r{round_r}.unsealed"
    _write_exclusive_json(marker, {"round_r": round_r}, f"Static confirm slice round {round_r} already unsealed.")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema_version") != STATIC_VAULT_SCHEMA:
        raise ContractError(f"Unexpected static vault schema: {doc.get('schema_version')!r}")
    consumed = list(doc.get("consumed_rounds", ()))
    if round_r in consumed:
        raise IsolationViolationError(f"Static confirm slice round {round_r} already consumed.")
    consumed.append(round_r)
    doc["consumed_rounds"] = sorted(consumed)
    atomic_write_json(path, doc)
    return [int(i) for i in doc["slices"][f"confirm_r{round_r}"]]


def _coerce_2d_numeric(arr: np.ndarray, label: str) -> np.ndarray:
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[:, None]
    if mat.ndim != 2 or mat.shape[0] < 1 or mat.shape[1] < 1:
        raise ContractError(f"{label} must be a non-empty 1D or 2D numeric array.")
    if not np.all(np.isfinite(mat)):
        raise ContractError(f"{label} must contain only finite values.")
    return mat


def _ks_1d(first: np.ndarray, second: np.ndarray) -> float:
    a_sorted = np.sort(first)
    b_sorted = np.sort(second)
    grid = np.concatenate((a_sorted, b_sorted))
    cdf_a = np.searchsorted(a_sorted, grid, side="right") / float(a_sorted.size)
    cdf_b = np.searchsorted(b_sorted, grid, side="right") / float(b_sorted.size)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def compute_ks_shift_2sample(x_explore: np.ndarray, x_confirm: np.ndarray) -> float:
    """Compute pure-NumPy max 2-sample KS statistic across all feature columns."""
    exp = _coerce_2d_numeric(x_explore, "x_explore")
    conf = _coerce_2d_numeric(x_confirm, "x_confirm")
    if exp.shape[1] != conf.shape[1]:
        raise ContractError(f"Feature column mismatch: {exp.shape[1]} != {conf.shape[1]}")
    return max(_ks_1d(exp[:, col], conf[:, col]) for col in range(exp.shape[1]))


def verify_confirm_shift(
    x_explore: np.ndarray,
    x_confirm: np.ndarray,
    bounds: tuple[float, float] = (0.10, 0.95),
) -> float:
    """Reject clone splits (D_KS < low) and degenerate collapse (D_KS > high)."""
    low, high = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(low) and math.isfinite(high)) or not (0.0 <= low < high <= 1.0):
        raise ContractError(f"Invalid KS shift bounds: {bounds!r}")
    d_ks = compute_ks_shift_2sample(x_explore, x_confirm)
    if d_ks < low:
        raise IsolationViolationError(f"Confirm split D_KS={d_ks:.4f} < {low:.4f}: possible explore clone.")
    if d_ks > high:
        raise IsolationViolationError(f"Confirm split D_KS={d_ks:.4f} > {high:.4f}: degenerate or collapsed shift.")
    return d_ks


def _run_bundle_step(bundle_source: str, spec: _SubprocessSpec) -> Any:
    spec.step_dir.mkdir(parents=True, exist_ok=True)
    (spec.step_dir / "bundle_module.py").write_text(bundle_source, encoding="utf-8")
    input_path = spec.step_dir / "_bundle_input.json"
    input_path.write_text(json.dumps(_to_json_native(spec.payload), sort_keys=True), encoding="utf-8")
    out = run_isolated_python_harness(
        spec.step_dir, spec.operation_id, _BUNDLE_RUNNER_SCRIPT, executor=spec.executor
    )
    if "output" not in out:
        raise ContractError(f"Bundle step {spec.operation_id} returned no output field.")
    return out["output"]


def _optional_design_queries(raw: Mapping[str, Any]) -> list[Any] | None:
    raw_dq = raw.get("design_queries")
    return list(raw_dq) if isinstance(raw_dq, Sequence) and not isinstance(raw_dq, (str, bytes)) else None


def _parse_split_payload(raw: Any, min_samples: int) -> _SplitData:
    if not isinstance(raw, Mapping) or any(k not in raw for k in ("X", "y", "sample_ids")):
        raise ContractError("generate_split must return a dict with X, y, sample_ids.")
    x_raw = list(raw["X"])
    x_2d = _coerce_2d_numeric(np.asarray(x_raw, dtype=np.float64), "X")
    y_arr = np.asarray(raw["y"], dtype=np.float64)
    sample_ids = [str(item) for item in raw["sample_ids"]]
    if y_arr.shape[0] != x_2d.shape[0] or len(sample_ids) != x_2d.shape[0] or x_2d.shape[0] < min_samples:
        raise ContractError("generate_split returned misaligned or undersized X, y, sample_ids.")
    if not np.all(np.isfinite(y_arr)):
        raise ContractError("generate_split target y must be finite.")
    return _SplitData(x_2d, x_raw, y_arr, sample_ids, _optional_design_queries(raw))


def _slice_split_for_indices(split: _SplitData, indices: np.ndarray, include_y: bool) -> dict[str, Any]:
    idx = [int(i) for i in indices.tolist()]
    out: dict[str, Any] = {
        "X": [split.x_raw[i] for i in idx],
        "sample_ids": [split.sample_ids[i] for i in idx],
    }
    if include_y:
        out["y"] = [split.y_arr[i].tolist() for i in idx]
    if split.design_queries is not None and len(split.design_queries) == len(split.x_raw):
        out["design_queries"] = [split.design_queries[i] for i in idx]
    return out


def _assert_no_target_keys(x_only: Mapping[str, Any]) -> None:
    leaked = sorted(key for key in x_only if str(key).lower() in _FORBIDDEN_TARGET_KEYS)
    if leaked:
        raise IsolationViolationError(f"Target key leaked into x_only payload: {leaked}")


def _validate_predictions(raw_preds: Any, n_expected: int) -> dict[str, np.ndarray]:
    if not isinstance(raw_preds, Mapping):
        raise ContractError("predict_models must return a dict mapping model IDs to predictions.")
    parsed: dict[str, np.ndarray] = {}
    for mid in REQUIRED_MODEL_IDS:
        if mid not in raw_preds:
            raise ContractError(f"predict_models output missing model {mid!r}.")
        arr = np.asarray(raw_preds[mid], dtype=np.float64)
        if arr.shape[0] != n_expected or not np.all(np.isfinite(arr)):
            raise ContractError(f"predict_models[{mid!r}] misaligned or non-finite.")
        parsed[mid] = arr
    return parsed


def _compute_ce_losses(y_true: np.ndarray, y_pred: np.ndarray, loss_kind: str) -> np.ndarray:
    if y_pred.ndim == 1 and y_true.shape == y_pred.shape:
        probs = np.clip(y_pred, 1e-12, 1.0 - 1e-12)
        return -(y_true * np.log(probs) + (1.0 - y_true) * np.log(1.0 - probs))
    if y_pred.ndim == 2 and y_true.ndim == 1 and y_true.size == y_pred.shape[0]:
        idx = y_true.astype(np.int64)
        if np.any(idx < 0) or np.any(idx >= y_pred.shape[1]):
            raise ContractError("Class label index out of bounds for cross_entropy/nll.")
        return -np.log(np.clip(y_pred[np.arange(idx.size), idx], 1e-12, 1.0))
    raise ContractError(f"Unsupported shapes for {loss_kind}: {y_true.shape} vs {y_pred.shape}")


def _compute_losses(y_true: np.ndarray, y_pred: np.ndarray, loss_kind: str) -> np.ndarray:
    if loss_kind not in _ALLOWED_LOSS_KINDS:
        raise ContractError(f"Unsupported loss_kind: {loss_kind!r}")
    if loss_kind == "mse":
        if y_true.shape != y_pred.shape or y_true.ndim not in (1, 2):
            raise ContractError(f"MSE shape mismatch: {y_true.shape} vs {y_pred.shape}")
        sq = (y_true - y_pred) ** 2
        return sq if sq.ndim == 1 else np.mean(sq, axis=1)
    return _compute_ce_losses(y_true, y_pred, loss_kind)


def _count_scalar_params(value: Any) -> int:
    if isinstance(value, bool) or isinstance(value, np.bool_):
        return 0
    if isinstance(value, (int, float, np.integer, np.floating)):
        return 1 if math.isfinite(float(value)) else 0
    if isinstance(value, Mapping):
        return sum(_count_scalar_params(v) for k, v in value.items() if str(k).lower() not in _NON_PARAM_KEYS)
    if isinstance(value, (list, tuple)):
        return sum(_count_scalar_params(item) for item in value)
    return 0


def _node_model_snippets(node: ast.AST, model_id: str, others: tuple[str, ...]) -> list[str]:
    if isinstance(node, ast.Dict):
        return [
            ast.unparse(val)
            for key, val in zip(node.keys, node.values, strict=True)
            if isinstance(key, ast.Constant) and key.value == model_id
        ]
    if isinstance(node, ast.FunctionDef):
        name = node.name.lower()
        if model_id.lower() in name and not any(other in name for other in others):
            return [ast.unparse(node)]
    return []


def _collect_model_ast_snippets(tree: ast.AST, model_id: str) -> list[str]:
    others = tuple(m.lower() for m in REQUIRED_MODEL_IDS if m != model_id)
    snippets: list[str] = []
    for node in ast.walk(tree):
        snippets.extend(_node_model_snippets(node, model_id, others))
    return snippets


def _compute_delta_eff_params(
    bundle_source: str, base_state: Any, cand_state: Any, pair: tuple[str, str]
) -> float:
    state_delta = max(0.0, float(_count_scalar_params(cand_state) - _count_scalar_params(base_state)))
    tree = ast.parse(bundle_source)
    base_src = "\n".join(_collect_model_ast_snippets(tree, pair[0]))
    cand_src = "\n".join(_collect_model_ast_snippets(tree, pair[1]))
    if not cand_src:
        return state_delta
    ast_delta = estimate_effective_param_delta({"m.py": base_src}, {"m.py": cand_src})
    return state_delta + max(0.0, ast_delta)


def _run_loro_fold(
    req: BundleExploreRequest, split: _SplitData, slabs: np.ndarray, slab_id: int
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    train_idx = np.nonzero(slabs != slab_id)[0]
    val_idx = np.nonzero(slabs == slab_id)[0]
    train_data = _slice_split_for_indices(split, train_idx, include_y=True)
    fit_spec = _SubprocessSpec(req.work_dir / f"_fold_{slab_id}_fit", f"bundle-fit-{slab_id}", {"mode": "fit_models", "train_data": train_data}, req.executor)
    fold_state = _run_bundle_step(req.bundle_source, fit_spec)
    if not isinstance(fold_state, Mapping):
        raise ContractError(f"fit_models must return a JSON object on slab {slab_id}.")
    x_only = _slice_split_for_indices(split, val_idx, include_y=False)
    _assert_no_target_keys(x_only)
    pred_spec = _SubprocessSpec(req.work_dir / f"_fold_{slab_id}_pred", f"bundle-pred-{slab_id}", {"mode": "predict_models", "fitted_state": dict(fold_state), "x_only": x_only}, req.executor)
    preds = _validate_predictions(_run_bundle_step(req.bundle_source, pred_spec), int(val_idx.size))
    return val_idx, preds


def _compute_coverage_matrix(losses: Mapping[str, np.ndarray], slabs: np.ndarray) -> tuple[tuple[float, ...], ...]:
    rows: list[tuple[float, ...]] = []
    for slab_id in range(_LORO_SLABS):
        mask = slabs == slab_id
        rows.append(tuple(float(np.mean(losses[mid][mask])) for mid in REQUIRED_MODEL_IDS))
    return tuple(rows)


def _assemble_explore_stats(
    req: BundleExploreRequest, losses: dict[str, np.ndarray], fitted_state: dict[str, Any], slabs: np.ndarray
) -> _ExploreStats:
    delta_m2_m1 = _compute_delta_eff_params(req.bundle_source, fitted_state.get("M1"), fitted_state.get("M2"), ("M1", "M2"))
    delta_m1_m0 = _compute_delta_eff_params(req.bundle_source, fitted_state.get("M0"), fitted_state.get("M1"), ("M0", "M1"))
    mdl_m2_vs_m1 = compute_scale_invariant_mdl(losses["M1"], losses["M2"], delta_m2_m1, loss_kind=req.loss_kind)
    mdl_m1_vs_m0 = compute_scale_invariant_mdl(losses["M0"], losses["M1"], delta_m1_m0, loss_kind=req.loss_kind)
    coverage = _compute_coverage_matrix(losses, slabs)
    return _ExploreStats(losses, fitted_state, mdl_m2_vs_m1, mdl_m1_vs_m0, delta_m2_m1, coverage)


def _persist_explore_artifact(work_dir: Path, bundle_sha: str, row_uids: tuple[str, ...], stats: _ExploreStats) -> str:
    artifact_path = work_dir / "explore_artifact.json"
    doc = {
        "bundle_sha256": bundle_sha,
        "n_samples": len(row_uids),
        "explore_row_uids": list(row_uids),
        "delta_eff_params": stats.delta_eff_params,
        "mdl_m2_vs_m1_passed": stats.mdl_m2_vs_m1.passed,
        "mdl_m2_vs_m1_delta_nll": stats.mdl_m2_vs_m1.delta_nll,
        "mdl_m1_vs_m0_passed": stats.mdl_m1_vs_m0.passed,
        "coverage_matrix": [list(row) for row in stats.coverage_matrix],
    }
    atomic_write_json(artifact_path, doc)
    return hashlib.sha256(artifact_path.read_bytes()).hexdigest()


def _run_all_loro_folds(req: BundleExploreRequest, split: _SplitData, slabs: np.ndarray) -> dict[str, np.ndarray]:
    losses = {mid: np.empty(split.x_2d.shape[0], dtype=np.float64) for mid in REQUIRED_MODEL_IDS}
    for slab_id in range(_LORO_SLABS):
        val_idx, preds = _run_loro_fold(req, split, slabs, slab_id)
        for mid in REQUIRED_MODEL_IDS:
            losses[mid][val_idx] = _compute_losses(split.y_arr[val_idx], preds[mid], req.loss_kind)
    return losses


def run_bundle_explore(req: BundleExploreRequest) -> BundleExploreResult:
    """Execute isolated S5-S8 explore, 5-slab LORO CV, and scale-invariant MDL."""
    bundle_sha = _require_clean_bundle(req.bundle_source, req.pre_method, req.filename)
    req.work_dir.mkdir(parents=True, exist_ok=True)
    split_spec = _SubprocessSpec(req.work_dir / "_split", "bundle-explore-split", {"mode": "generate_split", "split_tag": "explore", "seed": int(req.explore_seed), "regime_spec": dict(req.regime_spec)}, req.executor)
    split = _parse_split_payload(_run_bundle_step(req.bundle_source, split_spec), _LORO_SLABS)
    row_uids = compute_row_uids(split.x_2d)
    CumulativeConfirmRegistry(req.registry_path).register_explore(row_uids)
    slabs = build_loro_splits(split.x_2d, n_slabs=_LORO_SLABS)
    losses = _run_all_loro_folds(req, split, slabs)
    full_data = _slice_split_for_indices(split, np.arange(split.x_2d.shape[0]), include_y=True)
    fitted_state = _run_bundle_step(req.bundle_source, _SubprocessSpec(req.work_dir / "_full_fit", "bundle-full-fit", {"mode": "fit_models", "train_data": full_data}, req.executor))
    if not isinstance(fitted_state, Mapping):
        raise ContractError("fit_models must return a JSON object on full explore split.")
    stats = _assemble_explore_stats(req, losses, dict(fitted_state), slabs)
    art_sha = _persist_explore_artifact(req.work_dir, bundle_sha, row_uids, stats)
    return BundleExploreResult(True, split.x_2d.shape[0], tuple(float(v) for v in losses["M0"]), tuple(float(v) for v in losses["M1"]), tuple(float(v) for v in losses["M2"]), split.x_2d, row_uids, stats.fitted_state, stats.mdl_m2_vs_m1, stats.mdl_m1_vs_m0, stats.delta_eff_params, stats.coverage_matrix, art_sha, None)


def _derive_confirm_seed(secret: bytes, round_r: int) -> int:
    if not isinstance(secret, bytes) or not secret:
        raise ContractError("controller_secret must be non-empty bytes.")
    digest = hmac.new(secret, f"S9:{round_r}".encode("utf-8"), "sha256").digest()
    return int.from_bytes(digest[:4], "big")


def _resolve_direction_sign(direction: str) -> int:
    cleaned = str(direction).strip().lower()
    if cleaned in _LOWER_DIRECTIONS:
        return 1
    if cleaned in _HIGHER_DIRECTIONS:
        return -1
    raise ContractError(f"Unsupported inequality_direction: {direction!r}")


def _write_wave_commitment(
    spec: ConfirmClaimSpec, bundle_sha: str, x_confirm: np.ndarray, confirm_seed: int
) -> str:
    body = {
        "schema_version": WAVE_COMMITMENT_SCHEMA, "claim_id": spec.claim_id, "round_r": spec.round_r,
        "metric_fn_sha256": spec.metric_fn_sha256, "inequality_direction": spec.inequality_direction,
        "null_margin_tau0": float(spec.null_margin_tau0), "bundle_sha256": bundle_sha,
        "x_confirm_sha256": canonical_json_sha256(_to_json_native(x_confirm)),
        "n_confirm": int(x_confirm.shape[0]), "confirm_seed_sha256": _sha256_text(str(confirm_seed)),
    }
    commit_sha = canonical_json_sha256(body)
    target = Path(spec.commit_dir) / f"round_{spec.round_r}" / "wave_commitment.json"
    _write_exclusive_json(target, {**body, "commitment_sha256": commit_sha}, f"Commitment already exists for round {spec.round_r}.")
    return commit_sha


def _validate_confirm_spec(spec: ConfirmClaimSpec) -> int:
    if isinstance(spec.round_r, bool) or not isinstance(spec.round_r, int) or spec.round_r < 0:
        raise ContractError(f"round_r must be a non-negative integer, got {spec.round_r!r}")
    if not (0.0 < spec.alpha_r < 0.5):
        raise ContractError(f"alpha_r must be in (0, 0.5), got {spec.alpha_r!r}")
    if not math.isfinite(spec.null_margin_tau0):
        raise ContractError("null_margin_tau0 must be finite.")
    return _resolve_direction_sign(spec.inequality_direction)


def _evaluate_confirm_direction(
    losses: Mapping[str, np.ndarray], spec: ConfirmClaimSpec, direction_sign: int, confirm_seed: int
) -> tuple[bool, float, float, tuple[str, ...]]:
    inc = losses["M1"] if direction_sign == 1 else losses["M2"]
    cand = losses["M2"] if direction_sign == 1 else losses["M1"]
    sig_req = SignificanceRequest(
        incumbent_losses=inc, candidate_losses=cand, min_effect=float(spec.null_margin_tau0),
        alpha_total=float(spec.alpha_r) * 2.0, attempt_k=1, max_attempts=1, seed=confirm_seed,
    )
    sig = evaluate_significance(sig_req)
    reasons = (["SIGN_REVERSAL"] if sig.mean_improvement <= 0.0 else []) + list(sig.reason_codes)
    return sig.passed and sig.mean_improvement > 0.0, sig.mean_improvement, sig.p_value, tuple(dict.fromkeys(reasons))


def _persist_confirm_artifact(
    work_dir: Path, spec: ConfirmClaimSpec, commit_sha: str, summary: Mapping[str, Any]
) -> str:
    artifact_path = work_dir / "confirm_artifact.json"
    doc = {"claim_id": spec.claim_id, "round_r": spec.round_r, "commitment_sha256": commit_sha, **summary}
    atomic_write_json(artifact_path, doc)
    return hashlib.sha256(artifact_path.read_bytes()).hexdigest()


def _prepare_confirm_split(req: BundleConfirmRequest, confirm_seed: int, bundle_sha: str) -> tuple[_SplitData, float, str]:
    spec = req.confirm_spec
    split_dir = req.work_dir / "_confirm_split"
    split_step = _SubprocessSpec(split_dir, f"bundle-confirm-split-{spec.round_r}", {"mode": "generate_split", "split_tag": "confirm", "seed": confirm_seed, "regime_spec": dict(spec.shifted_regime)}, req.executor)
    split = _parse_split_payload(_run_bundle_step(req.bundle_source, split_step), 1)
    (split_dir / "_cbe_harness_result.json").unlink(missing_ok=True)
    ks_shift = verify_confirm_shift(req.explore_result.x_explore, split.x_2d, spec.shift_bounds)
    CumulativeConfirmRegistry(req.registry_path).verify_and_register_confirm(spec.round_r, compute_row_uids(split.x_2d))
    commit_sha = _write_wave_commitment(spec, bundle_sha, split.x_2d, confirm_seed)
    return split, ks_shift, commit_sha


def run_bundle_confirm_y_new(req: BundleConfirmRequest) -> BundleConfirmResult:
    """Execute target-stripped S9 blind Y_new confirmation with O_CREAT|O_EXCL lock."""
    spec = req.confirm_spec
    direction_sign = _validate_confirm_spec(spec)
    bundle_sha = _require_clean_bundle(req.bundle_source, req.pre_method, req.filename)
    confirm_seed = _derive_confirm_seed(req.controller_secret, spec.round_r)
    req.work_dir.mkdir(parents=True, exist_ok=True)
    commit_path = Path(spec.commit_dir) / f"round_{spec.round_r}" / "wave_commitment.json"
    if commit_path.exists():
        raise IsolationViolationError(f"Commitment already exists for round {spec.round_r}.")
    split, ks_shift, commit_sha = _prepare_confirm_split(req, confirm_seed, bundle_sha)
    x_only = _slice_split_for_indices(split, np.arange(split.x_2d.shape[0]), include_y=False)
    _assert_no_target_keys(x_only)
    pred_step = _SubprocessSpec(req.work_dir / "_confirm_pred", f"bundle-confirm-pred-{spec.round_r}", {"mode": "predict_models", "fitted_state": dict(req.fitted_state), "x_only": x_only}, req.executor)
    preds = _validate_predictions(_run_bundle_step(req.bundle_source, pred_step), int(split.x_2d.shape[0]))
    losses = {mid: _compute_losses(split.y_arr, preds[mid], req.loss_kind) for mid in REQUIRED_MODEL_IDS}
    passed, effect, p_val, reasons = _evaluate_confirm_direction(losses, spec, direction_sign, confirm_seed)
    art_sha = _persist_confirm_artifact(req.work_dir, spec, commit_sha, {"passed": passed, "directional_effect": effect, "p_value": p_val, "ks_shift": ks_shift, "n_confirm": int(split.x_2d.shape[0]), "reason_codes": list(reasons)})
    return BundleConfirmResult(passed, spec.claim_id, spec.round_r, effect, p_val, spec.alpha_r, ks_shift, int(split.x_2d.shape[0]), commit_sha, art_sha, reasons)
