"""Domain-general blind POSIX workspace environment, staging, broker, and publication."""

from __future__ import annotations

import ast
import gzip
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from cbe.contracts import (
    ContractError,
    IsolationViolationError,
    ReconcileRequiredError,
)
from cbe.enums import ExecutionPurpose
from cbe.runtime.executors import (
    JobSpec,
    PosixSubprocessBase,
    PosixWorkspaceExecutor,
    WorkspaceRunResult,
    _ALLOWED_BRIDGE_ENV_KEYS,
    _assert_no_host_state_access,
    _assert_outside_dir,
)
from cbe.runtime.falsification_gate import EvidenceScope
from cbe.state.store import atomic_write_json

_MAX_SRC_FILE_BYTES = 65_536
_MAX_SRC_TREE_BYTES = 262_144
_ALLOWED_ROUTES_ENGINES = frozenset({"auto", "falsify"})
_ALLOWED_WAVES = frozenset({"wave1", "wave2", "wave3"})
_REPLAY_DIFF_EPS = 1e-12
_IGNORED_SMALL_INTS = frozenset({-1, 0, 1, 2})
_CONFIRM_TARGET_KEYS = ("y", "eval_y", "target", "labels")
_CONFIRM_META_KEYS = frozenset(
    {"ok", "cost", "elapsed_seconds", "budget_spent", "remaining_budget", "replicate", "mock", "status", "error"}
)
_MIN_UNSPLIT_HOLDOUT_SAMPLES = 25

_STAGED_RUNNER_SCRIPT = r"""
import importlib.util, inspect, json, random, sys
from pathlib import Path
import numpy as np

_TARGET_KEYS = ("y", "target", "labels")

def _to_json(val):
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, (np.floating, np.integer, np.bool_)):
        return val.item()
    if isinstance(val, dict):
        return {str(k): _to_json(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_json(v) for v in val]
    return val

def _load_method(src_dir: Path):
    method_path = src_dir / "method.py"
    if not method_path.is_file():
        raise FileNotFoundError(f"Missing src/method.py in {src_dir}")
    sys.path.insert(0, str(src_dir))
    spec = importlib.util.spec_from_file_location("method", str(method_path))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod

def _attach_grouped_records(mapping: dict, source_text: str):
    if not source_text:
        return
    groups = {}
    for key, arr in list(mapping.items()):
        if not isinstance(arr, np.ndarray) or arr.ndim < 1 or "_" not in key:
            continue
        parts = key.split("_")
        for cut in range(1, len(parts)):
            base = "_".join(parts[:cut])
            sub = "_".join(parts[cut:])
            if base in mapping:
                continue
            if f'"{base}"' in source_text or f"'{base}'" in source_text:
                groups.setdefault(base, []).append((sub, arr))
    for base, items in groups.items():
        if len(items) < 2:
            continue
        lead = items[0][1].shape[0]
        if lead <= 0 or any(arr.shape[0] != lead for _, arr in items):
            continue
        mapping[base] = [{sub: arr[i] for sub, arr in items} for i in range(lead)]

def _unwrap_scalar(arr):
    if isinstance(arr, np.ndarray) and arr.ndim == 0:
        return arr.item()
    return arr

def _split_bundle(bundle: dict, source_text: str = ""):
    has_prefixed = any(k.startswith("train_") or k.startswith("eval_") for k in bundle)
    if has_prefixed:
        train_raw = {k[len("train_"):]: _unwrap_scalar(v) for k, v in bundle.items() if k.startswith("train_")}
        eval_raw = {k[len("eval_"):]: _unwrap_scalar(v) for k, v in bundle.items() if k.startswith("eval_")}
        _attach_grouped_records(train_raw, source_text)
        _attach_grouped_records(eval_raw, source_text)
    else:
        train_raw = dict(bundle)
        eval_raw = dict(bundle)
    eval_target = None
    for tkey in _TARGET_KEYS:
        if tkey in eval_raw:
            eval_target = eval_raw[tkey]
            break
    eval_inputs = {k: v for k, v in eval_raw.items() if k not in _TARGET_KEYS}
    return train_raw, eval_inputs, eval_target

def _find_perturb_target_key(train_bundle: dict):
    for tkey in _TARGET_KEYS:
        if tkey in train_bundle and isinstance(train_bundle[tkey], np.ndarray):
            arr = train_bundle[tkey]
            if arr.size > 0 and (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
                return tkey
    for key in sorted(train_bundle):
        arr = train_bundle[key]
        if not isinstance(arr, np.ndarray) or arr.size == 0:
            continue
        if (key.startswith("y_") or key.endswith("_y")) and (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
            return key
    return None

def _bootstrap_integer_targets(train_bundle: dict, tkey: str, arr: np.ndarray, rng):
    if arr.ndim < 1 or arr.shape[0] < 2:
        return
    n = int(arr.shape[0])
    uniq, orig_counts = np.unique(arr, return_counts=True)
    if uniq.size < 2:
        return
    idx = rng.integers(0, n, size=n)
    for _ in range(16):
        cand = arr[idx]
        if n >= uniq.size and np.unique(cand).size < uniq.size:
            idx = rng.integers(0, n, size=n)
            continue
        _, c_counts = np.unique(cand, return_counts=True)
        if c_counts.shape != orig_counts.shape or not np.array_equal(c_counts, orig_counts):
            break
        idx = rng.integers(0, n, size=n)
    for key, val in list(train_bundle.items()):
        if isinstance(val, np.ndarray) and val.ndim >= 1 and val.shape[0] == n:
            resampled = val[idx]
            train_bundle[key] = resampled.astype(np.int64, copy=False) if key == tkey else resampled

def _perturb_float_targets(train_bundle: dict, tkey: str, arr: np.ndarray, delta: float, rng):
    vals = arr.astype(np.float64, copy=True)
    finite = np.isfinite(vals)
    if not np.any(finite):
        return
    fvals = vals[finite]
    iqr = float(np.percentile(fvals, 75) - np.percentile(fvals, 25))
    std = float(np.std(fvals))
    scale = max(iqr, std, 1e-6)
    lo, hi = float(np.min(fvals)), float(np.max(fvals))
    perturbed = vals + float(delta) * scale * rng.standard_normal(size=vals.shape)
    if hi > lo:
        perturbed = np.clip(perturbed, lo, hi)
    vals[finite] = perturbed[finite]
    train_bundle[tkey] = vals

def _perturb_train_targets(train_bundle: dict, delta: float, seed: int):
    if delta <= 0.0:
        return
    tkey = _find_perturb_target_key(train_bundle)
    if tkey is None:
        return
    arr = train_bundle[tkey]
    rng = np.random.default_rng(seed + 1337)
    if np.issubdtype(arr.dtype, np.integer):
        _bootstrap_integer_targets(train_bundle, tkey, arr, rng)
    elif np.issubdtype(arr.dtype, np.floating):
        _perturb_float_targets(train_bundle, tkey, arr, delta, rng)

class _ReplayOracle:
    def __init__(self, entries, *, mock: bool, exhausted: bool):
        self._entries = list(entries)
        self._cursor = 0
        self._history = []
        self.mock = bool(mock)
        self._exhausted = bool(exhausted)

    def remaining_budget(self) -> float:
        if self._exhausted:
            return 0.0
        return float(max(0, len(self._entries) - self._cursor))

    def summary(self) -> dict:
        return {
            "budget_total": 0.0 if self._exhausted else float(len(self._entries)),
            "budget_spent": float(self._cursor),
            "remaining_budget": self.remaining_budget(),
            "query_count": len(self._history),
        }

    def history(self) -> list:
        return list(self._history)

    def query(self, design, replicate: int = 0):
        if self._exhausted or self._cursor >= len(self._entries):
            raise RuntimeError("budget_exhausted")
        row = self._entries[self._cursor]
        self._cursor += 1
        out = dict(row)
        out.setdefault("design", dict(design) if isinstance(design, dict) else design)
        out.setdefault("replicate", replicate)
        self._history.append(out)
        return out

def _call_fit(mod, train_bundle, eval_inputs, seed, oracle):
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    fn = mod.fit_and_evaluate
    sig = inspect.signature(fn)
    if "oracle" in sig.parameters:
        return fn(train_bundle, eval_inputs, seed, oracle=oracle)
    return fn(train_bundle, eval_inputs, seed)

def _extract_primary_pred(pred_out):
    if not isinstance(pred_out, dict):
        return None
    if "predictions" in pred_out:
        return pred_out["predictions"]
    if "y_pred" in pred_out:
        return pred_out["y_pred"]
    return None

def _infer_obs_batch(eval_inputs: dict, train_bundle: dict):
    for key in ("obs_batch", "X"):
        val = eval_inputs.get(key)
        if isinstance(val, np.ndarray) and val.ndim >= 2 and val.shape[0] >= 1 and np.issubdtype(val.dtype, np.number):
            return val[:4]
    for src in (eval_inputs, train_bundle):
        candidates = [
            (k, v) for k, v in src.items()
            if isinstance(v, np.ndarray) and v.ndim >= 2 and v.shape[0] >= 1 and np.issubdtype(v.dtype, np.floating)
        ]
        if not candidates:
            continue
        obs_pref = [(k, v) for k, v in candidates if "obs" in k.lower()]
        _, chosen = (obs_pref or candidates)[0]
        if chosen.ndim == 3:
            return chosen[0, :4, :]
        return chosen[:4, :]
    return np.zeros((2, 1), dtype=np.float64)

def _eval_control_batch(mod, pred_out, eval_inputs: dict, train_bundle: dict):
    policy_ready = bool(isinstance(pred_out, dict) and pred_out.get("policy_ready") is True)
    if not policy_ready:
        return False, None, "control_batch requires policy_ready=True"
    if not hasattr(mod, "act_batch"):
        return True, None, "control_batch missing act_batch"
    obs = _infer_obs_batch(eval_inputs, train_bundle)
    act = np.asarray(mod.act_batch(obs), dtype=np.float64)
    if act.ndim < 1 or act.shape[0] != obs.shape[0] or not np.all(np.isfinite(act)):
        return True, None, f"invalid act_batch output shape={act.shape} obs_shape={obs.shape}"
    return True, _to_json(act), None

def _eval_quantiles_list(mod, items, key_fn, payload_fn):
    out = {}
    if not hasattr(mod, "predict_regime"):
        return out
    for idx, item in enumerate(items):
        payload = payload_fn(item)
        if payload is None:
            continue
        try:
            qvals = mod.predict_regime(payload)
            out[key_fn(idx, item)] = [float(v) for v in qvals]
        except Exception:
            continue
    return out

def _run_padding_check(mod, train_bundle, eval_inputs, eval_target, pred_out, seed):
    base_raw = _extract_primary_pred(pred_out)
    if base_raw is None:
        return None
    try:
        base_arr = np.asarray(base_raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if base_arr.ndim < 1 or base_arr.shape[0] < 2 or not np.all(np.isfinite(base_arr)):
        return None
    batch_n = int(eval_target.shape[0]) if isinstance(eval_target, np.ndarray) and eval_target.ndim >= 1 else int(base_arr.shape[0])
    if batch_n < 2 or base_arr.shape[0] != batch_n:
        return None
    pad_keys = [k for k, v in eval_inputs.items() if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == batch_n]
    if not pad_keys:
        return None
    padded_eval = dict(eval_inputs)
    for k in pad_keys:
        padded_eval[k] = np.concatenate([eval_inputs[k], eval_inputs[k][:1]], axis=0)
    try:
        pad_out = _call_fit(mod, train_bundle, padded_eval, seed, None)
        pad_arr = np.asarray(_extract_primary_pred(pad_out), dtype=np.float64)
    except Exception:
        return False
    if pad_arr.ndim != base_arr.ndim or pad_arr.shape[0] != batch_n + 1 or pad_arr.shape[1:] != base_arr.shape[1:]:
        return False
    return bool(np.all(np.isfinite(pad_arr)) and np.allclose(pad_arr[:batch_n], base_arr, rtol=1e-4, atol=1e-5))

def main():
    stage_dir = Path(sys.argv[1])
    cfg = json.loads((stage_dir / "runner_cfg.json").read_text(encoding="utf-8"))
    task = json.loads((stage_dir / "task.json").read_text(encoding="utf-8")) if (stage_dir / "task.json").is_file() else {}
    method_src = (stage_dir / "src" / "method.py").read_text(encoding="utf-8") if (stage_dir / "src" / "method.py").is_file() else ""
    bundle = {}
    npz_path = stage_dir / "data" / "dev_bundle.npz"
    if npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as arc:
            bundle = {k: arc[k] for k in arc.files}
    train_bundle, eval_inputs, eval_target = _split_bundle(bundle, method_src)
    seed = int(cfg.get("seed", 0))
    noise_delta = float(cfg.get("target_noise_delta", 0.0))
    _perturb_train_targets(train_bundle, noise_delta, seed)
    oracle = None
    if cfg.get("use_oracle"):
        oracle = _ReplayOracle(
            cfg.get("replay_entries", []),
            mock=bool(cfg.get("mock", False)),
            exhausted=bool(cfg.get("exhausted", False)),
        )
    mod = _load_method(stage_dir / "src")
    pred_out = _call_fit(mod, train_bundle, eval_inputs, seed, oracle)
    quantiles = _eval_quantiles_list(mod, task.get("ood_query_examples", []), lambda i, _: f"q_{i}", lambda q: q)
    dec_items = [it for it in task.get("decision_items", []) if isinstance(it, dict) and "item_id" in it and "query_payload" in it]
    decision_quantiles = _eval_quantiles_list(mod, dec_items, lambda _, it: str(it["item_id"]), lambda it: it["query_payload"])
    eval_mode = task.get("evaluation_mode")
    policy_ready = None
    actions = None
    ctrl_err = None
    if eval_mode == "control_batch":
        policy_ready, actions, ctrl_err = _eval_control_batch(mod, pred_out, eval_inputs, train_bundle)
    padding_ok = None
    if eval_mode != "control_batch" and oracle is None and noise_delta == 0.0 and cfg.get("check_padding", True):
        padding_ok = _run_padding_check(mod, train_bundle, eval_inputs, eval_target, pred_out, seed)
    out = {
        "ok": ctrl_err is None,
        "error": ctrl_err,
        "predictions": _to_json(pred_out),
        "quantiles": quantiles,
        "decision_quantiles": decision_quantiles,
        "eval_targets": _to_json(eval_target),
        "control_actions": actions,
        "policy_ready": policy_ready,
        "padding_check_passed": padding_ok,
        "oracle_queries": len(oracle.history()) if oracle is not None else 0,
    }
    (stage_dir / "out.json").write_text(json.dumps(out), encoding="utf-8")

if __name__ == "__main__":
    main()
"""


@dataclass(frozen=True)
class ArraySummary:
    """Compact numeric summary of one array in data/dev_bundle.npz."""

    key: str
    shape: tuple[int, ...]
    dtype: str
    size: int
    finite_count: int
    nan_count: int
    inf_count: int
    min_val: float | None
    max_val: float | None
    q10: float | None
    q50: float | None
    q90: float | None


@dataclass(frozen=True)
class WorkspaceContext:
    """Allowlist-only snapshot of public workspace artifacts (no raw arrays)."""

    workspace_dir: Path
    program_md: str
    task_spec: dict[str, Any]
    budget_spec: dict[str, Any] | None
    literature: dict[str, str]
    src_files: dict[str, str]
    dev_bundle_summary: dict[str, ArraySummary]
    has_lab_cli: bool
    has_run_dev: bool
    existing_decisions: dict[str, float] | None


@dataclass(frozen=True)
class WorkspaceSnapshot:
    """Content-addressed snapshot metadata for src/*.py and optional decisions.json."""

    tree_sha256: str
    snapshot_dir: Path
    files: tuple[str, ...]
    has_decisions: bool


@dataclass(frozen=True)
class SourceAuditResult:
    """Result of static hygiene and AST-canonicalized gzip-delta source checks."""

    passed: bool
    tree_sha256: str
    total_bytes: int
    diff_bytes: int | None
    violations: tuple[str, ...]


@dataclass(frozen=True)
class StagedEvalResult:
    """Outcome of running candidate code in an external disposable staging dir."""

    ok: bool
    predictions: dict[str, Any] | None
    quantiles: dict[str, list[float]]
    control_actions: list[Any] | None
    elapsed_seconds: float
    error: str | None
    decision_quantiles: dict[str, list[float]] = field(default_factory=dict)
    eval_targets: list[Any] | None = None
    policy_ready: bool | None = None
    padding_check_passed: bool | None = None


@dataclass(frozen=True)
class ReplayOracleCheckRequest:
    """Inputs for causal oracle sensitivity, mock, and exhaustion checks."""

    replay_a: tuple[Mapping[str, Any], ...]
    replay_b: tuple[Mapping[str, Any], ...]
    seed: int = 0
    timeout_s: float = 60.0


@dataclass(frozen=True)
class ReplayOracleCheckResult:
    """Outcome of testing candidate causal dependence on oracle responses."""

    ok: bool
    oracle_sensitive: bool
    max_abs_diff: float
    mock_non_evidence: bool
    exhausted_fallback_ok: bool
    error: str | None


@dataclass(frozen=True)
class LabBrokerConfig:
    """Configuration for bounded, scope-tagged access to data/lab.py."""

    workspace_dir: Path
    run_dir: Path
    dev_budget: float
    wave_max_explore_frac: float = 0.75
    timeout_seconds: float = 60.0


@dataclass(frozen=True)
class LabQueryRequest:
    """Structured request for one budgeted lab.py experimental query."""

    design: Mapping[str, Any]
    wave: str
    scope: EvidenceScope
    replicate: int = 0


@dataclass(frozen=True)
class PublicationReceipt:
    """Durable receipt emitted across transactional publish_verified transitions."""

    schema_version: str
    status: str
    candidate_sha256: str
    fallback_sha256: str
    final_tree_sha256: str
    dirty_count: int
    promoted: bool
    strict_promotion_rejected: bool
    final: bool
    run_result_reason: str | None
    written_utc: str
    decisions_synced: bool = False


@dataclass(frozen=True)
class HoldoutVaultSpec:
    """Vault metadata for an unsplit dev_bundle.npz sealed before Solver runs."""

    vault_dir: Path
    original_bundle_sha256: str
    masked: bool
    n_total: int
    n_train: int
    n_holdout: int
    holdout_indices: tuple[int, ...]


@dataclass(frozen=True)
class Wave3ScoreRequest:
    """Inputs for task-agnostic Wave-3 CONFIRM numerical regression scoring."""

    workspace_dir: Path
    candidate_src: Mapping[str, str]
    champion_src: Mapping[str, str]
    staging_root: Path
    confirm_records: tuple[Mapping[str, Any], ...]
    holdout_median_loss: float | None = None
    timeout_s: float = 60.0
    seed: int = 0
    loss_tol: float = 1e-6


@dataclass(frozen=True)
class Wave3ScoreResult:
    """Outcome of Tier-A supervised or Tier-B schema-only Wave-3 CONFIRM scoring."""

    tier: str
    scored: bool
    passed: bool
    candidate_median_loss: float | None
    champion_median_loss: float | None
    reason_codes: tuple[str, ...]


def _assert_regular_in_workspace(path: Path, workspace_dir: Path, label: str) -> Path:
    if path.is_symlink():
        raise IsolationViolationError(f"{label} must not be a symlink: {path}")
    resolved_ws = _assert_no_host_state_access(workspace_dir, "workspace_dir")
    resolved_path = path.resolve()
    if not resolved_path.is_relative_to(resolved_ws):
        raise IsolationViolationError(f"{label} escapes workspace: {path}")
    if not resolved_path.is_file():
        raise ContractError(f"{label} is not a regular file: {path}")
    return resolved_path


def _read_json_object(path: Path, workspace_dir: Path, label: str) -> dict[str, Any]:
    safe_path = _assert_regular_in_workspace(path, workspace_dir, label)
    try:
        parsed = json.loads(safe_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"Malformed JSON in {label} ({safe_path}): {exc}") from exc
    if not isinstance(parsed, dict):
        raise ContractError(f"{label} must be a JSON object: {safe_path}")
    return parsed


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _validate_bridge_workspace_route(workspace_dir: Path | None) -> str:
    if workspace_dir is None:
        raise ContractError("workspace-falsify route requires a workspace_dir containing task.json.")
    task_path = workspace_dir / "task.json"
    if not task_path.exists() and not task_path.is_symlink():
        raise ContractError(f"Missing task.json in workspace: {workspace_dir}")
    _read_json_object(task_path, workspace_dir, "task.json")
    return "workspace-falsify"


def resolve_workspace_route(
    workspace_dir: Path | None,
    *,
    deliverable: str,
    workspace_profile: str,
    engine: str = "auto",
) -> str:
    """Resolve execution route: 'paper' or 'workspace-falsify'."""
    if deliverable != "workspace":
        return "paper"
    if engine not in _ALLOWED_ROUTES_ENGINES:
        raise ContractError(f"Unsupported workspace engine {engine!r}.")
    if workspace_profile != "workspace-falsify":
        raise ContractError(
            f"Unsupported workspace_profile {workspace_profile!r}; expected 'workspace-falsify'."
        )
    return _validate_bridge_workspace_route(workspace_dir)


def _summarize_array(key: str, arr: np.ndarray) -> ArraySummary:
    if not np.issubdtype(arr.dtype, np.number) and not np.issubdtype(arr.dtype, np.bool_):
        return ArraySummary(key, tuple(arr.shape), str(arr.dtype), int(arr.size), 0, 0, 0, None, None, None, None, None)
    flat = arr.astype(np.float64, copy=False).ravel()
    finite_mask = np.isfinite(flat)
    finite_vals = flat[finite_mask]
    nan_count = int(np.isnan(flat).sum())
    inf_count = int(np.isinf(flat).sum())
    if finite_vals.size == 0:
        return ArraySummary(key, tuple(arr.shape), str(arr.dtype), int(arr.size), 0, nan_count, inf_count, None, None, None, None, None)
    q10, q50, q90 = (float(v) for v in np.quantile(finite_vals, [0.1, 0.5, 0.9]))
    return ArraySummary(
        key=key,
        shape=tuple(arr.shape),
        dtype=str(arr.dtype),
        size=int(arr.size),
        finite_count=int(finite_vals.size),
        nan_count=nan_count,
        inf_count=inf_count,
        min_val=float(finite_vals.min()),
        max_val=float(finite_vals.max()),
        q10=q10,
        q50=q50,
        q90=q90,
    )


def _load_npz_summaries(npz_path: Path, workspace_dir: Path) -> dict[str, ArraySummary]:
    if not npz_path.exists() and not npz_path.is_symlink():
        return {}
    safe_npz = _assert_regular_in_workspace(npz_path, workspace_dir, "data/dev_bundle.npz")
    with np.load(safe_npz, allow_pickle=False) as archive:
        return {name: _summarize_array(name, archive[name]) for name in sorted(archive.files)}


def _read_allowlisted_dir_texts(
    subdir: Path,
    workspace_dir: Path,
    suffix: str,
) -> dict[str, str]:
    if not subdir.exists() and not subdir.is_symlink():
        return {}
    if subdir.is_symlink() or not subdir.is_dir():
        raise IsolationViolationError(f"Expected regular directory (no symlink): {subdir}")
    collected: dict[str, str] = {}
    for entry in sorted(subdir.iterdir(), key=lambda p: p.name):
        if entry.name.startswith("."):
            continue
        if entry.is_symlink():
            raise IsolationViolationError(f"Symlink rejected in {subdir.name}: {entry}")
        if entry.is_file() and entry.suffix == suffix:
            safe_file = _assert_regular_in_workspace(entry, workspace_dir, f"{subdir.name}/{entry.name}")
            collected[entry.name] = safe_file.read_text(encoding="utf-8")
    return collected


def _read_optional_decisions(workspace_dir: Path) -> dict[str, float] | None:
    dec_path = workspace_dir / "decisions.json"
    if not dec_path.exists() and not dec_path.is_symlink():
        return None
    raw_dec = _read_json_object(dec_path, workspace_dir, "decisions.json")
    return {str(k): float(v) for k, v in sorted(raw_dec.items()) if not isinstance(v, bool) and isinstance(v, (int, float))}


def inspect_workspace(workspace_dir: Path) -> WorkspaceContext:
    """Read allowlisted workspace inputs without recursive walking or raw array dumps."""
    resolved_ws = _assert_no_host_state_access(workspace_dir, "workspace_dir")
    if not resolved_ws.is_dir():
        raise ContractError(f"Workspace directory does not exist: {resolved_ws}")
    prog_path = resolved_ws / "program.md"
    program_md = (
        _assert_regular_in_workspace(prog_path, resolved_ws, "program.md").read_text(encoding="utf-8")
        if prog_path.exists() or prog_path.is_symlink()
        else ""
    )
    task_spec = _read_json_object(resolved_ws / "task.json", resolved_ws, "task.json")
    budget_path = resolved_ws / "budget.json"
    budget_spec = (
        _read_json_object(budget_path, resolved_ws, "budget.json")
        if budget_path.exists() or budget_path.is_symlink()
        else None
    )
    return WorkspaceContext(
        workspace_dir=resolved_ws,
        program_md=program_md,
        task_spec=task_spec,
        budget_spec=budget_spec,
        literature=_read_allowlisted_dir_texts(resolved_ws / "literature", resolved_ws, ".md"),
        src_files=_read_allowlisted_dir_texts(resolved_ws / "src", resolved_ws, ".py"),
        dev_bundle_summary=_load_npz_summaries(resolved_ws / "data" / "dev_bundle.npz", resolved_ws),
        has_lab_cli=(resolved_ws / "data" / "lab.py").is_file() and not (resolved_ws / "data" / "lab.py").is_symlink(),
        has_run_dev=(resolved_ws / "run_dev.sh").is_file() and not (resolved_ws / "run_dev.sh").is_symlink(),
        existing_decisions=_read_optional_decisions(resolved_ws),
    )


def _collect_src_py_bytes(src_dir: Path) -> dict[str, bytes]:
    if not src_dir.exists() and not src_dir.is_symlink():
        return {}
    if src_dir.is_symlink() or not src_dir.is_dir():
        raise IsolationViolationError(f"src directory must be a regular directory: {src_dir}")
    tracked: dict[str, bytes] = {}
    for entry in sorted(src_dir.iterdir(), key=lambda p: p.name):
        if entry.is_symlink():
            raise IsolationViolationError(f"Symlink rejected in src/: {entry}")
        if entry.is_file() and entry.suffix == ".py":
            tracked[f"src/{entry.name}"] = entry.read_bytes()
    return tracked


def _collect_tracked_files(workspace_dir: Path) -> dict[str, bytes]:
    resolved_ws = _assert_no_host_state_access(workspace_dir, "workspace_dir")
    tracked = _collect_src_py_bytes(resolved_ws / "src")
    dec_path = resolved_ws / "decisions.json"
    if dec_path.exists() or dec_path.is_symlink():
        tracked["decisions.json"] = _assert_regular_in_workspace(dec_path, resolved_ws, "decisions.json").read_bytes()
    return tracked


def _hash_tracked_map(tracked: Mapping[str, bytes]) -> str:
    hasher = hashlib.sha256()
    for rel_path in sorted(tracked):
        hasher.update(rel_path.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(_sha256_bytes(tracked[rel_path]).encode("ascii"))
        hasher.update(b"\0")
    return hasher.hexdigest()


def compute_workspace_tree_sha256(workspace_dir: Path) -> str:
    """Compute canonical SHA-256 over tracked src/*.py and optional decisions.json."""
    return _hash_tracked_map(_collect_tracked_files(workspace_dir))


def create_snapshot(workspace_dir: Path, snapshot_root: Path) -> WorkspaceSnapshot:
    """Persist content-addressed snapshot of src/*.py and decisions.json outside workspace."""
    resolved_ws = _assert_no_host_state_access(workspace_dir, "workspace_dir")
    safe_root = _assert_no_host_state_access(snapshot_root, "snapshot_root")
    _assert_outside_dir(safe_root, resolved_ws, "snapshot_root")
    tracked = _collect_tracked_files(resolved_ws)
    tree_sha = _hash_tracked_map(tracked)
    snap_dir = safe_root / tree_sha
    for rel_path, raw_bytes in sorted(tracked.items()):
        _atomic_write_bytes(snap_dir / rel_path, raw_bytes)
    files = tuple(sorted(tracked))
    has_decisions = "decisions.json" in tracked
    atomic_write_json(
        snap_dir / "manifest.json",
        {"tree_sha256": tree_sha, "files": list(files), "has_decisions": has_decisions},
    )
    return WorkspaceSnapshot(tree_sha256=tree_sha, snapshot_dir=snap_dir, files=files, has_decisions=has_decisions)


def _clear_src_extras(src_dir: Path, keep_names: frozenset[str]) -> None:
    if not src_dir.exists():
        return
    for entry in list(src_dir.iterdir()):
        if entry.name in keep_names:
            continue
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()


def _read_verified_snapshot_payloads(snapshot: WorkspaceSnapshot) -> dict[str, bytes]:
    payloads: dict[str, bytes] = {}
    for rel_path in snapshot.files:
        src_file = snapshot.snapshot_dir / rel_path
        if not src_file.is_file():
            raise ContractError(f"Snapshot missing tracked file: {src_file}")
        payloads[rel_path] = src_file.read_bytes()
    if _hash_tracked_map(payloads) != snapshot.tree_sha256:
        raise ContractError(f"Snapshot integrity check failed for {snapshot.tree_sha256}.")
    return payloads


def _remove_stale_decisions(resolved_ws: Path, has_decisions: bool) -> None:
    dec_path = resolved_ws / "decisions.json"
    if not has_decisions and (dec_path.exists() or dec_path.is_symlink()):
        dec_path.unlink()


def restore_snapshot(workspace_dir: Path, snapshot: WorkspaceSnapshot) -> str:
    """Atomically restore snapshot into workspace_dir and verify exact tree SHA-256."""
    resolved_ws = _assert_no_host_state_access(workspace_dir, "workspace_dir")
    payloads = _read_verified_snapshot_payloads(snapshot)
    keep_src = frozenset(Path(p).name for p in snapshot.files if p.startswith("src/"))
    _clear_src_extras(resolved_ws / "src", keep_src)
    for rel_path, raw_bytes in sorted(payloads.items()):
        _atomic_write_bytes(resolved_ws / rel_path, raw_bytes)
    _remove_stale_decisions(resolved_ws, snapshot.has_decisions)
    restored_sha = compute_workspace_tree_sha256(resolved_ws)
    if restored_sha != snapshot.tree_sha256:
        raise ContractError(f"Restored tree SHA mismatch: {restored_sha} != {snapshot.tree_sha256}.")
    return restored_sha


def _canonicalize_py_bundle(py_files: Mapping[str, str]) -> bytes:
    chunks: list[str] = []
    for name in sorted(py_files):
        parsed = ast.parse(py_files[name], filename=name)
        chunks.append(f"# {name}\n{ast.unparse(parsed)}\n")
    return "\n".join(chunks).encode("utf-8")


def _dual_gzip_delta(baseline_bytes: bytes, candidate_bytes: bytes) -> int:
    if baseline_bytes == candidate_bytes:
        return 0
    gz_b = len(gzip.compress(baseline_bytes, mtime=0))
    gz_c = len(gzip.compress(candidate_bytes, mtime=0))
    gz_bc = len(gzip.compress(baseline_bytes + b"\n" + candidate_bytes, mtime=0))
    gz_cb = len(gzip.compress(candidate_bytes + b"\n" + baseline_bytes, mtime=0))
    return max(gz_bc - gz_b, gz_cb - gz_c, 0)


def _record_literal(counts: Counter[tuple[str, float]], val: int | float) -> None:
    if isinstance(val, int) and val in _IGNORED_SMALL_INTS:
        return
    if not math.isfinite(float(val)):
        return
    counts[("int" if isinstance(val, int) else "float", float(val))] += 1


def _real_constant(node: ast.AST) -> int | float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    return None


def _count_tree_numeric_literals(tree: ast.AST, counts: Counter[tuple[str, float]]) -> None:
    negated: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            val = _real_constant(node.operand)
            if val is not None:
                negated.add(id(node.operand))
                _record_literal(counts, -val)
    for node in ast.walk(tree):
        if id(node) not in negated and (val := _real_constant(node)) is not None:
            _record_literal(counts, val)


def _extract_numeric_literal_counts(py_files: Mapping[str, str]) -> Counter[tuple[str, float]]:
    counts: Counter[tuple[str, float]] = Counter()
    for name in sorted(py_files):
        try:
            tree = ast.parse(py_files[name], filename=name)
        except SyntaxError:
            continue
        _count_tree_numeric_literals(tree, counts)
    return counts


def estimate_effective_param_delta(
    baseline_src: Mapping[str, str],
    candidate_src: Mapping[str, str],
    *,
    diff_bytes: int | None = None,
) -> float:
    """Estimate added effective parameters via AST literal delta plus log gzip weight."""
    literal_delta = float(sum((_extract_numeric_literal_counts(candidate_src) - _extract_numeric_literal_counts(baseline_src)).values()))
    gz_delta = diff_bytes
    if gz_delta is None:
        try:
            gz_delta = _dual_gzip_delta(_canonicalize_py_bundle(baseline_src), _canonicalize_py_bundle(candidate_src))
        except SyntaxError:
            gz_delta = 0
    return literal_delta + min(2.0, math.log2(1.0 + max(int(gz_delta), 0)) / 4.0)


def _audit_src_entries(src_dir: Path) -> tuple[dict[str, str], int, list[str]]:
    violations: list[str] = []
    py_texts: dict[str, str] = {}
    total_bytes = 0
    if not src_dir.is_dir():
        return py_texts, 0, ["missing_src_dir"]
    for entry in sorted(src_dir.iterdir(), key=lambda p: p.name):
        if entry.is_symlink():
            violations.append(f"symlink_in_src:{entry.name}")
            continue
        if not entry.is_file() or entry.suffix != ".py":
            violations.append(f"non_py_entry:{entry.name}")
            continue
        raw = entry.read_bytes()
        total_bytes += len(raw)
        if len(raw) > _MAX_SRC_FILE_BYTES:
            violations.append(f"file_too_large:{entry.name}:{len(raw)}")
        try:
            text = raw.decode("utf-8")
            ast.parse(text, filename=entry.name)
            py_texts[entry.name] = text
        except (UnicodeDecodeError, SyntaxError) as exc:
            violations.append(f"invalid_python:{entry.name}:{type(exc).__name__}")
    if total_bytes > _MAX_SRC_TREE_BYTES:
        violations.append(f"tree_too_large:{total_bytes}")
    return py_texts, total_bytes, violations


def audit_workspace_source(
    workspace_dir: Path,
    baseline_snapshot: WorkspaceSnapshot,
    diff_cap_bytes: int | None = None,
) -> SourceAuditResult:
    """Validate src/*.py hygiene, AST validity, size limits, and optional dual gzip-delta cap."""
    resolved_ws = _assert_no_host_state_access(workspace_dir, "workspace_dir")
    py_texts, total_bytes, violations = _audit_src_entries(resolved_ws / "src")
    diff_bytes: int | None = None
    if diff_cap_bytes is not None and not any(v.startswith("invalid_python:") for v in violations):
        base_texts = {
            Path(rel).name: (baseline_snapshot.snapshot_dir / rel).read_text(encoding="utf-8")
            for rel in baseline_snapshot.files
            if rel.startswith("src/")
        }
        diff_bytes = _dual_gzip_delta(_canonicalize_py_bundle(base_texts), _canonicalize_py_bundle(py_texts))
        if diff_bytes > diff_cap_bytes:
            violations.append(f"diff_cap_exceeded:{diff_bytes}>{diff_cap_bytes}")
    tree_sha = _hash_tracked_map({f"src/{k}": v.encode("utf-8") for k, v in py_texts.items()})
    return SourceAuditResult(
        passed=not violations,
        tree_sha256=tree_sha,
        total_bytes=total_bytes,
        diff_bytes=diff_bytes,
        violations=tuple(violations),
    )


def _normalize_candidate_filename(raw_name: str) -> str:
    rel = raw_name.removeprefix("src/").strip()
    if not rel or "/" in rel or "\\" in rel or ".." in rel or not rel.endswith(".py"):
        raise ContractError(f"Invalid candidate source filename: {raw_name!r}.")
    return rel


def _save_npz_atomic(target: Path, arrays: Mapping[str, np.ndarray]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".tmp.npz", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            np.savez(tmp, **arrays)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _infer_bundle_sample_count(data: Mapping[str, np.ndarray]) -> int:
    for tkey in _CONFIRM_TARGET_KEYS:
        arr = data.get(tkey)
        if isinstance(arr, np.ndarray) and arr.ndim >= 1 and arr.shape[0] > 0:
            return int(arr.shape[0])
    counts = Counter(int(a.shape[0]) for a in data.values() if isinstance(a, np.ndarray) and a.ndim >= 1 and a.shape[0] > 0)
    return counts.most_common(1)[0][0] if counts else 0


def _validate_holdout_split(data: Mapping[str, np.ndarray], holdout_indices: Sequence[int]) -> tuple[np.ndarray, np.ndarray, int]:
    hold_idx = np.asarray(sorted({int(i) for i in holdout_indices}), dtype=np.int64)
    n_total = _infer_bundle_sample_count(data)
    invalid = hold_idx.size == 0 or n_total <= hold_idx.size or int(hold_idx[0]) < 0 or int(hold_idx[-1]) >= n_total
    if invalid:
        raise ContractError("Invalid holdout_indices for vault bundle.")
    mask = np.ones(n_total, dtype=bool)
    mask[hold_idx] = False
    return np.nonzero(mask)[0], hold_idx, n_total


def _write_vault_split_bundle(vault_path: Path, holdout_indices: Sequence[int], dest_npz: Path) -> None:
    with np.load(vault_path, allow_pickle=False) as arc:
        data = {k: arc[k] for k in arc.files}
    train_idx, hold_idx, n_total = _validate_holdout_split(data, holdout_indices)
    out_dict: dict[str, np.ndarray] = {}
    for key, arr in data.items():
        sliced = arr.ndim >= 1 and arr.shape[0] == n_total
        out_dict[f"train_{key}"] = arr[train_idx] if sliced else arr
        out_dict[f"eval_{key}"] = arr[hold_idx] if sliced else arr
    _save_npz_atomic(dest_npz, out_dict)


@dataclass(frozen=True)
class _SealInputs:
    safe_npz: Path
    safe_vault: Path
    raw_bytes: bytes
    holdout_fraction: float
    seed: int


def _apply_unsplit_seal(spec: _SealInputs, data: Mapping[str, np.ndarray], n_total: int) -> HoldoutVaultSpec:
    orig_sha = _sha256_bytes(spec.raw_bytes)
    _atomic_write_bytes(spec.safe_vault / "dev_bundle.npz", spec.raw_bytes)
    n_hold = max(1, int(round(n_total * spec.holdout_fraction)))
    perm = np.random.default_rng(spec.seed).permutation(n_total)
    hold_idx, train_idx = np.sort(perm[:n_hold]), np.sort(perm[n_hold:])
    meta = {"original_bundle_sha256": orig_sha, "n_total": n_total, "holdout_indices": hold_idx.tolist(), "train_indices": train_idx.tolist(), "seed": int(spec.seed)}
    atomic_write_json(spec.safe_vault / "holdout_indices.json", meta)
    _save_npz_atomic(spec.safe_npz, {k: (a[train_idx] if a.ndim >= 1 and a.shape[0] == n_total else a) for k, a in data.items()})
    return HoldoutVaultSpec(spec.safe_vault, orig_sha, True, n_total, int(train_idx.size), int(hold_idx.size), tuple(int(i) for i in hold_idx))


def seal_unsplit_holdout(workspace_dir: Path, vault_dir: Path, holdout_fraction: float, seed: int = 0) -> HoldoutVaultSpec:
    """Seal an unsplit dev_bundle.npz outside workspace and expose only the train slice."""
    if not (0.0 < holdout_fraction < 1.0):
        raise ContractError(f"holdout_fraction must be in (0, 1), got {holdout_fraction}.")
    resolved_ws = _assert_no_host_state_access(workspace_dir, "workspace_dir")
    safe_vault = _assert_no_host_state_access(vault_dir, "vault_dir")
    _assert_outside_dir(safe_vault, resolved_ws, "vault_dir")
    npz_path = resolved_ws / "data" / "dev_bundle.npz"
    if not npz_path.exists() and not npz_path.is_symlink():
        return HoldoutVaultSpec(safe_vault, "", False, 0, 0, 0, ())
    safe_npz = _assert_regular_in_workspace(npz_path, resolved_ws, "data/dev_bundle.npz")
    raw_bytes = safe_npz.read_bytes()
    with np.load(safe_npz, allow_pickle=False) as arc:
        data = {k: arc[k] for k in arc.files}
    n_total = _infer_bundle_sample_count(data)
    if any(k.startswith("eval_") for k in data) or n_total < _MIN_UNSPLIT_HOLDOUT_SAMPLES:
        return HoldoutVaultSpec(safe_vault, _sha256_bytes(raw_bytes), False, n_total, n_total, 0, ())
    return _apply_unsplit_seal(_SealInputs(safe_npz, safe_vault, raw_bytes, holdout_fraction, seed), data, n_total)


def restore_unsplit_dev_bundle(workspace_dir: Path, vault: HoldoutVaultSpec) -> None:
    """Atomically restore the original unsplit dev_bundle.npz and verify SHA-256."""
    resolved_ws = _assert_no_host_state_access(workspace_dir, "workspace_dir")
    if not vault.masked:
        return
    vault_npz = vault.vault_dir / "dev_bundle.npz"
    if not vault_npz.is_file():
        raise ContractError(f"Missing sealed vault bundle: {vault_npz}")
    raw = vault_npz.read_bytes()
    if _sha256_bytes(raw) != vault.original_bundle_sha256:
        raise ContractError("Vault bundle SHA-256 mismatch before restore.")
    dest = resolved_ws / "data" / "dev_bundle.npz"
    _atomic_write_bytes(dest, raw)
    if _sha256_bytes(dest.read_bytes()) != vault.original_bundle_sha256:
        raise ContractError("Restored dev_bundle.npz SHA-256 mismatch.")


def _copy_stage_bundle(workspace_dir: Path, stage_dir: Path, override_bundle: Mapping[str, np.ndarray] | None) -> None:
    if override_bundle is not None:
        _save_npz_atomic(stage_dir / "data" / "dev_bundle.npz", override_bundle)
        return
    npz_src = workspace_dir / "data" / "dev_bundle.npz"
    if npz_src.exists() or npz_src.is_symlink():
        safe_npz = _assert_regular_in_workspace(npz_src, workspace_dir, "data/dev_bundle.npz")
        (stage_dir / "data").mkdir(parents=True, exist_ok=True)
        shutil.copy2(safe_npz, stage_dir / "data" / "dev_bundle.npz")


def _prepare_staging_dir(
    workspace_dir: Path, candidate_src: Mapping[str, str], stage_dir: Path, *, override_bundle: Mapping[str, np.ndarray] | None = None
) -> None:
    src_out = stage_dir / "src"
    src_out.mkdir(parents=True, exist_ok=True)
    for raw_name, code in candidate_src.items():
        (src_out / _normalize_candidate_filename(raw_name)).write_text(code, encoding="utf-8")
    task_src = workspace_dir / "task.json"
    if task_src.exists() or task_src.is_symlink():
        shutil.copy2(_assert_regular_in_workspace(task_src, workspace_dir, "task.json"), stage_dir / "task.json")
    _copy_stage_bundle(workspace_dir, stage_dir, override_bundle)
    (stage_dir / "_runner.py").write_text(_STAGED_RUNNER_SCRIPT, encoding="utf-8")


def _execute_staged_pass(
    stage_dir: Path,
    runner_cfg: Mapping[str, Any],
    timeout_s: float,
    ext_tmp_dir: Path,
) -> tuple[dict[str, Any] | None, float, str | None]:
    atomic_write_json(stage_dir / "runner_cfg.json", runner_cfg)
    runner = PosixSubprocessBase()
    spec = JobSpec(
        operation_id="staged-eval",
        command=(sys.executable, "-I", str(stage_dir / "_runner.py"), str(stage_dir)),
        cwd=stage_dir,
        purpose=ExecutionPurpose.DEBUG,
        timeout_seconds=timeout_s,
        env_overrides={},
        external_tmp_dir=ext_tmp_dir,
    )
    job = runner.run_subprocess(spec)
    out_path = stage_dir / "out.json"
    if job.timed_out:
        return None, job.elapsed_seconds, "staged_eval_timeout"
    if job.returncode != 0 or not out_path.is_file():
        return None, job.elapsed_seconds, job.stderr.strip() or f"staged_eval_rc_{job.returncode}"
    return json.loads(out_path.read_text(encoding="utf-8")), job.elapsed_seconds, None


def _validate_target_noise_delta(target_noise_delta: float) -> float:
    if isinstance(target_noise_delta, bool) or not math.isfinite(target_noise_delta) or target_noise_delta < 0.0:
        raise ContractError(f"target_noise_delta must be finite and >= 0.0, got {target_noise_delta!r}.")
    return float(target_noise_delta)


def _to_staged_eval_result(raw: dict[str, Any] | None, elapsed: float, err: str | None) -> StagedEvalResult:
    if raw is None:
        return StagedEvalResult(False, None, {}, None, elapsed, err)
    preds = raw.get("predictions") if isinstance(raw.get("predictions"), dict) else None
    raw_targets = raw.get("eval_targets")
    targets = raw_targets if isinstance(raw_targets, list) else None
    ok = bool(raw.get("ok", True))
    return StagedEvalResult(
        ok=ok,
        predictions=preds,
        quantiles=dict(raw.get("quantiles") or {}),
        control_actions=raw.get("control_actions"),
        elapsed_seconds=elapsed,
        error=err if err is not None else raw.get("error"),
        decision_quantiles=dict(raw.get("decision_quantiles") or {}),
        eval_targets=targets,
        policy_ready=raw.get("policy_ready"),
        padding_check_passed=raw.get("padding_check_passed"),
    )


# clean-code-guard exception: caller contract requires these keyword options;
# revisit trigger: pack options into a frozen StagedEvalRequest DTO if flags grow further.
def evaluate_staged(
    workspace_dir: Path,
    candidate_src: Mapping[str, str],
    staging_root: Path,
    *,
    timeout_s: float = 60.0,
    target_noise_delta: float = 0.0,
    seed: int = 0,
    check_padding: bool = True,
    vault_bundle_path: Path | None = None,
    holdout_indices: Sequence[int] | None = None,
) -> StagedEvalResult:
    """Run candidate code in an isolated disposable dir outside workspace; never invokes run_dev.sh."""
    delta = _validate_target_noise_delta(target_noise_delta)
    resolved_ws = _assert_no_host_state_access(workspace_dir, "workspace_dir")
    safe_root = _assert_no_host_state_access(staging_root, "staging_root")
    _assert_outside_dir(safe_root, resolved_ws, "staging_root")
    safe_root.mkdir(parents=True, exist_ok=True)
    cfg = {"seed": int(seed), "use_oracle": False, "target_noise_delta": delta, "check_padding": bool(check_padding)}
    with tempfile.TemporaryDirectory(prefix="stage_", dir=safe_root) as stage_str, tempfile.TemporaryDirectory(
        prefix="tmp_", dir=safe_root
    ) as tmp_str:
        stage_dir = Path(stage_str)
        _prepare_staging_dir(resolved_ws, candidate_src, stage_dir)
        if vault_bundle_path is not None and holdout_indices is not None:
            safe_vault_npz = _assert_no_host_state_access(vault_bundle_path, "vault_bundle_path")
            _write_vault_split_bundle(safe_vault_npz, holdout_indices, stage_dir / "data" / "dev_bundle.npz")
        raw, elapsed, err = _execute_staged_pass(stage_dir, cfg, timeout_s, Path(tmp_str))
    return _to_staged_eval_result(raw, elapsed, err)


def _is_numeric_value_or_array(val: Any) -> bool:
    if _is_real_number(val):
        return math.isfinite(float(val))
    if isinstance(val, (list, tuple)) and val:
        return all(_is_real_number(x) and math.isfinite(float(x)) for x in val)
    return False


def _key_numeric_in_all(rows: Sequence[Mapping[str, Any]], key: str) -> bool:
    return all(key in row and _is_numeric_value_or_array(row[key]) for row in rows)


def _pick_confirm_target_key(responses: Sequence[Mapping[str, Any]], logical_target: str | None) -> str | None:
    candidates = dict.fromkeys(k for k in (*_CONFIRM_TARGET_KEYS, logical_target) if k)
    for key in candidates:
        if _key_numeric_in_all(responses, key):
            return key
    if logical_target is None:
        return None
    shared = set.intersection(*(set(r.keys()) for r in responses)) - _CONFIRM_META_KEYS
    numeric = sorted(k for k in shared if _key_numeric_in_all(responses, k))
    return numeric[0] if len(numeric) == 1 else None


def _extract_confirm_targets(records: Sequence[Mapping[str, Any]], logical_target: str | None) -> tuple[str, np.ndarray] | None:
    responses = [r.get("response") for r in records]
    if not all(isinstance(resp, Mapping) for resp in responses):
        return None
    chosen = _pick_confirm_target_key(responses, logical_target)
    if chosen is None:
        return None
    try:
        arr = np.asarray([r[chosen] for r in responses], dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return (logical_target or "y", arr) if arr.size > 0 and np.all(np.isfinite(arr)) else None


def _rows_have_real_keys(designs: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> bool:
    return all(all(_is_real_number(d[k]) for d in designs) for k in keys)


def _align_confirm_inputs(records: Sequence[Mapping[str, Any]], logical_inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray] | None:
    designs = [r.get("design") for r in records]
    if not designs or not all(isinstance(d, Mapping) for d in designs):
        return None
    shared_keys = set.intersection(*(set(d.keys()) for d in designs))
    matched = [k for k in logical_inputs if k in shared_keys]
    if matched and _rows_have_real_keys(designs, matched):
        return {k: np.asarray([float(d[k]) for d in designs], dtype=np.float64) for k in matched}
    mats = [(k, v) for k, v in logical_inputs.items() if v.ndim == 2 and v.shape[1] == len(shared_keys)]
    ordered = sorted(shared_keys)
    if len(mats) == 1 and _rows_have_real_keys(designs, ordered):
        return {mats[0][0]: np.asarray([[float(d[k]) for k in ordered] for d in designs], dtype=np.float64)}
    return None


def _load_train_raw_bundle(workspace_dir: Path) -> Mapping[str, np.ndarray] | None:
    npz_path = workspace_dir / "data" / "dev_bundle.npz"
    if not npz_path.exists() and not npz_path.is_symlink():
        return None
    safe_npz = _assert_regular_in_workspace(npz_path, workspace_dir, "data/dev_bundle.npz")
    with np.load(safe_npz, allow_pickle=False) as arc:
        bundle = {k: arc[k] for k in arc.files}
    has_prefixed = any(k.startswith(("train_", "eval_")) for k in bundle)
    return {k[6:]: v for k, v in bundle.items() if k.startswith("train_")} if has_prefixed else bundle


def _build_confirm_bundle(workspace_dir: Path, records: Sequence[Mapping[str, Any]]) -> Mapping[str, np.ndarray] | None:
    train_raw = _load_train_raw_bundle(workspace_dir) if records else None
    if train_raw is None:
        return None
    logical_target = next((k for k in _CONFIRM_TARGET_KEYS if k in train_raw), None)
    logical_inputs = {k: v for k, v in train_raw.items() if k not in _CONFIRM_TARGET_KEYS and isinstance(v, np.ndarray)}
    tgt = _extract_confirm_targets(records, logical_target)
    inp = _align_confirm_inputs(records, logical_inputs)
    if tgt is None or inp is None:
        return None
    out = {f"train_{k}": v for k, v in train_raw.items()}
    out.update({f"eval_{k}": v for k, v in inp.items()})
    out[f"eval_{tgt[0]}"] = tgt[1]
    return out


@dataclass(frozen=True)
class _ConfirmStageEnv:
    stage_dir: Path
    ext_tmp: Path
    cfg: Mapping[str, Any]
    timeout_s: float


def _score_staged_confirm_loss(env: _ConfirmStageEnv, src_map: Mapping[str, str]) -> tuple[bool, float | None, float | None]:
    sub_stage = env.stage_dir / f"sub_{_sha256_bytes(_canonical_json_bytes(dict(src_map)))[:8]}"
    shutil.copytree(env.stage_dir / "data", sub_stage / "data", dirs_exist_ok=True)
    (sub_stage / "src").mkdir(parents=True, exist_ok=True)
    for raw_name, code in src_map.items():
        (sub_stage / "src" / _normalize_candidate_filename(raw_name)).write_text(code, encoding="utf-8")
    shutil.copy2(env.stage_dir / "_runner.py", sub_stage / "_runner.py")
    if (env.stage_dir / "task.json").is_file():
        shutil.copy2(env.stage_dir / "task.json", sub_stage / "task.json")
    raw, _, err = _execute_staged_pass(sub_stage, env.cfg, env.timeout_s, env.ext_tmp)
    return _extract_confirm_loss_stats(raw, err)


def _coerce_aligned_arrays(pred_dict: dict[str, Any], y_raw: Any) -> tuple[np.ndarray, np.ndarray] | None:
    p_raw = pred_dict.get("predictions", pred_dict.get("y_pred"))
    if p_raw is None:
        return None
    try:
        pred, target = np.asarray(p_raw, dtype=np.float64), np.asarray(y_raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if pred.shape != target.shape or pred.size == 0 or not np.all(np.isfinite(pred)):
        return None
    return pred, target


def _extract_confirm_loss_stats(raw: dict[str, Any] | None, err: str | None) -> tuple[bool, float | None, float | None]:
    if raw is None or err is not None or not raw.get("ok", False):
        return False, None, None
    pred_dict, y_raw = raw.get("predictions"), raw.get("eval_targets")
    if not isinstance(pred_dict, dict) or y_raw is None:
        return False, None, None
    pair = _coerce_aligned_arrays(pred_dict, y_raw)
    if pair is None:
        return False, None, None
    se = (pair[0] - pair[1]) ** 2
    per_row = se.reshape(se.shape[0], -1).mean(axis=1) if se.ndim >= 2 else se
    return True, float(np.mean(per_row)), float(np.median(per_row))


def score_wave3_confirm(req: Wave3ScoreRequest) -> Wave3ScoreResult:
    """Score candidate vs champion on aligned Wave-3 CONFIRM records (Tier A or B)."""
    resolved_ws = _assert_no_host_state_access(req.workspace_dir, "workspace_dir")
    safe_root = _assert_no_host_state_access(req.staging_root, "staging_root")
    _assert_outside_dir(safe_root, resolved_ws, "staging_root")
    bundle = _build_confirm_bundle(resolved_ws, req.confirm_records)
    if bundle is None:
        return Wave3ScoreResult("B", False, True, None, None, ())
    safe_root.mkdir(parents=True, exist_ok=True)
    cfg = {"seed": int(req.seed), "use_oracle": False, "target_noise_delta": 0.0, "check_padding": False}
    with tempfile.TemporaryDirectory(prefix="w3_", dir=safe_root) as stage_str, tempfile.TemporaryDirectory(prefix="w3tmp_", dir=safe_root) as tmp_str:
        env = _ConfirmStageEnv(Path(stage_str), Path(tmp_str), cfg, req.timeout_s)
        _prepare_staging_dir(resolved_ws, {}, env.stage_dir, override_bundle=bundle)
        cand_stats = _score_staged_confirm_loss(env, req.candidate_src)
        champ_stats = _score_staged_confirm_loss(env, req.champion_src)
    return _verdict_from_confirm_stats(cand_stats, champ_stats, req)


def _verdict_from_confirm_stats(
    cand: tuple[bool, float | None, float | None], champ: tuple[bool, float | None, float | None], req: Wave3ScoreRequest
) -> Wave3ScoreResult:
    if not cand[0] or cand[1] is None or cand[2] is None:
        return Wave3ScoreResult("A", True, False, None, champ[2], ("WAVE3_CONFIRM_REGRESSION",))
    if not champ[0] or champ[1] is None or champ[2] is None:
        return Wave3ScoreResult("A", True, True, cand[2], None, ())
    tol = max(req.loss_tol, 1e-6 * max(abs(champ[1]), abs(champ[2]), 1e-12))
    regressed = cand[1] > champ[1] + tol or cand[2] > champ[2] + tol
    blowup = req.holdout_median_loss is not None and cand[2] > 10.0 * max(req.holdout_median_loss, 1e-12) and cand[2] > champ[2]
    if regressed or blowup:
        return Wave3ScoreResult("A", True, False, cand[2], champ[2], ("WAVE3_CONFIRM_REGRESSION",))
    return Wave3ScoreResult("A", True, True, cand[2], champ[2], ())


def _max_dict_diff(lhs: dict[Any, Any], rhs: dict[Any, Any]) -> float:
    return max((_max_numeric_diff(lhs.get(k), rhs.get(k)) for k in set(lhs) | set(rhs)), default=0.0)


def _max_list_diff(lhs: list[Any], rhs: list[Any]) -> float:
    if len(lhs) != len(rhs):
        return 1.0
    return max((_max_numeric_diff(a, b) for a, b in zip(lhs, rhs)), default=0.0)


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _max_numeric_diff(lhs: Any, rhs: Any) -> float:
    if _is_real_number(lhs) and _is_real_number(rhs):
        return abs(float(lhs) - float(rhs))
    if isinstance(lhs, dict) and isinstance(rhs, dict):
        return _max_dict_diff(lhs, rhs)
    if isinstance(lhs, list) and isinstance(rhs, list):
        return _max_list_diff(lhs, rhs)
    return 0.0 if lhs == rhs else 1.0


def _run_replay_variant(
    stage_dir: Path,
    cfg: Mapping[str, Any],
    timeout_s: float,
    ext_tmp: Path,
) -> tuple[dict[str, Any] | None, str | None]:
    raw, _, err = _execute_staged_pass(stage_dir, cfg, timeout_s, ext_tmp)
    return raw, err


def run_replay_oracle_check(
    workspace_dir: Path,
    candidate_src: Mapping[str, str],
    staging_root: Path,
    request: ReplayOracleCheckRequest,
) -> ReplayOracleCheckResult:
    """Verify causal oracle dependence across Replay A vs B, mock non-evidence, and exhaustion."""
    resolved_ws = _assert_no_host_state_access(workspace_dir, "workspace_dir")
    safe_root = _assert_no_host_state_access(staging_root, "staging_root")
    _assert_outside_dir(safe_root, resolved_ws, "staging_root")
    safe_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="replay_", dir=safe_root) as stage_str, tempfile.TemporaryDirectory(
        prefix="rtmp_", dir=safe_root
    ) as tmp_str:
        stage_dir, ext_tmp = Path(stage_str), Path(tmp_str)
        _prepare_staging_dir(resolved_ws, candidate_src, stage_dir)
        base = {"seed": request.seed, "use_oracle": True}
        out_a, err_a = _run_replay_variant(stage_dir, {**base, "replay_entries": [dict(r) for r in request.replay_a]}, request.timeout_s, ext_tmp)
        out_b, err_b = _run_replay_variant(stage_dir, {**base, "replay_entries": [dict(r) for r in request.replay_b]}, request.timeout_s, ext_tmp)
        _run_replay_variant(stage_dir, {**base, "replay_entries": [dict(r) for r in request.replay_a], "mock": True}, request.timeout_s, ext_tmp)
        out_exh, _ = _run_replay_variant(stage_dir, {**base, "replay_entries": [], "exhausted": True}, request.timeout_s, ext_tmp)
    if out_a is None or out_b is None:
        return ReplayOracleCheckResult(False, False, 0.0, True, out_exh is not None, err_a or err_b)
    diff = max(
        _max_numeric_diff(out_a.get("predictions"), out_b.get("predictions")),
        _max_numeric_diff(out_a.get("quantiles"), out_b.get("quantiles")),
    )
    # Mock runs are strictly non-evidence regardless of whether execution succeeded.
    return ReplayOracleCheckResult(True, diff > _REPLAY_DIFF_EPS, diff, True, out_exh is not None, None)


def _bridge_env_from_host() -> dict[str, str]:
    return {key: os.environ[key] for key in _ALLOWED_BRIDGE_ENV_KEYS if key in os.environ}


def _append_jsonl_fsync(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    with path.open("ab") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


class LabBroker:
    """Bounded, scope-tagged wrapper around workspace data/lab.py."""

    def __init__(self, config: LabBrokerConfig) -> None:
        self.workspace_dir = _assert_no_host_state_access(config.workspace_dir, "workspace_dir")
        self.run_dir = _assert_no_host_state_access(config.run_dir, "run_dir")
        _assert_outside_dir(self.run_dir, self.workspace_dir, "run_dir")
        if isinstance(config.dev_budget, bool) or not math.isfinite(config.dev_budget) or config.dev_budget < 0.0:
            raise ContractError(f"dev_budget must be a finite non-negative number, got {config.dev_budget!r}.")
        if not (0.0 < config.wave_max_explore_frac < 1.0):
            raise ContractError(f"wave_max_explore_frac must be in (0, 1), got {config.wave_max_explore_frac}.")
        self.timeout_seconds = config.timeout_seconds
        self.max_explore_queries = math.floor(config.wave_max_explore_frac * config.dev_budget)
        self.explore_queries_used = 0
        self.wave_counts: dict[str, int] = {w: 0 for w in sorted(_ALLOWED_WAVES)}
        self.trace_path = self.run_dir / "falsification" / "query_trace.jsonl"
        self._runner = PosixSubprocessBase()
        self._ext_tmp = self.run_dir / "falsification" / "lab_tmp"

    def _run_lab_cli(self, args: tuple[str, ...]) -> dict[str, Any]:
        lab_script = self.workspace_dir / "data" / "lab.py"
        safe_lab = _assert_regular_in_workspace(lab_script, self.workspace_dir, "data/lab.py")
        spec = JobSpec(
            operation_id="lab-broker-call",
            command=(sys.executable, str(safe_lab), *args),
            cwd=self.workspace_dir,
            purpose=ExecutionPurpose.PRIMARY,
            timeout_seconds=self.timeout_seconds,
            env_overrides=_bridge_env_from_host(),
            external_tmp_dir=self._ext_tmp,
        )
        job = self._runner.run_subprocess(spec)
        if job.timed_out or job.returncode != 0:
            raise ContractError(f"lab.py failed (rc={job.returncode}, timed_out={job.timed_out}): {job.stderr.strip()}")
        parsed = json.loads(job.stdout)
        if not isinstance(parsed, dict):
            raise ContractError("lab.py must return a JSON object.")
        return parsed

    def summary(self) -> dict[str, Any]:
        """Return workspace lab budget summary without consuming queries."""
        return self._run_lab_cli(("--summary",))

    def dry_run(self, design: Mapping[str, Any]) -> dict[str, Any]:
        """Validate a candidate experimental design without consuming budget."""
        return self._run_lab_cli(("--dry-run", "--design", json.dumps(dict(design), sort_keys=True)))

    def _record_query(
        self,
        request: LabQueryRequest,
        req_id: str,
        response: dict[str, Any],
    ) -> None:
        self.wave_counts[request.wave] += 1
        if request.scope == EvidenceScope.EXPLORE:
            self.explore_queries_used += 1
        _append_jsonl_fsync(
            self.trace_path,
            {
                "request_id": req_id,
                "wave": request.wave,
                "scope": request.scope.value,
                "replicate": request.replicate,
                "design": dict(request.design),
                "response": response,
            },
        )

    def query(self, request: LabQueryRequest) -> dict[str, Any]:
        """Execute one wave-scoped lab.py query while enforcing the explore cap."""
        if request.wave not in _ALLOWED_WAVES:
            raise ContractError(f"Invalid wave {request.wave!r}; expected one of {sorted(_ALLOWED_WAVES)}.")
        if request.scope == EvidenceScope.EXPLORE and self.explore_queries_used >= self.max_explore_queries:
            raise ContractError(f"LabBroker explore cap reached ({self.explore_queries_used}/{self.max_explore_queries}).")
        design_obj = dict(request.design)
        req_id = _sha256_bytes(
            _canonical_json_bytes({"wave": request.wave, "scope": request.scope.value, "replicate": request.replicate, "design": design_obj})
        )[:16]
        response = self._run_lab_cli(("--design", json.dumps(design_obj, sort_keys=True), "--replicate", str(request.replicate)))
        self._record_query(request, req_id, response)
        return response

    def all_history(self) -> list[dict[str, Any]]:
        """Return every recorded query trace entry for audit/verification."""
        if not self.trace_path.is_file():
            return []
        return [json.loads(line) for line in self.trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def solver_visible_history(self) -> list[dict[str, Any]]:
        """Return recorded query trace entries excluding CONFIRM-scoped rows."""
        return [row for row in self.all_history() if row.get("scope") != EvidenceScope.CONFIRM.value]


def _write_publication_receipt(run_dir: Path, receipt: PublicationReceipt) -> None:
    atomic_write_json(
        run_dir / "falsification" / "publication_receipt.json",
        {
            "schema_version": receipt.schema_version,
            "status": receipt.status,
            "candidate_sha256": receipt.candidate_sha256,
            "fallback_sha256": receipt.fallback_sha256,
            "final_tree_sha256": receipt.final_tree_sha256,
            "dirty_count": receipt.dirty_count,
            "promoted": receipt.promoted,
            "strict_promotion_rejected": receipt.strict_promotion_rejected,
            "final": receipt.final,
            "run_result_reason": receipt.run_result_reason,
            "written_utc": receipt.written_utc,
            "decisions_synced": receipt.decisions_synced,
        },
    )


@dataclass(frozen=True)
class _PublishCtx:
    workspace_dir: Path
    run_dir: Path
    candidate: WorkspaceSnapshot
    fallback: WorkspaceSnapshot
    final: bool
    force_promote: bool


def _emit_receipt(
    ctx: _PublishCtx, status: str, final_sha: str, outcome: tuple[int, bool, bool, str | None], *, decisions_synced: bool = False
) -> PublicationReceipt:
    dirty_count, promoted, strict_rejected, reason = outcome
    rec = PublicationReceipt(
        "cbe.v1.publication_receipt", status, ctx.candidate.tree_sha256, ctx.fallback.tree_sha256,
        final_sha, dirty_count, promoted, strict_rejected, ctx.final, reason,
        datetime.now(timezone.utc).isoformat(), decisions_synced,
    )
    _write_publication_receipt(ctx.run_dir, rec)
    return rec


def _write_canonical_decisions(workspace_dir: Path, decisions: Mapping[str, float]) -> None:
    canon: dict[str, float] = {}
    for key in sorted(decisions):
        val = decisions[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ContractError(f"Invalid decision value for {key!r}: {val!r}.")
        prob = float(val)
        if not (0.0 <= prob <= 1.0):
            raise ContractError(f"Decision probability out of [0, 1] for {key!r}: {prob}.")
        canon[str(key)] = round(prob, 6)
    _atomic_write_bytes(workspace_dir / "decisions.json", (json.dumps(canon, indent=2) + "\n").encode("utf-8"))


def _publication_failed(res: WorkspaceRunResult, *, require_promoted: bool) -> bool:
    return (
        res.job.timed_out
        or res.strict_promotion_rejected
        or res.job.returncode != 0
        or (require_promoted and not res.promoted)
    )


def _rollback_with_receipt(ctx: _PublishCtx, *, strict_rejected: bool, reason: str | None) -> PublicationReceipt:
    restored_sha = restore_snapshot(ctx.workspace_dir, ctx.fallback)
    dirty = 0 if restored_sha == ctx.fallback.tree_sha256 else 1
    return _emit_receipt(ctx, "ROLLED_BACK", restored_sha, (dirty, False, strict_rejected, reason))


def _finalize_publish(ctx: _PublishCtx, res: WorkspaceRunResult, expected_sha: str) -> PublicationReceipt:
    if res.job.timed_out and ctx.final:
        _emit_receipt(ctx, "RECONCILE_REQUIRED", compute_workspace_tree_sha256(ctx.workspace_dir), (1, False, False, "final_timeout_ambiguous"))
        raise ReconcileRequiredError("Ambiguous timeout during --final publication; manual reconciliation required.")
    if _publication_failed(res, require_promoted=(ctx.force_promote or ctx.final)):
        return _rollback_with_receipt(ctx, strict_rejected=res.strict_promotion_rejected, reason=res.reason)
    final_sha = compute_workspace_tree_sha256(ctx.workspace_dir)
    if final_sha != expected_sha:
        return _rollback_with_receipt(ctx, strict_rejected=False, reason="post_publish_tree_drift")
    return _emit_receipt(ctx, "PUBLISHED", final_sha, (0, res.promoted, False, res.reason), decisions_synced=res.decisions_synced)


def _run_abstain_final(ctx: _PublishCtx, executor: PosixWorkspaceExecutor | None) -> tuple[str, int, str | None]:
    active_exec = PosixWorkspaceExecutor(run_dir=ctx.run_dir) if executor is None else executor
    op_id = f"abstain-final-{ctx.fallback.tree_sha256[:12]}"
    res = active_exec.run_dev(ctx.workspace_dir, op_id, promote=False, strict_promotion=False, final=True)
    if res.job.timed_out:
        _emit_receipt(ctx, "RECONCILE_REQUIRED", compute_workspace_tree_sha256(ctx.workspace_dir), (1, False, False, "final_timeout_ambiguous"))
        raise ReconcileRequiredError("Ambiguous timeout during --final abstain publication; manual reconciliation required.")
    final_sha = compute_workspace_tree_sha256(ctx.workspace_dir)
    return final_sha, (0 if final_sha == ctx.fallback.tree_sha256 else 1), res.reason


# clean-code-guard exception: caller contract requires this exact signature.
def publish_baseline_abstain(
    workspace_dir: Path, run_dir: Path, baseline_snapshot: WorkspaceSnapshot, *, final: bool = False, executor: PosixWorkspaceExecutor | None = None
) -> PublicationReceipt:
    """Restore baseline without synthetic decisions or strict promotion; optional final flush."""
    resolved_ws = _assert_no_host_state_access(workspace_dir, "workspace_dir")
    safe_run_dir = _assert_no_host_state_access(run_dir, "run_dir")
    _assert_outside_dir(safe_run_dir, resolved_ws, "run_dir")
    ctx = _PublishCtx(resolved_ws, safe_run_dir, baseline_snapshot, baseline_snapshot, final, False)
    restored_sha = restore_snapshot(resolved_ws, baseline_snapshot)
    dirty, reason = (0 if restored_sha == baseline_snapshot.tree_sha256 else 1), "abstain_baseline_retained"
    if final:
        restored_sha, dirty, final_reason = _run_abstain_final(ctx, executor)
        reason = final_reason or reason
    return _emit_receipt(ctx, "RETAIN_BASELINE_ABSTAIN", restored_sha, (dirty, False, False, reason), decisions_synced=False)


# clean-code-guard exception: caller contract requires this exact signature;
# revisit trigger: wrap publication options in a frozen PublishRequest DTO once callers migrate.
def publish_verified(
    workspace_dir: Path,
    run_dir: Path,
    candidate_snapshot: WorkspaceSnapshot,
    fallback_snapshot: WorkspaceSnapshot,
    *,
    decisions: Mapping[str, float] | None = None,
    force_promote: bool = False,
    final: bool = False,
    executor: PosixWorkspaceExecutor | None = None,
) -> PublicationReceipt:
    """Transactionally publish a snapshot via run_dev.sh with rollback and reconcile-on-final-timeout."""
    resolved_ws = _assert_no_host_state_access(workspace_dir, "workspace_dir")
    safe_run_dir = _assert_no_host_state_access(run_dir, "run_dir")
    _assert_outside_dir(safe_run_dir, resolved_ws, "run_dir")
    ctx = _PublishCtx(resolved_ws, safe_run_dir, candidate_snapshot, fallback_snapshot, final, force_promote)
    _emit_receipt(ctx, "PREPARED", fallback_snapshot.tree_sha256, (0, False, False, None))
    restore_snapshot(resolved_ws, candidate_snapshot)
    if decisions is not None:
        _write_canonical_decisions(resolved_ws, decisions)
    expected_sha = compute_workspace_tree_sha256(resolved_ws)
    active_exec = PosixWorkspaceExecutor(run_dir=safe_run_dir) if executor is None else executor
    op_id = f"publish-{'final' if final else 'dev'}-{candidate_snapshot.tree_sha256[:12]}"
    res = active_exec.run_dev(resolved_ws, op_id, promote=force_promote, strict_promotion=True, final=final)
    return _finalize_publish(ctx, res, expected_sha)
