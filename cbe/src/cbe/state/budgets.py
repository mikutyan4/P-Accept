"""Thirteen-axis budget policy, orthogonal fork limits, and debug artifact exclusion."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cbe.contracts import ContractError, load_strict_yaml_config
from cbe.enums import ExecutionPurpose

_ALLOWED_OUTER_KEYS = frozenset(
    {
        "policy_version",
        "mode",
        "budgets",
        "confounder_promotion_min_high_tier_papers",
        "min_required_mdl_gain_bps",
    }
)
_ALLOWED_BUDGET_KEYS = frozenset(
    {
        "llm_cost_usd_probe",
        "llm_cost_usd_full",
        "max_extract_rounds",
        "max_clusters_tried",
        "max_draft_revisions",
        "max_test_expansion_forks",
        "max_scope_retreat_forks",
        "max_cohort_expansions",
        "max_setup_env_swaps",
        "s0_wall_clock_minutes",
        "max_sci_debug_retries",
        "max_debug_gpu_seconds",
        "max_power_topups",
        "max_split_probes",
        "probe_gpu_hours_cap",
        "cluster_wall_clock_hours",
        "full_scale_gpu_hours_cap",
        "max_router_rounds",
        "max_visibility_recoveries",
        "max_reopen_gate_4_5",
        "sealed_eval_invocations",
    }
)


@dataclass(frozen=True)
class OuterPolicy:
    """Validated outer-loop caps matching cbe_outer_policy.yaml."""

    mode: str = "interactive_scientist"
    max_extract_rounds: int = 2
    max_clusters_tried: int = 5
    max_draft_revisions: int = 2
    max_test_expansion_forks: int = 2
    max_scope_retreat_forks: int = 1
    max_cohort_expansions: int = 1
    max_setup_env_swaps: int = 2
    s0_wall_clock_minutes: int = 25
    max_sci_debug_retries: int = 2
    max_debug_gpu_seconds: int = 600
    max_power_topups: int = 1
    max_split_probes: int = 1
    probe_gpu_hours_cap: float = 4.0
    cluster_wall_clock_hours: float = 3.0
    full_scale_gpu_hours_cap: float = 40.0
    max_router_rounds: int = 2
    max_visibility_recoveries: int = 2
    max_reopen_gate_4_5: int = 1
    sealed_eval_invocations: int = 1
    llm_cost_usd_probe: float = 30.0
    llm_cost_usd_full: float = 100.0
    confounder_promotion_min_high_tier_papers: int = 3
    min_required_mdl_gain_bps: float = 0.05


@dataclass(frozen=True)
class ExecutionArtifactRef:
    """Immutable metadata for one sandboxed run checked before scientific admission."""

    artifact_sha256: str
    execution_purpose: ExecutionPurpose
    hard_validity_passed: bool
    eligible_for_scientific_use: bool


def _require_strict_int(raw_val: Any, field_name: str, *, min_value: int = 0) -> int:
    if isinstance(raw_val, bool) or not isinstance(raw_val, int):
        raise ContractError(f"Budget field {field_name!r} must be an integer, got {raw_val!r}.")
    if raw_val < min_value:
        raise ContractError(f"Budget field {field_name!r} must be >= {min_value}, got {raw_val}.")
    return raw_val


def _require_strict_float(raw_val: Any, field_name: str, *, min_value: float = 0.0) -> float:
    import math

    if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)) or not math.isfinite(float(raw_val)):
        raise ContractError(f"Budget field {field_name!r} must be a finite number, got {raw_val!r}.")
    if float(raw_val) < min_value:
        raise ContractError(f"Budget field {field_name!r} must be >= {min_value}, got {raw_val}.")
    return float(raw_val)


def load_outer_policy(path: Path) -> OuterPolicy:
    """Load and strictly validate cbe_outer_policy.yaml, rejecting unknown fields and coercion."""
    raw_cfg = load_strict_yaml_config(path, _ALLOWED_OUTER_KEYS, expected_version="cbe.outer_policy.v1")
    raw_budgets = raw_cfg.get("budgets") or {}
    if not isinstance(raw_budgets, Mapping):
        raise ContractError("outer policy 'budgets' must be a mapping.")
    unknown_budgets = sorted(set(raw_budgets.keys()) - _ALLOWED_BUDGET_KEYS)
    if unknown_budgets:
        raise ContractError(f"Unsupported budget key(s) in {path.name}: {unknown_budgets}")
    if "sealed_eval_invocations" in raw_budgets:
        sealed_cap = _require_strict_int(raw_budgets["sealed_eval_invocations"], "sealed_eval_invocations", min_value=1)
        if sealed_cap != 1:
            raise ContractError("sealed_eval_invocations is non-overridable and must equal 1.")
    float_fields = {"probe_gpu_hours_cap", "cluster_wall_clock_hours", "full_scale_gpu_hours_cap", "llm_cost_usd_probe", "llm_cost_usd_full"}
    policy_kwargs: dict[str, Any] = {
        "mode": str(raw_cfg.get("mode", "interactive_scientist")),
        "sealed_eval_invocations": 1,
        "confounder_promotion_min_high_tier_papers": _require_strict_int(raw_cfg.get("confounder_promotion_min_high_tier_papers", 3), "confounder_promotion_min_high_tier_papers", min_value=1),
        "min_required_mdl_gain_bps": _require_strict_float(raw_cfg.get("min_required_mdl_gain_bps", 0.05), "min_required_mdl_gain_bps", min_value=0.0),
    }
    for key in _ALLOWED_BUDGET_KEYS - {"sealed_eval_invocations"}:
        if key in raw_budgets:
            policy_kwargs[key] = _require_strict_float(raw_budgets[key], key) if key in float_fields else _require_strict_int(raw_budgets[key], key)
    return OuterPolicy(**policy_kwargs)


def check_fork_budget(cluster_counters: Mapping[str, Any], fork_kind: str, policy: OuterPolicy) -> None:
    """Enforce orthogonal outer fork caps across Gate 1.5, Gate 4.5, and reopen."""
    if fork_kind == "test_expansion":
        used = int(cluster_counters.get("test_expansion_forks_used", 0))
        if used >= policy.max_test_expansion_forks:
            raise ContractError(f"test_expansion fork budget exhausted ({used} >= {policy.max_test_expansion_forks}).")
        return
    if fork_kind == "scope_retreat":
        used = int(cluster_counters.get("scope_retreat_forks_used", 0))
        if used >= policy.max_scope_retreat_forks:
            raise ContractError(f"scope_retreat fork budget exhausted ({used} >= {policy.max_scope_retreat_forks}).")
        return
    raise ContractError(f"Unknown fork_kind: {fork_kind!r}")


@dataclass(frozen=True)
class ResourceSpend:
    """Cumulative expenditure snapshot checked against OuterPolicy limits."""

    usd_spent: float
    gpu_hours_spent: float
    debug_gpu_seconds_spent: float


def check_resource_expenditure(
    spend: ResourceSpend,
    policy: OuterPolicy,
    *,
    is_full_scale: bool = False,
) -> list[str]:
    """Return exhausted budget dimensions across USD, GPU-hour, and debug-second caps."""
    usd_cap = policy.llm_cost_usd_full if is_full_scale else policy.llm_cost_usd_probe
    gpu_cap = policy.full_scale_gpu_hours_cap if is_full_scale else policy.probe_gpu_hours_cap
    exhausted: list[str] = []
    if spend.usd_spent > usd_cap:
        exhausted.append("llm_cost_usd")
    if spend.gpu_hours_spent > gpu_cap:
        exhausted.append("gpu_hours")
    if spend.debug_gpu_seconds_spent > policy.max_debug_gpu_seconds:
        exhausted.append("debug_gpu_seconds")
    return exhausted


def admissible_scientific_artifacts(
    records: Sequence[ExecutionArtifactRef],
) -> list[ExecutionArtifactRef]:
    """Mechanically exclude DEBUG outputs from every scientific aggregation path."""
    return [
        rec
        for rec in records
        if rec.execution_purpose is not ExecutionPurpose.DEBUG
        and rec.eligible_for_scientific_use
        and rec.hard_validity_passed
    ]
