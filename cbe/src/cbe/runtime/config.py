"""Strict runtime configuration loading, workspace budget parsing, and exit receipts."""

from __future__ import annotations

import importlib.resources
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cbe.contracts import ContractError, IsolationViolationError, load_strict_yaml_config
from cbe.state.store import atomic_write_json

RUNTIME_POLICY_VERSION = "cbe.runtime.v1"
_HARD_MAX_SEALED_LINEAGES = 3
_DEFAULT_SEALED_REGISTRY_DIR = "~/.local/state/cbe/lineage_registry"

_ALLOWED_TOP_KEYS = frozenset(
    {"policy_version", "accounting", "unattended", "aris", "campaign", "sealed_registry_dir"}
)
_ALLOWED_ACCOUNTING_KEYS = frozenset(
    {
        "max_tokens_total",
        "require_metered_execution",
        "reserve_final_evaluation",
        "reopen_probe_usd_subcap",
        "reopen_probe_gpu_hours_subcap",
    }
)
_ALLOWED_UNATTENDED_KEYS = frozenset(
    {"enabled", "authorization_id", "checkpoint_timeout_seconds", "checkpoints"}
)
_ALLOWED_CHECKPOINT_IDS = frozenset({"H1", "H2", "H3", "H4"})
_ALLOWED_CHECKPOINT_KEYS = frozenset(
    {"on_timeout", "dwell_seconds", "require_explicit_sealed_authorization"}
)
_ALLOWED_ARIS_KEYS = frozenset({"auto_install", "offline", "cache_dir", "aris_lock_path"})
_ALLOWED_CAMPAIGN_KEYS = frozenset(
    {
        "enabled",
        "target_p_accept",
        "max_sealed_lineages",
        "allow_extended_lineages",
        "max_lineages_started",
    }
)
_ALLOWED_WORKSPACE_BUDGET_KEYS = frozenset(
    {
        "llm_tokens",
        "cgroup_compute_cap",
        "wall_sec_cap",
        "usd_cap",
        "c_lab_cap",
        "max_promotions",
        "promotion_cooldown",
    }
)
_ALLOWED_WORKSPACE_ENGINES = frozenset({"auto", "falsify"})
_ALLOWED_FALSIFIER_MODES = frozenset({"same-model", "cross-model", "off"})
_LEGAL_CHECKPOINT_ACTIONS: dict[str, frozenset[str]] = {
    "H1": frozenset({"hold_park", "proceed", "abort"}),
    "H2": frozenset({"hold_park", "scale_up", "stop_as_diagnostic_note"}),
    "H3": frozenset({"hold_park", "stop_as_diagnostic_note", "archive"}),
    "H4": frozenset({"hold_park", "approve_sealed_evaluate", "abort"}),
}


@dataclass(frozen=True)
class AccountingPolicy:
    """Token and incremental reopen-budget limits complementing OuterPolicy."""

    max_tokens_total: int | None = None
    require_metered_execution: bool = True
    reserve_final_evaluation: bool = True
    reopen_probe_usd_subcap: float = 10.0
    reopen_probe_gpu_hours_subcap: float = 1.0


@dataclass(frozen=True)
class CheckpointRule:
    """Timeout rule for one human checkpoint (H1-H4)."""

    on_timeout: str = "hold_park"
    dwell_seconds: int = 0
    require_explicit_sealed_authorization: bool = False


@dataclass(frozen=True)
class UnattendedPolicy:
    """Asymmetric standing-authorization policy for unattended runs."""

    enabled: bool = False
    authorization_id: str = "default-unattended"
    checkpoint_timeout_seconds: int = 300
    h1: CheckpointRule = field(default_factory=lambda: CheckpointRule("proceed"))
    h2: CheckpointRule = field(default_factory=lambda: CheckpointRule("scale_up"))
    h3: CheckpointRule = field(default_factory=lambda: CheckpointRule("archive"))
    h4: CheckpointRule = field(default_factory=lambda: CheckpointRule("hold_park", 0, True))


@dataclass(frozen=True)
class ArisBootstrapPolicy:
    """External MIT ARIS discovery and install flags."""

    auto_install: bool = False
    offline: bool = False
    cache_dir: str | None = None
    aris_lock_path: str | None = None


@dataclass(frozen=True)
class CampaignPolicy:
    """Optional multi-lineage campaign stop settings (default max_sealed_lineages=1)."""

    enabled: bool = False
    target_p_accept: float | None = 0.75
    max_sealed_lineages: int = 1
    allow_extended_lineages: bool = False
    max_lineages_started: int = 5


@dataclass(frozen=True)
class RuntimeConfig:
    """Top-level validated runtime configuration loaded from cbe_runtime.yaml."""

    policy_version: str = RUNTIME_POLICY_VERSION
    accounting: AccountingPolicy = field(default_factory=AccountingPolicy)
    unattended: UnattendedPolicy = field(default_factory=UnattendedPolicy)
    aris: ArisBootstrapPolicy = field(default_factory=ArisBootstrapPolicy)
    campaign: CampaignPolicy = field(default_factory=CampaignPolicy)
    sealed_registry_dir: str = _DEFAULT_SEALED_REGISTRY_DIR


@dataclass(frozen=True)
class WorkspaceBudget:
    """Optional workspace budget.json tightening caps including extended lab/promotion keys."""

    llm_tokens: int | None = None
    cgroup_compute_cap: float | None = None
    wall_sec_cap: float | None = None
    usd_cap: float | None = None
    c_lab_cap: float | None = None
    max_promotions: int | None = None
    promotion_cooldown: float | None = None


@dataclass(frozen=True)
class FalsificationConfig:
    """Validated runtime options for the CBE v1 workspace engine."""

    engine: str = "auto"
    falsifier_mode: str = "same-model"
    critic_model: str | None = None
    max_falsifier_rounds: int = 1
    wave_budget: int = 2
    wave_max_explore_frac: float = 0.75
    holdout_fraction: float = 0.20
    alpha: float = 0.05
    rollback_on_fail: bool = True
    workspace_final: bool = False


@dataclass(frozen=True)
class ResearchTaskSpec:
    """Versioned task descriptor pinning data, baseline, metric, and execution scope."""

    task_id: str
    repo_commit: str
    data_manifest: str
    baseline_entry: str
    primary_metric: str
    metric_direction: str
    baseline_tolerance: float = 0.0
    intervention_schema: tuple[str, ...] = ()
    replication_split: str = ""
    metric_parser: str = ""
    allowed_execution_paths: tuple[str, ...] = ()


def _require_bool(raw_val: Any, field_name: str) -> bool:
    if not isinstance(raw_val, bool):
        raise ContractError(f"Runtime field {field_name!r} must be a boolean, got {raw_val!r}.")
    return raw_val


def _require_int(raw_val: Any, field_name: str, *, min_value: int = 0) -> int:
    if isinstance(raw_val, bool) or not isinstance(raw_val, int):
        raise ContractError(f"Runtime field {field_name!r} must be an integer, got {raw_val!r}.")
    if raw_val < min_value:
        raise ContractError(f"Runtime field {field_name!r} must be >= {min_value}, got {raw_val}.")
    return raw_val


def _require_float(raw_val: Any, field_name: str, *, min_value: float = 0.0) -> float:
    if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
        raise ContractError(f"Runtime field {field_name!r} must be a finite number, got {raw_val!r}.")
    numeric = float(raw_val)
    if not math.isfinite(numeric) or numeric < min_value:
        raise ContractError(f"Runtime field {field_name!r} must be finite and >= {min_value}, got {raw_val!r}.")
    return numeric


def _require_unit_float(
    raw_val: Any,
    field_name: str,
    bounds: tuple[float, float],
    *,
    inclusive: tuple[bool, bool] = (True, True),
) -> float:
    numeric = _require_float(raw_val, field_name, min_value=bounds[0])
    low_ok = numeric >= bounds[0] if inclusive[0] else numeric > bounds[0]
    high_ok = numeric <= bounds[1] if inclusive[1] else numeric < bounds[1]
    if not (low_ok and high_ok):
        left = "[" if inclusive[0] else "("
        right = "]" if inclusive[1] else ")"
        raise ContractError(f"Runtime field {field_name!r} must be in {left}{bounds[0]}, {bounds[1]}{right}, got {raw_val!r}.")
    return numeric


def _require_optional_str(raw_val: Any, field_name: str) -> str | None:
    if raw_val is None:
        return None
    if not isinstance(raw_val, str) or not raw_val.strip():
        raise ContractError(f"Runtime field {field_name!r} must be a non-empty string or null.")
    return raw_val.strip()


def _require_section(raw_cfg: Mapping[str, Any], name: str, allowed: frozenset[str]) -> dict[str, Any]:
    section = raw_cfg.get(name)
    if section is None:
        return {}
    if not isinstance(section, Mapping):
        raise ContractError(f"Runtime section {name!r} must be a mapping.")
    unknown = sorted(set(section.keys()) - allowed)
    if unknown:
        raise ContractError(f"Unsupported key(s) in runtime.{name}: {unknown}")
    return dict(section)


def _parse_accounting(raw_section: Mapping[str, Any]) -> AccountingPolicy:
    defaults = AccountingPolicy()
    raw_tokens = raw_section.get("max_tokens_total", defaults.max_tokens_total)
    max_tokens = None if raw_tokens is None else _require_int(raw_tokens, "accounting.max_tokens_total", min_value=1)
    return AccountingPolicy(
        max_tokens_total=max_tokens,
        require_metered_execution=_require_bool(raw_section.get("require_metered_execution", defaults.require_metered_execution), "accounting.require_metered_execution"),
        reserve_final_evaluation=_require_bool(raw_section.get("reserve_final_evaluation", defaults.reserve_final_evaluation), "accounting.reserve_final_evaluation"),
        reopen_probe_usd_subcap=_require_float(raw_section.get("reopen_probe_usd_subcap", defaults.reopen_probe_usd_subcap), "accounting.reopen_probe_usd_subcap"),
        reopen_probe_gpu_hours_subcap=_require_float(raw_section.get("reopen_probe_gpu_hours_subcap", defaults.reopen_probe_gpu_hours_subcap), "accounting.reopen_probe_gpu_hours_subcap"),
    )


def _parse_checkpoint_rule(name: str, raw_val: Any, default_rule: CheckpointRule) -> CheckpointRule:
    if raw_val is None:
        return default_rule
    if not isinstance(raw_val, Mapping):
        raise ContractError(f"Runtime section unattended.checkpoints.{name} must be a mapping.")
    unknown = sorted(set(raw_val.keys()) - _ALLOWED_CHECKPOINT_KEYS)
    if unknown:
        raise ContractError(f"Unsupported key(s) in runtime.unattended.checkpoints.{name}: {unknown}")
    action = raw_val.get("on_timeout", default_rule.on_timeout)
    if not isinstance(action, str) or action not in _LEGAL_CHECKPOINT_ACTIONS[name]:
        raise ContractError(f"Illegal action {action!r} for unattended.checkpoints.{name}.on_timeout.")
    dwell = _require_int(raw_val.get("dwell_seconds", default_rule.dwell_seconds), f"unattended.checkpoints.{name}.dwell_seconds")
    req_auth = _require_bool(
        raw_val.get("require_explicit_sealed_authorization", default_rule.require_explicit_sealed_authorization),
        f"unattended.checkpoints.{name}.require_explicit_sealed_authorization",
    )
    if name == "H4" and action == "approve_sealed_evaluate" and not req_auth:
        raise ContractError("unattended.checkpoints.H4 approve_sealed_evaluate requires require_explicit_sealed_authorization=true.")
    return CheckpointRule(on_timeout=action, dwell_seconds=dwell, require_explicit_sealed_authorization=req_auth)


def _parse_unattended(raw_section: Mapping[str, Any]) -> UnattendedPolicy:
    defaults = UnattendedPolicy()
    auth_id = raw_section.get("authorization_id", defaults.authorization_id)
    if not isinstance(auth_id, str):
        raise ContractError("Runtime field 'unattended.authorization_id' must be a string.")
    enabled = _require_bool(raw_section.get("enabled", defaults.enabled), "unattended.enabled")
    if enabled and not auth_id.strip():
        raise ContractError("unattended.authorization_id is required when unattended.enabled is true.")
    timeout_sec = _require_int(raw_section.get("checkpoint_timeout_seconds", defaults.checkpoint_timeout_seconds), "unattended.checkpoint_timeout_seconds")
    checkpoints = _require_section(raw_section, "checkpoints", _ALLOWED_CHECKPOINT_IDS)
    return UnattendedPolicy(
        enabled=enabled,
        authorization_id=auth_id.strip(),
        checkpoint_timeout_seconds=timeout_sec,
        h1=_parse_checkpoint_rule("H1", checkpoints.get("H1"), defaults.h1),
        h2=_parse_checkpoint_rule("H2", checkpoints.get("H2"), defaults.h2),
        h3=_parse_checkpoint_rule("H3", checkpoints.get("H3"), defaults.h3),
        h4=_parse_checkpoint_rule("H4", checkpoints.get("H4"), defaults.h4),
    )


def _parse_aris(raw_section: Mapping[str, Any]) -> ArisBootstrapPolicy:
    defaults = ArisBootstrapPolicy()
    return ArisBootstrapPolicy(
        auto_install=_require_bool(raw_section.get("auto_install", defaults.auto_install), "aris.auto_install"),
        offline=_require_bool(raw_section.get("offline", defaults.offline), "aris.offline"),
        cache_dir=_require_optional_str(raw_section.get("cache_dir"), "aris.cache_dir"),
        aris_lock_path=_require_optional_str(raw_section.get("aris_lock_path"), "aris.aris_lock_path"),
    )


def _parse_campaign(raw_section: Mapping[str, Any]) -> CampaignPolicy:
    defaults = CampaignPolicy()
    enabled = _require_bool(raw_section.get("enabled", defaults.enabled), "campaign.enabled")
    max_lineages = _require_int(raw_section.get("max_sealed_lineages", defaults.max_sealed_lineages), "campaign.max_sealed_lineages", min_value=1)
    allow_extended = _require_bool(raw_section.get("allow_extended_lineages", defaults.allow_extended_lineages), "campaign.allow_extended_lineages")
    if max_lineages > _HARD_MAX_SEALED_LINEAGES and not allow_extended:
        raise ContractError(f"campaign.max_sealed_lineages={max_lineages} exceeds hard cap {_HARD_MAX_SEALED_LINEAGES} without allow_extended_lineages=true.")
    max_started = _require_int(raw_section.get("max_lineages_started", defaults.max_lineages_started), "campaign.max_lineages_started", min_value=max_lineages)
    raw_target = raw_section.get("target_p_accept", defaults.target_p_accept)
    target = None if raw_target is None else _require_float(raw_target, "campaign.target_p_accept", min_value=0.0)
    if target is not None and not (0.0 < target <= 1.0):
        raise ContractError(f"campaign.target_p_accept must be in (0, 1], got {target}.")
    return CampaignPolicy(enabled, target, max_lineages, allow_extended, max_started)


def load_runtime_config(path: Path) -> RuntimeConfig:
    """Strictly load and validate cbe_runtime.yaml without silent coercion."""
    raw_cfg = load_strict_yaml_config(path, _ALLOWED_TOP_KEYS, expected_version=RUNTIME_POLICY_VERSION)
    registry_dir = raw_cfg.get("sealed_registry_dir", _DEFAULT_SEALED_REGISTRY_DIR)
    if not isinstance(registry_dir, str) or not registry_dir.strip():
        raise ContractError("Runtime field 'sealed_registry_dir' must be a non-empty string.")
    return RuntimeConfig(
        policy_version=RUNTIME_POLICY_VERSION,
        accounting=_parse_accounting(_require_section(raw_cfg, "accounting", _ALLOWED_ACCOUNTING_KEYS)),
        unattended=_parse_unattended(_require_section(raw_cfg, "unattended", _ALLOWED_UNATTENDED_KEYS)),
        aris=_parse_aris(_require_section(raw_cfg, "aris", _ALLOWED_ARIS_KEYS)),
        campaign=_parse_campaign(_require_section(raw_cfg, "campaign", _ALLOWED_CAMPAIGN_KEYS)),
        sealed_registry_dir=registry_dir.strip(),
    )


def _resolve_config_resource(filename: str) -> Path:
    try:
        pkg_entry = importlib.resources.files("cbe.configs").joinpath(filename)
        pkg_path = Path(str(pkg_entry))
        if pkg_path.is_file():
            return pkg_path
    except (ModuleNotFoundError, TypeError, ValueError):
        pass
    repo_fallback = Path(__file__).resolve().parents[3] / "configs" / filename
    if repo_fallback.is_file():
        return repo_fallback
    raise ContractError(f"Bundled CBE config resource not found: {filename}")


def load_default_runtime_config() -> RuntimeConfig:
    """Load packaged cbe_runtime.yaml with repository fallback for editable layouts."""
    return load_runtime_config(_resolve_config_resource("cbe_runtime.yaml"))


def resolve_default_aris_lock_path() -> Path:
    """Resolve packaged aris.lock.json with repository fallback for editable layouts."""
    return _resolve_config_resource("aris.lock.json")


def _optional_int(raw_doc: Mapping[str, Any], key: str, *, min_value: int = 0) -> int | None:
    raw_val = raw_doc.get(key)
    return None if raw_val is None else _require_int(raw_val, f"budget.{key}", min_value=min_value)


def _optional_float(raw_doc: Mapping[str, Any], key: str) -> float | None:
    raw_val = raw_doc.get(key)
    return None if raw_val is None else _require_float(raw_val, f"budget.{key}")


def load_workspace_budget(workspace_dir: Path) -> WorkspaceBudget | None:
    """Parse /workspace/budget.json strictly when present; return None if absent."""
    budget_path = workspace_dir / "budget.json"
    if not budget_path.is_file():
        return None
    try:
        raw_doc = json.loads(budget_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ContractError(f"Malformed workspace budget.json at {budget_path}: {exc}") from exc
    if not isinstance(raw_doc, Mapping):
        raise ContractError(f"Workspace budget.json at {budget_path} must be a JSON object.")
    unknown = sorted(set(raw_doc.keys()) - _ALLOWED_WORKSPACE_BUDGET_KEYS)
    if unknown:
        raise ContractError(f"Unsupported key(s) in {budget_path.name}: {unknown}")
    raw_cooldown = raw_doc.get("promotion_cooldown")
    cooldown = None if raw_cooldown is None else _require_unit_float(raw_cooldown, "budget.promotion_cooldown", (0.0, 1.0))
    return WorkspaceBudget(
        llm_tokens=_optional_int(raw_doc, "llm_tokens"),
        cgroup_compute_cap=_optional_float(raw_doc, "cgroup_compute_cap"),
        wall_sec_cap=_optional_float(raw_doc, "wall_sec_cap"),
        usd_cap=_optional_float(raw_doc, "usd_cap"),
        c_lab_cap=_optional_float(raw_doc, "c_lab_cap"),
        max_promotions=_optional_int(raw_doc, "max_promotions", min_value=1),
        promotion_cooldown=cooldown,
    )


def _validate_falsification_attribution(
    falsifier_mode: str,
    critic_model: str | None,
    solver_model: str | None,
) -> None:
    solver_norm = (solver_model or "").strip()
    if falsifier_mode == "same-model" and critic_model is not None and critic_model != solver_norm:
        raise ContractError(
            f"CONFIG_ATTRIBUTION_CONFLICT: same-model falsifier_mode rejects critic_model={critic_model!r} "
            f"differing from solver_model={solver_model!r}."
        )
    if falsifier_mode == "cross-model" and not critic_model:
        raise ContractError("cross-model falsifier_mode requires --critic-model.")


def _validate_falsification_scalar_bounds(cfg: FalsificationConfig) -> None:
    if cfg.engine not in _ALLOWED_WORKSPACE_ENGINES:
        raise ContractError(f"Unsupported workspace engine {cfg.engine!r}; expected one of {sorted(_ALLOWED_WORKSPACE_ENGINES)}.")
    if cfg.falsifier_mode not in _ALLOWED_FALSIFIER_MODES:
        raise ContractError(
            f"Unsupported falsifier_mode {cfg.falsifier_mode!r}; expected one of {sorted(_ALLOWED_FALSIFIER_MODES)}."
        )
    rounds = _require_int(cfg.max_falsifier_rounds, "falsification.max_falsifier_rounds", min_value=0)
    if rounds > 2:
        raise ContractError(f"Runtime field 'falsification.max_falsifier_rounds' must be <= 2, got {rounds}.")
    _require_int(cfg.wave_budget, "falsification.wave_budget", min_value=1)
    _require_unit_float(cfg.wave_max_explore_frac, "falsification.wave_max_explore_frac", (0.0, 1.0), inclusive=(False, False))
    _require_unit_float(cfg.holdout_fraction, "falsification.holdout_fraction", (0.0, 0.5), inclusive=(False, True))
    _require_unit_float(cfg.alpha, "falsification.alpha", (0.0, 0.5), inclusive=(False, False))
    _require_bool(cfg.rollback_on_fail, "falsification.rollback_on_fail")
    _require_bool(cfg.workspace_final, "falsification.workspace_final")


def validate_falsification_config(
    cfg: FalsificationConfig,
    *,
    solver_model: str | None = None,
    benchmark_sealed: bool = False,
) -> FalsificationConfig:
    """Validate FalsificationConfig bounds, attribution guardrail, and sealed rollback invariant."""
    _validate_falsification_scalar_bounds(cfg)
    critic = _require_optional_str(cfg.critic_model, "falsification.critic_model")
    _validate_falsification_attribution(cfg.falsifier_mode, critic, solver_model)
    if benchmark_sealed and not cfg.rollback_on_fail:
        raise IsolationViolationError("benchmark_sealed runs require rollback_on_fail=True.")
    return FalsificationConfig(
        engine=cfg.engine,
        falsifier_mode=cfg.falsifier_mode,
        critic_model=critic,
        max_falsifier_rounds=cfg.max_falsifier_rounds,
        wave_budget=cfg.wave_budget,
        wave_max_explore_frac=cfg.wave_max_explore_frac,
        holdout_fraction=cfg.holdout_fraction,
        alpha=cfg.alpha,
        rollback_on_fail=cfg.rollback_on_fail,
        workspace_final=cfg.workspace_final,
    )


def write_exit_status(
    run_dir: Path,
    exit_code: int,
    reason: str,
    details: Mapping[str, Any] | None = None,
    *,
    event_seq: int | None = None,
) -> Path:
    """Atomically persist <run_dir>/runtime/exit_status.json for unambiguous resume."""
    validated_code = _require_int(exit_code, "exit_code", min_value=0)
    if not isinstance(reason, str) or not reason.strip():
        raise ContractError("Exit status reason must be a non-empty string.")
    target = run_dir / "runtime" / "exit_status.json"
    payload: dict[str, Any] = {
        "exit_code": validated_code,
        "reason": reason.strip(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "details": dict(details) if details is not None else {},
    }
    if event_seq is not None:
        payload["event_seq"] = _require_int(event_seq, "event_seq", min_value=0)
    atomic_write_json(target, payload)
    return target
