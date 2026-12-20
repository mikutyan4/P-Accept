"""S0 flight-check, Gate A/B routing, BPS AST+BIC MDL, Y_new interval lock, and M2M."""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from p_accept.proposal_gate import canonical_json_sha256

from cbe.contracts import ContractError
from cbe.enums import GateB

_ALLOWED_S0_EXACT_NAMES = frozenset(
    {".env", "paths.toml", "paths.ini", "paths.yaml", "paths.yml", "env.yaml", "env.yml", "uv.lock", "poetry.lock", "requirements.txt"}
)
_ALLOWED_S0_DIFF_KEYS = frozenset(
    {"data_dir", "cache_dir", "output_dir", "checkpoint_dir", "cuda_visible_devices", "hf_home", "torch_home", "tmp_dir", "num_workers", "device"}
)
_OPERATOR_LEAK_RE = re.compile(
    r"(?:\bproposed\s+operator\b|\boperator_id\b|\bm2m_lock\b|\bt_placebo\b|"
    r"\bT_[a-zA-Z0-9_]+\b|"
    r"\bpropos(?:e|ed|ing)\b.{0,40}\b(?:operator|module|architecture|loss|algorithm)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class S0FlightCheckInput:
    """Zero-science-diff baseline reproduction record before S7_OBSERVE."""

    changed_paths: tuple[str, ...]
    baseline_target: float
    observed_baseline: float
    repro_tolerance: float
    elapsed_minutes: float
    wall_clock_cap_minutes: float
    changed_config_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class GateAReport:
    """Split hard experimental validity from statistical precision."""

    hard_checks: Mapping[str, bool]
    precision_checks: Mapping[str, bool]

    @property
    def hard_validity_passed(self) -> bool:
        return bool(self.hard_checks) and all(self.hard_checks.values())

    @property
    def precision_passed(self) -> bool:
        return bool(self.precision_checks) and all(self.precision_checks.values())


@dataclass(frozen=True)
class ObservationOutcome:
    """Numeric summary evaluated deterministically by Gate B."""

    compatible_hypotheses: frozenset[str]
    measured_effect: float
    contract_delta: float
    confounder_resolved: bool = False
    clean_disconfirmation: bool = False
    confounders_excluded: bool = False
    replication_passed: bool = False
    replication_independent: bool = False


@dataclass(frozen=True)
class MdlModelSpec:
    """Executable predictor scored strictly on held-out Bits-per-Sample MDL."""

    model_id: str
    predictor_source: str
    k_params: int
    holdout_sum_nll_nats: float
    n_train_samples: int
    n_holdout_samples: int
    sigma_ast_alphabet: int = 32
    split_digest: str = "default"


@dataclass(frozen=True)
class MdlScore:
    """Dimensionally consistent Bits-per-Sample MDL breakdown."""

    model_id: str
    ast_nodes: int
    complexity_bits: float
    data_codelength_bits: float
    total_mdl_bits_per_sample: float
    raw_bps: float | None = None
    split_digest: str = "default"
    sigma_ast_alphabet: int = 32


@dataclass(frozen=True)
class YNewEvaluation:
    """Interval-based blind Y_new check supporting negative sign_flip predictions."""

    ci95_low: float
    ci95_high: float
    m_star_region: tuple[float, float]
    h1_region: tuple[float, float]
    delta_new: float
    gate15_h2_region: tuple[float, float] | None = None


@dataclass(frozen=True)
class M2MOperatorSpec:
    """Candidate method operator vetted at S9_5_M2M_PREP before Gate 4.5."""

    structural_operators_added: int
    bounded_scalar_params_added: int
    complexity_tier: str
    placebo_matched_compute_and_params: bool
    severed_causal_path: str
    mdl_beats_simpler_models: bool = False
    pi_multi_component_waiver: bool = False


def _is_allowed_s0_path(rel_path: str) -> bool:
    file_name = Path(rel_path).name.lower()
    return file_name in _ALLOWED_S0_EXACT_NAMES or file_name.startswith(".env.")


def evaluate_s0_flight_check(check: S0FlightCheckInput) -> tuple[bool, str]:
    """Verify S0 edited only env/path files & allowed keys and reproduced baseline."""
    if not all(
        math.isfinite(val)
        for val in (
            check.baseline_target,
            check.observed_baseline,
            check.repro_tolerance,
            check.elapsed_minutes,
            check.wall_clock_cap_minutes,
        )
    ):
        return False, "non_finite_s0_parameter"
    if check.repro_tolerance < 0 or check.elapsed_minutes < 0 or check.wall_clock_cap_minutes <= 0:
        return False, "invalid_s0_bounds"
    for rel_path in check.changed_paths:
        if not _is_allowed_s0_path(rel_path):
            return False, f"non_env_code_diff:{rel_path}"
    for cfg_key in check.changed_config_keys:
        if cfg_key.strip().lower() not in _ALLOWED_S0_DIFF_KEYS:
            return False, f"scientific_config_key_diff:{cfg_key}"
    if check.elapsed_minutes > check.wall_clock_cap_minutes:
        return False, "s0_wall_clock_exceeded"
    if abs(check.observed_baseline - check.baseline_target) > check.repro_tolerance:
        return False, "baseline_repro_mismatch"
    return True, "flight_ok"


def classify_gate_b(validity: GateAReport, outcome: ObservationOutcome) -> tuple[GateB, bool]:
    """Classify one of six Gate B states plus sub_delta_positive without hijacking AMBIGUOUS."""
    if not math.isfinite(outcome.measured_effect) or not math.isfinite(outcome.contract_delta) or outcome.contract_delta <= 0:
        raise ContractError("Gate B requires finite measured_effect and positive finite contract_delta.")
    if not validity.hard_validity_passed:
        return GateB.INVALID, False
    if not validity.precision_passed:
        return GateB.UNDERPOWERED, False
    if outcome.confounder_resolved:
        return GateB.RESOLVED, False
    if outcome.clean_disconfirmation:
        if 0.0 < outcome.measured_effect < outcome.contract_delta:
            raise ContractError("Contradictory clean_disconfirmation=True on positive sub-delta effect.")
        return GateB.DISCONFIRMED, False
    only_h2_clean = outcome.compatible_hypotheses == frozenset({"H2"}) and outcome.confounders_excluded
    if only_h2_clean and 0.0 < outcome.measured_effect < outcome.contract_delta:
        return GateB.PERSISTENT, True
    if (
        only_h2_clean
        and outcome.measured_effect >= outcome.contract_delta
        and outcome.replication_passed
        and outcome.replication_independent
    ):
        return GateB.PERSISTENT, False
    return GateB.AMBIGUOUS, False


def compute_ast_bic_complexity_bits(
    predictor_source: str,
    k_params: int,
    n_train_samples: int,
    sigma_ast_alphabet: int = 32,
) -> tuple[int, float]:
    """Compute deterministic predictor complexity = AST_nodes * log2(sigma) + 0.5 * k * log2(N)."""
    if k_params < 0 or n_train_samples < 2 or sigma_ast_alphabet < 2:
        raise ContractError("MDL complexity requires k_params>=0, n_train>=2, sigma_ast>=2.")
    tree = ast.parse(predictor_source)
    ast_nodes = sum(1 for _ in ast.walk(tree))
    complexity_bits = ast_nodes * math.log2(sigma_ast_alphabet) + 0.5 * k_params * math.log2(n_train_samples)
    return ast_nodes, round(complexity_bits, 4)


def score_bps_mdl(model: MdlModelSpec) -> MdlScore:
    """Compute strictly dimensionally consistent Bits-per-Sample MDL."""
    if model.n_holdout_samples <= 0 or not math.isfinite(model.holdout_sum_nll_nats):
        raise ContractError("MDL scoring requires positive n_holdout_samples and finite sum NLL.")
    ast_nodes, complexity_bits = compute_ast_bic_complexity_bits(
        model.predictor_source,
        model.k_params,
        model.n_train_samples,
        model.sigma_ast_alphabet,
    )
    data_bits = model.holdout_sum_nll_nats / math.log(2.0)
    raw_bps = (complexity_bits + data_bits) / model.n_holdout_samples
    return MdlScore(
        model_id=model.model_id,
        ast_nodes=ast_nodes,
        complexity_bits=complexity_bits,
        data_codelength_bits=round(data_bits, 4),
        total_mdl_bits_per_sample=round(raw_bps, 4),
        raw_bps=raw_bps,
        split_digest=model.split_digest,
        sigma_ast_alphabet=model.sigma_ast_alphabet,
    )


def _score_precision_bps(score: MdlScore) -> float:
    return score.raw_bps if score.raw_bps is not None else score.total_mdl_bits_per_sample


def compare_mdl_models(
    scores: Sequence[MdlScore],
    min_required_gain_bps: float,
) -> dict[str, Any]:
    """Require M2 mechanism to beat ALL simpler baselines (M0 by >= threshold AND M2 < M1)."""
    if len(scores) < 2:
        raise ContractError("MDL comparison requires at least one baseline and one candidate model.")
    splits = {entry.split_digest for entry in scores}
    alphabets = {entry.sigma_ast_alphabet for entry in scores}
    if len(splits) > 1 or len(alphabets) > 1:
        raise ContractError("MDL comparison requires identical split_digest and sigma_ast_alphabet across models.")
    baseline_score = scores[0]
    candidate_score = scores[-1]
    simpler_scores = scores[:-1]
    best_simpler = min(simpler_scores, key=lambda entry: (_score_precision_bps(entry), entry.complexity_bits))
    winner = min(scores, key=lambda entry: (_score_precision_bps(entry), entry.complexity_bits))
    gain_vs_m0 = _score_precision_bps(baseline_score) - _score_precision_bps(candidate_score)
    beats_all_simpler = _score_precision_bps(candidate_score) < _score_precision_bps(best_simpler)
    passed = (
        winner.model_id == candidate_score.model_id
        and beats_all_simpler
        and gain_vs_m0 >= min_required_gain_bps
    )
    return {
        "baseline_id": baseline_score.model_id,
        "best_simpler_id": best_simpler.model_id,
        "selected_model_id": winner.model_id,
        "mdl_gain_bps": round(gain_vs_m0, 4),
        "gain_vs_best_simpler_bps": round(_score_precision_bps(best_simpler) - _score_precision_bps(candidate_score), 4),
        "passed": passed,
    }


def _validate_interval(interval: tuple[float, float], label: str) -> None:
    if not (math.isfinite(interval[0]) and math.isfinite(interval[1])) or interval[0] > interval[1]:
        raise ContractError(f"Invalid interval {label}: {interval!r} must be finite with low <= high.")


def _interval_subset(inner: tuple[float, float], outer: tuple[float, float]) -> bool:
    return outer[0] <= inner[0] and inner[1] <= outer[1]


def _interval_separation(first: tuple[float, float], second: tuple[float, float]) -> float:
    if first[1] < second[0]:
        return second[0] - first[1]
    if second[1] < first[0]:
        return first[0] - second[1]
    return 0.0


def evaluate_y_new_interval(evaluation: YNewEvaluation) -> dict[str, Any]:
    """Evaluate interval-based Y_new acceptance; missing Track A registration forces Track B."""
    ci_interval = (evaluation.ci95_low, evaluation.ci95_high)
    _validate_interval(ci_interval, "ci95")
    _validate_interval(evaluation.m_star_region, "m_star_region")
    _validate_interval(evaluation.h1_region, "h1_region")
    if not math.isfinite(evaluation.delta_new) or evaluation.delta_new <= 0:
        raise ContractError("delta_new must be positive and finite.")
    if evaluation.gate15_h2_region is not None:
        _validate_interval(evaluation.gate15_h2_region, "gate15_h2_region")
    inside_m_star = _interval_subset(ci_interval, evaluation.m_star_region)
    separation = _interval_separation(ci_interval, evaluation.h1_region)
    disjoint_from_h1 = separation > 0.0
    clears_delta_new = separation >= evaluation.delta_new
    track_a_ok = (
        False
        if evaluation.gate15_h2_region is None
        else _interval_subset(evaluation.m_star_region, evaluation.gate15_h2_region)
    )
    return {
        "passed": inside_m_star and disjoint_from_h1 and clears_delta_new,
        "inside_m_star": inside_m_star,
        "disjoint_from_h1": disjoint_from_h1,
        "min_boundary_separation": round(separation, 4),
        "track_a_subset_ok": track_a_ok,
    }


def commit_y_new_spec(spec_payload: Mapping[str, Any]) -> str:
    """Return pre-execution SHA-256 commitment digest locking Y_new predictions."""
    return canonical_json_sha256(dict(spec_payload))


def validate_m2m_operator(spec: M2MOperatorSpec) -> list[str]:
    """Enforce 1-to-1 bijective minimal operator caps and mandatory placebo control."""
    violations: list[str] = []
    if not spec.placebo_matched_compute_and_params or not spec.severed_causal_path.strip():
        violations.append("missing_matched_placebo_control")
    exceeds_default = spec.structural_operators_added > 1 or spec.bounded_scalar_params_added > 1
    waiver_valid = (
        spec.complexity_tier == "multi_component"
        and spec.mdl_beats_simpler_models
        and spec.pi_multi_component_waiver
    )
    if exceeds_default and not waiver_valid:
        violations.append("operator_exceeds_bijective_cap_without_waiver")
    return violations


def render_diagnostic_note_markdown(
    cluster_id: str,
    gate_b_state: GateB,
    summary_text: str,
    artifact_refs: Sequence[str],
) -> str:
    """Export S11A diagnostic note after refusing any unstripped method-operator content."""
    if _OPERATOR_LEAK_RE.search(summary_text):
        raise ContractError("Diagnostic note summary still contains operator/M2M text; strip T before export.")
    clean_refs = [ref for ref in artifact_refs if not _OPERATOR_LEAK_RE.search(ref)]
    if len(clean_refs) != len(artifact_refs):
        raise ContractError("Diagnostic note artifacts include method/operator references; strip T before export.")
    refs_md = "\n".join(f"- `{ref}`" for ref in clean_refs) or "- (none)"
    return (
        f"# Diagnostic Note: {cluster_id}\n\n"
        f"- **Branch:** `diagnostic_note_zero_full_scale_gpu`\n"
        f"- **Gate B State:** `{gate_b_state.value}`\n"
        f"- **Method Gate:** `locked_pre_method` (operator stripped)\n\n"
        f"## Summary\n{summary_text.strip()}\n\n"
        f"## Evidence Artifacts\n{refs_md}\n"
    )
