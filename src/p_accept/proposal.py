"""Scoreless comparative Idea-Stage engine (v4_1p) for Issue #126 and CBE Gates.

Reuses frozen v4_1 peer dossiers, Stage B value ranking prompts, and Gate 4.5
measured-only C1/C2 prompts without touching v4_1 calibration weights or ranking.py.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer

from p_accept.dossier import TechnicalDossier
from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore, extract_json_object
from p_accept.evaluators.subagent import SubagentTasksPending
from p_accept.proposal_gate import (
    ALLOWED_VALUE_CHARGE_TYPES,
    CROSSCHECK_REASON_CODES,
    CROSSCHECK_VERDICTS,
    ENGINE_TAG,
    EXECUTION_TRACE_PATTERNS,
    GATE_B_STATES,
    METHOD_STATES,
    AttemptKeyParts,
    Gate15Input,
    Gate45Input,
    GateDecision,
    GatePolicy,
    RegimeBCheckInput,
    apply_policy,
    canonical_json_sha256,
    check_consequential_diagnostic,
    check_method_state_guard,
    check_probe_admission,
    check_regime_b_invariants,
    compute_attempt_key,
    compute_objection_id,
    compute_policy_digest,
    decide_gate_1_5,
    decide_gate_4_5,
    lint_parity_card_blinding,
    lint_pass1_open_comparisons,
)
from p_accept.ranking import (
    RANKING_FORK_PREFIX_TEMPLATE,
    RANKING_V41_DIM_SUFFIX,
    _sanitize_ranking_list,
    _v41_stage_b_rubric_text,
    compute_symmetric_borda,
)
from p_accept.resources import bundled_path
from p_accept.rubric import (
    load_v41_prompt_text,
    validate_v41_defender_charge_coverage,
    validate_v41_defender_payload,
    validate_v41_prosecutor_payload,
    validate_v41_stage_a_payload,
)

V41P_PROMPT_FILENAMES: dict[str, str] = {
    "v41p_stage_a_addendum": "v41p_stage_a_addendum.md",
    "v41p_stage_a_user": "v41p_stage_a_user.md",
    "v41p_value_prosecutor_system": "v41p_value_prosecutor_system.md",
    "v41p_value_crosscheck_system": "v41p_value_crosscheck_system.md",
}

INIT_PROPOSAL_TEMPLATE = """## Problem
<!-- Core research question, constraints, and challenged assumption -->

## Closest Priors
- Title: ...
  Mechanism: ...
  Claimed Diff: ...

## Hypothesis & Method
<!-- H0=... | H1=... | H2=... and your proposed method -->

## Target Metric & Min Worthwhile Gain
- Primary Metric: ...
- Min Effect Delta: ...  <!-- Leave blank for exploratory_no_delta mode -->
- Anchor Type: unanchored  <!-- headroom_bound | pilot_measurement | transfer_prior | unanchored -->
- Rationale: ...
- Decision if H2: ...
- Decision if null: ...

## Planned Experiments
- E1 [counterexample | cost=low]: ...
  Predictions: H0=... | H1=... | H2=...
  Reconsider If: ...

## Measured Pilot Results (Optional)
<!-- Example: - E1 [MEASURED] (artifact_sha256: abcdef123456, measured_effect: 3.1, gate_b_state: PERSISTENT): Outcome summary -->
"""

_ANCHOR_TYPES: frozenset[str] = frozenset(
    {"headroom_bound", "pilot_measurement", "transfer_prior", "unanchored"}
)
_EVIDENCE_STATUSES: frozenset[str] = frozenset({"planned", "preliminary", "measured"})
_DELTA_APPLICABLE_BASELINES: frozenset[str] = frozenset({"strong_prior", "same_budget"})
_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
_SIGNED_DELTA_RE = re.compile(r"[+-]\d+(?:\.\d+)?(?:\s*(?:%|pp|pts?|x|ms|s|GB|MB))?", re.IGNORECASE)
_RATIO_RE = re.compile(r"\b\d+(?:\.\d+)?x\b", re.IGNORECASE)
_PLAIN_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_FORBIDDEN_LIT_RE = re.compile(
    r"\b(?:planned|measured|contracted|method\.state|locked_pre_method|user_proposed|unlocked_verified)\b",
    re.IGNORECASE,
)
_V_DUEL_USER_TEMPLATE = """Compare two anonymized conditional scientific value cards (V | H=1) strictly from the text below.
Assume every stated scoped claim holds true. Do NOT penalize missing ablations, proofs, seeds, or code.
Output ONLY a valid JSON object: {{"winner": "A" | "B", "reason": "1 concise comparative sentence"}}.

=== CARD A ===
{card_a}

=== CARD B ===
{card_b}
"""
_REQUIRED_HEADINGS = (
    "problem",
    "closest priors",
    "hypothesis & method",
    "target metric & min worthwhile gain",
    "planned experiments",
)


@dataclass(frozen=True)
class DeclaredPrior:
    """Structured prior-work reference grounding Prosecutor verification."""

    title: str
    mechanism_summary: str
    claimed_diff: str


@dataclass(frozen=True)
class DeltaJustification:
    """Anchor tag and scientific justification for pre-registered min_effect_delta."""

    anchor_type: str = "unanchored"
    rationale: str = ""


@dataclass(frozen=True)
class SuccessContract:
    """Pre-registered metric, minimum worthwhile gain delta, and decision consequences."""

    primary_metric: str
    min_effect_delta: float | None
    delta_justification: DeltaJustification
    decision_consequence_if_H2: str = ""
    decision_consequence_if_null: str = ""


@dataclass(frozen=True)
class ProposalClaim:
    """Operational claim with explicit ledger-controlled evidence status."""

    id: str
    statement: str
    scope: str
    depends_on: tuple[str, ...] = ()
    evidence_status: str = "planned"


@dataclass(frozen=True)
class ProposalExperiment:
    """Discriminating experiment mapping 1:1 to a CBE ProbeSpec."""

    exp_id: str
    probe_kind: str
    target_claim_ids: tuple[str, ...]
    intervention: str
    predictions: dict[str, str]
    reconsider_if: str
    cost_tier: str = "low"
    evidence_status: str = "planned"
    gate_b_state: str | None = None
    measured_effect: float | None = None
    artifact_sha256: str | None = None
    outcome_summary: str | None = None
    closes_objection_ids: tuple[str, ...] = ()
    replication_passed: bool | None = None
    is_primary: bool = False


@dataclass(frozen=True)
class ScaleUpPlan:
    """Deterministic Gate 4.5 Scale-Up Necessity input."""

    unresolved_claim_ids_at_probe_scale: tuple[str, ...] = ()


@dataclass(frozen=True)
class CompressSummary:
    """Deterministic Gate 4.5 Scoreless Toy-Guard input aligned with Compress MDL."""

    mdl_gain: float | None = None
    y_new_verified: bool | None = None


@dataclass(frozen=True)
class ProposalLedger:
    """Unified input contract shared by human proposals and CBE adapters."""

    cluster_id: str
    venue: str
    year: int
    problem_and_hypothesis: dict[str, Any]
    success_contract: SuccessContract
    claims: tuple[ProposalClaim, ...]
    experiments: tuple[ProposalExperiment, ...]
    declared_closest_priors: tuple[DeclaredPrior, ...] = ()
    contract_revision: int = 1
    parent_contract_digest: str | None = None
    draft_revision: int = 0
    producer: str = "human_markdown"
    mode: str = "interactive_advisory"
    contribution_kind: str = "method"
    method_state: str = "user_proposed"
    scale_up_plan: ScaleUpPlan = field(default_factory=ScaleUpPlan)
    compress_summary: CompressSummary = field(default_factory=CompressSummary)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        method_state = payload.pop("method_state")
        payload["schema_version"] = "p_accept.proposal_ledger.v1"
        payload["method"] = {"state": method_state}
        payload["registered_contract_digest"] = compute_registered_contract_digest(payload)
        return payload


@dataclass(frozen=True)
class ProjectionSpec:
    """Parameters selecting a symmetric conditional value card projection."""

    scenario: str
    candidate_delta: float | None = None
    primary_metric: str = ""
    baseline_label: str = ""
    intended_scope: str = ""
    null_exclusion_note: str = ""
    is_candidate: bool = False


@dataclass(frozen=True)
class PeerCardRecord:
    """Cached peer metadata plus its v4_1 TechnicalDossier."""

    paper_id: str
    title: str
    dossier: TechnicalDossier


@dataclass(frozen=True)
class ProposalRunRequest:
    """Typed request DTO for running a v4_1p proposal check."""

    ledger: ProposalLedger
    peers: Sequence[PeerCardRecord]
    evaluator: BaseOfflineEvaluator
    checkpoint: CheckpointStore | None = None
    policy: GatePolicy = field(default_factory=GatePolicy)
    previous_record: Mapping[str, Any] | None = None
    profile: str = "interactive"
    seed: int = 42
    gate_stage: str = "Gate_1_5_Pre_Probe"


@dataclass(frozen=True)
class DuelContext:
    """Shared context for swapped A/B conditional value duels."""

    evaluator: BaseOfflineEvaluator
    checkpoint: CheckpointStore | None
    prompt_digest: str
    seed: int


@dataclass(frozen=True)
class ListwiseRequest:
    """Inputs for one isolated (K+1) V-only listwise ranking call."""

    cards_by_id: dict[str, str]
    candidate_id: str
    n_permutations: int
    seed: int
    label: str
    prompt_digest: str


@dataclass(frozen=True)
class StageCallSpec:
    """Typed specification for one cached or host-subagent-queued LLM call."""

    cache_key: str
    stage: str
    result_field: str
    system_prompt: str
    user_prompt: str
    validator: Any
    record_template: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _ProsecutionInput:
    cand_card: str
    peer_cards_text: str
    comparators_text: str
    prompt_digest: str


@dataclass(frozen=True)
class _EvalRunState:
    ledger_dict: dict[str, Any]
    prompt_digest: str
    peer_ids: list[str]
    peer_set_digest: str
    ctx_digest: str
    attempt_key: str
    attempt_cache_key: str
    cand_dossier: dict[str, Any]
    peer_cards: dict[str, str]
    null_card: str
    min_card: str
    null_rank: dict[str, Any]
    min_rank: dict[str, Any]
    nearest_peers: list[PeerCardRecord]
    cohort_status: str
    residual_anchors: dict[str, str]
    null_duels: dict[str, str]
    min_duels: dict[str, str]
    nearest_duels: list[dict[str, str]]
    objections: list[dict[str, Any]]
    probe_targets: list[dict[str, Any]]
    conseq_diag: dict[str, bool]
    rhetoric_retry_warning: str | None = None


@dataclass(frozen=True)
class _GateOutcomeState:
    decision: GateDecision
    regime_label: str
    realized_block: dict[str, Any]
    h_fatal: list[str]
    closed_objection_ids: list[str]
    tiebreak_used: bool
    tiebreak_clears: bool
    primary_measured_eff: float | None
    primary_gate_b_state: str | None
    null_passed_gate15: bool
    measured_ids: list[str]
    objections: list[dict[str, Any]]
    rhetoric_retry_warning: str | None = None


def v41p_prompt_path(key: str) -> Path:
    """Resolve the bundled path for a built-in v4_1p prompt."""
    if key not in V41P_PROMPT_FILENAMES:
        raise KeyError(f"Unknown v4_1p prompt key {key!r}.")
    return bundled_path("prompts", V41P_PROMPT_FILENAMES[key])


def load_v41p_prompt_text(key: str) -> str:
    """Read a built-in v4_1p prompt markdown file verbatim."""
    path = v41p_prompt_path(key)
    if not path.is_file():
        raise FileNotFoundError(f"Built-in v4_1p prompt missing at {path}")
    return path.read_text(encoding="utf-8")


def v41p_prompt_digest() -> str:
    """Hash all v4_1p prompts plus reused v4_1 base prompts for namespace isolation."""
    hasher = hashlib.sha256()
    for key in sorted(V41P_PROMPT_FILENAMES):
        hasher.update(key.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(load_v41p_prompt_text(key).encode("utf-8"))
        hasher.update(b"\0")
    for base_key in ("v41_stage_a_system", "v41_stage_b_value_system"):
        hasher.update(base_key.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(load_v41_prompt_text(base_key).encode("utf-8"))
        hasher.update(b"\0")
    return hasher.hexdigest()[:12]


def _norm_ws(raw: object) -> str:
    return re.sub(r"\s+", " ", str(raw or "").strip())


def compute_registered_contract_digest(ledger_dict: Mapping[str, Any]) -> str:
    """Hash only immutable contract fields so cosmetic edits cannot mint fresh attempts."""
    hyp = ledger_dict.get("problem_and_hypothesis") or {}
    contract = ledger_dict.get("success_contract") or {}
    core = {
        "claims": [
            {"id": c.get("id"), "statement": _norm_ws(c.get("statement")), "scope": _norm_ws(c.get("scope"))}
            for c in (ledger_dict.get("claims") or ())
        ],
        "baseline_B_star": _norm_ws(hyp.get("baseline_B_star")),
        "intended_scope": _norm_ws(hyp.get("intended_scope")),
        "H0": _norm_ws(hyp.get("H0_confounder")),
        "H1": _norm_ws(hyp.get("H1_consensus")),
        "H2": _norm_ws(hyp.get("H2_alternative")),
        "primary_metric": _norm_ws(contract.get("primary_metric")),
        "min_effect_delta": contract.get("min_effect_delta"),
        "decision_consequence_if_H2": _norm_ws(contract.get("decision_consequence_if_H2")),
        "decision_consequence_if_null": _norm_ws(contract.get("decision_consequence_if_null")),
        "interventions": [
            {
                "exp_id": exp.get("exp_id"),
                "intervention": _norm_ws(exp.get("intervention")),
                "predictions": {k: _norm_ws((exp.get("predictions") or {}).get(k)) for k in ("H0", "H1", "H2")},
            }
            for exp in (ledger_dict.get("experiments") or ())
        ],
    }
    return canonical_json_sha256(core)


def compute_measured_evidence_digest(ledger_dict: Mapping[str, Any]) -> str:
    """Hash sorted unique measured artifacts and outcomes so duplicate refs don't evade caching."""
    measured_rows = sorted(
        (
            {
                "exp_id": str(exp.get("exp_id") or ""),
                "artifact_sha256": str(exp.get("artifact_sha256") or ""),
                "gate_b_state": str(exp.get("gate_b_state") or ""),
                "measured_effect": exp.get("measured_effect"),
                "outcome_summary": str(exp.get("outcome_summary") or ""),
            }
            for exp in (ledger_dict.get("experiments") or ())
            if exp.get("evidence_status") == "measured"
        ),
        key=lambda row: (row["artifact_sha256"], row["exp_id"]),
    )
    return canonical_json_sha256(measured_rows)


def _strip_execution_traces(raw_text: str) -> str:
    cleaned = str(raw_text or "")
    for trace_re in EXECUTION_TRACE_PATTERNS:
        cleaned = trace_re.sub("", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip(" ,;.")


def _strip_forbidden_literals(raw_text: str) -> str:
    return re.sub(r"\s{2,}", " ", _FORBIDDEN_LIT_RE.sub("", raw_text)).strip()


def _clean_card_text(raw_text: object) -> str:
    return _strip_forbidden_literals(_strip_execution_traces(str(raw_text or "")))


def _format_signed_number(val: float) -> str:
    return f"{val:+g}"


def _extract_peer_effect(comparison: Mapping[str, Any]) -> str:
    raw_delta = _strip_execution_traces(str(comparison.get("net_delta_summary") or ""))
    signed_match = _SIGNED_DELTA_RE.search(raw_delta)
    if signed_match:
        return signed_match.group(0).strip()
    ratio_match = _RATIO_RE.search(raw_delta)
    if ratio_match:
        return ratio_match.group(0).strip()
    base_m = _PLAIN_NUM_RE.search(_strip_execution_traces(str(comparison.get("baseline_value") or "")))
    prop_m = _PLAIN_NUM_RE.search(_strip_execution_traces(str(comparison.get("proposed_value") or "")))
    if base_m and prop_m:
        return _format_signed_number(float(prop_m.group(0)) - float(base_m.group(0)))
    return raw_delta[:80] if raw_delta else "unspecified"


def _extract_effect_point_estimate(comparison: Mapping[str, Any], spec: ProjectionSpec) -> str:
    if spec.is_candidate and spec.scenario == "null_diagnostic":
        return spec.null_exclusion_note or "no change beyond baseline"
    btype = str(comparison.get("baseline_type") or "").lower()
    if spec.is_candidate and spec.candidate_delta is not None and btype in _DELTA_APPLICABLE_BASELINES:
        return _format_signed_number(spec.candidate_delta)
    return _extract_peer_effect(comparison)


def _format_symmetric_delta_line(payload: Mapping[str, Any], spec: ProjectionSpec) -> str:
    comps = list(payload.get("internal_counterfactual_comparisons") or ())
    if spec.is_candidate and spec.scenario == "null_diagnostic":
        return _clean_card_text(spec.null_exclusion_note or "Excludes tested hypothesis class.")
    if comps:
        first = comps[0]
        metric = _clean_card_text(first.get("metric") or spec.primary_metric or "metric")
        baseline = _clean_card_text(first.get("baseline_description") or spec.baseline_label or "prior")
        return f"{metric}: {_extract_effect_point_estimate(first, spec)} vs {baseline}"
    raw_delta = _clean_card_text((payload.get("prior_baseline_context") or {}).get("claimed_breakthrough_delta"))
    if spec.is_candidate and spec.candidate_delta is not None:
        return f"{spec.primary_metric or 'metric'}: {_format_signed_number(spec.candidate_delta)} vs {spec.baseline_label or 'prior'}"
    return raw_delta or "unspecified"


def _extract_peer_eval_scope(payload: Mapping[str, Any]) -> str:
    """Derive peer scope strictly from claims[].scope, never hype_and_scope_alignment.supported_scope."""
    scopes: list[str] = []
    for claim in payload.get("claims") or ():
        sc = _clean_card_text(claim.get("scope"))
        if sc and sc not in scopes:
            scopes.append(sc)
    return "; ".join(scopes[:4])


def _render_card_comparisons(payload: Mapping[str, Any], spec: ProjectionSpec) -> list[str]:
    lines: list[str] = []
    for comp in list(payload.get("internal_counterfactual_comparisons") or ())[:12]:
        metric = _clean_card_text(comp.get("metric") or spec.primary_metric or "metric")
        baseline = _clean_card_text(comp.get("baseline_description") or spec.baseline_label or "prior")
        effect_val = _extract_effect_point_estimate(comp, spec)
        lines.append(f'- conditional_effect_if_valid: "{metric}: {effect_val} vs {baseline}"')
        voi_note = _clean_card_text((comp.get("pareto_axes") or {}).get("voi_exclusion_note"))
        if voi_note and voi_note.upper() != "N/A":
            lines.append(f"  voi_exclusion_note: {voi_note}")
    return lines


def render_conditional_value_card(
    dossier: TechnicalDossier | Mapping[str, Any],
    spec: ProjectionSpec,
) -> str:
    """Render a symmetric conditional value card stripped of maturity and trace leaks."""
    payload = dossier.dossier if isinstance(dossier, TechnicalDossier) else dossier
    rh = payload.get("routing_hypotheses") or {}
    pbc = payload.get("prior_baseline_context") or {}
    nl = payload.get("novelty_lenses") or {}
    apa = payload.get("assumption_perturbation_audit") or {}
    lines = [
        f"- area: {_clean_card_text(payload.get('research_area') or 'N/A')}",
        f"- contribution_type: {rh.get('contribution_type', 'strict_novelty_ruler')}",
        f"- evidence_paradigm: {rh.get('evidence_paradigm', 'empirical')}",
        f"- compute_regime: {rh.get('compute_regime', 'unknown')}",
        f"- core_claim: {_clean_card_text(payload.get('paper_core_claim'))}",
        f"- prior_intuition: {_clean_card_text(pbc.get('prior_intuition'))}",
        f"- claimed_breakthrough_delta: {_format_symmetric_delta_line(payload, spec)}",
    ]
    for lens_key in (
        "problem_necessity_and_consequence",
        "paradigm_and_structural_coupling",
        "pre_paper_insight_and_cross_synthesis",
        "stress_frontier_vs_sandbox",
    ):
        lens_val = _clean_card_text(nl.get(lens_key))
        if lens_val:
            lines.append(f"- {lens_key}: {lens_val}")
    for idx, claim in enumerate((payload.get("claims") or ())[:8], start=1):
        lines.append(f"- claim C{idx} [{_clean_card_text(claim.get('scope'))}]: {_clean_card_text(claim.get('statement'))}")
    lines.extend(_render_card_comparisons(payload, spec))
    eval_scope = spec.intended_scope if (spec.is_candidate and spec.intended_scope) else _extract_peer_eval_scope(payload)
    if eval_scope:
        lines.append(f"- evaluation_scope: {_clean_card_text(eval_scope)}")
    if apa.get("applicable", True) and _clean_card_text(apa.get("boundary_scientific_value")):
        lines.append(f"- boundary_origin: {apa.get('origin', 'exogenous_reality')} | {_clean_card_text(apa.get('boundary_scientific_value'))}")
    return "\n".join(lines)


def _normalize_heading(raw_heading: str) -> str:
    return re.sub(r"\s*\([^)]*\)\s*$", "", raw_heading.strip().lower()).strip()


def _parse_sections(markdown_text: str) -> dict[str, str]:
    matches = list(_HEADING_RE.finditer(markdown_text))
    sections: dict[str, str] = {}
    for idx, match in enumerate(matches):
        heading = _normalize_heading(match.group(1))
        body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(markdown_text)
        body = re.sub(r"<!--.*?-->", "", markdown_text[match.end() : body_end], flags=re.S).strip()
        sections[heading] = body
    return sections


def _parse_field_value(body: str, *labels: str) -> str:
    for label in labels:
        pattern = rf"^[ \t]*(?:-[ \t]*)?(?:\*\*)?{re.escape(label)}(?:\*\*)?[ \t]*:[ \t]*([^\r\n]*)$"
        match = re.search(pattern, body, re.IGNORECASE | re.MULTILINE)
        if match:
            return match.group(1).strip()
    return ""


def _is_placeholder_only(body: str) -> bool:
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.fullmatch(r"(?:-[ \t]*)?(?:[A-Za-z0-9_ ]+:[ \t]*)?(?:\.\.\.|…)+", line):
            continue
        return False
    return True


def _parse_declared_priors(body: str) -> tuple[DeclaredPrior, ...]:
    priors: list[DeclaredPrior] = []
    block_split = r"(?=^[ \t]*-[ \t]*(?:(?:\*\*)?Title(?:\*\*)?[ \t]*:|\*\*[^*\r\n]+\*\*))"
    for block in re.split(block_split, body, flags=re.IGNORECASE | re.MULTILINE):
        title = _parse_field_value(block, "Title")
        if not title:
            bold_m = re.match(r"^[ \t]*-[ \t]*\*\*([^*\r\n]+)\*\*", block)
            title = bold_m.group(1).strip() if bold_m else ""
        if title and title != "...":
            priors.append(
                DeclaredPrior(
                    title=title,
                    mechanism_summary=_parse_field_value(block, "Mechanism", "Mechanism Summary") or "Unspecified",
                    claimed_diff=_parse_field_value(block, "Claimed Diff", "Difference") or "Unspecified",
                )
            )
    if body.strip() and not priors and not _is_placeholder_only(body):
        raise ValueError(
            "Could not parse any prior from '## Closest Priors'. "
            "Use '- Title: ...' (or '- **Paper Title**') with 'Mechanism:' and 'Claimed Diff:' lines."
        )
    return tuple(priors)


def _parse_predictions_line(line: str) -> dict[str, str]:
    preds = {"H0": "", "H1": "", "H2": ""}
    for key in ("H0", "H1", "H2"):
        match = re.search(rf"\b{key}(?:\s*\([^)]*\))?\s*[:=]\s*([^|\n]+)", line)
        if match:
            preds[key] = match.group(1).strip()
    return preds


def _parse_single_experiment(block: str, allow_measured: bool) -> ProposalExperiment | None:
    header = re.match(
        r"^[ \t]*-[ \t]*(?:\*\*)?(E\d+)(?:\*\*)?((?:[ \t]*(?:\[[^\]]+\]|\([^)]+\)))*)[ \t]*(?::[ \t]*([^\r\n]*))?",
        block,
    )
    if not header:
        return None
    exp_id, meta_raw, inline_text = header.group(1), header.group(2) or "", (header.group(3) or "").strip()
    intervention = inline_text or _parse_field_value(block, "Intervention") or _parse_field_value(block, "Outcome") or exp_id
    combined_meta = f"{meta_raw}\n{block}"
    sha_m = re.search(r"artifact_sha256\s*[:=]\s*([a-fA-F0-9]{8,64}|sha256:[a-fA-F0-9]{8,64})", combined_meta)
    is_measured = allow_measured and ("[MEASURED]" in combined_meta.upper()) and (sha_m is not None)
    cost_m = re.search(r"cost\s*[:=]\s*(low|med|high)", combined_meta, re.IGNORECASE)
    kind_m = re.search(r"\b(pilot|baseline|counterexample|replication|y_new)\b", combined_meta, re.IGNORECASE)
    eff_m = re.search(r"measured_effect\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", combined_meta, re.IGNORECASE)
    gb_m = re.search(r"gate_b_state\s*[:=]\s*([A-Z_]+)", combined_meta)
    gb_val = gb_m.group(1) if gb_m and gb_m.group(1) in GATE_B_STATES else None
    closes_raw = _parse_field_value(block, "Closes Objections")
    closes = tuple(cid.strip() for cid in closes_raw.split(",") if cid.strip()) if closes_raw else ()
    rep_raw = _parse_field_value(block, "Replication Passed").lower()
    rep_val = True if rep_raw == "true" else (False if rep_raw == "false" else None)
    return ProposalExperiment(
        exp_id=exp_id,
        probe_kind=kind_m.group(1).lower() if kind_m else "pilot",
        target_claim_ids=("C1",),
        intervention=intervention,
        predictions=_parse_predictions_line(block),
        reconsider_if=_parse_field_value(block, "Reconsider If"),
        cost_tier=cost_m.group(1).lower() if cost_m else "low",
        evidence_status="measured" if is_measured else "planned",
        gate_b_state=gb_val if is_measured else None,
        measured_effect=float(eff_m.group(1)) if (is_measured and eff_m) else None,
        artifact_sha256=sha_m.group(1) if is_measured else None,
        outcome_summary=_parse_field_value(block, "Outcome") if is_measured else None,
        closes_objection_ids=closes if is_measured else (),
        replication_passed=rep_val if is_measured else None,
        is_primary="[PRIMARY]" in combined_meta.upper(),
    )


def _merge_experiments_by_id(
    planned: Sequence[ProposalExperiment],
    measured: Sequence[ProposalExperiment],
) -> tuple[ProposalExperiment, ...]:
    merged: dict[str, ProposalExperiment] = {exp.exp_id: exp for exp in planned}
    for m_exp in measured:
        if m_exp.exp_id in merged:
            base = merged[m_exp.exp_id]
            merged[m_exp.exp_id] = ProposalExperiment(
                exp_id=base.exp_id,
                probe_kind=base.probe_kind,
                target_claim_ids=base.target_claim_ids,
                intervention=base.intervention,
                predictions=base.predictions,
                reconsider_if=base.reconsider_if,
                cost_tier=base.cost_tier,
                evidence_status=m_exp.evidence_status,
                gate_b_state=m_exp.gate_b_state,
                measured_effect=m_exp.measured_effect,
                artifact_sha256=m_exp.artifact_sha256,
                outcome_summary=m_exp.outcome_summary,
                closes_objection_ids=m_exp.closes_objection_ids,
                replication_passed=m_exp.replication_passed,
                is_primary=base.is_primary or m_exp.is_primary,
            )
        else:
            merged[m_exp.exp_id] = m_exp
    return tuple(merged.values())


def _parse_experiments(body: str, allow_measured: bool, section_name: str = "") -> tuple[ProposalExperiment, ...]:
    parsed = [
        exp
        for block in re.split(r"(?=^[ \t]*-[ \t]*(?:\*\*)?E\d+(?:\*\*)?\b)", body, flags=re.MULTILINE)
        if (exp := _parse_single_experiment(block, allow_measured)) is not None
    ]
    if body.strip() and not parsed and not _is_placeholder_only(body):
        label = section_name or ("Measured Pilot Results" if allow_measured else "Planned Experiments")
        raise ValueError(
            f"Could not parse any experiment from '## {label}'. "
            "Use '- E1 [counterexample | cost=low]: ...' (or '- E1 [MEASURED] (artifact_sha256: ...): ...')."
        )
    return tuple(parsed)


def _parse_optional_delta(metric_body: str) -> float | None:
    raw_delta = _parse_field_value(metric_body, "Min Effect Delta")
    if not raw_delta or raw_delta == "...":
        return None
    num_match = _PLAIN_NUM_RE.search(raw_delta)
    if not num_match:
        raise ValueError(f"Invalid Min Effect Delta value: {raw_delta!r}")
    return float(num_match.group(0))


def parse_proposal_markdown(
    markdown_text: str,
    *,
    venue: str,
    year: int,
    cluster_id: str | None = None,
) -> ProposalLedger:
    """Compile the strict 6-heading proposal contract without inventing fake defaults."""
    sections = _parse_sections(markdown_text)
    missing = [heading for heading in _REQUIRED_HEADINGS if heading not in sections]
    if missing:
        raise ValueError(f"Proposal Markdown missing required heading(s): {', '.join(missing)}")
    metric_body = sections["target metric & min worthwhile gain"]
    parsed_delta = _parse_optional_delta(metric_body)
    raw_anchor = (_parse_field_value(metric_body, "Anchor Type") or "unanchored").lower()
    anchor_type = raw_anchor if raw_anchor in _ANCHOR_TYPES else "unanchored"
    planned_exps = _parse_experiments(sections["planned experiments"], allow_measured=False, section_name="Planned Experiments")
    measured_body = sections.get("measured pilot results", "")
    measured_exps = _parse_experiments(measured_body, allow_measured=True, section_name="Measured Pilot Results")
    if measured_body.strip() and not _is_placeholder_only(measured_body) and not any(e.evidence_status == "measured" for e in measured_exps):
        raise ValueError(
            "Entries in '## Measured Pilot Results' must include [MEASURED] and 'artifact_sha256: <hex>'."
        )
    all_exps = _merge_experiments_by_id(planned_exps, measured_exps)
    hyp_body = sections["hypothesis & method"]
    preds = _parse_predictions_line(hyp_body)
    derived_id = cluster_id or (
        f"IDEA-{canonical_json_sha256([_norm_ws(sections['problem']), _norm_ws(preds['H2'] or hyp_body)])[:10]}"
    )
    claim_status = "measured" if (all_exps and all(e.evidence_status == "measured" for e in all_exps)) else "planned"
    return ProposalLedger(
        cluster_id=derived_id,
        venue=venue,
        year=year,
        problem_and_hypothesis={
            "research_question": sections["problem"],
            "baseline_B_star": _parse_field_value(sections["closest priors"], "Title"),
            "matched_constraints": "Matched dataset, budget, and evaluation protocol.",
            "intended_scope": sections["problem"],
            "assumptions": [sections["problem"]],
            "H0_confounder": preds["H0"],
            "H1_consensus": preds["H1"],
            "H2_alternative": preds["H2"] or hyp_body,
        },
        success_contract=SuccessContract(
            primary_metric=_parse_field_value(metric_body, "Primary Metric") or "primary_metric",
            min_effect_delta=parsed_delta,
            delta_justification=DeltaJustification(anchor_type=anchor_type, rationale=_parse_field_value(metric_body, "Rationale", "Delta Justification")),
            decision_consequence_if_H2=_parse_field_value(metric_body, "Decision if H2"),
            decision_consequence_if_null=_parse_field_value(metric_body, "Decision if null"),
        ),
        claims=(ProposalClaim(id="C1", statement=hyp_body, scope=sections["problem"], evidence_status=claim_status),),
        experiments=all_exps,
        declared_closest_priors=_parse_declared_priors(sections["closest priors"]),
        producer="human_markdown",
        mode="interactive_advisory",
        method_state="user_proposed",
    )


def _validate_evidence_status(status: str) -> str:
    if status not in _EVIDENCE_STATUSES:
        raise ValueError(f"Invalid evidence_status {status!r}; expected one of {sorted(_EVIDENCE_STATUSES)}.")
    return status


def _parse_yaml_experiment(entry: Mapping[str, Any]) -> ProposalExperiment:
    status = _validate_evidence_status(str(entry.get("evidence_status") or "planned"))
    artifact = entry.get("artifact_sha256")
    if status == "measured" and not str(artifact or "").strip():
        raise ValueError(f"Measured experiment {entry.get('exp_id', '?')!r} requires non-empty artifact_sha256.")
    gb_state = entry.get("gate_b_state")
    if gb_state is not None and str(gb_state) not in GATE_B_STATES:
        raise ValueError(f"Invalid gate_b_state {gb_state!r} on experiment {entry.get('exp_id', '?')!r}.")
    rep_passed = entry.get("replication_passed")
    if rep_passed is not None and not isinstance(rep_passed, bool):
        raise ValueError("replication_passed must be boolean or null.")
    is_primary = entry.get("is_primary", False)
    if not isinstance(is_primary, bool):
        raise ValueError("is_primary must be boolean.")
    return ProposalExperiment(
        exp_id=str(entry["exp_id"]),
        probe_kind=str(entry.get("probe_kind") or "pilot"),
        target_claim_ids=tuple(str(cid) for cid in (entry.get("target_claim_ids") or ())),
        intervention=str(entry.get("intervention") or ""),
        predictions={k: str((entry.get("predictions") or {}).get(k) or "") for k in ("H0", "H1", "H2")},
        reconsider_if=str(entry.get("reconsider_if") or ""),
        cost_tier=str(entry.get("cost_tier") or "low"),
        evidence_status=status,
        gate_b_state=str(gb_state) if gb_state is not None else None,
        measured_effect=float(entry["measured_effect"]) if entry.get("measured_effect") is not None else None,
        artifact_sha256=str(artifact).strip() if artifact else None,
        outcome_summary=entry.get("outcome_summary"),
        closes_objection_ids=tuple(str(oid) for oid in (entry.get("closes_objection_ids") or ())),
        replication_passed=rep_passed,
        is_primary=is_primary,
    )


def _parse_yaml_claims(raw_claims: Sequence[Mapping[str, Any]]) -> tuple[ProposalClaim, ...]:
    return tuple(
        ProposalClaim(
            id=str(entry["id"]),
            statement=str(entry["statement"]),
            scope=str(entry["scope"]),
            depends_on=tuple(str(dep) for dep in (entry.get("depends_on") or ())),
            evidence_status=_validate_evidence_status(str(entry.get("evidence_status") or "planned")),
        )
        for entry in raw_claims
    )


def load_proposal_ledger_yaml(path: Path) -> ProposalLedger:
    """Deserialize and strictly validate a ProposalLedger YAML file at the CLI boundary."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"ProposalLedger YAML at {path} must be a mapping.")
    try:
        sc_raw = raw.get("success_contract") or {}
        dj_raw = sc_raw.get("delta_justification") or {}
        anchor_type = str(dj_raw.get("anchor_type") or "unanchored")
        if anchor_type not in _ANCHOR_TYPES:
            raise ValueError(f"Invalid delta_justification.anchor_type {anchor_type!r}.")
        method_state = str((raw.get("method") or {}).get("state") or "user_proposed")
        if method_state not in METHOD_STATES:
            raise ValueError(f"Invalid method.state {method_state!r}.")
        priors = tuple(
            DeclaredPrior(str(e["title"]), str(e.get("mechanism_summary") or ""), str(e.get("claimed_diff") or ""))
            for e in (raw.get("declared_closest_priors") or ())
        )
        sup_raw = raw.get("scale_up_plan") or {}
        cmp_raw = raw.get("compress_summary") or {}
        return ProposalLedger(
            cluster_id=str(raw["cluster_id"]),
            venue=str(raw["venue"]),
            year=int(raw["year"]),
            problem_and_hypothesis=dict(raw.get("problem_and_hypothesis") or {}),
            success_contract=SuccessContract(
                primary_metric=str(sc_raw.get("primary_metric") or "primary_metric"),
                min_effect_delta=float(sc_raw["min_effect_delta"]) if sc_raw.get("min_effect_delta") is not None else None,
                delta_justification=DeltaJustification(anchor_type, str(dj_raw.get("rationale") or "")),
                decision_consequence_if_H2=str(sc_raw.get("decision_consequence_if_H2") or ""),
                decision_consequence_if_null=str(sc_raw.get("decision_consequence_if_null") or ""),
            ),
            claims=_parse_yaml_claims(raw.get("claims") or ()),
            experiments=tuple(_parse_yaml_experiment(e) for e in (raw.get("experiments") or ())),
            declared_closest_priors=priors,
            contract_revision=int(raw.get("contract_revision", 1)),
            parent_contract_digest=raw.get("parent_contract_digest"),
            draft_revision=int(raw.get("draft_revision", 0)),
            producer=str(raw.get("producer") or "cbe_adapter"),
            mode=str(raw.get("mode") or "cbe_gate"),
            contribution_kind=str(raw.get("contribution_kind") or "diagnostic"),
            method_state=method_state,
            scale_up_plan=ScaleUpPlan(tuple(str(c) for c in (sup_raw.get("unresolved_claim_ids_at_probe_scale") or ()))),
            compress_summary=CompressSummary(
                mdl_gain=float(cmp_raw["mdl_gain"]) if cmp_raw.get("mdl_gain") is not None else None,
                y_new_verified=cmp_raw.get("y_new_verified"),
            ),
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Malformed ProposalLedger YAML at {path}: {exc}") from exc


def validate_v41p_stage_a_with_sidecar(
    parsed: Mapping[str, Any],
    *,
    default_span: str = "proposal.md#L1",
) -> dict[str, Any]:
    """Strip v4_1p extension fields, run frozen validate_v41_stage_a_payload, and reattach sidecar."""
    if not isinstance(parsed, Mapping):
        raise ValueError("v4_1p Stage A payload must be a JSON object.")
    core_copy = json.loads(json.dumps(dict(parsed)))
    claim_statuses: dict[str, str] = {}
    for idx, claim in enumerate(core_copy.get("claims") or (), start=1):
        if isinstance(claim, dict):
            cid = str(claim.get("id") or f"C{idx}").strip()
            claim_statuses[cid] = _validate_evidence_status(str(claim.pop("evidence_status", "planned")).lower())
            if not claim.get("source_spans"):
                claim["source_spans"] = [f"{default_span}:{cid}"]
    comp_statuses: list[str] = []
    for idx, comp in enumerate(core_copy.get("internal_counterfactual_comparisons") or (), start=1):
        if isinstance(comp, dict):
            comp_statuses.append(_validate_evidence_status(str(comp.pop("evidence_status", "planned")).lower()))
            if not comp.get("source_spans"):
                comp["source_spans"] = [f"ledger://experiments/E{idx}"]
    riskiest = core_copy.pop("riskiest_assumptions", [])
    if not isinstance(riskiest, list):
        raise ValueError("v4_1p riskiest_assumptions must be a list.")
    validated = validate_v41_stage_a_payload(core_copy)
    validated["_v41p_sidecar"] = {
        "claim_evidence_status": claim_statuses,
        "comparison_evidence_status": comp_statuses,
        "riskiest_assumptions": list(riskiest),
    }
    return validated


def validate_v41p_prosecutor_payload(parsed: Mapping[str, Any]) -> dict[str, Any]:
    """Validate Conditional Value Prosecutor output against the 7 orthogonal H=1 classes."""
    objections = parsed.get("objections")
    if not isinstance(objections, list):
        raise ValueError("v4_1p Prosecutor payload must include an 'objections' list.")
    cleaned: list[dict[str, str]] = []
    for entry in objections:
        if not isinstance(entry, Mapping):
            raise ValueError("Prosecutor objection entry must be an object.")
        ctype = str(entry.get("charge_type") or "").strip()
        if ctype not in ALLOWED_VALUE_CHARGE_TYPES:
            raise ValueError(f"Forbidden or unknown H=1 charge_type {ctype!r}.")
        target_ref = str(entry.get("target_ref") or "C1").strip()
        cleaned.append(
            {
                "objection_id": compute_objection_id(ctype, target_ref),
                "charge_type": ctype,
                "target_ref": target_ref,
                "span": str(entry.get("span") or "ledger").strip(),
                "statement": str(entry.get("statement") or "").strip(),
                "witness": str(entry.get("witness") or "").strip(),
            }
        )
    return {"objections": cleaned}


def validate_v41p_crosscheck_payload(parsed: Mapping[str, Any]) -> dict[str, Any]:
    """Validate Conceptual Value Cross-Checker output enforcing 3 verdicts and reason codes."""
    verdicts = parsed.get("verdicts")
    if not isinstance(verdicts, list):
        raise ValueError("v4_1p Crosscheck payload must include a 'verdicts' list.")
    cleaned: list[dict[str, Any]] = []
    for entry in verdicts:
        if not isinstance(entry, Mapping):
            raise ValueError("Crosscheck verdict entry must be an object.")
        verdict = str(entry.get("verdict") or "").strip()
        if verdict not in CROSSCHECK_VERDICTS:
            raise ValueError(f"Invalid crosscheck verdict {verdict!r}.")
        reason_code = entry.get("reason_code")
        if verdict == "dismissed" and reason_code not in CROSSCHECK_REASON_CODES:
            raise ValueError(f"Dismissed objection requires valid reason_code, got {reason_code!r}.")
        if not isinstance(entry.get("addressable_by_experiment"), bool):
            raise ValueError("Crosscheck addressable_by_experiment must be boolean.")
        cleaned.append(
            {
                "objection_id": str(entry.get("objection_id") or "").strip(),
                "verdict": verdict,
                "reason_code": reason_code if verdict == "dismissed" else None,
                "addressable_by_experiment": entry["addressable_by_experiment"],
                "fatality_witness": entry.get("fatality_witness"),
                "note": str(entry.get("note") or "").strip(),
            }
        )
    return {"verdicts": cleaned}


def select_retrieval_nearest_peers(
    ledger: ProposalLedger,
    peers: Sequence[PeerCardRecord],
    j_nearest: int,
) -> list[PeerCardRecord]:
    """Select J nearest peers strictly by problem+hypothesis TF-IDF similarity, never value rank."""
    if not peers or j_nearest <= 0:
        return []
    hyp = ledger.problem_and_hypothesis
    query = " ".join(str(hyp.get(key) or "") for key in ("research_question", "H2_alternative", "intended_scope"))
    docs = [
        f"{peer.title} {peer.dossier.dossier.get('research_area', '')} {peer.dossier.dossier.get('paper_core_claim', '')}"
        for peer in peers
    ]
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        matrix = vectorizer.fit_transform(docs)
    except ValueError as exc:
        if "empty vocabulary" not in str(exc):
            raise
        scores = np.zeros(len(peers))
    else:
        scores = (vectorizer.transform([query]) @ matrix.T).toarray().ravel()
    ordered = sorted(zip(peers, scores), key=lambda pair: (-float(pair[1]), pair[0].paper_id))
    return [pair[0] for pair in ordered[:j_nearest]]


def partition_residual_peers(
    ordered_residual_ids: Sequence[str],
    policy: GatePolicy,
) -> tuple[str, dict[str, str]]:
    """Select deterministic low/mid/high heuristic anchors only when full residual cohort exists."""
    expected_residual = policy.k_fixed - policy.j_nearest
    if len(ordered_residual_ids) != expected_residual:
        return "insufficient_cohort", {}
    return "ok", {
        stratum: ordered_residual_ids[idx]
        for stratum, idx in policy.residual_anchor_indices.items()
    }


def verify_frozen_peers(
    peers: Sequence[PeerCardRecord],
    previous_record: Mapping[str, Any] | None,
) -> None:
    """Reject any peer pool substitution or missing peer when --previous is active."""
    if not previous_record:
        return
    prev_peer_set = previous_record.get("peer_set") or {}
    expected_ids = sorted(str(pid) for pid in (prev_peer_set.get("peer_ids") or ()))
    if not expected_ids:
        return
    actual_ids = sorted(peer.paper_id for peer in peers)
    if actual_ids != expected_ids:
        raise ValueError(f"Frozen peer mismatch vs --previous: expected {expected_ids}, got {actual_ids}.")
    prev_digest = prev_peer_set.get("peer_set_digest")
    if prev_digest and canonical_json_sha256(actual_ids) != prev_digest:
        raise ValueError("Frozen peer_set_digest mismatch vs --previous.")


def _complete_or_queue(
    spec: StageCallSpec,
    evaluator: BaseOfflineEvaluator,
    checkpoint: CheckpointStore | None,
) -> dict[str, Any] | None:
    if checkpoint is not None:
        cached = checkpoint.get(spec.cache_key)
        if isinstance(cached, dict) and isinstance(cached.get(spec.result_field), dict):
            return spec.validator(cached[spec.result_field])
    if getattr(evaluator, "is_host_subagent", False):
        evaluator.queue_task(
            cache_key=spec.cache_key,
            stage=spec.stage,
            result_field=spec.result_field,
            system_prompt=spec.system_prompt,
            user_prompt=spec.user_prompt,
            max_tokens=2048,
            record_template=spec.record_template,
        )
        return None
    response = evaluator.complete_json(spec.system_prompt, spec.user_prompt, temperature=0.0, max_tokens=2048)
    parsed = response.parsed if isinstance(response.parsed, dict) else extract_json_object(response.raw_text)
    validated = spec.validator(parsed)
    if checkpoint is not None:
        checkpoint.put(spec.cache_key, {**spec.record_template, spec.result_field: validated})
    return validated


def _flush_pending_wave(evaluator: BaseOfflineEvaluator, stage: str) -> None:
    if getattr(evaluator, "is_host_subagent", False) and evaluator.pending_tasks:
        raise SubagentTasksPending(stage, evaluator.consume_pending_tasks())


def build_stage_a_contract_payload(ledger_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Strip ledger evidence-state fields so Stage A sees only the immutable contract (Law 1)."""
    _strip_exp_fields = {
        "evidence_status", "measured_effect", "artifact_sha256",
        "outcome_summary", "gate_b_state", "replication_passed", "closes_objection_ids",
    }
    return {
        "cluster_id": ledger_dict.get("cluster_id"),
        "venue": ledger_dict.get("venue"),
        "year": ledger_dict.get("year"),
        "contribution_kind": ledger_dict.get("contribution_kind"),
        "method": ledger_dict.get("method"),
        "declared_closest_priors": ledger_dict.get("declared_closest_priors"),
        "problem_and_hypothesis": ledger_dict.get("problem_and_hypothesis"),
        "success_contract": ledger_dict.get("success_contract"),
        "claims": [
            {k: v for k, v in claim.items() if k != "evidence_status"}
            for claim in (ledger_dict.get("claims") or ())
        ],
        "experiments": [
            {k: v for k, v in exp.items() if k not in _strip_exp_fields}
            for exp in (ledger_dict.get("experiments") or ())
        ],
    }


def _extract_candidate_dossier(request: ProposalRunRequest, prompt_digest: str) -> dict[str, Any] | None:
    sys_prompt = f"{load_v41_prompt_text('v41_stage_a_system')}\n\n{load_v41p_prompt_text('v41p_stage_a_addendum')}"
    ledger_json = json.dumps(build_stage_a_contract_payload(request.ledger.to_dict()), indent=2, ensure_ascii=False)
    user_prompt = load_v41p_prompt_text("v41p_stage_a_user").replace("{paper_text}", ledger_json)
    cache_key = CheckpointStore.make_key(
        ENGINE_TAG, "proposal_stage_a", prompt_digest,
        *CheckpointStore.evaluator_key_parts(request.evaluator), canonical_json_sha256(ledger_json),
    )
    return _complete_or_queue(
        StageCallSpec(
            cache_key=cache_key,
            stage="proposal_stage_a",
            result_field="proposal_stage_a",
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            validator=validate_v41p_stage_a_with_sidecar,
            record_template={"engine": ENGINE_TAG, "prompt_version": f"{ENGINE_TAG}:{prompt_digest}"},
        ),
        request.evaluator,
        request.checkpoint,
    )


def _rank_single_perm(
    rank_req: ListwiseRequest,
    perm_idx: int,
    evaluator: BaseOfflineEvaluator,
    checkpoint: CheckpointStore | None,
) -> tuple[list[str], str] | None:
    item_ids = list(rank_req.cards_by_id.keys())
    shuffled = list(item_ids)
    random.Random(rank_req.seed + perm_idx * 997).shuffle(shuffled)
    anon_ids = [f"Paper_{pos:02d}" for pos in range(1, len(item_ids) + 1)]
    anon_to_real = dict(zip(anon_ids, shuffled))
    blocks = "\n\n".join(f"### [{aid}]\n{rank_req.cards_by_id[anon_to_real[aid]]}" for aid in anon_ids)
    dim_upper, rubric_txt = _v41_stage_b_rubric_text("novelty")
    user_prompt = RANKING_FORK_PREFIX_TEMPLATE.format(
        n_papers=len(item_ids), id_list_str=", ".join(anon_ids), dossiers_block=blocks
    ) + RANKING_V41_DIM_SUFFIX.format(dim_upper=dim_upper, n_papers=len(item_ids), dim="novelty", rubric=rubric_txt)
    ck = CheckpointStore.make_key(
        ENGINE_TAG, "proposal_rank", rank_req.label, rank_req.prompt_digest,
        *CheckpointStore.evaluator_key_parts(evaluator), canonical_json_sha256(user_prompt),
    )
    parsed = _complete_or_queue(
        StageCallSpec(
            cache_key=ck, stage="proposal_rank", result_field="ranking_payload",
            system_prompt=load_v41_prompt_text("v41_stage_b_value_system"), user_prompt=user_prompt,
            validator=lambda obj, aids=anon_ids: {"ranking": _sanitize_ranking_list(obj.get("ranking"), aids, strict=True)},
            record_template={"expected_ids": anon_ids},
        ),
        evaluator, checkpoint,
    )
    if parsed is None:
        return None
    real_order = [anon_to_real[aid] for aid in parsed["ranking"]]
    return real_order, rank_req.candidate_id


def _rank_projection_against_peers(
    rank_req: ListwiseRequest,
    evaluator: BaseOfflineEvaluator,
    checkpoint: CheckpointStore | None,
) -> dict[str, Any] | None:
    item_ids = list(rank_req.cards_by_id.keys())
    id_to_idx = {pid: idx for idx, pid in enumerate(item_ids)}
    rankings_by_internal: list[list[int]] = []
    cand_positions: list[int] = []
    pending = False
    for perm_idx in range(rank_req.n_permutations):
        outcome = _rank_single_perm(rank_req, perm_idx, evaluator, checkpoint)
        if outcome is None:
            pending = True
            continue
        real_order, cand_id = outcome
        rankings_by_internal.append([id_to_idx[pid] for pid in real_order])
        cand_positions.append(real_order.index(cand_id) + 1)
    if pending:
        return None
    mean_pos = sum(cand_positions) / len(cand_positions)
    dispersion = float(np.std(np.array(cand_positions) / len(item_ids))) if len(cand_positions) > 1 else 0.0
    return {
        "listwise_pos": f"{round(mean_pos)}/{len(item_ids)}",
        "mean_pos": mean_pos,
        "perm_dispersion": round(dispersion, 4),
        "peer_order_ascending": _compute_peer_borda_order(item_ids, rankings_by_internal, rank_req.candidate_id),
    }


def _compute_peer_borda_order(
    item_ids: Sequence[str],
    rankings_by_internal: Sequence[Sequence[int]],
    candidate_id: str,
) -> list[str]:
    n_items = len(item_ids)
    peer_scores: list[tuple[float, str]] = []
    for idx, pid in enumerate(item_ids):
        if pid == candidate_id:
            continue
        mean_rank = sum(order.index(idx) / max(1, n_items - 1) for order in rankings_by_internal) / len(rankings_by_internal)
        score = compute_symmetric_borda({"novelty": 1.0 - mean_rank}, dims=("novelty",)).mean_score
        peer_scores.append((score, pid))
    peer_scores.sort(key=lambda pair: (pair[0], pair[1]))
    return [pid for _score, pid in peer_scores]


def _validate_duel_response(parsed: Mapping[str, Any]) -> dict[str, str]:
    winner = str(parsed.get("winner") or "").strip().upper()
    if winner not in ("A", "B"):
        raise ValueError(f"V-only duel winner must be 'A' or 'B', got {winner!r}.")
    return {"winner": winner, "reason": str(parsed.get("reason") or "").strip()}


def _run_swapped_v_duel(card_cand: str, card_peer: str, ctx: DuelContext, duel_label: str) -> str | None:
    sys_prompt = load_v41_prompt_text("v41_stage_b_value_system")
    outcomes: list[bool] = []
    pending = False
    for order_tag, (first, second, cand_slot) in (
        ("ab", (card_cand, card_peer, "A")),
        ("ba", (card_peer, card_cand, "B")),
    ):
        user_prompt = _V_DUEL_USER_TEMPLATE.format(card_a=first, card_b=second)
        ck = CheckpointStore.make_key(
            ENGINE_TAG, "proposal_duel", duel_label, order_tag, ctx.seed, ctx.prompt_digest,
            *CheckpointStore.evaluator_key_parts(ctx.evaluator), canonical_json_sha256(user_prompt),
        )
        res = _complete_or_queue(
            StageCallSpec(ck, "proposal_duel", "duel_payload", sys_prompt, user_prompt, _validate_duel_response),
            ctx.evaluator, ctx.checkpoint,
        )
        if res is None:
            pending = True
            continue
        outcomes.append(res["winner"] == cand_slot)
    if pending:
        return None
    if all(outcomes):
        return "win"
    return "loss" if not any(outcomes) else "undetermined"


def _permute_card_fields(card_text: str, vote_idx: int) -> str:
    """Create distinct field orderings so M=3 tiebreak votes are non-identical."""
    lines = card_text.splitlines()
    if vote_idx == 0 or len(lines) <= 2:
        return card_text
    if vote_idx == 1:
        return "\n".join(reversed(lines))
    shuffled = list(lines)
    random.Random(vote_idx * 131 + 17).shuffle(shuffled)
    return "\n".join(shuffled)


def _run_tiebreak_votes(
    card_cand: str,
    card_peer: str,
    request: ProposalRunRequest,
    prompt_digest: str,
) -> bool:
    votes = max(1, request.policy.tiebreak_votes_on_low_split)
    wins = 0
    for vote_idx in range(votes):
        c_var = _permute_card_fields(card_cand, vote_idx)
        p_var = _permute_card_fields(card_peer, vote_idx)
        ctx = DuelContext(request.evaluator, request.checkpoint, prompt_digest, request.seed + 777 + vote_idx * 31)
        outcome = _run_swapped_v_duel(c_var, p_var, ctx, f"tiebreak_low_v{vote_idx}")
        if outcome == "win":
            wins += 1
    _flush_pending_wave(request.evaluator, "proposal_duel")
    return wins > (votes // 2)


def _run_value_prosecution(request: ProposalRunRequest, p_in: _ProsecutionInput) -> list[dict[str, Any]]:
    pros_usr = (
        f"=== CANDIDATE CONDITIONAL VALUE CARD ===\n{p_in.cand_card}\n\n"
        f"=== MATCHED PEER CONDITIONAL VALUE CARDS ===\n{p_in.peer_cards_text}\n\n"
        f"=== COMPARATOR SET (declared_closest_priors U J=2 nearest peers) ===\n{p_in.comparators_text}"
    )
    pros_ck = CheckpointStore.make_key(
        ENGINE_TAG, "proposal_prosecutor", p_in.prompt_digest,
        *CheckpointStore.evaluator_key_parts(request.evaluator), canonical_json_sha256(pros_usr),
    )
    pros_out = _complete_or_queue(
        StageCallSpec(
            pros_ck, "proposal_prosecutor", "prosecutor_payload",
            load_v41p_prompt_text("v41p_value_prosecutor_system"), pros_usr, validate_v41p_prosecutor_payload,
        ),
        request.evaluator, request.checkpoint,
    )
    _flush_pending_wave(request.evaluator, "proposal_prosecutor")
    objections = pros_out["objections"] if pros_out else []
    if not objections:
        return []
    cross_usr = (
        f"=== CANDIDATE CARD ===\n{p_in.cand_card}\n\n"
        f"=== COMPARATOR SET ===\n{p_in.comparators_text}\n\n"
        f"=== PROSECUTOR OBJECTIONS ===\n{json.dumps(objections, indent=2, ensure_ascii=False)}"
    )
    cross_ck = CheckpointStore.make_key(
        ENGINE_TAG, "proposal_crosscheck", p_in.prompt_digest,
        *CheckpointStore.evaluator_key_parts(request.evaluator), canonical_json_sha256(cross_usr),
    )
    cross_out = _complete_or_queue(
        StageCallSpec(
            cross_ck, "proposal_crosscheck", "crosscheck_payload",
            load_v41p_prompt_text("v41p_value_crosscheck_system"), cross_usr, validate_v41p_crosscheck_payload,
        ),
        request.evaluator, request.checkpoint,
    )
    _flush_pending_wave(request.evaluator, "proposal_crosscheck")
    verdict_map = {v["objection_id"]: v for v in (cross_out["verdicts"] if cross_out else ())}
    return [{**obj, **verdict_map.get(obj["objection_id"], {"verdict": "unresolved", "addressable_by_experiment": True})} for obj in objections]


def _run_measured_h_filter(request: ProposalRunRequest, prompt_digest: str) -> list[str]:
    measured_exps = [exp for exp in request.ledger.experiments if exp.evidence_status == "measured"]
    if not measured_exps:
        return []
    sub_ledger = json.dumps([asdict(exp) for exp in measured_exps], indent=2, ensure_ascii=False)
    pros_ck = CheckpointStore.make_key(
        ENGINE_TAG, "stage_c_prosecutor_measured", prompt_digest,
        *CheckpointStore.evaluator_key_parts(request.evaluator), canonical_json_sha256(sub_ledger),
    )
    pros_out = _complete_or_queue(
        StageCallSpec(
            pros_ck, "stage_c_prosecutor", "charges",
            load_v41_prompt_text("v41_stage_c_prosecutor_system"), f"MEASURED SUB-LEDGER:\n{sub_ledger}",
            validate_v41_prosecutor_payload,
        ),
        request.evaluator, request.checkpoint,
    )
    _flush_pending_wave(request.evaluator, "stage_c_prosecutor")
    charges = pros_out["charges"] if pros_out else []
    if not charges:
        return []
    expected_ids = [charge["charge_id"] for charge in charges]
    def_ck = CheckpointStore.make_key(
        ENGINE_TAG, "stage_c_defender_measured", prompt_digest,
        *CheckpointStore.evaluator_key_parts(request.evaluator), canonical_json_sha256({"sub_ledger": sub_ledger, "charges": charges}),
    )
    def_out = _complete_or_queue(
        StageCallSpec(
            def_ck, "stage_c_defender", "resolutions",
            load_v41_prompt_text("v41_stage_c_defender_system"),
            f"MEASURED SUB-LEDGER:\n{sub_ledger}\n\nCHARGES:\n{json.dumps(charges, ensure_ascii=False)}",
            lambda obj, cids=expected_ids: validate_v41_defender_charge_coverage(validate_v41_defender_payload(obj), cids),
            {"expected_charge_ids": expected_ids},
        ),
        request.evaluator, request.checkpoint,
    )
    _flush_pending_wave(request.evaluator, "stage_c_defender")
    return [
        res["charge_id"]
        for res in (def_out["resolutions"] if def_out else ())
        if res.get("verification_status") == "contradicted" and res.get("impact") == "thesis_fatal"
    ]


def _pick_strongest_objection(objections: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    active = [obj for obj in objections if obj.get("verdict") != "dismissed"]
    if not active:
        return None
    priority = {"sustained": 0, "unresolved": 1}
    ordered = sorted(
        active,
        key=lambda obj: (priority.get(str(obj.get("verdict") or "unresolved"), 2), 0 if not obj.get("addressable_by_experiment", True) else 1),
    )
    return dict(ordered[0])


def _claim_closure_count(ledger: ProposalLedger, start_ids: Sequence[str]) -> int:
    dependents: dict[str, list[str]] = {c.id: [] for c in ledger.claims}
    for claim in ledger.claims:
        for dep in claim.depends_on:
            dependents.setdefault(dep, []).append(claim.id)
    visited = set(start_ids)
    stack = list(start_ids)
    while stack:
        current = stack.pop()
        for nxt in dependents.get(current, ()):
            if nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    return len(visited)


def _build_probe_targets(ledger: ProposalLedger, cand_dossier: Mapping[str, Any]) -> list[dict[str, Any]]:
    sidecar = cand_dossier.get("_v41p_sidecar") or {}
    admitted = check_probe_admission([asdict(exp) for exp in ledger.experiments], ledger.success_contract.min_effect_delta)
    admitted_map = {row["exp_id"]: bool(row["admissible"]) for row in admitted}
    risk_list = [r for r in (sidecar.get("riskiest_assumptions") or ()) if isinstance(r, Mapping)]
    targets: list[dict[str, Any]] = []
    for idx, exp in enumerate(ledger.experiments):
        exp_claims = set(exp.target_claim_ids)
        overlap_match = next(
            (risk for risk in risk_list if exp_claims & set(risk.get("depends_claims") or ())),
            None,
        )
        matched_risk = overlap_match if overlap_match is not None else (risk_list[idx] if idx < len(risk_list) else {})
        assumption_txt = str(matched_risk.get("assumption") or exp.intervention)[:180]
        targets.append(
            {
                "exp_id": exp.exp_id,
                "assumption": assumption_txt,
                "probe_kind": exp.probe_kind,
                "predictions": dict(exp.predictions),
                "reconsider_if": exp.reconsider_if,
                "decision_flip_leverage": _claim_closure_count(ledger, exp.target_claim_ids),
                "cost_tier": exp.cost_tier,
                "admissible": admitted_map.get(exp.exp_id, False),
            }
        )
    if not targets and risk_list:
        for idx, risk in enumerate(risk_list, start=1):
            adm = check_probe_admission([{"exp_id": f"R{idx}", "intervention": risk.get("cheapest_test"), "predictions": risk.get("predictions")}], ledger.success_contract.min_effect_delta)[0]["admissible"]
            targets.append({**dict(risk), "decision_flip_leverage": _claim_closure_count(ledger, risk.get("depends_claims") or ()), "admissible": adm})
    return targets


def _format_comparator_text(ledger: ProposalLedger, nearest_peers: Sequence[PeerCardRecord]) -> str:
    lines = [
        f"- DeclaredPrior `{p.title}`: {p.mechanism_summary} | Claimed diff: {p.claimed_diff}"
        for p in ledger.declared_closest_priors
    ]
    for peer in nearest_peers:
        pbc = peer.dossier.dossier.get("prior_baseline_context") or {}
        lines.append(f"- NearestPeer `{peer.paper_id}` ({peer.title}): {peer.dossier.dossier.get('paper_core_claim', '')} | Delta: {pbc.get('claimed_breakthrough_delta', '')}")
    return "\n".join(lines) or "None provided."


def _compute_delta_report(
    previous_record: Mapping[str, Any] | None,
    state: _EvalRunState,
    outcome: _GateOutcomeState,
) -> dict[str, Any]:
    if not previous_record:
        return {
            "present": False, "previous_attempt_key": None, "new_measured_entry_ids": [],
            "bracket_shift_summary": None, "measured_vs_delta_summary": None,
            "objections_resolved": [], "objections_new": [], "objections_unchanged": [], "retired_probe_targets": [],
        }
    prev_measured = set(previous_record.get("measured_entry_ids") or ())
    new_ids = sorted(set(outcome.measured_ids) - prev_measured)
    prev_sustained = {
        str(o["objection_id"])
        for o in (previous_record.get("all_objections") or ([previous_record["surviving_objection"]] if previous_record.get("surviving_objection") else []))
        if o and o.get("verdict") == "sustained"
    }
    curr_sustained = {str(o["objection_id"]) for o in outcome.objections if o.get("verdict") == "sustained"}
    delta = state.ledger_dict["success_contract"].get("min_effect_delta")
    mv_d = None
    if outcome.primary_measured_eff is not None:
        mv_d = f"measured={outcome.primary_measured_eff:+g} vs delta={delta} (gate_b={outcome.primary_gate_b_state})"
    return {
        "present": True,
        "previous_attempt_key": previous_record.get("attempt_key"),
        "new_measured_entry_ids": new_ids,
        "bracket_shift_summary": f"regime={outcome.regime_label}; attributed_to={','.join(new_ids) or 'none'}",
        "measured_vs_delta_summary": mv_d,
        "objections_resolved": sorted(prev_sustained - curr_sustained),
        "objections_new": sorted(curr_sustained - prev_sustained),
        "objections_unchanged": sorted(prev_sustained & curr_sustained),
        "retired_probe_targets": new_ids,
    }


def _select_n_perms(profile: str) -> int:
    return {"economy": 1, "interactive": 3, "robust": 5}.get(profile, 3)


def _eval_context_digest(
    prompt_digest: str,
    peer_set_digest: str,
    evaluator: BaseOfflineEvaluator,
    policy: GatePolicy,
) -> str:
    return canonical_json_sha256(
        {
            "engine": ENGINE_TAG,
            "prompt_digest": prompt_digest,
            "peer_set_digest": peer_set_digest,
            "evaluator": list(CheckpointStore.evaluator_key_parts(evaluator)),
            "policy_digest": compute_policy_digest(policy),
        }
    )


def _build_peer_cards(peers: Sequence[PeerCardRecord]) -> dict[str, str]:
    return {peer.paper_id: render_conditional_value_card(peer.dossier, ProjectionSpec(scenario="peer")) for peer in peers}


def _build_attempt_cache_hit(cached_record: Mapping[str, Any], attempt_key: str) -> dict[str, Any]:
    replay = dict(cached_record)
    replay["attempt_key"] = attempt_key
    replay["cache_hit"] = True
    replay["cache_reason"] = "no_new_evidence"
    return replay


def _enforce_attempt_budget(
    request: ProposalRunRequest,
    contract_digest: str,
    measured_digest: str,
) -> str | None:
    if request.checkpoint is None:
        return None
    history_key = f"proposal_ledger_history:{request.ledger.cluster_id}:{request.gate_stage}"
    stored = request.checkpoint.get(history_key) or {}
    seen = list(stored.get("seen_contract_digests") or [])
    if contract_digest in seen or not seen:
        return None
    if stored.get("last_measured_digest") != measured_digest:
        return None
    if stored.get("sealed"):
        forks = int(stored.get("contract_forks_used", 0)) + 1
        if forks > request.policy.max_contract_forks_per_cluster:
            msg = f"Contract fork budget exceeded ({forks} > {request.policy.max_contract_forks_per_cluster})."
            if request.ledger.mode == "cbe_gate":
                raise ValueError(msg)
            return msg
    else:
        revs = int(stored.get("draft_revisions_used", 0)) + 1
        if revs > request.policy.max_draft_revisions:
            msg = f"Draft revision budget exceeded ({revs} > {request.policy.max_draft_revisions}) without new measured evidence."
            if request.ledger.mode == "cbe_gate":
                raise ValueError(msg)
            return msg
    return None


def _record_attempt_history(
    request: ProposalRunRequest,
    contract_digest: str,
    measured_digest: str,
    routing_decision: str,
) -> None:
    if request.checkpoint is None:
        return
    history_key = f"proposal_ledger_history:{request.ledger.cluster_id}:{request.gate_stage}"
    stored = request.checkpoint.get(history_key) or {}
    seen = list(stored.get("seen_contract_digests") or [])
    sealed = bool(stored.get("sealed")) or routing_decision == "pass_to_probe"
    draft_revs = int(stored.get("draft_revisions_used", 0))
    forks = int(stored.get("contract_forks_used", 0))
    if seen and contract_digest not in seen and stored.get("last_measured_digest") == measured_digest:
        if stored.get("sealed"):
            forks += 1
        else:
            draft_revs += 1
    if contract_digest not in seen:
        seen.append(contract_digest)
    request.checkpoint.put(
        history_key,
        {
            "seen_contract_digests": seen,
            "last_measured_digest": measured_digest,
            "sealed": sealed,
            "draft_revisions_used": draft_revs,
            "contract_forks_used": forks,
        },
    )


def _resolve_anchors(
    request: ProposalRunRequest,
    min_rank: Mapping[str, Any],
    nearest_peers: Sequence[PeerCardRecord],
) -> tuple[str, dict[str, str]]:
    prev_peer_set = (request.previous_record or {}).get("peer_set") or {}
    if prev_peer_set.get("residual_anchors"):
        return str(prev_peer_set.get("cohort_status") or "ok"), dict(prev_peer_set["residual_anchors"])
    nearest_ids = {peer.paper_id for peer in nearest_peers}
    residual_order = [pid for pid in min_rank["peer_order_ascending"] if pid not in nearest_ids]
    return partition_residual_peers(residual_order, request.policy)


def _run_anchor_duels(
    null_card: str,
    min_card: str,
    peer_cards: Mapping[str, str],
    residual_anchors: Mapping[str, str],
    duel_ctx: DuelContext,
) -> tuple[dict[str, str], dict[str, str]]:
    null_duels: dict[str, str] = {}
    min_duels: dict[str, str] = {}
    for stratum, anchor_id in residual_anchors.items():
        null_res = _run_swapped_v_duel(null_card, peer_cards[anchor_id], duel_ctx, f"null_{stratum}")
        min_res = _run_swapped_v_duel(min_card, peer_cards[anchor_id], duel_ctx, f"min_{stratum}")
        if null_res is not None:
            null_duels[stratum] = null_res
        if min_res is not None:
            min_duels[stratum] = min_res
    return null_duels, min_duels


def _run_nearest_duels(
    min_card: str,
    peer_cards: Mapping[str, str],
    nearest_peers: Sequence[PeerCardRecord],
    duel_ctx: DuelContext,
) -> list[dict[str, str]]:
    duels: list[dict[str, str]] = []
    for peer in nearest_peers:
        near_res = _run_swapped_v_duel(min_card, peer_cards[peer.paper_id], duel_ctx, f"near_{peer.paper_id}")
        if near_res is not None:
            duels.append({"peer_id": peer.paper_id, "outcome": near_res})
    return duels


def _run_gate_45_upside_rerank(
    request: ProposalRunRequest,
    cand_dossier: Mapping[str, Any],
    peer_cards: Mapping[str, str],
    measured_eff: float,
    residual_anchors: Mapping[str, str],
    prompt_digest: str,
) -> tuple[str, str, dict[str, str]]:
    upside_card = render_conditional_value_card(
        cand_dossier,
        ProjectionSpec(
            scenario="realized", candidate_delta=measured_eff,
            primary_metric=request.ledger.success_contract.primary_metric,
            baseline_label=str(request.ledger.problem_and_hypothesis.get("baseline_B_star") or "prior"),
            intended_scope=str(request.ledger.problem_and_hypothesis.get("intended_scope") or ""),
            is_candidate=True,
        ),
    )
    upside_rank = _rank_projection_against_peers(
        ListwiseRequest({**peer_cards, "__CAND__": upside_card}, "__CAND__", _select_n_perms(request.profile), request.seed + 31, "realized_upside", prompt_digest),
        request.evaluator, request.checkpoint,
    )
    _flush_pending_wave(request.evaluator, "proposal_rank")
    if upside_rank is None:
        raise RuntimeError("Missing upside ranking payload after flush.")
    duel_ctx = DuelContext(request.evaluator, request.checkpoint, prompt_digest, request.seed + 31)
    duels: dict[str, str] = {}
    for stratum, anchor_id in residual_anchors.items():
        outcome = _run_swapped_v_duel(upside_card, peer_cards[anchor_id], duel_ctx, f"upside_{stratum}")
        if outcome is not None:
            duels[stratum] = outcome
    _flush_pending_wave(request.evaluator, "proposal_duel")
    return upside_card, str(upside_rank["listwise_pos"]), duels


def _select_primary_measured(ledger: ProposalLedger) -> ProposalExperiment | None:
    measured = [exp for exp in ledger.experiments if exp.evidence_status == "measured"]
    if not measured:
        return None
    primaries = [exp for exp in measured if exp.is_primary]
    if len(primaries) == 1:
        return primaries[0]
    if len(measured) == 1:
        return measured[0]
    raise ValueError("Multiple measured experiments require exactly one marked is_primary=True.")


def _evaluate_gate_15_outcome(request: ProposalRunRequest, state: _EvalRunState) -> _GateOutcomeState:
    cost_tier = request.ledger.experiments[0].cost_tier if request.ledger.experiments else "low"
    gate_input = Gate15Input(
        min_success_duels=state.min_duels,
        nearest_peer_duels=[row["outcome"] for row in state.nearest_duels],
        admissible_discriminating_probe=any(bool(t["admissible"]) for t in state.probe_targets),
        cohort_status=state.cohort_status,
        consequential_diagnostic=state.conseq_diag,
        objections=state.objections,
        probe_cost_tier=cost_tier,
        draft_revision=request.ledger.draft_revision,
    )
    decision = decide_gate_1_5(gate_input, request.policy)
    tiebreak_used = False
    tiebreak_clears = False
    if decision.decision == "ESCALATE_TIEBREAK" and "low" in state.residual_anchors:
        tiebreak_used = True
        anchor_card = state.peer_cards[state.residual_anchors["low"]]
        tiebreak_clears = _run_tiebreak_votes(state.min_card, anchor_card, request, state.prompt_digest)
        decision = decide_gate_1_5(
            Gate15Input(**{**asdict(gate_input), "tiebreak_escalation_used": True, "tiebreak_clears_low": tiebreak_clears}),
            request.policy,
        )
    measured_exps = [exp for exp in request.ledger.experiments if exp.evidence_status == "measured"]
    primary_exp = measured_exps[0] if len(measured_exps) == 1 else next((e for e in measured_exps if e.is_primary), None)
    interactive_regime = "interactive_measured_update" if measured_exps else "A_exact_replay"
    return _GateOutcomeState(
        decision=decision,
        regime_label=interactive_regime,
        realized_block={"applicable": False, "regime": interactive_regime, "listwise_pos": None, "anchor_duels": {"low": None, "mid": None, "high": None}, "nearest_peer_distinction_clear": None},
        h_fatal=[],
        closed_objection_ids=[],
        tiebreak_used=tiebreak_used,
        tiebreak_clears=tiebreak_clears,
        primary_measured_eff=primary_exp.measured_effect if primary_exp else None,
        primary_gate_b_state=primary_exp.gate_b_state if primary_exp else None,
        null_passed_gate15=state.null_duels.get("low") == "win",
        measured_ids=[exp.exp_id for exp in measured_exps],
        objections=list(state.objections),
        rhetoric_retry_warning=state.rhetoric_retry_warning,
    )


def _evaluate_gate_45_outcome(request: ProposalRunRequest, state: _EvalRunState) -> _GateOutcomeState:
    primary_exp = _select_primary_measured(request.ledger)
    measured_eff = primary_exp.measured_effect if primary_exp else None
    gb_state = primary_exp.gate_b_state if primary_exp else None
    rep_passed = bool(primary_exp.replication_passed) if (primary_exp and primary_exp.replication_passed is not None) else (gb_state == "PERSISTENT")
    prev = request.previous_record or {}
    prev_null_low = (((prev.get("value_bracket") or {}).get("null_diagnostic") or {}).get("anchor_duels") or {}).get("low")
    prev_snap = (prev.get("ledger_snapshot") or {}).get("contract") or {}
    prev_ledger_view = {
        "problem_and_hypothesis": {"intended_scope": prev_snap.get("intended_scope", "")},
        "success_contract": {"primary_metric": prev_snap.get("primary_metric", ""), "min_effect_delta": prev_snap.get("min_effect_delta")},
        "experiments": [{"artifact_sha256": sha} for sha in (prev_snap.get("artifacts") or ())],
    }
    if prev_snap:
        inv = check_regime_b_invariants(RegimeBCheckInput(prev_ledger_view, state.ledger_dict, gb_state, prev_null_low == "win"))
        if not inv["valid"]:
            raise ValueError(f"Regime B non-degradation violation: {', '.join(inv['violations'])}")
        null_passed = bool(inv["null_diagnostic_reuse_allowed"])
    else:
        null_passed = prev_null_low == "win" or state.null_duels.get("low") == "win"

    delta = request.ledger.success_contract.min_effect_delta
    contract_changed = bool(prev.get("registered_contract_digest")) and prev["registered_contract_digest"] != state.ledger_dict["registered_contract_digest"]
    pros_card = state.min_card
    if gb_state in {"DISCONFIRMED", "RESOLVED"}:
        regime_label, realized_pos, realized_duels, pros_card = "B_null_reuse", state.null_rank["listwise_pos"], state.null_duels, state.null_card
    elif contract_changed or (delta is not None and measured_eff is not None and measured_eff >= request.policy.regime_b_upside_multiplier * delta and state.cohort_status == "ok"):
        eff_val = measured_eff if measured_eff is not None else (delta or 0.0)
        pros_card, realized_pos, realized_duels = _run_gate_45_upside_rerank(request, state.cand_dossier, state.peer_cards, eff_val, state.residual_anchors, state.prompt_digest)
        regime_label = "B_forked_rerank"
    else:
        prev_min = ((prev.get("value_bracket") or {}).get("min_success_at_delta") or {})
        regime_label = "A_exact_replay"
        realized_pos = prev_min.get("listwise_pos") or state.min_rank["listwise_pos"]
        realized_duels = prev_min.get("anchor_duels") or state.min_duels

    # Prosecute the realized card rather than the pre-probe delta card.
    realized_objs = _run_value_prosecution(
        request,
        _ProsecutionInput(
            pros_card,
            "\n\n".join(f"### [{pid}]\n{txt}" for pid, txt in state.peer_cards.items()),
            _format_comparator_text(request.ledger, state.nearest_peers),
            state.prompt_digest,
        ),
    )
    h_fatal = _run_measured_h_filter(request, state.prompt_digest)
    closed_ids = sorted({oid for exp in request.ledger.experiments if exp.evidence_status == "measured" and exp.artifact_sha256 for oid in exp.closes_objection_ids})
    decision = decide_gate_4_5(
        Gate45Input(
            gate_b_state=gb_state, replication_passed=rep_passed, measured_effect=measured_eff, contract_delta=delta,
            realized_mid_outcome=realized_duels.get("mid", "undetermined"), objections=realized_objs,
            h_filter_fatal_contradictions=h_fatal,
            unresolved_claim_ids_at_probe_scale=request.ledger.scale_up_plan.unresolved_claim_ids_at_probe_scale,
            mdl_gain=request.ledger.compress_summary.mdl_gain, y_new_verified=bool(request.ledger.compress_summary.y_new_verified),
            closed_objection_ids=closed_ids, null_diagnostic_passed_gate15=null_passed,
        ),
        request.policy,
    )
    realized_block = {
        "applicable": True, "regime": regime_label, "listwise_pos": realized_pos,
        "anchor_duels": {s: realized_duels.get(s) for s in ("low", "mid", "high")},
        "nearest_peer_distinction_clear": "nearest_peer_subsumption_or_trivial" not in decision.failed_conditions,
        "gate_b_state": gb_state, "replication_passed": rep_passed, "measured_effect": measured_eff,
    }
    return _GateOutcomeState(
        decision=decision, regime_label=regime_label, realized_block=realized_block, h_fatal=h_fatal,
        closed_objection_ids=closed_ids, tiebreak_used=False, tiebreak_clears=False,
        primary_measured_eff=measured_eff, primary_gate_b_state=gb_state, null_passed_gate15=null_passed,
        measured_ids=[exp.exp_id for exp in request.ledger.experiments if exp.evidence_status == "measured"],
        objections=list(realized_objs),
        rhetoric_retry_warning=state.rhetoric_retry_warning,
    )


def _assemble_proposal_record(
    request: ProposalRunRequest,
    state: _EvalRunState,
    outcome: _GateOutcomeState,
) -> dict[str, Any]:
    is_gate_45 = request.gate_stage == "Gate_4_5_Post_Probe_ScaleUp"
    prev_min_block = ((request.previous_record or {}).get("value_bracket") or {}).get("min_success_at_delta") or {}
    delta = request.ledger.success_contract.min_effect_delta
    replaying = is_gate_45 and outcome.regime_label == "A_exact_replay"
    record: dict[str, Any] = {
        "schema_version": "cbe.novelty_gate_record.v1",
        "engine": ENGINE_TAG,
        "calibrated": False,
        "mode": request.ledger.mode,
        "gate_id": f"{'G45' if is_gate_45 else 'G15'}-{state.attempt_key[:8]}",
        "gate_stage": request.gate_stage,
        "target_cluster_or_explanation_id": request.ledger.cluster_id,
        "contract_revision": request.ledger.contract_revision,
        "parent_contract_digest": request.ledger.parent_contract_digest,
        "draft_revision": request.ledger.draft_revision,
        "registered_contract_digest": state.ledger_dict["registered_contract_digest"],
        "measured_evidence_digest": compute_measured_evidence_digest(state.ledger_dict),
        "evaluation_context_digest": state.ctx_digest,
        "measured_entry_ids": outcome.measured_ids,
        "attempt_key": state.attempt_key,
        "engine_meta": {"prompt_version": f"{ENGINE_TAG}:{state.prompt_digest}", "prompt_digest": state.prompt_digest, "evaluator_models": [f"{request.evaluator.provider}:{request.evaluator.model}"]},
        "peer_set": {
            "venue": request.ledger.venue, "year": request.ledger.year, "k_total": len(request.peers),
            "peer_ids": state.peer_ids, "peer_set_digest": state.peer_set_digest,
            "nearest_peers": [peer.paper_id for peer in state.nearest_peers],
            "residual_anchors": state.residual_anchors, "cohort_status": state.cohort_status,
        },
        "value_bracket": {
            "exploratory_no_delta": delta is None,
            "upside_required": outcome.decision.upside_required,
            "probe_cap_at_min_delta": outcome.decision.probe_cap_at_min_delta,
            "null_diagnostic": {"listwise_pos": state.null_rank["listwise_pos"], "anchor_duels": state.null_duels, "replayed_from": request.previous_record["attempt_key"] if (is_gate_45 and request.previous_record) else None},
            "min_success_at_delta": {
                "delta": delta, "anchor_type": request.ledger.success_contract.delta_justification.anchor_type,
                "listwise_pos": prev_min_block.get("listwise_pos") if replaying else state.min_rank["listwise_pos"],
                "anchor_duels": prev_min_block.get("anchor_duels") if replaying else state.min_duels,
                "nearest_peer_duels": state.nearest_duels, "tiebreak_escalation_used": outcome.tiebreak_used,
                "tiebreak_clears_low": outcome.tiebreak_clears,
                "replayed_from": request.previous_record["attempt_key"] if (replaying and request.previous_record) else None,
            },
            "realized": outcome.realized_block,
            "perm_dispersion": state.min_rank["perm_dispersion"],
            "undetermined_duels": [s for s, v in state.min_duels.items() if v == "undetermined"],
        },
        "all_objections": list(outcome.objections),
        "surviving_objection": _pick_strongest_objection(outcome.objections),
        "rhetoric_retry_warning": outcome.rhetoric_retry_warning,
        "probe_targets": state.probe_targets,
        "gate_checks": {
            "consequential_diagnostic": state.conseq_diag,
            "h_filter_fatal_contradictions": outcome.h_fatal,
            "unresolved_claim_ids_at_probe_scale": list(request.ledger.scale_up_plan.unresolved_claim_ids_at_probe_scale),
            "mdl_gain": request.ledger.compress_summary.mdl_gain,
            "y_new_verified": bool(request.ledger.compress_summary.y_new_verified),
            "closed_objection_ids": outcome.closed_objection_ids,
            "null_diagnostic_passed_gate15": outcome.null_passed_gate15,
            "scale_up_necessity_passed": ("scale_up_necessity_empty" not in outcome.decision.failed_conditions) if is_gate_45 else None,
            "toy_guard_mdl_passed": ("toy_guard_mdl_failed" not in outcome.decision.failed_conditions) if is_gate_45 else None,
        },
        "delta_report": _compute_delta_report(request.previous_record, state, outcome),
        "lints": {
            "pass1_open_comparisons": lint_pass1_open_comparisons(state.cand_dossier, state.ledger_dict) if not is_gate_45 else [],
            "parity_card_blinding": lint_parity_card_blinding(state.min_card) + lint_parity_card_blinding(state.null_card),
        },
        "hold_reason": outcome.decision.hold_reason,
        "ledger_snapshot": {
            "contract": {
                "primary_metric": request.ledger.success_contract.primary_metric,
                "min_effect_delta": delta,
                "intended_scope": str(request.ledger.problem_and_hypothesis.get("intended_scope") or ""),
                "artifacts": [exp.artifact_sha256 for exp in request.ledger.experiments if exp.artifact_sha256],
            },
            "comparisons_status": [
                {"exp_id": exp.exp_id, "evidence_status": exp.evidence_status, "measured_effect": exp.measured_effect, "gate_b_state": exp.gate_b_state}
                for exp in request.ledger.experiments
            ],
        },
        "cache_hit": False,
    }
    policy_app = apply_policy(record, request.policy)
    record["routing_decision"] = policy_app.routing_decision
    record["routing_reason"] = policy_app.reason
    record["hold_reason"] = policy_app.hold_reason
    return record


def _prepare_eval_state(request: ProposalRunRequest, ledger_dict: dict[str, Any]) -> tuple[_EvalRunState | None, dict[str, Any] | None]:
    prompt_digest = v41p_prompt_digest()
    contract_digest = ledger_dict["registered_contract_digest"]
    measured_digest = compute_measured_evidence_digest(ledger_dict)
    peer_ids = [peer.paper_id for peer in request.peers]
    peer_set_digest = canonical_json_sha256(sorted(peer_ids))
    ctx_digest = _eval_context_digest(prompt_digest, peer_set_digest, request.evaluator, request.policy)
    attempt_key = compute_attempt_key(AttemptKeyParts(request.ledger.cluster_id, request.gate_stage, contract_digest, measured_digest, ctx_digest))
    attempt_cache_key = f"proposal_attempt:{attempt_key}"
    if request.checkpoint is not None and request.previous_record is None:
        cached = request.checkpoint.get(attempt_cache_key)
        if isinstance(cached, dict) and isinstance(cached.get("record"), dict):
            return None, _build_attempt_cache_hit(cached["record"], attempt_key)

    retry_warning = _enforce_attempt_budget(request, contract_digest, measured_digest)
    cand_dossier = _extract_candidate_dossier(request, prompt_digest)
    _flush_pending_wave(request.evaluator, "proposal_stage_a")
    if cand_dossier is None:
        raise RuntimeError("Missing candidate dossier after proposal_stage_a wave.")
    peer_cards = _build_peer_cards(request.peers)
    delta = request.ledger.success_contract.min_effect_delta
    base_kwargs = {
        "primary_metric": request.ledger.success_contract.primary_metric,
        "baseline_label": str(request.ledger.problem_and_hypothesis.get("baseline_B_star") or "prior"),
        "intended_scope": str(request.ledger.problem_and_hypothesis.get("intended_scope") or ""),
        "null_exclusion_note": request.ledger.success_contract.decision_consequence_if_null,
        "is_candidate": True,
    }
    null_card = render_conditional_value_card(cand_dossier, ProjectionSpec(scenario="null_diagnostic", **base_kwargs))
    min_card = render_conditional_value_card(cand_dossier, ProjectionSpec(scenario="min_success", candidate_delta=delta, **base_kwargs))
    n_perms = _select_n_perms(request.profile)
    # Two isolated (K+1) listwise calls keep null_diagnostic and min_success blind to each other.
    null_rank = _rank_projection_against_peers(ListwiseRequest({**peer_cards, "__CAND__": null_card}, "__CAND__", n_perms, request.seed, "null_diagnostic", prompt_digest), request.evaluator, request.checkpoint)
    min_rank = _rank_projection_against_peers(ListwiseRequest({**peer_cards, "__CAND__": min_card}, "__CAND__", n_perms, request.seed + 13, "min_success", prompt_digest), request.evaluator, request.checkpoint)
    _flush_pending_wave(request.evaluator, "proposal_rank")
    if null_rank is None or min_rank is None:
        raise RuntimeError("Missing ranking output after proposal_rank wave.")
    nearest_peers = select_retrieval_nearest_peers(request.ledger, request.peers, request.policy.j_nearest)
    cohort_status, residual_anchors = _resolve_anchors(request, min_rank, nearest_peers)
    duel_ctx = DuelContext(request.evaluator, request.checkpoint, prompt_digest, request.seed)
    null_duels, min_duels = ({}, {}) if (delta is None or cohort_status != "ok") else _run_anchor_duels(null_card, min_card, peer_cards, residual_anchors, duel_ctx)
    nearest_duels = _run_nearest_duels(min_card, peer_cards, nearest_peers, duel_ctx)
    _flush_pending_wave(request.evaluator, "proposal_duel")
    objections = _run_value_prosecution(
        request,
        _ProsecutionInput(min_card, "\n\n".join(f"### [{pid}]\n{txt}" for pid, txt in peer_cards.items()), _format_comparator_text(request.ledger, nearest_peers), prompt_digest),
    )
    probe_targets = _build_probe_targets(request.ledger, cand_dossier)
    state = _EvalRunState(
        ledger_dict=ledger_dict, prompt_digest=prompt_digest, peer_ids=peer_ids, peer_set_digest=peer_set_digest,
        ctx_digest=ctx_digest, attempt_key=attempt_key, attempt_cache_key=attempt_cache_key, cand_dossier=cand_dossier,
        peer_cards=peer_cards, null_card=null_card, min_card=min_card, null_rank=null_rank, min_rank=min_rank,
        nearest_peers=nearest_peers, cohort_status=cohort_status, residual_anchors=residual_anchors,
        null_duels=null_duels, min_duels=min_duels, nearest_duels=nearest_duels, objections=objections,
        probe_targets=probe_targets, conseq_diag=check_consequential_diagnostic(ledger_dict, probe_targets),
        rhetoric_retry_warning=retry_warning,
    )
    return state, None


def run_proposal_check(request: ProposalRunRequest) -> dict[str, Any]:
    """Execute the unified v4_1p proposal-check engine across Issue #126 and CBE gates."""
    ledger_dict = request.ledger.to_dict()
    method_violations = check_method_state_guard(ledger_dict)
    if method_violations:
        raise ValueError(f"Method Generation Gate violation: {'; '.join(method_violations)}")
    verify_frozen_peers(request.peers, request.previous_record)

    prompt_digest = v41p_prompt_digest()
    contract_digest = ledger_dict["registered_contract_digest"]
    measured_digest = compute_measured_evidence_digest(ledger_dict)
    peer_set_digest = canonical_json_sha256(sorted(peer.paper_id for peer in request.peers))
    ctx_digest = _eval_context_digest(prompt_digest, peer_set_digest, request.evaluator, request.policy)
    attempt_key = compute_attempt_key(AttemptKeyParts(request.ledger.cluster_id, request.gate_stage, contract_digest, measured_digest, ctx_digest))
    if request.previous_record and request.previous_record.get("attempt_key") == attempt_key:
        return _build_attempt_cache_hit(request.previous_record, attempt_key)

    state, cache_hit = _prepare_eval_state(request, ledger_dict)
    if cache_hit is not None or state is None:
        if cache_hit is None:
            raise RuntimeError("Evaluation state missing without cache hit.")
        return cache_hit
    outcome = (
        _evaluate_gate_45_outcome(request, state)
        if request.gate_stage == "Gate_4_5_Post_Probe_ScaleUp"
        else _evaluate_gate_15_outcome(request, state)
    )
    record = _assemble_proposal_record(request, state, outcome)
    _record_attempt_history(request, contract_digest, measured_digest, record["routing_decision"])
    if request.checkpoint is not None:
        request.checkpoint.put(state.attempt_cache_key, {"record": record})
    return record
