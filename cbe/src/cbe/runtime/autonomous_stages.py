"""Full unattended pure-CLI autonomous stage engine for CBE v1 (S3..S17 + S11A)."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from p_accept.blind import extract_pdf_text_geometry_clean
from p_accept.dossier import extract_dossier
from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore
from p_accept.presets import search_preset_peers
from p_accept.proposal import load_proposal_ledger_yaml
from p_accept.proposal_gate import (
    RegimeBCheckInput,
    canonical_json_sha256,
    check_method_state_guard,
    check_regime_b_invariants,
)

from cbe.adapters.aris_wrapper import (
    SkillStagingRequest,
    VerifiedArisCheckout,
    bind_claims_to_artifacts,
    load_aris_policy,
    run_supervisor_latex_compile,
    stage_isolated_skill,
)
from cbe.adapters.evidence_gap_router import (
    ManuscriptProjection,
    RouterContext,
    build_normalized_evidence_graph,
)
from cbe.adapters.paccept_gate import (
    GATE_1_5_STAGE,
    GATE_4_5_STAGE,
    project_s9_5_operator_ledger,
)
from cbe.adapters.sealed_evaluate import FinalEvaluationSpec, _infer_model_supports_vision
from cbe.contracts import (
    ContractBuildRequest,
    ContractError,
    Epoch15Payload,
    Epoch45Payload,
    Epoch48Payload,
    IsolationViolationError,
    RenderTicket,
    UnverifiedExternalError,
    WriterTicket,
    build_research_contract,
    verify_contract_lock,
    write_contract_lock,
)
from cbe.enums import FsmState, GateB, TicketKind
from cbe.manuscript.figure_gen import generate_manuscript_figures
from cbe.manuscript.pipeline import (
    AuditHooks,
    ManuscriptBuildSpec,
    build_manuscript_and_audits,
)
from cbe.manuscript.writer import (
    DraftedManuscriptSections,
    WriterRequest,
    draft_manuscript_sections,
)
from cbe.primitives.extract import (
    resolve_preset_without_future_leak,
    unseal_cross_subfield_operator_vault,
)
from cbe.primitives.probe_engine import (
    _OPERATOR_LEAK_RE,
    M2MOperatorSpec,
    render_diagnostic_note_markdown,
    validate_m2m_operator,
)
from cbe.runtime.bundle_harness import validate_bundle_source
from cbe.runtime.claim_expansion import RatchetDecision, VerifiedClaimReceipt, load_verified_envelope
from cbe.runtime.config import FalsificationConfig, _resolve_config_resource
from cbe.runtime.evaluators import (
    AuthExpiredError,
    MeteredConfig,
    MeteredEvaluator,
    SanitizedCodexConfig,
    build_runtime_evaluator,
)
from cbe.runtime.executors import (
    LocalSandboxExecutor,
    OciConfig,
    OCIExecutor,
    SSHExecutor,
    SshTargetConfig,
)
from cbe.runtime.hitl import is_benchmark_sealed, unlock_deferred_method_vault
from cbe.runtime.journal import ActualUsage, MemoryIntent
from cbe.runtime.paper_wave_bridge import (
    Gate45CacheRequest,
    MethodWaveSpec,
    PaperBundleSpec,
    PaperConfirmSpec,
    S14PreAuditRequest,
    compact_zeta_hints,
    evaluate_gate45_with_cache,
    run_bundle_flight_check,
    run_paper_confirm_y_new,
    run_paper_explore_and_falsify,
    run_paper_method_wave,
    run_s14_deterministic_pre_audit,
    validate_or_quarantine_bundle,
)
from cbe.runtime.sandbox_harness import (
    _REQUIRED_MDL_MODELS,
    run_isolated_python_harness,
    run_pinned_anti_autoresearch_forensics,
    run_s0_flight_harness,
    run_s7_observe_harness,
    run_s8_mdl_harness,
    run_s9_y_new_harness,
    validate_untrusted_python_source,
)
from cbe.runtime.stages import (
    _MIN_SEALED_REFS,
    EvalCmdRunner,
    GateExecutionRequest,
    GateService,
    RouterExecutionRequest,
    RouterScheduler,
    SealedEvalRequest,
    SealedEvalSupervisor,
    StageOutcome,
    build_gate_execution_context,
    load_ledger_from_file,
    load_operator_lock_file,
    load_peers_from_file,
)
from cbe.state.budgets import OuterPolicy
from cbe.state.fsm import _FATAL_GATE45_CONDITIONS, _extract_anchor_duels, apply_event_dict
from cbe.state.memory import EpistemicMemory
from cbe.state.store import RunState, atomic_write_json

_MAX_SYNTHESIS_RETRIES = 2
_MIN_PDF_TEXT_CHARS = 12000
_USD_PER_TOKEN_FALLBACK = 1e-5
_SUBAGENT_EXACT_NAMES = frozenset({"subagent", "host-subagent", "host"})
_SUBAGENT_PREFIXES = ("subagent:", "host-subagent:", "host:")
_DISALLOWED_SEALED_PREFIXES = ("claude", "anthropic:", "codex-sanitized:", "subagent", "host")
_ALLOWED_T3_HINT_KINDS = frozenset({"domain_prior", "literature_hint", "search_focus"})
_ALLOWED_T4_HINT_KINDS = frozenset({"hypothesis_hint", "diagnostic_hint"})
_SAFE_BIB_KEY_RE = re.compile(r"[^A-Za-z0-9_.:-]+")
_REQUIRED_MDL_MODEL_SET = frozenset(_REQUIRED_MDL_MODELS)


@dataclass(frozen=True)
class AutonomousStageConfig:
    """Configuration enabling pure-CLI unattended execution across S3..S17 + S11A."""

    evaluator_model: str | None = None
    research_model: str | None = None
    sealed_model: str | None = None
    evaluator_base_url: str | None = None
    evaluator_api_key: str | None = None
    evaluator_reasoning_effort: str | None = None
    custom_codex_config: SanitizedCodexConfig | Mapping[str, Any] | Path | None = None
    refs_dir: Path | None = None
    sealed_refs_dir: Path | None = None
    executor_kind: str = "local"
    oci_image: str | None = None
    ssh_host: str | None = None
    ssh_remote_dir: str | None = None
    deliverable: str = "paper"
    workspace_profile: str = "workspace-falsify"
    auto_seal: bool = False
    offline: bool = False
    research_evaluator: BaseOfflineEvaluator | None = None
    domain1_evaluator: BaseOfflineEvaluator | None = None
    domain2_evaluator: BaseOfflineEvaluator | None = None
    manuscript_hooks: AuditHooks | None = None
    sealed_eval_cmd_runner: EvalCmdRunner | None = None
    falsification_config: FalsificationConfig | None = None
    critic_evaluator: BaseOfflineEvaluator | None = None

    def effective_research_model(self) -> str | None:
        """Return research synthesis model, falling back to non-subagent evaluator_model."""
        if self.research_model:
            return self.research_model
        if self.evaluator_model and not _is_subagent_spec(self.evaluator_model):
            return self.evaluator_model
        return None

    def effective_sealed_model(self) -> str | None:
        """Return sealed Domain 3 evaluator model spec."""
        return self.sealed_model or self.evaluator_model

    def has_autonomous_research_backend(self) -> bool:
        """Return True when an automated synthesis LLM backend is available."""
        return self.research_evaluator is not None or self.effective_research_model() is not None


def _is_subagent_spec(model_spec: str) -> bool:
    normalized = model_spec.strip().lower()
    return normalized in _SUBAGENT_EXACT_NAMES or normalized.startswith(_SUBAGENT_PREFIXES)


def _list_pdf_files(directory: Path) -> list[Path]:
    return sorted(
        entry
        for entry in directory.iterdir()
        if entry.is_file() and not entry.name.startswith(".") and entry.suffix.lower() == ".pdf"
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_ot5_disjoint_refs(refs_dir: Path | None, sealed_refs_dir: Path | None) -> None:
    if refs_dir is None or sealed_refs_dir is None:
        return
    if refs_dir.resolve() == sealed_refs_dir.resolve():
        raise IsolationViolationError(
            "OT5 violation: --refs-dir (Domain 1) and --sealed-refs-dir (Domain 3) must be disjoint directories."
        )
    if not refs_dir.is_dir() or not sealed_refs_dir.is_dir():
        return
    d1_pdfs = _list_pdf_files(refs_dir)
    d3_pdfs = _list_pdf_files(sealed_refs_dir)
    if not d1_pdfs or not d3_pdfs:
        return
    d1_stems = {pdf.stem.lower() for pdf in d1_pdfs}
    d3_stems = {pdf.stem.lower() for pdf in d3_pdfs}
    stem_overlap = sorted(d1_stems & d3_stems)
    if stem_overlap:
        raise IsolationViolationError(
            f"OT5 violation: --refs-dir and --sealed-refs-dir share PDF stem(s): {stem_overlap}."
        )
    d1_hashes = {_sha256_file(pdf) for pdf in d1_pdfs}
    d3_hashes = {_sha256_file(pdf) for pdf in d3_pdfs}
    if d1_hashes & d3_hashes:
        raise IsolationViolationError(
            "OT5 violation: --refs-dir and --sealed-refs-dir contain identical PDF content (SHA-256 overlap)."
        )


def normalize_sealed_vision_model(raw_model: str) -> str:
    """Normalize provider-prefixed sealed model names and reject non-vision/ineligible models."""
    cleaned = raw_model.strip()
    lowered = cleaned.lower()
    if not cleaned or lowered.startswith(_DISALLOWED_SEALED_PREFIXES):
        raise IsolationViolationError(
            f"--auto-seal paper pipeline requires a non-claude vision-capable sealed model, got {raw_model!r}."
        )
    if ":" in cleaned:
        provider, rest = cleaned.split(":", 1)
        prov_lower = provider.strip().lower()
        rest_clean = rest.strip()
        if prov_lower in {"openai", "google", "gemini"} and _infer_model_supports_vision(rest_clean):
            return rest_clean
        if prov_lower == "codex" and _infer_model_supports_vision(cleaned):
            return cleaned
        raise IsolationViolationError(
            f"Sealed evaluation model {raw_model!r} is not a supported vision-capable model."
        )
    if _infer_model_supports_vision(cleaned):
        return cleaned
    raise IsolationViolationError(
        f"Sealed evaluation model {raw_model!r} is not a supported vision-capable model."
    )


def _check_auto_seal_preflight(
    cfg: AutonomousStageConfig,
    verified_aris: VerifiedArisCheckout | None,
) -> None:
    normalize_sealed_vision_model(cfg.effective_sealed_model() or "")
    if cfg.offline and cfg.sealed_refs_dir is None:
        raise ContractError("--auto-seal in --offline mode requires --sealed-refs-dir with >= 10 peer PDFs.")
    if cfg.sealed_refs_dir is not None and cfg.sealed_refs_dir.is_dir():
        pdfs = _list_pdf_files(cfg.sealed_refs_dir)
        if len(pdfs) < _MIN_SEALED_REFS:
            raise ContractError(
                f"--sealed-refs-dir must contain >= {_MIN_SEALED_REFS} peer PDFs, got {len(pdfs)}."
            )
    if verified_aris is None and cfg.manuscript_hooks is None:
        raise UnverifiedExternalError(
            "--auto-seal paper pipeline requires verified ARIS checkout (--require-aris) for S14 integrity-forensics."
        )


def preflight_autonomous_run(
    state: RunState,
    run_dir: Path,
    cfg: AutonomousStageConfig,
    *,
    verified_aris: VerifiedArisCheckout | None,
    benchmark_sealed: bool,
) -> None:
    """Fail fast at S0_INIT on OT5 ref overlap, invalid sealed model, or missing ARIS."""
    del state, run_dir, benchmark_sealed
    _check_ot5_disjoint_refs(cfg.refs_dir, cfg.sealed_refs_dir)
    if cfg.deliverable == "paper" and cfg.auto_seal:
        _check_auto_seal_preflight(cfg, verified_aris)


def _require_research_backend(cfg: AutonomousStageConfig, stage_label: str) -> None:
    if cfg.has_autonomous_research_backend():
        return
    if cfg.evaluator_model and _is_subagent_spec(cfg.evaluator_model) and cfg.research_model is None:
        raise UnverifiedExternalError(
            "Autonomous S5+ synthesis requires --research-model <non-subagent-model> when --model subagent is used."
        )
    raise UnverifiedExternalError(
        f"{stage_label} requires an autonomous research backend (--research-model or non-subagent --model)."
    )


def _build_metered_research_evaluator(
    ctx: Any,
    cfg: AutonomousStageConfig,
    stage_name: str,
) -> MeteredEvaluator:
    if cfg.research_evaluator is not None:
        if isinstance(cfg.research_evaluator, MeteredEvaluator):
            return cfg.research_evaluator
        return MeteredEvaluator(
            cfg.research_evaluator,
            ctx.journal,
            MeteredConfig(domain=0, stage=stage_name, require_metered_execution=True),
        )
    model_spec = cfg.effective_research_model()
    if not model_spec:
        raise UnverifiedExternalError(
            f"Autonomous {stage_name} requires --research-model <non-subagent-model>."
        )
    return build_runtime_evaluator(
        model_spec,
        journal=ctx.journal,
        domain=0,
        base_url=cfg.evaluator_base_url,
        api_key=cfg.evaluator_api_key,
        reasoning_effort=cfg.evaluator_reasoning_effort,
        custom_codex_config=cfg.custom_codex_config,
        stage=stage_name,
        require_metered_execution=True,
    )


def _extract_response_usd(metadata: Mapping[str, Any] | None, tokens: int) -> float:
    if isinstance(metadata, Mapping):
        for key in ("cost_usd", "usd"):
            raw = metadata.get(key)
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)) and float(raw) > 0.0:
                return float(raw)
    return tokens * _USD_PER_TOKEN_FALLBACK


def _extract_json_dict(raw_parsed: Any, raw_text: str) -> dict[str, Any]:
    if isinstance(raw_parsed, Mapping):
        return dict(raw_parsed)
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", stripped)
        stripped = re.sub(r"\n?```$", "", stripped).strip()
    decoded = json.loads(stripped)
    if not isinstance(decoded, Mapping):
        raise ContractError("Expected a JSON object from research LLM.")
    return dict(decoded)


def _call_research_json(
    ctx: Any,
    cfg: AutonomousStageConfig,
    *,
    stage_name: str,
    system_prompt: str,
    user_prompt: str,
    validator: Callable[[dict[str, Any]], None] | None = None,
    max_tokens: int = 4096,
) -> tuple[dict[str, Any], ActualUsage]:
    """Call Domain 0 research LLM with bounded syntax/schema repair retries and metering."""
    evaluator = _build_metered_research_evaluator(ctx, cfg, stage_name)
    start_in = evaluator.input_tokens
    start_out = evaluator.output_tokens
    started = time.monotonic()
    total_usd = 0.0
    prompt_text = user_prompt
    last_err: str = "unknown error"
    for attempt in range(_MAX_SYNTHESIS_RETRIES + 1):
        resp = evaluator.complete_json(
            system_prompt,
            prompt_text,
            temperature=0.0,
            max_tokens=max_tokens,
        )
        attempt_tokens = int(resp.prompt_tokens) + int(resp.completion_tokens)
        total_usd += _extract_response_usd(resp.metadata, attempt_tokens)
        try:
            parsed = _extract_json_dict(resp.parsed, resp.raw_text)
            if validator is not None:
                validator(parsed)
        except (AuthExpiredError, IsolationViolationError):
            raise
        except (ContractError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            last_err = str(exc)
            if attempt >= _MAX_SYNTHESIS_RETRIES:
                raise ContractError(
                    f"Research synthesis {stage_name} failed validation after {_MAX_SYNTHESIS_RETRIES + 1} attempts: {last_err}"
                ) from exc
            prompt_text = (
                f"{user_prompt}\n\n"
                f"PREVIOUS ATTEMPT FAILED VALIDATION:\n{last_err}\n"
                "Fix every reported issue and return ONLY one valid JSON object."
            )
            continue
        total_tokens = (evaluator.input_tokens - start_in) + (evaluator.output_tokens - start_out)
        if total_usd <= 0.0 and total_tokens > 0:
            total_usd = total_tokens * _USD_PER_TOKEN_FALLBACK
        usage = ActualUsage(
            usd=round(total_usd, 6),
            gpu_hours=0.0,
            tokens=total_tokens,
            wall_sec=round(time.monotonic() - started, 3),
        )
        return parsed, usage
    raise ContractError(f"Research synthesis {stage_name} exhausted retries: {last_err}")


def _build_sandbox_executor(cfg: AutonomousStageConfig) -> LocalSandboxExecutor | OCIExecutor | SSHExecutor:
    kind = cfg.executor_kind.strip().lower()
    if kind == "local":
        return LocalSandboxExecutor()
    if kind == "oci":
        if not cfg.oci_image:
            raise ContractError("executor_kind='oci' requires oci_image to be configured.")
        return OCIExecutor(OciConfig(image=cfg.oci_image))
    if kind == "ssh":
        if not cfg.ssh_host or not cfg.ssh_remote_dir:
            raise ContractError("executor_kind='ssh' requires ssh_host and ssh_remote_dir.")
        return SSHExecutor(SshTargetConfig(host=cfg.ssh_host, remote_base_dir=cfg.ssh_remote_dir))
    raise ContractError(f"Unsupported executor_kind: {cfg.executor_kind!r}")


def _active_cluster_dir(state: RunState, run_dir: Path, stage_label: str) -> Path:
    if not state.active_cluster_id:
        raise UnverifiedExternalError(f"{stage_label} requires an active cluster_id.")
    return run_dir / "clusters" / state.active_cluster_id


def _active_cluster(state: RunState, stage_label: str) -> dict[str, Any]:
    if not state.active_cluster_id or state.active_cluster_id not in state.clusters:
        raise UnverifiedExternalError(f"{stage_label} requires a valid active cluster_id.")
    return state.clusters[state.active_cluster_id]


def _find_cluster_ledger(cluster_dir: Path) -> Path | None:
    for ext in ("yaml", "yml", "md"):
        candidate = cluster_dir / f"proposal_ledger.{ext}"
        if candidate.is_file():
            return candidate
    return None


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return dict(loaded) if isinstance(loaded, Mapping) else None


def _find_previous_gate15_record(cluster_dir: Path) -> dict[str, Any] | None:
    for name in (f"{GATE_1_5_STAGE}_record.json", "gate_1_5_record.json"):
        doc = _load_json_if_exists(cluster_dir / name)
        if doc is not None:
            return doc
    return None


def _find_previous_gate45_record(cluster_dir: Path) -> dict[str, Any] | None:
    for name in (f"{GATE_4_5_STAGE}_record.json", "gate_4_5_record.json"):
        doc = _load_json_if_exists(cluster_dir / name)
        if doc is not None:
            return doc
    return None


def _load_accepted_gate45_record(cluster_dir: Path) -> dict[str, Any] | None:
    accepted = _load_json_if_exists(cluster_dir / "gate45_accepted_record.json")
    if accepted is not None:
        return accepted
    return _find_previous_gate45_record(cluster_dir)


def _resolve_gate_policy_path(run_dir: Path) -> Path:
    local = run_dir / "configs" / "cbe_gate_policy.yaml"
    return local if local.is_file() else _resolve_config_resource("cbe_gate_policy.yaml")


def _load_accepted_hints(ctx: Any, allowed_kinds: frozenset[str]) -> list[dict[str, Any]]:
    accepted_dir = ctx.run_dir / "inbox" / "accepted"
    if not accepted_dir.is_dir():
        return []
    hints: list[dict[str, Any]] = []
    for path in sorted(accepted_dir.glob("*.json")):
        doc = _load_json_if_exists(path)
        if doc and doc.get("kind") in allowed_kinds:
            hints.append({"kind": doc["kind"], "payload": doc.get("payload", {})})
    return hints


def _load_selected_candidate(run_dir: Path, cluster_id: str) -> dict[str, Any]:
    candidates_doc = _load_json_if_exists(run_dir / "workspace" / "extract_candidates.json") or {}
    candidates = candidates_doc.get("candidates") if isinstance(candidates_doc.get("candidates"), list) else []
    selected_map = _load_json_if_exists(run_dir / "workspace" / "selected_candidates.json") or {}
    target_key = next((k for k, cid in selected_map.items() if cid == cluster_id), None)
    if target_key is not None:
        for cand in candidates:
            if not isinstance(cand, Mapping):
                continue
            cand_id = str(cand.get("paper_id") or "").strip()
            sig = f"{cand.get('title', '')} {cand.get('summary', '')}".strip()
            if (cand_id or sig) == target_key:
                return dict(cand)
    return dict(candidates[0]) if candidates and isinstance(candidates[0], Mapping) else {}


def _build_minimal_v41_peer_dossier(title: str, abstract: str, venue: str, year: int) -> dict[str, Any]:
    claim = (abstract.strip() or f"{title} at {venue} {year}.")[:400]
    return {
        "prompt_version": "v4_1",
        "research_area": f"{venue} peer research",
        "paper_core_claim": claim,
        "routing_hypotheses": {
            "contribution_type": "strict_novelty_ruler",
            "evidence_paradigm": "empirical",
            "compute_regime": "light_or_medium_compute",
            "is_benchmark_paper": False,
            "rationale": f"Prior-year peer from {venue} {year} catalog.",
            "overridable_with_evidence": True,
        },
        "prior_baseline_context": {
            "prior_intuition": "Standard venue baseline.",
            "claimed_breakthrough_delta": "Prior-year accepted peer contribution.",
        },
        "novelty_lenses": {
            "problem_necessity_and_consequence": title,
            "paradigm_and_structural_coupling": claim,
            "pre_paper_insight_and_cross_synthesis": f"Published in {venue} {year}.",
            "stress_frontier_vs_sandbox": "Venue-accepted evaluation.",
        },
        "claims": [
            {
                "id": "C1",
                "statement": claim,
                "scope": f"{venue} {year}",
                "assumptions": [],
                "dependencies": [],
                "source_spans": ["catalog"],
            }
        ],
        "internal_counterfactual_comparisons": [
            {
                "claim_id": "C1",
                "baseline_type": "strong_prior",
                "baseline_description": "Prior baseline",
                "matched_constraints": "matched budget",
                "metric": "primary_metric",
                "baseline_value": "unknown",
                "proposed_value": "reported",
                "net_delta_summary": "Accepted peer benchmark.",
                "pareto_axes": {"voi_exclusion_note": "peer catalog entry"},
                "source_spans": ["catalog"],
            }
        ],
        "assumption_perturbation_audit": {
            "applicable": False,
            "origin": "canonical_testbed",
            "strictest_assumptions": [],
            "relaxation_delta_vs_baseline": "not evaluated",
            "boundary_scientific_value": "catalog reference",
        },
        "causal_replacement_ablations": [],
        "hype_and_scope_alignment": [
            {
                "claim_in_abstract": claim,
                "supported_scope": f"{venue} {year}",
                "status": "supported",
                "gap_evidence": "none",
            }
        ],
        "technical_validity_audit": {
            "proof_and_logic_status": "clean",
            "baseline_fairness_status": "matched",
            "leakage_or_circularity_check": "none",
            "compute_and_artifact_status": "logged",
            "clarity_and_spec_status": "clear",
            "evidence_gaps": [],
        },
        "visibility": {"body_truncated": False, "appendix_available": False, "appendix_included": False},
    }


def _extract_peers_from_refs_dir(
    refs_dir: Path,
    ctx: Any,
    cfg: AutonomousStageConfig,
    venue: str,
    cutoff_year: int,
) -> tuple[list[dict[str, Any]], list[str], ActualUsage | None]:
    pdfs = _list_pdf_files(refs_dir)
    if len(pdfs) < _MIN_SEALED_REFS:
        raise ContractError(f"--refs-dir must contain >= {_MIN_SEALED_REFS} peer PDFs, got {len(pdfs)}.")
    warnings: list[str] = []
    evaluator = _build_domain1_evaluator(ctx, cfg, "s3_peer_dossier")
    start_in = evaluator.input_tokens if isinstance(evaluator, MeteredEvaluator) else 0
    start_out = evaluator.output_tokens if isinstance(evaluator, MeteredEvaluator) else 0
    started = time.monotonic()
    checkpoint = CheckpointStore(ctx.run_dir / "caches" / "domain1_proposal_check" / "d1.jsonl")
    peers: list[dict[str, Any]] = []
    for pdf_path in pdfs[:_MIN_SEALED_REFS]:
        text, _authors, meta_title = extract_pdf_text_geometry_clean(pdf_path)
        if len(text) < _MIN_PDF_TEXT_CHARS:
            warnings.append(f"{pdf_path.name}: extracted text shorter than {_MIN_PDF_TEXT_CHARS} chars ({len(text)})")
        paper_key = pdf_path.stem
        title = meta_title.strip() or paper_key
        if evaluator is not None and len(text.strip()) >= 200:
            dossier = extract_dossier(
                paper_key,
                f"# [Manuscript]\n{text}",
                evaluator,
                checkpoint=checkpoint,
                prompt_version="v4_1",
                strict=True,
            )
            dossier_dict = dossier.dossier
            model_name = dossier.model
        else:
            dossier_dict = _build_minimal_v41_peer_dossier(title, text[:400], venue, cutoff_year)
            model_name = "pdf_text_extract"
        peers.append(
            {
                "paper_id": paper_key,
                "paper_key": paper_key,
                "title": title,
                "venue": venue,
                "year": cutoff_year,
                "model": model_name,
                "dossier": dossier_dict,
            }
        )
    d1_usage = (
        _metered_usage_delta(evaluator, start_in, start_out, time.monotonic() - started)
        if evaluator is not None
        else None
    )
    return peers, warnings, d1_usage


def _build_peers_from_presets(
    candidate: Mapping[str, Any],
    venue: str,
    target_year: int,
) -> list[dict[str, Any]]:
    cutoff_year = target_year - 1
    preset = resolve_preset_without_future_leak(venue, cutoff_year)
    preset_year = int(preset["year"])
    query_text = f"{candidate.get('title', '')} {candidate.get('summary', '')}".strip() or venue
    _, matches = search_preset_peers(
        query_text,
        venue,
        ref_year=cutoff_year,
        top_k=15,
        candidate_title=str(candidate.get("title") or ""),
    )
    peers: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in matches:
        paper_id = str(item.get("paper_id") or item.get("openreview_id") or item.get("title") or "").strip()
        if not paper_id or paper_id in seen_ids:
            continue
        seen_ids.add(paper_id)
        title = str(item.get("title") or paper_id)
        abstract = str(item.get("abstract") or item.get("summary") or "")
        peers.append(
            {
                "paper_id": paper_id,
                "paper_key": paper_id,
                "title": title,
                "venue": venue,
                "year": preset_year,
                "model": "preset",
                "dossier": _build_minimal_v41_peer_dossier(title, abstract, venue, preset_year),
            }
        )
        if len(peers) == _MIN_SEALED_REFS:
            break
    if len(peers) < _MIN_SEALED_REFS:
        raise ContractError(
            f"Preset catalog for {venue} (<= {cutoff_year}) yielded only {len(peers)} unique peers; require {_MIN_SEALED_REFS}."
        )
    return peers


def _ensure_cluster_peers(
    cluster_dir: Path,
    state: RunState,
    ctx: Any,
    cfg: AutonomousStageConfig,
    candidate: Mapping[str, Any],
) -> tuple[Path, ActualUsage | None]:
    peers_path = cluster_dir / "peers.json"
    if peers_path.is_file():
        return peers_path, None
    venue = state.venue or "ICLR"
    target_year = state.year or 2026
    d1_usage: ActualUsage | None = None
    if cfg.refs_dir is not None and cfg.refs_dir.is_dir() and _list_pdf_files(cfg.refs_dir):
        peers, warnings, d1_usage = _extract_peers_from_refs_dir(cfg.refs_dir, ctx, cfg, venue, target_year - 1)
        payload: dict[str, Any] = {"peer_source": "refs_dir", "peers": peers}
        if warnings:
            payload["warnings"] = warnings
    else:
        peers = _build_peers_from_presets(candidate, venue, target_year)
        payload = {"peer_source": "preset_catalog", "peers": peers}
    atomic_write_json(peers_path, payload)
    return peers_path, d1_usage


def _combine_usage(first: ActualUsage | None, second: ActualUsage | None) -> ActualUsage | None:
    if first is None:
        return second
    if second is None:
        return first
    return ActualUsage(
        usd=round(first.usd + second.usd, 6),
        gpu_hours=round(first.gpu_hours + second.gpu_hours, 6),
        tokens=first.tokens + second.tokens,
        wall_sec=round(first.wall_sec + second.wall_sec, 3),
    )


def _require_non_empty_fields(mapping: Mapping[str, Any] | None, keys: tuple[str, ...], label: str) -> None:
    if not isinstance(mapping, Mapping):
        raise ContractError(f"{label} must be a mapping.")
    missing = [key for key in keys if not str(mapping.get(key) or "").strip()]
    if missing:
        raise ContractError(f"{label} missing required non-empty field(s): {missing}.")


def _validate_synthesized_ledger(
    raw_ledger: Mapping[str, Any],
    ledger_tmp_path: Path,
    *,
    expected_cluster_id: str | None = None,
) -> None:
    if raw_ledger.get("mode") != "cbe_gate":
        raise ContractError("Proposal ledger must set mode='cbe_gate'.")
    method = raw_ledger.get("method")
    if not isinstance(method, Mapping) or method.get("state") != "locked_pre_method":
        raise ContractError("S3 proposal ledger must set method.state='locked_pre_method'.")
    _require_non_empty_fields(
        raw_ledger.get("problem_and_hypothesis"),
        ("H0_confounder", "H1_consensus", "H2_alternative"),
        "problem_and_hypothesis",
    )
    serialized = yaml.safe_dump(dict(raw_ledger), sort_keys=False, allow_unicode=True)
    if _OPERATOR_LEAK_RE.search(serialized):
        raise ContractError("Proposal ledger contains forbidden method/operator leak token.")
    ledger_tmp_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_tmp_path.write_text(serialized, encoding="utf-8")
    try:
        loaded = load_proposal_ledger_yaml(ledger_tmp_path)
    except ValueError as exc:
        raise ContractError(f"ProposalLedger YAML validation failed: {exc}") from exc
    if expected_cluster_id is not None and loaded.cluster_id != expected_cluster_id:
        raise ContractError(f"ProposalLedger cluster_id {loaded.cluster_id!r} != active {expected_cluster_id!r}.")
    delta = loaded.success_contract.min_effect_delta
    if delta is None or not math.isfinite(delta) or delta <= 0.0:
        raise ContractError("ProposalLedger success_contract.min_effect_delta must be finite and > 0.")
    if not loaded.success_contract.decision_consequence_if_H2.strip() or not loaded.success_contract.decision_consequence_if_null.strip():
        raise ContractError("ProposalLedger success_contract requires non-empty decision_consequence_if_H2 and decision_consequence_if_null.")
    if not loaded.claims:
        raise ContractError("ProposalLedger must include at least one claim.")
    if not loaded.experiments or any(exp.evidence_status != "planned" for exp in loaded.experiments):
        raise ContractError("S3 ProposalLedger must include experiments with evidence_status='planned'.")
    primary_exp = next((exp for exp in loaded.experiments if exp.is_primary), loaded.experiments[0])
    if not primary_exp.intervention.strip():
        raise ContractError("S3 primary experiment requires a non-empty intervention.")
    _require_non_empty_fields(primary_exp.predictions, ("H0", "H1", "H2"), "primary experiment predictions")
    violations = check_method_state_guard(loaded.to_dict())
    if violations:
        raise ContractError(f"Method state guard rejected S3 ledger: {violations}")


def _write_ledger_yaml(ledger_path: Path, payload: Mapping[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ledger_path.with_name(f".{ledger_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    content = yaml.safe_dump(dict(payload), sort_keys=False, allow_unicode=True)
    with tmp_path.open("w", encoding="utf-8") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, ledger_path)


def _count_erl_entries(run_dir: Path) -> int:
    erl_path = run_dir / "erl_refutations.jsonl"
    if not erl_path.is_file():
        return 0
    return sum(1 for line in erl_path.read_text(encoding="utf-8").splitlines() if line.strip())


def _run_s3_prep(state: RunState, ctx: Any, cfg: AutonomousStageConfig) -> StageOutcome:
    cluster_dir = _active_cluster_dir(state, ctx.run_dir, "S3_GATE_1_5_PREP")
    cluster = _active_cluster(state, "S3_GATE_1_5_PREP")
    existing_ledger = _find_cluster_ledger(cluster_dir)
    prior_g15 = _find_previous_gate15_record(cluster_dir)
    if existing_ledger is not None and cluster.get("draft_revisions_used", 0) == 0 and prior_g15 is None:
        if not (cluster_dir / "peers.json").is_file() and (cfg.refs_dir is not None or cfg.has_autonomous_research_backend()):
            candidate = _load_selected_candidate(ctx.run_dir, str(state.active_cluster_id))
            peers_path, d1_usage = _ensure_cluster_peers(cluster_dir, state, ctx, cfg, candidate)
            return StageOutcome("LEDGER_READY", {}, usage=d1_usage, artifacts={"ledger": str(existing_ledger), "peers": str(peers_path)})
        return StageOutcome("LEDGER_READY", {}, artifacts={"ledger": str(existing_ledger)})
    if not cfg.has_autonomous_research_backend():
        raise UnverifiedExternalError(
            f"Missing proposal ledger at {cluster_dir / 'proposal_ledger.{yaml,yml,md}'}; "
            "write it or configure --research-model / non-subagent --model."
        )
    candidate = _load_selected_candidate(ctx.run_dir, str(state.active_cluster_id))
    peers_path, d1_usage = _ensure_cluster_peers(cluster_dir, state, ctx, cfg, candidate)
    memory = EpistemicMemory(ctx.run_dir)
    hints = _load_accepted_hints(ctx, _ALLOWED_T3_HINT_KINDS)
    prompt_payload = {
        "cluster_id": state.active_cluster_id,
        "venue": state.venue or "ICLR",
        "year": state.year or 2026,
        "topic": state.topic or "",
        "candidate": candidate,
        "zeta_hints": compact_zeta_hints(candidate),
        "ecl_signatures": sorted(memory.ecl_signatures()),
        "erl_refutation_count": _count_erl_entries(ctx.run_dir),
        "accepted_t3_hints": hints,
        "prior_gate15_hold": {
            "hold_reason": prior_g15.get("hold_reason"),
            "failed_conditions": prior_g15.get("failed_conditions"),
        } if prior_g15 else None,
    }
    ledger_path = cluster_dir / "proposal_ledger.yaml"
    tmp_path = cluster_dir / ".proposal_ledger.candidate.yaml"
    try:
        ledger_dict, usage = _call_research_json(
            ctx,
            cfg,
            stage_name="s3_gate15_prep",
            system_prompt=(
                "Synthesize a strict pre-method ProposalLedger JSON object for CBE Gate 1.5. "
                "Required keys: cluster_id (must match active cluster_id), venue, year, mode='cbe_gate', "
                "method={'state':'locked_pre_method'}, "
                "problem_and_hypothesis (with non-empty H0_confounder, H1_consensus, H2_alternative), "
                "success_contract (with primary_metric, min_effect_delta > 0, decision_consequence_if_H2, decision_consequence_if_null), "
                "claims (non-empty list of {id, statement, scope}), experiments "
                "(non-empty list with exp_id, intervention, predictions:{H0,H1,H2}, evidence_status='planned', is_primary=true on E1), "
                "and scale_up_plan={'unresolved_claim_ids_at_probe_scale': [<claim ids needing full scale>]}. "
                "Do NOT propose any method/operator."
            ),
            user_prompt=json.dumps(prompt_payload, ensure_ascii=False, indent=2),
            validator=lambda doc: _validate_synthesized_ledger(
                doc, tmp_path, expected_cluster_id=str(state.active_cluster_id)
            ),
            max_tokens=2048,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
    _write_ledger_yaml(ledger_path, ledger_dict)
    load_proposal_ledger_yaml(ledger_path)
    return StageOutcome(
        "LEDGER_READY",
        {},
        usage=_combine_usage(d1_usage, usage),
        artifacts={"ledger": str(ledger_path), "peers": str(peers_path)},
    )


def _build_domain1_evaluator(
    ctx: Any,
    cfg: AutonomousStageConfig,
    stage_name: str,
) -> BaseOfflineEvaluator | None:
    if cfg.domain1_evaluator is not None:
        return cfg.domain1_evaluator
    if not cfg.evaluator_model:
        return None
    return build_runtime_evaluator(
        cfg.evaluator_model,
        journal=ctx.journal,
        domain=1,
        base_url=cfg.evaluator_base_url,
        api_key=cfg.evaluator_api_key,
        reasoning_effort=cfg.evaluator_reasoning_effort,
        custom_codex_config=cfg.custom_codex_config,
        stage=stage_name,
    )


def _build_domain2_evaluator(
    ctx: Any,
    cfg: AutonomousStageConfig,
) -> BaseOfflineEvaluator:
    if cfg.domain2_evaluator is not None:
        return cfg.domain2_evaluator
    if not cfg.evaluator_model:
        raise UnverifiedExternalError("S15_GAP_ROUTER requires --model (evaluator_model) or domain2_evaluator.")
    return build_runtime_evaluator(
        cfg.evaluator_model,
        journal=ctx.journal,
        domain=2,
        base_url=cfg.evaluator_base_url,
        api_key=cfg.evaluator_api_key,
        reasoning_effort=cfg.evaluator_reasoning_effort,
        custom_codex_config=cfg.custom_codex_config,
        stage="s15_gap_router",
    )


def _metered_usage_delta(evaluator: BaseOfflineEvaluator, start_in: int, start_out: int, elapsed: float) -> ActualUsage | None:
    if not isinstance(evaluator, MeteredEvaluator):
        return None
    tokens = (evaluator.input_tokens - start_in) + (evaluator.output_tokens - start_out)
    return ActualUsage(
        usd=round(tokens * _USD_PER_TOKEN_FALLBACK, 6),
        gpu_hours=0.0,
        tokens=tokens,
        wall_sec=round(elapsed, 3),
    )


def _build_gate45_new_claims(cluster_dir: Path, round_r: int) -> tuple[VerifiedClaimReceipt, ...]:
    y_new = _load_json_if_exists(cluster_dir / "probe" / "y_new_result.json") or {}
    if round_r < 1 or int(y_new.get("round_r", -1)) != round_r or not y_new.get("passed"):
        return ()
    return (
        VerifiedClaimReceipt(
            claim_id=str(y_new.get("claim_id") or f"C{round_r + 1}"),
            effect=float(y_new.get("directional_effect", 0.0)),
            p_value=float(y_new.get("p_value", 1.0)),
            artifact_sha256=str(y_new.get("artifact_sha256") or ""),
            round_r=round_r,
        ),
    )


def _derive_gate45_round_r(cluster_dir: Path, y_new: Mapping[str, Any]) -> int:
    raw_round = y_new.get("round_r")
    if isinstance(raw_round, int) and not isinstance(raw_round, bool):
        return raw_round
    env_path = cluster_dir / "verified_envelope.json"
    return load_verified_envelope(env_path).round_r if env_path.is_file() else 0


def _is_claim_expansion_active(state: RunState) -> bool:
    if not state.active_cluster_id:
        return False
    return bool((state.clusters.get(state.active_cluster_id) or {}).get("claim_expansion_active", False))


def _effective_bundle_round_r(state: RunState, cluster_dir: Path) -> int:
    if _is_claim_expansion_active(state):
        return int((state.clusters.get(str(state.active_cluster_id)) or {}).get("claim_attempt_r", 0))
    return _next_bundle_round_r(cluster_dir)


def _next_expansion_claim_id(cluster_dir: Path) -> str:
    env_path = cluster_dir / "verified_envelope.json"
    if not env_path.is_file():
        return "C1"
    return f"C{len(load_verified_envelope(env_path).claims) + 1}"


def _expansion_dir(cluster_dir: Path, round_r: int) -> Path:
    return cluster_dir / "expansion" / f"round_{round_r}"


def _candidate_ledger_path(state: RunState, cluster_dir: Path) -> Path | None:
    if not _is_claim_expansion_active(state):
        return None
    round_r = _effective_bundle_round_r(state, cluster_dir)
    cand_path = _expansion_dir(cluster_dir, round_r) / "candidate_ledger.yaml"
    return cand_path if cand_path.is_file() else None


_ACCEPTED_PROBE_FILES = (
    "observation_result.json",
    "mdl_result.json",
    "y_new_result.json",
    "bundle_explore_result.json",
)


def _snapshot_accepted_probe_artifacts(cluster_dir: Path) -> None:
    probe_dir = cluster_dir / "probe"
    accepted_dir = probe_dir / "accepted"
    accepted_dir.mkdir(parents=True, exist_ok=True)
    for name in _ACCEPTED_PROBE_FILES:
        src = probe_dir / name
        if src.is_file():
            _publish_candidate_ledger(src, accepted_dir / name)


def _load_accepted_probe_json(cluster_dir: Path, filename: str) -> dict[str, Any] | None:
    shadow = cluster_dir / "probe" / "accepted" / filename
    if shadow.is_file():
        return _load_json_if_exists(shadow)
    return _load_json_if_exists(cluster_dir / "probe" / filename)


def _verify_candidate_e1_immutable(cluster_dir: Path, round_r: int) -> None:
    cand_path = _expansion_dir(cluster_dir, round_r) / "candidate_ledger.yaml"
    accepted_path = _find_cluster_ledger(cluster_dir)
    if not cand_path.is_file() or accepted_path is None or accepted_path.suffix.lower() not in {".yaml", ".yml"}:
        return
    acc_raw = yaml.safe_load(accepted_path.read_text(encoding="utf-8")) or {}
    cand_raw = yaml.safe_load(cand_path.read_text(encoding="utf-8")) or {}
    acc_e1 = next((e for e in (acc_raw.get("experiments") or ()) if isinstance(e, Mapping) and e.get("is_primary")), None)
    cand_e1 = next((e for e in (cand_raw.get("experiments") or ()) if isinstance(e, Mapping) and e.get("is_primary")), None)
    if acc_e1 is None:
        return
    if cand_e1 is None or cand_e1.get("artifact_sha256") != acc_e1.get("artifact_sha256") or cand_e1.get("measured_effect") != acc_e1.get("measured_effect"):
        raise ContractError("Candidate ledger mutated or dropped immutable primary experiment E1.")


def _resolve_parent_c1_effect(cluster_dir: Path, round_r: int) -> float | None:
    env_path = cluster_dir / "verified_envelope.json"
    if round_r < 1 or not env_path.is_file():
        return None
    env = load_verified_envelope(env_path)
    parent_c1 = env.claims[0]
    r0_path = cluster_dir / "probe" / "confirm_work_r0" / "confirm_artifact.json"
    r0_confirm: dict[str, Any] | None = None
    if r0_path.is_file():
        if _sha256_file(r0_path) != parent_c1.artifact_sha256:
            raise ContractError("Parent C1 confirm_artifact.json digest mismatch against verified_envelope.json.")
        r0_confirm = _load_json_if_exists(r0_path)
    _verify_candidate_e1_immutable(cluster_dir, round_r)
    y_new = _load_json_if_exists(cluster_dir / "probe" / "y_new_result.json") or {}
    if int(y_new.get("round_r", -1)) == round_r:
        raw_reverified = y_new.get("parent_c1_reverified_effect")
        if isinstance(raw_reverified, (int, float)) and not isinstance(raw_reverified, bool) and math.isfinite(float(raw_reverified)):
            return float(raw_reverified)
    if r0_confirm is not None and str(r0_confirm.get("claim_id") or "") == parent_c1.claim_id:
        raw_eff = r0_confirm.get("directional_effect")
        if isinstance(raw_eff, (int, float)) and not isinstance(raw_eff, bool) and math.isfinite(float(raw_eff)):
            return float(raw_eff)
    return float(parent_c1.effect)


def _publish_candidate_ledger(cand_path: Path, accepted_ledger: Path) -> None:
    content = cand_path.read_bytes()
    tmp_path = accepted_ledger.with_name(f".{accepted_ledger.name}.{uuid.uuid4().hex[:8]}.tmp")
    with tmp_path.open("wb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, accepted_ledger)


def _build_gate_execution_request(
    state: RunState, ctx: Any, evaluator: BaseOfflineEvaluator, gate_stage: str
) -> GateExecutionRequest:
    cluster_dir = _active_cluster_dir(state, ctx.run_dir, state.fsm_state.value)
    cand_ledger = _candidate_ledger_path(state, cluster_dir) if gate_stage == GATE_4_5_STAGE else None
    ledger_path = cand_ledger if cand_ledger is not None else _find_cluster_ledger(cluster_dir)
    peers_path = cluster_dir / "peers.json"
    op_lock_path = cluster_dir / "m2m_operator_lock.json"
    op_lock = load_operator_lock_file(op_lock_path) if (gate_stage == GATE_4_5_STAGE and op_lock_path.is_file()) else None
    policy_path = _resolve_gate_policy_path(ctx.run_dir)
    prev_record = _find_previous_gate15_record(cluster_dir) if gate_stage == GATE_4_5_STAGE else None
    model_label = str(getattr(evaluator, "model", "unknown"))
    ledger = load_ledger_from_file(ledger_path, venue=state.venue or "ICLR", year=state.year or 2026, cluster_id=state.active_cluster_id)
    cluster_meta = state.clusters.get(str(state.active_cluster_id)) or {}
    ck_name = (
        f"d1_{state.active_cluster_id}_r{int(cluster_meta.get('claim_attempt_r', 0))}.jsonl"
        if (gate_stage == GATE_4_5_STAGE and cluster_meta.get("claim_expansion_enabled", False))
        else "d1.jsonl"
    )
    return GateExecutionRequest(
        ctx.run_dir, str(state.active_cluster_id), gate_stage, ledger,
        load_peers_from_file(peers_path), evaluator, policy_path,
        build_gate_execution_context(policy_path, peers_path, model_label),
        previous_record=prev_record, operator_lock=op_lock,
        checkpoint_filename=ck_name,
    )


def _invoke_domain1_gate(
    state: RunState, ctx: Any, cfg: AutonomousStageConfig, gate_stage: str
) -> tuple[dict[str, Any], StageOutcome]:
    evaluator = _build_domain1_evaluator(ctx, cfg, gate_stage)
    if evaluator is None:
        raise UnverifiedExternalError(f"{state.fsm_state.value} requires --model (evaluator_model) or domain1_evaluator.")
    start_in = evaluator.input_tokens if isinstance(evaluator, MeteredEvaluator) else 0
    start_out = evaluator.output_tokens if isinstance(evaluator, MeteredEvaluator) else 0
    started = time.monotonic()
    req = _build_gate_execution_request(state, ctx, evaluator, gate_stage)
    vetted, ev = GateService.run_gate(req, ctx.journal)
    usage = _metered_usage_delta(evaluator, start_in, start_out, time.monotonic() - started)
    return vetted, StageOutcome(ev.kind, dict(ev.payload), usage=usage)


def _build_gate45_cache_request(
    state: RunState, ctx: Any, cluster_dir: Path, prev_record: Mapping[str, Any]
) -> Gate45CacheRequest:
    peers_path = cluster_dir / "peers.json"
    cluster = _active_cluster(state, state.fsm_state.value)
    y_new = _load_json_if_exists(cluster_dir / "probe" / "y_new_result.json") or {}
    is_exp = _is_claim_expansion_active(state)
    round_r = _effective_bundle_round_r(state, cluster_dir) if is_exp else _derive_gate45_round_r(cluster_dir, y_new)
    forks_rem = max(0, int(ctx.outer_policy.max_test_expansion_forks) - int(cluster.get("test_expansion_forks_used", 0)))
    cand_ledger = _candidate_ledger_path(state, cluster_dir)
    ledger_for_hash = cand_ledger if cand_ledger is not None else _find_cluster_ledger(cluster_dir)
    anchor_sha = canonical_json_sha256(
        {
            "cluster_id": str(state.active_cluster_id),
            "peers_sha256": _sha256_file(peers_path),
            "prev_gate15_sha256": canonical_json_sha256(prev_record),
            "ledger_sha256": _sha256_file(ledger_for_hash) if ledger_for_hash is not None else "",
            "round_r": round_r,
            "operator_lock_sha256": str(cluster.get("operator_lock_sha256") or ""),
        }
    )
    raw_b = y_new.get("regime_b_score")
    b_score = float(raw_b) if isinstance(raw_b, (int, float)) and not isinstance(raw_b, bool) else None
    parent_c1_eff = _resolve_parent_c1_effect(cluster_dir, round_r)
    return Gate45CacheRequest(
        ctx.run_dir, cluster_dir, str(state.active_cluster_id), anchor_sha,
        str(y_new.get("primary_metric_sha256") or ""), round_r, forks_rem,
        _build_gate45_new_claims(cluster_dir, round_r), parent_c1_eff, b_score,
        mid_cleared_best=bool(cluster.get("mid_cleared_best", False)),
    )


def _probe_budget_headroom_ok(
    state: RunState, policy: OuterPolicy, usage: ActualUsage | None = None
) -> bool:
    effective_usd = state.budget_usd_spent + float(getattr(usage, "usd", 0.0) or 0.0)
    effective_gpu = state.budget_gpu_hours_spent + float(getattr(usage, "gpu_hours", 0.0) or 0.0)
    return (
        effective_usd < 0.70 * policy.llm_cost_usd_probe
        and effective_gpu < 0.70 * policy.probe_gpu_hours_cap
    )


def _is_clean_gate45_pass(payload: Mapping[str, Any]) -> bool:
    failed = {str(cond) for cond in (payload.get("failed_conditions") or ())}
    return (
        payload.get("routing_decision") == "pass_to_full_scale"
        and not payload.get("cbe_blocked_reasons")
        and not (failed & _FATAL_GATE45_CONDITIONS)
    )


def _apply_gate45_ratchet_outcome(outcome: StageOutcome, decision: RatchetDecision | None) -> StageOutcome:
    if decision is None:
        return outcome
    env = decision.active_envelope
    payload = {
        **outcome.payload,
        "envelope_sha256": env.envelope_sha256,
        "envelope_round_r": env.round_r,
        "gate45_score": env.gate45_score,
        "ratchet_accepted": bool(decision.accepted),
    }
    failed = tuple(str(cond) for cond in (payload.get("failed_conditions") or ()))
    if payload.get("cbe_blocked_reasons"):
        payload["routing_decision"] = "stop_as_diagnostic_note"
        if "cbe_blocked_fatal" not in failed:
            payload["failed_conditions"] = (*failed, "cbe_blocked_fatal")
        return StageOutcome(outcome.event_kind, payload, usage=outcome.usage, memory_intents=outcome.memory_intents, artifacts=outcome.artifacts)
    if set(failed) & _FATAL_GATE45_CONDITIONS:
        payload["routing_decision"] = "stop_as_diagnostic_note"
        return StageOutcome(outcome.event_kind, payload, usage=outcome.usage, memory_intents=outcome.memory_intents, artifacts=outcome.artifacts)
    if decision.accepted:
        return StageOutcome(outcome.event_kind, payload, usage=outcome.usage, memory_intents=outcome.memory_intents, artifacts=outcome.artifacts)
    if payload.get("routing_decision") == "pass_to_full_scale" or decision.fallback_route == "S11A_DIAG_NOTE":
        payload["routing_decision"] = "stop_as_diagnostic_note"
        stop_cond = "realized_did_not_clear_mid" if decision.fallback_route == "RETRY_EXPANSION" else "envelope_ratchet_fallback_s11a"
        payload["failed_conditions"] = (stop_cond,)
    return StageOutcome(outcome.event_kind, payload, usage=outcome.usage, memory_intents=outcome.memory_intents, artifacts=outcome.artifacts)


def _sync_gate45_accepted_artifacts(
    state: RunState,
    cluster_dir: Path,
    round_r: int,
    payload: Mapping[str, Any],
    decision: RatchetDecision | None,
) -> None:
    live_g45 = cluster_dir / f"{GATE_4_5_STAGE}_record.json"
    accepted_g45 = cluster_dir / "gate45_accepted_record.json"
    is_clean_pass = _is_clean_gate45_pass(payload)
    cluster_meta = state.clusters.get(str(state.active_cluster_id)) or {}
    if cluster_meta.get("reopen_gate_4_5_active", False):
        if is_clean_pass and live_g45.is_file():
            _publish_candidate_ledger(live_g45, accepted_g45)
        return
    mid_cleared_best = bool(cluster_meta.get("mid_cleared_best", False))
    if round_r == 0:
        if is_clean_pass:
            _snapshot_accepted_probe_artifacts(cluster_dir)
            if live_g45.is_file():
                _publish_candidate_ledger(live_g45, accepted_g45)
        elif (
            bool(cluster_meta.get("claim_expansion_enabled", False))
            and not payload.get("cbe_blocked_reasons")
            and {str(c) for c in (payload.get("failed_conditions") or ())} == {"realized_did_not_clear_mid"}
        ):
            _snapshot_accepted_probe_artifacts(cluster_dir)
        return
    if decision is not None and decision.accepted and (is_clean_pass or not mid_cleared_best):
        cand_ledger = _candidate_ledger_path(state, cluster_dir)
        accepted_ledger = _find_cluster_ledger(cluster_dir)
        if cand_ledger is not None and accepted_ledger is not None:
            _publish_candidate_ledger(cand_ledger, accepted_ledger)
            _snapshot_accepted_probe_artifacts(cluster_dir)
        if is_clean_pass and live_g45.is_file():
            _publish_candidate_ledger(live_g45, accepted_g45)
    elif accepted_g45.is_file():
        _publish_candidate_ledger(accepted_g45, live_g45)


def _run_gate_eval(state: RunState, ctx: Any, cfg: AutonomousStageConfig) -> StageOutcome:
    gate_stage = GATE_1_5_STAGE if state.fsm_state is FsmState.S4_GATE_1_5_EVAL else GATE_4_5_STAGE
    cluster_dir = _active_cluster_dir(state, ctx.run_dir, state.fsm_state.value)
    if _find_cluster_ledger(cluster_dir) is None or not (cluster_dir / "peers.json").is_file():
        raise UnverifiedExternalError(f"{state.fsm_state.value} requires proposal_ledger.{{yaml,yml,md}} and peers.json in {cluster_dir}.")
    if gate_stage != GATE_4_5_STAGE:
        return _invoke_domain1_gate(state, ctx, cfg, gate_stage)[1]
    prev_record = _find_previous_gate15_record(cluster_dir)
    if prev_record is None:
        raise UnverifiedExternalError(f"S10_GATE_4_5_EVAL requires prior Gate 1.5 record in {cluster_dir}.")
    cluster_meta = state.clusters.get(str(state.active_cluster_id)) or {}
    if cluster_meta.get("reopen_gate_4_5_active", False):
        round_r = 0
        _, outcome = _invoke_domain1_gate(state, ctx, cfg, gate_stage)
        decision: RatchetDecision | None = None
    else:
        cache_req = _build_gate45_cache_request(state, ctx, cluster_dir, prev_record)
        round_r = cache_req.round_r
        outcome, decision = evaluate_gate45_with_cache(cache_req, lambda: _invoke_domain1_gate(state, ctx, cfg, gate_stage))
    outcome = StageOutcome(
        outcome.event_kind,
        {
            **outcome.payload,
            "budget_headroom_ok": _probe_budget_headroom_ok(state, ctx.outer_policy, usage=outcome.usage),
        },
        usage=outcome.usage,
        memory_intents=outcome.memory_intents,
        artifacts=outcome.artifacts,
    )
    _sync_gate45_accepted_artifacts(state, cluster_dir, round_r, outcome.payload, decision)
    return _apply_gate45_ratchet_outcome(outcome, decision)


def _assert_ast_defines_functions(source: str, required_names: Sequence[str]) -> None:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ContractError(f"Invalid Python syntax: {exc}") from exc
    defined = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    missing = [name for name in required_names if name not in defined]
    if missing:
        raise ContractError(f"Synthesized module missing required top-level function(s): {missing}.")


def _require_finite_positive(raw: Any, label: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)) or float(raw) <= 0.0:
        raise ContractError(f"{label} must be a positive finite number, got {raw!r}.")
    return float(raw)


def _validate_interval_pair(raw: Any, label: str) -> None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ContractError(f"{label} must be a 2-element [low, high] list.")
    low, high = raw
    if isinstance(low, bool) or isinstance(high, bool) or not isinstance(low, (int, float)) or not isinstance(high, (int, float)):
        raise ContractError(f"{label} bounds must be numeric.")
    if not (math.isfinite(float(low)) and math.isfinite(float(high))) or float(low) > float(high):
        raise ContractError(f"{label} bounds must be finite with low <= high.")


def _validate_s5_output(doc: Mapping[str, Any]) -> None:
    spec = doc.get("probe_spec")
    bundle_src = doc.get("bundle_source")
    if isinstance(bundle_src, str) and bundle_src.strip():
        if not isinstance(spec, Mapping):
            raise ContractError("Unified S5 output requires dict 'probe_spec'.")
        val = validate_bundle_source(bundle_src, pre_method=True, filename="experiment_bundle.py")
        if not val.valid and not val.quarantined:
            raise ContractError("Unified S5 'bundle_source' failed validation.")
        return
    src = doc.get("probe_module_source")
    if not isinstance(spec, Mapping) or not isinstance(src, str) or not src.strip():
        raise ContractError("S5 output must contain dict 'probe_spec' and non-empty string 'probe_module_source' or 'bundle_source'.")
    for key in ("baseline_target", "repro_tolerance"):
        val = spec.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ContractError(f"probe_spec.{key} must be finite numeric.")
    if float(spec["repro_tolerance"]) < 0.0:
        raise ContractError("probe_spec.repro_tolerance must be >= 0.")
    _require_finite_positive(spec.get("wall_clock_cap_minutes"), "probe_spec.wall_clock_cap_minutes")
    _require_finite_positive(spec.get("contract_delta"), "probe_spec.contract_delta")
    if spec.get("gate15_h2_region") is not None:
        _validate_interval_pair(spec["gate15_h2_region"], "probe_spec.gate15_h2_region")
    validate_untrusted_python_source(src, forbid_operator_leaks=True)
    _assert_ast_defines_functions(src, ("run_baseline", "run_probe"))


_CLAIM_REG_KEYS = frozenset({"statement", "scope", "depends_on", "intervention", "predictions", "reconsider_if"})


def _validate_claim_registration(
    raw_reg: Any, forbidden_tokens: Sequence[str] = ()
) -> dict[str, Any]:
    if raw_reg is None:
        return {}
    if not isinstance(raw_reg, Mapping):
        raise ContractError("S5 'claim_registration' must be a JSON object when provided.")
    filtered = {k: raw_reg[k] for k in raw_reg if k in _CLAIM_REG_KEYS}
    serialized = json.dumps(filtered, ensure_ascii=False)
    if _OPERATOR_LEAK_RE.search(serialized):
        raise IsolationViolationError("S5 claim_registration contains forbidden method/operator leak token.")
    lowered = serialized.lower()
    for tok in forbidden_tokens:
        cleaned = tok.strip()
        if cleaned and cleaned.lower() in lowered:
            raise IsolationViolationError("S5 claim_registration leaked locked operator or placebo token.")
    return filtered


def _load_locked_operator_tokens(cluster_dir: Path) -> tuple[str, ...]:
    lock_path = cluster_dir / "m2m_operator_lock.json"
    if not lock_path.is_file():
        return ()
    lock = load_operator_lock_file(lock_path)
    return (lock.operator_token, lock.placebo_token) if lock is not None else ()


def _load_accepted_expansion_claims(
    cluster_dir: Path, accepted_claim_ids: Sequence[str]
) -> list[dict[str, str]]:
    accepted = {cid for cid in accepted_claim_ids if cid != "C1"}
    if not accepted:
        return []
    by_id: dict[str, dict[str, str]] = {}
    exp_root = cluster_dir / "expansion"
    if exp_root.is_dir():
        for reg_path in sorted(exp_root.glob("round_*/registration.json")):
            reg = _load_json_if_exists(reg_path)
            cid = str((reg or {}).get("claim_id") or "")
            if cid in accepted:
                by_id[cid] = {
                    "claim_id": cid,
                    "statement": str((reg or {}).get("statement") or ""),
                    "scope": str((reg or {}).get("scope") or ""),
                }
    return [by_id[cid] for cid in accepted_claim_ids if cid in by_id]


def _build_s5_expansion_payload(
    state: RunState, ctx: Any, cluster_dir: Path, round_r: int, target_claim_id: str
) -> dict[str, Any]:
    pre_method_path = cluster_dir / "proposal_ledger.pre_method.yaml"
    if not pre_method_path.is_file():
        raise ContractError(f"Claim expansion S5 requires immutable pre-method snapshot at {pre_method_path}.")
    env_path = cluster_dir / "verified_envelope.json"
    env = load_verified_envelope(env_path) if env_path.is_file() else None
    parent_ids = [c.claim_id for c in env.claims] if env else []
    g45 = _find_previous_gate45_record(cluster_dir) or {}
    cluster_meta = state.clusters.get(str(state.active_cluster_id)) or {}
    return {
        "cluster_id": state.active_cluster_id,
        "mode": "expand_verified_claim",
        "expansion_goal": "compound_to_high" if cluster_meta.get("mid_cleared_best") else "rescue_mid",
        "round_r": round_r,
        "target_claim_id": target_claim_id,
        "parent_claim_ids": parent_ids,
        "accepted_expansion_claims": _load_accepted_expansion_claims(cluster_dir, parent_ids),
        "parent_envelope_sha256": env.envelope_sha256 if env else None,
        "ledger": pre_method_path.read_text(encoding="utf-8"),
        "gate45_feedback": {
            "failed_conditions": [str(c) for c in (g45.get("failed_conditions") or ())],
            "anchor_duels": _extract_anchor_duels(g45),
        },
        "accepted_t4_hints": _load_accepted_hints(ctx, _ALLOWED_T4_HINT_KINDS),
    }


def _run_s5_synthesize(state: RunState, ctx: Any, cfg: AutonomousStageConfig) -> StageOutcome:
    _require_research_backend(cfg, "S5_SYNTHESIZE")
    cluster_dir = _active_cluster_dir(state, ctx.run_dir, "S5_SYNTHESIZE")
    is_expansion = _is_claim_expansion_active(state)
    round_r = _effective_bundle_round_r(state, cluster_dir)
    target_claim_id = _next_expansion_claim_id(cluster_dir)
    if is_expansion:
        payload = _build_s5_expansion_payload(state, ctx, cluster_dir, round_r, target_claim_id)
    else:
        ledger_path = _find_cluster_ledger(cluster_dir)
        if ledger_path is None:
            raise UnverifiedExternalError(f"S5_SYNTHESIZE requires proposal ledger in {cluster_dir}.")
        payload = {
            "cluster_id": state.active_cluster_id,
            "ledger": ledger_path.read_text(encoding="utf-8"),
            "gate15_record": _find_previous_gate15_record(cluster_dir),
            "prior_flight_result": _load_json_if_exists(cluster_dir / "probe" / "flight_result.json"),
            "prior_observation_result": _load_json_if_exists(cluster_dir / "probe" / "observation_result.json"),
            "accepted_t4_hints": _load_accepted_hints(ctx, _ALLOWED_T4_HINT_KINDS),
        }

    forbidden_tokens = _load_locked_operator_tokens(cluster_dir) if is_expansion else ()

    def _validate(doc: Mapping[str, Any]) -> None:
        _validate_s5_output(doc)
        if is_expansion:
            bundle_src = doc.get("bundle_source")
            if not isinstance(bundle_src, str) or not bundle_src.strip():
                raise ContractError("Claim expansion S5 requires unified 'bundle_source'.")
            _validate_claim_registration(doc.get("claim_registration"), forbidden_tokens)

    doc, usage = _call_research_json(
        ctx,
        cfg,
        stage_name="s5_synthesize",
        system_prompt=(
            "Synthesize a pure-Python probe specification and executable module. "
            "Return JSON with 'probe_spec' and either unified 'bundle_source' defining "
            "generate_split(split_tag, seed, regime_spec), fit_models(train_data), predict_models(fitted_state, x_only), "
            "or legacy 'probe_module_source' defining run_baseline(seed) and run_probe(seed, split). "
            "No banned imports (socket/subprocess/urllib/etc) and no operator tokens."
        ),
        user_prompt=json.dumps(payload, ensure_ascii=False, indent=2),
        validator=_validate,
    )
    probe_dir = cluster_dir / "probe"
    bundle_src = doc.get("bundle_source")
    if isinstance(bundle_src, str) and bundle_src.strip():
        validate_or_quarantine_bundle(ctx.run_dir, bundle_src, pre_method=True, filename="experiment_bundle.py")
        probe_dir.mkdir(parents=True, exist_ok=True)
        probe_spec = dict(doc["probe_spec"])
        artifacts: dict[str, str] = {}
        if is_expansion:
            probe_spec["claim_id"] = target_claim_id
            reg = _validate_claim_registration(doc.get("claim_registration"), forbidden_tokens)
            reg_path = _expansion_dir(cluster_dir, round_r) / "registration.json"
            atomic_write_json(reg_path, {"claim_id": target_claim_id, "round_r": round_r, **reg})
            artifacts["claim_registration"] = str(reg_path)
        spec_path = probe_dir / "probe_spec.json"
        bundle_path = probe_dir / "experiment_bundle.py"
        atomic_write_json(spec_path, probe_spec)
        bundle_path.write_text(bundle_src, encoding="utf-8")
        artifacts.update({"probe_spec": str(spec_path), "experiment_bundle": str(bundle_path)})
        return StageOutcome("PROBE_SPEC_LOCKED", {}, usage=usage, artifacts=artifacts)
    probe_dir.mkdir(parents=True, exist_ok=True)
    spec_path = probe_dir / "probe_spec.json"
    module_path = probe_dir / "probe_module.py"
    atomic_write_json(spec_path, dict(doc["probe_spec"]))
    module_path.write_text(str(doc["probe_module_source"]), encoding="utf-8")
    return StageOutcome(
        "PROBE_SPEC_LOCKED",
        {},
        usage=usage,
        artifacts={"probe_spec": str(spec_path), "probe_module": str(module_path)},
    )


def _run_s6_flight_check(state: RunState, ctx: Any, cfg: AutonomousStageConfig) -> StageOutcome:
    cluster_dir = _active_cluster_dir(state, ctx.run_dir, "S6_S0_FLIGHT_CHECK")
    cid = str(state.active_cluster_id)
    probe_dir = cluster_dir / "probe"
    spec_path = probe_dir / "probe_spec.json"
    bundle_path = probe_dir / "experiment_bundle.py"
    if bundle_path.is_file() and spec_path.is_file():
        bundle_src = bundle_path.read_text(encoding="utf-8")
        validate_or_quarantine_bundle(ctx.run_dir, bundle_src, pre_method=True, filename="experiment_bundle.py")
        res = run_bundle_flight_check(probe_dir, bundle_src, json.loads(spec_path.read_text(encoding="utf-8")), _build_sandbox_executor(cfg))
    else:
        module_path = probe_dir / "probe_module.py"
        if not spec_path.is_file() or not module_path.is_file():
            raise UnverifiedExternalError(f"S6_S0_FLIGHT_CHECK requires {spec_path} and {module_path}.")
        probe_spec = json.loads(spec_path.read_text(encoding="utf-8"))
        probe_source = module_path.read_text(encoding="utf-8")
        res = run_s0_flight_harness(
            probe_dir / "s6_work",
            probe_source,
            probe_spec,
            operation_id=f"{cid}-s6-{uuid.uuid4().hex[:8]}",
            executor=_build_sandbox_executor(cfg),
            cancel_check=lambda: ctx.interrupts.should_force_cancel(ctx.run_dir),
        )
    flight_path = probe_dir / "flight_result.json"
    atomic_write_json(flight_path, res)
    if res["passed"]:
        return StageOutcome("FLIGHT_OK", {}, artifacts={"flight_result": str(flight_path)})
    intent = MemoryIntent(
        intent_id=f"env_abort:{cid}:{res['artifact_sha256'][:16]}",
        cluster_id=cid,
        intent_kind="env_abort",
        payload={
            "record_id": f"ecl_env:{cid}:{res['artifact_sha256'][:12]}",
            "kind": "repo_defect",
            "h0_class": "env_defect",
            "normalized_signature": str(res["reason"]).strip().lower(),
            "source_papers": [],
            "high_tier_papers": [],
            "artifact_sha256": str(res["artifact_sha256"]),
        },
    )
    return StageOutcome(
        "ENV_ABORT",
        {"reason": str(res["reason"])},
        memory_intents=(intent,),
        artifacts={"flight_result": str(flight_path)},
    )


def _patch_ledger_primary_experiment(ledger_path: Path, observation: Mapping[str, Any]) -> None:
    raw = yaml.safe_load(ledger_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ContractError(f"Malformed ProposalLedger YAML at {ledger_path}.")
    patched = dict(raw)
    experiments = [dict(exp) for exp in (patched.get("experiments") or ()) if isinstance(exp, Mapping)]
    target_idx = next((idx for idx, exp in enumerate(experiments) if exp.get("exp_id") == "E1"), 0 if experiments else -1)
    update_fields = {
        "evidence_status": "measured",
        "gate_b_state": str(observation["gate_b_state"]),
        "measured_effect": float(observation["measured_effect"]),
        "artifact_sha256": str(observation["artifact_sha256"]),
        "replication_passed": bool(observation["replication_passed"]),
        "is_primary": True,
        "outcome_summary": f"Gate B={observation['gate_b_state']} effect={observation['measured_effect']}",
    }
    if target_idx >= 0:
        for idx, exp in enumerate(experiments):
            exp["is_primary"] = idx == target_idx
        experiments[target_idx].update(update_fields)
    else:
        experiments.append({"exp_id": "E1", "probe_kind": "pilot", "target_claim_ids": ["C1"], **update_fields})
    patched["experiments"] = experiments
    _write_ledger_yaml(ledger_path, patched)
    load_proposal_ledger_yaml(ledger_path)


def _build_gate_b_memory_intents(cid: str, res: Mapping[str, Any]) -> tuple[MemoryIntent, ...]:
    gate_b = str(res["gate_b_state"])
    if gate_b not in {GateB.RESOLVED.value, GateB.DISCONFIRMED.value}:
        return ()
    art_sha = str(res["artifact_sha256"])
    h0_class = str(res.get("h0_class") or ("resolved_confounder" if gate_b == GateB.RESOLVED.value else "disconfirmed_h2"))
    refutation = {
        "record_id": f"erl:{cid}:{art_sha[:12]}",
        "assumption_hash": canonical_json_sha256(f"{cid}:{h0_class}"),
        "distribution_digest": art_sha[:16],
        "gate_b_state": gate_b,
        "fatality_witness": f"gate_b={gate_b}",
        "artifact_sha256": art_sha,
    }
    payload: dict[str, Any] = {"gate_b_state": gate_b, "refutation": refutation}
    if gate_b == GateB.RESOLVED.value:
        payload["confounder"] = {
            "record_id": f"ecl:{cid}:{art_sha[:12]}",
            "kind": "protocol_confounder",
            "h0_class": h0_class,
            "normalized_signature": h0_class.strip().lower(),
            "source_papers": [],
            "high_tier_papers": [],
            "artifact_sha256": art_sha,
        }
    return (MemoryIntent(f"gate_b_neg:{cid}:{art_sha[:16]}", cid, "gate_b_negative", payload),)


def _next_bundle_round_r(cluster_dir: Path) -> int:
    env_path = cluster_dir / "verified_envelope.json"
    return load_verified_envelope(env_path).round_r + 1 if env_path.is_file() else 0


def _build_s7_bundle_spec(state: RunState, ctx: Any, cfg: AutonomousStageConfig) -> PaperBundleSpec:
    cluster_dir = _active_cluster_dir(state, ctx.run_dir, "S7_OBSERVE")
    probe_dir = cluster_dir / "probe"
    spec = json.loads((probe_dir / "probe_spec.json").read_text(encoding="utf-8"))
    f_cfg = cfg.falsification_config
    mode = f_cfg.falsifier_mode if f_cfg is not None else ("same-model" if cfg.critic_evaluator is not None else "off")
    alpha = float(f_cfg.alpha) if f_cfg is not None else 0.05
    dims = tuple(str(d) for d in (spec.get("dim_names") or ()))
    return PaperBundleSpec(
        cluster_dir, ctx.run_dir, (probe_dir / "experiment_bundle.py").read_text(encoding="utf-8"),
        dict(spec.get("regime_spec") or {}), True, "experiment_bundle.py", int(spec.get("seed", 101)),
        str(spec.get("loss_kind") or "mse"), _effective_bundle_round_r(state, cluster_dir),
        int(ctx.outer_policy.max_test_expansion_forks), alpha, _build_sandbox_executor(cfg),
        float(spec.get("contract_delta", 0.0)), dims, mode, cfg.critic_evaluator,
    )


def _run_s7_bundle_observe(state: RunState, ctx: Any, cfg: AutonomousStageConfig) -> StageOutcome:
    cluster_dir = _active_cluster_dir(state, ctx.run_dir, "S7_OBSERVE")
    probe_dir = cluster_dir / "probe"
    outcome = run_paper_explore_and_falsify(_build_s7_bundle_spec(state, ctx, cfg))
    obs_path = probe_dir / "observation_result.json"
    res = json.loads(obs_path.read_text(encoding="utf-8"))
    if not _is_claim_expansion_active(state):
        ledger_path = _find_cluster_ledger(cluster_dir)
        if ledger_path is not None and ledger_path.suffix.lower() in {".yaml", ".yml"}:
            _patch_ledger_primary_experiment(ledger_path, res)
    payload = {"gate_b_state": str(res["gate_b_state"]), "sub_delta_positive": bool(res["sub_delta_positive"]), "replication_passed": bool(res["replication_passed"]), "h0_class": str(res.get("h0_class") or "")}
    arts = {"observation_result": str(obs_path), "mdl_result": str(probe_dir / "mdl_result.json"), "evidence_digest": str(outcome.evidence_digest_path or "")}
    return StageOutcome("OBSERVATION_RECORDED", payload, memory_intents=outcome.memory_intents, artifacts=arts)


def _run_s7_observe(state: RunState, ctx: Any, cfg: AutonomousStageConfig) -> StageOutcome:
    cluster_dir = _active_cluster_dir(state, ctx.run_dir, "S7_OBSERVE")
    cid = str(state.active_cluster_id)
    probe_dir = cluster_dir / "probe"
    spec_path = probe_dir / "probe_spec.json"
    ledger_path = _find_cluster_ledger(cluster_dir)
    if (probe_dir / "experiment_bundle.py").is_file() and spec_path.is_file() and ledger_path is not None:
        return _run_s7_bundle_observe(state, ctx, cfg)
    module_path = probe_dir / "probe_module.py"
    if not spec_path.is_file() or not module_path.is_file() or ledger_path is None:
        raise UnverifiedExternalError(f"S7_OBSERVE requires probe_spec.json, probe_module.py, and proposal ledger in {cluster_dir}.")
    res = run_s7_observe_harness(
        probe_dir / "s7_work",
        module_path.read_text(encoding="utf-8"),
        json.loads(spec_path.read_text(encoding="utf-8")),
        operation_id=f"{cid}-s7-{uuid.uuid4().hex[:8]}",
        executor=_build_sandbox_executor(cfg),
        cancel_check=lambda: ctx.interrupts.should_force_cancel(ctx.run_dir),
    )
    obs_path = probe_dir / "observation_result.json"
    atomic_write_json(obs_path, res)
    if ledger_path.suffix.lower() in {".yaml", ".yml"}:
        _patch_ledger_primary_experiment(ledger_path, res)
    intents = _build_gate_b_memory_intents(cid, res)
    return StageOutcome(
        "OBSERVATION_RECORDED",
        {
            "gate_b_state": str(res["gate_b_state"]),
            "sub_delta_positive": bool(res["sub_delta_positive"]),
            "replication_passed": bool(res["replication_passed"]),
            "h0_class": str(res.get("h0_class") or ""),
        },
        memory_intents=intents,
        artifacts={"observation_result": str(obs_path)},
    )


def _validate_s8_output(doc: Mapping[str, Any]) -> None:
    data_source = doc.get("data_source")
    predictors = doc.get("predictors")
    if not isinstance(data_source, str) or not data_source.strip():
        raise ContractError("S8 output requires non-empty string 'data_source'.")
    if not isinstance(predictors, Mapping) or set(predictors.keys()) != _REQUIRED_MDL_MODEL_SET:
        raise ContractError("S8 output 'predictors' must contain exact keys {'M0', 'M1', 'M2'}.")
    validate_untrusted_python_source(data_source, forbid_operator_leaks=True)
    _assert_ast_defines_functions(data_source, ("load_split",))
    for model_id in ("M0", "M1", "M2"):
        src = predictors[model_id]
        if not isinstance(src, str) or not src.strip():
            raise ContractError(f"S8 predictor {model_id} must be a non-empty string.")
        validate_untrusted_python_source(src, forbid_operator_leaks=True)
        _assert_ast_defines_functions(src, ("predict",))


def _patch_ledger_compress_summary(ledger_path: Path, *, mdl_gain: float, y_new_verified: bool, y_new_sha: str | None = None) -> None:
    if ledger_path.suffix.lower() not in {".yaml", ".yml"}:
        return
    raw = yaml.safe_load(ledger_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ContractError(f"Malformed ProposalLedger YAML at {ledger_path}.")
    patched = dict(raw)
    patched["compress_summary"] = {"mdl_gain": float(mdl_gain), "y_new_verified": bool(y_new_verified)}
    if y_new_sha is not None:
        experiments = [dict(exp) for exp in (patched.get("experiments") or ()) if isinstance(exp, Mapping)]
        if not any(exp.get("artifact_sha256") == y_new_sha for exp in experiments):
            experiments.append(
                {
                    "exp_id": f"E_YNEW_{len(experiments) + 1}",
                    "probe_kind": "y_new",
                    "target_claim_ids": ["C1"],
                    "intervention": "Blind held-out Y_new interval verification",
                    "predictions": {"H0": "outside", "H1": "inside H1", "H2": "inside M*"},
                    "reconsider_if": "CI95 outside M* or overlaps H1",
                    "cost_tier": "low",
                    "evidence_status": "measured",
                    "gate_b_state": "PERSISTENT",
                    "artifact_sha256": y_new_sha,
                    "replication_passed": True,
                    "is_primary": False,
                }
            )
        patched["experiments"] = experiments
    _write_ledger_yaml(ledger_path, patched)
    load_proposal_ledger_yaml(ledger_path)


def _run_s8_compress(state: RunState, ctx: Any, cfg: AutonomousStageConfig) -> StageOutcome:
    cluster_dir = _active_cluster_dir(state, ctx.run_dir, "S8_COMPRESS")
    cid = str(state.active_cluster_id)
    probe_dir = cluster_dir / "probe"
    mdl_path = probe_dir / "mdl_result.json"
    if (probe_dir / "experiment_bundle.py").is_file() and mdl_path.is_file():
        res = json.loads(mdl_path.read_text(encoding="utf-8"))
        if not _is_claim_expansion_active(state):
            ledger_path = _find_cluster_ledger(cluster_dir)
            if ledger_path is not None:
                _patch_ledger_compress_summary(ledger_path, mdl_gain=float(res["mdl_gain_bps"]), y_new_verified=False)
        event_kind = "COMPRESS_VERIFIED" if res["passed"] else "COMPRESS_FAILED"
        return StageOutcome(event_kind, {"mdl_gain_bps": float(res["mdl_gain_bps"])}, artifacts={"mdl_result": str(mdl_path)})
    _require_research_backend(cfg, "S8_COMPRESS")
    obs = _load_json_if_exists(probe_dir / "observation_result.json")
    if obs is None:
        raise UnverifiedExternalError(f"S8_COMPRESS requires probe/observation_result.json in {cluster_dir}.")
    doc, usage = _call_research_json(
        ctx,
        cfg,
        stage_name="s8_compress",
        system_prompt=(
            "Synthesize MDL compression benchmark code for CBE S8. "
            "Return JSON with 'data_source' (defining load_split() -> {'train': [...], 'holdout': [{'y': float, 'sigma': float, ...}], 'sample_ids': [...]}) "
            "and 'predictors' mapping 'M0', 'M1', 'M2' to pure-Python sources each defining predict(sample) -> float and K_PARAMS int. "
            "No banned imports or operator tokens."
        ),
        user_prompt=json.dumps({"cluster_id": cid, "observation_result": obs}, ensure_ascii=False, indent=2),
        validator=_validate_s8_output,
    )
    min_gain = float(getattr(ctx.outer_policy, "min_required_mdl_gain_bps", 0.05))
    res = run_s8_mdl_harness(
        cluster_dir / "probe" / "s8_work",
        str(doc["data_source"]),
        {k: str(v) for k, v in doc["predictors"].items()},
        min_required_gain_bps=min_gain,
        operation_id=f"{cid}-s8-{uuid.uuid4().hex[:8]}",
        executor=_build_sandbox_executor(cfg),
        cancel_check=lambda: ctx.interrupts.should_force_cancel(ctx.run_dir),
    )
    mdl_path = cluster_dir / "probe" / "mdl_result.json"
    atomic_write_json(mdl_path, res)
    ledger_path = _find_cluster_ledger(cluster_dir)
    if ledger_path is not None:
        _patch_ledger_compress_summary(ledger_path, mdl_gain=float(res["mdl_gain_bps"]), y_new_verified=False)
    event_kind = "COMPRESS_VERIFIED" if res["passed"] else "COMPRESS_FAILED"
    return StageOutcome(
        event_kind,
        {"mdl_gain_bps": float(res["mdl_gain_bps"])},
        usage=usage,
        artifacts={"mdl_result": str(mdl_path)},
    )


def _extract_frozen_h2_region(cluster_dir: Path) -> tuple[float, float] | None:
    probe_spec = _load_json_if_exists(cluster_dir / "probe" / "probe_spec.json") or {}
    raw = probe_spec.get("gate15_h2_region")
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        return (float(raw[0]), float(raw[1]))
    g15 = _find_previous_gate15_record(cluster_dir) or {}
    raw_g15 = g15.get("gate15_h2_region")
    if isinstance(raw_g15, (list, tuple)) and len(raw_g15) == 2:
        return (float(raw_g15[0]), float(raw_g15[1]))
    return None


def _validate_s9_output(doc: Mapping[str, Any]) -> None:
    y_spec = doc.get("y_new_spec")
    src = doc.get("y_new_module_source")
    if not isinstance(y_spec, Mapping) or not isinstance(src, str) or not src.strip():
        raise ContractError("S9 output must contain dict 'y_new_spec' and string 'y_new_module_source'.")
    _validate_interval_pair(y_spec.get("m_star_region"), "y_new_spec.m_star_region")
    _validate_interval_pair(y_spec.get("h1_region"), "y_new_spec.h1_region")
    _require_finite_positive(y_spec.get("delta_new"), "y_new_spec.delta_new")
    validate_untrusted_python_source(src, forbid_operator_leaks=True)
    _assert_ast_defines_functions(src, ("run_y_new",))


def _resolve_bundle_shifted_regime(spec: Mapping[str, Any], round_r: int) -> dict[str, Any]:
    regimes = spec.get("shifted_regimes")
    if isinstance(regimes, list) and round_r < len(regimes) and isinstance(regimes[round_r], Mapping):
        return dict(regimes[round_r])
    if isinstance(regimes, Mapping) and str(round_r) in regimes and isinstance(regimes[str(round_r)], Mapping):
        return dict(regimes[str(round_r)])
    if isinstance(spec.get("shifted_regime"), Mapping):
        sr = dict(spec["shifted_regime"])
        if round_r == 0:
            return sr
        base_shift = float(sr.get("shift", 0.35))
        next_shift = round(base_shift + 0.22 * round_r, 4)
        if next_shift > 0.90:
            next_shift = round(0.15 + 0.22 * (round_r % 3), 4)
        return {**sr, "shift": next_shift, "round_r": round_r}
    base = dict(spec.get("regime_spec") or {})
    return {**base, "shift": round(float(base.get("shift", 0.0)) + 0.35 + 0.25 * round_r, 4), "round_r": round_r}


def _archive_prior_ynew(ynew_path: Path) -> None:
    if ynew_path.is_file():
        prev_sha = _sha256_file(ynew_path)
        ynew_path.with_name(f"y_new_result.prev.{prev_sha[:8]}.json").write_bytes(ynew_path.read_bytes())


def _build_s9_confirm_spec(state: RunState, ctx: Any, cfg: AutonomousStageConfig) -> PaperConfirmSpec:
    cluster_dir = _active_cluster_dir(state, ctx.run_dir, "S9_VERIFY_Y_NEW")
    spec = _load_json_if_exists(cluster_dir / "probe" / "probe_spec.json") or {}
    round_r = _effective_bundle_round_r(state, cluster_dir)
    claim_id = _next_expansion_claim_id(cluster_dir) if _is_claim_expansion_active(state) else str(spec.get("claim_id") or f"C{round_r + 1}")
    f_cfg = cfg.falsification_config
    alpha = float(f_cfg.alpha) if f_cfg is not None else 0.05
    return PaperConfirmSpec(
        cluster_dir, ctx.run_dir, claim_id,
        round_r, _resolve_bundle_shifted_regime(spec, round_r),
        str(spec.get("inequality_direction") or "lower_is_better"),
        float(spec.get("null_margin_tau0", 0.0)), int(ctx.outer_policy.max_test_expansion_forks),
        alpha, (0.10, 0.95), True, "experiment_bundle.py",
        str(spec.get("loss_kind") or "mse"), _build_sandbox_executor(cfg),
    )


def _stage_candidate_expansion_ledger(
    cluster_dir: Path,
    state: RunState,
    round_r: int,
    ynew_res: Mapping[str, Any],
    mdl_res: Mapping[str, Any],
) -> Path:
    accepted_path = _find_cluster_ledger(cluster_dir)
    if accepted_path is None or accepted_path.suffix.lower() not in {".yaml", ".yml"}:
        raise ContractError(f"Expansion candidate staging requires YAML ledger in {cluster_dir}.")
    parent_raw = yaml.safe_load(accepted_path.read_text(encoding="utf-8"))
    parent_loaded = load_ledger_from_file(accepted_path, venue=state.venue or "ICLR", year=state.year or 2026, cluster_id=state.active_cluster_id)
    parent_dict = parent_loaded.to_dict()
    cand = dict(parent_raw)
    claim_id = str(ynew_res.get("claim_id") or _next_expansion_claim_id(cluster_dir))
    reg = _load_json_if_exists(_expansion_dir(cluster_dir, round_r) / "registration.json") or {}
    claims = [dict(c) for c in (cand.get("claims") or ()) if isinstance(c, Mapping)]
    if not any(str(c.get("id")) == claim_id for c in claims):
        entry: dict[str, Any] = {
            "id": claim_id,
            "statement": str(reg.get("statement") or f"Verified expansion claim {claim_id} under round {round_r} shifted regime."),
            "scope": str(reg.get("scope") or parent_dict["problem_and_hypothesis"].get("intended_scope") or "shifted regime"),
        }
        if isinstance(reg.get("depends_on"), list):
            entry["depends_on"] = [str(d) for d in reg["depends_on"]]
        claims.append(entry)
    cand["claims"] = claims
    experiments = [dict(exp) for exp in (cand.get("experiments") or ()) if isinstance(exp, Mapping)]
    obs = _load_json_if_exists(cluster_dir / "probe" / "observation_result.json") or {}
    obs_sha = str(obs.get("artifact_sha256") or "")
    if obs_sha and not any(exp.get("artifact_sha256") == obs_sha for exp in experiments):
        experiments.append({
            "exp_id": f"E{round_r + 1}", "probe_kind": "counterexample", "target_claim_ids": [claim_id],
            "intervention": str(reg.get("intervention") or f"Expansion round {round_r} explore intervention for {claim_id}"),
            "predictions": dict(reg.get("predictions") or {"H0": "flat", "H1": "linear", "H2": "sinusoid"}),
            "reconsider_if": str(reg.get("reconsider_if") or "H0"),
            "evidence_status": "measured", "gate_b_state": str(obs.get("gate_b_state") or "PERSISTENT"),
            "measured_effect": float(obs.get("measured_effect", 0.0)), "artifact_sha256": obs_sha,
            "replication_passed": bool(obs.get("replication_passed", True)), "is_primary": False,
        })
    ynew_sha = str(ynew_res["artifact_sha256"])
    if not any(exp.get("artifact_sha256") == ynew_sha for exp in experiments):
        experiments.append({
            "exp_id": f"E_YNEW_R{round_r}", "probe_kind": "y_new", "target_claim_ids": [claim_id],
            "intervention": f"Blind held-out Y_new verification for {claim_id} (round {round_r})",
            "predictions": {"H0": "outside", "H1": "inside H1", "H2": "inside M*"},
            "reconsider_if": "CI95 outside M* or overlaps H1", "cost_tier": "low",
            "evidence_status": "measured", "gate_b_state": "PERSISTENT",
            "measured_effect": float(ynew_res.get("directional_effect", 0.0)),
            "artifact_sha256": ynew_sha, "replication_passed": True, "is_primary": False,
        })
    cand["experiments"] = experiments
    cand["compress_summary"] = {"mdl_gain": float(mdl_res.get("mdl_gain_bps", 0.0)), "y_new_verified": True}
    cand.pop("registered_contract_digest", None)
    cand["parent_contract_digest"] = str(parent_dict["registered_contract_digest"])
    cand["contract_revision"] = int(_active_cluster(state, "S9_VERIFY_Y_NEW").get("contract_revision", parent_loaded.contract_revision + 1))
    cand_path = _expansion_dir(cluster_dir, round_r) / "candidate_ledger.yaml"
    _write_ledger_yaml(cand_path, cand)
    cand_dict = load_proposal_ledger_yaml(cand_path).to_dict()
    inv = check_regime_b_invariants(RegimeBCheckInput(parent_dict, cand_dict, "PERSISTENT", False))
    if not inv["valid"]:
        raise ContractError(f"Expansion candidate violated Regime B invariants: {inv['violations']}")
    return cand_path


def _run_s9_bundle_confirm(state: RunState, ctx: Any, cfg: AutonomousStageConfig) -> StageOutcome:
    cluster_dir = _active_cluster_dir(state, ctx.run_dir, "S9_VERIFY_Y_NEW")
    probe_dir = cluster_dir / "probe"
    ynew_path = probe_dir / "y_new_result.json"
    _archive_prior_ynew(ynew_path)
    confirm_spec = _build_s9_confirm_spec(state, ctx, cfg)
    outcome = run_paper_confirm_y_new(confirm_spec)
    mdl_res = _load_json_if_exists(probe_dir / "mdl_result.json") or {"mdl_gain_bps": 0.0}
    res = json.loads(ynew_path.read_text(encoding="utf-8"))
    artifacts: dict[str, str] = {"y_new_result": str(ynew_path)}
    if outcome.passed:
        if _is_claim_expansion_active(state):
            cand_path = _stage_candidate_expansion_ledger(cluster_dir, state, confirm_spec.round_r, res, mdl_res)
            artifacts["candidate_ledger"] = str(cand_path)
        else:
            ledger_path = _find_cluster_ledger(cluster_dir)
            if ledger_path is not None:
                _patch_ledger_compress_summary(ledger_path, mdl_gain=float(mdl_res["mdl_gain_bps"]), y_new_verified=True, y_new_sha=str(res["artifact_sha256"]))
            _snapshot_accepted_probe_artifacts(cluster_dir)
    event_kind = "Y_NEW_VERIFIED" if outcome.passed else "Y_NEW_FAILED"
    return StageOutcome(event_kind, {"track_a_subset_ok": bool(outcome.passed)}, memory_intents=outcome.memory_intents, artifacts=artifacts)


def _run_s9_verify_y_new(state: RunState, ctx: Any, cfg: AutonomousStageConfig) -> StageOutcome:
    cluster_dir = _active_cluster_dir(state, ctx.run_dir, "S9_VERIFY_Y_NEW")
    cluster = _active_cluster(state, "S9_VERIFY_Y_NEW")
    probe_dir = cluster_dir / "probe"
    if (
        (probe_dir / "experiment_bundle.py").is_file()
        and (probe_dir / "bundle_explore_result.json").is_file()
        and not cluster.get("reopen_gate_4_5_active")
    ):
        return _run_s9_bundle_confirm(state, ctx, cfg)
    _require_research_backend(cfg, "S9_VERIFY_Y_NEW")
    cid = str(state.active_cluster_id)
    mdl_res = _load_json_if_exists(cluster_dir / "probe" / "mdl_result.json")
    if mdl_res is None:
        raise UnverifiedExternalError(f"S9_VERIFY_Y_NEW requires probe/mdl_result.json in {cluster_dir}.")
    obs_res = _load_json_if_exists(cluster_dir / "probe" / "observation_result.json") or {}
    ynew_path = cluster_dir / "probe" / "y_new_result.json"
    prev_ynew = _load_json_if_exists(ynew_path) or {}
    prior_ids = frozenset(
        str(sid)
        for sid in (
            *obs_res.get("observe_sample_ids", ()),
            *mdl_res.get("mdl_sample_ids", ()),
            *prev_ynew.get("y_new_sample_ids", ()),
        )
    )
    frozen_h2_region = _extract_frozen_h2_region(cluster_dir)
    doc, usage = _call_research_json(
        ctx,
        cfg,
        stage_name="s9_verify_y_new",
        system_prompt=(
            "Synthesize blind Y_new out-of-sample verification for CBE S9. "
            "Return JSON with 'y_new_spec' ({'m_star_region':[low,high], 'h1_region':[low,high], 'delta_new': float>0}) "
            "and 'y_new_module_source' defining run_y_new(seed: int) -> {'sample_ids':[...], 'observations':[float,...]} "
            "using sample IDs strictly disjoint from prior_sample_ids. No banned imports or operator tokens."
        ),
        user_prompt=json.dumps(
            {
                "cluster_id": cid,
                "mdl_result": mdl_res,
                "frozen_gate15_h2_region": list(frozen_h2_region) if frozen_h2_region else None,
                "prior_sample_ids_count": len(prior_ids),
                "prior_sample_ids_sample": sorted(prior_ids)[:20],
            },
            ensure_ascii=False,
            indent=2,
        ),
        validator=_validate_s9_output,
    )
    res = run_s9_y_new_harness(
        cluster_dir / "probe" / "s9_work",
        str(doc["y_new_module_source"]),
        dict(doc["y_new_spec"]),
        gate15_h2_region=frozen_h2_region,
        prior_sample_ids=prior_ids,
        operation_id=f"{cid}-s9-{uuid.uuid4().hex[:8]}",
        executor=_build_sandbox_executor(cfg),
        cancel_check=lambda: ctx.interrupts.should_force_cancel(ctx.run_dir),
    )
    if ynew_path.is_file():
        prev_sha = _sha256_file(ynew_path)
        archive_path = ynew_path.with_name(f"y_new_result.prev.{prev_sha[:8]}.json")
        archive_path.write_bytes(ynew_path.read_bytes())
    atomic_write_json(ynew_path, res)
    if res["passed"]:
        ledger_path = _find_cluster_ledger(cluster_dir)
        if ledger_path is not None:
            _patch_ledger_compress_summary(
                ledger_path,
                mdl_gain=float(mdl_res["mdl_gain_bps"]),
                y_new_verified=True,
                y_new_sha=str(res["artifact_sha256"]),
            )
    event_kind = "Y_NEW_VERIFIED" if res["passed"] else "Y_NEW_FAILED"
    return StageOutcome(
        event_kind,
        {"track_a_subset_ok": bool(res["track_a_subset_ok"])},
        usage=usage,
        artifacts={"y_new_result": str(ynew_path)},
    )


_M2M_SPEC_KEYS = frozenset(
    {
        "structural_operators_added",
        "bounded_scalar_params_added",
        "complexity_tier",
        "placebo_matched_compute_and_params",
        "severed_causal_path",
    }
)


def _extract_vault_operator_proposal(
    entries: Sequence[Mapping[str, Any]],
    *,
    mdl_beats_simpler: bool = False,
) -> dict[str, Any] | None:
    for entry in reversed(entries):
        if entry.get("kind") != "operator_proposal":
            continue
        payload = entry.get("payload")
        if not isinstance(payload, Mapping):
            continue
        op_tok = str(payload.get("operator_token") or "").strip()
        pl_tok = str(payload.get("placebo_token") or "").strip()
        if not op_tok or not pl_tok:
            continue
        if op_tok == pl_tok:
            raise ContractError("Vault operator_proposal must have distinct operator_token and placebo_token.")
        if _M2M_SPEC_KEYS.intersection(payload.keys()):
            spec = M2MOperatorSpec(
                structural_operators_added=int(payload.get("structural_operators_added", 0)),
                bounded_scalar_params_added=int(payload.get("bounded_scalar_params_added", 0)),
                complexity_tier=str(payload.get("complexity_tier") or "minimal"),
                placebo_matched_compute_and_params=bool(payload.get("placebo_matched_compute_and_params", False)),
                severed_causal_path=str(payload.get("severed_causal_path") or ""),
                mdl_beats_simpler_models=mdl_beats_simpler,
                pi_multi_component_waiver=bool(payload.get("pi_multi_component_waiver", False)),
            )
            violations = validate_m2m_operator(spec)
            if violations:
                raise ContractError(f"validate_m2m_operator rejected vault proposal: {violations}")
        return {**dict(payload), "operator_token": op_tok, "placebo_token": pl_tok}
    return None


def _write_and_project_operator_lock(
    cluster_dir: Path,
    state: RunState,
    proposal: Mapping[str, Any],
) -> tuple[Path, str]:
    lock_path = cluster_dir / "m2m_operator_lock.json"
    tokens = {
        "operator_token": str(proposal["operator_token"]),
        "placebo_token": str(proposal["placebo_token"]),
    }
    lock_sha = canonical_json_sha256(tokens)
    atomic_write_json(
        lock_path,
        {
            **tokens,
            "operator_description": str(proposal.get("operator_description") or proposal.get("structural_change_summary") or tokens["operator_token"]),
            "placebo_description": str(proposal.get("placebo_description") or f"Matched placebo control {tokens['placebo_token']}"),
            "severed_causal_path": str(proposal.get("severed_causal_path") or ""),
            "lock_sha256": lock_sha,
        },
    )
    ledger_path = _find_cluster_ledger(cluster_dir)
    if ledger_path is not None and ledger_path.suffix.lower() in {".yaml", ".yml"}:
        base_ledger = load_ledger_from_file(
            ledger_path,
            venue=state.venue or "ICLR",
            year=state.year or 2026,
            cluster_id=state.active_cluster_id,
        )
        if base_ledger.method_state != "unlocked_verified":
            pre_method_path = cluster_dir / "proposal_ledger.pre_method.yaml"
            if not pre_method_path.is_file():
                _publish_candidate_ledger(ledger_path, pre_method_path)
            op_text = f"{tokens['operator_token']} ({proposal.get('operator_description') or proposal.get('structural_change_summary') or ''}) vs placebo {tokens['placebo_token']}"
            projected = project_s9_5_operator_ledger(base_ledger, op_text, op_text)
            _write_ledger_yaml(ledger_path, projected.to_dict())
            load_proposal_ledger_yaml(ledger_path)
    return lock_path, lock_sha


def _validate_s9_5_proposal(doc: Mapping[str, Any], mdl_beats_simpler: bool) -> None:
    for key in ("operator_token", "placebo_token", "operator_description", "placebo_description", "severed_causal_path"):
        if not isinstance(doc.get(key), str) or not str(doc[key]).strip():
            raise ContractError(f"S9.5 operator proposal requires non-empty string field {key!r}.")
    if str(doc["operator_token"]).strip() == str(doc["placebo_token"]).strip():
        raise ContractError("operator_token and placebo_token must be distinct.")
    struct_ops = doc.get("structural_operators_added")
    scalar_params = doc.get("bounded_scalar_params_added")
    if isinstance(struct_ops, bool) or not isinstance(struct_ops, int) or struct_ops < 0:
        raise ContractError("structural_operators_added must be a non-negative integer.")
    if isinstance(scalar_params, bool) or not isinstance(scalar_params, int) or scalar_params < 0:
        raise ContractError("bounded_scalar_params_added must be a non-negative integer.")
    spec = M2MOperatorSpec(
        structural_operators_added=struct_ops,
        bounded_scalar_params_added=scalar_params,
        complexity_tier=str(doc.get("complexity_tier") or "minimal"),
        placebo_matched_compute_and_params=bool(doc.get("placebo_matched_compute_and_params", False)),
        severed_causal_path=str(doc["severed_causal_path"]),
        mdl_beats_simpler_models=mdl_beats_simpler,
        pi_multi_component_waiver=bool(doc.get("pi_multi_component_waiver", False)),
    )
    violations = validate_m2m_operator(spec)
    if violations:
        raise ContractError(f"validate_m2m_operator rejected proposal: {violations}")


def _run_s9_5_m2m_prep(state: RunState, ctx: Any, cfg: AutonomousStageConfig) -> StageOutcome:
    cluster_dir = _active_cluster_dir(state, ctx.run_dir, "S9_5_M2M_PREP")
    lock_path = cluster_dir / "m2m_operator_lock.json"
    if lock_path.is_file():
        lock = load_operator_lock_file(lock_path)
        if lock is None:
            raise ContractError(f"Failed to load operator lock from {lock_path}.")
        return StageOutcome("M2M_OPERATOR_LOCKED", {"m2m_lock_sha256": lock.lock_sha256}, artifacts={"operator_lock": str(lock_path)})
    mdl_res = _load_json_if_exists(cluster_dir / "probe" / "mdl_result.json") or {}
    mdl_passed = bool(mdl_res.get("passed", False))
    if not is_benchmark_sealed(ctx.run_dir, state):
        vault_prop = _extract_vault_operator_proposal(
            unlock_deferred_method_vault(ctx.run_dir, state),
            mdl_beats_simpler=mdl_passed,
        )
        if vault_prop is not None:
            written, lock_sha = _write_and_project_operator_lock(cluster_dir, state, vault_prop)
            return StageOutcome("M2M_OPERATOR_LOCKED", {"m2m_lock_sha256": lock_sha}, artifacts={"operator_lock": str(written)})
    if not cfg.has_autonomous_research_backend():
        raise UnverifiedExternalError(f"S9_5_M2M_PREP requires {lock_path}, vault operator_proposal, or --research-model.")
    cross_ops = [] if is_benchmark_sealed(ctx.run_dir, state) else unseal_cross_subfield_operator_vault(ctx.run_dir, state.fsm_state)
    ynew_res = _load_json_if_exists(cluster_dir / "probe" / "y_new_result.json") or {}
    doc, usage = _call_research_json(
        ctx,
        cfg,
        stage_name="s9_5_m2m_prep",
        system_prompt=(
            "Propose one minimal bijective M2M operator and compute-matched placebo control. "
            "Return JSON with operator_token, placebo_token, operator_description, placebo_description, "
            "severed_causal_path, structural_operators_added (<=1), bounded_scalar_params_added (<=1), "
            "complexity_tier ('minimal'), placebo_matched_compute_and_params (true)."
        ),
        user_prompt=json.dumps(
            {
                "mdl_result": mdl_res,
                "y_new_result": ynew_res,
                "cross_subfield_operators": cross_ops[:5],
            },
            ensure_ascii=False,
            indent=2,
        ),
        validator=lambda candidate: _validate_s9_5_proposal(candidate, mdl_passed),
    )
    written, lock_sha = _write_and_project_operator_lock(cluster_dir, state, doc)
    return StageOutcome(
        "M2M_OPERATOR_LOCKED",
        {"m2m_lock_sha256": lock_sha},
        usage=usage,
        artifacts={"operator_lock": str(written)},
    )


def _strip_operator_tokens(text: str) -> str:
    return _OPERATOR_LEAK_RE.sub("[redacted]", text)


def _run_s11a_diag_note(state: RunState, ctx: Any, cfg: AutonomousStageConfig) -> StageOutcome:
    del cfg
    cluster_dir = _active_cluster_dir(state, ctx.run_dir, "S11A_DIAG_NOTE")
    cid = str(state.active_cluster_id)
    obs = _load_accepted_probe_json(cluster_dir, "observation_result.json") or {}
    g45 = _find_previous_gate45_record(cluster_dir) or {}
    raw_gb = str(obs.get("gate_b_state") or _active_cluster(state, "S11A_DIAG_NOTE").get("last_gate_b_state") or GateB.AMBIGUOUS.value)
    gate_b = GateB(raw_gb)
    summary_raw = (
        f"Zero-GPU diagnostic closure for {cid}. Gate B={gate_b.value}, "
        f"measured_effect={obs.get('measured_effect')}, "
        f"gate45_decision={g45.get('routing_decision')}."
    )
    refs = [
        name
        for name in ("probe/observation_result.json", f"{GATE_4_5_STAGE}_record.json")
        if (cluster_dir / name).is_file()
    ]
    markdown = render_diagnostic_note_markdown(cid, gate_b, _strip_operator_tokens(summary_raw), refs)
    note_path = cluster_dir / "diagnostic_note.md"
    note_path.write_text(markdown, encoding="utf-8")
    event_kind = "DIAG_NOTE_CONTINUE" if state.clusters_tried < ctx.outer_policy.max_clusters_tried else "DIAG_NOTE_EXPORTED_STOP"
    return StageOutcome(event_kind, {}, artifacts={"diagnostic_note": str(note_path)})


def _build_contract_from_artifacts(cluster_dir: Path, cid: str, state: RunState) -> tuple[Path, str]:
    ledger_path = _find_cluster_ledger(cluster_dir)
    if ledger_path is None:
        raise UnverifiedExternalError(f"S12_CONTRACT_LOCK requires proposal ledger in {cluster_dir}.")
    ledger = load_ledger_from_file(ledger_path, venue=state.venue or "ICLR", year=state.year or 2026, cluster_id=cid)
    ledger_dict = ledger.to_dict()
    g45 = _load_accepted_gate45_record(cluster_dir)
    mdl_res = _load_accepted_probe_json(cluster_dir, "mdl_result.json")
    ynew_res = _load_accepted_probe_json(cluster_dir, "y_new_result.json")
    if g45 is None or mdl_res is None or ynew_res is None:
        raise UnverifiedExternalError(
            f"S12_CONTRACT_LOCK requires Gate 4.5 record, mdl_result.json, and y_new_result.json in {cluster_dir}."
        )
    op_lock = load_operator_lock_file(cluster_dir / "m2m_operator_lock.json") if (cluster_dir / "m2m_operator_lock.json").is_file() else None
    delta = ledger.success_contract.min_effect_delta
    if delta is None or not math.isfinite(delta) or delta <= 0.0:
        raise ContractError("S12_CONTRACT_LOCK requires positive finite min_effect_delta.")
    ledger_claim_ids = {claim.id for claim in ledger.claims}
    env_path = cluster_dir / "verified_envelope.json"
    env_sha: str | None = None
    if env_path.is_file():
        env = load_verified_envelope(env_path)
        claim_ids = tuple(receipt.claim_id for receipt in env.claims)
        missing_in_ledger = [cid for cid in claim_ids if cid not in ledger_claim_ids]
        if missing_in_ledger:
            raise ContractError(f"S12 verified_envelope claim(s) missing from proposal ledger: {missing_in_ledger}.")
        env_sha = env.envelope_sha256
    else:
        claim_ids = tuple(claim.id for claim in ledger.claims) or ("C1",)
    g15 = _find_previous_gate15_record(cluster_dir) or {}
    sealed_reg_digest = str(g15.get("registered_contract_digest") or ledger_dict["registered_contract_digest"])
    state_rev = int((state.clusters.get(cid) or {}).get("contract_revision", 1))
    request = ContractBuildRequest(
        cluster_id=cid,
        contract_revision=max(int(ledger.contract_revision), state_rev),
        epoch_15=Epoch15Payload(
            registered_contract_digest=sealed_reg_digest,
            primary_metric=ledger.success_contract.primary_metric,
            min_effect_delta=float(delta),
            intended_scope={"venue": ledger.venue, "year": ledger.year, "claim_ids": list(claim_ids)},
        ),
        epoch_45=Epoch45Payload(
            compressed_explanation_sha256=str(mdl_res["artifact_sha256"]),
            y_new_artifact_sha256=str(ynew_res["artifact_sha256"]),
            gate45_record_sha256=canonical_json_sha256(g45),
            verified_envelope_sha256=env_sha,
        ),
        epoch_48=Epoch48Payload(
            m2m_lock_sha256=op_lock.lock_sha256 if op_lock else canonical_json_sha256("diagnostic_only"),
            placebo_id=op_lock.placebo_token if op_lock else "none",
            allowed_code_paths=("probe/", "scale/"),
            allowed_claim_envelope=claim_ids,
        ),
    )
    contract = build_research_contract(request)
    sha = write_contract_lock(contract, cluster_dir)
    verify_contract_lock(cluster_dir, sha, require_all_three=True)
    return cluster_dir / "research_contract.sha256", sha


def _existing_contract_matches_current(cluster_dir: Path, state: RunState) -> str | None:
    sha_path = cluster_dir / "research_contract.sha256"
    contract = _load_json_if_exists(cluster_dir / "research_contract.json")
    if not sha_path.is_file() or contract is None:
        return None
    cluster = state.clusters.get(state.active_cluster_id) if state.active_cluster_id else None
    if int(contract.get("contract_revision", 0)) != int((cluster or {}).get("contract_revision", 1)):
        return None
    epoch_45 = (contract.get("epochs") or {}).get("epoch_4_5") or {}
    mdl_res = _load_accepted_probe_json(cluster_dir, "mdl_result.json")
    if mdl_res is not None and str(epoch_45.get("compressed_explanation_sha256") or "") != str(mdl_res.get("artifact_sha256") or ""):
        return None
    ynew_res = _load_accepted_probe_json(cluster_dir, "y_new_result.json")
    if ynew_res is not None and str(epoch_45.get("y_new_artifact_sha256") or "") != str(ynew_res.get("artifact_sha256") or ""):
        return None
    g45 = _load_accepted_gate45_record(cluster_dir)
    if g45 is not None and str(epoch_45.get("gate45_record_sha256") or "") != canonical_json_sha256(g45):
        return None
    sha = sha_path.read_text(encoding="utf-8").strip()
    verify_contract_lock(cluster_dir, sha, require_all_three=True)
    return sha


def _run_s12_contract_lock(state: RunState, ctx: Any, cfg: AutonomousStageConfig) -> StageOutcome:
    del cfg
    cluster_dir = _active_cluster_dir(state, ctx.run_dir, "S12_CONTRACT_LOCK")
    sha_path = cluster_dir / "research_contract.sha256"
    reusable_sha = _existing_contract_matches_current(cluster_dir, state)
    if reusable_sha is not None:
        return StageOutcome("CONTRACT_LOCKED", {"research_contract_sha256": reusable_sha}, artifacts={"contract_lock": str(sha_path)})
    written_path, sha = _build_contract_from_artifacts(cluster_dir, str(state.active_cluster_id), state)
    return StageOutcome("CONTRACT_LOCKED", {"research_contract_sha256": sha}, artifacts={"contract_lock": str(written_path)})


def _stage_aris_skill_if_present(
    ctx: Any,
    skill_name: str,
    staging_root: Path,
    cluster_dir: Path,
    contract_sha: str,
    redacted_input: Mapping[str, Any],
) -> None:
    if ctx.verified_aris is None:
        return
    policy = load_aris_policy(_resolve_config_resource("aris_allowlist.yaml"))
    stage_isolated_skill(
        SkillStagingRequest(
            skill_name=skill_name,
            verified_checkout=ctx.verified_aris,
            policy=policy,
            staging_root=staging_root,
            redacted_input=redacted_input,
            contract_lock_dir=cluster_dir,
            expected_contract_sha256=contract_sha,
        )
    )


def _read_expected_contract_sha(cluster_dir: Path) -> str:
    sha_path = cluster_dir / "research_contract.sha256"
    if not sha_path.is_file():
        raise UnverifiedExternalError(f"Missing research_contract.sha256 in {cluster_dir}.")
    return sha_path.read_text(encoding="utf-8").strip()


def _run_s13_rebind_only(cluster_dir: Path, run_dir: Path, contract_sha: str) -> StageOutcome | None:
    scale_art_path = cluster_dir / "scale" / "scale_artifacts.json"
    if not scale_art_path.is_file():
        return None
    doc = json.loads(scale_art_path.read_text(encoding="utf-8"))
    claims = list(doc.get("claims") or ())
    artifacts = {k: Path(v) for k, v in (doc.get("artifacts") or {}).items()}
    bind_claims_to_artifacts(claims, artifacts, allowed_root=run_dir)
    verify_contract_lock(cluster_dir, contract_sha, require_all_three=True)
    _clear_pending_tickets_if_route(run_dir, frozenset({"experiment_ticket"}))
    return StageOutcome("SCALE_BOUND", {}, artifacts={"scale_artifacts": str(scale_art_path), "rebind_only": "true"})


def _validate_s13_scale_output(doc: Mapping[str, Any]) -> None:
    bundle_src = doc.get("method_bundle_source")
    if isinstance(bundle_src, str) and bundle_src.strip():
        val = validate_bundle_source(bundle_src, pre_method=False, filename="method_bundle.py")
        if not val.valid:
            raise ContractError("S13 'method_bundle_source' failed validation.")
        return
    src = doc.get("scale_module_source")
    if not isinstance(src, str) or not src.strip():
        raise ContractError("S13 output requires non-empty string 'scale_module_source' or 'method_bundle_source'.")
    validate_untrusted_python_source(src, forbid_operator_leaks=False)
    _assert_ast_defines_functions(src, ("run_scale",))


def _clear_pending_tickets_if_route(run_dir: Path, expected_routes: frozenset[str]) -> None:
    tickets_path = run_dir / "runtime" / "pending_tickets.json"
    doc = _load_json_if_exists(tickets_path)
    if doc and str(doc.get("route") or "") in expected_routes:
        tickets_path.unlink(missing_ok=True)


def _run_s13_aris_scale(state: RunState, ctx: Any, cfg: AutonomousStageConfig) -> StageOutcome:
    cluster_dir = _active_cluster_dir(state, ctx.run_dir, "S13_ARIS_SCALE")
    cluster = _active_cluster(state, "S13_ARIS_SCALE")
    cid = str(state.active_cluster_id)
    contract_sha = _read_expected_contract_sha(cluster_dir)
    verify_contract_lock(cluster_dir, contract_sha, require_all_three=True)
    if cluster.get("scale_execution_mode") == "rebind_only":
        rebound = _run_s13_rebind_only(cluster_dir, ctx.run_dir, contract_sha)
        if rebound is not None:
            return rebound
    _require_research_backend(cfg, "S13_ARIS_SCALE")
    tickets_doc = _load_json_if_exists(ctx.run_dir / "runtime" / "pending_tickets.json")
    exp_tickets = tickets_doc.get("tickets", []) if (tickets_doc and tickets_doc.get("route") == "experiment_ticket") else []
    scale_dir = cluster_dir / "scale"
    scale_dir.mkdir(parents=True, exist_ok=True)
    _stage_aris_skill_if_present(
        ctx, "experiment-bridge", scale_dir / f"aris_exp_{uuid.uuid4().hex[:8]}",
        cluster_dir, contract_sha, {"cluster_id": cid, "experiment_tickets": exp_tickets},
    )
    evidence_digest = _load_json_if_exists(cluster_dir / "probe" / "evidence_digest.json")
    doc, usage = _call_research_json(
        ctx,
        cfg,
        stage_name="s13_scale",
        system_prompt=(
            "Synthesize full-scale verification module for CBE S13. "
            "Return JSON with either 'method_bundle_source' (3-function method_bundle.py) "
            "or legacy 'scale_module_source' defining run_scale(seed: int)."
        ),
        user_prompt=json.dumps(
            {
                "cluster_id": cid,
                "contract_sha256": contract_sha,
                "operator_lock": _load_json_if_exists(cluster_dir / "m2m_operator_lock.json"),
                "experiment_tickets": exp_tickets,
                "evidence_digest": evidence_digest,
            },
            ensure_ascii=False,
            indent=2,
        ),
        validator=_validate_s13_scale_output,
    )
    method_src = doc.get("method_bundle_source")
    if isinstance(method_src, str) and method_src.strip():
        probe_spec = _load_json_if_exists(cluster_dir / "probe" / "probe_spec.json") or {}
        contract_doc = _load_json_if_exists(cluster_dir / "research_contract.json") or {}
        e48 = (contract_doc.get("epochs") or {}).get("epoch_4_8") or {}
        envelope_claims = tuple(str(c) for c in (e48.get("allowed_claim_envelope") or ()))
        if not envelope_claims and (cluster_dir / "verified_envelope.json").is_file():
            envelope_claims = tuple(r.claim_id for r in load_verified_envelope(cluster_dir / "verified_envelope.json").claims)
        alpha_total = float(cfg.falsification_config.alpha) if cfg.falsification_config is not None else 0.05
        wave_out = run_paper_method_wave(
            MethodWaveSpec(
                cluster_dir=cluster_dir,
                run_dir=ctx.run_dir,
                method_source=method_src,
                regime_spec=dict(doc.get("regime_spec") or probe_spec.get("regime_spec") or {}),
                shifted_regime=dict(doc.get("shifted_regime") or _resolve_bundle_shifted_regime(probe_spec, 0)),
                claim_id=str(doc.get("claim_id") or (envelope_claims[0] if envelope_claims else "C1")),
                claim_ids=envelope_claims,
                alpha_total=alpha_total,
                inequality_direction=str(doc.get("inequality_direction") or probe_spec.get("inequality_direction") or "lower_is_better"),
                loss_kind=str(doc.get("loss_kind") or probe_spec.get("loss_kind") or "mse"),
                executor=_build_sandbox_executor(cfg),
            )
        )
        if not wave_out.get("passed"):
            raise ContractError(
                f"S13 method wave verification failed: reasons={wave_out.get('reason_codes')}, holm_accepted={wave_out.get('holm_accepted')}"
            )
        scale_art_path = scale_dir / "scale_artifacts.json"
        _stage_aris_skill_if_present(
            ctx, "result-to-claim", scale_dir / f"aris_r2c_{uuid.uuid4().hex[:8]}",
            cluster_dir, contract_sha, {"cluster_id": cid, "metrics_sha256": wave_out["metrics_sha256"], "claims": wave_out["claims"]},
        )
        verify_contract_lock(cluster_dir, contract_sha, require_all_three=True)
        _clear_pending_tickets_if_route(ctx.run_dir, frozenset({"experiment_ticket"}))
        return StageOutcome("SCALE_BOUND", {}, usage=usage, artifacts={"scale_artifacts": str(scale_art_path), "evidence_digest": str(wave_out["evidence_digest_path"])})
    s13_work = scale_dir / "s13_work"
    s13_work.mkdir(parents=True, exist_ok=True)
    scale_src = str(doc["scale_module_source"])
    (scale_dir / "scale_module.py").write_text(scale_src, encoding="utf-8")
    (s13_work / "scale_module.py").write_text(scale_src, encoding="utf-8")
    runner = (
        "import json, os, sys\n"
        "sys.path.insert(0, os.getcwd())\n"
        "import scale_module\n"
        "result = scale_module.run_scale(seed=404)\n"
        "with open(_CBE_RESULT_PATH, 'w', encoding='utf-8') as handle:\n"
        "    json.dump(result, handle, sort_keys=True)\n"
    )
    harness_out = run_isolated_python_harness(
        s13_work,
        f"{cid}-s13-{uuid.uuid4().hex[:8]}",
        runner,
        executor=_build_sandbox_executor(cfg),
        cancel_check=lambda: ctx.interrupts.should_force_cancel(ctx.run_dir),
    )
    metrics_path = scale_dir / "metrics.json"
    atomic_write_json(metrics_path, {"metrics": harness_out.get("metrics", {}), "claims": harness_out.get("claims", [])})
    metrics_sha = _sha256_file(metrics_path)
    raw_claims = harness_out.get("claims")
    if not isinstance(raw_claims, list) or not raw_claims:
        raise ContractError("run_scale must return a non-empty 'claims' list.")
    bound_input: list[dict[str, str]] = []
    for idx, item in enumerate(raw_claims):
        if not isinstance(item, Mapping) or not isinstance(item.get("id"), str) or not item["id"].strip():
            raise ContractError(f"run_scale claims[{idx}] must be a mapping with a non-empty string 'id'.")
        claim_id = item["id"].strip()
        bound_input.append(
            {
                "id": claim_id,
                "statement": str(item.get("statement") or claim_id),
                "source": "metrics",
                "expected_sha256": metrics_sha,
            }
        )
    artifacts = {"metrics": metrics_path}
    bind_claims_to_artifacts(bound_input, artifacts, allowed_root=ctx.run_dir)
    scale_art_path = scale_dir / "scale_artifacts.json"
    atomic_write_json(
        scale_art_path,
        {"claims": bound_input, "artifacts": {"metrics": str(metrics_path)}, "metrics_sha256": metrics_sha},
    )
    _stage_aris_skill_if_present(
        ctx, "result-to-claim", scale_dir / f"aris_r2c_{uuid.uuid4().hex[:8]}",
        cluster_dir, contract_sha, {"cluster_id": cid, "metrics_sha256": metrics_sha, "claims": bound_input},
    )
    verify_contract_lock(cluster_dir, contract_sha, require_all_three=True)
    _clear_pending_tickets_if_route(ctx.run_dir, frozenset({"experiment_ticket"}))
    return StageOutcome("SCALE_BOUND", {}, usage=usage, artifacts={"scale_artifacts": str(scale_art_path)})


def _peers_to_bib_entries(peers_path: Path) -> list[dict[str, Any]]:
    doc = _load_json_if_exists(peers_path)
    rows = doc.get("peers") if isinstance(doc, Mapping) else None
    if not isinstance(rows, list):
        return []
    entries: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for idx, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            continue
        raw_key = str(row.get("paper_id") or f"peer_{idx}")
        base_key = _SAFE_BIB_KEY_RE.sub("_", raw_key).strip("_") or f"peer_{idx}"
        cite_key = base_key if base_key not in seen_keys else f"{base_key}_{idx}"
        suffix = idx
        while cite_key in seen_keys:
            suffix += 1
            cite_key = f"{base_key}_{suffix}"
        seen_keys.add(cite_key)
        title = str(row.get("title") or cite_key)
        entries.append({"cite_key": cite_key, "title": title, "venue": str(row.get("venue") or "Conference"), "year": row.get("year")})
    return entries


def _deserialize_pending_draft_tickets(run_dir: Path) -> tuple[list[WriterTicket], list[RenderTicket]]:
    doc = _load_json_if_exists(run_dir / "runtime" / "pending_tickets.json")
    if not doc:
        return [], []
    route = str(doc.get("route") or "")
    raw_items = doc.get("tickets") if isinstance(doc.get("tickets"), list) else []
    writer_tickets: list[WriterTicket] = []
    render_tickets: list[RenderTicket] = []
    if route == "writer_ticket":
        for item in raw_items:
            writer_tickets.append(
                WriterTicket(
                    ticket_type=TicketKind(str(item["ticket_type"])),
                    claim_id=str(item["claim_id"]),
                    span=str(item["span"]),
                    closure_criterion=str(item["closure_criterion"]),
                )
            )
    elif route == "render_ticket":
        for item in raw_items:
            render_tickets.append(
                RenderTicket(
                    claim_id=str(item["claim_id"]),
                    figure_or_section_ref=str(item["figure_or_section_ref"]),
                    visibility_issue=str(item["visibility_issue"]),
                    closure_criterion=str(item["closure_criterion"]),
                )
            )
    return writer_tickets, render_tickets


def _resolve_manuscript_hooks(ctx: Any, cfg: AutonomousStageConfig) -> AuditHooks:
    if cfg.manuscript_hooks is not None:
        return cfg.manuscript_hooks
    if ctx.verified_aris is None:
        raise UnverifiedExternalError(
            "S14_DRAFT_AND_AUDIT requires verified ARIS checkout (--require-aris) for INTEGRITY_FORENSICS."
        )
    verified = ctx.verified_aris
    return AuditHooks(
        compile_fn=run_supervisor_latex_compile,
        forensics_fn=lambda m_dir, p_path: run_pinned_anti_autoresearch_forensics(verified, m_dir, p_path),
    )


def _merge_bib_entries(
    peer_entries: Sequence[Mapping[str, Any]],
    software_entries: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for entry in (*peer_entries, *software_entries):
        cite_key = str(entry.get("cite_key") or "").strip()
        if not cite_key or cite_key in seen_keys:
            continue
        seen_keys.add(cite_key)
        merged.append(dict(entry))
    return merged


def _project_proposal_ledger(raw_ledger: Mapping[str, Any]) -> dict[str, Any]:
    projected: dict[str, Any] = {}
    if raw_ledger.get("topic") is not None:
        projected["topic"] = raw_ledger.get("topic")
    prob = raw_ledger.get("problem_and_hypothesis")
    if isinstance(prob, Mapping):
        prob_keys = ("H0_confounder", "H1_consensus", "H2_alternative", "intended_scope")
        projected["problem_and_hypothesis"] = {k: prob[k] for k in prob_keys if k in prob}
    raw_claims = raw_ledger.get("claims")
    if isinstance(raw_claims, list):
        projected["claims"] = [
            {k: item[k] for k in ("id", "claim_id", "statement", "scope") if k in item}
            for item in raw_claims
            if isinstance(item, Mapping)
        ]
    contract = raw_ledger.get("success_contract")
    if isinstance(contract, Mapping):
        projected["success_contract"] = {
            k: contract[k] for k in ("primary_metric", "min_effect_delta") if k in contract
        }
    raw_exps = raw_ledger.get("experiments")
    if isinstance(raw_exps, list):
        exp_keys = ("exp_id", "probe_kind", "target_claim_ids", "gate_b_state", "measured_effect", "replication_passed")
        projected["experiments"] = [
            {k: item[k] for k in exp_keys if k in item}
            for item in raw_exps
            if isinstance(item, Mapping)
        ]
    return projected


def _project_verified_envelope(env_doc: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "cluster_id": env_doc.get("cluster_id"),
        "round_r": env_doc.get("round_r"),
        "claims": [
            {k: item[k] for k in ("claim_id", "effect", "p_value", "round_r") if k in item}
            for item in (env_doc.get("claims") or ())
            if isinstance(item, Mapping)
        ],
    }


def _build_s14_sealed_evidence(
    cluster_dir: Path,
    scale_art: Mapping[str, Any],
    figure_specs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    evidence: dict[str, Any] = {
        "scale_artifacts": {
            "claims": list(scale_art.get("claims") or ()),
            "receipt_numbers": dict(scale_art.get("receipt_numbers") or {}),
            "holm_accepted": list(scale_art.get("holm_accepted") or ()),
            "passed": scale_art.get("passed"),
        },
        "figures": [
            {"id": str(fig.get("id") or ""), "label": str(fig.get("label") or ""), "caption": str(fig.get("caption") or "")}
            for fig in figure_specs
        ],
    }
    ledger_path = _find_cluster_ledger(cluster_dir)
    if ledger_path is not None and ledger_path.suffix.lower() in {".yaml", ".yml"}:
        raw_ledger = yaml.safe_load(ledger_path.read_text(encoding="utf-8"))
        if isinstance(raw_ledger, Mapping):
            evidence["proposal_ledger"] = _project_proposal_ledger(raw_ledger)
    env_doc = _load_json_if_exists(cluster_dir / "verified_envelope.json")
    if env_doc is not None:
        evidence["verified_envelope"] = _project_verified_envelope(env_doc)
    metrics_doc = _load_json_if_exists(cluster_dir / "scale" / "metrics.json")
    if metrics_doc is not None:
        evidence["scale_metrics"] = metrics_doc
    for probe_name in ("observation_result.json", "mdl_result.json", "y_new_result.json"):
        probe_doc = _load_accepted_probe_json(cluster_dir, probe_name)
        if probe_doc is not None:
            evidence[probe_name.removesuffix(".json")] = probe_doc
    return evidence


def _run_s14_draft_and_audit(state: RunState, ctx: Any, cfg: AutonomousStageConfig) -> StageOutcome:
    cluster_dir = _active_cluster_dir(state, ctx.run_dir, "S14_DRAFT_AND_AUDIT")
    cid = str(state.active_cluster_id)
    contract_sha = _read_expected_contract_sha(cluster_dir)
    verify_contract_lock(cluster_dir, contract_sha, require_all_three=True)
    scale_art = _load_json_if_exists(cluster_dir / "scale" / "scale_artifacts.json")
    if scale_art is None:
        raise UnverifiedExternalError(f"S14_DRAFT_AND_AUDIT requires scale/scale_artifacts.json in {cluster_dir}.")
    writer_tickets, render_tickets = _deserialize_pending_draft_tickets(ctx.run_dir)
    hooks = _resolve_manuscript_hooks(ctx, cfg)
    sealed_flag = is_benchmark_sealed(ctx.run_dir, state)
    fig_res = generate_manuscript_figures(ctx.run_dir, cluster_dir, sealed_run=sealed_flag)
    bib_entries = _merge_bib_entries(_peers_to_bib_entries(cluster_dir / "peers.json"), fig_res.software_bib_entries)
    verified_bib_keys = frozenset(str(item["cite_key"]) for item in bib_entries)
    draft_sections: DraftedManuscriptSections | None = None
    writer_usage: ActualUsage | None = None
    writer_fallback_reason: str | None = None
    if cfg.has_autonomous_research_backend():
        writer_req = WriterRequest(
            cluster_id=cid,
            sealed_evidence=_build_s14_sealed_evidence(cluster_dir, scale_art, fig_res.figure_specs),
            verified_bib_keys=verified_bib_keys,
            writer_tickets=tuple(writer_tickets),
            render_tickets=tuple(render_tickets),
            sealed_run=sealed_flag,
        )
        try:
            draft_sections, writer_usage = draft_manuscript_sections(
                writer_req,
                lambda sys_p, usr_p, val: _call_research_json(
                    ctx, cfg, stage_name="s14_writer", system_prompt=sys_p, user_prompt=usr_p, validator=val
                ),
            )
        except ContractError as exc:
            writer_fallback_reason = str(exc)
            draft_sections = None
    result = build_manuscript_and_audits(
        ManuscriptBuildSpec(
            run_dir=ctx.run_dir,
            cluster_id=cid,
            research_contract_sha256=contract_sha,
            claims=list(scale_art.get("claims") or ()),
            artifacts={k: Path(v) for k, v in (scale_art.get("artifacts") or {}).items()},
            bib_entries=bib_entries,
            figure_specs=fig_res.figure_specs,
            writer_tickets=tuple(writer_tickets),
            render_tickets=tuple(render_tickets),
            draft_sections=draft_sections,
        ),
        hooks=hooks,
    )
    pre_audit = run_s14_deterministic_pre_audit(
        S14PreAuditRequest(
            tex_text=result.tex_path.read_text(encoding="utf-8"),
            verified_bib_keys=verified_bib_keys,
            receipt_numbers={str(k): float(v) for k, v in (scale_art.get("receipt_numbers") or {}).items()},
        )
    )
    if not pre_audit.passed:
        raise ContractError(f"S14 deterministic pre-audit failed: {pre_audit.reason_codes}")
    manifest_doc: dict[str, Any] = {
        "tex_path": str(result.tex_path),
        "pdf_path": str(result.pdf_path),
        "tex_tree_sha256": result.tex_tree_sha256,
        "manuscript_pdf_sha256": result.manuscript_pdf_sha256,
        "audit_receipt_digests": result.audit_receipt_digests,
        "pre_audit": {
            "schema_version": pre_audit.schema_version,
            "passed": pre_audit.passed,
            "missing_citations": list(pre_audit.missing_citations),
            "float_mismatches": list(pre_audit.float_mismatches),
            "reason_codes": list(pre_audit.reason_codes),
        },
    }
    if writer_fallback_reason is not None:
        manifest_doc["writer_fallback_reason"] = writer_fallback_reason
    manifest_path = ctx.run_dir / "manuscript" / "build_manifest.json"
    atomic_write_json(manifest_path, manifest_doc)
    _clear_pending_tickets_if_route(ctx.run_dir, frozenset({"writer_ticket", "render_ticket"}))
    return StageOutcome(
        "AUDITS_EMITTED",
        {"receipt_digests": result.audit_receipt_digests},
        usage=writer_usage,
        artifacts={"build_manifest": str(manifest_path), "manuscript_pdf": str(result.pdf_path)},
    )


def _run_s15_gap_router(state: RunState, ctx: Any, cfg: AutonomousStageConfig) -> StageOutcome:
    cluster_dir = _active_cluster_dir(state, ctx.run_dir, "S15_GAP_ROUTER")
    manifest = _load_json_if_exists(ctx.run_dir / "manuscript" / "build_manifest.json")
    contract = _load_json_if_exists(cluster_dir / "research_contract.json")
    if manifest is None or contract is None:
        raise UnverifiedExternalError("S15_GAP_ROUTER requires manuscript/build_manifest.json and research_contract.json.")
    tex_path = Path(str(manifest["tex_path"]))
    tex_text = tex_path.read_text(encoding="utf-8")
    epoch_48 = (contract.get("epochs") or {}).get("epoch_4_8") or {}
    allowed_claims = tuple(str(cid) for cid in (epoch_48.get("allowed_claim_envelope") or ()))
    allowed_set = set(allowed_claims)
    deps_by_claim: dict[str, list[str]] = {}
    ledger_path = _find_cluster_ledger(cluster_dir)
    if ledger_path is not None and ledger_path.suffix.lower() in {".yaml", ".yml"}:
        raw_ledger = yaml.safe_load(ledger_path.read_text(encoding="utf-8")) or {}
        for item in raw_ledger.get("claims") or ():
            if isinstance(item, Mapping) and item.get("id"):
                deps_by_claim[str(item["id"])] = [str(d) for d in (item.get("depends_on") or ()) if str(d) in allowed_set]
    graph_claims = [{"id": cid, "depends_on": deps_by_claim.get(cid, [])} for cid in allowed_claims]
    projection = ManuscriptProjection(
        paper_key=str(state.active_cluster_id),
        blind_text=f"# [Manuscript]\n{tex_text}",
        visibility={"body_truncated": False, "appendix_available": False, "appendix_included": False},
    )
    router_ctx = RouterContext(
        graph=build_normalized_evidence_graph(graph_claims),
        expected_contract_claim_ids=frozenset(allowed_claims),
        gpu_hours_cap=float(ctx.outer_policy.probe_gpu_hours_cap),
    )
    evaluator = _build_domain2_evaluator(ctx, cfg)
    start_in = evaluator.input_tokens if isinstance(evaluator, MeteredEvaluator) else 0
    start_out = evaluator.output_tokens if isinstance(evaluator, MeteredEvaluator) else 0
    started = time.monotonic()
    _bundle, outcome = RouterScheduler.run_router(
        RouterExecutionRequest(
            run_dir=ctx.run_dir,
            projection=projection,
            manuscript_excerpt=tex_text[:4000],
            evaluator=evaluator,
            router_context=router_ctx,
            manuscript_pdf_sha256=str(manifest["manuscript_pdf_sha256"]),
        ),
        ctx.journal,
    )
    usage = _metered_usage_delta(evaluator, start_in, start_out, time.monotonic() - started)
    if usage is None:
        return outcome
    return StageOutcome(outcome.event_kind, outcome.payload, usage=usage, memory_intents=outcome.memory_intents, artifacts=outcome.artifacts)


def _build_portfolio_summary(state: RunState) -> list[dict[str, Any]]:
    if not state.clusters:
        return [{"cluster_id": str(state.active_cluster_id or "none"), "status": "active"}]
    return [
        {"cluster_id": cid, "status": str(entry.get("status") or "active"), "sealed": bool(entry.get("sealed"))}
        for cid, entry in sorted(state.clusters.items())
    ]


def _build_sealed_eval_request(state: RunState, ctx: Any, cfg: AutonomousStageConfig) -> SealedEvalRequest:
    cluster_dir = _active_cluster_dir(state, ctx.run_dir, state.fsm_state.value)
    manifest = _load_json_if_exists(ctx.run_dir / "manuscript" / "build_manifest.json")
    clearance = _load_json_if_exists(ctx.run_dir / "runtime" / "router_clearance.json")
    if manifest is None or clearance is None:
        raise UnverifiedExternalError("Sealed evaluation requires build_manifest.json and router_clearance.json.")
    if cfg.sealed_refs_dir is None:
        raise UnverifiedExternalError("Sealed evaluation requires --sealed-refs-dir.")
    _check_ot5_disjoint_refs(cfg.refs_dir, cfg.sealed_refs_dir)
    sealed_model = cfg.effective_sealed_model()
    if not sealed_model:
        raise UnverifiedExternalError("Sealed evaluation requires --sealed-model or --model.")
    normalized_model = normalize_sealed_vision_model(sealed_model)
    year = state.year or 2026
    spec = FinalEvaluationSpec(
        lineage_id=state.lineage_id,
        manuscript_pdf=Path(str(manifest["pdf_path"])),
        refs_dir=cfg.sealed_refs_dir,
        venue=state.venue or "ICLR",
        year=year,
        ref_year=year - 1,
        model=normalized_model,
        model_supports_vision=True,
        checkpoint_path=ctx.run_dir / "caches" / "domain3_sealed_eval" / "d3.jsonl",
        out_report_md=ctx.run_dir / "sealed" / "report.md",
    )
    return SealedEvalRequest(
        run_dir=ctx.run_dir,
        spec=spec,
        audits_dir=ctx.run_dir / "audits",
        manuscript_dir=ctx.run_dir / "manuscript",
        expected_tex_tree_sha256=str(manifest["tex_tree_sha256"]),
        expected_pdf_sha256=str(manifest["manuscript_pdf_sha256"]),
        research_contract_sha256=_read_expected_contract_sha(cluster_dir),
        portfolio_lineage_summary=_build_portfolio_summary(state),
        registry_dir=Path(ctx.runtime_config.sealed_registry_dir).expanduser(),
        router_gap_free_pdf_sha256=str(clearance["router_gap_free_pdf_sha256"]),
        non_standard_aris_pin=ctx.non_standard_aris_pin,
        run_eval_cmd=cfg.sealed_eval_cmd_runner,
    )


def _run_s16_science_freeze(state: RunState, ctx: Any, cfg: AutonomousStageConfig) -> StageOutcome:
    req = _build_sealed_eval_request(state, ctx, cfg)
    manifest = SealedEvalSupervisor.preflight_science_freeze(req)
    return StageOutcome(
        "FREEZE_APPROVED",
        {"science_freeze_sha256": str(manifest["science_freeze_sha256"])},
        artifacts={"science_freeze_manifest": str(ctx.run_dir / "sealed" / "science_freeze_manifest.json")},
    )


def _run_s17_sealed_eval(state: RunState, ctx: Any, cfg: AutonomousStageConfig) -> StageOutcome:
    manifest = _load_json_if_exists(ctx.run_dir / "sealed" / "science_freeze_manifest.json")
    if manifest is None:
        raise UnverifiedExternalError("S17_SEALED_EVAL requires sealed/science_freeze_manifest.json.")
    expected_freeze_sha = canonical_json_sha256(
        {k: v for k, v in manifest.items() if k != "science_freeze_sha256"}
    )
    if manifest.get("science_freeze_sha256") != expected_freeze_sha:
        raise ContractError("science_freeze_manifest.json SHA-256 verification failed.")
    req = _build_sealed_eval_request(state, ctx, cfg)

    def _reducer(cur: RunState, ev: dict[str, Any]) -> RunState:
        return apply_event_dict(cur, ev, ctx.outer_policy)

    def _on_claimed(claim_sha: str) -> None:
        ctx.lease.assert_owner()
        cur = ctx.store.load_state()
        if cur.sealed_eval_status in {"CLAIMED", "STARTED", "COMPLETED"}:
            return
        ctx.store.commit_event("FSM_EVENT", {"kind": "SEALED_EVAL_CLAIMED", "payload": {"claim_sha256": claim_sha}}, _reducer)

    def _on_started() -> None:
        ctx.lease.assert_owner()
        cur = ctx.store.load_state()
        if cur.sealed_eval_status in {"STARTED", "COMPLETED"}:
            return
        ctx.store.commit_event("FSM_EVENT", {"kind": "SEALED_EVAL_STARTED", "payload": {}}, _reducer)

    envelope = SealedEvalSupervisor.execute_sealed_evaluation(req, manifest, on_claimed=_on_claimed, on_started=_on_started)
    return StageOutcome(
        "SEALED_EVAL_COMPLETED",
        {"receipt_sha256": str(envelope["receipt_sha256"])},
        artifacts={"intermediate_events_committed": "true", "p_accept": str(envelope["p_accept"])},
    )


_AUTONOMOUS_HANDLERS: dict[FsmState, Callable[[RunState, Any, AutonomousStageConfig], StageOutcome]] = {
    FsmState.S3_GATE_1_5_PREP: _run_s3_prep,
    FsmState.S4_GATE_1_5_EVAL: _run_gate_eval,
    FsmState.S5_SYNTHESIZE: _run_s5_synthesize,
    FsmState.S6_S0_FLIGHT_CHECK: _run_s6_flight_check,
    FsmState.S7_OBSERVE: _run_s7_observe,
    FsmState.S8_COMPRESS: _run_s8_compress,
    FsmState.S9_VERIFY_Y_NEW: _run_s9_verify_y_new,
    FsmState.S9_5_M2M_PREP: _run_s9_5_m2m_prep,
    FsmState.S10_GATE_4_5_EVAL: _run_gate_eval,
    FsmState.S11A_DIAG_NOTE: _run_s11a_diag_note,
    FsmState.S12_CONTRACT_LOCK: _run_s12_contract_lock,
    FsmState.S13_ARIS_SCALE: _run_s13_aris_scale,
    FsmState.S14_DRAFT_AND_AUDIT: _run_s14_draft_and_audit,
    FsmState.S15_GAP_ROUTER: _run_s15_gap_router,
    FsmState.S16_SCIENCE_FREEZE: _run_s16_science_freeze,
    FsmState.S17_SEALED_EVAL: _run_s17_sealed_eval,
}
AUTONOMOUS_STAGE_STATES = frozenset(_AUTONOMOUS_HANDLERS.keys())


def run_autonomous_stage(state: RunState, ctx: Any, cfg: AutonomousStageConfig) -> StageOutcome:
    """Dispatch the current FSM state to its unattended pure-CLI autonomous handler."""
    handler = _AUTONOMOUS_HANDLERS.get(state.fsm_state)
    if handler is None:
        raise ContractError(f"No autonomous stage handler registered for state {state.fsm_state.value}.")
    return handler(state, ctx, cfg)
