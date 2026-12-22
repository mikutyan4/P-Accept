"""Unified v1 bridge wiring Wave 1 modules into paper-mode S1..S14 stages."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from p_accept.evaluators.base import BaseOfflineEvaluator
from p_accept.presets import search_preset_peers
from p_accept.proposal_gate import canonical_json_sha256

from cbe.contracts import IsolationViolationError
from cbe.enums import GateB
from cbe.primitives.extract import (
    FEATURED_TIERS,
    REGULAR_TIERS,
    ContrastiveExtractResult,
    ExtractInnovationConfig,
    ExtractQuery,
    compute_dirichlet_log_odds,
    pair_topical_twins,
    promote_ecl_confounders_to_q1,
    resolve_preset_without_future_leak,
    run_innovative_extract,
    select_diverse_extract_candidates,
)
from cbe.runtime.bundle_harness import (
    QUARANTINE_SCHEMA,
    BundleConfirmRequest,
    BundleConfirmResult,
    BundleExploreRequest,
    BundleExploreResult,
    BundleValidationResult,
    ConfirmClaimSpec,
    run_bundle_confirm_y_new,
    run_bundle_explore,
    validate_bundle_source,
)
from cbe.runtime.claim_expansion import (
    ClaimTestInput,
    ExpansionProposal,
    Ot2OutcomeInput,
    RatchetDecision,
    RegimeACache,
    VerifiedClaimReceipt,
    build_verified_envelope,
    evaluate_holm_claims,
    load_verified_envelope,
    ratchet_claim_envelope,
    round_alpha_budget,
    route_ot2_negative_outcome,
    save_verified_envelope,
)
from cbe.runtime.coverage_and_calibration import CoverageRequest, compute_coverage
from cbe.runtime.executors import LocalSandboxExecutor, OCIExecutor, SSHExecutor
from cbe.runtime.falsification_gate import (
    MdlCheckResult,
    SignificanceRequest,
    SignificanceResult,
    TicketAdjudication,
    TicketOutcomeSet,
    adjudicate_ticket,
    build_loro_splits,
    evaluate_significance,
    filter_verified_tickets,
    validate_falsifier_ticket,
)
from cbe.runtime.hitl import is_benchmark_sealed
from cbe.runtime.journal import MemoryIntent
from cbe.runtime.sandbox_harness import run_isolated_python_harness
from cbe.runtime.stages import StageOutcome
from cbe.state.fsm import _FATAL_GATE45_CONDITIONS, native_gate45_to_event
from cbe.state.memory import EpistemicMemory
from cbe.state.store import atomic_write_json

DEFERRED_VAULT_REL = Path("runtime") / "vault" / "deferred_method_vault.jsonl"
EVIDENCE_DIGEST_SCHEMA = "cbe.v1.evidence_digest"
PRE_AUDIT_SCHEMA = "cbe.v1.s14_pre_audit"
MAX_DIGEST_BYTES = 4200
MAX_ZETA_TERMS = 8
_SECRET_REL = Path("runtime") / "controller_secret.bin"
_CITE_RE = re.compile(r"\\cite[a-zA-Z*]*\s*(?:\[[^\]]*\]\s*)*\{([^}]+)\}")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?")
_TEX_COMMENT_RE = re.compile(r"(?<!\\)%.*")
_LISTWISE_POS_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")
_DUEL_POINTS: dict[str, int] = {
    "loss": 0,
    "lose": 0,
    "undetermined": 1,
    "tie": 1,
    "draw": 1,
    "win": 2,
}
_LORO_SLABS = 5
_FLIGHT_RUNNER = (
    "import json, bundle_module\n"
    "with open('_flight_in.json', 'r', encoding='utf-8') as _fh:\n"
    "    _req = json.load(_fh)\n"
    "_out = bundle_module.generate_split('explore', _req['seed'], _req['regime'])\n"
    "with open(_CBE_RESULT_PATH, 'w', encoding='utf-8') as _out_fh:\n"
    "    json.dump({'n_x': len(_out.get('X', ())), 'n_y': len(_out.get('y', ()))}, _out_fh)\n"
)


@dataclass(frozen=True)
class PaperBundleSpec:
    """Inputs for unified S5-S8 explore, MDL, coverage, and optional falsifier pass."""

    cluster_dir: Path
    run_dir: Path
    bundle_source: str
    regime_spec: Mapping[str, Any]
    pre_method: bool = True
    filename: str = "experiment_bundle.py"
    explore_seed: int = 101
    loss_kind: str = "mse"
    round_r: int = 0
    max_forks: int = 2
    alpha_total: float = 0.05
    executor: LocalSandboxExecutor | OCIExecutor | SSHExecutor | None = None
    contract_delta: float = 0.0
    dim_names: tuple[str, ...] = ()
    falsifier_mode: str = "off"
    critic_evaluator: BaseOfflineEvaluator | None = None


@dataclass(frozen=True)
class PaperConfirmSpec:
    """Inputs for zero-token S9 blind Y_new confirmation and envelope freeze."""

    cluster_dir: Path
    run_dir: Path
    claim_id: str
    round_r: int
    shifted_regime: Mapping[str, Any]
    inequality_direction: str = "lower_is_better"
    null_margin_tau0: float = 0.0
    max_forks: int = 2
    alpha_total: float = 0.05
    shift_bounds: tuple[float, float] = (0.10, 0.95)
    pre_method: bool = True
    filename: str = "experiment_bundle.py"
    loss_kind: str = "mse"
    executor: LocalSandboxExecutor | OCIExecutor | SSHExecutor | None = None
    controller_secret: bytes = b""


@dataclass(frozen=True)
class PaperWaveOutcome:
    """Normalized outcome returned by explore and confirm paper wave runners."""

    passed: bool
    gate_b_state: str
    mdl_passed: bool
    artifact_sha256: str
    memory_intents: tuple[MemoryIntent, ...]
    evidence_digest_path: Path | None = None
    early_accept: bool = True
    reason_codes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Gate45CacheRequest:
    """Cache lookup and optional claim-expansion ratchet context for Gate 4.5."""

    run_dir: Path
    cluster_dir: Path
    cluster_id: str
    anchor_sha256: str
    primary_metric_sha256: str = ""
    round_r: int = 0
    forks_remaining: int = 0
    new_claims: tuple[VerifiedClaimReceipt, ...] = ()
    parent_c1_effect: float | None = None
    regime_b_score: float | None = None
    mid_cleared_best: bool = False


@dataclass(frozen=True)
class S14PreAuditRequest:
    """Inputs for zero-token citation and receipt-float verification of S14 TeX."""

    tex_text: str
    verified_bib_keys: frozenset[str]
    receipt_numbers: Mapping[str, float]
    tolerance: float = 1e-3


@dataclass(frozen=True)
class PreAuditResult:
    """Outcome of deterministic S14 citation and table-float pre-audit."""

    passed: bool
    missing_citations: tuple[str, ...]
    float_mismatches: tuple[str, ...]
    reason_codes: tuple[str, ...]
    schema_version: str = PRE_AUDIT_SCHEMA


@dataclass(frozen=True)
class MethodWaveSpec:
    """Inputs for S13 post-S9.5 method_bundle explore and blind confirm wave."""

    cluster_dir: Path
    run_dir: Path
    method_source: str
    regime_spec: Mapping[str, Any]
    shifted_regime: Mapping[str, Any]
    claim_id: str = "C1"
    claim_ids: tuple[str, ...] = ()
    alpha_total: float = 0.05
    max_forks: int = 2
    round_r: int = 0
    inequality_direction: str = "lower_is_better"
    null_margin_tau0: float = 0.0
    loss_kind: str = "mse"
    shift_bounds: tuple[float, float] = (0.10, 0.95)
    controller_secret: bytes = b""
    executor: LocalSandboxExecutor | OCIExecutor | SSHExecutor | None = None


def _fsync_append_jsonl(path: Path, entry: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(entry), sort_keys=True, ensure_ascii=False) + "\n"
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _sealed_run_flag(run_dir: Path) -> bool:
    if (run_dir / "runtime" / "benchmark_sealed.flag").exists():
        return True
    events_path = run_dir / "events.jsonl"
    if not events_path.is_file():
        return False
    return is_benchmark_sealed(run_dir, None)  # type: ignore[arg-type]


def quarantine_pre_method_leak(
    run_dir: Path, payload: Mapping[str, Any], *, benchmark_sealed: bool = False
) -> str:
    """Hash quarantined payload; skip vault disk write under benchmark_sealed."""
    record = {
        "schema_version": QUARANTINE_SCHEMA,
        "kind": "quarantined_pre_method_bundle",
        "payload": dict(payload),
    }
    vault_sha = canonical_json_sha256(record)
    if not (benchmark_sealed or _sealed_run_flag(run_dir)):
        _fsync_append_jsonl(run_dir / DEFERRED_VAULT_REL, {**record, "vault_sha256": vault_sha})
    return vault_sha


def validate_or_quarantine_bundle(
    run_dir: Path,
    source: str,
    *,
    pre_method: bool = True,
    filename: str = "experiment_bundle.py",
) -> BundleValidationResult:
    """Validate bundle source and quarantine pre-method operator leaks without plaintext."""
    res = validate_bundle_source(source, pre_method=pre_method, filename=filename)
    if res.quarantined:
        payload = res.quarantine_payload or {"bundle_sha256": res.bundle_sha256}
        vault_sha = quarantine_pre_method_leak(run_dir, payload)
        raise IsolationViolationError(f"Quarantined pre-method leak (vault_sha256={vault_sha[:16]}).")
    return res


def load_or_create_controller_secret(run_dir: Path, override: bytes = b"") -> bytes:
    """Return explicit secret bytes or persist a per-run CSPRNG secret for S9 seeds."""
    if override:
        return override
    secret_path = run_dir / _SECRET_REL
    if secret_path.is_file():
        return secret_path.read_bytes()
    secret_path.parent.mkdir(parents=True, exist_ok=True)
    secret = secrets.token_bytes(32)
    fd = os.open(str(secret_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(secret)
        handle.flush()
        os.fsync(handle.fileno())
    return secret


def compact_zeta_hints(candidate: Mapping[str, Any]) -> dict[str, Any]:
    """Return bounded positive/negative zeta hints (<400 tokens) for S3 prompt."""
    pos_raw = list(candidate.get("positive_zeta_terms") or ())[:MAX_ZETA_TERMS]
    neg_raw = list(candidate.get("negative_zeta_traps") or ())[:MAX_ZETA_TERMS]
    pos = [[str(item[0])[:48], round(float(item[1]), 4)] for item in pos_raw if len(item) >= 2]
    neg = [[str(item[0])[:48], round(float(item[1]), 4)] for item in neg_raw if len(item) >= 2]
    return {"positive_zeta_terms": pos, "negative_zeta_traps": neg}


def _retrieve_peers_for_tiers(query: ExtractQuery, tiers: frozenset[str], venue: str, year: int) -> list[dict[str, Any]]:
    _, matches = search_preset_peers(
        query.topic_text, query.venue, ref_year=query.cutoff_year, top_k=120,
        candidate_title=query.candidate_title, balanced_tiers=False, allowed_tiers=tiers,
    )
    return [{**dict(row), "venue": venue, "year": year} for row in matches]


def _zeta_candidates(pos_terms: Sequence[tuple[str, float]], twins: Sequence[Any], venue: str) -> list[dict[str, Any]]:
    peak = max((score for _, score in pos_terms), default=1.0) or 1.0
    items: list[dict[str, Any]] = []
    for idx, (term, score) in enumerate(pos_terms):
        title = str(twins[idx % len(twins)].featured_paper.get("title") or "") if twins else venue
        items.append(
            {
                "candidate_id": f"zeta-{idx + 1}",
                "title": f"Contrastive factor: {term}",
                "summary": f"Test whether {term} explains Featured separation near {title}.",
                "assumption": term,
                "regime": venue,
                "origin": "contrastive_zeta_twin",
                "evidence_status": "planned",
                "relevance_score": round(float(score / peak), 6),
            }
        )
    return items


def _read_erl_rows(run_dir: Path) -> list[dict[str, Any]]:
    erl_path = EpistemicMemory(run_dir).erl_path
    if not erl_path.is_file():
        return []
    return [json.loads(line) for line in erl_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _compose_paper_text(paper: Mapping[str, Any]) -> str:
    keywords = paper.get("keywords") or ""
    if isinstance(keywords, list):
        keywords = " ".join(str(part) for part in keywords)
    parts = (paper.get("title") or "", paper.get("abstract") or "", keywords, paper.get("area") or "")
    return " ".join(str(part) for part in parts if part)


def _run_sealed_extract(query: ExtractQuery, run_dir: Path) -> ContrastiveExtractResult:
    cfg = ExtractInnovationConfig()
    preset = resolve_preset_without_future_leak(query.venue, query.cutoff_year)
    venue, year = str(preset["venue"]), int(preset["year"])
    featured = _retrieve_peers_for_tiers(query, FEATURED_TIERS, venue, year)
    regular = _retrieve_peers_for_tiers(query, REGULAR_TIERS, venue, year)
    twins = tuple(pair_topical_twins(featured, regular, cfg))
    f_texts = [_compose_paper_text(t.featured_paper) for t in twins] or [_compose_paper_text(p) for p in featured]
    r_texts = [_compose_paper_text(t.regular_peer) for t in twins] or [_compose_paper_text(p) for p in regular]
    pos_zeta, neg_zeta = compute_dirichlet_log_odds(f_texts, r_texts, cfg)
    promoted = tuple(promote_ecl_confounders_to_q1(run_dir))
    pool = [*promoted, *_zeta_candidates(pos_zeta, twins, venue)]
    selected = tuple(select_diverse_extract_candidates(pool, _read_erl_rows(run_dir), cfg))
    return ContrastiveExtractResult(twins, pos_zeta, neg_zeta, promoted, selected, 0)


def run_paper_s1_extract(
    query: ExtractQuery,
    run_dir: Path,
    *,
    benchmark_sealed: bool = False,
) -> dict[str, Any]:
    """Run zero-LLM contrastive S1 extract without touching vault under benchmark_sealed."""
    result = _run_sealed_extract(query, run_dir) if benchmark_sealed else run_innovative_extract(query, run_dir)
    zeta = compact_zeta_hints(
        {
            "positive_zeta_terms": result.positive_zeta_terms,
            "negative_zeta_traps": result.negative_zeta_traps,
        }
    )
    candidates = [{**dict(cand), **zeta} for cand in result.selected_candidates]
    return {"candidates": candidates, **zeta, "vault_operator_count": result.vault_operator_count}


def _compact_digest_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    doc = {"schema_version": EVIDENCE_DIGEST_SCHEMA, **dict(payload)}
    encoded = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if len(encoded.encode("utf-8")) <= MAX_DIGEST_BYTES:
        return doc
    trimmed = {key: val for key, val in doc.items() if key != "notes"}
    return {**trimmed, "truncated": True}


def build_and_save_evidence_digest(target_path: Path, payload: Mapping[str, Any]) -> Path:
    """Persist a bounded (<1.2k token) machine-readable EvidenceDigest JSON file."""
    compact = _compact_digest_payload(payload)
    atomic_write_json(target_path, compact)
    return target_path


def run_bundle_flight_check(
    probe_dir: Path,
    bundle_source: str,
    probe_spec: Mapping[str, Any],
    executor: LocalSandboxExecutor | OCIExecutor | SSHExecutor | None = None,
) -> dict[str, Any]:
    """Verify unified bundle generate_split runs cleanly under python3 -I."""
    work_dir = probe_dir / "s6_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "bundle_module.py").write_text(bundle_source, encoding="utf-8")
    seed = int(probe_spec.get("seed", 101))
    regime = dict(probe_spec.get("regime_spec") or {})
    atomic_write_json(work_dir / "_flight_in.json", {"seed": seed, "regime": regime})
    out = run_isolated_python_harness(work_dir, "bundle-s6-flight", _FLIGHT_RUNNER, executor=executor)
    n_x, n_y = int(out.get("n_x", 0)), int(out.get("n_y", 0))
    passed = n_x >= _LORO_SLABS and n_x == n_y
    reason = "ok" if passed else f"invalid_split_sizes:n_x={n_x},n_y={n_y}"
    return {"passed": passed, "reason": reason, "artifact_sha256": str(out["artifact_sha256"]), "artifact_path": str(out["artifact_path"])}


def _compute_explore_significance(spec: PaperBundleSpec, explore_res: BundleExploreResult) -> tuple[SignificanceResult, float]:
    alpha_r = round_alpha_budget(spec.alpha_total, spec.round_r, spec.max_forks)
    slabs = build_loro_splits(explore_res.x_explore, n_slabs=_LORO_SLABS)
    sig_req = SignificanceRequest(
        incumbent_losses=np.asarray(explore_res.m1_losses, dtype=np.float64),
        candidate_losses=np.asarray(explore_res.m2_losses, dtype=np.float64),
        min_effect=float(spec.contract_delta),
        alpha_total=alpha_r * 2.0,
        attempt_k=1,
        max_attempts=1,
        slab_ids=slabs,
        delta_eff_params=float(explore_res.delta_eff_params),
        loss_kind=spec.loss_kind,
        seed=spec.explore_seed,
    )
    return evaluate_significance(sig_req), alpha_r


def _compute_explore_coverage(spec: PaperBundleSpec, explore_res: BundleExploreResult) -> bool:
    if explore_res.x_explore.ndim != 2 or explore_res.x_explore.size == 0:
        return False
    n_dims = explore_res.x_explore.shape[1]
    dims = spec.dim_names if len(spec.dim_names) == n_dims else tuple(f"x{idx}" for idx in range(n_dims))
    return compute_coverage(CoverageRequest(query_matrix=explore_res.x_explore, dim_names=dims)).passed


def _adjudicate_explore_ticket(
    raw: Mapping[str, Any], explore_res: BundleExploreResult, sig_res: SignificanceResult
) -> TicketAdjudication:
    ticket = validate_falsifier_ticket(raw)
    if not ticket.valid:
        return adjudicate_ticket(ticket, baseline_outcomes=TicketOutcomeSet(()), candidate_outcomes=TicketOutcomeSet(()))
    inv = ticket.invariant_kind or ""
    failed_mdl = inv == "mdl_floor" and not explore_res.mdl_m2_vs_m1.passed
    failed_bound = inv == "boundary_non_blowup" and "BOUNDARY_SLAB_BLOWUP" in sig_res.reason_codes
    failed = failed_mdl or failed_bound
    base_out = TicketOutcomeSet((True, True))
    cand_out = TicketOutcomeSet((not failed, not failed), (inv.upper(),) if failed else ())
    return adjudicate_ticket(ticket, baseline_outcomes=base_out, candidate_outcomes=cand_out)


def _score_falsifier_response(
    parsed: Any, explore_res: BundleExploreResult, sig_res: SignificanceResult
) -> tuple[bool, tuple[str, ...]]:
    raw_tickets = parsed.get("tickets") if isinstance(parsed, Mapping) else None
    if not isinstance(raw_tickets, list):
        return True, ()
    adjs = [_adjudicate_explore_ticket(t, explore_res, sig_res) for t in raw_tickets if isinstance(t, Mapping)]
    surviving, early_accept = filter_verified_tickets(adjs)
    return early_accept, tuple(adj.ticket_id for adj in surviving)


def _run_prose_blind_falsifier(
    spec: PaperBundleSpec, explore_res: BundleExploreResult, sig_res: SignificanceResult
) -> tuple[bool, tuple[str, ...]]:
    if spec.falsifier_mode == "off" or spec.critic_evaluator is None:
        return True, ()
    summary = {
        "n_samples": explore_res.n_samples, "mdl_m2_vs_m1_passed": explore_res.mdl_m2_vs_m1.passed,
        "mean_improvement": sig_res.mean_improvement, "p_value": sig_res.p_value,
        "reason_codes": list(sig_res.reason_codes),
    }
    resp = spec.critic_evaluator.complete_json(
        "Return JSON {'tickets': [...]} using only numeric metrics; omit expected outputs and shell keys.",
        json.dumps(summary, sort_keys=True), temperature=0.0, max_tokens=1024,
    )
    return _score_falsifier_response(resp.parsed, explore_res, sig_res)


def _serialize_mdl_check(check: MdlCheckResult) -> dict[str, Any]:
    return {
        "passed": check.passed, "delta_nll": check.delta_nll,
        "bic_floor": check.bic_floor, "mdl_delta_bits": check.mdl_delta_bits,
        "delta_eff_params": check.delta_eff_params, "n_eval": check.n_eval,
    }


def _mdl_payload(explore_res: BundleExploreResult, artifact_path: Path) -> dict[str, Any]:
    gain_bps = round(explore_res.mdl_m2_vs_m1.delta_nll / max(explore_res.n_samples, 1) / math.log(2.0), 6)
    return {
        "passed": bool(explore_res.mdl_m2_vs_m1.passed), "mdl_gain_bps": gain_bps,
        "m2_vs_m1_passed": bool(explore_res.mdl_m2_vs_m1.passed),
        "m1_vs_m0_passed": bool(explore_res.mdl_m1_vs_m0.passed),
        "delta_eff_params": float(explore_res.delta_eff_params),
        "mdl_m2_vs_m1": _serialize_mdl_check(explore_res.mdl_m2_vs_m1),
        "mdl_m1_vs_m0": _serialize_mdl_check(explore_res.mdl_m1_vs_m0),
        "mdl_sample_ids": list(explore_res.explore_row_uids), "scores": [],
        "split_digest": explore_res.artifact_sha256,
        "artifact_sha256": explore_res.artifact_sha256, "artifact_path": str(artifact_path),
    }


def _observation_payload(
    explore_res: BundleExploreResult, gate_b: str, flags: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "gate_b_state": gate_b,
        "sub_delta_positive": bool(gate_b != GateB.PERSISTENT.value and flags["mean_improvement"] > 0.0),
        "measured_effect": float(flags["mean_improvement"]),
        "replication_effect": float(flags["mean_improvement"]),
        "replication_passed": bool(flags["sig_passed"]),
        "replication_independent": True,
        "observe_sample_ids": list(explore_res.explore_row_uids),
        "h0_class": str(flags.get("h0_class") or ""),
        "coverage_passed": bool(flags["coverage_passed"]),
        "early_accept": bool(flags["early_accept"]),
        "alpha_r": float(flags["alpha_r"]),
        "p_value": float(flags["p_value"]),
        "artifact_sha256": explore_res.artifact_sha256,
        "artifact_path": str(flags["artifact_path"]),
    }


def _build_explore_ot2_intent(
    spec: PaperBundleSpec, artifact_sha: str, outcome_kind: str, default_class: str
) -> MemoryIntent:
    regime_sig = canonical_json_sha256(dict(spec.regime_spec))[:16]
    assumption_sig = str(spec.regime_spec.get("assumption_sig") or spec.cluster_dir.name)
    h0_class = str(spec.regime_spec.get("h0_class") or default_class)
    raw_zp = spec.regime_spec.get("confounder_z_pvalue")
    z_p = float(raw_zp) if isinstance(raw_zp, (int, float)) and not isinstance(raw_zp, bool) else None
    return route_ot2_negative_outcome(Ot2OutcomeInput(spec.cluster_dir.name, outcome_kind, h0_class, assumption_sig, regime_sig, artifact_sha, z_p))


def _classify_explore_outcome(
    spec: PaperBundleSpec, explore_res: BundleExploreResult, sig_res: SignificanceResult, early_accept: bool
) -> tuple[str, tuple[MemoryIntent, ...]]:
    if explore_res.mdl_m2_vs_m1.passed and sig_res.passed and early_accept:
        return GateB.PERSISTENT.value, ()
    if spec.regime_spec.get("confounder_resolved"):
        intent = _build_explore_ot2_intent(spec, explore_res.artifact_sha256, "RESOLVED_BY_CONFOUNDER", "confounder")
        return str(intent.payload.get("gate_b_state", GateB.DISCONFIRMED.value)), (intent,)
    if sig_res.mean_improvement <= 0.0 or (not sig_res.passed and not explore_res.mdl_m2_vs_m1.passed):
        return GateB.DISCONFIRMED.value, (_build_explore_ot2_intent(spec, explore_res.artifact_sha256, "DISCONFIRMED_ON_Y_NEW", "disconfirmed"),)
    return GateB.AMBIGUOUS.value, ()


def _explore_bundle_doc(spec: PaperBundleSpec, explore_res: BundleExploreResult, bundle_sha: str) -> dict[str, Any]:
    return {
        "bundle_sha256": bundle_sha, "filename": spec.filename, "loss_kind": spec.loss_kind,
        "regime_spec": dict(spec.regime_spec), "n_samples": explore_res.n_samples,
        "m0_losses": list(explore_res.m0_losses), "m1_losses": list(explore_res.m1_losses),
        "m2_losses": list(explore_res.m2_losses), "x_explore": explore_res.x_explore.tolist(),
        "explore_row_uids": list(explore_res.explore_row_uids), "fitted_state": explore_res.fitted_state,
        "delta_eff_params": explore_res.delta_eff_params,
        "coverage_matrix": [list(row) for row in explore_res.coverage_matrix],
        "artifact_sha256": explore_res.artifact_sha256,
    }


def _persist_explore_artifacts(
    spec: PaperBundleSpec, explore_res: BundleExploreResult, bundle_sha: str, flags: Mapping[str, Any]
) -> Path:
    probe_dir = spec.cluster_dir / "probe"
    bundle_path = probe_dir / "bundle_explore_result.json"
    mdl_doc = _mdl_payload(explore_res, bundle_path)
    bundle_doc = {**_explore_bundle_doc(spec, explore_res, bundle_sha), "mdl_m2_vs_m1": mdl_doc["mdl_m2_vs_m1"], "mdl_m1_vs_m0": mdl_doc["mdl_m1_vs_m0"]}
    atomic_write_json(bundle_path, bundle_doc)
    atomic_write_json(probe_dir / "mdl_result.json", mdl_doc)
    atomic_write_json(probe_dir / "observation_result.json", _observation_payload(explore_res, str(flags["gate_b"]), {**flags, "artifact_path": bundle_path}))
    summary = {"stage": "S5-S8", "gate_b_state": flags["gate_b"], "mdl_passed": explore_res.mdl_m2_vs_m1.passed, "mdl_gain_bps": mdl_doc["mdl_gain_bps"], "mean_improvement": flags["mean_improvement"], "p_value": flags["p_value"], "alpha_r": flags["alpha_r"], "early_accept": flags["early_accept"], "artifact_sha256": explore_res.artifact_sha256}
    return build_and_save_evidence_digest(probe_dir / "evidence_digest.json", summary)


def run_paper_explore_and_falsify(spec: PaperBundleSpec) -> PaperWaveOutcome:
    """Validate bundle, run 5-slab LORO + 0-token MDL + optional falsifier, and persist artifacts."""
    validation = validate_or_quarantine_bundle(spec.run_dir, spec.bundle_source, pre_method=spec.pre_method, filename=spec.filename)
    probe_dir = spec.cluster_dir / "probe"
    explore_req = BundleExploreRequest(probe_dir / "bundle_work", spec.bundle_source, probe_dir / "confirm_registry.json", spec.regime_spec, spec.explore_seed, spec.pre_method, spec.loss_kind, spec.executor, spec.filename)
    explore_res = run_bundle_explore(explore_req)
    sig_res, alpha_r = _compute_explore_significance(spec, explore_res)
    cov_ok = _compute_explore_coverage(spec, explore_res)
    early_accept, ticket_ids = _run_prose_blind_falsifier(spec, explore_res, sig_res)
    gate_b, intents = _classify_explore_outcome(spec, explore_res, sig_res, early_accept)
    flags = {"gate_b": gate_b, "mean_improvement": sig_res.mean_improvement, "p_value": sig_res.p_value, "alpha_r": alpha_r, "sig_passed": sig_res.passed, "coverage_passed": cov_ok, "early_accept": early_accept}
    digest_path = _persist_explore_artifacts(spec, explore_res, validation.bundle_sha256, flags)
    reasons = (*sig_res.reason_codes, *(f"TICKET:{tid}" for tid in ticket_ids))
    return PaperWaveOutcome(gate_b == GateB.PERSISTENT.value, gate_b, explore_res.mdl_m2_vs_m1.passed, explore_res.artifact_sha256, intents, digest_path, early_accept, reasons)


def _deserialize_mdl(raw: Mapping[str, Any]) -> MdlCheckResult:
    return MdlCheckResult(
        passed=bool(raw["passed"]), delta_nll=float(raw["delta_nll"]),
        bic_floor=float(raw["bic_floor"]), mdl_delta_bits=float(raw["mdl_delta_bits"]),
        delta_eff_params=float(raw["delta_eff_params"]), n_eval=int(raw["n_eval"]),
    )


def _load_explore_state(path: Path) -> BundleExploreResult:
    doc = json.loads(path.read_text(encoding="utf-8"))
    return BundleExploreResult(
        ok=True, n_samples=int(doc["n_samples"]),
        m0_losses=tuple(float(v) for v in doc["m0_losses"]), m1_losses=tuple(float(v) for v in doc["m1_losses"]),
        m2_losses=tuple(float(v) for v in doc["m2_losses"]), x_explore=np.asarray(doc["x_explore"], dtype=np.float64),
        explore_row_uids=tuple(str(v) for v in doc["explore_row_uids"]), fitted_state=dict(doc["fitted_state"]),
        mdl_m2_vs_m1=_deserialize_mdl(doc["mdl_m2_vs_m1"]), mdl_m1_vs_m0=_deserialize_mdl(doc["mdl_m1_vs_m0"]),
        delta_eff_params=float(doc["delta_eff_params"]), coverage_matrix=tuple(tuple(float(c) for c in row) for row in doc["coverage_matrix"]),
        artifact_sha256=str(doc["artifact_sha256"]), error=None,
    )


def _record_confirm_envelope(spec: PaperConfirmSpec, confirm_res: BundleConfirmResult, metric_sha: str) -> None:
    env_path = spec.cluster_dir / "verified_envelope.json"
    receipt = VerifiedClaimReceipt(spec.claim_id, confirm_res.directional_effect, confirm_res.p_value, confirm_res.artifact_sha256, spec.round_r)
    if not env_path.is_file():
        save_verified_envelope(env_path, build_verified_envelope(spec.cluster_dir.name, metric_sha, (receipt,), 0.0))


def _confirm_failure_intent(spec: PaperConfirmSpec, confirm_res: BundleConfirmResult) -> tuple[MemoryIntent, ...]:
    regime_sig = canonical_json_sha256(dict(spec.shifted_regime))[:16]
    return (route_ot2_negative_outcome(Ot2OutcomeInput(spec.cluster_dir.name, "DISCONFIRMED_ON_Y_NEW", "disconfirmed_y_new", spec.claim_id, regime_sig, confirm_res.artifact_sha256)),)


def _build_confirm_request(spec: PaperConfirmSpec, source: str, explore_res: BundleExploreResult, metric_sha: str) -> BundleConfirmRequest:
    probe_dir = spec.cluster_dir / "probe"
    alpha_r = round_alpha_budget(spec.alpha_total, spec.round_r, spec.max_forks)
    claim_spec = ConfirmClaimSpec(spec.claim_id, spec.round_r, metric_sha, spec.inequality_direction, spec.null_margin_tau0, spec.shifted_regime, probe_dir / "commitments", alpha_r, spec.shift_bounds)
    secret = load_or_create_controller_secret(spec.run_dir, spec.controller_secret)
    return BundleConfirmRequest(probe_dir / f"confirm_work_r{spec.round_r}", source, explore_res.fitted_state, explore_res, claim_spec, probe_dir / "confirm_registry.json", secret, spec.executor, spec.pre_method, spec.filename, spec.loss_kind)


def run_paper_confirm_y_new(spec: PaperConfirmSpec) -> PaperWaveOutcome:
    """Run zero-token blind Y_new confirmation using CumulativeConfirmRegistry and Holm step-down."""
    probe_dir = spec.cluster_dir / "probe"
    source = (probe_dir / spec.filename).read_text(encoding="utf-8")
    validate_or_quarantine_bundle(spec.run_dir, source, pre_method=spec.pre_method, filename=spec.filename)
    explore_res = _load_explore_state(probe_dir / "bundle_explore_result.json")
    metric_sha = canonical_json_sha256({"loss_kind": spec.loss_kind, "direction": spec.inequality_direction})
    confirm_res = run_bundle_confirm_y_new(_build_confirm_request(spec, source, explore_res, metric_sha))
    holm = evaluate_holm_claims((ClaimTestInput(spec.claim_id, "positive", confirm_res.directional_effect, confirm_res.p_value, spec.null_margin_tau0),), spec.round_r, spec.alpha_total, spec.max_forks)
    passed = bool(confirm_res.passed and spec.claim_id in holm.accepted_claim_ids)
    ynew_doc = {"passed": passed, "track_a_subset_ok": passed, "claim_id": spec.claim_id, "round_r": spec.round_r, "directional_effect": confirm_res.directional_effect, "p_value": confirm_res.p_value, "alpha_r": confirm_res.alpha_r, "ks_shift": confirm_res.ks_shift, "n_confirm": confirm_res.n_confirm, "commit_sha256": confirm_res.commitment_sha256, "artifact_sha256": confirm_res.artifact_sha256, "primary_metric_sha256": metric_sha, "holm_accepted": list(holm.accepted_claim_ids), "reason_codes": list(confirm_res.reason_codes)}
    atomic_write_json(probe_dir / "y_new_result.json", ynew_doc)
    intents = () if passed else _confirm_failure_intent(spec, confirm_res)
    if passed:
        _record_confirm_envelope(spec, confirm_res, metric_sha)
    digest_path = build_and_save_evidence_digest(probe_dir / "evidence_digest.json", {"stage": "S9", "claim_id": spec.claim_id, "round_r": spec.round_r, "passed": passed, "directional_effect": confirm_res.directional_effect, "p_value": confirm_res.p_value, "ks_shift": confirm_res.ks_shift, "artifact_sha256": confirm_res.artifact_sha256})
    return PaperWaveOutcome(passed, GateB.PERSISTENT.value if passed else GateB.DISCONFIRMED.value, explore_res.mdl_m2_vs_m1.passed, confirm_res.artifact_sha256, intents, digest_path, True, confirm_res.reason_codes)


def _has_fatal_or_blocked_gate45(vetted: Mapping[str, Any]) -> bool:
    if vetted.get("cbe_blocked_reasons"):
        return True
    failed = {str(cond) for cond in (vetted.get("failed_conditions") or ())}
    return bool(failed & _FATAL_GATE45_CONDITIONS)


def _ordinal_rank_fraction(vetted: Mapping[str, Any]) -> float:
    realized = (vetted.get("value_bracket") or {}).get("realized") or {}
    duels = realized.get("anchor_duels") or {}
    duel_pts = sum(
        _DUEL_POINTS.get(str(duels.get(tier) or "").lower(), 0)
        for tier in ("low", "mid", "high")
    ) if isinstance(duels, Mapping) else 0
    match = _LISTWISE_POS_RE.match(str(realized.get("listwise_pos") or ""))
    if not match:
        return float(duel_pts) / 12.0
    pos, total = int(match.group(1)), int(match.group(2))
    if total < 1 or not (1 <= pos <= total):
        return float(duel_pts) / 12.0
    base = float(total - pos) / float(total)
    # Max duel_pts is 6 => tie < 0.5 / total, keeping fraction strictly < 1.0 even at pos=1.
    tie = float(duel_pts) / (12.0 * float(total))
    return min(base + tie, math.nextafter(1.0, 0.0))


def _extract_gate45_score(vetted: Mapping[str, Any]) -> float:
    for key in ("gate45_score", "decision_score", "score"):
        raw = vetted.get(key)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
            return float(raw)
    if _has_fatal_or_blocked_gate45(vetted):
        return 0.0
    failed = [str(cond) for cond in (vetted.get("failed_conditions") or ())]
    if vetted.get("routing_decision") == "pass_to_full_scale" and not failed:
        duels = ((vetted.get("value_bracket") or {}).get("realized") or {}).get("anchor_duels") or {}
        if (
            isinstance(duels, Mapping)
            and "high" in duels
            and duels.get("high") is not None
            and str(duels["high"]).strip()
            and str(duels["high"]).strip().lower() != "win"
        ):
            return min(0.5 + 0.5 * _ordinal_rank_fraction(vetted), math.nextafter(1.0, 0.0))
        return 1.0
    if failed == ["realized_did_not_clear_mid"]:
        return 0.5 * _ordinal_rank_fraction(vetted)
    return 0.0


def _build_cached_gate45_outcome(cached: Mapping[str, Any]) -> StageOutcome:
    ev = native_gate45_to_event(cached)
    payload: dict[str, Any] = {**dict(ev.payload), "regime_a_cache_hit": True}
    if cached.get("cbe_blocked_reasons"):
        payload["cbe_blocked_reasons"] = tuple(str(x) for x in cached["cbe_blocked_reasons"])
    return StageOutcome(ev.kind, payload)


def _attach_blocked_reasons(outcome: StageOutcome, vetted: Mapping[str, Any]) -> StageOutcome:
    reasons = vetted.get("cbe_blocked_reasons")
    if not reasons or outcome.payload.get("cbe_blocked_reasons"):
        return outcome
    payload = {**outcome.payload, "cbe_blocked_reasons": tuple(str(x) for x in reasons)}
    return StageOutcome(outcome.event_kind, payload, usage=outcome.usage, memory_intents=outcome.memory_intents, artifacts=outcome.artifacts)


def _apply_envelope_ratchet(req: Gate45CacheRequest, score: float) -> RatchetDecision | None:
    env_path = req.cluster_dir / "verified_envelope.json"
    if not env_path.is_file():
        return None
    parent = load_verified_envelope(env_path)
    if req.round_r == 0 and not req.new_claims:
        updated = build_verified_envelope(parent.cluster_id, parent.primary_metric_sha256, parent.claims, score)
        save_verified_envelope(env_path, updated)
        return RatchetDecision(True, updated, None, ())
    if req.round_r >= 1 and parent.round_r == req.round_r and req.new_claims:
        existing = {(c.claim_id, c.artifact_sha256, c.round_r) for c in parent.claims}
        if all((c.claim_id, c.artifact_sha256, c.round_r) in existing for c in req.new_claims) and score >= parent.gate45_score - 1e-9:
            return RatchetDecision(True, parent, None, ())
    c1_eff = parent.claims[0].effect if req.parent_c1_effect is None else req.parent_c1_effect
    metric_sha = req.primary_metric_sha256 or parent.primary_metric_sha256
    decision = ratchet_claim_envelope(parent, ExpansionProposal(req.round_r, metric_sha, c1_eff, req.new_claims, score, req.forks_remaining))
    if decision.accepted:
        save_verified_envelope(env_path, decision.active_envelope)
    return decision


def evaluate_gate45_with_cache(
    req: Gate45CacheRequest,
    invoke_fn: Callable[[], tuple[dict[str, Any], StageOutcome]],
) -> tuple[StageOutcome, RatchetDecision | None]:
    """Reuse cached Gate 4.5 Regime A record across expansion forks and ratchet envelope."""
    cache = RegimeACache.for_run_dir(req.run_dir)
    cached = cache.get(req.cluster_id, req.anchor_sha256)
    if cached is not None and (req.round_r == 0 or req.regime_b_score is not None):
        vetted, outcome = cached, _build_cached_gate45_outcome(cached)
    else:
        vetted, outcome = invoke_fn()
        cache.put(req.cluster_id, req.anchor_sha256, vetted)
    outcome = _attach_blocked_reasons(outcome, vetted)
    if req.round_r >= 1:
        env_path = req.cluster_dir / "verified_envelope.json"
        if _has_fatal_or_blocked_gate45(vetted):
            if not env_path.is_file():
                return outcome, None
            return outcome, RatchetDecision(False, load_verified_envelope(env_path), "S11A_DIAG_NOTE", ("DOMAIN1_FATAL_VETO",))
        if env_path.is_file():
            parent_env = load_verified_envelope(env_path)
            if (req.mid_cleared_best or parent_env.gate45_score >= 0.5) and (
                vetted.get("routing_decision") != "pass_to_full_scale"
                or bool(vetted.get("failed_conditions"))
            ):
                return outcome, RatchetDecision(
                    False, parent_env, "S11A_DIAG_NOTE", ("COMPOUNDING_REQUIRED_CLEAN_PASS",)
                )
    score = req.regime_b_score if req.regime_b_score is not None else _extract_gate45_score(vetted)
    decision = _apply_envelope_ratchet(req, score)
    return outcome, decision


def _shift_regime_for_claim(base_shifted: Mapping[str, Any], claim_idx: int) -> dict[str, Any]:
    if claim_idx == 0:
        return dict(base_shifted)
    base_shift = float(base_shifted.get("shift", 0.5))
    shifted_val = round(base_shift + 0.07 * claim_idx, 4)
    if shifted_val > 0.89:
        shifted_val = round(0.22 + 0.07 * (claim_idx % 8), 4)
    return {**dict(base_shifted), "shift": shifted_val, "claim_idx": claim_idx}


def _build_multi_claim_method_artifacts(
    spec: MethodWaveSpec,
    explore_res: BundleExploreResult,
    confirm_results: Sequence[BundleConfirmResult],
) -> dict[str, Any]:
    scale_dir = spec.cluster_dir / "scale"
    holm_inputs = tuple(
        ClaimTestInput(res.claim_id, "positive", res.directional_effect, res.p_value, spec.null_margin_tau0)
        for res in confirm_results
    )
    holm = evaluate_holm_claims(holm_inputs, round_r=0, alpha_total=spec.alpha_total, max_forks=0)
    accepted_set = set(holm.accepted_claim_ids)
    all_passed = all(
        res.passed and res.claim_id in accepted_set and "SIGN_REVERSAL" not in res.reason_codes
        for res in confirm_results
    )
    metrics_path = scale_dir / "metrics.json"
    metrics_claims = [
        {"id": res.claim_id, "statement": f"Method verification {res.claim_id} effect={res.directional_effect:.4f}.", "value": res.directional_effect, "p_value": res.p_value, "holm_accepted": res.claim_id in accepted_set}
        for res in confirm_results
    ]
    atomic_write_json(metrics_path, {"metrics": {"directional_effect": confirm_results[0].directional_effect, "p_value": confirm_results[0].p_value, "ks_shift": confirm_results[0].ks_shift, "mdl_passed": explore_res.mdl_m2_vs_m1.passed, "holm_accepted": list(holm.accepted_claim_ids)}, "claims": metrics_claims})
    metrics_sha = hashlib.sha256(metrics_path.read_bytes()).hexdigest()
    claims = [
        {"id": res.claim_id, "statement": f"Method verification {res.claim_id} effect={res.directional_effect:.4f}.", "source": "metrics", "expected_sha256": metrics_sha}
        for res in confirm_results
    ]
    receipt_numbers = {res.claim_id: float(res.directional_effect) for res in confirm_results}
    reasons = tuple(dict.fromkeys(code for res in confirm_results for code in res.reason_codes))
    art_doc = {"claims": claims, "artifacts": {"metrics": str(metrics_path)}, "metrics_sha256": metrics_sha, "receipt_numbers": receipt_numbers, "passed": bool(all_passed), "holm_accepted": list(holm.accepted_claim_ids), "reason_codes": list(reasons)}
    atomic_write_json(scale_dir / "scale_artifacts.json", art_doc)
    digest_path = build_and_save_evidence_digest(scale_dir / "evidence_digest.json", {"stage": "S13", "claim_ids": [res.claim_id for res in confirm_results], "passed": all_passed, "holm_accepted": list(holm.accepted_claim_ids), "mdl_passed": explore_res.mdl_m2_vs_m1.passed, "metrics_sha256": metrics_sha})
    return {**art_doc, "evidence_digest_path": str(digest_path), "metrics_path": str(metrics_path)}


def _build_method_artifacts(spec: MethodWaveSpec, explore_res: BundleExploreResult, confirm_res: BundleConfirmResult) -> dict[str, Any]:
    scale_dir = spec.cluster_dir / "scale"
    metrics_path = scale_dir / "metrics.json"
    atomic_write_json(metrics_path, {"metrics": {"directional_effect": confirm_res.directional_effect, "p_value": confirm_res.p_value, "ks_shift": confirm_res.ks_shift, "mdl_passed": explore_res.mdl_m2_vs_m1.passed}, "claims": [{"id": spec.claim_id, "statement": f"Method verification {spec.claim_id} effect={confirm_res.directional_effect:.4f}.", "value": confirm_res.directional_effect}]})
    metrics_sha = hashlib.sha256(metrics_path.read_bytes()).hexdigest()
    claims = [{"id": spec.claim_id, "statement": f"Method verification {spec.claim_id} effect={confirm_res.directional_effect:.4f}.", "source": "metrics", "expected_sha256": metrics_sha}]
    receipt_numbers = {spec.claim_id: float(confirm_res.directional_effect)}
    art_doc = {"claims": claims, "artifacts": {"metrics": str(metrics_path)}, "metrics_sha256": metrics_sha, "receipt_numbers": receipt_numbers, "passed": bool(confirm_res.passed)}
    atomic_write_json(scale_dir / "scale_artifacts.json", art_doc)
    digest_path = build_and_save_evidence_digest(scale_dir / "evidence_digest.json", {"stage": "S13", "claim_id": spec.claim_id, "passed": confirm_res.passed, "directional_effect": confirm_res.directional_effect, "p_value": confirm_res.p_value, "mdl_passed": explore_res.mdl_m2_vs_m1.passed, "metrics_sha256": metrics_sha, "commit_sha256": confirm_res.commitment_sha256})
    return {**art_doc, "evidence_digest_path": str(digest_path), "metrics_path": str(metrics_path)}


def _seed_scale_registry_from_probe(probe_reg_path: Path, scale_reg_path: Path) -> None:
    if scale_reg_path.is_file() or not probe_reg_path.is_file():
        return
    probe_doc = json.loads(probe_reg_path.read_text(encoding="utf-8"))
    atomic_write_json(scale_reg_path, dict(probe_doc))


def _next_scale_confirm_round(registry_path: Path) -> int:
    if not registry_path.is_file():
        return 0
    raw = json.loads(registry_path.read_text(encoding="utf-8"))
    confirm_map = raw.get("confirm_by_round") or {}
    return max((int(k) for k in confirm_map), default=-1) + 1


def run_paper_method_wave(spec: MethodWaveSpec) -> dict[str, Any]:
    """Run post-S9.5 method_bundle.py through explore, blind confirm, and compact digest."""
    validate_or_quarantine_bundle(spec.run_dir, spec.method_source, pre_method=False, filename="method_bundle.py")
    scale_dir = spec.cluster_dir / "scale"
    scale_dir.mkdir(parents=True, exist_ok=True)
    (scale_dir / "method_bundle.py").write_text(spec.method_source, encoding="utf-8")
    registry_path = scale_dir / "confirm_registry.json"
    _seed_scale_registry_from_probe(spec.cluster_dir / "probe" / "confirm_registry.json", registry_path)
    base_round = _next_scale_confirm_round(registry_path)
    explore_res = run_bundle_explore(BundleExploreRequest(scale_dir / "method_work", spec.method_source, registry_path, spec.regime_spec, 404, False, spec.loss_kind, spec.executor, "method_bundle.py"))
    metric_sha = canonical_json_sha256({"loss_kind": spec.loss_kind, "direction": spec.inequality_direction})
    secret = load_or_create_controller_secret(spec.run_dir, spec.controller_secret)
    target_claims = tuple(spec.claim_ids) if spec.claim_ids else (spec.claim_id,)
    if len(target_claims) == 1:
        confirm_round = max(spec.round_r, base_round)
        claim_spec = ConfirmClaimSpec(target_claims[0], confirm_round, metric_sha, spec.inequality_direction, spec.null_margin_tau0, spec.shifted_regime, scale_dir / "commitments", 0.025, spec.shift_bounds)
        confirm_res = run_bundle_confirm_y_new(BundleConfirmRequest(scale_dir / "method_confirm", spec.method_source, explore_res.fitted_state, explore_res, claim_spec, registry_path, secret, spec.executor, False, "method_bundle.py", spec.loss_kind))
        return _build_method_artifacts(spec, explore_res, confirm_res)
    confirm_results: list[BundleConfirmResult] = []
    for idx, cid in enumerate(target_claims):
        shifted = _shift_regime_for_claim(spec.shifted_regime, idx)
        claim_spec = ConfirmClaimSpec(cid, base_round + idx, metric_sha, spec.inequality_direction, spec.null_margin_tau0, shifted, scale_dir / "commitments", min(0.49, float(spec.alpha_total)), spec.shift_bounds)
        c_res = run_bundle_confirm_y_new(BundleConfirmRequest(scale_dir / f"method_confirm_{cid}", spec.method_source, explore_res.fitted_state, explore_res, claim_spec, registry_path, secret, spec.executor, False, "method_bundle.py", spec.loss_kind))
        confirm_results.append(c_res)
    return _build_multi_claim_method_artifacts(spec, explore_res, confirm_results)


def _extract_cite_keys(tex_text: str) -> list[str]:
    keys: list[str] = []
    for match in _CITE_RE.finditer(tex_text):
        keys.extend(part.strip() for part in match.group(1).split(",") if part.strip())
    return list(dict.fromkeys(keys))


def _extract_floats(text: str) -> list[float]:
    values: list[float] = []
    for raw in _NUMBER_RE.findall(text):
        parsed = float(raw)
        if math.isfinite(parsed):
            values.append(parsed)
    return values


def _claim_float_matches(tex_text: str, claim_id: str, expected: float, tol: float) -> bool:
    pat = re.compile(rf"\b{re.escape(claim_id)}\b")
    scoped: list[float] = []
    for raw_line in tex_text.splitlines():
        clean_line = _TEX_COMMENT_RE.sub("", raw_line)
        if pat.search(clean_line):
            scoped.extend(_extract_floats(clean_line))
    return any(abs(val - expected) <= tol for val in scoped)


def run_s14_deterministic_pre_audit(req: S14PreAuditRequest) -> PreAuditResult:
    """Verify TeX citations against bib keys and claim floats against receipts at 0 LLM tokens."""
    missing = tuple(key for key in _extract_cite_keys(req.tex_text) if key not in req.verified_bib_keys)
    mismatches = tuple(
        claim_id
        for claim_id, expected in sorted(req.receipt_numbers.items())
        if not _claim_float_matches(req.tex_text, str(claim_id), float(expected), req.tolerance)
    )
    reasons = (*(f"UNVERIFIED_CITATION:{key}" for key in missing), *(f"TABLE_FLOAT_MISMATCH:{cid}" for cid in mismatches))
    return PreAuditResult(not reasons, missing, mismatches, reasons)
