"""Domain 2 v4_1 Evidence-Gap Router with strict 3-enum separation and ticket firewall."""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from p_accept.dossier import TechnicalDossier, extract_dossier
from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore
from p_accept.evaluators.subagent import SubagentTasksPending
from p_accept.proposal_gate import canonical_json_sha256
from p_accept.rubric import (
    load_v41_prompt_text,
    v41_prompt_digest,
    validate_v41_defender_charge_coverage,
    validate_v41_defender_payload,
    validate_v41_prosecutor_payload,
)

from cbe.contracts import (
    ClaimScope,
    ContractError,
    ExperimentTicket,
    RenderTicket,
    WriterTicket,
    compare_claim_scopes,
    validate_ticket_kinds,
)
from cbe.enums import EvidenceGapImpact, EvidenceGapStatus, TicketKind, VerificationStatus

_CLAIMS_CONTEXT_CAP = 8
_SAFE_CLAIM_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,24}$")
_SAFE_TEMPLATE_CRITERIA: dict[TicketKind, str] = {
    TicketKind.CLARITY_ONLY: "Clarify wording and specification for {claim_id}.",
    TicketKind.SCOPE_NARROWING_ALLOWED: "Narrow wording strictly to sealed scope for {claim_id}.",
    TicketKind.PROOF_OR_LOGIC_FIX: "Resolve technical consistency issue in {claim_id}.",
    TicketKind.VISIBILITY_RECOVERY: "Expose missing section or table for {claim_id}.",
    TicketKind.EXPERIMENT_RERUN_REQUIRED: "Supply measured artifact for {claim_id}.",
}


@dataclass(frozen=True)
class ManuscriptProjection:
    """Blinded manuscript input supplied to Domain 2 Stage A + C1/C2."""

    paper_key: str
    blind_text: str
    visibility: dict[str, Any]
    image_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvidenceGraph:
    """Normalized DAG mapping dependencies -> dependents across claims and sections."""

    nodes: frozenset[str]
    downstream: Mapping[str, frozenset[str]]


@dataclass(frozen=True)
class RouterContext:
    """Inputs enforcing union-DAG closure, M&B completeness, and trusted span lookup."""

    graph: EvidenceGraph
    pre_revision_graph: EvidenceGraph | None = None
    scope_pairs: Sequence[tuple[ClaimScope, ClaimScope]] = ()
    expected_contract_claim_ids: frozenset[str] = frozenset()
    trusted_span_registry: Mapping[str, str] = field(default_factory=dict)
    gpu_hours_cap: float = 4.0


@dataclass(frozen=True)
class RouterBundle:
    """Sanitized three-way dispatch bundle keeping raw audit JSON out of writer prompts."""

    writer_tickets: tuple[WriterTicket, ...]
    render_tickets: tuple[RenderTicket, ...]
    experiment_tickets: tuple[ExperimentTicket, ...]
    reopen_gate_4_5: bool
    overflow_claim_ids: tuple[str, ...]
    overflow_blocking: bool
    affected_nodes: frozenset[str]


@dataclass(frozen=True)
class _CStageSpec:
    cache_namespace: str
    stage_label: str
    prompt_hash: str
    prompt_name: str
    user_prompt: str
    max_tokens: int
    validator: Any
    record_template: dict[str, Any] = field(default_factory=dict)


@dataclass
class _TicketAccumulator:
    writer_out: list[WriterTicket]
    render_out: list[RenderTicket]
    exp_out: list[ExperimentTicket]
    direct_nodes: set[str]
    trusted_spans: Mapping[str, str]
    gpu_hours_cap: float
    reopen: bool = False

    def _safe_claim(self, raw_id: str) -> str:
        return raw_id if _SAFE_CLAIM_ID_RE.match(raw_id) else "C1"

    def _safe_span(self, claim_id: str) -> str:
        return str(self.trusted_spans.get(claim_id) or "unmapped_section")

    def add(self, kind: TicketKind, raw_claim_id: str) -> None:
        claim_id = self._safe_claim(raw_claim_id)
        span = self._safe_span(claim_id)
        if kind is TicketKind.REOPEN_GATE_4_5:
            self.reopen = True
            return
        criterion = _SAFE_TEMPLATE_CRITERIA[kind].format(claim_id=claim_id)
        if kind is TicketKind.VISIBILITY_RECOVERY:
            self.render_out.append(RenderTicket(claim_id, span, "unobservable_content", criterion))
        elif kind is TicketKind.EXPERIMENT_RERUN_REQUIRED:
            self.exp_out.append(ExperimentTicket(claim_id, criterion, "matched_sealed_contract_constraints", self.gpu_hours_cap))
        else:
            self.writer_out.append(WriterTicket(kind, claim_id, span, criterion))


def extract_router_dossier(
    projection: ManuscriptProjection,
    evaluator: BaseOfflineEvaluator,
    checkpoint: CheckpointStore,
) -> TechnicalDossier:
    """Call frozen v4_1 extract_dossier while blocking empty pending host responses."""
    dossier = extract_dossier(
        projection.paper_key,
        projection.blind_text,
        evaluator,
        checkpoint=checkpoint,
        prompt_version="v4_1",
        image_paths=list(projection.image_paths) or None,
        strict=True,
        visibility_override=projection.visibility,
    )
    if not dossier.dossier:
        pending = getattr(evaluator, "pending_tasks", None)
        if pending:
            raise SubagentTasksPending("stage_a_v41", evaluator.consume_pending_tasks())
        raise ContractError("Empty Stage A dossier cannot be treated as zero evidence gaps.")
    if dossier.dossier.get("prompt_version") != "v4_1":
        raise ContractError(f"Unexpected dossier prompt_version: {dossier.dossier.get('prompt_version')!r}")
    return dossier


def _run_cached_c_stage(
    spec: _CStageSpec,
    evaluator: BaseOfflineEvaluator,
    checkpoint: CheckpointStore,
    *,
    stage_c_truncated: bool,
) -> dict[str, Any]:
    eval_parts = CheckpointStore.evaluator_key_parts(evaluator)
    cache_key = CheckpointStore.make_key(
        spec.cache_namespace, spec.prompt_hash, stage_c_truncated, *eval_parts, canonical_json_sha256(spec.user_prompt),
    )
    cached = checkpoint.get(cache_key)
    if cached is not None:
        raw_parsed = cached.get("parsed", cached)
        return spec.validator(raw_parsed)
    sys_prompt = load_v41_prompt_text(spec.prompt_name)
    if getattr(evaluator, "is_host_subagent", False):
        evaluator.queue_task(
            cache_key=cache_key,
            stage=spec.stage_label,
            result_field="parsed",
            system_prompt=sys_prompt,
            user_prompt=spec.user_prompt,
            max_tokens=spec.max_tokens,
            record_template=spec.record_template,
        )
        raise SubagentTasksPending(spec.stage_label, evaluator.consume_pending_tasks())
    resp = evaluator.complete_json(sys_prompt, spec.user_prompt, temperature=0.0, max_tokens=spec.max_tokens)
    if getattr(evaluator, "pending_tasks", None):
        raise SubagentTasksPending(spec.stage_label, evaluator.consume_pending_tasks())
    validated = spec.validator(resp.parsed)
    checkpoint.put(cache_key, {"parsed": validated})
    return validated


def run_manuscript_c1_c2(
    dossier: TechnicalDossier,
    manuscript_excerpt: str,
    evaluator: BaseOfflineEvaluator,
    checkpoint: CheckpointStore,
) -> dict[str, Any]:
    """Run isolated manuscript C1/C2 with evaluator-keyed caching and host-subagent queueing."""
    all_claims = [str(claim.get("id") or "") for claim in (dossier.dossier.get("claims") or ())]
    vis = dossier.dossier.get("visibility") or {}
    stage_c_truncated = bool(vis.get("body_truncated")) or len(all_claims) > _CLAIMS_CONTEXT_CAP
    prompt_hash = v41_prompt_digest("v41_stage_c_prosecutor_system", "v41_stage_c_defender_system")
    brief = dossier.render_v41_stage_c_brief(stage_c_truncated=stage_c_truncated)
    pros_user = f"FACTUAL SKELETON DIGEST:\n{brief}\n\nMANUSCRIPT EXCERPT:\n{manuscript_excerpt}"
    prosecution = _run_cached_c_stage(
        _CStageSpec("cbe_router_c1", "stage_c_prosecutor", prompt_hash, "v41_stage_c_prosecutor_system", pros_user, 700, validate_v41_prosecutor_payload),
        evaluator, checkpoint, stage_c_truncated=stage_c_truncated,
    )
    claims_ctx = dossier.render_v41_claims_context(stage_c_truncated=stage_c_truncated)
    def_user = (
        f"CLAIMS & VISIBILITY CONTEXT:\n{claims_ctx}\n\n"
        f"PROSECUTOR CHARGES:\n{json.dumps(prosecution, ensure_ascii=False, indent=2)}\n\n"
        f"MANUSCRIPT EXCERPT:\n{manuscript_excerpt}"
    )
    expected_ids = [charge["charge_id"] for charge in prosecution["charges"]]
    defense = _run_cached_c_stage(
        _CStageSpec(
            "cbe_router_c2", "stage_c_defender", prompt_hash, "v41_stage_c_defender_system", def_user, 800,
            lambda raw: validate_v41_defender_charge_coverage(validate_v41_defender_payload(raw), expected_ids),
            {"expected_charge_ids": expected_ids},
        ),
        evaluator, checkpoint, stage_c_truncated=stage_c_truncated,
    )
    overflow = tuple(cid for cid in all_claims[_CLAIMS_CONTEXT_CAP:] if cid)
    return {"charges": prosecution["charges"], "resolutions": defense["resolutions"], "overflow_claim_ids": overflow, "stage_c_truncated": stage_c_truncated}


def build_normalized_evidence_graph(
    claims: Sequence[Mapping[str, Any]],
    extra_edges: Sequence[tuple[str, str]] = (),
) -> EvidenceGraph:
    """Normalize proposal depends_on and manuscript dependencies into dependency -> dependent edges."""
    nodes: set[str] = set()
    adj: dict[str, set[str]] = {}
    for claim in claims:
        claim_id = str(claim["id"])
        nodes.add(claim_id)
        deps = claim.get("depends_on") if "depends_on" in claim else claim.get("dependencies")
        for dep in deps or ():
            dep_id = str(dep)
            nodes.add(dep_id)
            adj.setdefault(dep_id, set()).add(claim_id)
    for src_node, dst_node in extra_edges:
        nodes.add(src_node)
        nodes.add(dst_node)
        adj.setdefault(src_node, set()).add(dst_node)
    return EvidenceGraph(nodes=frozenset(nodes), downstream={k: frozenset(v) for k, v in adj.items()})


def _union_evidence_graphs(first: EvidenceGraph, second: EvidenceGraph | None) -> EvidenceGraph:
    if second is None:
        return first
    adj: dict[str, set[str]] = {k: set(v) for k, v in first.downstream.items()}
    for src, dsts in second.downstream.items():
        adj.setdefault(src, set()).update(dsts)
    return EvidenceGraph(nodes=first.nodes | second.nodes, downstream={k: frozenset(v) for k, v in adj.items()})


def compute_affected_closure(graph: EvidenceGraph, direct_nodes: frozenset[str]) -> frozenset[str]:
    """Compute BFS reachable closure over pre+post revision seed union."""
    unknown = direct_nodes - graph.nodes
    if unknown:
        raise ContractError(f"Unknown node(s) in Affected(f) seed set: {sorted(unknown)}")
    reached = set(direct_nodes)
    pending = deque(sorted(direct_nodes))
    while pending:
        current = pending.popleft()
        for child in sorted(graph.downstream.get(current, frozenset())):
            if child not in reached:
                reached.add(child)
                pending.append(child)
    return frozenset(reached)


def _route_gap_status(status: EvidenceGapStatus, impact: EvidenceGapImpact) -> TicketKind:
    if status is EvidenceGapStatus.UNOBSERVABLE:
        return TicketKind.VISIBILITY_RECOVERY
    if status is EvidenceGapStatus.CONTRADICTED and impact is EvidenceGapImpact.THESIS_FATAL:
        return TicketKind.REOPEN_GATE_4_5
    if status is EvidenceGapStatus.UNSUPPORTED:
        return TicketKind.EXPERIMENT_RERUN_REQUIRED
    if status is EvidenceGapStatus.SCOPE_LIMITED:
        return TicketKind.SCOPE_NARROWING_ALLOWED
    return TicketKind.PROOF_OR_LOGIC_FIX


def route_c2_resolution(resolution: Mapping[str, Any]) -> TicketKind | None:
    """Decode C2 Defender 6-state enum (SUPPORTED means charge refuted -> zero tickets)."""
    status = VerificationStatus(str(resolution["verification_status"]))
    impact = EvidenceGapImpact(str(resolution.get("impact") or "none"))
    if status in {VerificationStatus.SUPPORTED, VerificationStatus.NOT_APPLICABLE}:
        return None
    mapping = {
        VerificationStatus.UNOBSERVABLE: TicketKind.VISIBILITY_RECOVERY,
        VerificationStatus.UNSUPPORTED: TicketKind.EXPERIMENT_RERUN_REQUIRED,
        VerificationStatus.SCOPE_LIMITED: TicketKind.SCOPE_NARROWING_ALLOWED,
    }
    if status is VerificationStatus.CONTRADICTED and impact is EvidenceGapImpact.THESIS_FATAL:
        return TicketKind.REOPEN_GATE_4_5
    return mapping.get(status, TicketKind.PROOF_OR_LOGIC_FIX)


def _collect_stage_a_defects(dossier_map: Mapping[str, Any], union_graph: EvidenceGraph, acc: _TicketAccumulator) -> None:
    tva = dossier_map.get("technical_validity_audit") or {}
    for gap in tva.get("evidence_gaps") or ():
        kind = _route_gap_status(EvidenceGapStatus(str(gap["status"])), EvidenceGapImpact(str(gap.get("impact") or "undetermined")))
        claim_id = str(gap.get("claim_id") or "C1")
        acc.add(kind, claim_id)
        if claim_id in union_graph.nodes:
            acc.direct_nodes.add(claim_id)
    for ablation in dossier_map.get("causal_replacement_ablations") or ():
        st = VerificationStatus(str(ablation.get("status") or "not_applicable"))
        if st in {VerificationStatus.UNSUPPORTED, VerificationStatus.CONTRADICTED, VerificationStatus.UNOBSERVABLE}:
            kind = TicketKind.VISIBILITY_RECOVERY if st is VerificationStatus.UNOBSERVABLE else TicketKind.EXPERIMENT_RERUN_REQUIRED
            acc.add(kind, str(ablation.get("claim_id") or "C1"))
    for comp in dossier_map.get("internal_counterfactual_comparisons") or ():
        btype = str(comp.get("baseline_type") or "")
        if btype in {"strong_prior", "same_budget"} and str(comp.get("baseline_value") or "").lower() == "unknown":
            acc.add(TicketKind.EXPERIMENT_RERUN_REQUIRED, str(comp.get("claim_id") or "C1"))
    for hype in dossier_map.get("hype_and_scope_alignment") or ():
        hst = VerificationStatus(str(hype.get("status") or "supported"))
        if hst in {VerificationStatus.SCOPE_LIMITED, VerificationStatus.UNSUPPORTED, VerificationStatus.CONTRADICTED}:
            acc.add(TicketKind.SCOPE_NARROWING_ALLOWED, "C1")
    clarity = str(tva.get("clarity_and_spec_status") or "clear").strip().lower()
    if clarity not in {"clear", "clean", "ok", "verified"}:
        acc.add(TicketKind.CLARITY_ONLY, "C1")


def _collect_c2_and_scopes(
    c2_resolutions: Sequence[Mapping[str, Any]],
    ctx: RouterContext,
    present_claim_ids: set[str],
    acc: _TicketAccumulator,
) -> None:
    union_graph = _union_evidence_graphs(ctx.graph, ctx.pre_revision_graph)
    for resolution in c2_resolutions:
        kind = route_c2_resolution(resolution)
        if kind is None:
            continue
        affected = [str(cid) for cid in (resolution.get("affected_claims") or ("C1",))]
        acc.add(kind, affected[0])
        acc.direct_nodes.update(cid for cid in affected if cid in union_graph.nodes)
    missing_contract_claims = ctx.expected_contract_claim_ids - present_claim_ids
    if missing_contract_claims:
        acc.reopen = True
        acc.direct_nodes.update(cid for cid in missing_contract_claims if cid in union_graph.nodes)
    for contract_scope, revised_scope in ctx.scope_pairs:
        if compare_claim_scopes(contract_scope, revised_scope) != "equal":
            acc.reopen = True
            if contract_scope.claim_id in union_graph.nodes:
                acc.direct_nodes.add(contract_scope.claim_id)


def route_evidence_gaps(
    dossier: TechnicalDossier,
    c2_resolutions: Sequence[Mapping[str, Any]],
    graph_or_context: EvidenceGraph | RouterContext,
    scope_pairs: Sequence[tuple[ClaimScope, ClaimScope]] = (),
) -> RouterBundle:
    """Transform all v4_1 defect sources and scope pairs into firewalled, non-leaking tickets."""
    ctx = graph_or_context if isinstance(graph_or_context, RouterContext) else RouterContext(graph=graph_or_context, scope_pairs=scope_pairs)
    union_graph = _union_evidence_graphs(ctx.graph, ctx.pre_revision_graph)
    acc = _TicketAccumulator([], [], [], set(), ctx.trusted_span_registry, ctx.gpu_hours_cap)
    _collect_stage_a_defects(dossier.dossier, union_graph, acc)
    all_claims = [str(claim.get("id") or "") for claim in (dossier.dossier.get("claims") or ())]
    _collect_c2_and_scopes(c2_resolutions, ctx, set(all_claims), acc)
    overflow = tuple(cid for cid in all_claims[_CLAIMS_CONTEXT_CAP:] if cid)
    validate_ticket_kinds(acc.writer_out)
    affected_nodes = compute_affected_closure(union_graph, frozenset(acc.direct_nodes)) if acc.direct_nodes else frozenset()
    return RouterBundle(
        tuple(acc.writer_out),
        tuple(acc.render_out),
        tuple(acc.exp_out),
        acc.reopen,
        overflow,
        bool(overflow),
        affected_nodes,
    )
