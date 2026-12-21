"""Tests for GateService, RouterScheduler, SealedEvalSupervisor, and memory replay."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from p_accept.dossier import TechnicalDossier
from p_accept.evaluators.base import BaseOfflineEvaluator, EvalResponse
from p_accept.evaluators.subagent import HostSubagentOfflineEvaluator, SubagentTasksPending
from p_accept.proposal import (
    DeltaJustification,
    PeerCardRecord,
    ProposalClaim,
    ProposalExperiment,
    ProposalLedger,
    SuccessContract,
)

from cbe.adapters.evidence_gap_router import (
    ManuscriptProjection,
    RouterContext,
    build_normalized_evidence_graph,
)
from cbe.adapters.paccept_gate import GATE_1_5_STAGE, GATE_4_5_STAGE
from cbe.adapters.sealed_evaluate import FinalEvaluationSpec
from cbe.contracts import (
    ContractError,
    GateExecutionContext,
    IsolationViolationError,
    ReconcileRequiredError,
)
from cbe.enums import FsmState, GateB, OperatingMode, TicketKind
from cbe.manuscript.catalog import REQUIRED_AUDIT_RECEIPTS
from cbe.manuscript.pipeline import compute_tex_tree_sha256
from cbe.runtime.journal import MemoryIntent, OperationJournal
from cbe.runtime.stages import (
    GateExecutionRequest,
    GateService,
    ReceiptNormalizer,
    RouterExecutionRequest,
    RouterScheduler,
    SealedEvalRequest,
    SealedEvalSupervisor,
    extract_workspace_candidates,
    materialize_memory_intents,
)
from cbe.state.budgets import OuterPolicy
from cbe.state.fsm import transition
from cbe.state.memory import EpistemicMemory
from cbe.state.store import RunState, RunStore

_SHA_E1 = "1" * 64
_SHA_CONTRACT = "3" * 64
_GATE_POLICY_PATH = Path("cbe/configs/cbe_gate_policy.yaml")


def _sample_v41_dossier(claim_text: str) -> dict[str, Any]:
    return {
        "prompt_version": "v4_1",
        "research_area": "language model robustness",
        "paper_core_claim": claim_text,
        "routing_hypotheses": {
            "contribution_type": "strict_novelty_ruler",
            "evidence_paradigm": "empirical",
            "compute_regime": "light_or_medium_compute",
            "is_benchmark_paper": False,
            "rationale": "Empirical shift study.",
            "overridable_with_evidence": True,
        },
        "prior_baseline_context": {
            "prior_intuition": "Standard scaling holds.",
            "claimed_breakthrough_delta": "accuracy_pp: +2.5 vs strong_prior",
        },
        "novelty_lenses": {
            "problem_necessity_and_consequence": "Deployed robustness.",
            "paradigm_and_structural_coupling": "Epsilon variance coupling.",
            "pre_paper_insight_and_cross_synthesis": "Unexpected regime.",
            "stress_frontier_vs_sandbox": "Real models.",
        },
        "claims": [
            {
                "id": "C1",
                "statement": claim_text,
                "scope": "natural shift",
                "assumptions": [],
                "dependencies": [],
                "source_spans": ["S1"],
            }
        ],
        "internal_counterfactual_comparisons": [
            {
                "claim_id": "C1",
                "baseline_type": "strong_prior",
                "baseline_description": "prior baseline",
                "matched_constraints": "matched budget",
                "metric": "accuracy_pp",
                "baseline_value": "70.0",
                "proposed_value": "72.5",
                "net_delta_summary": "+2.5 pp",
                "pareto_axes": {"voi_exclusion_note": "rules out epsilon bug"},
                "source_spans": ["E1"],
            }
        ],
        "assumption_perturbation_audit": {
            "applicable": True,
            "origin": "exogenous_reality",
            "strictest_assumptions": ["fixed prep"],
            "relaxation_delta_vs_baseline": "holds",
            "boundary_scientific_value": "clear regime boundary",
        },
        "causal_replacement_ablations": [],
        "hype_and_scope_alignment": [
            {
                "claim_in_abstract": claim_text,
                "supported_scope": "natural shift",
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
        "visibility": {"body_truncated": False, "appendix_available": True, "appendix_included": True},
    }


def _fake_prompt_response(
    user_prompt: str,
    system_prompt: str,
    *,
    claim_txt: str = "Stability shifts under high variance.",
    stage_a_dossier: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if "riskiest_assumptions" in user_prompt or "riskiest_assumptions" in system_prompt:
        parsed = {
            **_sample_v41_dossier(claim_txt),
            "riskiest_assumptions": [
                {
                    "assumption": "variance coupling",
                    "depends_claims": ["C1"],
                    "probe_kind": "counterexample",
                    "cheapest_test": "ablate epsilon",
                    "predictions": {"H0": "vanishes", "H1": "unchanged", "H2": "drops >=2.5pp"},
                    "reconsider_if": "H0 or H1",
                    "cost_tier": "low",
                }
            ],
        }
        parsed["claims"][0]["evidence_status"] = "planned"
        parsed["internal_counterfactual_comparisons"][0]["evidence_status"] = "planned"
        return parsed
    if "### [Paper_" in user_prompt:
        ids = list(dict.fromkeys(re.findall(r"### \[(Paper_\d+)\]", user_prompt)))
        cand_id = next((pid for pid in ids if pid == "Paper_01"), ids[0])
        return {"ranking": [cand_id] + [pid for pid in ids if pid != cand_id], "rationale": "deterministic"}
    if "PROSECUTOR OBJECTIONS" in user_prompt:
        return {"verdicts": []}
    if "COMPARATOR SET" in user_prompt:
        return {"objections": []}
    if "PROSECUTOR CHARGES" in user_prompt or "CHARGES:" in user_prompt:
        return {"resolutions": []}
    if "MEASURED SUB-LEDGER:" in user_prompt or "FACTUAL SKELETON DIGEST:" in user_prompt:
        return {"charges": []}
    if "winner" in system_prompt.lower() or "winner" in user_prompt.lower():
        return {"winner": "A" if "Stability shifts" in user_prompt.split("CARD B")[0] else "B", "reason": "wins"}
    if stage_a_dossier is not None:
        return stage_a_dossier
    raise AssertionError(f"Unhandled prompt: {user_prompt[:140]!r}")


class _StageFakeEvaluator(BaseOfflineEvaluator):
    provider = "fake"
    supports_vision = True

    def __init__(self, model: str = "fake-stage-1", stage_a_dossier: dict[str, Any] | None = None) -> None:
        self.model = model
        self.stage_a_dossier = stage_a_dossier
        self.calls = 0

    def complete_json(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> EvalResponse:
        self.calls += 1
        parsed = _fake_prompt_response(user_prompt, system_prompt, stage_a_dossier=self.stage_a_dossier)
        return EvalResponse(model=self.model, provider=self.provider, raw_text=json.dumps(parsed), parsed=parsed)


def _build_peers(count: int = 10) -> tuple[PeerCardRecord, ...]:
    return tuple(
        PeerCardRecord(
            paper_id=f"P{idx:02d}",
            title=f"Peer paper {idx}",
            dossier=TechnicalDossier(
                paper_key=f"P{idx:02d}",
                model="fake",
                dossier=_sample_v41_dossier(f"Peer claim {idx}"),
            ),
        )
        for idx in range(1, count + 1)
    )


def _build_ledger() -> ProposalLedger:
    return ProposalLedger(
        cluster_id="CL-001",
        venue="ICLR",
        year=2026,
        problem_and_hypothesis={
            "research_question": "Does variance coupling break LayerNorm stability?",
            "baseline_B_star": "strong_prior",
            "intended_scope": "natural shift",
            "H0_confounder": "prep bug",
            "H1_consensus": "scaling holds",
            "H2_alternative": "drops >=2.5pp",
        },
        success_contract=SuccessContract(
            "accuracy_pp",
            2.5,
            DeltaJustification("pilot_measurement", "threshold"),
            "unlock",
            "diagnostic note",
        ),
        claims=(ProposalClaim("C1", "Stability shifts under high variance.", "natural shift"),),
        experiments=(
            ProposalExperiment(
                "E1",
                "counterexample",
                ("C1",),
                "ablate epsilon",
                {"H0": "vanishes", "H1": "within 1pp", "H2": "drops >=2.5pp"},
                "H0 or H1",
                is_primary=True,
            ),
        ),
        mode="cbe_gate",
        method_state="locked_pre_method",
    )


def _gate_ctx(model_tag: str = "fake:fake-stage-1") -> GateExecutionContext:
    return GateExecutionContext("5afe28e", "bundle", "economy", 42, (model_tag,), "peers", "pol", "full")


def _wave_worker(task: Mapping[str, Any], stage_a_dossier: dict[str, Any] | None = None) -> dict[str, Any]:
    return _fake_prompt_response(
        str(task["user_prompt"]),
        str(task["system_prompt"]),
        stage_a_dossier=stage_a_dossier,
    )


def test_gate_service_cohort_dedup_h03_h06_and_waves(tmp_path: Path) -> None:
    peers_12 = _build_peers(12)
    dupes = (peers_12[0], peers_12[1], *peers_12)
    cohort = GateService.expand_peer_cohort(dupes, k_fixed=10)
    assert len(cohort) == 10
    assert [peer.paper_id for peer in cohort] == [f"P{idx:02d}" for idx in range(1, 11)]
    with pytest.raises(ContractError, match="Insufficient unique peers"):
        GateService.expand_peer_cohort(peers_12[:9], k_fixed=10)

    run_dir = tmp_path / "run_gate"
    store = RunStore(run_dir)
    store.ensure_layout()
    store.save_state(RunState("r1", "lin_01", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S4_GATE_1_5_EVAL))
    ledger = _build_ledger()
    evaluator = _StageFakeEvaluator()

    with OperationJournal(run_dir) as journal:
        g15, g15_event = GateService.run_gate(
            GateExecutionRequest(
                run_dir, "CL-001", GATE_1_5_STAGE, ledger, cohort, evaluator, _GATE_POLICY_PATH, _gate_ctx()
            ),
            journal,
        )
        assert g15["routing_decision"] == "pass_to_probe"
        assert g15["failed_conditions"] == []
        assert g15_event.kind == "GATE_1_5_RESULT"
        assert (run_dir / "clusters" / "CL-001" / f"{GATE_1_5_STAGE}_record.json").is_file()
        # H-06: evaluate_gate received store=None so events.jsonl has zero GATE_RECORDED entries.
        assert not (run_dir / "events.jsonl").exists() or "GATE_RECORDED" not in (
            run_dir / "events.jsonl"
        ).read_text(encoding="utf-8")

        # H-03: Gate 4.5 without y_new/mdl_gain hydrates non-empty failed_conditions.
        measured = replace(
            ledger.experiments[0],
            evidence_status="measured",
            gate_b_state="PERSISTENT",
            measured_effect=3.1,
            artifact_sha256=_SHA_E1,
            outcome_summary="drops 3.1pp",
            replication_passed=True,
        )
        g45, g45_event = GateService.run_gate(
            GateExecutionRequest(
                run_dir,
                "CL-001",
                GATE_4_5_STAGE,
                replace(ledger, experiments=(measured,)),
                cohort,
                evaluator,
                _GATE_POLICY_PATH,
                _gate_ctx(),
                previous_record=g15,
            ),
            journal,
        )
        assert g45["routing_decision"] == "stop_as_diagnostic_note"
        assert "y_new_unverified" in g45["failed_conditions"]
        assert "toy_guard_mdl_failed" in g45["failed_conditions"]
        assert "y_new_unverified" in g45_event.payload["failed_conditions"]

        # Host-subagent without wave_worker_fn re-raises; with worker_fn completes waves.
        host_dir = tmp_path / "run_gate_host"
        host_eval = HostSubagentOfflineEvaluator("host-g15")
        with pytest.raises(SubagentTasksPending):
            GateService.run_gate(
                GateExecutionRequest(
                    host_dir,
                    "CL-001",
                    GATE_1_5_STAGE,
                    ledger,
                    cohort,
                    host_eval,
                    _GATE_POLICY_PATH,
                    _gate_ctx("host-subagent:host-g15"),
                ),
                journal,
            )
        host_eval_ok = HostSubagentOfflineEvaluator("host-g15")
        g15_host, _ = GateService.run_gate(
            GateExecutionRequest(
                host_dir,
                "CL-001",
                GATE_1_5_STAGE,
                ledger,
                cohort,
                host_eval_ok,
                _GATE_POLICY_PATH,
                _gate_ctx("host-subagent:host-g15"),
                wave_worker_fn=lambda task: _wave_worker(task),
            ),
            journal,
        )
        assert g15_host["routing_decision"] == "pass_to_probe"


def _run_router_case(
    tmp_path: Path,
    case_name: str,
    dossier_dict: dict[str, Any],
    *,
    use_host: bool = False,
) -> tuple[Any, Any, Path]:
    run_dir = tmp_path / case_name
    claims = dossier_dict["claims"]
    graph = build_normalized_evidence_graph(claims)
    ctx = RouterContext(graph=graph, trusted_span_registry={"C1": "Section 4.1", "C2": "Section 4.2", "C3": "Section 4.3"})
    projection = ManuscriptProjection(
        paper_key=f"K_{case_name}",
        blind_text="# [Manuscript]\nBlind body",
        visibility={"body_truncated": False, "appendix_available": True, "appendix_included": True},
    )
    evaluator: BaseOfflineEvaluator = (
        HostSubagentOfflineEvaluator(f"host-{case_name}")
        if use_host
        else _StageFakeEvaluator(model=f"fake-{case_name}", stage_a_dossier=dossier_dict)
    )
    worker = (lambda task: _wave_worker(task, stage_a_dossier=dossier_dict)) if use_host else None
    pdf_sha = hashlib.sha256(case_name.encode("utf-8")).hexdigest()
    with OperationJournal(run_dir) as journal:
        bundle, outcome = RouterScheduler.run_router(
            RouterExecutionRequest(run_dir, projection, "excerpt", evaluator, ctx, pdf_sha, wave_worker_fn=worker),
            journal,
        )
    return bundle, outcome, run_dir


def test_router_scheduler_six_level_batch_priority_and_waves(tmp_path: Path) -> None:
    # 1. reopen_gate_4_5 beats render, experiment, and writer defects.
    d_reopen = _sample_v41_dossier("Claim")
    d_reopen["technical_validity_audit"]["clarity_and_spec_status"] = "needs_clarification"
    d_reopen["technical_validity_audit"]["evidence_gaps"] = [
        {"claim_id": "C1", "status": "contradicted", "impact": "thesis_fatal", "causal_path": "contradicts core bound", "detail": "core bound fails"},
        {"claim_id": "C1", "status": "unobservable", "impact": "localized_caveat", "causal_path": "table missing", "detail": "table omitted"},
        {"claim_id": "C1", "status": "unsupported", "impact": "localized_caveat", "causal_path": "ablation absent", "detail": "missing ablation"},
    ]
    _, out_reopen, _ = _run_router_case(tmp_path, "p1_reopen", d_reopen)
    assert out_reopen.payload == {"route": "reopen_gate_4_5"}

    # 2. render_ticket beats experiment_ticket and writer_ticket.
    d_render = _sample_v41_dossier("Claim")
    d_render["technical_validity_audit"]["clarity_and_spec_status"] = "needs_clarification"
    d_render["technical_validity_audit"]["evidence_gaps"] = [
        {"claim_id": "C1", "status": "unobservable", "impact": "localized_caveat", "causal_path": "figure unreadable", "detail": "cropped axis"},
        {"claim_id": "C1", "status": "unsupported", "impact": "localized_caveat", "causal_path": "control missing", "detail": "no control run"},
    ]
    _, out_render, dir_render = _run_router_case(tmp_path, "p2_render", d_render)
    assert out_render.payload == {"route": "render_ticket", "batch_size": 1}
    assert json.loads((dir_render / "runtime" / "pending_tickets.json").read_text(encoding="utf-8"))["route"] == "render_ticket"

    # 3. experiment_ticket beats writer_ticket.
    d_exp = _sample_v41_dossier("Claim")
    d_exp["technical_validity_audit"]["clarity_and_spec_status"] = "needs_clarification"
    d_exp["technical_validity_audit"]["evidence_gaps"] = [
        {"claim_id": "C1", "status": "unsupported", "impact": "localized_caveat", "causal_path": "missing matched rerun", "detail": "rerun absent"},
    ]
    _, out_exp, _ = _run_router_case(tmp_path, "p3_exp", d_exp)
    assert out_exp.payload == {"route": "experiment_ticket", "batch_size": 1}

    # 4. 3 WriterTickets batch into a single router_round.
    d_writer = _sample_v41_dossier("Claim")
    d_writer["claims"] = [{"id": f"C{i}", "statement": f"s{i}", "scope": "sc"} for i in range(1, 4)]
    d_writer["technical_validity_audit"]["clarity_and_spec_status"] = "needs_clarification"
    d_writer["technical_validity_audit"]["evidence_gaps"] = [
        {"claim_id": "C1", "status": "scope_limited", "impact": "localized_caveat", "causal_path": "abstract overclaims scope", "detail": "narrow scope"},
        {"claim_id": "C2", "status": "contradicted", "impact": "localized_caveat", "causal_path": "lemma step inverted", "detail": "fix proof sign"},
    ]
    _, out_writer, dir_writer = _run_router_case(tmp_path, "p4_writer", d_writer)
    assert out_writer.payload == {"route": "writer_ticket", "batch_size": 3}
    saved_tickets = json.loads((dir_writer / "runtime" / "pending_tickets.json").read_text(encoding="utf-8"))
    assert len(saved_tickets["tickets"]) == 3
    assert all(row["ticket_type"] in {t.value for t in TicketKind} for row in saved_tickets["tickets"])
    s15 = RunState("r1", "l1", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S15_GAP_ROUTER, active_cluster_id="CL-1", clusters={"CL-1": {}})
    after_batch = transition(s15, _to_domain_event(out_writer), OuterPolicy()).next_state
    assert after_batch.router_rounds_used == 1

    # 5. overflow_blocking triggers H3 when no defect tickets exist.
    d_overflow = _sample_v41_dossier("Claim")
    d_overflow["claims"] = [{"id": f"C{i}", "statement": f"s{i}", "scope": "sc"} for i in range(1, 10)]
    _, out_overflow, _ = _run_router_case(tmp_path, "p5_overflow", d_overflow)
    assert out_overflow.payload == {"route": "gap_free", "overflow_blocking": True}
    after_overflow = transition(s15, _to_domain_event(out_overflow), OuterPolicy()).next_state
    assert after_overflow.fsm_state is FsmState.WAIT_HUMAN and after_overflow.pending_checkpoint == "H3"

    # 6. clean gap_free writes router_clearance.json (also verified via host-subagent WaveBroker).
    d_clean = _sample_v41_dossier("Claim")
    _, out_clean, dir_clean = _run_router_case(tmp_path, "p6_clean_host", d_clean, use_host=True)
    assert out_clean.payload == {"route": "gap_free", "overflow_blocking": False}
    clearance = json.loads((dir_clean / "runtime" / "router_clearance.json").read_text(encoding="utf-8"))
    assert clearance["router_gap_free_pdf_sha256"] == hashlib.sha256(b"p6_clean_host").hexdigest()


def _to_domain_event(outcome: Any) -> Any:
    from cbe.state.fsm import DomainEvent

    return DomainEvent(outcome.event_kind, outcome.payload)


def _setup_sealed_fixture(tmp_path: Path, lineage_id: str = "lin_s17") -> SealedEvalRequest:
    run_dir = tmp_path / f"run_{lineage_id}"
    manuscript_dir = run_dir / "manuscript"
    audits_dir = run_dir / "audits"
    refs_dir = tmp_path / f"refs_{lineage_id}"
    registry_dir = tmp_path / f"reg_{lineage_id}"
    manuscript_dir.mkdir(parents=True)
    audits_dir.mkdir(parents=True)
    refs_dir.mkdir(parents=True)
    for idx in range(10):
        (refs_dir / f"ref_{idx:02d}.pdf").write_bytes(b"%PDF-1.4\n")
    (manuscript_dir / "manuscript.tex").write_text("\\documentclass{article}\n", encoding="utf-8")
    pdf_path = manuscript_dir / "manuscript.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%sealed\n")
    pdf_sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    tex_sha = compute_tex_tree_sha256(manuscript_dir)
    for name in REQUIRED_AUDIT_RECEIPTS:
        (audits_dir / name).write_text(
            json.dumps({"verdict": "PASS", "manuscript_pdf_sha256": pdf_sha, "research_contract_sha256": _SHA_CONTRACT}),
            encoding="utf-8",
        )
    spec = FinalEvaluationSpec(
        lineage_id=lineage_id,
        manuscript_pdf=pdf_path,
        refs_dir=refs_dir,
        venue="ICLR",
        year=2027,
        ref_year=2026,
        model="codex:gpt-6.3-astra",
        model_supports_vision=True,
        checkpoint_path=run_dir / "caches" / "domain3" / "d3.jsonl",
        out_report_md=run_dir / "sealed" / "report.md",
    )
    return SealedEvalRequest(
        run_dir=run_dir,
        spec=spec,
        audits_dir=audits_dir,
        manuscript_dir=manuscript_dir,
        expected_tex_tree_sha256=tex_sha,
        expected_pdf_sha256=pdf_sha,
        research_contract_sha256=_SHA_CONTRACT,
        portfolio_lineage_summary=[{"cluster_id": "CL-001", "status": "sealed"}],
        registry_dir=registry_dir,
        router_gap_free_pdf_sha256=pdf_sha,
    )


def _native_eval_report(pdf_path: Path, p_accept: float = 0.72) -> dict[str, Any]:
    refs = [{"id": f"REF-{i:02d}"} for i in range(10)]
    return {
        "candidate": str(pdf_path),
        "prompt_version": "v4_1",
        "reference_pool": refs,
        "protocol_audit": {
            "status_label": "STANDARD PROTOCOL VERIFIED",
            "compliant": True,
            "vision": True,
            "independent_dims": True,
            "pairwise": True,
            "bidirectional_pairwise": True,
            "noise_scaling": True,
            "blinding_audit_passed": True,
            "offline_isolated": True,
            "token_mode": "standard",
            "k_refs": 10,
            "permutations": 3,
            "deviations": [],
            "override_reason": None,
            "references": refs,
        },
        "calibration": {"p_accept": p_accept},
    }


def test_receipt_normalizer_and_preflight_guards(tmp_path: Path) -> None:
    req = _setup_sealed_fixture(tmp_path, "lin_norm")
    raw = _native_eval_report(req.spec.manuscript_pdf)
    normalized = ReceiptNormalizer.normalize_sealed_report(
        raw,
        frozen_pdf_path=req.spec.manuscript_pdf,
        verified_execution_pdf_sha256=req.expected_pdf_sha256,
    )
    assert len(normalized["references"]) == 10
    assert normalized["candidate_pdf_sha256"] == req.expected_pdf_sha256

    bad_pool = {**raw, "reference_pool": [{"id": "OTHER"}]}
    with pytest.raises(ContractError, match="reference_pool disagrees"):
        ReceiptNormalizer.normalize_sealed_report(
            bad_pool, frozen_pdf_path=req.spec.manuscript_pdf, verified_execution_pdf_sha256=req.expected_pdf_sha256
        )
    bad_cand = {**raw, "candidate": str(tmp_path / "wrong.pdf")}
    with pytest.raises(ContractError, match="candidate path mismatch"):
        ReceiptNormalizer.normalize_sealed_report(
            bad_cand, frozen_pdf_path=req.spec.manuscript_pdf, verified_execution_pdf_sha256=req.expected_pdf_sha256
        )

    # Stale .tex fails preflight BEFORE creating any .claim file.
    (req.manuscript_dir / "manuscript.tex").write_text("\\documentclass{article}\n%edited\n", encoding="utf-8")
    with pytest.raises(ContractError, match="Stale manuscript source tree"):
        SealedEvalSupervisor.preflight_science_freeze(req)
    assert not (req.registry_dir / "lin_norm.claim").exists()
    (req.manuscript_dir / "manuscript.tex").write_text("\\documentclass{article}\n", encoding="utf-8")

    # Router clearance mismatch fails preflight before claiming.
    with pytest.raises(ContractError, match="Router clearance mismatch"):
        SealedEvalSupervisor.preflight_science_freeze(replace(req, router_gap_free_pdf_sha256="9" * 64))

    # Bad lineage_id and internal registry_dir fail closed.
    with pytest.raises(ContractError, match="Invalid lineage_id"):
        SealedEvalSupervisor.preflight_science_freeze(replace(req, spec=replace(req.spec, lineage_id="lin/bad")))
    with pytest.raises(IsolationViolationError, match="outside run_dir"):
        SealedEvalSupervisor.preflight_science_freeze(replace(req, registry_dir=req.run_dir / "reg"))

    manifest = SealedEvalSupervisor.preflight_science_freeze(replace(req, non_standard_aris_pin=True))
    assert manifest["non_standard_aris_pin"] is True
    assert (req.run_dir / "sealed" / "science_freeze_manifest.json").is_file()


def test_s17_fault_injection_suite(tmp_path: Path) -> None:
    # Crash after CLAIMED -> RECONCILE, never launches eval.
    req_c = _setup_sealed_fixture(tmp_path, "lin_crash_claim")
    manifest_c = SealedEvalSupervisor.preflight_science_freeze(req_c)
    launches_c = 0

    def _run_c(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        nonlocal launches_c
        launches_c += 1
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def _boom_claim(_sha: str) -> None:
        raise RuntimeError("injected crash after CLAIMED")

    with pytest.raises(RuntimeError, match="injected crash after CLAIMED"):
        SealedEvalSupervisor.execute_sealed_evaluation(replace(req_c, run_eval_cmd=_run_c), manifest_c, on_claimed=_boom_claim)
    claim_c = req_c.registry_dir / "lin_crash_claim.claim"
    assert json.loads(claim_c.read_text(encoding="utf-8"))["status"] == "CLAIMED"
    with pytest.raises(ReconcileRequiredError, match="status='CLAIMED'"):
        SealedEvalSupervisor.execute_sealed_evaluation(replace(req_c, run_eval_cmd=_run_c), manifest_c)
    assert json.loads(claim_c.read_text(encoding="utf-8"))["status"] == "RECONCILE"
    assert launches_c == 0

    # Crash after STARTED WITH valid report on disk -> harvests & transitions STARTED -> COMPLETED.
    req_h = _setup_sealed_fixture(tmp_path, "lin_crash_harvest")
    manifest_h = SealedEvalSupervisor.preflight_science_freeze(req_h)
    launches_h = 0

    def _run_h(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        nonlocal launches_h
        launches_h += 1
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def _boom_started_with_report() -> None:
        out_json = req_h.spec.out_report_md.with_suffix(".json")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(_native_eval_report(req_h.spec.manuscript_pdf, 0.81)), encoding="utf-8")
        raise RuntimeError("injected crash after report written")

    with pytest.raises(RuntimeError, match="injected crash after report written"):
        SealedEvalSupervisor.execute_sealed_evaluation(replace(req_h, run_eval_cmd=_run_h), manifest_h, on_started=_boom_started_with_report)
    claim_h = req_h.registry_dir / "lin_crash_harvest.claim"
    assert json.loads(claim_h.read_text(encoding="utf-8"))["status"] == "STARTED"
    harvested = SealedEvalSupervisor.execute_sealed_evaluation(replace(req_h, run_eval_cmd=_run_h), manifest_h)
    assert harvested["p_accept"] == 0.81
    assert json.loads(claim_h.read_text(encoding="utf-8"))["status"] == "COMPLETED"
    assert launches_h == 0
    # Second call after COMPLETED returns verified envelope idempotently.
    assert SealedEvalSupervisor.execute_sealed_evaluation(replace(req_h, run_eval_cmd=_run_h), manifest_h)["p_accept"] == 0.81

    # Crash after STARTED WITHOUT report -> STARTED -> RECONCILE, never relaunches.
    req_n = _setup_sealed_fixture(tmp_path, "lin_crash_norep")
    manifest_n = SealedEvalSupervisor.preflight_science_freeze(req_n)
    launches_n = 0

    def _run_n(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        nonlocal launches_n
        launches_n += 1
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def _boom_started_empty() -> None:
        raise RuntimeError("injected crash before report")

    with pytest.raises(RuntimeError, match="injected crash before report"):
        SealedEvalSupervisor.execute_sealed_evaluation(replace(req_n, run_eval_cmd=_run_n), manifest_n, on_started=_boom_started_empty)
    with pytest.raises(ReconcileRequiredError, match="no valid report"):
        SealedEvalSupervisor.execute_sealed_evaluation(replace(req_n, run_eval_cmd=_run_n), manifest_n)
    assert json.loads((req_n.registry_dir / "lin_crash_norep.claim").read_text(encoding="utf-8"))["status"] == "RECONCILE"
    assert launches_n == 0

    # Happy path executes exactly once and non-zero exit enters RECONCILE.
    req_ok = _setup_sealed_fixture(tmp_path, "lin_happy")
    manifest_ok = SealedEvalSupervisor.preflight_science_freeze(req_ok)
    launches_ok = 0

    def _run_ok(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        nonlocal launches_ok
        launches_ok += 1
        out_json = req_ok.spec.out_report_md.with_suffix(".json")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(_native_eval_report(req_ok.spec.manuscript_pdf, 0.77)), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "ok", "")

    receipt_ok = SealedEvalSupervisor.execute_sealed_evaluation(replace(req_ok, run_eval_cmd=_run_ok), manifest_ok)
    assert receipt_ok["p_accept"] == 0.77 and launches_ok == 1
    assert json.loads((req_ok.registry_dir / "lin_happy.claim").read_text(encoding="utf-8"))["status"] == "COMPLETED"

    req_fail = _setup_sealed_fixture(tmp_path, "lin_cmdfail")
    manifest_fail = SealedEvalSupervisor.preflight_science_freeze(req_fail)
    with pytest.raises(ReconcileRequiredError, match="rc=1"):
        SealedEvalSupervisor.execute_sealed_evaluation(
            replace(req_fail, run_eval_cmd=lambda cmd: subprocess.CompletedProcess(cmd, 1, "", "boom")),
            manifest_fail,
        )
    assert json.loads((req_fail.registry_dir / "lin_cmdfail.claim").read_text(encoding="utf-8"))["status"] == "RECONCILE"


def test_workspace_candidates_and_memory_intent_idempotency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbid_preset(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Global preset loader must not be called for workspace extraction.")

    monkeypatch.setattr("p_accept.presets.resolve_preset", _forbid_preset)
    ws = tmp_path / "ws"
    (ws / "literature").mkdir(parents=True)
    (ws / "literature" / "paper_a.md").write_text("# Anomaly Paper A\nFirst summary line.\n", encoding="utf-8")
    (ws / "program.md").write_text("# Program Brief\nMeasure variance coupling.\n", encoding="utf-8")
    extracted = extract_workspace_candidates(ws)
    assert [row["title"] for row in extracted] == ["Anomaly Paper A", "Program Brief"]
    assert all(row["tier"] == "workspace_local" for row in extracted)

    outside = tmp_path / "secret.md"
    outside.write_text("# Secret\nNope\n", encoding="utf-8")
    (ws / "literature" / "escape.md").symlink_to(outside)
    with pytest.raises(IsolationViolationError, match="symlink"):
        extract_workspace_candidates(ws)

    # OT2 memory intent replay preserves pre-transition cluster_id and stays idempotent.
    run_dir = tmp_path / "run_mem"
    with OperationJournal(run_dir) as journal:
        journal.enqueue_memory_intent(
            MemoryIntent(
                "i1_env",
                "CL-PRE",
                "env_abort",
                {
                    "record_id": "ecl-1",
                    "kind": "repo_defect",
                    "h0_class": "env",
                    "normalized_signature": "cuda oom init",
                    "source_papers": ["P1"],
                    "high_tier_papers": ["P1"],
                    "artifact_sha256": _SHA_E1,
                },
            )
        )
        journal.enqueue_memory_intent(
            MemoryIntent(
                "i2_res",
                "CL-RES",
                "gate_b_negative",
                {
                    "gate_b_state": GateB.RESOLVED.value,
                    "refutation": {
                        "record_id": "erl-res",
                        "assumption_hash": "a" * 64,
                        "distribution_digest": "d1",
                        "gate_b_state": "RESOLVED",
                        "fatality_witness": "w1",
                        "artifact_sha256": _SHA_E1,
                    },
                    "confounder": {
                        "record_id": "ecl-res",
                        "kind": "protocol_confounder",
                        "h0_class": "prep",
                        "normalized_signature": "norm bug",
                        "source_papers": ["P1"],
                        "high_tier_papers": ["P1"],
                        "artifact_sha256": _SHA_E1,
                    },
                },
            )
        )
        journal.enqueue_memory_intent(
            MemoryIntent(
                "i3_dis",
                "CL-DIS",
                "gate_b_negative",
                {
                    "gate_b_state": GateB.DISCONFIRMED.value,
                    "refutation": {
                        "record_id": "erl-dis",
                        "assumption_hash": "b" * 64,
                        "distribution_digest": "d1",
                        "gate_b_state": "DISCONFIRMED",
                        "fatality_witness": "w2",
                        "artifact_sha256": "2" * 64,
                    },
                },
            )
        )
        assert materialize_memory_intents(run_dir, journal) == 3
        assert materialize_memory_intents(run_dir, journal) == 0

    mem = EpistemicMemory(run_dir)
    assert mem.ecl_signatures() == frozenset({"cuda oom init", "norm bug"})
    erl_rows = [json.loads(line) for line in mem.erl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(erl_rows) == 2
    assert {row["cluster_id"] for row in erl_rows} == {"CL-RES", "CL-DIS"}

    # OT2 violation (DISCONFIRMED + confounder) fails loudly.
    bad_dir = tmp_path / "run_mem_bad"
    with OperationJournal(bad_dir) as journal:
        journal.enqueue_memory_intent(
            MemoryIntent(
                "i_bad",
                "CL-BAD",
                "gate_b_negative",
                {
                    "gate_b_state": GateB.DISCONFIRMED.value,
                    "refutation": {
                        "record_id": "erl-bad",
                        "assumption_hash": "c" * 64,
                        "distribution_digest": "d1",
                        "gate_b_state": "DISCONFIRMED",
                        "fatality_witness": "w3",
                        "artifact_sha256": "3" * 64,
                    },
                    "confounder": {
                        "record_id": "ecl-bad",
                        "kind": "protocol_confounder",
                        "h0_class": "x",
                        "normalized_signature": "bad",
                        "source_papers": ["P1"],
                        "high_tier_papers": ["P1"],
                        "artifact_sha256": "3" * 64,
                    },
                },
            )
        )
        with pytest.raises(ContractError, match="OT2"):
            materialize_memory_intents(bad_dir, journal)


def test_stages_cross_val_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # MAJOR #9: missing, None, blank, or non-string candidate rejected.
    req = _setup_sealed_fixture(tmp_path, "lin_cv")
    raw = _native_eval_report(req.spec.manuscript_pdf)
    for bad_val in (None, "", "   ", 123):
        bad_report = {**raw, "candidate": bad_val} if bad_val is not None else {k: v for k, v in raw.items() if k != "candidate"}
        with pytest.raises(ContractError, match="candidate"):
            ReceiptNormalizer.normalize_sealed_report(
                bad_report,
                frozen_pdf_path=req.spec.manuscript_pdf,
                verified_execution_pdf_sha256=req.expected_pdf_sha256,
            )

    # MAJOR #10: references != protocol_audit.references rejected when reference_pool absent.
    no_pool = {k: v for k, v in raw.items() if k != "reference_pool"}
    no_pool["references"] = [{"id": "DIFFERENT"}]
    with pytest.raises(ContractError, match="protocol_audit.references"):
        ReceiptNormalizer.normalize_sealed_report(
            no_pool,
            frozen_pdf_path=req.spec.manuscript_pdf,
            verified_execution_pdf_sha256=req.expected_pdf_sha256,
        )

    # MINOR #15: _verify_refs_directory counts ONLY .pdf files.
    non_pdf_dir = tmp_path / "refs_mixed"
    non_pdf_dir.mkdir()
    for idx in range(9):
        (non_pdf_dir / f"ref_{idx:02d}.pdf").write_bytes(b"%PDF-1.4\n")
    (non_pdf_dir / "README.md").write_text("not a pdf", encoding="utf-8")
    (non_pdf_dir / "notes.txt").write_text("not a pdf", encoding="utf-8")
    with pytest.raises(ContractError, match="PDF reference files"):
        SealedEvalSupervisor.preflight_science_freeze(replace(req, spec=replace(req.spec, refs_dir=non_pdf_dir)))

    # MINOR #14: RouterScheduler rejects non-64-hex sha and cleans up superseded artifacts.
    clean_dossier = _sample_v41_dossier("Claim")
    graph = build_normalized_evidence_graph(clean_dossier["claims"])
    r_ctx = RouterContext(graph=graph, trusted_span_registry={"C1": "Section 4.1"})
    proj = ManuscriptProjection("K_cv", "# [Manuscript]\nBlind", {"body_truncated": False, "appendix_available": True, "appendix_included": True})
    ev_clean = _StageFakeEvaluator("fake-cv", stage_a_dossier=clean_dossier)
    router_dir = tmp_path / "run_router_cv"
    with OperationJournal(router_dir) as journal:
        with pytest.raises(ContractError, match="64-hex"):
            RouterScheduler.run_router(RouterExecutionRequest(router_dir, proj, "ex", ev_clean, r_ctx, "not-a-sha"), journal)
        stale_tickets = router_dir / "runtime" / "pending_tickets.json"
        stale_tickets.parent.mkdir(parents=True, exist_ok=True)
        stale_tickets.write_text("{}", encoding="utf-8")
        pdf_sha = hashlib.sha256(b"cv-clean").hexdigest()
        RouterScheduler.run_router(RouterExecutionRequest(router_dir, proj, "ex", ev_clean, r_ctx, pdf_sha), journal)
        assert not stale_tickets.exists()
        assert (router_dir / "runtime" / "router_clearance.json").is_file()

        ticket_dossier = _sample_v41_dossier("Claim")
        ticket_dossier["technical_validity_audit"]["clarity_and_spec_status"] = "needs_clarification"
        ticket_dossier["technical_validity_audit"]["evidence_gaps"] = [
            {"claim_id": "C1", "status": "unsupported", "impact": "localized_caveat", "causal_path": "missing rerun", "detail": "d"},
        ]
        ev_ticket = _StageFakeEvaluator("fake-cv-t", stage_a_dossier=ticket_dossier)
        RouterScheduler.run_router(RouterExecutionRequest(router_dir, proj, "ex", ev_ticket, r_ctx, pdf_sha), journal)
        assert not (router_dir / "runtime" / "router_clearance.json").exists()
        assert stale_tickets.is_file()

    # CRITICAL #5 + MAJOR #11: claim_sha256 identical across CLAIMED, STARTED harvest, and COMPLETED; raw_report persisted.
    manifest = SealedEvalSupervisor.preflight_science_freeze(req)
    claimed_shas: list[str] = []

    def _boom_after_report() -> None:
        out_json = req.spec.out_report_md.with_suffix(".json")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(raw), encoding="utf-8")
        raise RuntimeError("stop after report")

    with pytest.raises(RuntimeError, match="stop after report"):
        SealedEvalSupervisor.execute_sealed_evaluation(
            req, manifest, on_claimed=claimed_shas.append, on_started=_boom_after_report
        )
    harvested = SealedEvalSupervisor.execute_sealed_evaluation(req, manifest)
    completed = SealedEvalSupervisor.execute_sealed_evaluation(req, manifest)
    assert len(claimed_shas) == 1
    assert claimed_shas[0] == harvested["claim_sha256"] == completed["claim_sha256"]
    assert (req.run_dir / "sealed" / "raw_report.json").is_file()
    assert (req.run_dir / "sealed" / "normalized_report.json").is_file()

    # MAJOR #11: manifest & claim binding mismatches rejected.
    with pytest.raises(ContractError, match="Freeze manifest manuscript_pdf_sha256 mismatch"):
        SealedEvalSupervisor.execute_sealed_evaluation(req, {**manifest, "manuscript_pdf_sha256": "f" * 64})
    with pytest.raises(ReconcileRequiredError, match="Sealed claim manuscript_pdf_sha256 mismatch"):
        SealedEvalSupervisor.execute_sealed_evaluation(
            replace(req, expected_pdf_sha256="e" * 64),
            {**manifest, "manuscript_pdf_sha256": "e" * 64},
        )
    with pytest.raises(ReconcileRequiredError, match="Sealed claim research_contract_sha256 mismatch"):
        SealedEvalSupervisor.execute_sealed_evaluation(
            replace(req, research_contract_sha256="d" * 64),
            {**manifest, "research_contract_sha256": "d" * 64},
        )

    # MINOR #16: subprocess.TimeoutExpired transitions STARTED -> RECONCILE.
    req_to = _setup_sealed_fixture(tmp_path, "lin_timeout")
    manifest_to = SealedEvalSupervisor.preflight_science_freeze(req_to)

    def _timeout_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd, timeout=0.1)

    monkeypatch.setattr(subprocess, "run", _timeout_run)
    with pytest.raises(ReconcileRequiredError, match="timed out"):
        SealedEvalSupervisor.execute_sealed_evaluation(replace(req_to, timeout_s=0.1), manifest_to)
    assert json.loads((req_to.registry_dir / "lin_timeout.claim").read_text(encoding="utf-8"))["status"] == "RECONCILE"

    # MINOR #17: corrupt claim JSON & corrupt normalized_report.json raise ReconcileRequiredError.
    (req.run_dir / "sealed" / "normalized_report.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ReconcileRequiredError, match="Corrupt normalized_report.json"):
        SealedEvalSupervisor.execute_sealed_evaluation(req, manifest)
    (req.registry_dir / "lin_cv.claim").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ReconcileRequiredError, match="Corrupt sealed claim file"):
        SealedEvalSupervisor.execute_sealed_evaluation(req, manifest)
