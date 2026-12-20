"""Integration tests over real frozen P-Accept APIs, ARIS isolation, Router, SealedEval, and CLI."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from p_accept.dossier import TechnicalDossier
from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore, EvalResponse
from p_accept.evaluators.subagent import HostSubagentOfflineEvaluator, SubagentTasksPending
from p_accept.proposal import (
    CompressSummary,
    DeltaJustification,
    PeerCardRecord,
    ProposalClaim,
    ProposalExperiment,
    ProposalLedger,
    SuccessContract,
)
from p_accept.proposal_gate import GatePolicy

from cbe.adapters.aris_wrapper import (
    SkillStagingRequest,
    bind_claims_to_artifacts,
    build_claude_isolated_command,
    build_codex_isolated_command,
    load_aris_policy,
    require_verified_host_isolation,
    run_supervisor_latex_compile,
    stage_isolated_skill,
    verify_aris_lock,
)
from cbe.adapters.evidence_gap_router import (
    ManuscriptProjection,
    RouterContext,
    build_normalized_evidence_graph,
    extract_router_dossier,
    route_c2_resolution,
    route_evidence_gaps,
    run_manuscript_c1_c2,
)
from cbe.adapters.paccept_gate import (
    GATE_1_5_STAGE,
    GATE_4_5_STAGE,
    GateCallInput,
    M2MOperatorLock,
    assert_zero_calibration_leak,
    evaluate_gate,
    project_s9_5_operator_ledger,
)
from cbe.adapters.sealed_evaluate import (
    EvaluationClaimRequest,
    FinalEvaluationSpec,
    ScienceFreezeRequest,
    build_science_freeze_manifest,
    build_sealed_evaluate_command,
    claim_one_shot_evaluation,
    transition_claim_status,
    verify_sealed_evaluation_receipt,
)
from cbe.cli import main as cbe_main
from cbe.contracts import ContractError, GateExecutionContext, IsolationViolationError
from cbe.enums import ExitCode, FsmState, OperatingMode, TicketKind
from cbe.manuscript.catalog import REQUIRED_AUDIT_RECEIPTS
from cbe.state.store import RunState, RunStore

_SHA_E1 = "1" * 64
_SHA_PDF = "2" * 64
_SHA_CONTRACT = "3" * 64


def _sample_v41_dossier_dict(claim_text: str) -> dict[str, Any]:
    return {
        "prompt_version": "v4_1",
        "research_area": "language model robustness",
        "paper_core_claim": claim_text,
        "routing_hypotheses": {
            "contribution_type": "strict_novelty_ruler",
            "evidence_paradigm": "empirical",
            "compute_regime": "light_or_medium_compute",
            "is_benchmark_paper": False,
            "rationale": "Empirical shift study on standard hardware.",
            "overridable_with_evidence": True,
        },
        "prior_baseline_context": {"prior_intuition": "Standard scaling holds.", "claimed_breakthrough_delta": "accuracy_pp: +2.5 vs strong_prior"},
        "novelty_lenses": {
            "problem_necessity_and_consequence": "Affects deployed robustness.",
            "paradigm_and_structural_coupling": "Couples normalization epsilon to variance.",
            "pre_paper_insight_and_cross_synthesis": "Unexpected failure regime.",
            "stress_frontier_vs_sandbox": "Tested on real pretrained models.",
        },
        "claims": [{"id": "C1", "statement": claim_text, "scope": "natural shift", "assumptions": [], "dependencies": [], "source_spans": ["S1"]}],
        "internal_counterfactual_comparisons": [{
            "claim_id": "C1", "baseline_type": "strong_prior", "baseline_description": "prior baseline",
            "matched_constraints": "matched budget", "metric": "accuracy_pp",
            "baseline_value": "70.0", "proposed_value": "72.5", "net_delta_summary": "+2.5 pp",
            "pareto_axes": {"voi_exclusion_note": "rules out epsilon bug"}, "source_spans": ["E1"],
        }],
        "assumption_perturbation_audit": {"applicable": True, "origin": "exogenous_reality", "strictest_assumptions": ["fixed prep"], "relaxation_delta_vs_baseline": "holds", "boundary_scientific_value": "clear regime boundary"},
        "causal_replacement_ablations": [],
        "hype_and_scope_alignment": [{"claim_in_abstract": claim_text, "supported_scope": "natural shift", "status": "supported", "gap_evidence": "none"}],
        "technical_validity_audit": {
            "proof_and_logic_status": "clean", "baseline_fairness_status": "matched",
            "leakage_or_circularity_check": "none", "compute_and_artifact_status": "logged",
            "clarity_and_spec_status": "clear", "evidence_gaps": [],
        },
        "visibility": {"body_truncated": False, "appendix_available": True, "appendix_included": True},
    }


class _DeterministicProposalEvaluator(BaseOfflineEvaluator):
    provider = "fake"
    supports_vision = True

    def __init__(self, model_name: str = "fake-eval-1", include_op_in_claim: str = "") -> None:
        self.model = model_name
        self.calls = 0
        self.include_op_in_claim = include_op_in_claim

    def complete_json(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> EvalResponse:
        self.calls += 1
        claim_txt = f"Stability shifts under high variance. {self.include_op_in_claim}".strip()
        if "riskiest_assumptions" in user_prompt or "riskiest_assumptions" in system_prompt:
            parsed = {
                **_sample_v41_dossier_dict(claim_txt),
                "riskiest_assumptions": [{
                    "assumption": "variance coupling", "depends_claims": ["C1"], "probe_kind": "counterexample",
                    "cheapest_test": "ablate epsilon under shifted variance",
                    "predictions": {"H0": "vanishes", "H1": "unchanged", "H2": "drops >=2.5pp"},
                    "reconsider_if": "H0 or H1", "cost_tier": "low",
                }],
            }
            parsed["claims"][0]["evidence_status"] = "planned"
            parsed["internal_counterfactual_comparisons"][0]["evidence_status"] = "planned"
        elif "### [Paper_" in user_prompt:
            ids = list(dict.fromkeys(re.findall(r"### \[(Paper_\d+)\]", user_prompt)))
            cand_id = next((pid for pid in ids if pid == "Paper_01"), ids[0])
            parsed = {"ranking": [cand_id] + [pid for pid in ids if pid != cand_id], "rationale": "deterministic"}
        elif "PROSECUTOR OBJECTIONS" in user_prompt:
            parsed = {"verdicts": []}
        elif "COMPARATOR SET" in user_prompt:
            parsed = {"objections": []}
        elif "CHARGES:" in user_prompt:
            parsed = {"resolutions": []}
        elif "MEASURED SUB-LEDGER:" in user_prompt or "FACTUAL SKELETON DIGEST:" in user_prompt:
            parsed = {"charges": []}
        elif "winner" in system_prompt.lower() or "winner" in user_prompt.lower():
            parsed = {"winner": "A" if "Stability shifts" in user_prompt.split("CARD B")[0] else "B", "reason": "candidate wins"}
        else:
            raise AssertionError(f"Unhandled prompt: {user_prompt[:140]!r}")
        return EvalResponse(model=self.model, provider=self.provider, raw_text=json.dumps(parsed), parsed=parsed)


def _build_peers() -> tuple[PeerCardRecord, ...]:
    return tuple(
        PeerCardRecord(
            paper_id=f"P{i:02d}", title=f"Peer paper {i}",
            dossier=TechnicalDossier(paper_key=f"P{i:02d}", model="fake", dossier=_sample_v41_dossier_dict(f"Peer claim {i}")),
        )
        for i in range(1, 11)
    )


def _build_ledger() -> ProposalLedger:
    return ProposalLedger(
        cluster_id="CL-001", venue="ICLR", year=2026,
        problem_and_hypothesis={
            "research_question": "Does variance coupling break LayerNorm stability?",
            "baseline_B_star": "strong_prior", "intended_scope": "natural shift",
            "H0_confounder": "prep bug", "H1_consensus": "scaling holds", "H2_alternative": "drops >=2.5pp",
        },
        success_contract=SuccessContract("accuracy_pp", 2.5, DeltaJustification("pilot_measurement", "threshold"), "unlock", "diagnostic note"),
        claims=(ProposalClaim("C1", "Stability shifts under high variance.", "natural shift"),),
        experiments=(ProposalExperiment("E1", "counterexample", ("C1",), "ablate LayerNorm epsilon coupling", {"H0": "vanishes", "H1": "within 1pp", "H2": "drops >=2.5pp"}, "H0 or H1", is_primary=True),),
        mode="cbe_gate", method_state="locked_pre_method",
    )


def test_real_paccept_gate_strict_stage_id_recovery_and_c3_coverage(tmp_path: Path) -> None:
    evaluator = _DeterministicProposalEvaluator(include_op_in_claim="OP_TOKEN PLACEBO_TOKEN")
    checkpoint = CheckpointStore(tmp_path / "domain1.jsonl")
    peers = _build_peers()
    ledger = _build_ledger()
    policy = GatePolicy(mode="cbe_gate")
    ctx = GateExecutionContext("0790a18", "bundle", "economy", 42, ("fake:fake-eval-1",), "peers", "pol", "full")

    # Stage admission blocks unlocked Gate 1.5 and parentless Gate 4.5.
    with pytest.raises(ContractError, match="locked_pre_method"):
        evaluate_gate(GateCallInput(replace(ledger, method_state="unlocked_verified"), peers, evaluator, checkpoint, policy, ctx, GATE_1_5_STAGE))
    with pytest.raises(ContractError, match="previous_record"):
        evaluate_gate(GateCallInput(ledger, peers, evaluator, checkpoint, policy, ctx, GATE_4_5_STAGE))

    g15 = evaluate_gate(GateCallInput(ledger, peers, evaluator, checkpoint, policy, ctx, GATE_1_5_STAGE))
    assert g15["engine"] == "v4_1p" and g15["calibrated"] is False
    with pytest.raises(IsolationViolationError):
        assert_zero_calibration_leak(({"p_accept": 0.9},))

    measured_exp = replace(ledger.experiments[0], evidence_status="measured", gate_b_state="PERSISTENT", measured_effect=3.1, artifact_sha256=_SHA_E1, outcome_summary="drops 3.1pp", replication_passed=True)
    g45_ledger = replace(ledger, experiments=(measured_exp,))
    g45_call = GateCallInput(g45_ledger, peers, evaluator, checkpoint, policy, ctx, GATE_4_5_STAGE, previous_record=g15)
    g45_first = evaluate_gate(g45_call)
    calls_before = evaluator.calls
    g45_recovered = evaluate_gate(g45_call)
    assert g45_recovered["cache_hit"] is True and evaluator.calls == calls_before

    # Flipping replication_passed MUST NOT resurrect the cached pass!
    failed_rep = replace(measured_exp, replication_passed=False)
    g45_failed_rep = evaluate_gate(GateCallInput(replace(ledger, experiments=(failed_rep,)), peers, evaluator, checkpoint, policy, ctx, GATE_4_5_STAGE, previous_record=g15))
    assert g45_failed_rep["stage_id"] != g45_first["stage_id"]
    assert g45_failed_rep["cache_hit"] is False

    # C-3 vetting checks rendered Prosecutor coverage of operator + placebo tokens.
    op_ledger = project_s9_5_operator_ledger(g45_ledger, "OP_TOKEN gate", "PLACEBO_TOKEN placebo")
    op_lock = M2MOperatorLock("OP_TOKEN", "PLACEBO_TOKEN", "4" * 64)
    g45_op = evaluate_gate(GateCallInput(op_ledger, peers, evaluator, checkpoint, policy, ctx, GATE_4_5_STAGE, previous_record=g15, operator_lock=op_lock))
    assert g45_op["value_bracket"]["realized"]["regime"] == "B_forked_rerank"
    with pytest.raises(ContractError, match="omitted operator_token"):
        stripped_eval = _DeterministicProposalEvaluator(model_name="fake-eval-strip", include_op_in_claim="")
        evaluate_gate(GateCallInput(op_ledger, peers, stripped_eval, CheckpointStore(tmp_path / "d1_strip.jsonl"), policy, ctx, GATE_4_5_STAGE, previous_record=g15, operator_lock=op_lock))

    # y_new_verified=True without measured y_new experiment fails admission.
    with pytest.raises(ContractError, match="probe_kind='y_new'"):
        evaluate_gate(GateCallInput(replace(g45_ledger, compress_summary=CompressSummary(0.45, True)), peers, evaluator, checkpoint, policy, ctx, GATE_4_5_STAGE, previous_record=g15))


def test_aris_lock_skill_hashes_symlinks_latex_and_host_isolation(tmp_path: Path) -> None:
    aris_root = tmp_path / "aris"
    policy = load_aris_policy(Path("cbe/configs/aris_allowlist.yaml"))
    (aris_root / "tools").mkdir(parents=True)
    (aris_root / "LICENSE").write_text("MIT License\n", encoding="utf-8")
    helpers = {}
    for rel in ("tools/evidence_check.py", "tools/reviewer_route.py", "tools/forensics_gate.py"):
        hp = aris_root / rel
        hp.write_text("# ok", encoding="utf-8")
        helpers[rel] = hashlib.sha256(hp.read_bytes()).hexdigest()
    skills_sha = {}
    for skill in sorted(policy.allowlist):
        sd = aris_root / "skills" / skill
        sd.mkdir(parents=True)
        sm = sd / "SKILL.md"
        sm.write_text(f"# {skill}", encoding="utf-8")
        skills_sha[skill] = hashlib.sha256(sm.read_bytes()).hexdigest()
    aa_script = aris_root / "tools" / "anti_auto.py"
    aa_script.write_text("# aa", encoding="utf-8")
    lock_file = tmp_path / "aris.lock.json"
    lock_file.write_text(json.dumps({
        "commit": "a" * 40,
        "license_sha256": hashlib.sha256((aris_root / "LICENSE").read_bytes()).hexdigest(),
        "helpers": helpers,
        "skills": skills_sha,
        "anti_autoresearch": {"commit": "b" * 40, "script": "tools/anti_auto.py", "sha256": hashlib.sha256(aa_script.read_bytes()).hexdigest()},
    }), encoding="utf-8")
    verified = verify_aris_lock(lock_file, aris_root, policy.allowlist)

    # Tampered SKILL.md fails lock check.
    (aris_root / "skills" / "experiment-bridge" / "SKILL.md").write_text("# tampered", encoding="utf-8")
    with pytest.raises(ContractError, match="SKILL.md SHA-256 mismatch"):
        verify_aris_lock(lock_file, aris_root, policy.allowlist)
    (aris_root / "skills" / "experiment-bridge" / "SKILL.md").write_text("# experiment-bridge", encoding="utf-8")

    # Reused non-empty staging directory fails closed.
    reused = tmp_path / "stage_reused"
    reused.mkdir()
    (reused / "stale.txt").write_text("x", encoding="utf-8")
    with pytest.raises(IsolationViolationError, match="non-empty"):
        stage_isolated_skill(SkillStagingRequest("experiment-bridge", verified, policy, reused, {"k": "v"}))

    staged = stage_isolated_skill(SkillStagingRequest("experiment-bridge", verified, policy, tmp_path / "stage_ok", {"k": "v"}))
    assert json.loads(staged.policy_path.read_text(encoding="utf-8"))["auto_deploy"] is False

    claude_cmd = build_claude_isolated_command("sys")
    assert "--strict-mcp-config" in claude_cmd and claude_cmd[claude_cmd.index("--tools") + 1] == ""
    codex_cmd = build_codex_isolated_command("gpt-6.3-astra", "medium", tmp_path / "out.txt")
    assert "--disable" in codex_cmd and "multi_agent" in codex_cmd and codex_cmd[-1] == "-"

    with pytest.raises(IsolationViolationError, match="network_enabled"):
        require_verified_host_isolation({"skills_mounted": False, "shell_enabled": False})
    require_verified_host_isolation({
        "skills_mounted": False, "shell_enabled": False, "network_enabled": False,
        "skill_dispatch_enabled": False, "host_home_mounted": False, "isolated_fs": True,
    })

    # Verify latexmk wrapper passes -no-shell-escape and sanitized env (without requiring latexmk binary).
    import subprocess
    seen_calls: list[dict[str, Any]] = []
    orig_run = subprocess.run
    try:
        subprocess.run = lambda cmd, **kw: (seen_calls.append({"cmd": cmd, "kw": kw}) or subprocess.CompletedProcess(cmd, 0, "", ""))  # type: ignore[assignment]
        run_supervisor_latex_compile(tmp_path / "paper.tex", tmp_path / "tex_out")
    finally:
        subprocess.run = orig_run
    assert any("-no-shell-escape" in arg for arg in seen_calls[0]["cmd"])
    assert seen_calls[0]["kw"]["env"]["shell_escape"] == "f" and seen_calls[0]["kw"]["timeout"] == 120.0

    art = tmp_path / "metrics.json"
    art.write_text('{"acc": 72.5}', encoding="utf-8")
    art_sha = hashlib.sha256(art.read_bytes()).hexdigest()
    bound = bind_claims_to_artifacts([{"id": "C1", "source": "metrics.json", "expected_sha256": art_sha}], {"metrics.json": art}, allowed_root=tmp_path)
    assert bound["bound_claims"][0]["claim_id"] == "C1"
    with pytest.raises(ContractError, match="expected_sha256"):
        bind_claims_to_artifacts([{"id": "C2", "source": "metrics.json"}], {"metrics.json": art})


def test_router_firewall_union_dag_c1_c2_host_queue_and_sealed_eval(tmp_path: Path) -> None:
    assert route_c2_resolution({"verification_status": "supported", "impact": "none"}) is None
    pre_g = build_normalized_evidence_graph([{"id": "C1"}, {"id": "C2", "dependencies": ["C1"]}], [("C2", "sec:abs")])
    post_g = build_normalized_evidence_graph([{"id": "C1"}, {"id": "C2"}])  # edge deleted!
    dossier = TechnicalDossier("K1", "fake", _sample_v41_dossier_dict("Claim"))
    dossier.dossier["claims"] = [{"id": f"C{i}", "statement": f"s{i}", "scope": "sc"} for i in range(1, 10)]
    dossier.dossier["technical_validity_audit"]["clarity_and_spec_status"] = "needs_clarification"
    dossier.dossier["technical_validity_audit"]["evidence_gaps"] = [
        {"claim_id": "C1", "status": "contradicted", "impact": "localized_caveat", "causal_path": "rank 2, p_accept=0.9"},
    ]
    ctx = RouterContext(graph=post_g, pre_revision_graph=pre_g, expected_contract_claim_ids=frozenset({"C1", "C_DELETED"}), trusted_span_registry={"C1": "Section 4.1"})
    bundle = route_evidence_gaps(dossier, [], ctx)
    assert bundle.reopen_gate_4_5 is True and bundle.overflow_blocking is True
    assert "C2" in bundle.affected_nodes and "sec:abs" in bundle.affected_nodes
    assert all("p_accept" not in t.span and "p_accept" not in t.closure_criterion for t in bundle.writer_tickets)
    assert any(t.ticket_type is TicketKind.CLARITY_ONLY for t in bundle.writer_tickets)

    # C1/C2 evaluator-keyed caching prevents cross-model hits; host evaluator queues instead of crashing.
    d2_ck = CheckpointStore(tmp_path / "d2.jsonl")
    ev_a = _DeterministicProposalEvaluator("model-a")
    ev_b = _DeterministicProposalEvaluator("model-b")
    run_manuscript_c1_c2(dossier, "excerpt", ev_a, d2_ck)
    run_manuscript_c1_c2(dossier, "excerpt", ev_b, d2_ck)
    assert ev_a.calls == 2 and ev_b.calls == 2
    with pytest.raises(SubagentTasksPending):
        run_manuscript_c1_c2(dossier, "excerpt", HostSubagentOfflineEvaluator("host-1"), CheckpointStore(tmp_path / "d2_host.jsonl"))

    # Sealed eval rejects claude even when caller lies about supports_vision=True.
    with pytest.raises(IsolationViolationError, match="vision-capable"):
        build_sealed_evaluate_command(FinalEvaluationSpec("lin1", tmp_path / "m.pdf", tmp_path, "ICLR", 2027, 2026, "claude:default", True, tmp_path / "c.jsonl", tmp_path / "r.md"))
    cmd = build_sealed_evaluate_command(FinalEvaluationSpec("lin1", tmp_path / "m.pdf", tmp_path, "ICLR", 2027, 2026, "codex:gpt-6.3-astra", True, tmp_path / "c.jsonl", tmp_path / "r.md"))
    assert "--codex-reasoning-effort" in cmd and cmd[cmd.index("--main-page-limit") + 1] == "9"

    # Registry dir inside run_dir is rejected (defeats copy-dir lock protection).
    with pytest.raises(IsolationViolationError, match="must live outside"):
        claim_one_shot_evaluation(
            EvaluationClaimRequest("lin_bad", "msha", tmp_path / "runx" / "sealed", tmp_path / "runx" / "reg", _SHA_CONTRACT, _SHA_PDF, run_dir=tmp_path / "runx")
        )
    # Registry lock claimed before local lock + lifecycle transitions.
    reg_lock = claim_one_shot_evaluation(
        EvaluationClaimRequest("lin1", "msha", tmp_path / "sealed", tmp_path / "reg", _SHA_CONTRACT, _SHA_PDF)
    )
    assert transition_claim_status(reg_lock, "STARTED")["status"] == "STARTED"
    assert transition_claim_status(reg_lock, "COMPLETED")["status"] == "COMPLETED"
    with pytest.raises(IsolationViolationError, match="already claimed"):
        claim_one_shot_evaluation(EvaluationClaimRequest("lin1", "msha", tmp_path / "sealed2", tmp_path / "reg"))

    # Receipt checks reject bool p_accept and missing references.
    valid_payload = {
        "prompt_version": "v4_1",
        "references": [{"id": f"P{i}"} for i in range(10)],
        "protocol_audit": {
            "status_label": "STANDARD PROTOCOL VERIFIED", "compliant": True, "vision": True,
            "independent_dims": True, "pairwise": True, "bidirectional_pairwise": True,
            "noise_scaling": True, "blinding_audit_passed": True, "offline_isolated": True,
            "token_mode": "standard", "k_refs": 10, "permutations": 3, "deviations": [], "override_reason": None,
        },
        "calibration": {"p_accept": True},
    }
    with pytest.raises(ContractError, match="p_accept"):
        verify_sealed_evaluation_receipt(valid_payload)
    valid_payload["calibration"]["p_accept"] = 0.62
    verify_sealed_evaluation_receipt(valid_payload)

    audits = tmp_path / "audits"
    audits.mkdir()
    for name in REQUIRED_AUDIT_RECEIPTS:
        (audits / name).write_text(json.dumps({"verdict": "PASS", "manuscript_pdf_sha256": _SHA_PDF, "research_contract_sha256": _SHA_CONTRACT}), encoding="utf-8")
    manifest = build_science_freeze_manifest(
        ScienceFreezeRequest("lin1", audits, _SHA_PDF, [{"cluster_id": "CL-1"}], _SHA_CONTRACT)
    )
    assert manifest["research_contract_sha256"] == _SHA_CONTRACT


def test_cli_end_to_end_step_override_brief_drift_and_resume(tmp_path: Path) -> None:
    assert cbe_main(["check-compat"]) == int(ExitCode.OK)
    run_dir = tmp_path / "run_cli"
    assert cbe_main(["init", "--run-dir", str(run_dir), "--run-id", "cli1", "--venue", "ICLR", "--year", "2026", "--topic", "robustness"]) == int(ExitCode.OK)
    # Repeat init rejected.
    assert cbe_main(["init", "--run-dir", str(run_dir), "--run-id", "cli1"]) == int(ExitCode.CONFIG_OR_CONTRACT_ERROR)
    assert cbe_main(["step", "--run-dir", str(run_dir), "--event", "COMPAT_VERIFIED"]) == int(ExitCode.OK)
    # Override outside WAIT_HUMAN is rejected loudly (no silent no-op).
    assert cbe_main(["override", "--run-dir", str(run_dir), "--checkpoint", "H1", "--action", "proceed", "--reason", "early", "--signed-by", "pi"]) == int(ExitCode.CONFIG_OR_CONTRACT_ERROR)
    assert cbe_main(["step", "--run-dir", str(run_dir), "--event", "EXTRACT_DONE", "--payload-json", '{"candidate_count": 1}']) == int(ExitCode.OK)
    assert cbe_main(["step", "--run-dir", str(run_dir), "--event", "CLUSTER_SELECTED", "--payload-json", '{"cluster_id": "CL-1"}']) == int(ExitCode.OK)
    assert cbe_main(["step", "--run-dir", str(run_dir), "--event", "LEDGER_READY"]) == int(ExitCode.OK)
    # interactive_scientist auto-pauses with exit 10 at H1 on pass_to_probe!
    assert cbe_main(["step", "--run-dir", str(run_dir), "--event", "GATE_1_5_RESULT", "--payload-json", '{"routing_decision": "pass_to_probe"}']) == int(ExitCode.AWAITING_HUMAN)
    # Illegal verb and wrong checkpoint rejected; legal H1 proceed advances to S5_SYNTHESIZE.
    assert cbe_main(["override", "--run-dir", str(run_dir), "--checkpoint", "H1", "--action", "bogus", "--reason", "x", "--signed-by", "pi"]) == int(ExitCode.CONFIG_OR_CONTRACT_ERROR)
    assert cbe_main(["override", "--run-dir", str(run_dir), "--checkpoint", "H2", "--action", "scale_up", "--reason", "wrong", "--signed-by", "pi"]) == int(ExitCode.CONFIG_OR_CONTRACT_ERROR)
    assert cbe_main(["override", "--run-dir", str(run_dir), "--checkpoint", "H1", "--action", "proceed", "--reason", "ok", "--signed-by", "pi"]) == int(ExitCode.OK)
    assert RunStore(run_dir).load_state().fsm_state is FsmState.S5_SYNTHESIZE
    assert cbe_main(["brief", "--run-dir", str(run_dir)]) == int(ExitCode.OK)
    assert cbe_main(["resume", "--run-dir", str(run_dir)]) == int(ExitCode.OK)

    drift_dir = tmp_path / "run_drift"
    drift_store = RunStore(drift_dir)
    drift_store.ensure_layout()
    drift_store.save_state(RunState("d1", "lin-d1", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.CONTRACT_DRIFT_HALT))
    assert cbe_main(["resume", "--run-dir", str(drift_dir)]) == int(ExitCode.CONTRACT_DRIFT)

    # Pre-lock check-drift exits 2 without mutating state; terminal check-drift exits 4 read-only.
    pre_dir = tmp_path / "run_prelock"
    assert cbe_main(["init", "--run-dir", str(pre_dir), "--run-id", "pre1"]) == int(ExitCode.OK)
    assert cbe_main(["check-drift", "--run-dir", str(pre_dir), "--cluster", "CL-1", "--expected-sha", _SHA_CONTRACT]) == int(ExitCode.CONFIG_OR_CONTRACT_ERROR)
    assert RunStore(pre_dir).load_state().fsm_state is FsmState.S0_INIT

    term_dir = tmp_path / "run_term"
    term_store = RunStore(term_dir)
    term_store.ensure_layout()
    term_store.save_state(RunState("t1", "lin-t1", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.T_COMPLETED_SEALED))
    assert cbe_main(["check-drift", "--run-dir", str(term_dir), "--cluster", "CL-1", "--expected-sha", _SHA_CONTRACT]) == int(ExitCode.CONTRACT_DRIFT)
    assert term_store.load_state().fsm_state is FsmState.T_COMPLETED_SEALED

    # extract --run-dir rejects S2_PORTFOLIO_SELECT until QUEUE_EMPTY.
    assert cbe_main(["step", "--run-dir", str(pre_dir), "--event", "COMPAT_VERIFIED"]) == int(ExitCode.OK)
    assert cbe_main(["step", "--run-dir", str(pre_dir), "--event", "EXTRACT_DONE", "--payload-json", '{"candidate_count": 1}']) == int(ExitCode.OK)
    assert cbe_main(["extract", "--topic", "robustness", "--venue", "ICLR", "--cutoff-year", "2025", "--run-dir", str(pre_dir)]) == int(ExitCode.CONFIG_OR_CONTRACT_ERROR)

    # export-note --run-dir cross-checks last_gate_b_state and OT2 ECL isolation.
    note_dir = tmp_path / "run_note"
    note_store = RunStore(note_dir)
    note_store.ensure_layout()
    note_store.save_state(RunState("n1", "lin-n1", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S11A_DIAG_NOTE, active_cluster_id="CL-1", clusters={"CL-1": {"last_gate_b_state": "DISCONFIRMED"}}))
    assert cbe_main(["export-note", "--run-dir", str(note_dir), "--cluster", "CL-1", "--gate-b", "RESOLVED", "--summary", "clean", "--out", str(note_dir / "bad.md")]) == int(ExitCode.CONFIG_OR_CONTRACT_ERROR)
    (note_dir / "ecl_confounders.jsonl").write_text(json.dumps({"cluster_id": "CL-1", "kind": "protocol_confounder"}) + "\n", encoding="utf-8")
    assert cbe_main(["export-note", "--run-dir", str(note_dir), "--cluster", "CL-1", "--gate-b", "DISCONFIRMED", "--summary", "clean", "--out", str(note_dir / "bad2.md")]) == int(ExitCode.CONFIG_OR_CONTRACT_ERROR)


def test_extract_router_dossier_blocks_empty_pending_wave(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _PendingFake(_DeterministicProposalEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.pending_tasks = [{"task_id": "t1"}]

        def consume_pending_tasks(self) -> list[dict[str, str]]:
            tasks, self.pending_tasks = self.pending_tasks, []
            return tasks

    monkeypatch.setattr("cbe.adapters.evidence_gap_router.extract_dossier", lambda *args, **kwargs: TechnicalDossier("K1", "fake", {}))
    proj = ManuscriptProjection("K1", "# [Manuscript]\nBody", {"body_truncated": False, "appendix_available": True, "appendix_included": True})
    with pytest.raises(SubagentTasksPending):
        extract_router_dossier(proj, _PendingFake(), CheckpointStore(tmp_path / "d2.jsonl"))
