"""Regression tests for PR 0 lock/config and runtime compatibility hazards (H-02/H-04/H-05/H-08)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from p_accept.dossier import TechnicalDossier
from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore, EvalResponse
from p_accept.evaluators.subagent import HostSubagentOfflineEvaluator, SubagentTasksPending
from p_accept.proposal import (
    DeltaJustification,
    PeerCardRecord,
    ProposalClaim,
    ProposalExperiment,
    ProposalLedger,
    SuccessContract,
)
from p_accept.proposal_gate import GatePolicy, canonical_json_sha256

from cbe.adapters.aris_wrapper import (
    SkillStagingRequest,
    load_aris_policy,
    run_supervisor_latex_compile,
    stage_isolated_skill,
    verify_aris_lock,
)
from cbe.adapters.paccept_gate import (
    GATE_1_5_STAGE,
    GATE_4_5_STAGE,
    GateCallInput,
    M2MOperatorLock,
    _ProsecutionCoverageEvaluator,
    compute_stage_id,
    enforce_operator_and_objections,
    evaluate_gate,
    project_s9_5_operator_ledger,
    recover_gate_45_from_checkpoint,
)
from cbe.contracts import ContractError, GateExecutionContext
from cbe.enums import FsmState, OperatingMode
from cbe.state.budgets import OuterPolicy
from cbe.state.fsm import DomainEvent, transition
from cbe.state.store import RunState

_SHA_E1 = "1" * 64
_SHA_LOCK = "4" * 64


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
        "claims": [{"id": "C1", "statement": claim_text, "scope": "natural shift", "assumptions": [], "dependencies": [], "source_spans": ["S1"]}],
        "internal_counterfactual_comparisons": [{
            "claim_id": "C1", "baseline_type": "strong_prior", "baseline_description": "prior baseline",
            "matched_constraints": "matched budget", "metric": "accuracy_pp",
            "baseline_value": "70.0", "proposed_value": "72.5", "net_delta_summary": "+2.5 pp",
            "pareto_axes": {"voi_exclusion_note": "rules out epsilon bug"}, "source_spans": ["E1"],
        }],
        "assumption_perturbation_audit": {
            "applicable": True, "origin": "exogenous_reality",
            "strictest_assumptions": ["fixed prep"],
            "relaxation_delta_vs_baseline": "holds",
            "boundary_scientific_value": "clear regime boundary",
        },
        "causal_replacement_ablations": [],
        "hype_and_scope_alignment": [{"claim_in_abstract": claim_text, "supported_scope": "natural shift", "status": "supported", "gap_evidence": "none"}],
        "technical_validity_audit": {
            "proof_and_logic_status": "clean", "baseline_fairness_status": "matched",
            "leakage_or_circularity_check": "none", "compute_and_artifact_status": "logged",
            "clarity_and_spec_status": "clear", "evidence_gaps": [],
        },
        "visibility": {"body_truncated": False, "appendix_available": True, "appendix_included": True},
    }


def _build_peers() -> tuple[PeerCardRecord, ...]:
    return tuple(
        PeerCardRecord(
            paper_id=f"P{i:02d}",
            title=f"Peer paper {i}",
            dossier=TechnicalDossier(paper_key=f"P{i:02d}", model="fake", dossier=_sample_v41_dossier(f"Peer claim {i}")),
        )
        for i in range(1, 11)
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
                "E1", "counterexample", ("C1",), "ablate epsilon",
                {"H0": "vanishes", "H1": "within 1pp", "H2": "drops >=2.5pp"},
                "H0 or H1", is_primary=True,
            ),
        ),
        mode="cbe_gate",
        method_state="locked_pre_method",
    )


def _make_fake_response_dict(user_prompt: str, system_prompt: str, claim_txt: str) -> dict[str, Any]:
    import re

    if "riskiest_assumptions" in user_prompt or "riskiest_assumptions" in system_prompt:
        parsed = {
            **_sample_v41_dossier(claim_txt),
            "riskiest_assumptions": [{
                "assumption": "variance coupling", "depends_claims": ["C1"], "probe_kind": "counterexample",
                "cheapest_test": "ablate epsilon",
                "predictions": {"H0": "vanishes", "H1": "unchanged", "H2": "drops >=2.5pp"},
                "reconsider_if": "H0 or H1", "cost_tier": "low",
            }],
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
    if "CHARGES:" in user_prompt:
        return {"resolutions": []}
    if "MEASURED SUB-LEDGER:" in user_prompt or "FACTUAL SKELETON DIGEST:" in user_prompt:
        return {"charges": []}
    if "winner" in system_prompt.lower() or "winner" in user_prompt.lower():
        return {"winner": "A" if "Stability shifts" in user_prompt.split("CARD B")[0] else "B", "reason": "candidate wins"}
    raise AssertionError(f"Unhandled prompt: {user_prompt[:140]!r}")


class _VetoFakeEvaluator(BaseOfflineEvaluator):
    provider = "fake"
    supports_vision = True

    def __init__(self, model_name: str = "fake-veto-1", claim_suffix: str = "") -> None:
        self.model = model_name
        self.claim_suffix = claim_suffix

    def complete_json(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> EvalResponse:
        claim_txt = f"Stability shifts under high variance. {self.claim_suffix}".strip()
        if "PROSECUTOR OBJECTIONS" in user_prompt:
            from p_accept.proposal import compute_objection_id

            parsed: dict[str, Any] = {
                "verdicts": [
                    {
                        "objection_id": compute_objection_id("cost_disproportion", "C1"),
                        "verdict": "sustained",
                        "addressable_by_experiment": False,
                        "fatality_witness": None,
                        "note": "unfixable compute cost",
                    }
                ]
            }
        elif "COMPARATOR SET" in user_prompt:
            parsed = {
                "objections": [
                    {
                        "charge_type": "cost_disproportion",
                        "target_ref": "C1",
                        "span": "ledger",
                        "statement": "unfixable compute cost",
                        "witness": "40 GPU-hr exceeds baseline",
                    }
                ]
            }
        else:
            parsed = _make_fake_response_dict(user_prompt, system_prompt, claim_txt)
        return EvalResponse(model=self.model, provider=self.provider, raw_text=json.dumps(parsed), parsed=parsed)


def _git_init_and_commit(repo_dir: Path, message: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "CBE Test",
        "GIT_AUTHOR_EMAIL": "cbe@example.test",
        "GIT_COMMITTER_NAME": "CBE Test",
        "GIT_COMMITTER_EMAIL": "cbe@example.test",
    }
    subprocess.run(["git", "init", str(repo_dir)], check=True, capture_output=True, env=env)
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True, capture_output=True, env=env)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-m", message], check=True, capture_output=True, env=env)
    head = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], check=True, capture_output=True, text=True, env=env)
    return head.stdout.strip()


def test_aris_lock_and_runtime_yaml_schemas() -> None:
    lock_doc = json.loads(Path("cbe/configs/aris.lock.json").read_text(encoding="utf-8"))
    assert lock_doc["schema_version"] == "cbe.aris_lock.v1"
    assert len(lock_doc["commit"]) == 40
    assert len(lock_doc["license_sha256"]) == 64
    assert set(lock_doc["helpers"]) == {
        "tools/evidence_check.py",
        "tools/reviewer_route.py",
        "tools/forensics_gate.py",
    }
    assert len(lock_doc["skills"]) == 6
    assert all(len(digest) == 64 for digest in lock_doc["skills"].values())
    assert len(lock_doc["anti_autoresearch"]["commit"]) == 40
    assert len(lock_doc["anti_autoresearch"]["license_sha256"]) == 64
    assert len(lock_doc["anti_autoresearch"]["sha256"]) == 64

    runtime_cfg = yaml.safe_load(Path("cbe/configs/cbe_runtime.yaml").read_text(encoding="utf-8"))
    assert runtime_cfg["policy_version"] == "cbe.runtime.v1"
    assert runtime_cfg["unattended"]["checkpoints"]["H4"]["on_timeout"] == "hold_park"
    assert runtime_cfg["unattended"]["checkpoints"]["H4"]["require_explicit_sealed_authorization"] is True
    assert runtime_cfg["aris"]["auto_install"] is False
    assert runtime_cfg["campaign"]["enabled"] is False


def test_h02_monotonic_full_scale_budget_classification() -> None:
    policy = OuterPolicy(
        llm_cost_usd_probe=30.0,
        llm_cost_usd_full=100.0,
        probe_gpu_hours_cap=4.0,
        full_scale_gpu_hours_cap=40.0,
    )

    # Probe state enforces probe USD cap.
    probe_state = RunState("r1", "l1", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S7_OBSERVE, active_cluster_id="CL-1", clusters={"CL-1": {}})
    probe_out = transition(probe_state, DomainEvent("OBSERVATION_RECORDED", {"gate_b_state": "UNDERPOWERED", "delta_usd": 35.0}), policy)
    assert probe_out.next_state.fsm_state is FsmState.WAIT_HUMAN
    assert any("llm_cost_usd" in d for d in probe_out.directives)

    # S16_SCIENCE_FREEZE stays in full-scale budget regime (35 USD < 100 USD).
    s16_state = RunState("r2", "l2", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S16_SCIENCE_FREEZE, active_cluster_id="CL-1", clusters={"CL-1": {}})
    s16_out = transition(s16_state, DomainEvent("FREEZE_APPROVED", {"science_freeze_sha256": "a" * 64, "delta_usd": 35.0}), policy)
    assert s16_out.next_state.fsm_state is FsmState.S17_SEALED_EVAL

    # WAIT_HUMAN returning to S16 preserves full-scale regime.
    wait_s16 = RunState(
        "r3", "l3", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.WAIT_HUMAN,
        return_state=FsmState.S16_SCIENCE_FREEZE, pending_checkpoint="H4",
        active_cluster_id="CL-1", clusters={"CL-1": {}},
    )
    resumed = transition(wait_s16, DomainEvent("RESUME_FROM_WAIT", {"delta_usd": 35.0}), policy)
    assert resumed.next_state.fsm_state is FsmState.S16_SCIENCE_FREEZE

    # Reopened S9_VERIFY_Y_NEW stays in full-scale regime (does NOT regress to probe cap).
    reopen_s9 = RunState(
        "r4", "l4", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S9_VERIFY_Y_NEW,
        active_cluster_id="CL-1",
        clusters={"CL-1": {"reopen_gate_4_5_active": True, "contract_lock_sha256": "b" * 64}},
        reopen_gate_4_5_used=1,
    )
    s9_out = transition(reopen_s9, DomainEvent("Y_NEW_VERIFIED", {"delta_usd": 35.0}), policy)
    assert s9_out.next_state.fsm_state is FsmState.S10_GATE_4_5_EVAL

    # Exceeding full-scale cap in S16 still trips H3.
    s16_over = transition(s16_state, DomainEvent("FREEZE_APPROVED", {"science_freeze_sha256": "a" * 64, "delta_usd": 105.0}), policy)
    assert s16_over.next_state.fsm_state is FsmState.WAIT_HUMAN
    assert any("llm_cost_usd" in d for d in s16_over.directives)


def test_h04_recovered_gate45_reapplies_vetoes_and_c3_coverage(tmp_path: Path) -> None:
    evaluator = _VetoFakeEvaluator(claim_suffix="OP_TOKEN PLACEBO_TOKEN")
    checkpoint = CheckpointStore(tmp_path / "d1.jsonl")
    peers = _build_peers()
    ledger = _build_ledger()
    policy = GatePolicy(mode="cbe_gate")
    ctx = GateExecutionContext("0790a18", "bundle", "economy", 42, ("fake:fake-veto-1",), "peers", "pol", "full")

    g15 = evaluate_gate(GateCallInput(ledger, peers, evaluator, checkpoint, policy, ctx, GATE_1_5_STAGE))
    measured = replace(
        ledger.experiments[0],
        evidence_status="measured",
        gate_b_state="PERSISTENT",
        measured_effect=3.1,
        artifact_sha256=_SHA_E1,
        outcome_summary="drops 3.1pp",
        replication_passed=True,
    )
    op_ledger = project_s9_5_operator_ledger(replace(ledger, experiments=(measured,)), "OP_TOKEN gate", "PLACEBO_TOKEN placebo")
    op_lock = M2MOperatorLock("OP_TOKEN", "PLACEBO_TOKEN", _SHA_LOCK)
    call = GateCallInput(op_ledger, peers, evaluator, checkpoint, policy, ctx, GATE_4_5_STAGE, previous_record=g15, operator_lock=op_lock)

    first = evaluate_gate(call)
    assert first["routing_decision"] == "stop_as_diagnostic_note"
    assert "sustained_non_addressable_cost_disproportion" in first["cbe_blocked_reasons"]

    stage_id = compute_stage_id(call)
    idx_entry = checkpoint.get(f"cbe_stage_index:{stage_id}")
    assert idx_entry is not None and idx_entry["prosecutor_coverage_verified"] is True

    recovered = recover_gate_45_from_checkpoint(call)
    assert recovered is not None and recovered["cache_hit"] is True
    assert recovered["routing_decision"] == "stop_as_diagnostic_note"
    assert "sustained_non_addressable_cost_disproportion" in recovered["cbe_blocked_reasons"]

    # If the persisted index entry lacks prosecutor_coverage_verified, recovery must fail closed for operator_lock.
    tampered_idx = {k: v for k, v in idx_entry.items() if k != "cache_key" and k != "saved_at"}
    tampered_idx["prosecutor_coverage_verified"] = False
    checkpoint.put(f"cbe_stage_index:{stage_id}", tampered_idx)
    with pytest.raises(ContractError, match="omitted operator_token"):
        recover_gate_45_from_checkpoint(call)

    # Public helper also blocks non-addressable fatality_witness.
    fatality_rec = {
        "routing_decision": "pass_to_full_scale",
        "all_objections": [{"verdict": "sustained", "fatality_witness": True, "addressable_by_experiment": False}],
    }
    enforced = enforce_operator_and_objections(fatality_rec, call, (), coverage_verified=True)
    assert enforced["routing_decision"] == "stop_as_diagnostic_note"
    assert "sustained_non_addressable_fatality_witness" in enforced["cbe_blocked_reasons"]


def test_h05_prosecution_coverage_wrapper_host_subagent_and_two_pass_replay(tmp_path: Path) -> None:
    host = HostSubagentOfflineEvaluator("host-test-1")
    wrapped = _ProsecutionCoverageEvaluator(host)

    # Transparently forwards host attributes via __getattr__.
    assert wrapped.is_host_subagent is True
    assert wrapped.pending_tasks == []

    # Captures COMPARATOR SET prompt passed via keyword arg (HostSubagentOfflineEvaluator is keyword-only).
    wrapped.queue_task(
        cache_key="k1", stage="prosecutor", result_field="parsed",
        system_prompt="sys", user_prompt="COMPARATOR SET: OP_TOKEN PLACEBO_TOKEN",
    )
    wrapped.queue_task(
        cache_key="k2", stage="other", result_field="parsed",
        system_prompt="sys", user_prompt="NOT A PROSECUTOR PROMPT",
    )
    assert len(wrapped.prosecutor_prompts) == 1
    assert "OP_TOKEN" in wrapped.prosecutor_prompts[0]
    consumed = wrapped.consume_pending_tasks()
    assert len(consumed) == 2 and wrapped.pending_tasks == []

    # Also captures positional user_prompt (args[4]) for positional-accepting evaluators.
    class _PositionalInner(BaseOfflineEvaluator):
        provider = "fake"
        model = "pos"
        def __init__(self) -> None:
            self.seen: list[tuple[Any, ...]] = []
        def complete_json(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> EvalResponse:
            raise AssertionError("unused")
        def queue_task(self, *args: Any, **kwargs: Any) -> None:
            self.seen.append(args)

    pos_inner = _PositionalInner()
    pos_wrapped = _ProsecutionCoverageEvaluator(pos_inner)
    pos_wrapped.queue_task("k-pos", "prosecutor", "parsed", "sys", "COMPARATOR SET: POSITIONAL_TOKEN")
    assert pos_wrapped.prosecutor_prompts == ["COMPARATOR SET: POSITIONAL_TOKEN"]
    assert len(pos_inner.seen) == 1

    # 2-pass replay through evaluate_gate with HostSubagentOfflineEvaluator.
    checkpoint = CheckpointStore(tmp_path / "host_d1.jsonl")
    peers = _build_peers()
    ledger = _build_ledger()
    policy = GatePolicy(mode="cbe_gate")
    ctx = GateExecutionContext("0790a18", "bundle", "economy", 42, ("host-subagent:host-test-1",), "peers", "pol", "full")

    g15_call = GateCallInput(ledger, peers, host, checkpoint, policy, ctx, GATE_1_5_STAGE)
    for _ in range(6):
        try:
            g15 = evaluate_gate(g15_call)
            break
        except SubagentTasksPending as exc:
            for task in exc.tasks:
                parsed = _make_fake_response_dict(task["user_prompt"], task["system_prompt"], "Stability shifts under high variance.")
                checkpoint.put(task["cache_key"], {**task["record_template"], task["result_field"]: parsed})
    else:
        raise AssertionError("Gate 1.5 host-subagent replay did not converge.")
    assert g15["engine"] == "v4_1p" and g15["calibrated"] is False

    # Confirm index entry digest consistency for non-operator Gate 1.5.
    assert canonical_json_sha256(g15)


def _replay_host_subagent_gate(call: GateCallInput, claim_text: str) -> dict[str, Any]:
    for _ in range(12):
        try:
            return evaluate_gate(call)
        except SubagentTasksPending as exc:
            for task in exc.tasks:
                parsed = _make_fake_response_dict(task["user_prompt"], task["system_prompt"], claim_text)
                call.checkpoint.put(task["cache_key"], {**task["record_template"], task["result_field"]: parsed})
    raise AssertionError(f"{call.gate_stage} host-subagent replay did not converge.")


def test_gate45_host_subagent_two_pass_c3_coverage_and_empty_token_rejection(tmp_path: Path) -> None:
    peers = _build_peers()
    ledger = _build_ledger()
    policy = GatePolicy(mode="cbe_gate")
    ctx = GateExecutionContext("0790a18", "bundle", "economy", 42, ("host-subagent:host-g45",), "peers", "pol", "full")
    measured = replace(
        ledger.experiments[0], evidence_status="measured", gate_b_state="PERSISTENT",
        measured_effect=3.1, artifact_sha256=_SHA_E1, outcome_summary="drops 3.1pp", replication_passed=True,
    )
    measured_ledger = replace(ledger, experiments=(measured,))
    op_lock = M2MOperatorLock("OP_TOKEN", "PLACEBO_TOKEN", _SHA_LOCK)

    # Empty/whitespace tokens on M2MOperatorLock must fail closed.
    bad_ledger = project_s9_5_operator_ledger(measured_ledger, "OP_TOKEN gate", "PLACEBO_TOKEN placebo")
    for bad_lock in (M2MOperatorLock("   ", "PLACEBO_TOKEN", _SHA_LOCK), M2MOperatorLock("OP_TOKEN", "", _SHA_LOCK)):
        with pytest.raises(ContractError, match="non-empty operator_token"):
            evaluate_gate(
                GateCallInput(
                    bad_ledger, peers, HostSubagentOfflineEvaluator("host-g45"),
                    CheckpointStore(tmp_path / "empty_tok.jsonl"), policy, ctx, GATE_4_5_STAGE,
                    previous_record={"stub": True}, operator_lock=bad_lock,
                )
            )

    # Positive 2-pass Gate 4.5 replay persists cbe_pros_cov during Pass 1 and succeeds on Pass 2.
    ck_ok = CheckpointStore(tmp_path / "host_g45_ok.jsonl")
    g15 = _replay_host_subagent_gate(
        GateCallInput(ledger, peers, HostSubagentOfflineEvaluator("host-g45"), ck_ok, policy, ctx, GATE_1_5_STAGE),
        "Stability shifts under high variance.",
    )
    call_ok = GateCallInput(
        bad_ledger, peers, HostSubagentOfflineEvaluator("host-g45"), ck_ok, policy, ctx,
        GATE_4_5_STAGE, previous_record=g15, operator_lock=op_lock,
    )
    with pytest.raises(SubagentTasksPending):
        evaluate_gate(call_ok)
    g45_ok = _replay_host_subagent_gate(call_ok, "Stability shifts under high variance. OP_TOKEN PLACEBO_TOKEN")
    stage_ok = compute_stage_id(call_ok)
    assert ck_ok.get(f"cbe_pros_cov:{stage_ok}")["verified"] is True
    assert ck_ok.get(f"cbe_stage_index:{stage_ok}")["prosecutor_coverage_verified"] is True
    assert g45_ok["stage_id"] == stage_ok

    # Negative 2-pass replay fails closed when operator_token is omitted from Pass 1 Prosecutor prompt.
    ck_miss = CheckpointStore(tmp_path / "host_g45_miss.jsonl")
    g15_miss = _replay_host_subagent_gate(
        GateCallInput(ledger, peers, HostSubagentOfflineEvaluator("host-g45"), ck_miss, policy, ctx, GATE_1_5_STAGE),
        "Stability shifts under high variance.",
    )
    missing_ledger = project_s9_5_operator_ledger(measured_ledger, "generic gate", "PLACEBO_TOKEN placebo")
    call_miss = GateCallInput(
        missing_ledger, peers, HostSubagentOfflineEvaluator("host-g45"), ck_miss, policy, ctx,
        GATE_4_5_STAGE, previous_record=g15_miss, operator_lock=op_lock,
    )
    with pytest.raises(ContractError, match="omitted operator_token"):
        _replay_host_subagent_gate(call_miss, "Stability shifts under high variance. PLACEBO_TOKEN")
    assert ck_miss.get(f"cbe_pros_cov:{compute_stage_id(call_miss)}") is None


def test_h08_separate_anti_autoresearch_root_dirty_tree_and_tinytex(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    policy = load_aris_policy(Path("cbe/configs/aris_allowlist.yaml"))
    aris_root = tmp_path / "aris_repo"
    aa_root = tmp_path / "aa_repo"
    (aris_root / "tools").mkdir(parents=True)
    (aris_root / "LICENSE").write_text("MIT ARIS\n", encoding="utf-8")
    helpers = {}
    for rel in ("tools/evidence_check.py", "tools/reviewer_route.py", "tools/forensics_gate.py"):
        hp = aris_root / rel
        hp.write_text("# helper\n", encoding="utf-8")
        helpers[rel] = hashlib.sha256(hp.read_bytes()).hexdigest()
    skills_sha = {}
    for skill in sorted(policy.allowlist):
        sm = aris_root / "skills" / skill / "SKILL.md"
        sm.parent.mkdir(parents=True)
        sm.write_text(f"# {skill}\n", encoding="utf-8")
        skills_sha[skill] = hashlib.sha256(sm.read_bytes()).hexdigest()
    aris_commit = _git_init_and_commit(aris_root, "init aris")

    (aa_root / "tools").mkdir(parents=True)
    (aa_root / "LICENSE").write_text("MIT Anti-Autoresearch\n", encoding="utf-8")
    aa_script = aa_root / "tools" / "build_manifest.py"
    aa_script.write_text("# manifest\n", encoding="utf-8")
    aa_commit = _git_init_and_commit(aa_root, "init aa")

    lock_file = tmp_path / "aris.lock.json"
    lock_file.write_text(json.dumps({
        "commit": aris_commit,
        "license_sha256": hashlib.sha256((aris_root / "LICENSE").read_bytes()).hexdigest(),
        "helpers": helpers,
        "skills": skills_sha,
        "anti_autoresearch": {
            "commit": aa_commit,
            "license_sha256": hashlib.sha256((aa_root / "LICENSE").read_bytes()).hexdigest(),
            "script": "tools/build_manifest.py",
            "sha256": hashlib.sha256(aa_script.read_bytes()).hexdigest(),
        },
    }), encoding="utf-8")

    verified = verify_aris_lock(
        lock_file, aris_root, policy.allowlist,
        anti_autoresearch_root=aa_root, require_clean_git=True,
    )
    assert verified.anti_autoresearch_root == aa_root.resolve()
    assert verified.anti_autoresearch_script == aa_script.resolve()

    staged = stage_isolated_skill(SkillStagingRequest("integrity-forensics", verified, policy, tmp_path / "stage_if", {"k": "v"}))
    assert json.loads(staged.policy_path.read_text(encoding="utf-8"))["anti_autoresearch_commit"] == aa_commit

    # Dirty tree in anti_autoresearch_root must fail when require_clean_git=True.
    (aa_root / "untracked.txt").write_text("dirty", encoding="utf-8")
    with pytest.raises(ContractError, match="Dirty git working tree"):
        verify_aris_lock(
            lock_file, aris_root, policy.allowlist,
            anti_autoresearch_root=aa_root, require_clean_git=True,
        )
    (aa_root / "untracked.txt").unlink()

    # Mismatched Anti-Autoresearch LICENSE fails closed.
    bad_lock = json.loads(lock_file.read_text(encoding="utf-8"))
    bad_lock["anti_autoresearch"]["license_sha256"] = "0" * 64
    bad_lock_path = tmp_path / "bad_aris.lock.json"
    bad_lock_path.write_text(json.dumps(bad_lock), encoding="utf-8")
    with pytest.raises(ContractError, match="Anti-Autoresearch LICENSE"):
        verify_aris_lock(bad_lock_path, aris_root, policy.allowlist, anti_autoresearch_root=aa_root)

    # TinyTeX fallback discovery prepends bin directory to sanitized PATH.
    fake_home = tmp_path / "home"
    fake_latexmk = fake_home / "Library/TinyTeX/bin/universal-darwin/latexmk"
    fake_latexmk.parent.mkdir(parents=True)
    fake_latexmk.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr("cbe.adapters.aris_wrapper.shutil.which", lambda _name: None)
    monkeypatch.setattr("cbe.adapters.aris_wrapper.Path.home", lambda: fake_home)
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "cbe.adapters.aris_wrapper.subprocess.run",
        lambda cmd, **kw: (seen.append({"cmd": cmd, "kw": kw}) or subprocess.CompletedProcess(cmd, 0, "", "")),
    )
    run_supervisor_latex_compile(tmp_path / "paper.tex", tmp_path / "out")
    assert seen[0]["cmd"][0] == str(fake_latexmk)
    assert seen[0]["kw"]["env"]["PATH"].startswith(str(fake_latexmk.parent))
