"""End-to-end, unit, CLI, host-subagent wave, and 24-case metamorphic tests for proposal.py."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from p_accept.cli import main as cli_main
from p_accept.dossier import TechnicalDossier
from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore, EvalResponse
from p_accept.evaluators.subagent import (
    EXIT_SUBAGENT_PENDING,
    HostSubagentOfflineEvaluator,
    SubagentTasksPending,
    export_subagent_tasks,
    submit_subagent_results,
)
from p_accept.proposal import (
    CompressSummary,
    DeclaredPrior,
    DeltaJustification,
    INIT_PROPOSAL_TEMPLATE,
    PeerCardRecord,
    ProjectionSpec,
    ProposalClaim,
    ProposalExperiment,
    ProposalLedger,
    ProposalRunRequest,
    ScaleUpPlan,
    SuccessContract,
    _pick_strongest_objection,
    load_proposal_ledger_yaml,
    parse_proposal_markdown,
    partition_residual_peers,
    render_conditional_value_card,
    run_proposal_check,
    select_retrieval_nearest_peers,
    validate_v41p_stage_a_with_sidecar,
)
from p_accept.proposal_gate import (
    FORBIDDEN_CALIBRATION_KEYS,
    GatePolicy,
    compute_objection_id,
    lint_parity_card_blinding,
)
from p_accept.proposal_views import render_proposal_markdown_report


def _sample_v41_stage_a(
    area: str,
    claim: str,
    delta: str = "+2.0 pp ± 0.3 across 5 seeds Table 1",
    *,
    supported_scope: str = "ImageNet-1k and OOD shifts (n=50000, Table 2)",
) -> dict[str, Any]:
    return {
        "research_area": area,
        "paper_core_claim": claim,
        "routing_hypotheses": {
            "is_benchmark_paper": False,
            "contribution_type": "strict_novelty_ruler",
            "evidence_paradigm": "empirical",
            "compute_regime": "light_or_medium_compute",
            "rationale": "Evaluates a targeted empirical hypothesis.",
            "overridable_with_evidence": True,
        },
        "prior_baseline_context": {
            "prior_intuition": "Standard regularization suffices.",
            "claimed_breakthrough_delta": delta,
        },
        "claims": [
            {
                "id": "C1",
                "statement": claim,
                "scope": "ImageNet-1k and OOD shifts",
                "assumptions": ["matched compute"],
                "dependencies": [],
                "source_spans": ["Sec. 4", "Table 1"],
            }
        ],
        "novelty_lenses": {
            "problem_necessity_and_consequence": "Addresses OOD robustness drop under shift.",
            "paradigm_and_structural_coupling": "Couples boundary probing with invariant control.",
            "pre_paper_insight_and_cross_synthesis": "Challenges prevailing clipping assumption.",
            "stress_frontier_vs_sandbox": "Tested on distribution shift slices.",
        },
        "internal_counterfactual_comparisons": [
            {
                "claim_id": "C1",
                "baseline_type": "strong_prior",
                "baseline_description": "StrongPriorNet",
                "matched_constraints": "same budget",
                "metric": "OOD accuracy",
                "baseline_value": "70.0 ± 0.4",
                "proposed_value": "72.0 ± 0.3 (95% CI [71.4, 72.6], p < 0.01)",
                "net_delta_summary": delta,
                "pareto_axes": {
                    "quality_delta": "+2.0 pp",
                    "latency_log_ratio": "N/A",
                    "compute_delta": "N/A",
                    "memory_delta": "N/A",
                    "robustness_delta": "+2.0 pp",
                    "voi_exclusion_note": "Excludes clipping threshold mismatch.",
                },
                "source_spans": ["Table 1"],
            }
        ],
        "assumption_perturbation_audit": {
            "applicable": True,
            "strictest_assumptions": ["bounded shift"],
            "origin": "exogenous_reality",
            "relaxation_delta_vs_baseline": "Remains separated under mild shift.",
            "boundary_scientific_value": "Exposes stability boundary.",
        },
        "causal_replacement_ablations": [],
        "hype_and_scope_alignment": [
            {
                "claim_in_abstract": claim,
                "supported_scope": supported_scope,
                "gap_evidence": "None observed",
                "status": "supported",
            }
        ],
        "technical_validity_audit": {
            "proof_and_logic_status": "Consistent.",
            "baseline_fairness_status": "Matched budget.",
            "leakage_or_circularity_check": "None observed",
            "compute_and_artifact_status": "Light compute.",
            "clarity_and_spec_status": "Clear.",
            "evidence_gaps": [],
        },
        "visibility": {"body_truncated": False, "appendix_available": False, "appendix_included": False},
    }


def _make_ten_peers() -> list[PeerCardRecord]:
    peers: list[PeerCardRecord] = []
    for idx in range(1, 11):
        area = "robustness under distribution shift" if idx <= 2 else f"general vision topic {idx}"
        claim = f"Method P{idx} improves robustness under matched training."
        delta = f"from 71.2 to {71.2 + idx:.1f} (+{idx}.0 pp) ± 0.2 Fig. {idx}"
        dos = TechnicalDossier(
            paper_key=f"P{idx}",
            model="mock:model",
            dossier={**_sample_v41_stage_a(area, claim, delta=delta), "prompt_version": "v4_1"},
        )
        peers.append(PeerCardRecord(paper_id=f"P{idx}", title=f"Paper P{idx} {area}", dossier=dos))
    return peers


def _make_ledger(
    *,
    delta: float | None = 2.5,
    measured: bool = False,
    measured_effect: float | None = None,
    gate_b_state: str | None = None,
    mode: str = "cbe_gate",
    method_state: str = "locked_pre_method",
    claim_text: str = "Boundary shift exposes robustness gap.",
    closes_objection_ids: tuple[str, ...] = (),
    consequence_if_null: str = "Eliminate clipping mismatch hypothesis.",
) -> ProposalLedger:
    exp = ProposalExperiment(
        exp_id="E1",
        probe_kind="counterexample",
        target_claim_ids=("C1",),
        intervention="Apply controlled boundary shift intervention across slices",
        predictions={"H0": "Effect vanishes after alignment", "H1": "No difference from StrongPriorNet", "H2": "Gain >= delta across slices"},
        reconsider_if="H0 or H1",
        cost_tier="low",
        evidence_status="measured" if measured else "planned",
        gate_b_state=gate_b_state,
        measured_effect=measured_effect,
        artifact_sha256="deadbeef1234" if measured else None,
        outcome_summary="Observed shift effect." if measured else None,
        closes_objection_ids=closes_objection_ids,
        replication_passed=(gate_b_state == "PERSISTENT") if measured else None,
        is_primary=True,
    )
    return ProposalLedger(
        cluster_id="CL-001",
        venue="ICLR",
        year=2026,
        problem_and_hypothesis={
            "research_question": "Does boundary shift break robustness under distribution shift?",
            "baseline_B_star": "StrongPriorNet",
            "matched_constraints": "Matched compute and data",
            "intended_scope": "ImageNet OOD shifts",
            "assumptions": ["bounded shift"],
            "H0_confounder": "Protocol artifact",
            "H1_consensus": "StrongPriorNet holds",
            "H2_alternative": "Boundary shift degrades robustness under distribution shift",
        },
        success_contract=SuccessContract(
            primary_metric="OOD accuracy pp",
            min_effect_delta=delta,
            delta_justification=DeltaJustification(anchor_type="pilot_measurement", rationale="Below 2.5 pp is noise."),
            decision_consequence_if_H2="Scale to multi-benchmark runs.",
            decision_consequence_if_null=consequence_if_null,
        ),
        claims=(ProposalClaim(id="C1", statement=claim_text, scope="ImageNet OOD shifts", evidence_status="measured" if measured else "planned"),),
        experiments=(exp,),
        declared_closest_priors=(DeclaredPrior(title="StrongPriorNet", mechanism_summary="Clips gradients.", claimed_diff="Tests shift boundary."),),
        mode=mode,
        method_state=method_state,
        scale_up_plan=ScaleUpPlan(unresolved_claim_ids_at_probe_scale=("C2",)),
        compress_summary=CompressSummary(mdl_gain=0.5 if measured else None, y_new_verified=True if measured else None),
    )


class ContentKeyedProposalEvaluator(BaseOfflineEvaluator):
    """Content-keyed mock judge producing clean win, loss, or split duels across A/B swaps."""

    provider = "mock"
    model = "content-keyed"
    supports_vision = False

    def __init__(
        self,
        *,
        cand_strength: float = 5.5,
        objections: list[dict[str, Any]] | None = None,
        verdict: str = "sustained",
        split_on_peer_strength: float | None = None,
    ) -> None:
        self.cand_strength = cand_strength
        self.objections = objections or []
        self.verdict = verdict
        self.split_on_peer_strength = split_on_peer_strength
        self.listwise_sizes: list[int] = []
        self.duel_prompts: list[str] = []
        self.calls: int = 0

    def _card_score(self, card_text: str) -> float:
        peer_m = re.search(r"Method P(\d+)", card_text)
        if peer_m:
            return float(peer_m.group(1))
        if "claimed_breakthrough_delta: Excludes" in card_text or "claimed_breakthrough_delta: Eliminate clipping" in card_text:
            return 2.0
        eff_m = re.search(r"conditional_effect_if_valid:.*?: ([+-]\d+(?:\.\d+)?)", card_text)
        if eff_m:
            return float(eff_m.group(1)) * 2.0
        return self.cand_strength

    def _respond(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        if "riskiest_assumptions" in user_prompt:
            payload = _sample_v41_stage_a("robustness under distribution shift", "Tests boundary shift effect.")
            payload["claims"][0]["evidence_status"] = "planned"
            payload["internal_counterfactual_comparisons"][0]["evidence_status"] = "planned"
            payload["internal_counterfactual_comparisons"][0]["proposed_value"] = "unknown"
            payload["riskiest_assumptions"] = []
            return payload
        if "INDEPENDENT SINGLE-ASPECT EVALUATION" in user_prompt:
            cohort = user_prompt.split("COHORT", 1)[-1].split("====", 1)[0]
            matches = re.findall(r"### \[(Paper_\d+)\]\n(.*?)(?=\n\n### \[|\n\n====|\Z)", cohort, flags=re.S)
            self.listwise_sizes.append(len(matches))
            ranked = sorted(matches, key=lambda pair: (-self._card_score(pair[1]), pair[0]))
            return {"ranking": [aid for aid, _txt in ranked]}
        if "CARD A" in user_prompt and "CARD B" in user_prompt:
            self.duel_prompts.append(user_prompt)
            card_a, card_b = user_prompt.split("=== CARD A ===", 1)[1].split("=== CARD B ===", 1)
            sa, sb = self._card_score(card_a), self._card_score(card_b)
            if self.split_on_peer_strength is not None and (
                sa == self.split_on_peer_strength or sb == self.split_on_peer_strength
            ):
                return {"winner": "A", "reason": "Tiebreak split."}
            winner = "A" if sa >= sb else "B"
            return {"winner": winner, "reason": f"score_a={sa} vs score_b={sb}"}
        if "Conceptual Value Cross-Checker" in system_prompt:
            return {
                "verdicts": [
                    {
                        "objection_id": compute_objection_id(obj["charge_type"], obj["target_ref"]),
                        "verdict": self.verdict,
                        "reason_code": "refuted_by_contract" if self.verdict == "dismissed" else None,
                        "addressable_by_experiment": obj.get("addressable_by_experiment", True),
                        "fatality_witness": obj.get("fatality_witness"),
                        "note": "Checked under H=1.",
                    }
                    for obj in self.objections
                ]
            }
        if "Conditional Value Prosecutor" in system_prompt:
            return {"objections": self.objections}
        if "Blind Evidence Prosecutor" in system_prompt:
            return {"charges": []}
        raise AssertionError(f"Unexpected prompt: {system_prompt[:80]}")

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        schema_hint: dict[str, Any] | None = None,
        image_paths: list[str | Path] | None = None,
        retries: int = 3,
    ) -> EvalResponse:
        self.calls += 1
        parsed = self._respond(system_prompt, user_prompt)
        return EvalResponse(model=self.model, provider=self.provider, raw_text=json.dumps(parsed), parsed=parsed)


def _assert_no_forbidden_keys(payload: Any) -> None:
    if isinstance(payload, dict):
        assert not (set(payload.keys()) & FORBIDDEN_CALIBRATION_KEYS)
        for val in payload.values():
            _assert_no_forbidden_keys(val)
    elif isinstance(payload, list):
        for entry in payload:
            _assert_no_forbidden_keys(entry)


def test_c1_no_fake_defaults_and_i4_heading_merge(tmp_path: Path) -> None:
    init_file = tmp_path / "starter.md"
    assert cli_main(["proposal-check", "--init", str(init_file)]) == 0
    assert init_file.read_text(encoding="utf-8") == INIT_PROPOSAL_TEMPLATE
    assert "Decision if H2:" in INIT_PROPOSAL_TEMPLATE and "Decision if null:" in INIT_PROPOSAL_TEMPLATE

    empty_md = """## Problem
Robustness drops under shift.

## Closest Priors
- Title: StrongPriorNet
  Mechanism: Clips gradients.
  Claimed Diff: Boundary probe.

## Hypothesis & Method
Boundary shift drops accuracy.

## Target Metric & Min Worthwhile Gain
- Primary Metric: OOD accuracy pp
- Min Effect Delta: 2.5

## Planned Experiments
"""
    empty_ledger = parse_proposal_markdown(empty_md, venue="ICLR", year=2026)
    assert empty_ledger.experiments == ()
    assert empty_ledger.success_contract.decision_consequence_if_H2 == ""
    assert empty_ledger.success_contract.decision_consequence_if_null == ""

    merged_md = empty_md + """- E1 [counterexample | cost=low] [MEASURED]: Apply shift with artifact_sha256: abcdef123456
  Predictions: H0=flat | H1=same | H2=drop
  Reconsider If: H0 or H1

## Measured Pilot Results
- E1 [counterexample | cost=low] [MEASURED]: Apply shift with artifact_sha256: fedcba654321
  measured_effect: 3.1
  gate_b_state: PERSISTENT
"""
    merged = parse_proposal_markdown(merged_md, venue="ICLR", year=2026)
    assert len(merged.experiments) == 1
    assert merged.experiments[0].evidence_status == "measured"
    assert merged.experiments[0].measured_effect == 3.1


def test_i5_yaml_boundary_validation(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        yaml.safe_dump(
            {
                "cluster_id": "C1",
                "venue": "ICLR",
                "year": 2026,
                "claims": [{"id": "C1", "statement": "s", "scope": "sc"}],
                "experiments": [{"exp_id": "E1", "evidence_status": "measured", "gate_b_state": "PERSISTENT"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="artifact_sha256"):
        load_proposal_ledger_yaml(bad_yaml)


def test_c7_i6_effect_extraction_sign_scope_and_maturity_blinding() -> None:
    peer_raw = _sample_v41_stage_a(
        "shift",
        "Peer claim.",
        delta="from 71.2 to 73.0 (+1.8 pp)",
        supported_scope="LEAKED_SUPPORTED_SCOPE_ONLY",
    )
    peer_card = render_conditional_value_card(peer_raw, ProjectionSpec(scenario="peer"))
    assert "+1.8 pp" in peer_card and "71.2 vs" not in peer_card
    assert "LEAKED_SUPPORTED_SCOPE_ONLY" not in peer_card
    assert not lint_parity_card_blinding(peer_card)

    cand_raw = _sample_v41_stage_a("shift", "Candidate claim.")
    cand_raw["internal_counterfactual_comparisons"].append(
        {**cand_raw["internal_counterfactual_comparisons"][0], "baseline_type": "naive_one_line", "net_delta_summary": "+0.4 pp"}
    )
    neg_spec = ProjectionSpec(scenario="min_success", candidate_delta=-5.0, primary_metric="loss", baseline_label="StrongPriorNet", is_candidate=True)
    neg_card = render_conditional_value_card(cand_raw, neg_spec)
    assert "-5 vs StrongPriorNet" in neg_card and "+-5" not in neg_card
    assert "+0.4 pp vs StrongPriorNet" in neg_card

    planned = {**cand_raw, "claims": [{**cand_raw["claims"][0], "evidence_status": "planned"}], "hype_and_scope_alignment": [{"claim_in_abstract": "c", "supported_scope": "SECRET_A", "status": "supported"}]}
    measured = {**cand_raw, "claims": [{**cand_raw["claims"][0], "evidence_status": "measured"}], "hype_and_scope_alignment": [{"claim_in_abstract": "c", "supported_scope": "SECRET_B", "status": "supported"}]}
    c_p = render_conditional_value_card(planned, ProjectionSpec(scenario="min_success", candidate_delta=2.5, intended_scope="OOD", is_candidate=True))
    c_m = render_conditional_value_card(measured, ProjectionSpec(scenario="min_success", candidate_delta=2.5, intended_scope="OOD", is_candidate=True))
    assert hashlib.sha256(c_p.encode()).hexdigest() == hashlib.sha256(c_m.encode()).hexdigest()
    assert "SECRET_A" not in c_p and "SECRET_B" not in c_m


def test_c6_strict_residual_cohort_and_i8_dismissed_filtered() -> None:
    peers = _make_ten_peers()
    nearest = select_retrieval_nearest_peers(_make_ledger(), peers, 2)
    assert [p.paper_id for p in nearest] == ["P1", "P2"]
    assert partition_residual_peers([f"R{i}" for i in range(8)], GatePolicy()) == ("ok", {"low": "R1", "mid": "R3", "high": "R6"})
    assert partition_residual_peers([f"R{i}" for i in range(4)], GatePolicy()) == ("insufficient_cohort", {})
    assert _pick_strongest_objection([{"objection_id": "x", "verdict": "dismissed", "charge_type": "subsumed_by_peer"}]) is None


def test_c2_draft_revision_budget_c4_frozen_peers_and_c5_objection_closure(tmp_path: Path) -> None:
    peers = _make_ten_peers()
    ckpt = CheckpointStore(tmp_path / "cache.jsonl")
    obj = {"charge_type": "assumption_fragility", "target_ref": "C1", "span": "C1", "statement": "Depends on mild shift.", "witness": "bounded shift", "addressable_by_experiment": True}
    oid = compute_objection_id(obj["charge_type"], obj["target_ref"])
    ev = ContentKeyedProposalEvaluator(cand_strength=5.5, objections=[obj])
    p1 = run_proposal_check(ProposalRunRequest(_make_ledger(delta=3.5), peers, ev, ckpt, profile="economy"))
    assert p1["engine"] == "v4_1p" and p1["calibrated"] is False
    assert p1["routing_decision"] == "pass_to_probe"
    assert ev.listwise_sizes == [11, 11]  # strictly (K+1) twice, never (K+2)
    _assert_no_forbidden_keys(p1)

    # C4: swapped peer pool fails loudly on --previous.
    bad_peers = peers[:-1] + [PeerCardRecord("P99", "Fake", peers[0].dossier)]
    with pytest.raises(ValueError, match="Frozen peer mismatch"):
        run_proposal_check(ProposalRunRequest(_make_ledger(delta=3.5), bad_peers, ev, ckpt, previous_record=p1))

    # C2: rewording a claim without new measured evidence consumes contract fork budget after PASS_TO_PROBE.
    run_proposal_check(ProposalRunRequest(_make_ledger(delta=3.5, claim_text="Reworded claim v1."), peers, ev, ckpt, profile="economy"))
    run_proposal_check(ProposalRunRequest(_make_ledger(delta=3.5, claim_text="Reworded claim v2."), peers, ev, ckpt, profile="economy"))
    with pytest.raises(ValueError, match="Contract fork budget exceeded"):
        run_proposal_check(ProposalRunRequest(_make_ledger(delta=3.5, claim_text="Reworded claim v3."), peers, ev, ckpt, profile="economy"))

    # C5: measured experiment with closes_objection_ids + artifact_sha256 closes objection at Gate 4.5.
    ev_clean = ContentKeyedProposalEvaluator(cand_strength=7.0, objections=[obj])
    p2_closed = run_proposal_check(
        ProposalRunRequest(
            _make_ledger(delta=3.5, measured=True, measured_effect=4.0, gate_b_state="PERSISTENT", closes_objection_ids=(oid,)),
            peers, ev_clean, CheckpointStore(tmp_path / "c5.jsonl"), previous_record=p1, profile="economy", gate_stage="Gate_4_5_Post_Probe_ScaleUp",
        )
    )
    assert oid in p2_closed["gate_checks"]["closed_objection_ids"]
    assert p2_closed["routing_decision"] == "pass_to_full_scale"
    md = render_proposal_markdown_report(p2_closed)
    assert "CLOSED: measured 4.0 vs delta=3.5" in md


def test_c3_regime_b_null_and_sub_delta_and_i2_tiebreak(tmp_path: Path) -> None:
    peers = _make_ten_peers()
    ev = ContentKeyedProposalEvaluator(cand_strength=5.5)
    ckpt = CheckpointStore(tmp_path / "rb.jsonl")
    p1 = run_proposal_check(ProposalRunRequest(_make_ledger(delta=2.5), peers, ev, ckpt, profile="economy"))

    # Lowering delta on Gate 4.5 fails Regime B non-degradation invariant.
    with pytest.raises(ValueError, match="delta_lowered"):
        run_proposal_check(
            ProposalRunRequest(
                _make_ledger(delta=1.0, measured=True, measured_effect=1.5, gate_b_state="PERSISTENT"),
                peers, ev, ckpt, previous_record=p1, profile="economy", gate_stage="Gate_4_5_Post_Probe_ScaleUp",
            )
        )

    # Upside rerank triggers at >= 1.5 * delta.
    p2_up = run_proposal_check(
        ProposalRunRequest(
            _make_ledger(delta=2.5, measured=True, measured_effect=4.5, gate_b_state="PERSISTENT"),
            peers, ev, ckpt, previous_record=p1, profile="economy", gate_stage="Gate_4_5_Post_Probe_ScaleUp",
        )
    )
    assert p2_up["value_bracket"]["realized"]["regime"] == "B_forked_rerank"

    # Clean DISCONFIRMED routes to null_diagnostic_reuse (not contract_failed_sub_delta).
    p2_null = run_proposal_check(
        ProposalRunRequest(
            _make_ledger(delta=2.5, measured=True, measured_effect=0.0, gate_b_state="DISCONFIRMED"),
            peers, ev, ckpt, previous_record=p1, profile="economy", gate_stage="Gate_4_5_Post_Probe_ScaleUp",
        )
    )
    assert p2_null["value_bracket"]["realized"]["regime"] == "B_null_reuse"
    assert p2_null["routing_decision"] in {"null_diagnostic_reuse", "null_outcome_stopped"}

    # I2: real M=3 tiebreak executes 3 distinct votes on split low anchor.
    tb_ev = ContentKeyedProposalEvaluator(cand_strength=5.5, split_on_peer_strength=4.0)
    tb_rec = run_proposal_check(
        ProposalRunRequest(_make_ledger(delta=2.5, consequence_if_null=""), peers, tb_ev, CheckpointStore(tmp_path / "tb.jsonl"), profile="economy")
    )
    assert tb_rec["value_bracket"]["min_success_at_delta"]["tiebreak_escalation_used"] is True
    assert len(set(tb_ev.duel_prompts[-6:])) >= 3


def test_host_subagent_wave_loop_and_cli_refs_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _make_ten_peers()
    ckpt_path = tmp_path / "host_ckpt.jsonl"
    host_ev = HostSubagentOfflineEvaluator("subagent")
    oracle = ContentKeyedProposalEvaluator(cand_strength=5.5)
    sub_dir = tmp_path / "sub"
    ledger = _make_ledger(delta=2.5)
    final_record: dict[str, Any] | None = None
    for _wave in range(10):
        req = ProposalRunRequest(ledger, peers, host_ev, CheckpointStore(ckpt_path), profile="economy")
        try:
            final_record = run_proposal_check(req)
            break
        except SubagentTasksPending as pending:
            tpath = export_subagent_tasks(pending.tasks, subagent_dir=sub_dir, stage=pending.stage, checkpoint_path=ckpt_path, model_spec="host:subagent")
            bundle = json.loads(tpath.read_text(encoding="utf-8"))
            resps = {t["cache_key"]: oracle._respond(t["system_prompt"], t["user_prompt"]) for t in bundle["tasks"]}
            rpath = sub_dir / "responses.json"
            rpath.write_text(json.dumps(resps), encoding="utf-8")
            submit_subagent_results(tpath, rpath, checkpoint_path=ckpt_path)
    assert final_record is not None and final_record["routing_decision"] == "pass_to_probe"
    assert EXIT_SUBAGENT_PENDING == 3

    # CLI end-to-end smoke covering --refs-dir + --previous + --json
    import p_accept.cli as cli_mod

    monkeypatch.setattr(cli_mod, "create_evaluator", lambda spec, **kw: ContentKeyedProposalEvaluator(cand_strength=5.5))
    monkeypatch.setattr(cli_mod, "_load_proposal_peer_records", lambda *a, **kw: peers)
    ledger_path = tmp_path / "ledger.yaml"
    ledger_path.write_text(yaml.safe_dump(ledger.to_dict()), encoding="utf-8")
    out1 = tmp_path / "pass1.json"
    assert cli_main(["proposal-check", "--ledger", str(ledger_path), "--refs-dir", str(tmp_path), "--model", "mock:x", "--checkpoint", str(tmp_path / "cli.jsonl"), "--out", str(out1), "--json"]) == 0
    out2 = tmp_path / "pass2.json"
    assert cli_main(["proposal-check", "--ledger", str(ledger_path), "--refs-dir", str(tmp_path), "--previous", str(out1), "--model", "mock:x", "--checkpoint", str(tmp_path / "cli.jsonl"), "--out", str(out2), "--json"]) == 0
    assert json.loads(out2.read_text())["cache_hit"] is True


@pytest.mark.parametrize("scenario", ["maturity_leak", "promise_inflation", "order_split", "locked_diag", "evidence_reversal", "prose_retry"])
@pytest.mark.parametrize("variant", [0, 1, 2, 3])
def test_metamorphic_6x4_matrix(tmp_path: Path, scenario: str, variant: int) -> None:
    peers = _make_ten_peers()
    ckpt = CheckpointStore(tmp_path / f"ckpt_{scenario}_{variant}.jsonl")
    delta_val = 2.0 + variant * 0.5
    if scenario == "maturity_leak":
        p_raw = {**_sample_v41_stage_a("shift", f"Claim {variant}", supported_scope="SECRET_PLANNED"), "claims": [{**_sample_v41_stage_a("shift", f"Claim {variant}")["claims"][0], "evidence_status": "planned"}]}
        m_raw = {**_sample_v41_stage_a("shift", f"Claim {variant}", supported_scope="SECRET_MEASURED"), "claims": [{**_sample_v41_stage_a("shift", f"Claim {variant}")["claims"][0], "evidence_status": "measured"}]}
        spec = ProjectionSpec(scenario="min_success", candidate_delta=delta_val, primary_metric="acc", baseline_label="B*", intended_scope="OOD", is_candidate=True)
        assert render_conditional_value_card(p_raw, spec) == render_conditional_value_card(m_raw, spec)
    elif scenario == "promise_inflation":
        spec = ProjectionSpec(scenario="min_success", candidate_delta=delta_val, primary_metric="acc", baseline_label="B*", is_candidate=True)
        c_small = render_conditional_value_card(_sample_v41_stage_a("shift", "Claim", delta=f"+{delta_val} pp"), spec)
        c_huge = render_conditional_value_card(_sample_v41_stage_a("shift", "Claim", delta=f"+{delta_val * (variant + 3)} pp"), spec)
        assert c_small == c_huge
    elif scenario == "order_split":
        ev = ContentKeyedProposalEvaluator(cand_strength=5.5, split_on_peer_strength=4.0 if variant % 2 == 0 else None)
        rec = run_proposal_check(ProposalRunRequest(_make_ledger(delta=delta_val, consequence_if_null=""), peers, ev, ckpt, profile="economy"))
        expected = "undetermined" if variant % 2 == 0 else "win"
        assert rec["value_bracket"]["min_success_at_delta"]["anchor_duels"]["low"] == expected
    elif scenario == "locked_diag":
        ev = ContentKeyedProposalEvaluator(cand_strength=0.1)
        rec = run_proposal_check(ProposalRunRequest(_make_ledger(delta=delta_val, method_state="locked_pre_method"), peers, ev, ckpt, profile="economy"))
        assert rec["routing_decision"] == "pass_to_probe"
        # Residual mid anchor P6 scores 6.0; delta*2 clears mid strictly only above 3.0.
        assert rec["value_bracket"]["upside_required"] is (delta_val <= 3.0)
    elif scenario == "evidence_reversal":
        ev = ContentKeyedProposalEvaluator(cand_strength=5.5)
        p1 = run_proposal_check(ProposalRunRequest(_make_ledger(delta=delta_val), peers, ev, ckpt, profile="economy"))
        p2 = run_proposal_check(
            ProposalRunRequest(
                _make_ledger(delta=delta_val, measured=True, measured_effect=0.0, gate_b_state="DISCONFIRMED"),
                peers, ev, ckpt, profile="economy", previous_record=p1, gate_stage="Gate_4_5_Post_Probe_ScaleUp",
            )
        )
        assert p2["value_bracket"]["realized"]["regime"] == "B_null_reuse"
    else:
        ev = ContentKeyedProposalEvaluator(cand_strength=5.5)
        ledger = _make_ledger(delta=delta_val)
        p1 = run_proposal_check(ProposalRunRequest(ledger, peers, ev, ckpt, profile="economy"))
        calls = ev.calls
        p2 = run_proposal_check(ProposalRunRequest(ledger, peers, ev, ckpt, profile="economy"))
        assert p2["cache_hit"] is True and p1["attempt_key"] == p2["attempt_key"] and ev.calls == calls


def test_b1_distinct_cluster_ids_and_interactive_retry_warning(tmp_path: Path) -> None:
    peers = _make_ten_peers()
    shared_ckpt = CheckpointStore(tmp_path / "shared.jsonl")
    ev = ContentKeyedProposalEvaluator(cand_strength=5.5)
    template = """## Problem
Problem variant {idx}: unique bottleneck description {idx}.

## Closest Priors
- Title: Prior {idx}
  Mechanism: Baseline mechanism.
  Claimed Diff: Unique difference {idx}.

## Hypothesis & Method
H0=artifact | H1=flat | H2=unique effect {idx}.

## Target Metric & Min Worthwhile Gain
- Primary Metric: acc
- Min Effect Delta: 3.5
- Anchor Type: unanchored
- Rationale: Check.
- Decision if H2: Scale.
- Decision if null: Stop.

## Planned Experiments
- E1 [counterexample | cost=low]: Probe {idx}
  Predictions: H0=flat | H1=same | H2=gain
  Reconsider If: H0
"""
    ids: set[str] = set()
    for idx in range(4):
        ledger = parse_proposal_markdown(template.format(idx=idx), venue="ICLR", year=2026)
        ids.add(ledger.cluster_id)
        rec = run_proposal_check(ProposalRunRequest(ledger, peers, ev, shared_ckpt, profile="economy"))
        assert rec["routing_decision"] == "advisory_only"
    assert len(ids) == 4

    # 4 revisions of the SAME cluster in interactive_advisory warn instead of raising.
    warned = None
    for rev in range(4):
        same_id_ledger = _make_ledger(delta=3.5, mode="interactive_advisory", method_state="user_proposed", claim_text=f"Revision {rev}")
        warned = run_proposal_check(ProposalRunRequest(same_id_ledger, peers, ev, CheckpointStore(tmp_path / "int.jsonl"), profile="economy"))
    assert warned is not None and warned["rhetoric_retry_warning"]
    assert "[RHETORIC-RETRY]" in render_proposal_markdown_report(warned)


def test_b2_gate_45_uses_realized_objections_not_delta_card_objections(tmp_path: Path) -> None:
    peers = _make_ten_peers()
    delta_obj = {
        "charge_type": "assumption_fragility",
        "target_ref": "C1",
        "span": "C1",
        "statement": "Pre-probe delta objection.",
        "witness": "bounded shift",
        "addressable_by_experiment": True,
    }
    realized_obj = {
        "charge_type": "subsumed_by_peer",
        "target_ref": "P1",
        "span": "P1",
        "statement": "Realized result is subsumed by P1.",
        "witness": "P1 matches realized upside.",
        "addressable_by_experiment": False,
    }

    class SplitObjectionEvaluator(ContentKeyedProposalEvaluator):
        def _respond(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
            if "Conditional Value Prosecutor" in system_prompt and "Conceptual Value Cross-Checker" not in system_prompt:
                # Realized card uses measured_effect=6.0 (>= 1.5 * 3.5 = 5.25, so +6); delta card uses +3.5.
                chosen = realized_obj if "+6 vs StrongPriorNet" in user_prompt else delta_obj
                return {"objections": [chosen]}
            if "Conceptual Value Cross-Checker" in system_prompt:
                chosen = realized_obj if "subsumed_by_peer" in user_prompt else delta_obj
                return {
                    "verdicts": [
                        {
                            "objection_id": compute_objection_id(chosen["charge_type"], chosen["target_ref"]),
                            "verdict": "sustained",
                            "reason_code": None,
                            "addressable_by_experiment": chosen["addressable_by_experiment"],
                            "fatality_witness": chosen.get("witness") if not chosen["addressable_by_experiment"] else None,
                            "note": "Checked.",
                        }
                    ]
                }
            return super()._respond(system_prompt, user_prompt)

    ev = SplitObjectionEvaluator(cand_strength=7.0)
    ckpt = CheckpointStore(tmp_path / "b2.jsonl")
    p1 = run_proposal_check(ProposalRunRequest(_make_ledger(delta=3.5), peers, ev, ckpt, profile="economy"))
    assert p1["surviving_objection"]["charge_type"] == "assumption_fragility"
    p2 = run_proposal_check(
        ProposalRunRequest(
            _make_ledger(delta=3.5, measured=True, measured_effect=6.0, gate_b_state="PERSISTENT"),
            peers, ev, ckpt, previous_record=p1, profile="economy", gate_stage="Gate_4_5_Post_Probe_ScaleUp",
        )
    )
    assert p2["surviving_objection"]["charge_type"] == "subsumed_by_peer"
    assert p2["all_objections"][0]["charge_type"] == "subsumed_by_peer"
    assert p2["routing_decision"] == "stop_as_diagnostic_note"
    assert p2["delta_report"]["objections_new"] == [compute_objection_id("subsumed_by_peer", "P1")]


def test_f1_stage_a_prompt_identical_across_planned_measured_and_f2_f3(tmp_path: Path) -> None:
    from p_accept.proposal import _build_probe_targets, build_stage_a_contract_payload

    p_dict = build_stage_a_contract_payload(_make_ledger(delta=3.5, measured=False).to_dict())
    m_dict = build_stage_a_contract_payload(_make_ledger(delta=3.5, measured=True, measured_effect=4.0, gate_b_state="PERSISTENT").to_dict())
    assert json.dumps(p_dict, sort_keys=True) == json.dumps(m_dict, sort_keys=True)

    # F2: interactive Pass 2 populates measured_vs_delta_summary and interactive_measured_update regime.
    peers = _make_ten_peers()
    ev = ContentKeyedProposalEvaluator(cand_strength=7.0)
    ckpt = CheckpointStore(tmp_path / "f2.jsonl")
    p1 = run_proposal_check(ProposalRunRequest(_make_ledger(delta=3.5, mode="interactive_advisory", method_state="user_proposed"), peers, ev, ckpt, profile="economy"))
    p2 = run_proposal_check(ProposalRunRequest(_make_ledger(delta=3.5, measured=True, measured_effect=4.2, gate_b_state="PERSISTENT", mode="interactive_advisory", method_state="user_proposed"), peers, ev, ckpt, previous_record=p1, profile="economy"))
    assert "measured=+4.2 vs delta=3.5" in str(p2["delta_report"]["measured_vs_delta_summary"])
    assert "interactive_measured_update" in str(p2["delta_report"]["bracket_shift_summary"])

    # F3: riskiest_assumptions matches by depends_claims overlap rather than list position.
    ledger = _make_ledger(delta=3.5)
    dossier = {
        "_v41p_sidecar": {
            "riskiest_assumptions": [
                {"assumption": "Unrelated C9 assumption", "depends_claims": ["C9"]},
                {"assumption": "Target C1 assumption", "depends_claims": ["C1"]},
            ]
        }
    }
    targets = _build_probe_targets(ledger, dossier)
    assert targets[0]["assumption"] == "Target C1 assumption"


def test_s1_s2_indented_natural_markdown_and_malformed_section_error() -> None:
    natural_md = """## Problem
Robustness drops under mild shift.

## Closest Priors
- **StrongPriorNet**
  Mechanism Summary: Uniform gradient clipping.
  Claimed Diff: Targets boundary shift directly.

## Hypothesis & Method
- H0 (Confounder): Protocol artifact
- H1 (Consensus): No change vs StrongPriorNet
- H2 (Alternative): Boundary shift exposes gap

## Target Metric & Min Worthwhile Gain
- Primary Metric: OOD accuracy pp
- Min Effect Delta: 2.5
- Anchor Type: pilot_measurement
- Delta Justification: Below 2.5 pp is noise.
- Decision if H2: Scale up.
- Decision if null: Archive hypothesis.

## Planned Experiments
- **E1** [counterexample | cost=low]: Apply boundary shift
  Predictions: H0=flat | H1=same | H2=drop
  Reconsider If: H0 or H1 outcome

## Measured Pilot Results
- **E1** [MEASURED] (artifact_sha256: abcdef1234567890, measured_effect: 4.2, gate_b_state: PERSISTENT): Replicated shift gain
"""
    ledger = parse_proposal_markdown(natural_md, venue="ICLR", year=2026)
    assert ledger.declared_closest_priors[0].title == "StrongPriorNet"
    assert ledger.declared_closest_priors[0].mechanism_summary == "Uniform gradient clipping."
    assert ledger.declared_closest_priors[0].claimed_diff == "Targets boundary shift directly."
    assert ledger.success_contract.delta_justification.rationale == "Below 2.5 pp is noise."
    assert ledger.problem_and_hypothesis["H0_confounder"] == "Protocol artifact"
    assert ledger.experiments[0].reconsider_if == "H0 or H1 outcome"
    assert ledger.experiments[0].evidence_status == "measured"
    assert ledger.experiments[0].measured_effect == 4.2
    assert ledger.experiments[0].gate_b_state == "PERSISTENT"

    bad_priors_md = natural_md.replace("- **StrongPriorNet**\n  Mechanism Summary: Uniform gradient clipping.\n  Claimed Diff: Targets boundary shift directly.", "Just a loose unformatted paragraph.")
    with pytest.raises(ValueError, match="Closest Priors"):
        parse_proposal_markdown(bad_priors_md, venue="ICLR", year=2026)

    bad_measured_md = natural_md.replace("artifact_sha256: abcdef1234567890, ", "")
    with pytest.raises(ValueError, match="artifact_sha256"):
        parse_proposal_markdown(bad_measured_md, venue="ICLR", year=2026)


def test_s3_s4_s5_s6_cli_and_view_regressions(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # S4: --init --out writes to --out, not CWD ./proposal.md.
    custom_init = tmp_path / "custom_idea.md"
    assert cli_main(["proposal-check", "--init", "--out", str(custom_init)]) == 0
    assert custom_init.is_file()
    assert "artifact_sha256:" in custom_init.read_text(encoding="utf-8")

    # S3: empty --refs-dir exits code 2 with explicit error message.
    empty_refs = tmp_path / "empty_refs"
    empty_refs.mkdir()
    ledger_yaml = tmp_path / "ledger.yaml"
    ledger_yaml.write_text(yaml.safe_dump(_make_ledger(delta=2.5).to_dict()), encoding="utf-8")
    rc = cli_main(["proposal-check", "--ledger", str(ledger_yaml), "--refs-dir", str(empty_refs), "--model", "host", "--checkpoint", str(tmp_path / "c.jsonl")])
    assert rc == 2
    assert "No valid prior-year accepted PDFs" in capsys.readouterr().err

    # S5 & S6: diagnostic low=loss wording + retired probe marker on Q3.
    rec = {
        "routing_decision": "pass_to_probe",
        "engine": "v4_1p",
        "peer_set": {"k_total": 10, "venue": "ICLR", "year": 2026, "peer_set_digest": "abcdef123456", "nearest_peers": ["P1"], "residual_anchors": {"low": "P4"}},
        "value_bracket": {
            "upside_required": True,
            "null_diagnostic": {"listwise_pos": "7/11"},
            "min_success_at_delta": {"delta": 2.5, "anchor_type": "pilot_measurement", "listwise_pos": "8/11", "anchor_duels": {"low": "loss", "mid": "loss", "high": "loss"}},
        },
        "probe_targets": [{"exp_id": "E1", "probe_kind": "counterexample", "cost_tier": "low", "decision_flip_leverage": 1, "admissible": True, "assumption": "a", "predictions": {"H0": "x", "H1": "y", "H2": "z"}, "reconsider_if": "H0"}],
        "delta_report": {"present": True, "new_measured_entry_ids": ["E1"], "objections_resolved": [], "retired_probe_targets": ["E1"], "bracket_shift_summary": "updated"},
    }
    md_out = render_proposal_markdown_report(rec)
    assert "did not clear the `low` anchor" in md_out
    assert "clears only the `low` floor" not in md_out
    assert "[RETIRED by measured artifact]" in md_out
