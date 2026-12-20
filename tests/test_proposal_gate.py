"""Unit tests covering every branch of pure proposal_gate.py policy and invariants."""

from __future__ import annotations

from p_accept.proposal_gate import (
    AttemptKeyParts,
    Gate15Input,
    Gate45Input,
    GatePolicy,
    RegimeBCheckInput,
    apply_policy,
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


def test_attempt_key_and_policy_digest_are_canonical() -> None:
    base = AttemptKeyParts("CL-1", "Gate_1_5_Pre_Probe", "c1", "m1", "ctx1")
    assert compute_attempt_key(base) == compute_attempt_key(base)
    for field_name in ("cluster_id", "gate_stage", "registered_contract_digest", "measured_evidence_digest", "evaluation_context_digest"):
        mutated = AttemptKeyParts(**{**base.__dict__, field_name: "changed"})
        assert compute_attempt_key(mutated) != compute_attempt_key(base)
    assert compute_policy_digest(GatePolicy()) != compute_policy_digest(GatePolicy(regime_b_upside_multiplier=2.0))
    assert compute_objection_id("subsumed_by_peer", "C1") == compute_objection_id("SUBSUMED_BY_PEER", "c1")


def test_probe_admission_rejects_seed_only_and_non_diverging() -> None:
    rows = check_probe_admission(
        [
            {"exp_id": "E1", "intervention": "change random seeds only", "predictions": {"H0": "a", "H1": "b", "H2": "c"}},
            {"exp_id": "E2", "intervention": "ablate attention norm", "predictions": {"H0": "same", "H1": "same", "H2": "same"}},
            {"exp_id": "E3", "intervention": "shift boundary regime", "predictions": {"H0": "flat", "H1": "small", "H2": "drop"}},
        ],
        delta=2.0,
    )
    assert [r["admissible"] for r in rows] == [False, False, True]
    assert rows[0]["seed_only_rejected"] is True


def test_method_state_guard_enforces_three_state_enum() -> None:
    locked = {
        "method": {"state": "locked_pre_method"},
        "claims": [{"id": "C1", "statement": "We propose a new architecture to fix bias."}],
        "problem_and_hypothesis": {"research_question": "q", "H2_alternative": "h"},
    }
    assert check_method_state_guard(locked)
    assert not check_method_state_guard({**locked, "method": {"state": "user_proposed"}})
    assert not check_method_state_guard({**locked, "method": {"state": "unlocked_verified"}})


def test_gate_1_5_diagnostic_bypass_kill_tiebreak_and_weak_rank() -> None:
    policy = GatePolicy()
    unwitnessed = Gate15Input(
        min_success_duels={"low": "win", "mid": "loss", "high": "loss"},
        nearest_peer_duels=["win", "win"],
        admissible_discriminating_probe=True,
        cohort_status="ok",
        consequential_diagnostic={"passed": False},
        objections=[{"verdict": "sustained", "addressable_by_experiment": False, "fatality_witness": ""}],
    )
    assert decide_gate_1_5(unwitnessed, policy).decision == "PASS_TO_PROBE"

    witnessed = Gate15Input(
        **{**unwitnessed.__dict__, "objections": [{"verdict": "sustained", "addressable_by_experiment": False, "fatality_witness": "Subsumed by Peer_P1."}]},
    )
    assert decide_gate_1_5(witnessed, policy).decision == "KILL"

    diag_split = Gate15Input(
        min_success_duels={"low": "undetermined", "mid": "loss", "high": "loss"},
        nearest_peer_duels=["loss", "loss"],
        admissible_discriminating_probe=True,
        cohort_status="ok",
        consequential_diagnostic={"passed": True},
    )
    diag_dec = decide_gate_1_5(diag_split, policy)
    assert diag_dec.decision == "PASS_TO_PROBE" and diag_dec.upside_required is True
    assert diag_dec.probe_cap_at_min_delta == "stop_as_diagnostic_note"

    weak_rank = Gate15Input(
        min_success_duels={"low": "loss", "mid": "loss", "high": "loss"},
        nearest_peer_duels=["win", "loss"],
        admissible_discriminating_probe=True,
        cohort_status="ok",
        consequential_diagnostic={"passed": False},
    )
    assert decide_gate_1_5(weak_rank, policy).hold_reason == "HOLD_WEAK_RANK"

    split_base = Gate15Input(**{**weak_rank.__dict__, "min_success_duels": {"low": "undetermined", "mid": "loss", "high": "loss"}, "probe_cost_tier": "high"})
    assert decide_gate_1_5(split_base, policy).decision == "ESCALATE_TIEBREAK"
    split_high = Gate15Input(**{**split_base.__dict__, "tiebreak_escalation_used": True, "tiebreak_clears_low": False})
    assert decide_gate_1_5(split_high, policy).hold_reason == "HOLD_SPLIT_HIGH_COST"
    split_low = Gate15Input(**{**split_high.__dict__, "probe_cost_tier": "low"})
    assert decide_gate_1_5(split_low, policy).decision == "PASS_TO_PROBE"
    assert decide_gate_1_5(Gate15Input(**{**split_base.__dict__, "admissible_discriminating_probe": False}), policy).hold_reason == "HOLD_FIX_PROBE"
    assert decide_gate_1_5(Gate15Input(**{**split_base.__dict__, "cohort_status": "insufficient_cohort"}), policy).hold_reason == "HOLD_EXPAND_COHORT"


def test_gate_4_5_null_routing_sub_delta_and_all_seven_conditions() -> None:
    policy = GatePolicy()
    passing = Gate45Input(
        gate_b_state="PERSISTENT",
        replication_passed=True,
        measured_effect=3.0,
        contract_delta=2.5,
        realized_mid_outcome="win",
        objections=[],
        h_filter_fatal_contradictions=[],
        unresolved_claim_ids_at_probe_scale=("C2",),
        mdl_gain=0.4,
        y_new_verified=True,
    )
    assert decide_gate_4_5(passing, policy).decision == "PASS_TO_FULL_SCALE"
    assert decide_gate_4_5(Gate45Input(**{**passing.__dict__, "gate_b_state": "AMBIGUOUS"}), policy).decision == "HOLD"
    # Clean DISCONFIRMED/RESOLVED route before sub-delta checks (C3 fix).
    null_ok = decide_gate_4_5(Gate45Input(**{**passing.__dict__, "gate_b_state": "DISCONFIRMED", "measured_effect": 0.0, "null_diagnostic_passed_gate15": True}), policy)
    assert null_ok.decision == "STOP_DIAGNOSTIC" and null_ok.reason == "null_diagnostic_reuse"
    null_stop = decide_gate_4_5(Gate45Input(**{**passing.__dict__, "gate_b_state": "RESOLVED", "measured_effect": 0.0, "null_diagnostic_passed_gate15": False}), policy)
    assert null_stop.decision == "STOP_DIAGNOSTIC" and null_stop.reason == "null_outcome_stopped"
    # Mediocre positive gain strictly below delta fails contract.
    assert decide_gate_4_5(Gate45Input(**{**passing.__dict__, "measured_effect": 1.2}), policy).reason == "contract_failed_sub_delta"
    assert "realized_did_not_clear_mid" in decide_gate_4_5(Gate45Input(**{**passing.__dict__, "realized_mid_outcome": "undetermined"}), policy).failed_conditions
    assert "nearest_peer_subsumption_or_trivial" in decide_gate_4_5(
        Gate45Input(**{**passing.__dict__, "objections": [{"objection_id": "o1", "verdict": "sustained", "charge_type": "subsumed_by_peer", "addressable_by_experiment": False}]}),
        policy,
    ).failed_conditions
    assert "h_filter_thesis_fatal" in decide_gate_4_5(Gate45Input(**{**passing.__dict__, "h_filter_fatal_contradictions": ["Q1"]}), policy).failed_conditions
    assert decide_gate_4_5(Gate45Input(**{**passing.__dict__, "unresolved_claim_ids_at_probe_scale": ()}), policy).reason == "stop_as_diagnostic_note"
    assert "toy_guard_mdl_failed" in decide_gate_4_5(Gate45Input(**{**passing.__dict__, "mdl_gain": 0.0}), policy).failed_conditions


def test_regime_b_invariants_and_apply_policy_recomputes() -> None:
    parent = {
        "problem_and_hypothesis": {"intended_scope": "ImageNet and OOD"},
        "success_contract": {"primary_metric": "acc_pp", "min_effect_delta": 2.5},
        "experiments": [{"exp_id": "E1", "artifact_sha256": "aaa11111"}],
    }
    bad_child = {
        "problem_and_hypothesis": {"intended_scope": "CIFAR only"},
        "success_contract": {"primary_metric": "f1", "min_effect_delta": 1.0},
        "experiments": [{"exp_id": "E1", "probe_kind": "y_new", "evidence_status": "measured", "artifact_sha256": "aaa11111"}],
    }
    res = check_regime_b_invariants(RegimeBCheckInput(parent, bad_child, "PERSISTENT", null_diagnostic_passed_gate15=True))
    assert not res["valid"]
    assert {"primary_metric_changed", "delta_lowered", "scope_narrowing_missing_fresh_y_new"} == set(res["violations"])
    assert res["null_diagnostic_reuse_allowed"] is False

    # apply_policy genuinely re-evaluates GatePolicy instead of echoing routing_decision (I1 fix).
    rec = {
        "mode": "cbe_gate",
        "gate_stage": "Gate_1_5_Pre_Probe",
        "routing_decision": "archive_verified_witness",
        "peer_set": {"cohort_status": "ok"},
        "value_bracket": {
            "exploratory_no_delta": False,
            "min_success_at_delta": {"anchor_duels": {"low": "win", "mid": "win", "high": "loss"}, "nearest_peer_duels": []},
        },
        "probe_targets": [{"admissible": True, "cost_tier": "low"}],
        "gate_checks": {"consequential_diagnostic": {"passed": False}},
        "all_objections": [],
    }
    assert apply_policy(rec, GatePolicy(mode="cbe_gate")).routing_decision == "pass_to_probe"
    assert apply_policy({**rec, "mode": "interactive_advisory"}, GatePolicy(mode="cbe_gate")).routing_decision == "advisory_only"


def test_lints_and_consequential_diagnostic() -> None:
    diag = check_consequential_diagnostic(
        {
            "problem_and_hypothesis": {"H0_confounder": "bug", "H1_consensus": "flat", "H2_alternative": "shift"},
            "success_contract": {"decision_consequence_if_H2": "scale", "decision_consequence_if_null": "stop"},
        },
        [{"admissible": True}],
    )
    assert diag["passed"] is True
    assert lint_pass1_open_comparisons(
        {"internal_counterfactual_comparisons": [{"claim_id": "C1", "proposed_value": "0.9"}], "causal_replacement_ablations": [{"claim_id": "C1", "status": "supported"}]},
        {"claims": [{"id": "C1", "evidence_status": "planned"}]},
    )
    assert lint_parity_card_blinding("This planned result is +2.5 ± 0.3 across 5 seeds Table 1.")
    assert not lint_parity_card_blinding('- conditional_effect_if_valid: "acc: +2.5 vs Baseline"')
