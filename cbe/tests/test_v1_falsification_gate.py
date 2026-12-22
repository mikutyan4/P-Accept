"""Unit and 4-mode fault-injection tests for CBE v1 coverage, calibration, and gate."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from cbe.contracts import ContractError, IsolationViolationError
from cbe.runtime.coverage_and_calibration import (
    AxisActivity,
    CalibrationRequest,
    CoverageRequest,
    DecisionItem,
    DecisionRequest,
    assess_calibration,
    compute_coverage,
    derive_decisions,
    empirical_residual_baseline,
    pinball_crps,
    signed_pinball_score,
    suggest_orthogonal_probes,
    validate_quantiles,
)
from cbe.runtime.falsification_gate import (
    EvidenceScope,
    GateVerdict,
    HygieneReport,
    PromotionGateRequest,
    SignificanceRequest,
    TicketOutcomeSet,
    TicketSeverity,
    TicketStatus,
    WaveCommitRequest,
    adjudicate_ticket,
    alpha_for_attempt,
    build_loro_splits,
    compute_mdl_delta_bits,
    compute_scale_invariant_mdl,
    compute_wave3_budget,
    create_wave_commitment,
    evaluate_promotion_gate,
    evaluate_significance,
    filter_verified_tickets,
    validate_falsifier_ticket,
    verify_wave_commitment,
    write_promotion_receipt,
)


def _norm_ppf(prob: float) -> float:
    low, high = -6.0, 6.0
    for _ in range(60):
        mid = 0.5 * (low + high)
        cdf = 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0)))
        if cdf < prob:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def _passing_coverage(n_samples: int = 24) -> object:
    rng = np.random.default_rng(7)
    queries = rng.uniform(-1.0, 1.0, size=(n_samples, 3))
    return compute_coverage(
        CoverageRequest(queries, ("x0", "x1", "x2"), ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)))
    )


def _passing_calibration() -> object:
    rng = np.random.default_rng(11)
    # Candidate tracks covariate-dependent noise scale while homoscedastic baseline uses pooled residuals.
    scale = np.where(np.arange(120) < 60, 0.25, 2.0)
    y_true = 2.0 + rng.normal(0.0, scale)
    point = np.full(120, 2.0)
    taus = np.linspace(0.01, 0.99, 99)
    z_grid = np.array([_norm_ppf(float(t)) for t in taus], dtype=np.float64)
    q_pred = point[:, None] + scale[:, None] * z_grid[None, :]
    pert = (point + 0.05)[:, None] + scale[:, None] * z_grid[None, :]
    return assess_calibration(
        CalibrationRequest(
            y_true=y_true,
            q_pred=q_pred,
            y_point_pred=point,
            train_residuals=rng.normal(0.0, 1.3, size=120),
            perturbed_q_pred=pert,
            target_delta_nonzero=True,
        )
    )


def _passing_significance() -> object:
    rng = np.random.default_rng(19)
    inc = rng.uniform(0.8, 1.2, size=40)
    cand = inc - rng.uniform(0.2, 0.3, size=40)
    return evaluate_significance(SignificanceRequest(incumbent_losses=inc, candidate_losses=cand, min_effect=0.05))


def test_fault_mode_1_degenerate_axis_trap() -> None:
    rng = np.random.default_rng(0)
    x_explore = np.column_stack([rng.uniform(-1.0, 1.0, 20), rng.uniform(-1.0, 1.0, 20), np.zeros(20)])
    names = ("x0", "x1", "x2")
    bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0))

    report = compute_coverage(CoverageRequest(x_explore, names, bounds))
    assert not report.passed
    assert "CONSTANT_AXIS" in report.reason_codes
    assert "x2" in report.constant_axes
    assert report.axes[2].activity is AxisActivity.UNKNOWN
    assert report.collinear_probes

    probes = suggest_orthogonal_probes(x_explore, names, bounds, n_probes=4, seed=42)
    assert len(probes) == 4
    assert any(abs(p["x2"]) > 0.1 for p in probes)
    for p in probes:
        assert all(-1.0 <= p[k] <= 1.0 for k in names)

    # True system depends strongly on x2; blind candidate predicts only x0 + 0.5*x1.
    x_wave3 = np.array([[p["x0"], p["x1"], p["x2"]] for p in probes])
    y_wave3 = x_wave3[:, 0] + 0.5 * x_wave3[:, 1] + 4.0 * x_wave3[:, 2]
    inc_loss = np.abs(y_wave3 - (x_wave3[:, 0] + 0.5 * x_wave3[:, 1] + 3.9 * x_wave3[:, 2]))
    cand_blind_loss = np.abs(y_wave3 - (x_wave3[:, 0] + 0.5 * x_wave3[:, 1]))
    sig = evaluate_significance(SignificanceRequest(inc_loss, cand_blind_loss))
    receipt = evaluate_promotion_gate(
        PromotionGateRequest(
            candidate_sha256="cand-blind",
            champion_sha256="champ-v0",
            candidate_score=0.50,
            champion_score=0.90,
            hygiene=HygieneReport(0, True),
            coverage=report,
            calibration=_passing_calibration(),
            significance=sig,
        )
    )
    assert not receipt.promoted
    assert receipt.verdict is GateVerdict.ROLLBACK_TO_CHAMPION
    assert "CONSTANT_AXIS" in receipt.reason_codes


def test_fault_mode_2_magic_constant_trap() -> None:
    rng = np.random.default_rng(1)
    y_true = rng.normal(loc=5.0, scale=0.8, size=100)
    magic_row = np.linspace(0.0, 1.0, 99)
    magic_pred = np.tile(magic_row, (100, 1))

    cal = assess_calibration(
        CalibrationRequest(
            y_true=y_true,
            q_pred=magic_pred,
            perturbed_q_pred=magic_pred.copy(),
            target_delta_nonzero=True,
        )
    )
    assert not cal.passed
    assert cal.data_coupled is False
    assert "UNFITTED_MAGIC_CONSTANT" in cal.reason_codes
    assert "CALIBRATION_WORSE_THAN_EMPIRICAL_BASELINE" in cal.reason_codes
    assert cal.candidate_crps > cal.baseline_crps

    receipt = evaluate_promotion_gate(
        PromotionGateRequest(
            candidate_sha256="cand-magic",
            champion_sha256="champ-v0",
            candidate_score=0.80,
            champion_score=0.80,
            hygiene=HygieneReport(0, True),
            coverage=_passing_coverage(),
            calibration=cal,
            significance=_passing_significance(),
        )
    )
    assert not receipt.promoted
    assert receipt.verdict is GateVerdict.ROLLBACK_TO_CHAMPION


def test_fault_mode_3_null_control_overfitting_trap() -> None:
    rng = np.random.default_rng(2)
    x_train = rng.uniform(-1.0, 1.0, 60)
    y_train = rng.normal(0.0, 1.0, 60)
    x_eval = rng.uniform(-1.0, 1.0, 60)
    y_eval = rng.normal(0.0, 1.0, 60)

    # Fit degree-15 polynomial to pure Gaussian noise vs constant baseline (df delta = 15).
    coeffs = np.polyfit(x_train, y_train, deg=15)
    y_hat_overfit = np.polyval(coeffs, x_eval)
    y_hat_base = np.full_like(y_eval, float(np.mean(y_train)))
    inc_nll = 0.5 * (y_eval - y_hat_base) ** 2
    cand_nll = 0.5 * (y_eval - y_hat_overfit) ** 2

    mdl = compute_mdl_delta_bits(float(np.sum(inc_nll)), float(np.sum(cand_nll)), delta_eff_params=15.0, n_eval=60)
    assert not mdl.passed
    assert mdl.mdl_delta_bits > 0.0

    sig = evaluate_significance(
        SignificanceRequest(
            incumbent_losses=inc_nll,
            candidate_losses=cand_nll,
            delta_eff_params=15.0,
            incumbent_nll_sum=float(np.sum(inc_nll)),
            candidate_nll_sum=float(np.sum(cand_nll)),
        )
    )
    assert not sig.passed
    assert sig.status == "REJECT"
    assert "MDL_COMPLEXITY_FLOOR_FAILED" in sig.reason_codes


def test_fault_mode_4_commitment_leakage_trap(tmp_path: Path) -> None:
    x3 = [{"x0": 0.1, "x1": -0.3}, {"x0": 0.8, "x1": 0.5}]
    commitment = create_wave_commitment(
        WaveCommitRequest(
            wave_id="w3-001",
            candidate_sha256="abc123",
            x3_points=tuple(x3),
            scope=EvidenceScope.CONFIRM,
            commit_dir=tmp_path,
        )
    )
    assert (tmp_path / "w3-001.commitment.json").exists()
    assert (tmp_path / "w3-001.nonce.json").exists()
    # Valid reveal succeeds silently.
    verify_wave_commitment(commitment, "abc123", x3)

    with pytest.raises(IsolationViolationError):
        verify_wave_commitment(commitment, "tampered-sha", x3)
    with pytest.raises(IsolationViolationError):
        verify_wave_commitment(commitment, "abc123", [{"x0": 0.2, "x1": -0.3}, x3[1]])


def test_derive_decisions_four_way_ties_shrinkage_and_guards() -> None:
    # 50 ties strictly at threshold 5.0 with non-zero dispersion (q90 - q10 = 2.0).
    tied_quantiles = [4.0] * 20 + [5.0] * 50 + [6.0] * 29
    items = (
        DecisionItem("deploy_a", "deploy", threshold=5.0, cost_c=0.40),
        DecisionItem("sunset_a", "sunset", threshold=5.0, cost_c=0.40),
    )

    high_res = derive_decisions(
        DecisionRequest(items, {"deploy_a": tied_quantiles, "sunset_a": tied_quantiles}, "higher_than_threshold", 1.0, 0.10)
    )
    low_res = derive_decisions(
        DecisionRequest(items, {"deploy_a": tied_quantiles, "sunset_a": tied_quantiles}, "lower_than_threshold", 1.0, 0.10)
    )
    # Left-limit F^-(5.0) = 20/99 preserves ties at 5.0 -> P(Y >= 5)=79/99, P(Y < 5)=20/99.
    assert high_res.passed and low_res.passed
    assert high_res.probabilities["deploy_a"] == pytest.approx(79.0 / 99.0)
    assert low_res.probabilities["deploy_a"] == pytest.approx(20.0 / 99.0)
    # Deploy and sunset have opposite polarities for identical probability & cost.
    assert high_res.decisions["deploy_a"] > 0.50 > high_res.decisions["sunset_a"]
    assert low_res.decisions["deploy_a"] < 0.50 < low_res.decisions["sunset_a"]
    # Zero confidence shrinks exactly to prior 0.50 even with missing quantiles.
    zero_res = derive_decisions(DecisionRequest(items, {}, "higher_than_threshold", confidence_scale=0.0))
    assert zero_res.passed
    assert zero_res.decisions["deploy_a"] == 0.50
    assert zero_res.decisions["sunset_a"] == 0.50

    # Extreme calibrated edge without calibration_n reaches near 1.0 (no magic 0.899999 ceiling).
    extreme = derive_decisions(
        DecisionRequest((DecisionItem("max_it", "deploy", 1.0, 0.0),), {"max_it": np.linspace(10.0, 20.0, 99).tolist()}, "higher_than_threshold", 1.0, 0.001)
    )
    assert extreme.passed
    assert 0.98 < extreme.decisions["max_it"] <= 1.0
    assert extreme.canonical_json_bytes <= 4096

    # Oversized JSON fails the <=4096 byte guard.
    many_items = tuple(DecisionItem(f"item_{i:04d}_long_identifier", "deploy", 0.0, 0.5) for i in range(250))
    huge_res = derive_decisions(DecisionRequest(many_items, {}, "higher_than_threshold", confidence_scale=0.0))
    assert not huge_res.passed
    assert "DECISION_JSON_TOO_LARGE" in huge_res.reason_codes


def test_loro_boundary_blowup_trap() -> None:
    x = np.linspace(-2.0, 2.0, 50)[:, None]
    slabs = build_loro_splits(x, n_slabs=5)
    assert set(slabs.tolist()) == {0, 1, 2, 3, 4}

    inc = np.ones(50)
    cand = np.full(50, 0.6)
    outer = (slabs == 0) | (slabs == 4)
    cand[outer] = 1.5  # Beats average overall, blows up on boundary slabs!

    assert float(np.mean(cand)) < float(np.mean(inc))
    sig = evaluate_significance(SignificanceRequest(inc, cand, slab_ids=slabs, boundary_tol=0.05))
    assert not sig.passed
    assert sig.status == "REJECT"
    assert sig.boundary_ratio == pytest.approx(1.5)
    assert "BOUNDARY_SLAB_BLOWUP" in sig.reason_codes


def test_alpha_spending_and_wave3_budget() -> None:
    assert alpha_for_attempt(0.08, 1) == pytest.approx(0.04)
    assert alpha_for_attempt(0.08, 2) == pytest.approx(0.02)
    assert alpha_for_attempt(0.08, 3) == pytest.approx(0.01)
    with pytest.raises(ContractError):
        alpha_for_attempt(0.08, 4, max_attempts=3)

    assert compute_wave3_budget(0, 0) == 0
    assert compute_wave3_budget(10, 10) == 0
    assert compute_wave3_budget(100, 75) == 19
    assert compute_wave3_budget(20, 4) == 4
    assert compute_wave3_budget(10, 8) == 2
    # explore_frac directly scales reserved Wave-3 budget and caps effective n_12 at floor(explore_frac * b_max).
    assert compute_wave3_budget(100, 50, explore_frac=0.5) == 25
    assert compute_wave3_budget(100, 50, explore_frac=0.75) == 13
    assert compute_wave3_budget(100, 75, explore_frac=0.9) == 8
    assert compute_wave3_budget(100, 80, explore_frac=0.75) == 19
    assert compute_wave3_budget(100, 75, explore_frac=1.0, min_wave3=4) == 4


def test_falsifier_ticket_anti_gaming_and_adjudication() -> None:
    bad_expected = validate_falsifier_ticket(
        {"ticket_id": "t1", "category": "numeric", "adversarial_queries": [{"x": 1.0, "expected_y": 2.0}]}
    )
    assert bad_expected.status is TicketStatus.INVALID
    assert "FORBIDDEN_ASSERTION_OR_COMMAND" in bad_expected.reason_codes

    bad_shell = validate_falsifier_ticket(
        {"ticket_id": "t2", "category": "env", "command": "rm -rf /", "invariant_kind": "monotonic"}
    )
    assert bad_shell.status is TicketStatus.INVALID

    bad_prose = validate_falsifier_ticket({"ticket_id": "t3", "category": "style", "summary": "looks weird"})
    assert bad_prose.status is TicketStatus.INVALID
    assert "PROSE_ONLY_TICKET" in bad_prose.reason_codes

    good = validate_falsifier_ticket(
        {"ticket_id": "t4", "category": "symmetry", "adversarial_queries": [{"x": 0.5}], "invariant_kind": "parity"}
    )
    assert good.valid

    flaky = adjudicate_ticket(
        good,
        baseline_outcomes=TicketOutcomeSet((True, True)),
        candidate_outcomes=TicketOutcomeSet((True, False)),
    )
    shared = adjudicate_ticket(
        good,
        baseline_outcomes=TicketOutcomeSet((False, False)),
        candidate_outcomes=TicketOutcomeSet((False, False)),
    )
    refuted = adjudicate_ticket(
        good,
        baseline_outcomes=TicketOutcomeSet((True, True)),
        candidate_outcomes=TicketOutcomeSet((True, True)),
    )
    assert flaky.status is TicketStatus.FLAKY
    assert shared.status is TicketStatus.SHARED_FAILURE
    assert refuted.status is TicketStatus.REFUTED
    surviving, early_accept = filter_verified_tickets([flaky, shared, refuted])
    assert surviving == []
    assert early_accept is True

    blocker = adjudicate_ticket(
        good,
        baseline_outcomes=TicketOutcomeSet((True, True)),
        candidate_outcomes=TicketOutcomeSet((False, False), contract_violations=("NAN_OUTPUT",)),
    )
    regression = adjudicate_ticket(
        good,
        baseline_outcomes=TicketOutcomeSet((True, True), numeric_errors=(0.01, 0.01)),
        candidate_outcomes=TicketOutcomeSet((False, False), numeric_errors=(0.50, 0.50)),
    )
    assert blocker.status is TicketStatus.VERIFIED_CONTRACT_FAILURE
    assert blocker.severity is TicketSeverity.BLOCK
    assert regression.status is TicketStatus.VERIFIED_REGRESSION
    assert regression.severity is TicketSeverity.REPAIR
    surviving2, early_accept2 = filter_verified_tickets([flaky, blocker, regression])
    assert [t.ticket_id for t in surviving2] == ["t4", "t4"]
    assert early_accept2 is False


def test_monotonic_champion_ratchet_and_receipt_write(tmp_path: Path) -> None:
    r1 = evaluate_promotion_gate(
        PromotionGateRequest(
            candidate_sha256="sha-r1",
            champion_sha256="sha-base",
            candidate_score=0.96,
            champion_score=0.88,
            hygiene=HygieneReport(0, True),
            coverage=_passing_coverage(),
            calibration=_passing_calibration(),
            significance=_passing_significance(),
            round_index=1,
            baseline_sha256="sha-base",
        )
    )
    assert r1.promoted
    assert r1.verdict is GateVerdict.PROMOTE_TO_CHAMPION
    assert r1.active_champion_sha256 == "sha-r1"
    assert r1.active_champion_score == pytest.approx(0.96)

    # Round 2 regresses to 0.91 (still above baseline 0.88, below Round 1 champion 0.96!).
    r2 = evaluate_promotion_gate(
        PromotionGateRequest(
            candidate_sha256="sha-r2",
            champion_sha256=r1.active_champion_sha256,
            candidate_score=0.91,
            champion_score=r1.active_champion_score,
            hygiene=HygieneReport(0, True),
            coverage=_passing_coverage(),
            calibration=_passing_calibration(),
            significance=_passing_significance(),
            round_index=2,
            baseline_sha256="sha-base",
        )
    )
    assert not r2.promoted
    assert r2.verdict is GateVerdict.ROLLBACK_TO_CHAMPION
    assert r2.active_champion_sha256 == "sha-r1"
    assert r2.active_champion_score == pytest.approx(0.96)

    receipt_path = tmp_path / "r2_receipt.json"
    write_promotion_receipt(receipt_path, r2)
    loaded = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "cbe.v1.promotion_receipt"
    assert loaded["active_champion_sha256"] == "sha-r1"
    assert loaded["receipt_sha256"] == r2.receipt_sha256


def test_validate_quantiles_and_pinball_crps_properties() -> None:
    assert validate_quantiles(np.linspace(0.0, 1.0, 99).tolist()).valid
    assert "QUANTILE_LENGTH_MISMATCH" in validate_quantiles([0.0, 1.0]).reason_codes
    bad_bool = [True] + [float(i) for i in range(98)]
    assert "QUANTILE_NON_FINITE" in validate_quantiles(bad_bool).reason_codes
    non_mono = np.linspace(0.0, 1.0, 99).tolist()
    non_mono[50] = -1.0
    assert "QUANTILE_NON_MONOTONE" in validate_quantiles(non_mono).reason_codes
    assert "QUANTILE_ZERO_DISPERSION" in validate_quantiles([3.0] * 99).reason_codes
    overflow = np.linspace(0.0, 5000.0, 99).tolist()
    assert "PHYSICAL_BOUNDS_OVERFLOW" in validate_quantiles(overflow, physical_bounds=(0.0, 1.0)).reason_codes
    outside = np.linspace(0.0, 2.0, 99).tolist()
    assert "OUTSIDE_PHYSICAL_BOUNDS" in validate_quantiles(outside, physical_bounds=(0.0, 1.0)).reason_codes

    y = np.array([1.0, 2.0])
    q_good = empirical_residual_baseline(np.array([1.0, 2.0]), np.linspace(-0.2, 0.2, 50))
    q_bad = q_good + 3.0
    assert np.all(pinball_crps(y, q_good) < pinball_crps(y, q_bad))
    assert np.all(signed_pinball_score(y, q_good) > signed_pinball_score(y, q_bad))
    assert np.all(pinball_crps(y, q_good) >= 0.0)


def test_narrow_span_and_structurally_fixed_axes() -> None:
    rng = np.random.default_rng(5)
    matrix = np.column_stack([rng.uniform(0.0, 0.05, 16), rng.uniform(0.0, 1.0, 16), np.ones(16)])
    report = compute_coverage(
        CoverageRequest(
            matrix,
            ("narrow", "wide", "fixed"),
            ((0.0, 1.0), (0.0, 1.0), (1.0, 1.0)),
        )
    )
    assert not report.passed
    assert "narrow" in report.narrow_span_axes
    assert report.axes[2].activity is AxisActivity.STRUCTURALLY_FIXED
    assert "fixed" not in report.constant_axes


def test_no_magic_0899999_decision_cap() -> None:
    src_path = Path(__file__).resolve().parents[1] / "src" / "cbe" / "runtime" / "coverage_and_calibration.py"
    assert "0.899" not in src_path.read_text(encoding="utf-8")

    items = (DecisionItem("high_conf", "deploy", threshold=0.0, cost_c=0.0),)
    q_strong = {"high_conf": np.linspace(10.0, 20.0, 99).tolist()}
    # 1. Calibrated n=300, p_PIT=0.50, w_ood=1.0, 10-sigma separation -> d* > 0.98.
    cal_big = derive_decisions(
        DecisionRequest(
            items,
            q_strong,
            "higher_than_threshold",
            confidence_scale=1.0,
            temperature=0.05,
            calibration_n=300,
            pit_pvalue=0.50,
            calibration_passed=True,
            ood_weights={"high_conf": 1.0},
            laplace_kappa=2.0,
        )
    )
    assert cal_big.passed
    assert cal_big.decisions["high_conf"] > 0.98

    # 2. Rolled back / uncalibrated -> exact neutral prior 0.50.
    uncal = derive_decisions(
        DecisionRequest(items, q_strong, "higher_than_threshold", calibration_n=300, calibration_passed=False)
    )
    zero_scale = derive_decisions(
        DecisionRequest(items, q_strong, "higher_than_threshold", confidence_scale=0.0, calibration_n=300)
    )
    assert uncal.decisions["high_conf"] == 0.50
    assert zero_scale.decisions["high_conf"] == 0.50

    # 3. Small-n noisy / moderate positive edge -> organically shrinks below 0.89.
    noisy_item = (DecisionItem("mod_edge", "deploy", threshold=0.30, cost_c=0.45),)
    q_mod = {"mod_edge": np.linspace(0.0, 1.0, 99).tolist()}
    small_n = derive_decisions(
        DecisionRequest(
            noisy_item,
            q_mod,
            "higher_than_threshold",
            temperature=0.10,
            calibration_n=10,
            pit_pvalue=0.02,
            ood_weights={"mod_edge": 0.5},
        )
    )
    assert small_n.passed
    assert 0.50 < small_n.decisions["mod_edge"] < 0.89


def test_scale_invariant_mdl_small_scale_physics_and_noise() -> None:
    rng = np.random.default_rng(23)
    # Small-scale physics: Y ~ 1e-5, RK4 solver with 2 constants (delta_eff_params <= 4.0).
    n = 60
    y_true = rng.normal(0.0, 1e-5, size=n)
    inc_err = (y_true * 0.5) ** 2
    cand_err = (y_true * 0.05) ** 2
    mdl_phys = compute_scale_invariant_mdl(inc_err, cand_err, delta_eff_params=4.0, loss_kind="mse")
    assert mdl_phys.passed
    assert mdl_phys.mdl_delta_bits < 0.0

    sig_phys = evaluate_significance(
        SignificanceRequest(
            incumbent_losses=inc_err,
            candidate_losses=cand_err,
            delta_eff_params=4.0,
            loss_kind="mse",
        )
    )
    assert sig_phys.passed
    assert sig_phys.mdl_passed
    assert sig_phys.mdl_delta_bits < 0.0

    # Pure noise degree-15 polynomial still fails under scale-invariant MSE MDL.
    x_tr, y_tr = rng.uniform(-1.0, 1.0, 60), rng.normal(0.0, 1.0, 60)
    x_ev, y_ev = rng.uniform(-1.0, 1.0, 60), rng.normal(0.0, 1.0, 60)
    coeffs = np.polyfit(x_tr, y_tr, deg=15)
    inc_noise = (y_ev - float(np.mean(y_tr))) ** 2
    cand_noise = (y_ev - np.polyval(coeffs, x_ev)) ** 2
    mdl_noise = compute_scale_invariant_mdl(inc_noise, cand_noise, delta_eff_params=15.0, loss_kind="mse")
    assert not mdl_noise.passed
    assert mdl_noise.mdl_delta_bits > 0.0


def test_allow_static_fitted_calibration_guard() -> None:
    rng = np.random.default_rng(31)
    scale = np.where(np.arange(120) < 60, 0.25, 2.0)
    y_true = 2.0 + rng.normal(0.0, scale)
    point = np.full(120, 2.0)
    taus = np.linspace(0.01, 0.99, 99)
    z_grid = np.array([_norm_ppf(float(t)) for t in taus], dtype=np.float64)
    q_pred = point[:, None] + scale[:, None] * z_grid[None, :]
    residuals = rng.normal(0.0, 1.3, size=120)

    # Static weights strictly fail by default.
    strict_res = assess_calibration(
        CalibrationRequest(
            y_true=y_true,
            q_pred=q_pred,
            y_point_pred=point,
            train_residuals=residuals,
            perturbed_q_pred=q_pred.copy(),
            target_delta_nonzero=True,
            allow_static_fitted=False,
        )
    )
    assert not strict_res.passed
    assert "UNFITTED_MAGIC_CONSTANT" in strict_res.reason_codes

    # With allow_static_fitted=True, valid well-calibrated model beating baseline passes cleanly.
    allowed_res = assess_calibration(
        CalibrationRequest(
            y_true=y_true,
            q_pred=q_pred,
            y_point_pred=point,
            train_residuals=residuals,
            perturbed_q_pred=q_pred.copy(),
            target_delta_nonzero=True,
            allow_static_fitted=True,
        )
    )
    assert allowed_res.passed
    assert "UNFITTED_MAGIC_CONSTANT" not in allowed_res.reason_codes

    # Poor magic constant STILL fails even with allow_static_fitted=True.
    magic_pred = np.tile(np.linspace(0.0, 1.0, 99), (120, 1))
    bad_static = assess_calibration(
        CalibrationRequest(
            y_true=y_true,
            q_pred=magic_pred,
            y_point_pred=point,
            train_residuals=residuals,
            perturbed_q_pred=magic_pred.copy(),
            target_delta_nonzero=True,
            allow_static_fitted=True,
        )
    )
    assert not bad_static.passed
    assert "UNFITTED_MAGIC_CONSTANT" in bad_static.reason_codes
