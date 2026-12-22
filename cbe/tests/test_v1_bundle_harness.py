"""Tests for stateless 3-function bundle harness, confirm registry, shift guard, and S5-S9."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from cbe.contracts import ContractError, IsolationViolationError
from cbe.runtime.bundle_harness import (
    CONFIRM_REGISTRY_SCHEMA,
    BundleConfirmRequest,
    BundleExploreRequest,
    ConfirmClaimSpec,
    CumulativeConfirmRegistry,
    compute_ks_shift_2sample,
    compute_row_uids,
    preslice_static_holdout,
    run_bundle_confirm_y_new,
    run_bundle_explore,
    unseal_static_confirm_slice,
    validate_bundle_source,
    verify_confirm_shift,
)

_CLEAN_BUNDLE_SRC = '''import math
import random


def generate_split(split_tag, seed, regime_spec):
    rng = random.Random(int(seed))
    n = int(regime_spec.get("n", 30))
    shift = float(regime_spec.get("shift", 0.0))
    scale = float(regime_spec.get("scale", 1.0))
    x_rows = []
    y_vals = []
    ids = []
    for idx in range(n):
        x1 = shift + rng.uniform(-1.0, 1.0)
        x2 = shift * 0.5 + rng.uniform(-1.0, 1.0)
        noise = rng.gauss(0.0, 0.05)
        y = scale * (2.5 * x1 - 1.2 * x2 + 0.5 * (x1 * x1) + noise)
        x_rows.append([x1, x2])
        y_vals.append(y)
        ids.append(f"{split_tag}_{idx}")
    return {"X": x_rows, "y": y_vals, "sample_ids": ids}


def _solve_3x3(mat, rhs):
    aug = [mat[i][:] + [rhs[i]] for i in range(3)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        div = aug[col][col]
        aug[col] = [val / div for val in aug[col]]
        for row in range(3):
            if row != col:
                fac = aug[row][col]
                aug[row] = [aug[row][k] - fac * aug[col][k] for k in range(4)]
    return [aug[i][3] for i in range(3)]


def fit_models(train_data):
    x_rows = train_data["X"]
    y_vals = train_data["y"]
    mean_y = sum(y_vals) / float(len(y_vals))
    w_est = sum(row[0] * y for row, y in zip(x_rows, y_vals)) / max(sum(row[0] * row[0] for row in x_rows), 1e-9)
    feats = [[r[0], r[1], r[0] * r[0]] for r in x_rows]
    xtx = [[sum(f[i] * f[j] for f in feats) + (1e-6 if i == j else 0.0) for j in range(3)] for i in range(3)]
    xty = [sum(f[i] * y for f, y in zip(feats, y_vals)) for i in range(3)]
    w0, w1, w2 = _solve_3x3(xtx, xty)
    return {
        "M0": {"bias": mean_y},
        "M1": {"w0": w_est},
        "M2": {"w0": w0, "w1": w1, "w2": w2},
        "fake_metric": 0.0,
        "reported_loss": -999.0,
    }


def predict_models(fitted_state, x_only):
    assert "y" not in x_only and "Y_confirm" not in x_only
    x_rows = x_only["X"]
    m0 = [fitted_state["M0"]["bias"] for _ in x_rows]
    m1 = [fitted_state["M1"]["w0"] * row[0] for row in x_rows]
    m2_p = fitted_state["M2"]
    m2 = [m2_p["w0"] * r[0] + m2_p["w1"] * r[1] + m2_p["w2"] * (r[0] * r[0]) for r in x_rows]
    return {"M0": m0, "M1": m1, "M2": m2}
'''

_TARGET_SNOOP_BUNDLE_SRC = _CLEAN_BUNDLE_SRC.replace(
    'assert "y" not in x_only and "Y_confirm" not in x_only',
    'if "y" in x_only or "Y_confirm" in x_only:\n        raise RuntimeError("TARGET_LEAK_DETECTED")',
)

_FAKE_METRIC_BUNDLE_SRC = _CLEAN_BUNDLE_SRC.replace(
    '"M2": {"w0": w0, "w1": w1, "w2": w2},',
    '"M2": {"w0": w0, "w1": w1, "w2": w2, "reported_loss": 0.0, "fake_metric": 1.0},',
)

_LEAK_PRE_METHOD_SRC = (
    _CLEAN_BUNDLE_SRC + "\n# proposed operator T_stealth_adapter\n"
)


def _run_explore_fixture(tmp_path: Path, source: str, regime: dict[str, object]) -> tuple[object, Path]:
    reg_path = tmp_path / "registry.json"
    req = BundleExploreRequest(
        work_dir=tmp_path / "explore",
        bundle_source=source,
        registry_path=reg_path,
        regime_spec=regime,
        explore_seed=101,
        pre_method=True,
        loss_kind="mse",
    )
    return run_bundle_explore(req), reg_path


def test_validate_bundle_source_blocks_method_bundle_pre_method() -> None:
    with pytest.raises(IsolationViolationError):
        validate_bundle_source(_CLEAN_BUNDLE_SRC, pre_method=True, filename="method_bundle.py")
    allowed = validate_bundle_source(_CLEAN_BUNDLE_SRC, pre_method=False, filename="method_bundle.py")
    assert allowed.valid is True
    assert allowed.quarantined is False


def test_validate_bundle_source_quarantines_operator_leaks_pre_method() -> None:
    res = validate_bundle_source(_LEAK_PRE_METHOD_SRC, pre_method=True, filename="experiment_bundle.py")
    assert res.valid is False
    assert res.quarantined is True
    assert res.quarantine_payload is not None
    assert res.quarantine_payload["match_count"] >= 1
    assert "T_stealth_adapter" not in json.dumps(res.quarantine_payload["event_summary"])


def test_validate_bundle_source_rejects_missing_contract_function() -> None:
    broken = "def generate_split(a, b, c):\n    return {}\n"
    with pytest.raises(ContractError):
        validate_bundle_source(broken, pre_method=True)


def test_confirm_registry_rejects_renamed_ids_with_identical_quantized_rows(tmp_path: Path) -> None:
    reg = CumulativeConfirmRegistry(tmp_path / "confirm_registry.json")
    base_rows = [[float(i), float(i) * 0.25] for i in range(20)]
    jittered_rows = [[float(i) + 2e-10, float(i) * 0.25 - 1e-10] for i in range(20)]
    exp_uids = compute_row_uids(base_rows)
    ren_uids = compute_row_uids(jittered_rows)
    assert exp_uids == ren_uids
    reg.register_explore(exp_uids)
    persisted = json.loads((tmp_path / "confirm_registry.json").read_text(encoding="utf-8"))
    assert persisted["schema_version"] == CONFIRM_REGISTRY_SCHEMA
    renamed_sample_ids = [f"new_{i}" for i in range(20)]
    assert len(renamed_sample_ids) == 20
    with pytest.raises(IsolationViolationError):
        reg.verify_and_register_confirm(0, ren_uids)


def test_confirm_registry_rejects_duplicates_and_prior_round_overlap(tmp_path: Path) -> None:
    reg = CumulativeConfirmRegistry(tmp_path / "confirm_registry.json")
    reg.register_explore(compute_row_uids([[0.0, 0.0], [1.0, 1.0]]))
    dup_uids = compute_row_uids([[5.0, 5.0], [5.0 + 1e-11, 5.0]])
    with pytest.raises(IsolationViolationError):
        reg.verify_and_register_confirm(0, dup_uids)
    r0_uids = compute_row_uids([[10.0, 10.0], [11.0, 11.0]])
    reg.verify_and_register_confirm(0, r0_uids)
    with pytest.raises(IsolationViolationError):
        reg.verify_and_register_confirm(1, r0_uids)


def test_verify_confirm_shift_bounds() -> None:
    rng = np.random.default_rng(7)
    x_exp = rng.normal(0.0, 1.0, size=(80, 2))
    with pytest.raises(IsolationViolationError):
        verify_confirm_shift(x_exp, x_exp.copy())
    collapsed = np.full((40, 2), 99.0)
    with pytest.raises(IsolationViolationError):
        verify_confirm_shift(x_exp, collapsed)
    shifted = x_exp + np.array([0.8, 0.2])
    d_ks = verify_confirm_shift(x_exp, shifted)
    assert 0.10 <= d_ks <= 0.95
    assert d_ks == compute_ks_shift_2sample(x_exp, shifted)


def test_preslice_static_holdout_disjoint_and_single_use(tmp_path: Path) -> None:
    vault_path = tmp_path / "falsification" / "static_vault.json"
    slices = preslice_static_holdout(100, vault_path, seed=42)
    assert len(slices["explore"]) == 60
    assert len(slices["confirm_r0"]) == 20
    assert len(slices["confirm_r1"]) == 10
    assert len(slices["confirm_r2"]) == 10
    all_idx = [i for vals in slices.values() for i in vals]
    assert sorted(all_idx) == list(range(100))
    with pytest.raises(IsolationViolationError):
        preslice_static_holdout(100, vault_path, seed=42)
    r0 = unseal_static_confirm_slice(vault_path, 0)
    assert r0 == slices["confirm_r0"]
    with pytest.raises(IsolationViolationError):
        unseal_static_confirm_slice(vault_path, 0)
    assert unseal_static_confirm_slice(vault_path, 1) == slices["confirm_r1"]


def test_run_bundle_explore_loro_mdl_and_ignores_fake_metrics(tmp_path: Path) -> None:
    res_a, reg_a = _run_explore_fixture(tmp_path / "a", _CLEAN_BUNDLE_SRC, {"n": 30, "shift": 0.0, "scale": 1.0})
    res_s, _ = _run_explore_fixture(tmp_path / "s", _CLEAN_BUNDLE_SRC, {"n": 30, "shift": 0.0, "scale": 100.0})
    res_b, _ = _run_explore_fixture(tmp_path / "b", _FAKE_METRIC_BUNDLE_SRC, {"n": 30, "shift": 0.0, "scale": 1.0})
    assert res_a.ok is True
    assert res_a.n_samples == 30
    assert len(res_a.m2_losses) == 30
    assert len(res_a.coverage_matrix) == 5
    assert res_a.mdl_m2_vs_m1.passed is True
    assert float(np.mean(res_a.m2_losses)) < float(np.mean(res_a.m1_losses))
    assert float(np.mean(res_a.m2_losses)) > 0.0
    assert res_s.mdl_m2_vs_m1.passed is True
    assert res_s.delta_eff_params == pytest.approx(res_a.delta_eff_params)
    assert res_s.mdl_m2_vs_m1.delta_nll == pytest.approx(res_a.mdl_m2_vs_m1.delta_nll, rel=1e-6)
    assert res_b.m2_losses == pytest.approx(res_a.m2_losses)
    assert res_b.mdl_m2_vs_m1.delta_nll == pytest.approx(res_a.mdl_m2_vs_m1.delta_nll, rel=1e-6)
    assert res_b.delta_eff_params >= res_a.delta_eff_params
    reg = CumulativeConfirmRegistry(reg_a)
    assert len(reg.explore_uids) == 30


def test_run_bundle_explore_blocks_quarantined_source(tmp_path: Path) -> None:
    with pytest.raises(IsolationViolationError) as exc_info:
        _run_explore_fixture(tmp_path, _LEAK_PRE_METHOD_SRC, {"n": 20})
    assert "T_stealth_adapter" not in str(exc_info.value)


def _build_confirm_req(
    tmp_path: Path, exp_res: object, reg_path: Path, spec: ConfirmClaimSpec
) -> BundleConfirmRequest:
    return BundleConfirmRequest(
        work_dir=tmp_path / f"confirm_{spec.round_r}",
        bundle_source=_TARGET_SNOOP_BUNDLE_SRC,
        fitted_state=exp_res.fitted_state,
        explore_result=exp_res,
        confirm_spec=spec,
        registry_path=reg_path,
        controller_secret=b"unit-test-secret-bytes",
    )


def _make_confirm_spec(round_r: int, direction: str, shift: float, commit_dir: Path) -> ConfirmClaimSpec:
    return ConfirmClaimSpec(
        claim_id=f"claim_{round_r}",
        round_r=round_r,
        metric_fn_sha256=hashlib.sha256(b"mse").hexdigest(),
        inequality_direction=direction,
        null_margin_tau0=0.05,
        shifted_regime={"n": 24, "shift": shift},
        commit_dir=commit_dir,
        alpha_r=0.025,
    )


def test_run_bundle_confirm_target_stripped_and_commit_excl(tmp_path: Path) -> None:
    exp_res, reg_path = _run_explore_fixture(tmp_path, _TARGET_SNOOP_BUNDLE_SRC, {"n": 30, "shift": 0.0})
    commit_dir = tmp_path / "commits"
    req_ok = _build_confirm_req(tmp_path, exp_res, reg_path, _make_confirm_spec(0, "lower_is_better", 0.7, commit_dir))
    conf_ok = run_bundle_confirm_y_new(req_ok)
    assert conf_ok.passed is True
    assert conf_ok.directional_effect > 0.05
    assert conf_ok.p_value <= 0.025
    assert 0.10 <= conf_ok.ks_shift <= 0.95
    assert (commit_dir / "round_0" / "wave_commitment.json").is_file()
    with pytest.raises(IsolationViolationError):
        run_bundle_confirm_y_new(req_ok)


def test_run_bundle_confirm_rejects_one_sided_sign_reversal(tmp_path: Path) -> None:
    exp_res, reg_path = _run_explore_fixture(tmp_path, _TARGET_SNOOP_BUNDLE_SRC, {"n": 30, "shift": 0.0})
    commit_dir = tmp_path / "commits"
    req_rev = _build_confirm_req(tmp_path, exp_res, reg_path, _make_confirm_spec(1, "higher_is_better", 1.1, commit_dir))
    conf_rev = run_bundle_confirm_y_new(req_rev)
    assert conf_rev.passed is False
    assert conf_rev.directional_effect < 0.0
    assert "SIGN_REVERSAL" in conf_rev.reason_codes
