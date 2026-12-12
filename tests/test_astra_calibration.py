"""Offline regression tests for the blinded, stratified Astra calibration."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from p_accept.adjusted import adjusted_probability
from p_accept.calibration import classify_positioning


@pytest.fixture
def calibration(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments import fit_astra
    return fit_astra


@pytest.fixture
def rows():
    result = []
    for i in range(8):
        for j, tier in enumerate(("reject", "poster", "spotlight", "oral")):
            p = 0.08 + (i + 2 * j) * 0.055
            result.append({
                "paper_id": f"paper-{i}-{j}", "tier": tier, "y_accept": int(j > 0),
                "oral_raw": (i + 2 * j) / 14, "p_single_shot": p,
                "overall_percentile": i / 7, "first_win_rate": j / 3,
                "oral_margins": [[1, 1], [-1, 1], [-1, -1]],
                "positioning": classify_positioning(p, 0.317),
            })
    return result


def test_corrects_oversampling_and_uses_only_accepted_controls(calibration, rows):
    w = calibration.population_weights(rows)
    assert w.mean() == pytest.approx(1)
    assert np.average([r["y_accept"] for r in rows], weights=w) == pytest.approx(calibration.PRIOR)
    for tier, n in calibration.COUNTS.items():
        actual = sum(weight for weight, r in zip(w, rows) if r["tier"] == tier)
        assert actual / w.sum() == pytest.approx(calibration.PRIOR * n / sum(calibration.COUNTS.values()))
    profile = calibration.fit(rows)
    assert (profile.n_decisions, profile.n_accepted) == (32, 24)
    assert profile.slope > 0
    for r in rows:
        if r["tier"] == "reject":
            r["oral_raw"] = 1
    assert calibration.fit(rows) == profile


def test_every_prediction_excludes_its_fold_from_both_transforms(calibration, rows):
    scored = calibration.cross_fit(rows)
    assert {r["fold"] for r in scored} == set(range(4))
    for fold in range(4):
        training = [r for r in scored if r["fold"] != fold]
        profile = calibration.fit(training)
        assert profile.n_decisions == 24
        for row in scored:
            if row["fold"] != fold:
                continue
            pct = profile.percentile(row["oral_raw"])
            first, adjusted = adjusted_probability(
                row["p_single_shot"], calibration.PRIOR,
                profile=profile, quality=pct if row["gated"] else None,
            )
            assert row["percentile_oof"] == pytest.approx(pct)
            assert row["first_oof"] == pytest.approx(first)
            assert row["adjusted_oof"] == pytest.approx(adjusted)
            if not row["gated"]:
                assert row["adjusted_oof"] == row["first_oof"] == row["fixed_median_oof"]

    # Changing every other paper in a held-out fold cannot affect its first row.
    changed = deepcopy(rows)
    for i, r in enumerate(scored):
        if i and r["fold"] == scored[0]["fold"]:
            changed[i].update(p_single_shot=0.99, oral_raw=0.0)
    assert calibration.cross_fit(changed)[0] == scored[0]


def test_brier_deltas_reproduce_and_no_gate_is_supported(calibration, rows):
    report = calibration.assess(calibration.cross_fit(rows))
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    metrics = report["weighted_metrics"]["all"]
    assert metrics["venue_prior"]["observed_rate"] == pytest.approx(calibration.PRIOR)
    assert metrics["venue_prior"]["brier"] == pytest.approx(calibration.PRIOR * (1 - calibration.PRIOR))
    assert report["oral_swap_agreement"] == pytest.approx(2 / 3)
    assert report["saturation"]["sweep"]["distinct_oral_scores"] > 1
    for key, delta in report["adjusted_minus_baseline_brier"].items():
        assert delta["difference"] == pytest.approx(metrics["adjusted_oof"]["brier"] - metrics[key]["brier"])
        assert delta["ci95"][0] <= delta["difference"] <= delta["ci95"][1]
    for row in rows:
        row["positioning"] = classify_positioning(0.15, calibration.PRIOR)
    report = calibration.assess(calibration.cross_fit(rows))
    assert report["weighted_metrics"]["gated"] is None
    assert report["standing"]["gated_accepted"]["oral_vs_other_auc"]["oral_raw"] is None
    assert report["adjusted_minus_baseline_brier"]["first_oof"]["difference"] == 0


def test_refuse_corrupt_inputs(calibration, rows):
    with pytest.raises(ValueError, match="Duplicate"):
        calibration.cross_fit([*rows, rows[0]])
    with pytest.raises(ValueError, match="four members"):
        calibration.cross_fit(rows[:8])
    for field, value in (("tier", "withdrawn"), ("y_accept", 1), ("p_single_shot", 0), ("oral_raw", np.nan)):
        with pytest.raises(ValueError):
            calibration.fit([rows[0] | {field: value}, *rows[1:]])


def test_plot_uses_the_fitted_model(tmp_path, calibration, rows):
    figure = tmp_path / "forecast.png"
    calibration.plot_curves(calibration.fit(rows), figure)
    assert figure.read_bytes().startswith(b"\x89PNG")
