"""Check the published Astra fit without downloading PDFs or calling a model."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from p_accept.adjusted import ASTRA, ASTRA_PROFILE, AcceptanceProfile, apply_adjustment, profile_for_run
from p_accept.calibration import PriorAdjustedCalibrator, classify_positioning, predict_fused_with_ci
from p_accept.cli import DEFAULT_WEIGHTS_PW_JSON, DEFAULT_WEIGHTS_V2_JSON, lookup_venue_params
from p_accept.ranking import ComparativeRankResult

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_published_scores_follow_the_manifest(monkeypatch):
    folder = ROOT / "results" / "astra"
    manifest = read(folder / "cohort.json")
    cohort = [r for group in manifest.values() for r in group]
    for key in ("paper_id", "arxiv_id", "pdf_sha256"):
        assert len({r[key] for r in cohort}) == len(cohort)
    test = {r["paper_id"]: r["tier"] for r in manifest["test"]}
    refs = {r["paper_id"] for r in manifest["refs"] if r["tier"] in {"poster", "spotlight", "oral"}}
    oral = {r["paper_id"] for r in manifest["oral"] if r["tier"] == "oral"}
    features = read(folder / "iclr2025.json")
    assert features["model"] == ASTRA
    rows = features["rows"]
    assert len(rows) == len(test) == 96
    assert (len(refs), len(oral)) == (152, 96)
    assert {r["paper_id"]: r["tier"] for r in rows} == test
    for r in rows:
        assert r["y_accept"] == int(r["tier"] != "reject")
        assert len(set(r["ref_ids"])) == 10 and set(r["ref_ids"]) <= refs
        assert len(set(r["oral_ids"])) == 3 and set(r["oral_ids"]) <= oral
        margins = np.array(r["oral_margins"])
        assert margins.shape == (3, 2)
        assert np.isin(abs(margins), [1, 2, 3]).all()
        expected = ((margins > 0).mean() + (margins.mean() + 3) / 6) / 2
        assert r["oral_raw"] == pytest.approx(expected)

    monkeypatch.syspath_prepend(str(ROOT))
    from experiments import fit_astra
    fitted = fit_astra.fit(rows)
    published = AcceptanceProfile.load(ASTRA_PROFILE)
    assert fitted.model == published.model == ASTRA
    assert published.n_decisions == len(rows)
    assert published.n_accepted == sum(r["y_accept"] for r in rows)
    assert fitted.slope == pytest.approx(published.slope, abs=1e-5)
    assert fitted.intercept == pytest.approx(published.intercept, abs=1e-5)
    np.testing.assert_allclose(fitted.accepted_distribution, published.accepted_distribution)
    validation = read(folder / "validation.json")
    predictions = fit_astra.cross_fit(rows)
    recalculated = fit_astra.assess(predictions)
    assert len(validation["oof"]) == len(rows)
    for subset in ("all", "gated"):
        expected_tiers = validation["oral_vs_poster"][subset]
        actual_tiers = recalculated["oral_vs_poster"][subset]
        for key in expected_tiers["scores"]:
            assert actual_tiers["scores"][key]["auc"] == pytest.approx(expected_tiers["scores"][key]["auc"])
        assert actual_tiers["oral_minus_original"]["ci95"] == pytest.approx(expected_tiers["oral_minus_original"]["ci95"])
    for expected, r in zip(validation["oof"], predictions):
        assert r["paper_id"] == expected["paper_id"] and r["fold"] == expected["fold"]
        assert r["gated"] == expected["gated"]
        for key in ("first_oof", "adjusted_oof", "fixed_median_oof", "percentile_oof"):
            assert r[key] == pytest.approx(expected[key], abs=1e-5)
    for key, series in validation["weighted_metrics"]["all"].items():
        assert recalculated["weighted_metrics"]["all"][key]["brier"] == pytest.approx(series["brier"], abs=1e-5)


def test_all_first_scores_reproduce_with_the_original_frozen_weights():
    rows = read(ROOT / "results" / "astra" / "iclr2025.json")["rows"]
    ranker = PriorAdjustedCalibrator.load(DEFAULT_WEIGHTS_V2_JSON)
    pairwise = PriorAdjustedCalibrator.load(DEFAULT_WEIGHTS_PW_JSON)
    prior, noise, reviewers = lookup_venue_params("ICLR", 2025)
    for r in rows:
        assert len(set(r["first_anchor_ids"])) == 3
        assert set(r["first_anchor_ids"]) <= set(r["ref_ids"])
        assert r["overall_percentile"] == pytest.approx(r["first_features"]["r_overall"])
        margins = np.array(r["first_margins"])
        assert margins.shape == (3, 2) and np.isin(abs(margins), [1, 2, 3]).all()
        assert (margins > 0).mean() == pytest.approx(r["first_win_rate"])
        # Point estimates are deterministic. We need no simulated uncertainty here.
        original = predict_fused_with_ci(
            ranker, pairwise, r["first_features"],
            {"pw_win_rate": (margins > 0).mean(), "pw_margin_mean": margins.mean()},
            venue_accept_rate=prior, venue_noise_ratio=noise, venue_n_reviewers=reviewers,
            recency_logit_offset=0.0, n_mc=1,
        )
        for key in ("p_single_shot", "p_oracle"):
            assert original[key] == pytest.approx(r[key])
        before_veto = classify_positioning(original["p_oracle"], prior, p_single_shot=original["p_single_shot"])
        if not r["positioning"]["veto_capped"]:
            assert r["positioning"]["tier_key"] == before_veto["tier_key"]
        else:
            assert before_veto["tier_key"] in {"accept", "strong_accept"}
            assert r["positioning"]["tier_key"] in {"borderline_accept", "accept"}


def test_disjoint_panel_sensitivity_reproduces(monkeypatch):
    folder = ROOT / "results" / "astra"
    monkeypatch.syspath_prepend(str(ROOT))
    from experiments.astra_stability import assess_stability
    records = read(folder / "stability.json")
    features = read(folder / "iclr2025.json")
    manifest = read(folder / "cohort.json")
    eligible = {r["paper_id"] for r in manifest["oral"] if r["tier"] == "oral"}
    assert records["model"] == features["model"] == ASTRA
    recomputed = assess_stability(features["rows"], records["rows"], eligible)
    for key in ("eligible", "paired"):
        assert recomputed[key] == records["summary"][key]
    for key, changes in recomputed["absolute_change"].items():
        assert changes == pytest.approx(records["summary"]["absolute_change"][key], abs=1e-5)


def test_held_out_example_reproduces_both_estimates():
    p = read(ROOT / "examples" / "example_report_astra_Kinetix.json")
    cohort = read(ROOT / "results" / "astra" / "cohort.json")
    assert all(r["paper_id"] != p["candidate_source"]["paper_id"] for group in cohort.values() for r in group)
    rank = ComparativeRankResult(**p["ranking"])
    cal = p["calibration"]
    noise = p["venue_noise_info"]
    original = predict_fused_with_ci(
        PriorAdjustedCalibrator.load(DEFAULT_WEIGHTS_V2_JSON),
        PriorAdjustedCalibrator.load(DEFAULT_WEIGHTS_PW_JSON),
        rank.feature_dict_v2(), p["pairwise"], venue_accept_rate=cal["venue_accept_rate"],
        venue_noise_ratio=noise["noise_ratio_v"], venue_n_reviewers=noise["n_reviewers"],
        recency_logit_offset=0.0, k_refs=rank.k_refs, perm_std_overall=rank.perm_std_overall,
    )
    for key in ("p_accept", "p_single_shot", "p_oracle"):
        assert cal[key] == pytest.approx(original[key])
    panel = p["oral_comparison"]
    assert panel["status"] == "scored" and cal["adjustment"]["oral_used"]
    assert cal["adjustment"]["experimental"] and cal["adjustment"]["method"] == "accepted_midrank"
    assert len({r["paper_id"] for r in p["reference_pool"] + panel["references"]}) == 13
    assert {r["tier"] for r in panel["references"]} == {"oral"}
    unadjusted = deepcopy(original)
    results = deepcopy(panel)
    profile = profile_for_run(SimpleNamespace(model=ASTRA), p)
    assert profile == AcceptanceProfile.load(ASTRA_PROFILE)
    apply_adjustment(unadjusted, results, profile)
    for key in ("p_first_committee", "p_accept_adjusted"):
        assert unadjusted[key] == pytest.approx(cal[key])
    assert results["accepted_percentile"] == pytest.approx(panel["accepted_percentile"])
