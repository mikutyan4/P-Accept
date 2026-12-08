"""Unit tests for Plackett-Luce aggregation, calibration math, and prior-odds shift."""

from __future__ import annotations

import numpy as np

from p_accept.calibration import (
    FEATURE_COLUMNS,
    PriorAdjustedCalibrator,
    expected_calibration_error,
)
from p_accept.ranking import fit_plackett_luce


def test_plackett_luce_recovers_ordering() -> None:
    # Item 0 always beats 1, 2, 3; item 3 always last
    rankings = [
        [0, 1, 2, 3],
        [0, 2, 1, 3],
        [0, 1, 2, 3],
        [0, 1, 3, 2],
    ]
    theta = fit_plackett_luce(rankings, n_items=4)
    assert abs(np.mean(theta)) < 1e-6
    assert theta[0] > theta[1] > theta[2] > theta[3]


def test_prior_adjusted_calibrator_respects_venue_prior_shift(tmp_path) -> None:
    rng = np.random.default_rng(123)
    n = 400
    # Synthetic signal correlated with acceptance
    latent = rng.normal(0, 1, size=n)
    probs_true = 1.0 / (1.0 + np.exp(-(1.8 * latent - 0.8)))
    y = (rng.uniform(0, 1, size=n) < probs_true).astype(int)

    # Construct 7 peer-anchored features
    X = np.column_stack(
        [
            np.clip(0.5 + 0.2 * latent + rng.normal(0, 0.1, n), 0, 1)
            for _ in range(5)
        ]
        + [latent + rng.normal(0, 0.3, n), latent + rng.normal(0, 0.3, n)]
    )

    cal = PriorAdjustedCalibrator.fit(X, y, FEATURE_COLUMNS, n_boot=50, seed=42)
    p_same = cal.predict_proba(X, venue_accept_rate=cal.train_prevalence)
    assert abs(np.mean(p_same) - cal.train_prevalence) < 0.03
    assert expected_calibration_error(y, p_same) < 0.08

    # Lower venue acceptance rate must strictly lower predicted probabilities
    p_strict = cal.predict_proba(X, venue_accept_rate=0.18)
    p_lenient = cal.predict_proba(X, venue_accept_rate=0.45)
    assert np.all(p_strict < p_same)
    assert np.all(p_lenient > p_same)

    # Save & reload round-trip
    out_path = tmp_path / "weights.json"
    cal.save(out_path)
    cal2 = PriorAdjustedCalibrator.load(out_path)
    np.testing.assert_allclose(
        cal.predict_proba(X, venue_accept_rate=0.20),
        cal2.predict_proba(X, venue_accept_rate=0.20),
        atol=1e-9,
    )

    # Uncertainty interval sanity check
    feat = {c: float(X[0, i]) for i, c in enumerate(FEATURE_COLUMNS)}
    pred_ci = cal.predict_with_ci(feat, venue_accept_rate=0.20, k_refs=10, perm_std_overall=0.05)
    assert 0.0 <= pred_ci["ci_low"] <= pred_ci["p_accept"] <= pred_ci["ci_high"] <= 1.0


def test_arbuzov_venue_noise_gamma_and_lookup() -> None:
    from p_accept.cli import DEFAULT_WEIGHTS_V2_JSON, lookup_venue_params

    pi23, v23, m23 = lookup_venue_params("ICLR", year=2023)
    pi25, v25, m25 = lookup_venue_params("ICLR", year=2025)
    pi27, v27, m27 = lookup_venue_params("ICLR", year=2027)
    pi_isca, v_isca, m_isca = lookup_venue_params("ISCA", year=2026)

    assert 0.30 <= pi23 <= 0.34 and v23 == 2.73 and m23 == 3.8
    assert 0.30 <= pi25 <= 0.33 and v25 > v23
    assert v27 > v25 and m27 < m25
    assert 0.19 <= pi_isca <= 0.23 and v_isca < v23 and m_isca > m23

    cal = PriorAdjustedCalibrator.load(DEFAULT_WEIGHTS_V2_JSON)
    assert abs(cal.venue_noise_gamma(v23, m23) - 1.0) < 1e-6
    assert cal.venue_noise_gamma(v27, m27) < cal.venue_noise_gamma(v25, m25) < 1.0
    assert cal.venue_noise_gamma(v_isca, m_isca) > 1.05


def test_shipped_v25_weights_and_fused_pairwise_ci() -> None:
    from p_accept.calibration import FEATURE_COLUMNS_V2, predict_fused_with_ci
    from p_accept.cli import DEFAULT_WEIGHTS_PW_JSON, DEFAULT_WEIGHTS_V2_JSON

    cal_lw = PriorAdjustedCalibrator.load(DEFAULT_WEIGHTS_V2_JSON)
    cal_pw = PriorAdjustedCalibrator.load(DEFAULT_WEIGHTS_PW_JSON)
    assert tuple(cal_lw.feature_names) == FEATURE_COLUMNS_V2
    assert tuple(cal_pw.feature_names) == ("pw_win_rate", "pw_margin_mean")
    assert all(w >= 0.0 for w in cal_lw.weights)
    assert all(w >= 0.0 for w in cal_pw.weights)

    strong_lw = {
        "r_overall": 0.90,
        "r_novelty": 0.90,
        "r_methodology": 0.85,
        "r_experiments": 0.85,
        "r_veto_resistance": 0.90,
        "r_min_core": 0.85,
        "pl_margin": 1.8,
        "rel_score_z": 1.5,
        "champion_delta": 0.25,
    }
    weak_lw = {
        "r_overall": 0.10,
        "r_novelty": 0.10,
        "r_methodology": 0.15,
        "r_experiments": 0.10,
        "r_veto_resistance": 0.10,
        "r_min_core": 0.10,
        "pl_margin": -2.2,
        "rel_score_z": -1.6,
        "champion_delta": -0.25,
    }
    pred_hi = predict_fused_with_ci(
        cal_lw,
        cal_pw,
        strong_lw,
        {"pw_win_rate": 1.0, "pw_margin_mean": 2.0},
        venue_accept_rate=0.21,
        venue_noise_ratio=2.0,
        venue_n_reviewers=5.0,
        alpha_pw=0.35,
        n_mc=300,
    )
    pred_lo = predict_fused_with_ci(
        cal_lw,
        cal_pw,
        weak_lw,
        {"pw_win_rate": 0.0, "pw_margin_mean": -2.0},
        venue_accept_rate=0.21,
        venue_noise_ratio=2.0,
        venue_n_reviewers=5.0,
        alpha_pw=0.35,
        n_mc=300,
    )
    assert 0.0 <= pred_hi["ci_low"] <= pred_hi["p_accept"] <= pred_hi["ci_high"] <= 1.0
    assert pred_hi["p_accept"] > pred_lo["p_accept"] + 0.35


def test_head_tail_excerpt_and_anchor_selection() -> None:
    from p_accept.cli import _select_pairwise_anchors
    from p_accept.ranking import _head_tail_excerpt

    long_txt = "# [Paper_01]\n" + ("A" * 15000) + ("M" * 20000) + ("Z" * 16000)
    ex = _head_tail_excerpt(long_txt, head_chars=11000, tail_chars=14000)
    assert not ex.startswith("# [Paper_01]")
    assert ex.startswith("A" * 50)
    assert ex.endswith("Z" * 50)
    assert "omitted for uniform budget" in ex

    ordered = [f"ref_{i:02d}" for i in range(1, 11)]
    bmap = {k: f"text {k}" for k in ordered}
    anchors = _select_pairwise_anchors(ordered, bmap, n_anchors=3)
    assert [k for k, _ in anchors] == ["ref_02", "ref_05", "ref_08"]

    # Small K=3 still returns all 3 distinct anchors
    anchors_small = _select_pairwise_anchors(ordered[:3], {k: bmap[k] for k in ordered[:3]}, n_anchors=3)
    assert [k for k, _ in anchors_small] == ["ref_01", "ref_02", "ref_03"]


def test_positioning_tiers_and_report_gauge() -> None:
    from p_accept.calibration import classify_positioning
    from p_accept.report import format_report_markdown

    # At ISCA (pi_v = 0.21), probabilities progress monotonically across all 5 tiers
    expected = [
        (0.08, "Reject"),
        (0.16, "Borderline Reject"),
        (0.24, "Borderline Accept"),
        (0.36, "Accept"),
        (0.55, "Strong Accept"),
    ]
    for prob, label in expected:
        pos = classify_positioning(prob, 0.21)
        assert pos["label"] == label

    class _DummyRank:
        model = "codex:gpt-6.2-sol"
        k_refs = 10
        n_permutations = 3
        dim_percentiles = {"novelty": 0.8, "methodology": 0.7, "experiments": 0.6, "veto_resistance": 0.8, "clarity": 0.7, "overall": 0.8}
        dim_mean_ranks = {"novelty": 3.0, "methodology": 4.0, "experiments": 5.0, "veto_resistance": 3.0, "clarity": 4.0, "overall": 3.0}
        pl_margin = 1.2
        rel_score_z = 1.1
        rel_score_candidate = 7.4
        rel_score_ref_mean = 6.5
        perm_std_overall = 0.04
        candidate_rationales = ["Strong novelty and rigorous evaluation."]

    md = format_report_markdown(
        "draft.pdf",
        "ISCA",
        _DummyRank(),
        {
            "p_accept": 0.55,
            "ci_low": 0.40,
            "ci_high": 0.69,
            "venue_accept_rate": 0.21,
            "venue_noise_gamma": 1.125,
            "positioning": classify_positioning(0.55, 0.21),
        },
        {"key_strengths": ["Clear win."], "key_weaknesses_and_gaps": ["Add ablation."]},
        venue_noise_info=(2.0, 5.0),
    )
    assert "[ ★ STRONG ACCEPT ★ ]" in md
    assert "2.62×" in md


def test_install_skill_targets_all_agents(tmp_path) -> None:
    from p_accept.cli import main

    rc = main(["install-skill", "--agent", "all", "--home", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / ".codex" / "skills" / "p-accept" / "SKILL.md").exists()
    assert (tmp_path / ".claude" / "skills" / "p-accept" / "SKILL.md").exists()
    assert (tmp_path / ".gemini" / "skills" / "p-accept" / "SKILL.md").exists()
    assert (tmp_path / ".agents" / "skills" / "p-accept" / "SKILL.md").exists()
    assert (tmp_path / ".cursor" / "rules" / "p-accept.mdc").exists()


def test_web_ui_endpoints() -> None:
    import json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from p_accept.ui import _PAcceptUIHandler

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _PAcceptUIHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/?demo=1").read().decode("utf-8")
        assert "P-Accept Studio" in html
        venues = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/venues").read().decode("utf-8"))
        assert "ISCA" in venues and "ICLR" in venues
        sample = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/sample").read().decode("utf-8"))
        assert sample["calibration"]["positioning"]["label"] == "Strong Accept"
    finally:
        srv.shutdown()
        srv.server_close()
