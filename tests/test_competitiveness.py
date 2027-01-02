"""Offline checks of the display scale against the decision rules and published sample."""
import csv
from itertools import combinations
from pathlib import Path
from xml.etree import ElementTree

import pytest
from scipy.special import expit, logit

from p_accept.pdf_report import _render_positioning_scurve_svg
from p_accept.calibration import (
    POSITIONING_TIERS, apply_stage2_strong_accept_gate, classify_positioning,
    competitiveness_score, oracle_merit_probability, with_competitiveness,
)


def test_score_is_separate_from_probability():
    prior = 0.25
    pos = classify_positioning(.5, prior)
    prediction = dict(p_accept=.5, venue_accept_rate=prior, ci_low=.0, ci_high=1., positioning=pos)
    result = with_competitiveness(prediction)
    score = result.pop("competitiveness")
    assert result == prediction
    assert score["temperature"] == .6
    assert score["score"] == pytest.approx(100 / (1 + 3 ** (-2 / 3)))
    assert (score["ci_low"], score["ci_high"]) == (0, 100)
    assert competitiveness_score(prior, prior) == 25
    assert competitiveness_score(.1, prior) < 10
    for p, b in [(-.1, prior), (1.01, prior), (.3, 0), (.3, 1)]:
        with pytest.raises(ValueError):
            competitiveness_score(p, b)


@pytest.mark.parametrize("prior", [.12, .330256, .55])
@pytest.mark.parametrize("noise", [{}, {"venue_noise_ratio": 4.21, "venue_n_reviewers": 3.1}])
def test_nominal_score_cutoffs_follow_original_verdict_boundaries(prior, noise):
    for i, tier in enumerate(POSITIONING_TIERS[1:], start=1):
        for delta in [-1e-6, 1e-6]:
            single = float(expit(logit(prior) + tier["min_llr"] + delta))
            p = oracle_merit_probability(single, prior, **noise) if noise else single
            pos = classify_positioning(p, prior, p_single_shot=single, **noise)
            result = with_competitiveness(dict(
                p_accept=p, ci_low=p, ci_high=p, positioning=pos, venue_accept_rate=prior,
            ))
            score = result["competitiveness"]
            assert pos["tier_index"] == (i if delta > 0 else i - 1)
            assert (score["score"] >= score["venue_cutoffs"][tier["key"]]) == (delta > 0)


def test_high_score_preserves_veto_and_strict_stage_two_gate():
    for flaw, expected in [(None, 4), ("major", 3), ("fatal", 2)]:
        pos = classify_positioning(.9, .25, fatal_flaw_severity=flaw, champion_strength="weak")
        result = with_competitiveness(dict(
            p_accept=.9, ci_low=.7, ci_high=.95, positioning=pos, venue_accept_rate=.25,
        ))
        assert result["competitiveness"]["score"] > 95
        assert result["positioning"]["tier_index"] == expected
        for stage2 in [.5, .50001]:
            verdict = apply_stage2_strong_accept_gate(
                result["positioning"], {"status": "scored", "accepted_score": stage2},
            )
            assert verdict["tier_index"] == (min(expected, 3) if stage2 == .5 else expected)


def test_iclr_2027_replay_preserves_all_pairs_and_nominal_tiers():
    path = Path(__file__).resolve().parents[1] / "results/v43/iclr2027-comparison/scores.csv"
    prior = .330256
    pos = classify_positioning(prior, prior, venue_noise_ratio=4.21, venue_n_reviewers=3.1)
    cutoffs = list(pos["venue_cutoffs"].values())
    thresholds = [competitiveness_score(c, prior) for c in cutoffs]
    with path.open(encoding="utf-8") as f:
        probabilities = [float(r["p_accept"]) for r in csv.DictReader(f)]
    assert len(probabilities) == 64
    scores = [competitiveness_score(p, prior) for p in probabilities]
    for p, s in zip(probabilities, scores):
        assert sum(p >= c for c in cutoffs) == sum(s >= c for c in thresholds)

    def order(diff):
        return 0 if abs(diff) < 1e-12 else (1 if diff > 0 else -1)

    for i, j in combinations(range(64), 2):
        assert order(probabilities[i] - probabilities[j]) == order((scores[i] - scores[j]) / 100)


@pytest.mark.parametrize(("score", "fraction"), [(0., 0.), (7.3, .22), (88.9, .44), (100., 1.)])
def test_pdf_marker_aligns_with_score_boundaries(score, fraction):
    svg = _render_positioning_scurve_svg(
        score, 0., 100., 33., {"borderline_reject": .073, "accept": .889},
        "#123456", score_scale=True,
    )
    root = ElementTree.fromstring(svg)
    marker = root.find(".//{*}circle[@r='8.0']")
    assert marker is not None
    assert float(marker.get("cx")) == pytest.approx(44 + 308 * fraction, abs=.1)
    assert float(marker.get("cy")) == pytest.approx(224 - 180 * score / 100, abs=.1)
