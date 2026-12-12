"""Presentation checks using clearly synthetic scores on a historical report."""

import json
from pathlib import Path

import pymupdf
import pytest

from p_accept.adjusted import ASTRA, AcceptanceProfile, apply_adjustment
from p_accept.calibration import classify_positioning
from p_accept.pdf_report import build_report_html, render_report_pdf


def example():
    sample = Path(__file__).resolve().parents[1] / "examples/example_report_ICLR2025_Oral.json"
    return json.loads(sample.read_text(encoding="utf-8"))


def scored_report(status="scored", fitted=True):
    payload = example()
    cal = payload["calibration"]
    cal.update(
        positioning=classify_positioning(0.87 if status != "below_threshold" else 0.1, 0.317),
        p_single_shot=0.7 if status != "below_threshold" else 0.12,
        venue_accept_rate=0.317,
    )
    panel = {"status": status}
    if status == "scored":
        panel.update(
            raw_score=0.5,
            references=[
                {"title": "A < B & C", "tier": "oral"},
                {"title": "Learning from graphs", "tier": "award"},
                {"title": "Network geometry", "tier": "oral"},
            ],
            pairwise={"model": ASTRA, "anchor_details": [
                {"outcome": "WIN", "cand_margin": 2, "margin_cand_first": 1, "margin_ref_first": 3},
                {"outcome": "TIE", "cand_margin": 0, "margin_cand_first": -1, "margin_ref_first": 1},
                {"outcome": "LOSS", "cand_margin": -2, "margin_cand_first": -2, "margin_ref_first": -2},
            ]},
        )
    payload["oral_comparison"] = panel
    profile = AcceptanceProfile(ASTRA, 0, 0.82, 32, 16, [[0.2, 0.5], [0.8, 0.5]]) if fitted else None
    apply_adjustment(cal, panel, profile)
    return payload


def test_bilingual_reports_show_standing_and_original_numbers():
    p = scored_report()
    cal = p["calibration"]
    for lang, labels in [
        ("en", ["Adjusted P(accept) · Experimental", "Accepted-paper percentile", "Oral / award score",
                "Draft first / second", "Award", "even three wins"]),
        ("zh", ["调整后录用概率 · 实验性估计", "录用论文中的百分位", "口头报告或获奖论文对比得分", "本稿在前 / 在后", "获奖", "即使全胜"]),
    ]:
        page = build_report_html(p, lang=lang)
        for label in labels:
            assert label in page
        for key in ["p_accept_adjusted", "p_first_committee", "p_single_shot", "p_accept"]:
            assert f"{cal[key]:.1%}" in page
        assert "50.0 / 100" in page and "1 / 1 / 1" in page and "-1 / +1" in page
        assert "A &lt; B &amp; C" in page
        assert "A < B & C" not in page
    raw = build_report_html(scored_report(fitted=False))
    assert "Unfitted" in raw and "50.0 / 100" in raw and "ICLR 2025 decisions" not in raw


@pytest.mark.parametrize("status", ["below_threshold", "disabled", "failed", "unavailable"])
def test_no_standing_is_invented_without_an_oral_panel(status):
    for lang in ("en", "zh"):
        html = build_report_html(scored_report(status), lang=lang)
        assert '<div class="standing-panel">' not in html and '<table class="oral-table">' not in html
        assert ('<p class="panel-missing">' in html) == (status != "below_threshold")
        legacy = build_report_html(example(), lang=lang)
        assert "89.2%" in legacy and "Adjusted P(accept)" not in legacy and "调整后录用概率" not in legacy


def test_python_pdf_fallback_carries_the_new_result(tmp_path):
    payload = scored_report()
    path = tmp_path / "report.pdf"
    assert render_report_pdf(payload, path, engine="matplotlib") == "matplotlib"
    with pymupdf.open(path) as report:
        card = report[0].get_text()
        assert "Adjusted P(accept)" in card
        assert f"{payload['calibration']['p_accept_adjusted']:.1%}" in card
        assert "Accepted-paper percentile 50" in card and "1W 1T 1L" in card
        assert "Network geometry" in " ".join(page.get_text() for page in report)


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_python_fallback_wraps_wide_peer_titles_and_explanations(tmp_path, lang):
    payload = scored_report()
    payload["oral_comparison"]["references"][0]["title"] = "W" * 96
    path = tmp_path / "wide.pdf"
    render_report_pdf(payload, path, lang=lang, engine="matplotlib")
    with pymupdf.open(path) as report:
        pages = list(report)[1:]
        text = "".join("".join(page.get_text().split()) for page in pages)
        assert text.count("W") >= 96
        assert "即使全胜" in text or "eventhreewins" in text
        for page in pages:
            assert all(w[0] >= 0 and w[2] <= page.rect.width - 30 for w in page.get_text("words"))
