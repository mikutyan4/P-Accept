"""The scale warning is advisory and only consumes existing review evidence."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from p_accept.pdf_report import build_report_html, render_report_pdf
from p_accept.report import format_report_markdown
from p_accept.scale_warning import assess_scale


def paper(statement, area="Visual object detection", paradigm="empirical"):
    return {
        "research_area": area,
        "routing_hypotheses": {"evidence_paradigm": paradigm},
        "claims": [{"statement": statement}],
    }, statement


@pytest.mark.parametrize("n,level", [(1, "High"), (2, "High"), (3, "Moderate"), (4, "Moderate"), (5, "Low")])
def test_warning_levels(n, level):
    peers = [paper(f"We evaluate on {i} datasets.") for i in (6, 8, 11)]
    result = assess_scale(*paper(f"We evaluate on {n} datasets."), peers)
    assert result["level"] == level
    assert result["comparisons"]["datasets"]["peer_median"] == 8


def test_low_requires_comparable_evidence():
    target = paper("One dataset.")
    peers = [paper("10 datasets."), paper("12 datasets.")]
    assert assess_scale(*target, peers + [
        paper("20 datasets.", "Text generation"), paper("10 tasks."),
        paper("20 datasets.", paradigm="pure_theory"),
        (paper("20 datasets.")[0], "120 datasets."),
    ]) is None
    assert assess_scale(*paper("One dataset.", paradigm="pure_theory"), peers * 2) is None
    assert assess_scale(*target, peers + [paper("One dataset.")])["level"] == "Moderate"


def test_parameter_counts_exclude_baselines_and_require_blind_support():
    d, text = paper("Our 500K model wins against a 2B baseline. Future work targets a 4B model.")
    d["claims"][0]["scope"] = "Panel includes 5B parameters."
    d["claims"].append({"statement": "A 3B model."})
    peers = [paper(f"Our model has {x} parameters.") for x in ("4M", "0.01B", "21M")]
    result = assess_scale(d, text + " 5B 13B", peers)
    assert result["comparisons"]["parameters"] == {
        "candidate": 500000, "peer_count": 3, "peer_min": 4000000,
        "peer_median": 10000000, "level": "High",
    }


def test_independent_units_and_order():
    peers = [paper(f"{n} datasets and {n * 1000} queries.") for n in (8, 9, 10)]
    target = paper("Eight datasets and 1,000 queries.", paradigm="hybrid")
    result = assess_scale(*target, peers)
    assert result == assess_scale(*target, reversed(peers))
    assert result["level"] == "High"
    assert result["comparisons"]["datasets"]["level"] == "Low"


def example():
    return json.loads(Path("examples/example_report_ICLR2025_Oral.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("level,zh", [("High", "高"), ("Moderate", "中"), ("Low", "低")])
def test_report_only(level, zh):
    payload = example()
    original = deepcopy(payload)
    assert "Overfitting warning" not in build_report_html(payload)
    payload["overfitting_warning"] = {"level": level}
    en = build_report_html(payload)
    assert en.index("Overfitting warning") < en.index('<p class="card-summary">')
    assert f"&nbsp; {level}" in en
    assert f"&nbsp; {zh}" in build_report_html(payload, lang="zh")
    md = format_report_markdown(
        "Draft", payload["venue"], SimpleNamespace(**payload["ranking"]),
        payload["calibration"], payload["dossier"], overfitting_warning=payload["overfitting_warning"],
    )
    assert f"Overfitting warning · {level}" in md
    payload.pop("overfitting_warning")
    assert payload == original


def test_skip_unknown_or_unevaluated():
    payload = example()
    for warning in (None, {"level": "<script>"}, {"level": []}):
        payload["overfitting_warning"] = warning
        assert "Overfitting warning" not in build_report_html(payload)
    payload["overfitting_warning"] = {"level": "Low"}
    payload["calibration"]["page_limit_rejected"] = True
    assert "Overfitting warning" not in build_report_html(payload)


def test_fallback_pdf_first_page(tmp_path):
    payload = example()
    payload["overfitting_warning"] = {"level": "High"}
    path = tmp_path / "report.pdf"
    render_report_pdf(payload, path, engine="matplotlib", lang="en")
    with pymupdf.open(path) as pdf:
        assert "Overfitting warning · High" in pdf[0].get_text()
        assert all("Overfitting warning" not in p.get_text() for p in pdf[1:])
