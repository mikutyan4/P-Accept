"""ICML review PDFs with one known citation change per case."""

import json

import pymupdf
import pytest

from p_accept.desk import inspect_submission
from p_accept.desk_warning import _card

BODY = "Earlier work (Adams & Brown, 1999; Carter et al., 2020) studied this."
REFS = [
    "Adams, R. and Brown, S. Retrieval with sparse text.",
    "Journal of Examples, 1999. doi: 10.0000/example.",
    "Carter, P., Smith, J., and Lee, T. Book title.",
    "2020. doi: 10.0000/example.",
]


def run(tmp_path, body=BODY, refs=REFS, heading="References", indent=10, venue="ICML"):
    path = tmp_path / "paper.pdf"
    with pymupdf.open() as doc:
        p = doc.new_page(width=612, height=792)
        p.insert_text((55, 82), body, fontsize=10)
        p.insert_text((55, 120), heading, fontsize=12)
        for i, text in enumerate(refs):
            # Simulate a break into the right column between the two references.
            x = (55 if i < 2 else 307) + (indent if i % 2 else 0)
            p.insert_text((x, 144 + i * 13), text, fontsize=10)
        doc.save(path)
    result = inspect_submission(path, venue, 2027)
    assert "Adams" not in json.dumps(result) and "Carter" not in json.dumps(result)
    return next((c for c in result["checks"] if c["rule"] == "reference_format"), None)


@pytest.mark.parametrize("body", [
    BODY, "Adams and Brown (1999) and Carter et al. (2020) studied this.",
    "Prior work (Adams & Brown, 1999;\nCarter et al., 2020) studied this.",
    "For x in [1] we follow " + BODY,
])
def test_author_year_and_hanging_indents(tmp_path, body):
    row = run(tmp_path, body)
    assert row["status"] == "pass" and "2 references" in row["detail"]


@pytest.mark.parametrize("marker", ["[?]", "(?)", "??", "(Adams, 1999; ?)", r"\cite{unresolved}"])
def test_broken_citation_pauses_and_appears_on_card(tmp_path, marker):
    row = run(tmp_path, BODY + " " + marker)
    assert row["status"] == "risk"
    card = _card(dict(venue="ICML", year=2027, paper_type="main", counts={"risk": 1}, checks=[row]))
    assert card["verdict"] == "Desk Reject" and row in card["rows"]


@pytest.mark.parametrize("prefix", ["[1] ", "1. "])
def test_numbered_list(tmp_path, prefix):
    refs = [prefix + REFS[0], REFS[1], prefix.replace("1", "2") + REFS[2], REFS[3]]
    assert run(tmp_path, "Previous work [1, 2].", refs)["status"] == "risk"


@pytest.mark.parametrize("kwargs, expected", [
    ({"refs": []}, "bibliography"),
    ({"refs": REFS[:2] * 2}, "ambiguous"),
    ({"refs": REFS[2:] + REFS[:2]}, "alphabetical"),
    ({"refs": REFS[:2]}, "unmatched citations"),
    ({"body": "Adams & Brown (1999) studied this."}, "unmatched references"),
    ({"body": "Earlier results (Carter et al., 2020; Adams & Brown, 1999)."}, "grouped"),
    ({"body": "Earlier results [1]."}, "author"),
    ({"refs": REFS[:3] + ["To appear."]}, "publication years"),
    ({"heading": "6. References"}, "unnumbered"),
    ({"indent": 0}, "indent"),
])
def test_uncertain_format_gets_review(tmp_path, kwargs, expected):
    row = run(tmp_path, **kwargs)
    assert row["status"] == "review" and expected in row["detail"].lower()


def test_appendix_and_other_profiles(tmp_path):
    refs = REFS + ["A. Further analysis", "[1] First value", "[2] Second value"]
    assert run(tmp_path, refs=refs)["status"] == "pass"
    assert run(tmp_path, venue="ICLR") is None


def test_official_icml_bibtex_example():
    from pathlib import Path

    path = Path("examples/example_report_ICML2027_Desk_submission.pdf")
    result = inspect_submission(path, "ICML", 2027)
    row = next(c for c in result["checks"] if c["rule"] == "reference_format")
    assert result["main_pages"] == 7
    assert row["status"] == "pass" and "10 references" in row["detail"]
    assert _card(result)["verdict"] == "Pass"
