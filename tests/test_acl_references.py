"""Isolate the ACL bibliography rule on small A4 PDF excerpts."""

from pathlib import Path

import pymupdf
import pytest

from p_accept.desk import inspect_submission
from p_accept.desk_warning import _card


@pytest.mark.parametrize("track", ["long", "short"])
@pytest.mark.parametrize("citation, expected", [
    ("(Adams and Brown, 2020; Carter, 2021)", "pass"),
    ("(Carter, 2021; Adams and Brown, 2020)", "pass"),
    ("[?]", "risk"),
    ("[1, 2]", "risk"),
    ("(Adams and Brown, 2019; Carter, 2021)", "review"),
])
def test_acl_reference_format(tmp_path, track, citation, expected):
    path = tmp_path / "submission.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=595, height=842)
        page.insert_text((71, 90), f"Earlier work {citation} studied retrieval.", fontsize=10)
        page.insert_text((71, 130), "References", fontsize=12)
        for i, entry in enumerate([
            "Rose Adams and Sam Brown. 2020. Title search.",
            "Alex Carter. 2021. Searching short queries.",
        ]):
            prefix = f"[{i + 1}] " if citation == "[1, 2]" else ""
            page.insert_text((71, 150 + 32 * i), prefix + entry, fontsize=10, fontname="tiro")
            page.insert_text((81, 161 + 32 * i), "Journal of Examples, pages 187–", fontsize=10)
            # Wrapped page ranges must not be counted as numbered entries.
            page.insert_text((81, 172 + 32 * i), "193. Example Press.", fontsize=10)

        doc.save(path)

    result = inspect_submission(path, "ACL", 2027, paper_type=track)
    assert [c["status"] for c in result["checks"] if c["rule"] == "reference_format"] == [expected]


@pytest.mark.parametrize("suffix, verdict, risks", [
    ("submission", "Pass", set()),
    ("missing_limitations", "Desk Reject", {"limitations"}),
])
def test_official_acl_pair(suffix, verdict, risks):
    path = Path(f"examples/example_report_ACL2027_Desk_{suffix}.pdf")
    result = inspect_submission(path, "ACL", 2027)
    assert result["main_pages"] == 7 and result["total_pages"] == 8
    assert {c["rule"] for c in result["checks"] if c["status"] == "risk"} == risks
    checks = {c["rule"]: c for c in result["checks"]}
    if "limitations" in risks:
        assert checks["limitations"]["missing_section"] == "Limitations"
    for rule in ("layout", "margins", "reference_format"):
        assert checks[rule]["status"] == "pass"
    assert "10 references" in checks["reference_format"]["detail"]
    assert _card(result)["verdict"] == verdict
