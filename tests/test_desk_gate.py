"""End-to-end desk decisions on controlled PDFs. Labels are specified before extraction."""
from pathlib import Path

import pymupdf
import pytest

from p_accept.desk import inspect_submission


# Independent fixture definitions, not read from the production policy table.
TRACKS = [
    ("ACL", 2027, "long", 8, "limitations", "Limitations"),
    ("ACL", 2027, "short", 4, "limitations", "Limitations"),
    ("ICML", 2027, "main", 8, "impact", "Impact Statement"),
    ("ICML", 2027, "main", 8, "ai", "AI Disclosure Statement"),
    ("ICLR", 2027, "main", 9, "ai", "AI use statement"),
    ("CVPR", 2027, "main", 8, "ai", "LLM Usage Statement"),
    ("NeurIPS", 2026, "main", 9, "checklist", "NeurIPS Paper Checklist"),
]
VALID = ("at_limit", "below_limit", "all_caps", "split_heading", "number_only_line", "inline_body",
         "mixed_last_page", "running_header")
INVALID = ("over_limit", "mixed_overflow", "missing", "empty", "placeholder", "bracketed_todo",
           "body_mention", "missing_and_long")


def case_text(track, variant):
    venue, year, kind, limit, rule, heading = track
    prose = {
        "limitations": "We only evaluated short queries in English.",
        "impact": "Search errors could hide relevant documents.",
        "ai": "No generative tools were used in this study.",
        "checklist": "1. Yes. We state the scope of our claims in Section 1.",
    }[rule]
    refs = "References\n[1] A prior comparison of retrieval systems."
    extra = ""
    if venue == "ICML":
        extra = ("Impact Statement\nWe discuss retrieval errors.\n" if rule == "ai" else
                 "AI Disclosure Statement\nNo generative tools were used.\n")
    pages = limit + int(variant in ("over_limit", "missing_and_long", "header_long")) - int(variant == "below_limit")
    body = [f"Section {n}\nWe evaluate retrieval under partial matches. Results cover three query types.\n{n}"
            for n in range(1, pages + 1)]
    if variant == "all_caps":
        heading = heading.upper()
    elif variant in ("split_heading", "header_split", "header_long"):
        heading = heading.replace(" ", "\n", 1) if " " in heading else "6.  " + heading
    elif variant == "number_only_line":
        heading = "6\n" + heading
    if variant == "empty":
        prose = ""
    elif variant == "placeholder":
        prose = "TBD"
    elif variant == "bracketed_todo":
        prose = "[TODO: fill in before submission]"
    section = heading + (" — " if variant == "inline_body" else "\n") + prose + "\n"
    if variant in ("missing", "missing_and_long", "body_mention"):
        section = ""
    if variant == "body_mention":
        body[0] += f"\nSee the {heading} in the template for instructions."
    tail = extra + section + refs
    if venue in ("CVPR", "NeurIPS"):
        tail = refs + "\n" + section
    if variant == "mixed_last_page":
        body[-1] += "\n" + tail
    else:
        body.append(("A final result from our experiment.\n" if variant == "mixed_overflow" else "") + tail)
    if variant in ("running_header", "header_split", "header_long"):
        body = ["Anonymous manuscript under review\n" + text for text in body]
    if variant in ("over_limit", "mixed_overflow", "header_long"):
        expected = {"length"}
    elif variant == "missing_and_long":
        expected = {"length", rule}
    else:
        expected = {rule} if variant in INVALID else set()
    if venue in {"ICML", "ACL"}:
        # These single-column snippets deliberately lack the review template.
        expected.add("layout")
    return body, expected


def trial(path: Path, track, variant):
    venue, year, kind, _, _, _ = track
    pages, expected = case_text(track, variant)
    with pymupdf.open() as pdf:
        for text in pages:
            page = pdf.new_page(width=595 if venue == "ACL" else 612, height=842 if venue == "ACL" else 792)
            page.insert_text((80, 101), text.replace("—", "-"), fontsize=10)
        pdf.save(path)
    desk = inspect_submission(path, venue, year, paper_type=kind)
    return expected, {item["rule"] for item in desk["checks"] if item["status"] == "risk"}


@pytest.mark.parametrize("track", TRACKS, ids=[f"{t[0]}-{t[2]}-{t[4]}" for t in TRACKS])
@pytest.mark.parametrize("variant", VALID + INVALID + ("header_split", "header_long"))
def test_gate(tmp_path, track, variant):
    expected, actual = trial(tmp_path / "submission.pdf", track, variant)
    assert actual == expected


@pytest.mark.parametrize("outcome", ["Pass", "Desk Reject", "Review", "Unreadable"])
def test_card_is_one_page_and_score_free_without_chrome(tmp_path, monkeypatch, outcome):
    from p_accept import cli, pdf_report
    monkeypatch.setattr(pdf_report, "_find_chrome_binary", lambda: None)
    candidate, output = tmp_path / "draft.pdf", tmp_path / "check.pdf"
    if outcome == "Pass":
        candidate = Path("examples/example_report_ACL2027_Desk_submission.pdf")
    else:
        trial(candidate, TRACKS[0], "missing_and_long" if outcome == "Desk Reject" else "at_limit")
    if outcome == "Unreadable":
        candidate.write_bytes(b"not a PDF")
    year = "2025" if outcome == "Review" else "2027"
    rc = cli.main(["desk-check", "--candidate", str(candidate), "--out", str(output),
                   "--venue", "ACL", "--year", year])
    assert rc == (2 if outcome == "Unreadable" else 0)
    with pymupdf.open(output) as doc:
        assert len(doc) == 1
        text = " ".join(doc[0].get_text().split())
        assert outcome in text and "No model tokens" in text
        assert "Acceptance Probability" not in text
        assert ("--ignore-desk-warning" in text) == (outcome == "Desk Reject")


def test_submission_check_shares_print_template(tmp_path):
    from p_accept import desk_warning, pdf_report
    path = tmp_path / "sample.pdf"
    trial(path, TRACKS[3], "missing")
    desk = inspect_submission(path, "ICML", 2027)
    html = desk_warning._html(desk_warning._card(desk))
    assert pdf_report.report_styles(is_zh=False, has_stage2=False) in html
    assert 'class="review-card"' in html and 'class="top-rule"' in html
    assert "Desk Reject" in html and "AI Disclosure Statement" in html


def icml_geometry(path, count=6, defect=None):
    """Independent geometry fixtures for CI. No TeX installation or external PDFs needed."""
    with pymupdf.open() as doc:
        for n in range(count + 1):
            p = doc.new_page(width=595 if defect == "size" else 612, height=792)
            if not (n == 2 and defect == "ruler"):
                p.insert_text((25, 76), "\n".join(f"{55*n+i:03}" for i in range(55)), fontsize=9, lineheight=1.32)
            if n == 0:
                if defect != "rules":
                    for y in (72.5, 117.5):
                        p.draw_line((55, y), (541, y))
                # The word Abstract in a paper title must not truncate the author block.
                p.insert_text((160, 100), "Abstract Reasoning and Retrieval", fontsize=14)
                p.insert_text((242, 141), "Anonymous Authors" if defect != "named" else "First Author")
                p.insert_text((142, 178), "Abstract")
                p.insert_text((75, 190), "We build on earlier work (Smith, 2020).", fontsize=9)
                if defect != "notice":
                    p.insert_text((55, 695), "Correspondence to: Anonymous Au-\nthor <anon.email@domain.com>.\n"
                                  "Preliminary work. Under review by the International Conference\n"
                                  "on Machine Learning (ICML). Do not distribute.", fontsize=8)
            elif not (defect == "header" and n == 1):
                p.insert_text((200, 52), "Search under variations in spelling", fontsize=9)
                p.draw_line((55, 57.6), (541, 57.6))
            if n == count:
                p.insert_text((55, 80), "Impact Statement\nSearch errors harm users.\nAI Disclosure Statement\n"
                              "No generative tools were used.\nReferences\nSmith, A. Search systems. Example Press, 2020.")
            else:
                for x in ([55] if defect == "single" else [55, 307]):
                    lines = 2 if defect == "sparse" else 36
                    p.insert_text((x, 195 if not n else 87), "Each search uses the same collection of titles.\n"*lines,
                                  fontname="helv" if defect == "font" else "tiro", fontsize=10, lineheight=1.2)
                if defect == "email" and not n:
                    p.insert_text((55, 653), "Contact someone@example.org")
        doc.save(path)
    return inspect_submission(path, "ICML", 2027)


@pytest.mark.parametrize("count", [1, 5, 6, 7, 8, 9])
def test_icml_length_excludes_running_title_and_declarations(tmp_path, count):
    from p_accept.desk_warning import _card
    d = icml_geometry(tmp_path / "review.pdf", count)
    assert d["main_pages"] == count and d["local_min_pages"] == 6
    assert _card(d)["verdict"] == ("Pass" if 6 <= count <= 8 else "Desk Reject")
    assert {c["rule"] for c in d["checks"] if c["status"] == "risk"} == (
        set() if 6 <= count <= 8 else {"length"})


@pytest.mark.parametrize("defect", ["single", "font", "sparse", "rules", "notice", "ruler", "header", "named", "size"])
def test_full_length_with_wrong_format_pauses(tmp_path, defect):
    d = icml_geometry(tmp_path / "review.pdf", defect=defect)
    assert next(c for c in d["checks"] if c["rule"] == "layout")["layout_issues"]
    assert {c["rule"] for c in d["checks"] if c["status"] == "risk"} == {"layout"}


def test_anonymous_footnote_does_not_hide_other_addresses(tmp_path):
    d = icml_geometry(tmp_path / "review.pdf", defect="email")
    assert {c["rule"] for c in d["checks"] if c["status"] == "review"} == {"email_scan"}


@pytest.mark.parametrize("track", TRACKS)
@pytest.mark.parametrize("offset", [-3, -2])
def test_local_floor_per_profile(tmp_path, track, offset):
    venue, year, kind, limit, *_ = track
    pages, _ = case_text(track, "at_limit")
    path = tmp_path / "paper.pdf"
    with pymupdf.open() as doc:
        for text in pages[:limit+offset] + pages[-1:]:
            doc.new_page().insert_text((80, 100), text)
        doc.save(path)
    d = inspect_submission(path, venue, year, paper_type=kind)
    assert d["local_min_pages"] == limit-2
    length = next(c for c in d["checks"] if c["rule"] == "length")
    assert length["status"] == ("risk" if offset == -3 else "pass")
