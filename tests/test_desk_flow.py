"""Exercise normal CLI review up to the first post-screening step."""

import re
import sys
from pathlib import Path

import pytest

from p_accept import cli


class ReviewStarted(Exception):
    """Stop the test before any peer search or model call."""


@pytest.mark.parametrize("paper, tty, flags, reply, proceeds", [
    ("submission", True, [], None, True),
    ("missing_limitations", True, [], "yes", True),
    ("missing_limitations", True, [], "no", False),
    ("missing_limitations", True, [], "", False),
    ("missing_limitations", False, [], None, False),
    ("missing_limitations", True, ["--strict-desk"], None, False),
    ("missing_limitations", False, ["--ignore-desk-warning"], None, True),
])
def test_evaluate_desk_flow(tmp_path, monkeypatch, capsys, paper, tty, flags, reply, proceeds):
    report = tmp_path / "report.pdf"
    warning = report.with_suffix(".desk-warning.pdf")
    candidate = f"examples/example_report_ACL2027_Desk_{paper}.pdf"
    args = ["evaluate", "--candidate", candidate, "--venue", "ACL", "--year", "2027",
            "--out", str(report), *flags]
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm")
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        monkeypatch.setattr(stream, "isatty", lambda: tty)
    monkeypatch.setattr(cli, "warning_pdf", lambda desk: b"warning")
    prompts = []

    def answer(prompt=""):
        assert reply is not None, "Unexpected confirmation"
        assert warning.read_bytes() == b"warning"
        assert re.search(r"\x1b\[[0-9;]*(?:31|91)m[^\x1b]*Limitations", capsys.readouterr().err)
        prompts.append(prompt)
        return reply

    def start(path):
        raise ReviewStarted

    monkeypatch.setattr("builtins.input", answer)
    monkeypatch.setattr(cli, "_load_candidate", start)
    if proceeds:
        with pytest.raises(ReviewStarted):
            cli.main(args)
    else:
        assert cli.main(args) == 2
    assert len(prompts) == int(reply is not None)
    assert warning.exists() == (paper == "missing_limitations" and "--ignore-desk-warning" not in flags)


@pytest.mark.parametrize("no_color", [True, False])
def test_color_disabled_for_redirection_or_no_color(monkeypatch, capsys, no_color):
    monkeypatch.setattr(sys.stderr, "isatty", lambda: no_color)
    monkeypatch.setenv("NO_COLOR", "1" if no_color else "")
    cli._print_desk_risks({"checks": [{"status": "risk", "detail": "Check the layout."}]})
    output = capsys.readouterr().err
    assert "Check the layout" in output and "\033" not in output


def test_warning_and_report_mark_the_specific_issue_in_red(tmp_path):
    import pymupdf
    from p_accept import desk_warning, pdf_report, revision_notes
    from p_accept.desk import inspect_submission

    paper = Path("examples/example_report_ACL2027_Desk_missing_limitations.pdf")
    desk = inspect_submission(paper, "ACL", 2027)
    card = desk_warning._card(desk)
    red = int(pdf_report.INK["crimson"][1:], 16)

    def red_text(page):
        return " ".join(span["text"] for block in page.get_text("dict")["blocks"]
                        for line in block.get("lines", []) for span in line["spans"] if span["color"] == red)

    for data in (desk_warning._fallback(card), Path("examples/example_report_ACL2027_Desk_warning.pdf").read_bytes()):
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            assert len(pdf) == 1
            assert "Limitations" in red_text(pdf[0])
            assert "Continue anyway" in " ".join(pdf[0].get_text().split())
    assert 'class="desk-risk"><th>Limitations' in desk_warning._html(card)
    assert 'color:' in desk_warning.warning_markdown(desk)

    desk["warning_acknowledged"] = True
    report = tmp_path / "report.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(report)
    revision_notes.append_pdf_notes({"desk_check": desk}, report)
    with pymupdf.open(report) as pdf:
        assert "Could not locate Limitations" in " ".join(red_text(page) for page in pdf)
