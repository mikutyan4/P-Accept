"""One set of candidate-only revision notes for Markdown and both PDF engines."""

from __future__ import annotations

from html import escape
from io import BytesIO
import re
from pathlib import Path
from typing import Any


def sections(payload: dict[str, Any]):
    for review in payload.get("technical_reviews", []):
        questions = {c["charge_id"]: c["challenge"] for c in review["charges"]}
        answers = [
            f"{questions[r['charge_id']]} [{r['verification_status']}] {r['resolution_note']} ({r['evidence_span']})"
            for r in review["resolutions"] if r["charge_id"] in questions
        ]
        yield "Technical checks", answers or ["No candidate challenges raised."]
    desk = payload.get("desk_check")
    if not desk:
        return
    counts = desk["counts"]
    title = f"Desk check / {desk['venue']} {desk['year'] or ''} / {desk['paper_type']}"
    yield title, [
        f"{counts.get('risk', 0)} risks, {counts.get('review', 0)} items to inspect, "
        f"{counts.get('manual', 0)} author checks, {counts.get('pass', 0)} checks clear. "
        "Local indicators only. These checks do not change the acceptance estimate."
    ]
    if desk.get("warning_acknowledged"):
        yield "Desk rejection warning", [
            "You chose to evaluate this version despite the submission risks below. "
            "Check these issues before submitting."
        ]
    for status, heading in [("blocked", "Unreadable"), ("risk", "Priority fixes"),
                            ("review", "Inspect the document"), ("manual", "Confirm before submission")]:
        items = [c["detail"] for c in desk["checks"] if c["status"] == status]
        if items:
            yield heading, items
    if desk["sources"]:
        yield "Policy sources", desk["sources"]


def _plain(text: str) -> str:
    return re.sub(r"([\\\[\]\x60*_])", r"\\\1", escape(" ".join(text.split())))


def markdown_notes(payload: dict[str, Any]) -> str:
    return "".join(
        "\n\n### " + escape(label) + "\n\n" + "\n".join("- " + _plain(item) for item in items)
        for label, items in sections(payload)
    )


def append_pdf_notes(payload: dict[str, Any], path: Path) -> None:
    """Paginate separately to preserve the existing dashboard and six-axis profile."""
    import pymupdf

    content = ""
    for label, lines in sections(payload):
        highlight = ' class="risk"' if label in {"Desk rejection warning", "Priority fixes"} else ""
        content += f"<h3{highlight}>{escape(label)}</h3><ul{highlight}>"
        content += "".join(f"<li>{escape(line)}</li>" for line in lines) + "</ul>"
    if not content or not path.is_file():
        return
    css = """body {font-family:sans-serif;color:#243952;font-size:10pt;line-height:1.35}
    h3 {color:#086a6e;margin-bottom:4pt;page-break-after:avoid} ul {margin:3pt 0 10pt;padding-left:15pt}
    li {margin:3pt 0} .risk {color:#8E2424;font-weight:bold}"""
    story = pymupdf.Story(html=content, user_css=css)
    memory = BytesIO()
    writer = pymupdf.DocumentWriter(memory)
    page = pymupdf.paper_rect("a4")
    story.write(writer, lambda *_: (page, page + (42, 36, -42, -42), None))
    writer.close()
    with pymupdf.open(path) as doc, pymupdf.open(stream=memory.getvalue(), filetype="pdf") as extra:
        doc.insert_pdf(extra)
        doc.saveIncr()
