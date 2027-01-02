"""One-page local submission checks, with no scientific verdict or inferred probability."""

from __future__ import annotations

from html import escape
from pathlib import Path
import subprocess
import tempfile
from typing import Any

import pymupdf

from p_accept import pdf_report


TITLE = "Desk rejection warning"
PAUSE = "Review paused before peer search. No model tokens used."
NOTICE = "This paper may not meet the submission requirements."
CONTINUE = (
    "Fix the issues and try again, or choose Continue anyway to evaluate this version. "
    "Continuing keeps the warning in your report. "
    "In the terminal, answer yes or rerun with --ignore-desk-warning and omit --strict-desk."
)
LABELS = {
    "layout": "Review layout", "reference_format": "Citations",
    "length": "Main text", "limitations": "Limitations", "impact": "Impact Statement",
    "ai": "AI disclosure", "checklist": "Paper checklist", "file_size": "File size",
    "file": "Document", "extraction": "Text extraction", "policy": "Venue rules",
    "format": "File format", "references": "References", "order": "Section order",
}
CORE = {"reference_format", "layout", "length", "limitations", "impact", "ai", "checklist", "file_size"}


def _card(desk: dict[str, Any]) -> dict[str, Any]:
    checks = desk["checks"]
    risks = [c for c in checks if c["status"] == "risk"]
    uncertain = [c for c in checks if c["status"] in ("blocked", "review") or c["rule"] in {"policy", "format"}]
    core = [c for c in checks if c["rule"] in CORE]
    if desk["counts"].get("blocked"):
        verdict, color, reason = "Unreadable", "crimson", "The PDF could not be inspected."
        action = "Repair or unlock the file, then run the check again."
    elif risks:
        verdict, color = "Desk Reject", "crimson"
        reason = f"Check the {len(risks)} submission issues marked Fix below."
        if len(risks) == 1:
            reason = risks[0]["detail"].split(". Verify the heading")[0].rstrip(".") + "."
            if risks[0]["rule"] == "layout":
                reason = "The PDF does not match the expected anonymous review layout."
            elif risks[0]["rule"] == "length" and desk.get("local_min_pages"):
                reason = ("This draft is below P-Accept’s local minimum. The venue may allow shorter papers."
                          if desk["main_pages"] < desk["local_min_pages"] else
                          "The estimated main text exceeds the venue’s page limit.")
        action = CONTINUE
    elif uncertain or not core:
        verdict, color = "Review", "ochre"
        reason = "The automatic check is inconclusive. Inspect the flagged items in the rendered PDF."
        action = "Check the venue instructions before continuing. Run the full evaluation when ready."
    else:
        verdict, color = "Pass", "green"
        reason = "The submission cleared the automated checks for this track."
        action = "You can start the full evaluation. Check author declarations, anonymity and portal requirements separately."
    rows = list({c["rule"]: c for c in risks + uncertain + core}.values())
    return dict(
        venue=" ".join(str(desk[k]) for k in ("venue", "year") if desk[k]),
        track=desk["paper_type"].title(), verdict=verdict, color=pdf_report.INK[color],
        reason=reason, action=action, rows=rows, risk=bool(risks),
    )


def warning_markdown(desk: dict[str, Any]) -> str:
    card = _card(desk)
    risks = [f'- <strong style="color:{card["color"]}">{escape(c["detail"])}</strong>'
             for c in card["rows"] if c["status"] == "risk"]
    return "\n\n".join([
        f"# {TITLE}", escape(card["venue"]), PAUSE, f"**{NOTICE}**",
        "## Check before submitting",
        "\n".join(risks),
        "## What to do next", CONTINUE,
    ]) + "\n"


def _row(c: dict[str, str]) -> tuple[str, str, str]:
    status = {"risk": "Fix", "pass": "Clear", "blocked": "Blocked"}.get(c["status"], "Verify")
    name = LABELS.get(c["rule"], c["rule"].replace("_", " ").capitalize())
    detail = c["detail"]
    if detail.startswith("Could not locate "):
        section = detail.split(". Verify the heading")[0].removeprefix("Could not locate ")
        detail = f'Check for “{section}” and add it if missing.'
    if c["status"] == "pass":
        detail = detail.replace(" Verify its substance manually.", "").replace(" Verify the live portal.", "")
        detail = detail.replace(" Check mixed pages and section boundaries.", "")
    return name, status, detail


def _html(card: dict[str, Any]) -> str:
    ink = pdf_report.INK
    accent = card["color"]
    header = pdf_report.review_card_header("Submission check", card["venue"], accent, "Local check")
    title = TITLE if card["risk"] else "Submission check results"
    rows = []
    for item in card["rows"][:6]:
        name, status, detail = _row(item)
        color = {"Fix": ink["crimson"], "Clear": ink["green"]}.get(status, ink["ochre"])
        highlight = ' class="desk-risk"' if item["status"] == "risk" else ""
        rows.append(f'<tr{highlight}><th>{escape(name)}</th><td style="color:{color}"><b>{status}</b></td><td>{escape(detail)}</td></tr>')
    if len(card["rows"]) > 6:
        rows.append('<tr><td colspan="3">See the full checklist for additional items to verify.</td></tr>')
    note = "This check covers the submission file. Only the venue can confirm eligibility or decide on acceptance."
    if card["risk"]:
        note = f"{NOTICE} Review paused before peer search. Only the venue can decide whether to reject the paper."
    risk_class = "desk-risk" if card["risk"] else ""
    action = escape(card["action"]).replace("Continue anyway", "<strong>Continue anyway</strong>")
    for flag in ("--ignore-desk-warning", "--strict-desk"):
        action = action.replace(flag, f"<code>{flag}</code>")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title}</title>
    <style>{pdf_report.report_styles(is_zh=False, has_stage2=False)}
    .card-left {{flex: .85}}
    .card-right {{flex: 1.2}}
    .card-hero {{align-items:center}}
    .card-summary {{border:0; padding:0}}
    .card-divider {{min-height:64px}}
    .desk-risk, .desk-risk th, .desk-risk td {{color:{ink["crimson"]};font-weight:600}}
    .verdict-display {{font-size:27pt}}
    table {{width:100%; border-collapse:collapse; font-size:10pt; line-height:1.4; margin-bottom:23px}}
    th,td {{text-align:left; vertical-align:top; padding:10px 8px 10px 0; border-bottom:1px solid {ink['rule_soft']}}}
    th {{width:24%}} td:nth-child(2) {{width:14%}}
    code {{font:9pt 'Liberation Mono',monospace;white-space:nowrap}}
    </style></head><body><div class="part-one">
    {header}
    <h1 class="paper-title">{title}</h1>
    <section class="review-card">
      <div class="card-hero">
        <div class="card-left"><div class="eyebrow">Screening result</div>
        <div class="verdict-display" style="color:{accent}">{card['verdict']}</div></div>
        <div class="card-divider"></div>
        <div class="card-right"><div class="eyebrow">Reason</div><span class="{risk_class}">{escape(card['reason'])}</span></div>
      </div>
      <p class="card-summary">{note}</p>
    </section>
    <div class="profile-head"><h2>Submission requirements</h2><span>{escape(card['track'])} track</span></div>
    <table>{''.join(rows)}</table>
    <div class="profile-head"><h2>Next step</h2></div>
    <p>{action}</p>
    <footer class="card-footer"><span>P-Accept &middot; Submission check</span><span>No model tokens used</span></footer>
    </div></body></html>"""


def _fallback(card: dict[str, Any]) -> bytes:
    """Use the same content and Letter geometry when Chrome cannot print."""
    title = TITLE if card["risk"] else "Submission check results"
    red = pdf_report.INK["crimson"]
    items = ""
    for name, status, detail in map(_row, card["rows"][:6]):
        highlight = ' class="desk-risk"' if status == "Fix" else ""
        items += f"<p{highlight}><b>{escape(name)} &nbsp; / &nbsp; {status}</b><br>{escape(detail)}</p>"
    reason_class = "desk-risk" if card["risk"] else ""
    note = f"{NOTICE} Review paused before peer search." if card["risk"] else ""
    action = escape(card["action"]).replace(" In the terminal,", "<br>In the terminal,")
    html = f"""<div style="border-top:1px solid black;padding-top:8pt;font-size:10pt">
    P-ACCEPT &nbsp; / &nbsp; SUBMISSION CHECK &nbsp; &nbsp; {escape(card['venue'])} · {escape(card['track'])}</div>
    <h2>{title}</h2><div style="padding:14pt;background:{pdf_report.INK['tint']}">
    <b style="font-family:serif;font-size:25pt;color:{card['color']}">{card['verdict']}</b>
    <p class="{reason_class}">{escape(card['reason'])}</p>{note} Only the venue makes the final decision.</div>
    {items}<hr><h3>Next step</h3>{action}
    <p>No model tokens used</p>"""
    with pymupdf.open() as doc:
        page = doc.new_page(width=612, height=792)
        css = "body{font-family:sans-serif;font-size:11pt}h2{font-family:serif}"
        css += f".desk-risk{{color:{red};font-weight:bold}}"
        page.insert_htmlbox((45, 35, 567, 755), html, css=css)
        doc.subset_fonts()
        return doc.tobytes(garbage=4, deflate=True)


def warning_pdf(desk: dict[str, Any]) -> bytes:
    """Render a single page for any local check, including a standalone pass."""
    card = _card(desk)
    chrome = pdf_report._find_chrome_binary()
    if chrome:
        try:
            with tempfile.TemporaryDirectory(prefix="p_accept_desk_") as td:
                out = Path(td) / "check.pdf"
                # Preflight waits synchronously for this one page. Leave time for
                # the local fallback if the browser stalls during startup.
                pdf_report._render_via_chrome(_html(card), out, chrome, timeout=5)
                with pymupdf.open(out) as doc:
                    if len(doc) == 1:
                        return out.read_bytes()
        except (OSError, RuntimeError, subprocess.SubprocessError, pymupdf.FileDataError):
            pass
    return _fallback(card)
