"""Local submission preflight. No network, language model, manuscript snippets or identity fields."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
from typing import Any

import pymupdf

from p_accept.blind import _extract_cleaned_pages, count_main_body_pages_from_pages
from p_accept.desk_references import check_references

# Review submissions only. A profile must match the year and track before rules apply.
PROFILES = {
    ("ACL", 2027): (8, [
        "https://2027.aclweb.org/calls/main/",
        "https://aclrollingreview.org/cfp",
        "https://aclrollingreview.org/authorchecklist",
        "https://acl-org.github.io/ACLPUB/formatting.html",
        "https://github.com/acl-org/acl-style-files",
    ]),
    ("ICML", 2027): (8, [
        "https://icml.cc/Conferences/2027/AuthorInstructions",
        "https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip",
        "https://icml.cc/Conferences/2027/CallForPapers",
        "https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors",
    ]),
    ("ICLR", 2027): (9, [
        "https://iclr.cc/Conferences/2027/AuthorGuidelines",
        "https://iclr.cc/Conferences/2027/AIPolicyForAuthors",
    ]),
    ("CVPR", 2027): (8, ["https://cvpr.thecvf.com/Conferences/2027/AuthorGuidelines"]),
    ("NEURIPS", 2026): (9, ["https://neurips.cc/Conferences/2026/MainTrackHandbook"]),
}

MANUAL = {
    "ACL": {
        "route": "Select the eligible ARR cycle, then commit the reviewed version to ACL on time. Check long vs short and the track.",
        "template": "Check the ACL review template, two 7.7 cm columns, 0.6 cm gutter, line numbers, fonts and legibility.",
        "limits_content": "Discuss constraints honestly in Limitations. Move any new methods, results or analysis back into the page budget.",
        "ethics": "Verify consent, data licenses, participant protection and ethics approvals as applicable. Ethical Considerations is optional.",
        "responsible_nlp": "Complete the Responsible NLP checklist truthfully. Give precise section pointers and justify non-applicable items.",
        "preprint": "Confirm the declared preprint status and observe any binding embargo. Check self-citations and supplementary anonymity.",
        "originality": "Check prior publication, simultaneous review, commitment overlaps and related concurrent submissions. Explain the differences.",
        "resubmission": "For revisions, link the previous ARR submission, document changes and address reviews. Verify author change rules.",
        "profiles": "Verify all authors and service contributors have current OpenReview affiliations, emails, status, ORCID and applicable bibliography links.",
        "caps": "Check the 20-paper author cap and five-paper first or joint-first author cap. Confirm the author list before the deadline.",
        "service": "For guaranteed review, check a qualified contributor has vouched for at most two papers and registered within 48 hours after the deadline.",
        "withdrawal": "Check withdrawal timing and cycle eligibility. A prior reviewed ARR paper must follow the resubmission process.",
        "ai_content": "Check AI-assisted content against ACL policy. Identify generated material where required and verify citations, code and claims.",
        "appendices": "Keep the core argument self-contained. Check appendix layout, anonymous supplement access and AI use disclosures.",
    },
    "ICML": {
        "template": "Use the ICML 2027 LaTeX review style, two columns, correct running title, line numbers and unmodified fonts and spacing.",
        "packaging": "Combine main paper, references and appendices in one submission PDF. Check the live portal size limit and separate supplement rules.",
        "impact_content": "Assess beneficial and harmful societal consequences and ethical issues. Ensure the impact section adds no technical results.",
        "disclosure_content": "State substantive AI uses and how outputs were checked, or explicitly state none. Routine editing alone is exempt from detail.",
        "supplements": "Anonymize code, data, paths, archives and repository history. Include anonymized manuscripts for anonymous references.",
        "originality": "Check overlap with published or concurrent work and the dual submission rules, including related work by overlapping authors.",
        "registration": "Check abstract registration, full-paper deadline, title and author-list consistency, profiles, conflicts and subject areas.",
        "fee": "Confirm payment by January 28 AoE or an approved waiver. A pending request is insufficient.",
        "caps": "Verify at most 20 submissions per author and committee service for authors on three or more papers.",
        "service": "Check reciprocal reviewer designation, eligibility, the six-designation cap and any no-eligible-reviewer exception.",
        "review_copy": "Inspect the first page for a review-mode title block. Remove identifying acknowledgments and accepted-version notices.",
        "integrity": "Verify citations, generated material, consent, licenses, evidence and ethical compliance. Check all authors approved the upload.",
    },
    "ICLR": {"ai_content": "Match the AI-use section to the submission form. Check the required disclosures and author responsibilities.",
             "supplements": "Check author caps, service commitments, conflicts, anonymity and appendix placement after references."},
    "CVPR": {"llm_content": "Disclose tools, affected parts and extent, including grammar edits, or state none. Check the author cap and review duties.",
             "supplements": "Only references and the LLM Usage Statement may exceed eight pages. Move supplementary content to its own upload."},
    "NEURIPS": {"checklist_content": "Keep the completed checklist in the paper, with justified answers and section pointers. Confirm the main-track portal and template."},
}

HEADINGS = {
    "references": r"references|bibliography",
    "conclusion": r"conclusions?(?: and (?:future work|discussion))?|discussion and conclusions?",
    "limitations": r"limitations",
    "ethics": r"ethical considerations|ethics statement",
    "impact": r"(?:broader )?impact statement|broader impacts?",
    "ai": r"(?:generative )?ai (?:disclosure(?: statement)?|use(?: statement)?|usage(?: statement)?)|(?:statement (?:of|on) )?use of (?:generative )?ai|llm usage statement",
    "checklist": r"(?:neurips )?paper checklist|neurips checklist",
    "acknowledgments": r"acknowledg(?:e)?ments?",
    "reproducibility": r"reproducibility statement",
    "appendix": r"(?:appendix|appendices)(?: [a-z0-9](?:[.:] .*)?)?",
}
HEADING = re.compile(
    r"^\s*(?:#+\s*)?(?P<num>\d+(?:\.\d+)*\.?\s+)?"
    + "(?:" + "|".join(f"(?P<{k}>{v})" for k, v in HEADINGS.items()) + r")[.:]?\s*$", re.I
)
_INLINE_SECTION = re.compile(
    r"^(.{2,64}?)(?:[:：]|\s+[-–—])\s+(.+)$"
)
_PLACEHOLDER = re.compile(
    r"^[\s\[({<*_]*(?:to[ -]?do|tbd|placeholder|insert here|to be (?:added|completed|filled in))\b", re.I
)


def _section_lines(pages: list[str]) -> list[tuple[int, str]]:
    """Recover section boundaries from PDF line breaks while preserving page positions."""
    lines = [[" ".join(line.split()) for line in page.splitlines()
              if line.strip() and not line.strip().isdigit()] for page in pages]
    first = Counter(page[0] for page in lines if page)
    result = []
    for number, page in enumerate(lines, 1):
        start = len(result)
        i = 0
        while i < len(page):
            line = page[i]
            i += 1
            inline = _INLINE_SECTION.fullmatch(line)
            if inline and HEADING.fullmatch(inline[1]):
                result.extend([(number, inline[1]), (number, inline[2])])
                continue
            if len(line) < 60 and i < len(page) and not HEADING.fullmatch(line):
                joined = line + " " + page[i]
                if HEADING.fullmatch(joined):
                    line = joined
                    i += 1
            result.append((number, line))
        # Compare only the first line, after recovering wrapped and inline headings.
        if (len(result) > start + 1 and first[page[0]] >= 3 and len(page[0]) < 150
                and not HEADING.fullmatch(result[start][1]) and HEADING.fullmatch(result[start + 1][1])):
            del result[start]
    return result


TRAILING = {
    "ACL": {"limitations", "ethics"}, "ICML": {"impact", "ai"},
    "ICLR": {"ai", "ethics", "reproducibility"}, "CVPR": {"ai"}, "NEURIPS": {"checklist"},
}


def _acl_page(page, rows):
    """ACL review style uses A4, two 77 mm columns and an outer line ruler."""
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    ruler = set()
    left = right = 0
    anonymous = False
    for block in page.get_text("dict", flags=flags)["blocks"]:
        for line in block.get("lines", []):
            x, y, end, _ = line["bbox"]
            value = " ".join("".join(s["text"] for s in line["spans"]).split())
            if (end < 50 or x > 545) and re.fullmatch(r"\d{3,4}", value):
                ruler.add(value)
            if not (50 < x < 545 and 60 < y < 780 and value and not value.isdigit()):
                continue
            rows.append((x, value))
            if y < 220 and "anonymous acl submission" in value.lower():
                anonymous = True
            if len(value) >= 25 and any(10.4 <= s["size"] <= 11.6 and
                                        re.search("times|nimbusrom|termes", s["font"], re.I)
                                        for s in line["spans"]):
                left += abs(x - 70.9) < 13 and end <= 296
                right += abs(x - 306.1) < 13 and end <= 531
    return {"anonymous": anonymous, "ruler": len(ruler) >= 10,
            "columns": min(left, right) >= 6 and left + right >= 24,
            "a4": abs(page.rect.width - 595) <= 3 and abs(page.rect.height - 842) <= 3}


def _acl_layout(pages, main, add):
    body = pages[:main]
    missing = []
    if not all(p["a4"] for p in pages):
        missing.append("A4")
    if not pages[0]["anonymous"]:
        missing.append("anonymous title block")
    # Allow for full-page figures and a partial last page.
    if sum(p["ruler"] for p in body) <= main // 2:
        missing.append("line numbers")
    if sum(p["columns"] for p in body) <= main // 2:
        missing.append("two columns of 11 pt Times text")
    if missing:
        add("layout", "risk", "Use the official ACL review template. Check " + ", ".join(missing) + ".",
            layout_issues=missing)
    else:
        add("layout", "pass", "Visible features match the anonymous ACL review layout on A4.")


def _icml_page(page, number: int, text: str, rows) -> tuple[str, dict[str, bool]]:
    """Visible anchors measured in points on the official ICML 2027 review example."""
    rules = [d["rect"].y0 for d in page.get_drawings()
             if abs(d["rect"].x0 - 55.4) <= 5 and abs(d["rect"].width - 486) <= 6
             and d["rect"].height <= 2]
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    lines = [line for block in page.get_text("dict", flags=flags)["blocks"]
             for line in block.get("lines", [])]
    ruler = set()
    left = right = wide = typeset = 0
    header = anonymous = False
    for line in lines:
        x, y, end, _ = line["bbox"]
        value = "".join(s["text"] for s in line["spans"]).strip()
        if x >= 45 and 62 < y < 732 and value and not value.isdigit():
            rows.append((x, " ".join(value.split())))
        if 105 < y < 240 and re.match(r"Anonymous\s+Authors(?:\b|\d)", value, re.I):
            anonymous = True
        if end < 46 and re.fullmatch(r"\d{3,4}", value):
            ruler.add(value)
        if 30 < y < 56 and x > 45 and len(value) > 2:
            header = True
        if not (65 < y < 728 and len(value) >= 25):
            continue
        if x < 80 and end > 350:
            wide += 1
        if (abs(x - 55.4) < 13 and end <= 296) or (abs(x - 307.4) < 13 and end <= 549):
            if x < 296:
                left += 1
            else:
                right += 1
            if any(9.5 <= s["size"] <= 10.5 and re.search("times|nimbusrom|termes", s["font"], re.I)
                   for s in line["spans"]):
                typeset += 1
    running = header and any(abs(y - 57.6) < 4 for y in rules)
    if number > 1 and running:
        # A running title above References must not add a main-text page.
        text = page.get_text(clip=pymupdf.Rect(0, 62, page.rect.width, page.rect.height))
    normalized = " ".join(re.sub(r"-\s*\n", "", text.lower()).split())
    return text, {
        "letter": abs(page.rect.width - 612) <= 3 and abs(page.rect.height - 792) <= 3,
        "title": (any(abs(y - 72.5) < 4 for y in rules) and any(105 < y < 200 for y in rules)
                  and anonymous),
        "notice": "under review by the international conference on machine learning" in normalized,
        "ruler": len(ruler) >= 45,
        "running": running,
        "columns": min(left, right) >= 6 and left + right >= 24 and wide < 8,
        "body": typeset >= 15,
    }


def _icml_layout(pages: list[dict[str, bool]], main: int, add):
    """Require a review layout across the body, allowing figures and a short final page."""
    first = pages[0]
    missing = []
    if not all(p["letter"] for p in pages):
        missing.append("US Letter")
    if not first["title"]:
        missing.append("anonymous title block")
    if not first["notice"]:
        missing.append("review notice")
    # Permit a minority of float-heavy pages, but require review marks throughout.
    body = pages[:main]
    if any(not p["ruler"] for p in body):
        missing.append("line numbers")
    if any(not p["running"] for p in body[1:]):
        missing.append("running header")
    if sum(p["columns"] for p in body) <= main // 2:
        missing.append("two-column body")
    if sum(p["body"] for p in body) <= main // 2:
        missing.append("10 pt Times text")
    if missing:
        add("layout", "risk", "Use the official ICML 2027 review template. Check " + ", ".join(missing) + ".",
            layout_issues=missing)
    else:
        add("layout", "pass", "Visible features match the ICML 2027 review layout. Confirm the style file.")


def _scan_pdf(path: Path, profile: str, add, layout) -> list[str]:
    """Return extracted pages to this process only. Restrict diagnostics to counts and locations."""
    rows = []
    pages, sizes, margins, hidden, fonts, uris = [], [], [], [], set(), []
    with pymupdf.open(path) as doc:
        if doc.needs_pass or not doc.is_pdf or not doc.page_count:
            raise ValueError("Locked, empty or wrong format")
        author = (doc.metadata.get("author") or "").strip().lower()
        named = author and not re.fullmatch(r"anonymous(?: authors?)?|anon|unknown", author)
        add("metadata", "review" if named else "pass",
            "Clear identifying PDF author metadata." if named else "No obvious author value in PDF metadata.")
        for n, page in enumerate(doc, 1):
            text = page.get_text()
            if profile == "ICML":
                text, cues = _icml_page(page, n, text, rows)
                layout.append(cues)
            elif profile == "ACL":
                layout.append(_acl_page(page, rows))
            pages.append(text)
            uri_list = [a.get("uri", "") or "" for a in page.get_links()]
            uris.extend(uri_list)
            rect = page.rect
            expected = {"ACL": (595, 842), "ICML": (612, 792)}.get(profile)
            if expected and (abs(rect.width - expected[0]) > 3 or abs(rect.height - expected[1]) > 3):
                sizes.append(n)
            # ACL rounds the text height to whole lines. Final glyphs can reach 66 pt from the bottom.
            if profile == "ACL" and any(
                (x < 67 or y < 67 or x1 > rect.width - 67 or y1 > rect.height - 65)
                and not w.isdigit() for x, y, x1, y1, w, *_ in page.get_text("words")
            ):
                margins.append(n)
            if any(span["type"] == 3 or span.get("opacity") == 0 for span in page.get_texttrace()):
                hidden.append(n)
            fonts.update(f[0] for f in page.get_fonts() if f[2] == "Type3")
        if profile in {"ICML", "ACL"}:
            check_references(rows, HEADING, add, profile)
        if expected:
            size = "A4" if profile == "ACL" else "US Letter"
            add("paper_size", "review" if sizes else "pass",
                f"Check {size} template. Mismatch on pages {sizes[:8]}." if sizes else f"All pages are {size}.")
        if profile == "ACL":
            add("margins", "review" if margins else "pass",
                f"Inspect text near the 2.5 cm margins on pages {margins[:8]}." if margins else "No obvious text outside ACL margins.")
        add("hidden_text", "review" if hidden else "pass",
            f"Inspect invisible text or OCR layers on pages {hidden[:8]}." if hidden else "No invisible text spans detected.")
        add("fonts", "review" if fonts else "pass", f"{len(fonts)} Type 3 fonts detected. Check embedding and readability.")
        add("link_targets", "review" if any(re.search(r"github|gitlab|dropbox|drive\.google|mailto:", u, re.I) for u in uris)
            else "pass", f"Scanned {len(uris)} URI targets for repository, sharing and email links. Verify anonymity.")
    return pages


def inspect_submission(path: Path, venue: str, year: int | None, *, paper_type: str = "main",
                       page_limit: int | None = None) -> dict[str, Any]:
    """Review-format risk indicators. Never infer editorial decisions or modify scores."""
    name = venue.strip().upper()
    if paper_type not in {"long", "short", "main", "other"} or (paper_type in {"long", "short"} and name != "ACL"):
        raise ValueError("Select long or short only for ACL. Use main or other for other venues.")
    if page_limit is not None and page_limit <= 0:
        raise ValueError("A page limit must be positive.")
    if name == "ACL" and paper_type == "main":
        paper_type = "long"
    limit, sources = PROFILES.get((name, year), (None, [])) if paper_type != "other" else (None, [])
    profile = name if sources else ""
    if profile == "ACL" and paper_type == "short":
        limit = 4
    checks = []

    def add(rule, status, detail, **context):
        checks.append(dict(rule=rule, status=status, detail=detail, **context))

    if page_limit and limit and page_limit != limit:
        add("override", "review", f"Local limit {page_limit} differs from the published {limit}. Check the selected track.")
    budget = limit or page_limit
    result = dict(venue=name, year=year, paper_type=paper_type, profile=profile or "general",
                  page_limit=budget, sources=sources, checks=checks, main_pages=None)

    def finish():
        result["counts"] = dict(Counter(c["status"] for c in checks))
        return result

    if not profile:
        add("policy", "manual", "No verified policy for this edition and track. Confirm page budget, exclusions, template, statements and deadlines.")
        if name in {"ISCA", "MICRO", "HPCA", "ASPLOS"}:
            add("architecture", "manual", "Check appendix rules, artifact declarations, prior workshop overlap and cycle-specific resubmission rules.")
        if name in {"EMNLP", "ACL", "NAACL"}:
            add("nlp", "manual", "Confirm ARR route, short or long limit, Limitations, Responsible NLP checklist and service requirements.")
    pdf = path.suffix.lower() == ".pdf"
    layout = []
    if pdf:
        try:
            pages = _scan_pdf(path, profile, add, layout)
            if not profile:
                # No track-specific exemptions. Match manuscript loading, including
                # running headers and the original page positions of empty pages.
                cleaned, _, _ = _extract_cleaned_pages(path)
                result["main_pages"] = count_main_body_pages_from_pages(cleaned)
        except (ValueError, RuntimeError, OSError, pymupdf.FileDataError):
            add("file", "blocked", "Cannot inspect the submission PDF. Check encryption, file integrity and access.")
            return finish()
        if profile == "ICML":
            size = path.stat().st_size
            add("file_size", "risk" if size > 50_000_000 else "pass",
                f"{size / 1e6:.2f} MB against the 50 MB submission limit. Verify the live portal.")
    else:
        pages = [path.read_text(encoding="utf-8")]
        add("format", "manual", "Text input. Verify the exported PDF, size, fonts, layout, links and metadata separately.")
    result["total_pages"] = len(pages) if pdf else None
    text = "\n".join(pages)
    sparse = not text.strip() or (pdf and any(len(p.strip()) < 10 for p in pages))
    if sparse:
        add("extraction", "review", "Little or no text on some pages. Inspect scans, figures and missing sections manually.")
    lines = _section_lines(pages)
    marks = {}
    for i, (page, line) in enumerate(lines):
        match = HEADING.fullmatch(line)
        if match:
            marks.setdefault(match.lastgroup, (i, page, bool(match["num"])))
    ref = marks.get("references", (len(lines),))[0]
    add("references", "pass" if "references" in marks else "review",
        "References heading located." if "references" in marks else "Confirm the bibliography and where the page budget ends.")
    if pdf and budget and not sparse:
        ends = {"references"} | TRAILING.get(profile, set())
        boundary = min([marks[h][0] for h in ends if h in marks] + [len(lines)])
        # An early statement cannot exempt later technical sections from the budget.
        for i in range(boundary + 1, ref):
            if re.fullmatch(r"(?:#+\s*)?(?:\d+(?:\.\d+)*\.?\s+)?(?:methods?|methodology|evaluation|experiments?|results|discussion|conclusions?)", lines[i][1], re.I):
                add("order", "review", "Main content may follow an exempt section. Check placement and count through the final technical section.")
                boundary = min([marks[h][0] for h in ends if h in marks and marks[h][0] > i] + [len(lines)])
        main = max((p for p, _ in lines[:boundary]), default=0) if profile else result["main_pages"]
        result["main_pages"] = main
        status = "review" if not main or (main > budget and (not limit or boundary == len(lines))) else (
            "risk" if main > budget else "pass")
        unit = "page" if main == 1 else "pages"
        detail = f"Estimated {main} {unit} of main text. The limit is {budget}."
        if limit:
            minimum = limit - 2
            result["local_min_pages"] = minimum
            if main < minimum:
                status = "risk"
                detail += f" P-Accept flags drafts below {minimum} pages as a local precaution."
            else:
                detail += f" P-Accept minimum is {minimum}."
        elif main < budget - 2:
            # A local budget alone does not establish a venue rule.
            status = "review"
            detail += " This draft is more than two pages below an unverified budget."
        add("length", status, detail + " Check mixed pages and section boundaries.")
        if profile == "ACL":
            _acl_layout(layout, main, add)
        elif profile == "ICML":
            _icml_layout(layout, main, add)
    else:
        add("length", "manual", f"Count main content on the rendered PDF. Page budget: {budget or 'unverified'}.")
    if "appendix" in marks and (marks["appendix"][0] < ref or profile == "CVPR"):
        add("appendix", "review", "Check appendix placement and whether it must be separate or counts against the main limit.")
    patterns = {
        "email": (r"[\w.+-]+@[\w.-]+\.[a-z]{2,}", "Inspect contact details. Remove author identifiers."),
        "links": (r"github\.com|gitlab\.com|drive\.google|dropbox\.com|bitbucket\.org",
                  "Check authorship, history and access logs. ARR disallows download tracking links." if profile == "ACL"
                  else "Check for identifying repository owners, histories and access logs."),
        "instructions": (r"ignore (?:all |the )?(?:previous|prior) instructions|give (?:this|the) paper (?:a )?high score",
                         "Inspect possible reviewer-directed instructions, including examples in research on prompting."),
        "template": (r"your paper title|author name\s+affiliation|insert (?:abstract|title) here",
                     "Remove remaining template placeholders."),
    }
    # The anonymous review style prints this exact placeholder in the correspondence footnote.
    if profile == "ICML" and pdf:
        footnote = r"Correspondence to:\s*Anonymous\s+Au(?:-\s*)?thor\s*<anon\.email@domain\.com>"
        pages[0] = re.sub(footnote, "Anonymous correspondence", pages[0], count=1)
    for rule, (pattern, action) in patterns.items():
        hits = [i for i, p in enumerate(pages, 1) if re.search(pattern, p, re.I)]
        add(rule + "_scan", "review" if hits else "pass", (action + (f" Pages {hits[:8]}." if pdf else ""))
            if hits else f"No obvious {rule} pattern in extracted text.")
    if profile in {"ACL", "ICML"}:
        header = pages[0].split("Abstract", 1)[0]
        likely_named = re.search(r"\b(university|institute of|department of|corresponding author|accepted at)\b", header, re.I)
        if likely_named and not re.search(r"\banonymous\b", header, re.I):
            add("title_block", "review", "Check possible affiliations or author identifiers before the abstract on page one.")
        if profile == "ACL" and re.search(r"dropbox\.com", text, re.I):
            add("tracking", "review", "Check whether this is a submission file link. Replace any service that tracks downloads.")
    if "acknowledgments" in marks:
        add("acknowledgments", "review", "Check funding, names and acknowledgments for identifying information.")

    def section(key, title, before_refs=True):
        if key not in marks:
            add(key, "review" if sparse or not pdf or not profile else "risk",
                f"Could not locate {title}. Verify the heading and add the required content if missing.",
                missing_section=title)
            return
        i, p, numbered = marks[key]
        location = f"Page {p}" if pdf else "Text"
        if i + 1 == len(lines) or HEADING.fullmatch(lines[i + 1][1]) or _PLACEHOLDER.match(lines[i + 1][1]):
            add(key, "risk", f"{location}. {title} looks empty or unfinished.")
        elif before_refs and i > ref:
            add(key, "review" if key == "ai" else "risk", f"{location}. Move {title} before references to follow author instructions.")
        elif key == "limitations" and i < marks.get("conclusion", (-1,))[0]:
            add(key, "review", "Place Limitations after the conclusion. Check whether later content counts toward the page limit.")
        elif profile == "ICML" and key == "ai" and numbered:
            add(key, "review", "Make AI Disclosure Statement unnumbered to match the author instructions.")
        else:
            if key == "ai" and profile in {"ICML", "CVPR"} and title.lower() not in lines[i][1].lower():
                add(key, "review", f"{location}. A possible disclosure was found. Confirm the heading matches {title}.")
            else:
                add(key, "pass", f"{location}. Located {title}. Verify its substance manually.")

    if profile == "ACL":
        section("limitations", "Limitations")
    elif profile == "ICML":
        section("impact", "Impact Statement")
        section("ai", "AI Disclosure Statement")
    elif profile == "ICLR":
        section("ai", "AI use statement", False)
    elif profile == "CVPR":
        section("ai", "LLM Usage Statement", False)
    elif profile == "NEURIPS":
        section("checklist", "NeurIPS Paper Checklist", False)
    add("identity", "manual", "Inspect names, affiliations, self-references, demos, supplements, metadata and figures under the venue's anonymity rules.")
    add("portal", "manual", "Confirm track, dates, conflicts, originality, authorship, required forms and matching files in the submission portal.")
    for rule, detail in MANUAL.get(profile, {}).items():
        add(rule, "manual", detail)
    return finish()
