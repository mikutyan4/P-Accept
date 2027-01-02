"""Blind preprocessing, sanitization, cryptographic shuffling, and leakage auditing.

Ensures zero leakage of author identities, affiliations, venues, publication status,
copyright blocks, award badges, URLs, emails, or OpenReview decisions into evaluator prompts.
"""

from __future__ import annotations

import json
import re
import secrets
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

# ---------------------------------------------------------------------------
# Leakage audit patterns (must have ZERO matches after sanitization)
# ---------------------------------------------------------------------------

AUDIT_PATTERNS: dict[str, re.Pattern[str]] = {
    "venue_banner": re.compile(
        r"(?i)\b(?:"
        r"published\s+as\s+a\s+conference\s+paper|"
        r"under\s+review\s+as\s+a\s+conference\s+paper|"
        r"accepted\s+(?:at|to|for\s+publication\s+in)|"
        r"proceedings\s+of\s+the(?:\s+\d+(?:st|nd|rd|th))?|"
        r"international\s+symposium\s+on\s+computer\s+architecture|"
        r"architectural\s+support\s+for\s+programming\s+languages|"
        r"international\s+symposium\s+on\s+microarchitecture|"
        r"high[- ]performance\s+computer\s+architecture|"
        r"international\s+conference\s+on\s+learning\s+representations|"
        r"neural\s+information\s+processing\s+systems|"
        r"international\s+conference\s+on\s+machine\s+learning|"
        r"medical\s+image\s+computing\s+and\s+computer[- ]assisted\s+intervention"
        r")\b"
    ),
    "venue_acronym": re.compile(
        r"\b(?:ICLR|NeurIPS|NIPS|ICML|ISCA|ASPLOS|HPCA|CVPR|ECCV|ICCV|EMNLP|OSDI|SOSP|SIGMOD|VLDB|ISSCC|ICCAD|AAAI|IJCAI|KDD|SIGGRAPH|USENIX|NDSS|MICCAI)\b|"
        # These are also everyday technical terms ("an 8-bit DAC", "the ACL table"), so they need a year: DAC '24, ACL 2023
        r"\b(?:MICRO|ACL|DAC|DATE|CHI|CCS)(?=[^\S\n]?[-–]?[^\S\n]?(?:['’][^\S\n]?\d{2}\b|(?:19|20)\d{2}\b))"
    ),
    "publisher_copyright": re.compile(
        r"(?i)(?:"
        r"©\s*\d{4}|"
        r"copyright\s*(?:©|\(c\))?\s*\d{4}|"
        r"permission\s+to\s+make\s+digital\s+or\s+hard\s+copies|"
        r"acm\s+reference\s+format|"
        r"authorized\s+licensed\s+use\s+limited\s+to|"
        r"acm\s+isbn|97[89]-[0-9]-[0-9]{3,5}-[0-9]{3,5}|"
        r"\bdoi\s*[:/]?\s*10\.\d{4,9}/|"
        r"10\.(?:1145|1109)/\S+"
        r")"
    ),
    "award_or_decision": re.compile(
        r"(?i)\b(?:"
        r"(?:best\s+paper(?:\s+award|\s+nominee|\s+finalist)?|"
        r"outstanding\s+paper|"
        r"best\s+student\s+paper|"
        r"best\s+resource\s+paper|"
        r"best\s+social\s+impact|"
        r"young\s+scientist\s+award|"
        r"distinguished\s+paper|"
        r"distinguished\s+artifact\s+award|"
        r"honorable\s+mention|"
        r"oral\s+presentation|"
        r"spotlight\s+presentation|"
        r"artifacts?\s+(?:evaluated|available|functional|reusable)|"
        r"(?:artifact|reproducibility|best\s+paper|award)\s+badge|"
        r"accept\s*:\s*(?:poster|oral|spotlight))\b|"
        r"accept\s*\(\s*(?:poster|oral|spotlight)\s*\)"
        r")"
    ),
    "arxiv_stamp": re.compile(r"(?i)\barxiv\s*:\s*\d{4}\.\d{4,5}(?:v\d+)?\b"),
    "email": re.compile(r"(?:\{[^{}\n]*\}|[A-Za-z0-9._%+-]+)@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "url": re.compile(r"(?i)(?:https?://\S+|www\.\S+|github\.com/\S+|huggingface\.co/\S+|gitlab\.com/\S+|[\w.-]+\.github\.io\b)"),
}

# Line-wrapped URLs: "https:\n//..." and URLs broken after "/" or "-" ("https://github.com/\nuser/repo")
_WRAPPED_URL_RE = re.compile(
    r"(?i)https?:\s*\n\s*//\S+|"
    r"(?:https?://|www\.|(?:github|gitlab|huggingface)\.(?:com|co)/|[\w.-]+\.github\.io)\S*[/-][^\S\n]*\n[^\S\n]*\S+"
)
# Non-whitespace control chars (excluding \x00 stripped separately), BMP/supp. PUA, and U+FFFD.
_DAMAGED_GLYPH_RE = re.compile(
    r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ue000-\uf8ff\ufffd\U000f0000-\U000ffffd\U00100000-\U0010fffd]+"
)
# Normalize typographic ligatures, non-breaking spaces, and full-width ASCII without
# running NFKC (which corrupts math like x²->x2, ℝⁿ->Rn, ½->1⁄2, and x₁->x1).
_PDF_COMPAT_TRANSLATION = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "st",
        "\ufb06": "st",
        "\u00a0": " ",
        "\u2007": " ",
        "\u202f": " ",
        "\u3000": " ",
        **{cp: cp - 0xFEE0 for cp in range(0xFF01, 0xFF5F)},
    }
)


def _normalize_pdf_compat(text: str) -> str:
    """Apply NFC plus targeted ligature/full-width normalization while preserving math notation."""
    return unicodedata.normalize("NFC", text).translate(_PDF_COMPAT_TRANSLATION)
_BARE_YEAR_LINE_RE = re.compile(r"^\s*(?:19|20)\d{2}\.?\s*$")

# Patterns stripped during sanitization
_LINE_DROP_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?i)^\s*(?:published|under\s+review|preprint|accepted)\s+as\s+a\s+conference\s+paper.*$"),
    re.compile(r"(?i)^\s*preprint\.?\s*(?:under\s+review|work\s+in\s+progress)?\.?\s*$"),
    re.compile(r"(?i)^\s*(?:ISCA|ASPLOS|MICRO|HPCA|ICLR|NeurIPS|ICML|OSDI|SOSP|DAC|MICCAI)\s*[’'\-]?\s*\d{2,4}.*$"),
    re.compile(r"(?i)^\s*\d{4}\s+(?:IEEE|ACM)\b.*$"),
    re.compile(r"(?i)^\s*(?:(?:ACM\s+Reference\s+Format|CCS\s+Concepts)\s*:?|(?-i:Keywords|KEYWORDS)\s*(?:[:.—–-]|$)).*$"),
    re.compile(r"(?i)^.*\bACM,\s+New\s+York,\s+NY,\s+USA\b.*$"),
    re.compile(r"(?i)^\s*\d{4},\s+[A-Za-z\-\s]+,\s+(?:USA|Netherlands|Japan|Republic of Korea|Korea|Germany|France|Canada|China|Italy|Spain|United Kingdom|UK|Austria|Switzerland)\..*$"),
    re.compile(r"(?i)^\s*Permission\s+to\s+make\s+digital\s+or\s+hard\s+copies.*$"),
    re.compile(r"(?i)^\s*(?:©|Copyright)\s*(?:\d{4}|by\s+the\s+author).*$"),
    re.compile(r"(?i)^\s*Authorized\s+licensed\s+use\s+limited\s+to.*$"),
    re.compile(r"(?i)^\s*(?:ACM\s+)?ISBN\b.*$"),
    re.compile(r"(?i)^\s*(?:https?://)?(?:dx\.)?doi\.org/\S+.*$"),
    re.compile(r"(?i)^\s*arXiv\s*:\s*\d{4}\.\d{4,5}.*$"),
    re.compile(r"(?i)^\s*Manuscript\s+submitted\s+to\s+ACM.*$"),
    re.compile(r"(?i)^\s*This\s+work\s+is\s+licensed\s+under\s+a\s+Creative\s+Commons.*$"),
    re.compile(r"(?i)^\s*(?:Best\s+Paper|Outstanding\s+Paper|Best\s+Student\s+Paper|Best\s+Resource\s+Paper|Best\s+Social\s+Impact|Young\s+Scientist\s+Award|Distinguished\s+Paper|Distinguished\s+Artifact\s+Award|Honorable\s+Mention|Artifacts?\s+(?:Evaluated|Available|Functional|Reusable)).*$"),
    re.compile(r"(?i)^.*\bsubmission\s*#?\d+.*(?:confidential|do\s+not\s+distribute).*$"),
    re.compile(r"(?i)^\s*[\*∗†‡§¶]?\s*(?:the\s+)?authors?\s+contributed\s+equally.*$"),
    _BARE_YEAR_LINE_RE,  # orphan bare year lines (e.g. "2027.")
    # Note: bare page numbers are stripped geometrically in page top/bottom margins inside
    # blind_pdf_file() rather than globally here, so stacked LaTeX fraction denominators
    # (e.g. "\gamma / 2" extracted as "γ\n2") inside display equations are never deleted.
]
_VISUAL_LINE_DROP_PATTERNS: list[re.Pattern[str]] = [
    p for p in _LINE_DROP_PATTERNS if p is not _BARE_YEAR_LINE_RE
]

# Section headers that terminate the main body (everything from here onward is stripped)
_SPACED_TERMINAL_HEADERS = "|".join(
    r"[^\S\r\n]+".join(header)
    for header in ("references", "acknowledgments", "acknowledgements", "appendix", "bibliography")
)
_TERMINAL_SECTION_RE = re.compile(
    r"(?im)^[^\S\r\n]*(?:(?:\d+(?:\.\d+)*|[IVX]+)\.?[^\S\r\n]*\r?\n[^\S\r\n]*)?"
    r"(?:#{1,4}[^\S\r\n]*|\*{2}[^\S\r\n]*|(?:\d+(?:\.\d+)*|[IVX]+)\.?[^\S\r\n]*)?"
    r"(?P<header>"
    r"(?:"
    r"acknowledg(?:e)?ments?(?:\s+and\s+disclosure\s+of\s+funding)?|"
    r"references|bibliography|"
    r"funding(?:\s+and\s+acknowledg(?:e)?ments?)?|"
    r"author\s+contributions?|"
    r"competing\s+interests?|"
    r"conflicts?\s+of\s+interest|"
    r"declaration\s+of\s+interests?|"
    r"ethic(?:s|al)\s+(?:statement|considerations?)|"
    r"impact\s+statement|"
    r"reproducibility\s+statement|"
    r"(?:broader|societal|social)\s+impacts?|"
    r"(?:the\s+)?use\s+of\s+(?:large\s+language\s+models?|llms?|generative\s+ai)|"
    r"(?:large\s+language\s+model|llm)\s+usage|"
    r"usage\s+of\s+(?:large\s+language\s+models?|llms?)|"
    r"(?:disclosure|statement)\s+on\s+(?:the\s+use\s+of\s+)?(?:large\s+language\s+models?|llms?)|"
    r"(?:(?:neurips|iclr|icml)\s+)?paper\s+checklist|"
    r"checklist|"
    r"artifact\s+(?:appendix|evaluation)|"
    r"appendix\b|"
    rf"{_SPACED_TERMINAL_HEADERS}"
    r")[^\S\r\n]*(?:\*{2})?[^\S\r\n]*[:.]?[^\S\r\n]*)\r?$"
)
_INLINE_TERMINAL_SECTION_RE = re.compile(
    r"(?m)^[^\S\r\n]*(?:(?:REFERENCES|ACKNOWLEDG(?:E)?MENTS)[:.]?|Acknowledg(?:e)?ments?[:.])[^\S\r\n]+\S"
)

# Abstract header detector. The LNCS run-in form "Abstract. We ..." is matched case-sensitively
# so a wrapped body line starting with "abstract. " is never taken as the heading.
_ABSTRACT_RE = re.compile(
    r"(?im)^(?:#{1,4}\s*|\*{2}\s*)?"
    r"(?:abstract(?:\*{2})?\s*(?:[—–:\-]\s*|\n|$)|(?-i:Abstract|ABSTRACT)\.\s+)"
)


@dataclass
class RawPaper:
    """Unblinded paper record prior to sanitization."""

    paper_id: str
    title: str
    raw_text: str
    authors: list[str] = field(default_factory=list)
    abstract: str = ""
    source_path: str = ""
    venue: str = ""
    year: int | None = None
    label: str = ""  # e.g., 'accept', 'reject', 'best_paper', 'regular', 'candidate'
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BlindedPaper:
    """Sanitized, anonymized paper safe to pass to an offline evaluator."""

    anon_id: str
    blind_text: str
    char_count: int
    audit_passed: bool
    audit_findings: list[str] = field(default_factory=list)
    visibility: dict[str, Any] = field(default_factory=dict)
    appendix_text: str = ""

    def full_blind_text_with_appendix(self, *, max_appendix_chars: int | None = None) -> str:
        """Return blind_text with sanitized technical appendix appended (used by Stage C)."""
        if (
            not self.appendix_text
            or "## Technical Appendix (Sanitized Proofs & Extended Results)" in self.blind_text
        ):
            return self.blind_text
        base = self.blind_text
        omitted_hdr = "\n\n## Technical Appendix\n[... technical appendix omitted"
        omitted_idx = base.find(omitted_hdr)
        if omitted_idx != -1:
            base = base[:omitted_idx]
        app = self.appendix_text
        if max_appendix_chars is not None and len(app) > max_appendix_chars:
            app, _ = _budget_technical_appendix(app, max_appendix_chars)
        return f"{base}\n\n## Technical Appendix (Sanitized Proofs & Extended Results)\n{app}"


@dataclass
class SealedPool:
    """A shuffled blind cohort plus its sealed identity map (never passed to evaluator)."""

    papers: list[BlindedPaper]
    key_map: dict[str, dict[str, Any]]  # anon_id -> ground truth info
    candidate_anon_id: str | None = None

    def save(self, arena_dir: str | Path, sealed_dir: str | Path | None = None) -> tuple[Path, Path]:
        """Write blind papers to `arena_dir` and sealed ground-truth map to `sealed_dir`."""
        arena = Path(arena_dir)
        arena.mkdir(parents=True, exist_ok=True)
        sealed = Path(sealed_dir) if sealed_dir else arena.parent / f"{arena.name}_sealed"
        sealed.mkdir(parents=True, exist_ok=True)

        for p in self.papers:
            (arena / f"{p.anon_id}.md").write_text(p.blind_text, encoding="utf-8")

        manifest_path = sealed / "sealed_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "candidate_anon_id": self.candidate_anon_id,
                    "key_map": self.key_map,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return arena, manifest_path


def _detect_pdf_title_and_authors(doc: pymupdf.Document) -> tuple[str, list[str]]:
    """Extract PDF title (metadata or largest-font Page 0 spans) and metadata author names."""
    meta = doc.metadata or {}
    meta_title = (meta.get("title") or "").strip()
    if not meta_title and len(doc):
        lines: list[tuple[str, float]] = []
        for block in doc[0].get_text("dict", sort=True)["blocks"]:
            for line in block.get("lines", []):
                spans = line["spans"]
                text = "".join(s["text"] for s in spans).strip()
                if not text:
                    continue
                if re.match(r"^(abstract|(?:1\.?\s+)?introduction)\b", text, re.I):
                    break
                if not _looks_like_banner_or_venue(text):
                    lines.append((text, max(s["size"] for s in spans)))
            else:
                continue
            break

        if lines:
            largest = max(size for _, size in lines)
            if any(size < largest - 0.5 for _, size in lines):
                meta_title = " ".join(text for text, size in lines if size >= largest - 0.5)

    meta_authors: list[str] = []
    meta_author_str = (meta.get("author") or "").strip()
    if meta_author_str:
        cleaned_meta = re.sub(r"\([^)]*\)", "", meta_author_str)
        for part in re.split(r"[,;&]|\band\b", cleaned_meta):
            name = part.strip()
            if 2 <= len(name.split()) <= 5 and len(name) >= 5:
                meta_authors.append(name)
    return meta_title, meta_authors


def _margin_number_lines(page: pymupdf.Page) -> dict[tuple[int, int], pymupdf.Rect]:
    """Map (block_no, line_no) -> bbox for bare 1-4 digit lines outside the body text column.

    These are submission line numbers. The body text column is the horizontal extent of all other text
    on the page. LaTeX lineno often puts the numbers inside the body text block as separate lines, so
    they are found per line rather than per block.
    """
    lines: dict[tuple[int, int], list[Any]] = {}
    for w in page.get_text("words") or []:
        lines.setdefault((int(w[5]), int(w[6])), []).append(w)
    numbers = {key: ws[0] for key, ws in lines.items() if len(ws) == 1 and re.fullmatch(r"\d{1,4}", str(ws[0][4]))}
    others = [w for key, ws in lines.items() if key not in numbers for w in ws]
    if not others:
        return {}
    body_x0 = min(float(w[0]) for w in others)
    body_x1 = max(float(w[2]) for w in others)
    return {
        key: pymupdf.Rect(w[:4])
        for key, w in numbers.items()
        if float(w[2]) <= body_x0 or float(w[0]) >= body_x1
    }


# Page-1 author footnote line: a footnote marker, then "Work done during an internship at X", "Now at Y", ...
_AFFILIATION_FOOTNOTE_RE = re.compile(
    r"(?im)^[^\S\n]*[\*∗†‡§¶‖⋆]+[^\S\n]*"
    r"(?:(?:part\s+of\s+)?(?:this\s+)?work\s+(?:was\s+)?(?:done|performed|conducted|completed)\b|(?:now|currently)\s+(?:at|with)\b)"
)


def _extract_cleaned_pages(pdf_path: str | Path, max_pages: int = 50) -> tuple[list[str], list[str], str]:
    """Extract per-page geometry-cleaned PDF text alongside metadata title and authors."""
    doc = pymupdf.open(str(pdf_path))
    meta_title, meta_authors = _detect_pdf_title_and_authors(doc)

    page_blocks_text: list[list[str]] = []
    line_page_counts: Counter[str] = Counter()

    num_pages = min(len(doc), max_pages)
    for page_idx in range(num_pages):
        page = doc[page_idx]
        h = float(page.rect.height) or 792.0
        w = float(page.rect.width) or 612.0
        blocks = page.get_text("blocks")

        # On page 0, detect where the two-column body starts (Abstract / Intro) so right-column
        # figures or prose at the same height never sort ahead of the left-column Abstract.
        page0_body_y0: float | None = None
        if page_idx == 0:
            for b in blocks:
                if len(b) < 7 or b[6] != 0:
                    continue
                btxt = str(b[4]).strip()
                if re.match(r"(?i)^(?:abstract\b|1\.?\s+introduction\b|I\.?\s+introduction\b)", btxt):
                    by0 = float(b[1])
                    if page0_body_y0 is None or by0 < page0_body_y0:
                        page0_body_y0 = by0

        # Text inside or below the top of a teaser figure above the Abstract is figure labels and caption
        # ("Instant NGP", "Ground Truth"), not the title/author preamble (as in _extract_pdf_known_authors).
        teaser_y0: float | None = None
        if page0_body_y0 is not None:
            fig_prims, tbl_prims = _collect_page0_visuals(page, w, h)
            teaser_y0 = min(
                (r.y0 for r in fig_prims + tbl_prims if r.width >= 0.20 * w and r.height >= 0.07 * h and r.y0 < page0_body_y0),
                default=None,
            )

        # Keep text blocks (type == 0), filter top/bottom margin running headers/footers on pages > 0
        kept: list[tuple[float, float, str]] = []
        seen_on_page: set[str] = set()
        margin_numbers = _margin_number_lines(page)
        for b in blocks:
            if len(b) < 7 or b[6] != 0:
                continue
            x0, y0, x1, y1, txt = float(b[0]), float(b[1]), float(b[2]), float(b[3]), str(b[4])
            if margin_numbers:
                txt = "\n".join(ln for i, ln in enumerate(txt.split("\n")) if (int(b[5]), i) not in margin_numbers)
            txt_clean = txt.strip()
            if not txt_clean:
                continue

            # Geometric header/footer filter:
            # - On page 1 (idx 0): strip extreme top proceedings banner (y1 < 0.065*h) & bottom footer (y0 > 0.92*h)
            # - On pages 2+: strip top running headers (y1 < 0.085*h) & bottom footers (y0 > 0.915*h)
            is_bare_page_num = bool(re.match(r"^\s*\d{1,4}\s*$", txt_clean))
            if is_bare_page_num and (y1 < 0.12 * h or y0 > 0.87 * h):
                continue
            if page_idx == 0:
                if y1 < 0.065 * h and _looks_like_banner_or_venue(txt_clean):
                    continue
                if teaser_y0 is not None and teaser_y0 + 4.0 < y1 <= page0_body_y0:
                    continue
                if y0 > 0.91 * h and (
                    _looks_like_copyright_or_footer(txt_clean) or len(txt_clean) < 120
                ):
                    continue
                # ACM copyright box often sits bottom-left of page 1 (x1 < 0.55*w and y0 > 0.70*h)
                if y0 > 0.65 * h and _looks_like_copyright_or_footer(txt_clean):
                    continue
                # Author footnotes ("∗Work done during an internship at ...", "†Now at ...") name affiliations
                if y0 > 0.65 * h and _AFFILIATION_FOOTNOTE_RE.search(txt_clean):
                    continue
            else:
                if y1 < 0.088 * h:
                    continue
                if y0 > 0.915 * h:
                    continue

            kept.append((x0, x1, y0, txt_clean))

            for ln in txt_clean.splitlines():
                norm_ln = re.sub(r"\s+", " ", ln).strip()
                if 4 <= len(norm_ln) <= 120:
                    seen_on_page.add(norm_ln)

        for ln in seen_on_page:
            line_page_counts[ln] += 1

        # Detect whether this page is genuinely two-column before applying column-bucket sorting.
        # On single-column pages (ICLR, NeurIPS, arXiv theory preprints), keep strict top-to-bottom
        # y0 reading order so centered short display equations stay inline with their paragraphs!
        preamble_cutoff = (page0_body_y0 - 0.005 * h) if page0_body_y0 is not None else (0.24 * h)
        left_prose = sum(
            1
            for x0, x1, y0, txt_clean in kept
            if (page_idx > 0 or y0 >= preamble_cutoff)
            and x0 < 0.45 * w
            and x1 < 0.55 * w
            and len(txt_clean) >= 80
        )
        right_prose = sum(
            1
            for x0, x1, y0, txt_clean in kept
            if (page_idx > 0 or y0 >= preamble_cutoff)
            and x0 > 0.46 * w
            and len(txt_clean) >= 80
        )
        is_two_col_page = left_prose >= 2 and right_prose >= 2

        ordered: list[tuple[int, float, str]] = []
        for x0, x1, y0, txt_clean in kept:
            if not is_two_col_page:
                col_key = 0
            else:
                is_left = x0 < 0.45 * w and x1 < 0.56 * w
                is_right = x0 > 0.44 * w
                col_key = 0 if (not is_left and not is_right) else (1 if is_left else 2)
                if page_idx == 0 and y0 < preamble_cutoff:
                    col_key = 0
            ordered.append((col_key, y0, txt_clean))
        ordered.sort(key=lambda t: (t[0], t[1]))

        page_blocks_text.append([t[2] for t in ordered])

    doc.close()

    # Drop any line repeated across >= 3 pages (running headers / footers that survived geometric bounds)
    repeated_lines = {ln for ln, cnt in line_page_counts.items() if cnt >= 3}

    out_pages: list[str] = []
    for blocks in page_blocks_text:
        cleaned_blocks: list[str] = []
        for blk in blocks:
            lines = []
            for ln in blk.splitlines():
                norm_ln = re.sub(r"\s+", " ", ln).strip()
                if norm_ln in repeated_lines:
                    continue
                lines.append(ln)
            if lines:
                cleaned_blocks.append("\n".join(lines))
        out_pages.append("\n\n".join(cleaned_blocks))

    return out_pages, meta_authors, meta_title


def extract_pdf_text_geometry_clean(pdf_path: str | Path, max_pages: int = 50) -> tuple[str, list[str], str]:
    """Extract PDF text using PyMuPDF block geometry, stripping running headers/footers.

    Returns:
        (cleaned_text, detected_metadata_authors, detected_metadata_title)
    """
    out_pages, meta_authors, meta_title = _extract_cleaned_pages(pdf_path, max_pages=max_pages)
    full_text = "\n\n".join(page for page in out_pages if page)
    # Rejoin hyphenated line breaks from two-column PDFs (e.g., "architec-\nture" -> "architecture")
    full_text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", full_text)
    return full_text, meta_authors, meta_title


def count_main_body_pages_from_pages(out_pages: list[str]) -> int:
    """Count PDF pages containing substantive main body before References/Appendix."""
    if not any(page.strip() for page in out_pages):
        return 0
    joined = "\n\n".join(out_pages)
    main_body, _, _ = split_body_and_technical_appendix(joined)
    main_end = len(main_body)
    offset = 0
    last_page = 1
    for idx, page_txt in enumerate(out_pages, start=1):
        page_end = offset + len(page_txt)
        if main_end >= page_end or (main_end - offset >= 80):
            last_page = idx
        offset = page_end + 2
    return last_page


def _looks_like_banner_or_venue(text: str) -> bool:
    return bool(
        re.search(
            r"(?i)(?:IEEE|ACM|ISCA|ASPLOS|MICRO|HPCA|ICLR|NeurIPS|ICML|MICCAI|Proceedings|Symposium|Conference|Preprint|arXiv|Under review|Published as)",
            text,
        )
    )


# Copyright and license notices ("Copyright 2025 by the author(s).", "licensed under a Creative Commons ..."),
# as opposed to prose that mentions copyright ("copyrighted books", "Copyright takedown methods").
_COPYRIGHT_NOTICE = (
    r"\bCopyright\s*:?\s*(?:©|\(c\)|\d{4}|held\b|by\b)|\bCopyrights\s+for\b|"
    r"(?:licensed|distributed)\s+under\s+(?:the\s+terms\s+(?:and\s+conditions\s+)?of\s+)?(?:a|the)\s+Creative\s+Commons"
)


def _looks_like_copyright_or_footer(text: str) -> bool:
    # "@" counts only in an email address (not "pass@1"), "IEEE" not in "IEEE 754", and "DOI" only as a word.
    return bool(
        re.search(
            rf"(?i)(?:Permission to make digital|ACM Reference Format|\bISBN\b|\bDOI\b|10\.1145|10\.1109|{_COPYRIGHT_NOTICE}|©|Authorized licensed use|Corresponding author|equal contribution|@[A-Za-z0-9-]+\.[A-Za-z]|\bIEEE\b(?!\s*-?\s*(?:754|802)))",
            text,
        )
    )


def _extract_names_from_preamble(preamble: str, *, title: str = "") -> list[str]:
    """Heuristically extract author names from the stripped title-to-abstract preamble."""
    names: list[str] = []
    title_norm = re.sub(r"\s+", " ", title or "").strip().lower()
    skip_words = {
        "university", "institute", "college", "school", "department", "laboratory",
        "lab", "center", "centre", "research", "corporation", "corp", "inc", "ltd",
        "google", "microsoft", "meta", "nvidia", "intel", "amd", "alibaba", "tencent",
        "huawei", "samsung", "amazon", "apple", "ibm", "china", "usa", "united",
        "states", "kingdom", "japan", "korea", "germany", "france", "canada",
        "switzerland", "beijing", "shanghai", "california", "massachusetts",
        "computer", "science", "engineering", "electrical", "integrated", "circuits",
        "abstract", "keywords", "introduction", "preprint", "anonymous", "authors",
        "speculative", "decoding", "parallel", "architecture", "accelerator", "memory",
        "system", "systems", "network", "networks", "model", "models", "learning",
        "computing", "processing", "hardware", "software", "cache", "hybrid", "bonding",
        "dynamic", "refresh", "thermal", "scaling", "digital", "agent", "swarms",
        "edge", "bandwidth", "efficient", "adaptive", "computation", "proactive",
        "streaming", "inference", "training", "quantization", "transformer", "attention",
    }
    for ln in preamble.splitlines():
        ln = re.sub(r"[∗*†‡§¶0-9,]+", " ", ln).strip()
        if not ln or "@" in ln or "http" in ln.lower() or ":" in ln:
            continue
        words = ln.split()
        if 2 <= len(words) <= 4:
            cand = " ".join(words)
            if title_norm and cand.lower() in title_norm:
                continue
            # Check title-case name heuristic
            if all(w[0].isupper() and w.isalpha() and len(w) >= 2 for w in words):
                if not any(w.lower() in skip_words for w in words):
                    names.append(cand)
    return names


def _strip_preamble_keep_from_abstract(
    text: str, explicit_abstract: str = "", title: str = ""
) -> tuple[str, str, list[str]]:
    """Strip title/author/affiliation preamble and split into (abstract, body, preamble_names)."""
    m = _ABSTRACT_RE.search(text)
    preamble_names: list[str] = []
    if m:
        preamble = text[: m.start()]
        # Skip the first 2 lines (likely title) when extracting author names from preamble
        preamble_lines = [l for l in preamble.splitlines() if l.strip()]
        if len(preamble_lines) > 2:
            preamble_names = _extract_names_from_preamble("\n".join(preamble_lines[1:]), title=title)
        rest = text[m.end() :].strip()
    else:
        # Fallback: drop first 12 lines if they contain emails/affiliations
        lines = text.splitlines()
        cut = 0
        for i, ln in enumerate(lines[:35]):
            if re.search(r"(?i)^\s*(?:#{1,3}\s*)?(?:1\.?\s+|I\.?\s+)?introduction\b", ln):
                cut = i
                break
        if cut > 0:
            preamble_names = _extract_names_from_preamble("\n".join(lines[1:cut]), title=title)
            rest = "\n".join(lines[cut:]).strip()
        else:
            rest = text.strip()

    # Split abstract from introduction/body if possible
    intro_m = re.search(
        r"(?im)^(?:#{1,4}\s*|\*{2}\s*)?(?:1\.?\s+|I\.?\s+)?introduction\b.*$",
        rest,
    )
    if intro_m and intro_m.start() < 4500:
        abstract_text = rest[: intro_m.start()].strip()
        body_text = rest[intro_m.start() :].strip()
    elif explicit_abstract:
        abstract_text = explicit_abstract.strip()
        body_text = rest
    else:
        # Take first ~1500 chars or first 2 paragraphs as abstract
        paras = [p.strip() for p in re.split(r"\n\s*\n", rest) if p.strip()]
        if len(paras) >= 2 and len(paras[0]) <= 2500:
            abstract_text = paras[0]
            body_text = "\n\n".join(paras[1:])
        else:
            abstract_text = rest[:1500].strip()
            body_text = rest[1500:].strip()

    return abstract_text, body_text, preamble_names


def retrieval_text(paper: RawPaper) -> str:
    """Use the same abstract for catalog previews, peer download and local selection."""
    if (paper.abstract or "").strip():
        return paper.abstract.strip()
    if _ABSTRACT_RE.search(paper.raw_text):
        abstract, body, _ = _strip_preamble_keep_from_abstract(paper.raw_text, title=paper.title)
        return abstract or body or paper.raw_text
    # Without an abstract heading, the splitter can mistake a short page label or
    # a title for a complete abstract. Prefer the introduction or the full opening.
    if Path(paper.source_path or "").suffix.lower() == ".pdf":
        intro = re.search(r"(?im)^\s*(?:1\.?\s+|I\.?\s+)?introduction\b", paper.raw_text[:4500])
        if intro:
            return paper.raw_text[intro.start():].lstrip()
    return paper.raw_text


_EXPLICIT_APPENDIX_HEADER_RE = re.compile(
    r"(?m)^[^\S\r\n]*(?:(?:#{1,4}|\*{2})[^\S\r\n]*)?"
    r"(?P<header>(?:"
    r"(?:Appendix|APPENDIX)"
    r"(?:[^\S\r\n]+(?:Contents|CONTENTS|Overview|OVERVIEW|Index|INDEX|(?:for|FOR)[^\S\r\n]+\S+|(?-i:[A-Z0-9]+)(?:\.\d+)*))?"
    r"(?!\.\d)(?![),;])(?:[^\S\r\n]*[:.\-–—][^\S\r\n]+[^\r\n]+|[^\S\r\n]+(?=[A-Z])[^\r\n]{2,90}|[^\S\r\n]*[.:])?|"
    r"(?:Technical\s+Appendic(?:es|x)|TECHNICAL\s+APPENDIC(?:ES|X)|Supplementary\s+Material(?:s)?|SUPPLEMENTARY\s+MATERIAL(?:S)?)"
    r"(?:[^\S\r\n]+(?:and|AND)[^\S\r\n]+(?:Supplementary|SUPPLEMENTARY)[^\S\r\n]+(?:Material(?:s)?|MATERIAL(?:S)?))?"
    r"(?![),;])(?:[^\S\r\n]*[:.\-–—][^\S\r\n]+[^\r\n]+|[^\S\r\n]*[.:])?"
    r"))[^\S\r\n]*(?:\*{2})?[^\S\r\n]*\r?$"
)

# Lettered or Roman section headers appearing AFTER the main body terminates (supports both
# same-line "A. Background" / "A.1 Setup" and PDF line-wrapped "A\nIMPLEMENTATION DETAILS").
_POST_BODY_WRAPPED_SECTION_RE = re.compile(
    r"(?m)^[^\S\r\n]*(?:(?:#{1,4}|\*{2})[^\S\r\n]*)?"
    r"(?P<label>[A-Z](?:\.\d+)*|(?:II|III|IV|VI|VII|VIII|IX|I|V|X))\.?[^\S\r\n]*(?:\*{2})?\r?\n"
    r"(?:[^\S\r\n]*\r?\n)?"
    r"[^\S\r\n]*(?P<title>[A-Z0-9][^\r\n]{1,105})\r?$"
)
_POST_BODY_INLINE_SECTION_RE = re.compile(
    r"(?m)^[^\S\r\n]*(?:(?:#{1,4}|\*{2})[^\S\r\n]*)?"
    r"(?:(?:Section|SECTION)[^\S\r\n]+)?"
    r"(?P<label>[A-Z](?:\.\d+)*|(?:II|III|IV|VI|VII|VIII|IX|I|V|X))"
    r"(?P<sep>\.|[^\S\r\n]*[:–—-])?[^\S\r\n]+"
    r"(?P<title>[A-Z][^\r\n]{1,105})[^\S\r\n]*(?:\*{2})?\r?$"
)

_CITATION_METADATA_RE = re.compile(
    r"(?i)(?:\b(?:19|20)\d{2}\b|\bet\s+al\.|\barxiv\b|https?://|www\.|\bdoi\s*:|\burl\b|\bpp\.\s*\d|"
    r"\bvol\.\s*\d|\bisbn\b|\bproceedings\s+of\b|\bconference\s+on\b|\bjournal\s+of\b|\btransactions\s+on\b|"
    r"\badvances\s+in\s+neural\b|\bworkshop\s+on\b|\bpreprint\b|\bspringer\b|\belsevier\b|\bpmlr\b|\bcurran\s+associates\b)"
)
_MATH_NOISE_RE = re.compile(r"[=≤≥∑∫∈∀∃→∇±×÷ˆ˜|{}<>]|(?:\s\+\s)")
_TITLE_STOPWORDS = frozenset(
    {"a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or", "over", "the", "to", "under", "via", "with"}
)
_HIGH_PRIORITY_APPENDIX_RE = re.compile(
    r"(?i)\b(?:proofs?|theorems?|lemmas?|propositions?|corollar(?:y|ies)|derivations?|convergence|bounds?|"
    r"theor(?:y|etical)|ablations?|experiments?|experimental|evaluation|benchmarks?|baselines?|"
    r"implementation|hyperparameters?|training|architectures?|algorithms?|pseudocode|setup|settings?|"
    r"datasets?|metrics?|notations?|preliminar(?:y|ies)|complexity|statistical|reproducib\w*)\b"
)
# Generic headings ("Extended Results", "Error Analysis") rank high only when not paired with explicit low-priority cues.
_GENERIC_HIGH_PRIORITY_APPENDIX_RE = re.compile(r"(?i)\b(?:results?|analysis)\b")
_LOW_PRIORITY_APPENDIX_RE = re.compile(
    r"(?i)\b(?:table\s+of\s+contents|contents|overview|index|related\s+works?|literature|limitations?|"
    r"future\s+works?|discussions?|qualitative|visualizations?|case\s+stud(?:y|ies)|examples?|"
    r"prompts?|templates?|questionnaires?|surveys?|datasheets?|licenses?)\b"
)

# A reference entry that a block boundary splits after an author initial ("M.\nZhang (2024). ...") or a leading
# article ("A\nUnified Framework for ...") reads as an entry on its first line, or carries the rest of the entry
# (year, venue, pages) on nearby lines of the same block.
_REFERENCE_ENTRY_MARKER_RE = re.compile(
    r"\b(?:19|20)\d{2}[a-z]?\.(?=\s|$)|\((?:19|20)\d{2}[a-z]?\)|\barXiv\b|\bProceedings\b|\bpp\.\s*\d|\bpages\s+\d"
)
_REFERENCE_ENTRY_TAIL_RE = re.compile(
    r"\.\s+In\s+(?:Proceedings|Advances|Findings|[A-Z][a-z]*[A-Z][A-Za-z]*)\b|\bpages\s+\d+\s*[-–]\s*\d+"
    r"|\bpp\.\s*\d|\barXiv\s+preprint\b|\bCoRR\b|\babs/\d|\b\d+\(\d+\):\d+"
)
# A wrapped list of authors may end just before a publication year, as in "Smith. 2024.".
_REFERENCE_CONTINUATION_RE = re.compile(
    r"(?:^|\.\s+)(?:19|20)\d{2}[a-z]?\.(?=\s|$)"
    r"|^\((?:19|20)\d{2}[a-z]?\)\.?(?=\s|$)"
    r"|^In\s+(?:Proceedings of|Advances in Neural|Findings of)\b"
)
_NEXT_LINE_RE = re.compile(r"\r?\n([^\r\n]*)")
_SECTION_NUMBER_RE = re.compile(
    r"^[^\S\r\n]*(?:(?:#{1,4}|\*{2})[^\S\r\n]*)?(?:(?i:appendix)[^\S\r\n]+)?(?P<num>[A-Z](?:\.\d+)*)\.?(?=\s|:|$)"
)
_CONTAINER_SECTION_PREFIXES = (
    "artifact appendix", "neurips paper checklist", "iclr paper checklist", "icml paper checklist", "paper checklist",
)

_NON_TECHNICAL_TERMINAL_PREFIXES = (
    "references",
    "bibliography",
    "r e f e r e n c e s",
    "b i b l i o g r a p h y",
    "acknowledg",
    "a c k n o w l e d g",
    "funding",
    "author contribution",
    "competing interest",
    "conflict of interest",
    "conflicts of interest",
    "declaration of interest",
    "ethics statement",
    "ethical statement",
    "ethical consideration",
    "impact statement",
    "broader impact",
    "societal impact",
    "social impact",
    "reproducibility statement",
    "use of large language model",
    "the use of large language model",
    "use of llm",
    "the use of llm",
    "usage of llm",
    "usage of large language model",
    "llm usage",
    "large language model usage",
    "disclosure of llm",
    "statement on llm",
    "statement on the use of large language model",
    "use of generative ai",
    "ai assistance",
    "artifact appendix",
    "artifact evaluation",
    "neurips paper checklist",
    "iclr paper checklist",
    "icml paper checklist",
    "paper checklist",
)
_NON_TECHNICAL_EXACT_HEADERS = frozenset({"ethics", "checklist"})


@dataclass(frozen=True)
class _PostBodyCandidate:
    start: int
    end: int
    source: str
    label: str
    header: str
    wrapped: bool
    has_sep: bool


def _prev_line_incomplete(text: str, start: int) -> bool:
    before = text[:start].rstrip()
    prev_line = before.splitlines()[-1].strip() if before.splitlines() else ""
    if not prev_line:
        return False
    if prev_line.count("(") > prev_line.count(")") or prev_line.count("[") > prev_line.count("]"):
        return True
    last_char = prev_line[-1]
    if last_char in ",;(-–—[":
        return True
    if last_char in ".!?:;)]":
        return False
    raw_last_tok = prev_line.split()[-1]
    clean_last_tok = raw_last_tok.strip("\"'([{*.,;:)]}")
    return (clean_last_tok.isalpha() and clean_last_tok.islower()) or clean_last_tok.lower() in {
        "see", "cf", "vs", "e.g", "i.e", "in", "to", "of", "from", "with", "and", "or", "by", "on", "at", "for", "sec", "app", "supplementary",
    }


def _is_wrapped_appendix_prose_match(text: str, match: re.Match[str]) -> bool:
    """Reject mid-sentence wrapped 'Appendix'/'Supplementary Material' prose refs while keeping real headings."""
    header_raw = match.group("header").strip()
    if not re.match(r"(?i)^(?:appendix|supplementary\s+material|technical\s+appendi)", header_raw):
        return False
    # Preserve explicit section numbers / markdown headings like "7. Appendix" or "## Appendix A"
    if match.group(0).strip().lower() != header_raw.lower() or header_raw.lstrip().startswith(("#", "*")):
        return False

    prev_incomplete = _prev_line_incomplete(text, match.start())
    tail_raw = text[match.end() :]
    has_blank_after = bool(re.match(r"^[^\S\r\n]*\r?\n[^\S\r\n]*\r?\n", tail_raw))
    after = tail_raw.lstrip()
    next_line = after.splitlines()[0].strip() if after.splitlines() else ""

    if re.match(r"(?i)^(?:supplementary\s+material|technical\s+appendi)", header_raw):
        return prev_incomplete or (header_raw.endswith(".") and not has_blank_after and next_line[:1].islower())

    if header_raw.lower().rstrip(".:") == "appendix":
        if prev_incomplete:
            return True
        if header_raw.rstrip(".:") == "APPENDIX" or has_blank_after:
            return False
        return bool(re.match(r"^[A-Z](?:\.\d+)*(?:[.:](?:\s|$)|$)", next_line) or next_line[:1].islower())

    if re.fullmatch(r"(?i)appendix\s+(?-i:[A-Z0-9]+)(?:\.\d+)*[.:]?", header_raw):
        return prev_incomplete or (not has_blank_after and next_line[:1].islower())

    m_id = re.match(r"(?i)^appendix(?:\s+(?-i:[A-Z0-9]+)(?:\.\d+)*)?\s*([.:—–-])?\s*(.+)$", header_raw)
    if not m_id:
        return False
    sep, rest = m_id.group(1), m_id.group(2).strip()
    if prev_incomplete or rest[:1].islower() or rest[:1] in "),;":
        return True
    if sep in (".", None):
        if re.match(
            r"(?i)^(?:for\s+(?:example|instance)|however|moreover|furthermore|therefore|thus|similarly|"
            r"specifically|in\s+(?:particular|addition|contrast)|on\s+the\s+other\s+hand|note\s+that|"
            r"here\s+we|this\s+(?:section|appendix|table|figure)\s+(?:shows|presents|gives|provides)|"
            r"we\s+(?:now|also|first|next|present|provide|show|evaluate|defer)|it\s+(?:follows|turns|is)|see\s+also)\b",
            rest,
        ):
            return True
        if rest.endswith(".") and (", " in rest or len(rest.split()) >= 9 or bool(re.search(r"\.\s+[A-Z]", rest))):
            return True
    return False


def _is_letter_line_heading(text: str, match: re.Match[str]) -> bool:
    """Tell a two-line lettered heading from a lone capital that starts a wrapped line.

    Require a blank line above mixed-case titles and at least one word. The title line must not read as a reference
    entry, and nearby lines in the same block must not continue an entry. Allow inline citations in the
    opening paragraph of a technical appendix.
    """
    prev_end = match.start() - 1
    prev_start = text.rfind("\n", 0, prev_end) + 1
    if prev_end > 0 and text[prev_start:prev_end].strip() and not _is_mostly_upper_header(match["title"]):
        return False
    title = match.group("title")
    if not re.search(r"[A-Za-z]{2}", title):
        return False
    if _REFERENCE_ENTRY_MARKER_RE.search(title) or _REFERENCE_ENTRY_TAIL_RE.search(title):
        return False
    # Look for a wrapped author list, title or venue within the same block. Avoid scanning
    # deep into an appendix where ordinary prose may contain bibliographic citations.
    pos = match.end()
    for offset in range(3):
        following = _NEXT_LINE_RE.match(text, pos)
        if not following:
            break
        line = following.group(1).strip()
        if not line:
            break
        if _REFERENCE_CONTINUATION_RE.search(line) or (offset == 0 and _REFERENCE_ENTRY_TAIL_RE.search(line)):
            return False
        pos = following.end()
    return True


def _section_title(header_text: str) -> str:
    norm = re.sub(r"\s+", " ", header_text.strip().lower()).lstrip("#* ").rstrip(".:*")
    norm = re.sub(
        r"^(?:appendix(?:\s+[a-z0-9]+(?:\.\d+)*)?|supplementary\s+materials?|"
        r"section\s+[a-z0-9]+(?:\.\d+)*|[a-z](?:\.\d+)*|\d+(?:\.\d+)*)\s*(?:[:.\-–—]\s*|\s+)",
        "",
        norm,
    ).strip().rstrip(".:")
    return norm


def _is_non_technical_header(header_text: str) -> bool:
    norm = _section_title(header_text)
    return norm in _NON_TECHNICAL_EXACT_HEADERS or any(norm.startswith(p) for p in _NON_TECHNICAL_TERMINAL_PREFIXES)


def _is_valid_section_title(title: str, *, bare_single_letter: bool) -> bool:
    """Validate that a candidate post-References section title is a real heading, not math or citation prose."""
    clean = title.strip().rstrip("*")
    if len(clean) < 2 or len(clean) > 105:
        return False
    if len(clean) <= 3 and not (clean.isalpha() and clean.isupper()):
        return False
    if clean.endswith((",", ";", "-", "–", "—")) or _MATH_NOISE_RE.search(clean) or _CITATION_METADATA_RE.search(clean):
        return False
    if re.match(r"^[A-Z]\.\s", clean) or re.search(r",\s*[A-Z]\.", clean) or clean.count(",") >= 3:
        return False
    if bare_single_letter:
        words = clean.split()
        if clean.endswith(".") and len(words) >= 6:
            return False
        content_words = [w for w in words if w.lower().strip(".:,()") not in _TITLE_STOPWORDS]
        if len(words) >= 5 and content_words:
            cap_ratio = sum(1 for w in content_words if w[:1].isupper()) / len(content_words)
            if cap_ratio < 0.40:
                return False
    return True


def _looks_like_citation_context(text: str, start: int, end: int) -> bool:
    """Reject candidate 'A. ...' headings that sit inside a wrapped bibliography entry."""
    before_raw = text[:start]
    has_blank_before = start == 0 or bool(re.search(r"\r?\n[^\S\r\n]*\r?\n[^\S\r\n]*$", before_raw))
    if not has_blank_before and _prev_line_incomplete(text, start):
        return True
    after_raw = text[end:]
    if not after_raw or re.match(r"^[^\S\r\n]*\r?\n[^\S\r\n]*\r?\n", after_raw):
        return False
    same_block = re.split(r"\r?\n[^\S\r\n]*\r?\n", after_raw.lstrip("\r\n"), maxsplit=1)[0]
    next_lines = [ln.strip() for ln in same_block.splitlines() if ln.strip()][:2]
    if not next_lines:
        return False
    joined_next = " ".join(next_lines)
    return bool(
        _CITATION_METADATA_RE.search(joined_next)
        or re.search(r"\b(?:ICLR|NeurIPS|NIPS|ICML|CVPR|ECCV|ICCV|ACL|EMNLP|AAAI|IJCAI|IEEE|ACM)\b", joined_next)
    )


def _is_mostly_upper_header(header: str) -> bool:
    stripped = header.rstrip()
    if stripped.endswith(",") or re.search(r",\s+[A-Z]\.\s+[A-Z]", stripped):
        return False
    alphas = [ch for ch in stripped if ch.isalpha()]
    return len(alphas) >= 4 and (sum(1 for ch in alphas if ch.isupper()) / len(alphas)) >= 0.85


def _is_entry_section_label(label: str, *, wrapped: bool, has_sep: bool) -> bool:
    """Only allow 'A' / 'A.1' (or explicit Roman 'I.' / 'I\\n') to enter the appendix zone from References."""
    if label == "A" or label.startswith("A."):
        return True
    return label == "I" and (wrapped or has_sep)


def _collect_post_body_candidates(post_text: str) -> tuple[list[_PostBodyCandidate], bool]:
    """Collect sorted post-body heading candidates across terminal, explicit, and lettered formats."""
    cands: list[_PostBodyCandidate] = []
    guard_triggered = False

    for m in _TERMINAL_SECTION_RE.finditer(post_text):
        if _is_wrapped_appendix_prose_match(post_text, m):
            guard_triggered = True
            continue
        if _is_terminal_heading(post_text, m):
            cands.append(_PostBodyCandidate(m.start(), m.end(), "terminal", "", m.group("header").strip(), False, True))

    for m in _INLINE_TERMINAL_SECTION_RE.finditer(post_text):
        cands.append(_PostBodyCandidate(m.start(), m.end(), "inline_drop", "", m.group(0).strip(), False, True))

    for m in _EXPLICIT_APPENDIX_HEADER_RE.finditer(post_text):
        if _is_wrapped_appendix_prose_match(post_text, m):
            guard_triggered = True
            continue
        cands.append(_PostBodyCandidate(m.start(), m.end(), "explicit_app", "", m.group("header").strip(), False, True))

    for wrapped, pattern in ((True, _POST_BODY_WRAPPED_SECTION_RE), (False, _POST_BODY_INLINE_SECTION_RE)):
        for m in pattern.finditer(post_text):
            label, title = m.group("label").strip(), m.group("title").strip()
            if wrapped and not _is_letter_line_heading(post_text, m):
                continue
            has_sep = wrapped or bool(m.group("sep"))
            if _is_valid_section_title(title, bare_single_letter=(not wrapped and not has_sep and len(label) == 1)):
                cands.append(_PostBodyCandidate(m.start(), m.end(), "lettered", label, f"{label} {title}", wrapped, has_sep))

    prio = {"terminal": 0, "inline_drop": 0, "explicit_app": 1, "lettered": 2}
    cands.sort(key=lambda c: (c.start, prio[c.source]))
    return cands, guard_triggered


def _scan_post_body_events(
    post_text: str,
    *,
    base_offset: int,
    initial_in_appendix: bool,
) -> tuple[list[tuple[int, str]], bool]:
    """Resolve post-body heading candidates into ordered (start, kind) events."""
    cands, guard_triggered = _collect_post_body_candidates(post_text)
    accepted: list[tuple[int, str]] = []
    in_appendix = initial_in_appendix
    dropped_num: str | None = None
    in_container = False

    for c in cands:
        abs_start = base_offset + c.start
        if accepted and abs(abs_start - accepted[-1][0]) <= 12:
            if c.source == "terminal" and accepted[-1][1] == "appendix" and _is_non_technical_header(c.header):
                accepted[-1] = (abs_start, "drop")
            continue

        if c.source == "inline_drop":
            accepted.append((abs_start, "drop"))
            in_appendix, dropped_num, in_container = False, None, False
            continue

        if c.source in ("terminal", "explicit_app"):
            is_drop = _is_non_technical_header(c.header)
            accepted.append((abs_start, "drop" if is_drop else "appendix"))
            if is_drop and ("reference" in c.header.lower() or "bibliography" in c.header.lower()):
                in_appendix = False
            elif not is_drop or c.source == "explicit_app":
                in_appendix = True
            number = _SECTION_NUMBER_RE.match(c.header)
            dropped_num = number["num"] if number and is_drop else None
            in_container = is_drop and not number and _section_title(c.header).startswith(_CONTAINER_SECTION_PREFIXES)
            continue

        if in_container:
            if c.label != "A" or _section_title(c.header).startswith("abstract"):
                continue
            in_container = False

        if not in_appendix:
            if not c.wrapped and not _is_entry_section_label(c.label, wrapped=False, has_sep=c.has_sep):
                continue
            # Wrapped headings already passed the reference-entry check. Their opening
            # paragraph may legitimately cite prior work.
            if not c.wrapped and _looks_like_citation_context(post_text, c.start, c.end):
                continue
            in_appendix = True
        elif not c.wrapped and len(c.label) == 1 and not c.has_sep and _looks_like_citation_context(post_text, c.start, c.end):
            continue

        # Descendants inherit the dropped heading until a sibling opens.
        if dropped_num and c.label.startswith(dropped_num + "."):
            continue
        is_drop = _is_non_technical_header(c.header)
        dropped_num = c.label if is_drop else None
        accepted.append((abs_start, "drop" if is_drop else "appendix"))

    return accepted, guard_triggered


def _is_terminal_heading(text: str, match: re.Match[str]) -> bool:
    """Tell a real terminal section header from a wrapped sentence that ends on a line of its own.

    Section headers start with a capital letter, so a lowercase "appendix." alone on a line is body text.
    A header ending in "." or ":" directly below a line that stops mid-sentence (ends in a lowercase letter
    or a comma) is body text too, as in "deferred to the\\nAppendix.". Real headers start their own line group.
    """
    header = match.group("header")
    if header[:1].islower():
        return False
    if not header.rstrip().endswith((".", ":")):
        return True
    before = text[: match.start()].splitlines()
    prev_end = before[-1].rstrip()[-1:] if before else ""
    return not (prev_end.islower() or prev_end == ",")


# Cap fractional cutoffs so huge appendices do not push them past Acknowledgments/References
# even on shorter manuscripts (4-6 page papers with long technical appendices).
_MAX_TERMINAL_MIN_POS = 4500
_MAX_INLINE_TERMINAL_MIN_POS = 9000


def _terminal_section_min_positions(text_len: int) -> tuple[int, int]:
    return (
        min(int(0.20 * text_len), _MAX_TERMINAL_MIN_POS),
        min(int(0.35 * text_len), _MAX_INLINE_TERMINAL_MIN_POS),
    )


def _strip_terminal_sections(text: str) -> str:
    """Truncate text at Acknowledgments / References / Appendix / Funding."""
    min_pos, inline_min_pos = _terminal_section_min_positions(len(text))
    earliest = len(text)
    for match in _TERMINAL_SECTION_RE.finditer(text):
        if not _is_terminal_heading(text, match):
            continue
        if _is_wrapped_appendix_prose_match(text, match):
            continue
        if match.start("header") >= min_pos:
            earliest = match.start()
            break
    for match in _INLINE_TERMINAL_SECTION_RE.finditer(text):
        if match.start() >= inline_min_pos:
            earliest = min(earliest, match.start())
            break
    return text[:earliest].strip()


def _find_first_body_terminator(text: str) -> tuple[int | None, bool, bool]:
    """Return (first_cut_offset, starts_with_explicit_appendix, guard_triggered)."""
    min_pos, inline_min_pos = _terminal_section_min_positions(len(text))
    best_pos: int | None = None
    best_is_app = False
    guard_triggered = False

    for m in _TERMINAL_SECTION_RE.finditer(text):
        hdr = m.group("header")
        if _is_wrapped_appendix_prose_match(text, m):
            guard_triggered = True
            continue
        if not _is_terminal_heading(text, m) or m.start("header") < min_pos:
            continue
        if best_pos is None or m.start() < best_pos:
            best_pos = m.start()
            best_is_app = not _is_non_technical_header(hdr)
        break

    for m in _INLINE_TERMINAL_SECTION_RE.finditer(text):
        if m.start() >= inline_min_pos and (best_pos is None or m.start() < best_pos):
            best_pos = m.start()
            best_is_app = False
        break

    for m in _EXPLICIT_APPENDIX_HEADER_RE.finditer(text):
        hdr = m.group("header")
        if _is_wrapped_appendix_prose_match(text, m):
            guard_triggered = True
            continue
        if m.start() >= min_pos and (best_pos is None or m.start() < best_pos):
            best_pos = m.start()
            best_is_app = not _is_non_technical_header(hdr)
        break

    return best_pos, best_is_app, guard_triggered


def split_body_and_technical_appendix(text: str) -> tuple[str, str, dict[str, Any]]:
    """Split manuscript into main body and sanitized-ready technical appendix sections.

    Drops non-technical terminal sections (References, Bibliography, Acknowledgments, Funding,
    Author Contributions, Competing Interests, Ethics Statement, Reproducibility Statement,
    LLM Usage declarations, Broader Impact, Paper Checklists, Artifact Appendix) while
    preserving genuine technical appendix sections across ICLR/NeurIPS/ICML heading formats.
    """
    first_cut, starts_with_app, guard_body = _find_first_body_terminator(text)
    if first_cut is None:
        return text.strip(), "", {"appendix_available": False, "mid_sentence_guard_triggered": guard_body}

    main_body = text[:first_cut].strip()
    events, guard_post = _scan_post_body_events(
        text[first_cut:], base_offset=first_cut, initial_in_appendix=starts_with_app
    )
    if not events:
        return main_body, "", {
            "appendix_available": False,
            "mid_sentence_guard_triggered": guard_body or guard_post,
        }

    appendix_chunks: list[str] = []
    for idx, (start, kind) in enumerate(events):
        seg_end = events[idx + 1][0] if idx + 1 < len(events) else len(text)
        if kind == "appendix":
            seg = text[start:seg_end].strip()
            if seg:
                appendix_chunks.append(seg)

    tech_app = "\n\n".join(appendix_chunks).strip()
    return main_body, tech_app, {
        "appendix_available": bool(tech_app),
        "mid_sentence_guard_triggered": guard_body or guard_post,
    }


def _compact_appendix_noise(text: str) -> str:
    """Collapse dotted TOC leaders and excess vertical spacing before budgeting."""
    compacted = re.sub(r"(?:\.\s*){5,}", " ... ", text)
    compacted = re.sub(r"[ \t]{3,}", "  ", compacted)
    return re.sub(r"\n{3,}", "\n\n", compacted).strip()


def _head_trim_section(section: str, limit: int, marker: str) -> str:
    keep = limit - len(marker)
    head = section[:keep]
    min_cut = max(int(0.65 * keep), keep - 600)
    last_para = head.rfind("\n\n")
    last_sent = head.rfind(". ")
    if last_para > min_cut:
        cut = head[:last_para].rstrip()
    elif last_sent > min_cut:
        cut = head[: last_sent + 1].rstrip()
    else:
        last_nl = head.rfind("\n")
        cut = head[:last_nl].rstrip() if last_nl > min_cut else head.rstrip()
    return f"{cut}{marker}"


_BARE_SECTION_LABEL_LINE_RE = re.compile(
    r"^[#*\s]*(?:(?i:appendix|app\.?|section|sec\.?|supp(?:lementary)?\.?)\s+)?"
    r"(?:[A-Z](?:\.\d+)*|(?:II|III|IV|VI|VII|VIII|IX|I|V|X))[.:)]?[#*\s]*$"
)


def _extract_section_header(section: str, limit: int) -> str:
    nl = section.find("\n")
    if 0 < nl <= 120:
        line1 = section[:nl].rstrip()
        if _BARE_SECTION_LABEL_LINE_RE.fullmatch(line1.strip()):
            line2_start = nl + 2 if section[nl + 1 : nl + 2] == "\n" else nl + 1
            nl2 = section.find("\n", line2_start)
            line2_end = nl2 if nl2 != -1 else len(section)
            line2 = section[line2_start:line2_end].strip()
            if line2 and len(line2) <= 180 and line2_end <= 200:
                return section[:line2_end].rstrip()
        return line1
    max_open = min(80, max(20, limit // 8))
    raw = section[:max_open]
    last_space = raw.rfind(" ")
    return (raw[:last_space] if last_space > max_open // 2 else raw).rstrip()


def _snap_window_bounds(
    section: str,
    raw_start: int,
    win_budget: int,
    anchor_pos: int,
) -> tuple[int, int]:
    """Align `[start, end]` to nearby paragraph/line/sentence boundaries around `anchor_pos`."""
    n = len(section)
    start = raw_start
    snap_cap = max(0, min(anchor_pos - 40 - raw_start, win_budget // 5))
    if snap_cap > 0:
        look = section[raw_start : raw_start + snap_cap]
        for delim in ("\n\n", "\n", ". "):
            pos = look.find(delim)
            if pos != -1:
                start = raw_start + pos + len(delim)
                break
        else:
            sp = look.find(" ")
            if sp != -1:
                start = raw_start + sp + 1

    end = min(n, start + win_budget)
    if end < n:
        min_end = max(anchor_pos + 40, start + int(0.65 * win_budget))
        if min_end < end:
            tail_look = section[min_end:end]
            for delim in ("\n\n", "\n", ". "):
                pos = tail_look.rfind(delim)
                if pos != -1:
                    end = min_end + pos + (1 if delim == ". " else 0)
                    break
            else:
                sp = tail_look.rfind(" ")
                if sp != -1:
                    end = min_end + sp
    return start, end


def _trim_section_to_budget(section: str, limit: int, *, anchor_pos: int | None = None) -> str:
    """Trim a single appendix section cleanly, centering on `anchor_pos` when past head budget."""
    # Cases: fits whole / limit too small for marker+content / no or head anchor / middle or tail anchor.
    if len(section) <= limit:
        return section
    marker = "\n[... section trimmed for token budget ...]"
    # Never emit markerless mid-word stubs when a budget slice cannot hold content plus the marker.
    if limit < len(marker) + 40:
        return ""

    head_out = _head_trim_section(section, limit, marker)
    if anchor_pos is None or anchor_pos < 0:
        return head_out

    clamped_anchor = min(anchor_pos, len(section) - 1)
    head_cut_len = len(head_out) - len(marker)
    margin = min(250, max(40, (limit - len(marker)) // 4))
    if clamped_anchor + margin <= head_cut_len:
        return head_out

    header = _extract_section_header(section, limit)
    max_hdr_len = max(0, limit - 2 * len(marker) - 42)
    if len(header) > max_hdr_len:
        header = header[:max_hdr_len].rstrip()
    top_prefix = f"{header}{marker}\n" if header else f"{marker.lstrip()}\n"
    win_budget = limit - len(top_prefix) - len(marker)
    if win_budget < 40:
        return head_out

    min_start = len(header)
    raw_start = max(min_start, clamped_anchor - win_budget // 2)
    if raw_start - min_start <= len(marker) + 2 and clamped_anchor < head_cut_len:
        return head_out

    if raw_start + win_budget >= len(section):
        expanded_budget = limit - len(top_prefix)
        raw_start = max(min_start, len(section) - expanded_budget)
        if raw_start - min_start <= len(marker) + 2 and clamped_anchor < head_cut_len:
            return head_out
        win_budget = expanded_budget

    win_start, win_end = _snap_window_bounds(section, raw_start, win_budget, clamped_anchor)
    window = section[win_start:win_end].strip()
    if not window:
        return head_out

    tail_suffix = marker if win_end < len(section) else ""
    out = f"{top_prefix}{window}{tail_suffix}"
    return out if len(out) <= limit else head_out


def _classify_appendix_section_tier(header: str) -> int:
    if _HIGH_PRIORITY_APPENDIX_RE.search(header):
        return 0
    if _LOW_PRIORITY_APPENDIX_RE.search(header):
        return 2
    if _GENERIC_HIGH_PRIORITY_APPENDIX_RE.search(header):
        return 0
    return 1


def _split_appendix_sections(clean_app: str) -> list[tuple[int, str, str]]:
    """Split a sanitized appendix into (order_idx, header, full_section_text) chunks."""
    starts: list[tuple[int, str]] = []
    for m in _EXPLICIT_APPENDIX_HEADER_RE.finditer(clean_app):
        if not _is_wrapped_appendix_prose_match(clean_app, m):
            starts.append((m.start(), m.group("header").strip()))
    for wrapped, pat in ((True, _POST_BODY_WRAPPED_SECTION_RE), (False, _POST_BODY_INLINE_SECTION_RE)):
        for m in pat.finditer(clean_app):
            label, title = m.group("label").strip(), m.group("title").strip()
            if wrapped and not _is_letter_line_heading(clean_app, m):
                continue
            has_sep = wrapped or bool(m.group("sep"))
            if _is_valid_section_title(title, bare_single_letter=(not wrapped and not has_sep and len(label) == 1)):
                starts.append((m.start(), f"{label} {title}"))

    starts.sort(key=lambda s: s[0])
    dedup: list[tuple[int, str]] = []
    for pos, hdr in starts:
        if not dedup or pos - dedup[-1][0] > 12:
            dedup.append((pos, hdr))
    if len(dedup) <= 1:
        return []

    sections: list[tuple[int, str, str]] = []
    if dedup[0][0] > 0:
        preamble = clean_app[: dedup[0][0]].strip()
        if preamble:
            sections.append((0, preamble.splitlines()[0][:80], preamble))
    for i, (pos, hdr) in enumerate(dedup):
        end = dedup[i + 1][0] if i + 1 < len(dedup) else len(clean_app)
        body = clean_app[pos:end].strip()
        if body:
            sections.append((len(sections), hdr, body))
    return sections


def _budget_technical_appendix(clean_app: str, budget: int) -> tuple[str, bool]:
    """Fit sanitized technical appendix within `budget`, prioritizing proofs/ablations/implementation."""
    compacted = _compact_appendix_noise(clean_app)
    if len(compacted) <= budget:
        return compacted, False

    sections = _split_appendix_sections(compacted)
    if len(sections) <= 1:
        return _truncate_body_head_tail(compacted, budget, head_ratio=0.85)

    omission_note = "\n\n[... lower-priority appendix sections omitted for uniform token budget ...]"
    avail = max(0, budget - len(omission_note))
    by_tier: dict[int, list[tuple[int, str, str]]] = {0: [], 1: [], 2: []}
    for sec in sections:
        by_tier[_classify_appendix_section_tier(sec[1])].append(sec)

    chosen: dict[int, str] = {}
    used = 0
    omitted = False
    for tier in (0, 1, 2):
        tier_secs = by_tier[tier]
        if not tier_secs:
            continue
        tier_total = sum(len(s[2]) for s in tier_secs)
        rem_slots = len(tier_secs)
        for idx, _hdr, body in tier_secs:
            sep_cost = 2 if chosen else 0
            remaining = avail - used - sep_cost
            if remaining < 300:
                omitted = True
                break
            # Equal remaining-share cap (floored at 300) prevents early Tier-0 sections from starving later ones.
            fair_cap = max(300, remaining // rem_slots) if (tier == 0 and tier_total > avail) else remaining
            slice_limit = min(remaining, fair_cap)
            piece = body if len(body) <= slice_limit else _trim_section_to_budget(body, slice_limit)
            if not piece:
                omitted = True
                rem_slots -= 1
                continue
            chosen[idx] = piece
            used += len(piece) + sep_cost
            rem_slots -= 1

    if not chosen:
        return _truncate_body_head_tail(compacted, budget, head_ratio=0.85)

    ordered = "\n\n".join(chosen[i] for i in sorted(chosen))
    return f"{ordered}{omission_note}".strip() if (omitted or len(ordered) < len(compacted)) else ordered, True


_APP_ID_TOKEN = r"[A-Z](?:\.\d+)*(?![A-Za-z0-9])"
_GAP_APP_REF_RE = re.compile(
    rf"\b(?i:appendic(?:es|x)|appendix|sections?|supplementary|apps?(?:\.\s*|\s+)|secs?(?:\.\s*|\s+)|supps?(?:\.\s*|\s+))\s*({_APP_ID_TOKEN}(?:(?:,\s*(?:and\s+)?|\s+and\s+|\s*[–—-]\s*){_APP_ID_TOKEN})*)"
)
_APP_REF_PART_RE = re.compile(rf"({_APP_ID_TOKEN})(?:\s*[–—-]\s*({_APP_ID_TOKEN}))?")
_ENTITY_KIND_PATTERN = (
    r"theorems?|thms?\.?|lemmas?|lems?\.?|propositions?|props?\.?|corollar(?:y|ies)|cors?\.?|"
    r"tables?|tabs?\.?|algorithms?|algs?\.?|figures?|figs?\.?|equations?|eqs?\.?"
)
_ENTITY_ID_PATTERN = r"[A-Z](?:\.\d+)+|[A-Z]?\d+(?:\.\d+)*"
_GAP_ENTITY_REF_RE = re.compile(
    rf"\b({_ENTITY_KIND_PATTERN})\s*\(?\s*({_ENTITY_ID_PATTERN})\b",
    re.IGNORECASE,
)
_GAP_ENTITY_LIST_RE = re.compile(
    rf"\b({_ENTITY_KIND_PATTERN})\s*(\(?\s*(?:{_ENTITY_ID_PATTERN})(?:\s*\))?(?:(?:,\s*(?:and\s+)?|\s+and\s+|\s*[–—-]\s*)\(?\s*(?:{_ENTITY_ID_PATTERN})(?:\s*\))?)*)",
    re.IGNORECASE,
)
_ENTITY_NUM_PAIR_RE = re.compile(rf"({_ENTITY_ID_PATTERN})\s*\)?(?:\s*[–—-]\s*\(?\s*({_ENTITY_ID_PATTERN}))?")
_SECTION_LABEL_RE = re.compile(
    r"^[#*\s]*(?:(?i:appendix|app\.?|section|sec\.?|supp(?:lementary)?\.?)\s+)?([A-Z](?:\.\d+)*)(?:[\s.:)\-*]|$)"
)
_ENTITY_KIND_CANON: dict[str, str] = {
    "thm": "theorem",
    "thms": "theorem",
    "theorems": "theorem",
    "lem": "lemma",
    "lems": "lemma",
    "lemmas": "lemma",
    "prop": "proposition",
    "props": "proposition",
    "propositions": "proposition",
    "cor": "corollary",
    "cors": "corollary",
    "corollaries": "corollary",
    "tab": "table",
    "tabs": "table",
    "tables": "table",
    "alg": "algorithm",
    "algs": "algorithm",
    "algorithms": "algorithm",
    "fig": "figure",
    "figs": "figure",
    "figures": "figure",
    "eq": "equation",
    "eqs": "equation",
    "equations": "equation",
}
_GAP_QUERY_STOPWORDS = frozenset({
    "that", "this", "with", "from", "have", "been", "were", "will", "would", "could", "should",
    "only", "also", "such", "than", "then", "into", "over", "under", "between", "across", "their",
    "there", "these", "those", "does", "without", "within", "about", "after", "before", "while",
    "paper", "claim", "claims", "method", "methods", "model", "models", "result", "results",
    "section", "sections", "appendix", "main", "body", "evidence", "missing", "unverified",
    "omitted", "reported", "shown", "provided", "visible", "manuscript", "paper_core_claim",
})
_INTENT_SIGNAL_PATTERNS: tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
    ("proof", re.compile(r"\b(?:proof|theorem|lemma|proposition|corollary|bound|convergence|derivation)\b", re.I),
     re.compile(r"\b(?:proof|theorem|lemma|proposition|corollary|bound)\b", re.I)),
    ("ablation", re.compile(r"\b(?:ablat\w*|control|sensitivity|confound\w*|isolat\w*)\b", re.I),
     re.compile(r"\b(?:ablat\w*|control|sensitivity)\b", re.I)),
    ("hyperparam", re.compile(r"\b(?:hyperparam\w*|lr|learning rate|batch|epoch|seed|schedule|protocol|setup|implementation)\b", re.I),
     re.compile(r"\b(?:hyperparam\w*|implementation|training|protocol|setup)\b", re.I)),
    ("baseline", re.compile(r"\b(?:baseline|rival|prior|benchmark|dataset|comparison|sota)\b", re.I),
     re.compile(r"\b(?:baseline|experiment\w*|benchmark|dataset)\b", re.I)),
)


def _canon_entity_ref(raw_kind: str, raw_num: str) -> tuple[str, str]:
    norm_kind = raw_kind.lower().rstrip(".:")
    return (_ENTITY_KIND_CANON.get(norm_kind, norm_kind), raw_num.upper())


def _canonical_entity_refs(text: str) -> set[tuple[str, str]]:
    return {_canon_entity_ref(kind, num) for kind, num in _GAP_ENTITY_REF_RE.findall(text)}


_CLAIM_ID_SPLIT_RE = re.compile(r"[,;/+&]+|\band\b", re.IGNORECASE)
_QUERY_RAW_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+|[A-Za-z0-9_]{4,}")
_BODY_LOWER_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)+|[a-z0-9_]{4,}")
_QUANT_EVIDENCE_CUE_RE = re.compile(
    r"(?:±|\\pm\b|\b(?:lr|batch(?:\s+size)?)\s*=|\b(?:baseline|ablation|hyperparam\w*|epoch\w*|learning\s+rate|seed\w*|std|stddev)\b|\b\d+\.\d+\b)",
    re.IGNORECASE,
)
_PROOF_EVIDENCE_CUE_RE = re.compile(
    r"\b(?:proof|q\.e\.d\.?|theorem|lemma|proposition|corollary|assumption)\b",
    re.IGNORECASE,
)
_QUANT_INTENTS: frozenset[str] = frozenset({"baseline", "ablation", "hyperparam"})
_APPENDIX_LOC_WINDOW_CHARS = 1400


@dataclass(frozen=True)
class _ClosureQuerySignals:
    app_refs: frozenset[str]
    entity_refs: frozenset[tuple[str, str]]
    query_tokens: frozenset[str]
    specific_tokens: frozenset[str]
    intent_flags: frozenset[str]


def _is_specific_query_token(raw_tok: str) -> bool:
    if "-" in raw_tok:
        return any(ch.isdigit() for ch in raw_tok) or any(ch.isupper() for ch in raw_tok[1:])
    if len(raw_tok) < 4:
        return False
    if any(ch.isdigit() for ch in raw_tok) and any(ch.isalpha() for ch in raw_tok):
        return True
    return any(raw_tok[i].islower() and raw_tok[i + 1].isupper() for i in range(len(raw_tok) - 1))


def _expand_dotted_or_alpha_range(start: str, end: str) -> list[str]:
    if len(start) == 1 and len(end) == 1 and start.isalpha() and end.isalpha():
        lo, hi = ord(start.upper()), ord(end.upper())
        if 0 <= hi - lo <= 12:
            return [chr(code) for code in range(lo, hi + 1)]
    if start.isdigit() and end.isdigit():
        lo, hi = int(start), int(end)
        if 0 <= hi - lo <= 12:
            return [str(val) for val in range(lo, hi + 1)]
    if "." in start and "." in end:
        s_pref, s_last = start.rsplit(".", 1)
        e_pref, e_last = end.rsplit(".", 1)
        if s_pref.upper() == e_pref.upper() and s_last.isdigit() and e_last.isdigit():
            lo, hi = int(s_last), int(e_last)
            if 0 <= hi - lo <= 12:
                return [f"{s_pref}.{val}" for val in range(lo, hi + 1)]
    if "." in start and end.isdigit():
        s_pref, s_last = start.rsplit(".", 1)
        if s_last.isdigit():
            lo, hi = int(s_last), int(end)
            if 0 <= hi - lo <= 12:
                return [f"{s_pref}.{val}" for val in range(lo, hi + 1)]
    sm = re.fullmatch(r"([A-Za-z]+)(\d+)", start)
    em = re.fullmatch(r"([A-Za-z]+)(\d+)", end)
    if sm and em and sm.group(1).upper() == em.group(1).upper():
        lo, hi = int(sm.group(2)), int(em.group(2))
        if 0 <= hi - lo <= 12:
            return [f"{sm.group(1)}{val}" for val in range(lo, hi + 1)]
    return [start, end]


def _extract_app_refs(query_blob: str) -> set[str]:
    app_refs: set[str] = set()
    for span in _GAP_APP_REF_RE.findall(query_blob):
        for start, end in _APP_REF_PART_RE.findall(span):
            items = _expand_dotted_or_alpha_range(start, end) if end else [start]
            for item in items:
                up = item.upper()
                app_refs.add(up)
                app_refs.add(up.split(".", 1)[0])
    return app_refs


def _extract_query_entity_refs(query_blob: str) -> set[tuple[str, str]]:
    refs = _canonical_entity_refs(query_blob)
    for raw_kind, tail in _GAP_ENTITY_LIST_RE.findall(query_blob):
        canon_kind = _canon_entity_ref(raw_kind, "")[0]
        for start, end in _ENTITY_NUM_PAIR_RE.findall(tail):
            items = _expand_dotted_or_alpha_range(start, end) if end else [start]
            for item in items:
                refs.add((canon_kind, item.upper()))
    return refs


def _extract_closure_query_signals(
    open_gaps: list[dict[str, Any]],
    claims_by_id: dict[str, dict[str, Any]] | None,
) -> _ClosureQuerySignals:
    norm_claims = {str(k).strip().upper(): v for k, v in (claims_by_id or {}).items()}
    chunks: list[str] = []
    for gap in open_gaps:
        chunks.append(str(gap.get("detail") or ""))
        chunks.append(str(gap.get("causal_path") or ""))
        chunks.extend(str(s) for s in (gap.get("source_spans") or []))
        raw_cid = str(gap.get("claim_id") or "").strip()
        for cid in _CLAIM_ID_SPLIT_RE.split(raw_cid):
            claim = norm_claims.get(cid.strip(" `()[]").upper())
            if isinstance(claim, dict):
                chunks.append(str(claim.get("statement") or ""))
                chunks.append(str(claim.get("scope") or ""))
                chunks.extend(str(s) for s in (claim.get("source_spans") or []))
    query_blob = " ".join(chunks)

    app_refs = _extract_app_refs(query_blob)
    entity_refs = _extract_query_entity_refs(query_blob)
    query_tokens: set[str] = set()
    specific_tokens: set[str] = set()
    for raw_tok in _QUERY_RAW_TOKEN_RE.findall(query_blob):
        low = raw_tok.lower()
        if low in _GAP_QUERY_STOPWORDS:
            continue
        if "-" in low:
            if _is_specific_query_token(raw_tok):
                specific_tokens.add(low)
            for part in low.split("-"):
                if len(part) >= 4 and part not in _GAP_QUERY_STOPWORDS:
                    query_tokens.add(part)
        else:
            query_tokens.add(low)
            if _is_specific_query_token(raw_tok):
                specific_tokens.add(low)
    intent_flags = {name for name, q_pat, _ in _INTENT_SIGNAL_PATTERNS if q_pat.search(query_blob)}
    return _ClosureQuerySignals(
        app_refs=frozenset(app_refs),
        entity_refs=frozenset(entity_refs),
        query_tokens=frozenset(query_tokens),
        specific_tokens=frozenset(specific_tokens),
        intent_flags=frozenset(intent_flags),
    )


def _collect_body_evidence_hits(
    body: str,
    signals: _ClosureQuerySignals,
) -> list[tuple[int, str, str, int]]:
    """Scan the full section body once for `(pos, category, key, weight)` evidence hits."""
    hits: list[tuple[int, str, str, int]] = []
    if signals.entity_refs:
        for m in _GAP_ENTITY_REF_RE.finditer(body):
            ref = _canon_entity_ref(m.group(1), m.group(2))
            if ref in signals.entity_refs:
                hits.append((m.start(), "entity", f"{ref[0]}:{ref[1]}", 40))

    body_lower = body.lower()
    if signals.query_tokens or signals.specific_tokens:
        for m in _BODY_LOWER_TOKEN_RE.finditer(body_lower):
            tok = m.group(0)
            if tok in signals.specific_tokens:
                hits.append((m.start(), "spec", tok, 14))
            elif tok in signals.query_tokens:
                hits.append((m.start(), "kw", tok, 4))
            elif "-" in tok:
                for part in tok.split("-"):
                    if part in signals.query_tokens:
                        hits.append((m.start(), "kw", part, 4))

    if signals.intent_flags & _QUANT_INTENTS:
        for m in _QUANT_EVIDENCE_CUE_RE.finditer(body_lower):
            norm_raw = re.sub(r"\s+", "", m.group(0))
            key = "num" if norm_raw[0].isdigit() else ("pm" if norm_raw in {"±", "\\pm"} else norm_raw[:6])
            hits.append((m.start(), "cue", f"q:{key}", 4))
    if "proof" in signals.intent_flags:
        for m in _PROOF_EVIDENCE_CUE_RE.finditer(body_lower):
            key = m.group(0).rstrip(".")
            hits.append((m.start(), "cue", f"p:{key}", 4))
    return hits


_CATEGORY_SCORE_CAPS: dict[str, int] = {"entity": 120, "spec": 56, "kw": 40, "cue": 16}


def _compute_hit_totals(hits: list[tuple[int, str, str, int]]) -> int:
    seen_keys: set[tuple[str, str]] = set()
    cat_scores: dict[str, int] = {"entity": 0, "spec": 0, "kw": 0, "cue": 0}
    for _pos, cat, key, weight in hits:
        pair = (cat, key)
        if pair not in seen_keys:
            seen_keys.add(pair)
            cat_scores[cat] += weight
    return sum(min(cat_scores[cat], cap) for cat, cap in _CATEGORY_SCORE_CAPS.items())


def _window_anchor_pos(window_hits: list[tuple[int, str, str, int]]) -> int:
    entity_pos = [h[0] for h in window_hits if h[1] == "entity"]
    if entity_pos:
        return (min(entity_pos) + max(entity_pos)) // 2
    token_pos = [h[0] for h in window_hits if h[1] in {"spec", "kw"}]
    if token_pos:
        return (min(token_pos) + max(token_pos)) // 2
    return (window_hits[0][0] + window_hits[-1][0]) // 2


def _best_localized_window(hits: list[tuple[int, str, str, int]]) -> tuple[int, int | None]:
    """Find highest-density `_APPENDIX_LOC_WINDOW_CHARS` cluster in O(hits)."""
    if not hits:
        return 0, None
    ordered = sorted(hits, key=lambda h: h[0])
    counts: dict[tuple[str, str], int] = {}
    cat_scores: dict[str, int] = {"entity": 0, "spec": 0, "kw": 0, "cue": 0}
    left = 0
    best_score = 0
    best_query_key = (-1, -1)
    best_query_span: tuple[int, int] | None = None
    for right, (pos, cat, key, weight) in enumerate(ordered):
        pair = (cat, key)
        prev = counts.get(pair, 0)
        counts[pair] = prev + 1
        if prev == 0:
            cat_scores[cat] += weight
        while pos - ordered[left][0] > _APPENDIX_LOC_WINDOW_CHARS:
            _lpos, lcat, lkey, lweight = ordered[left]
            lpair = (lcat, lkey)
            nxt = counts[lpair] - 1
            if nxt == 0:
                del counts[lpair]
                cat_scores[lcat] -= lweight
            else:
                counts[lpair] = nxt
            left += 1
        win_score = sum(min(cat_scores[c], cap) for c, cap in _CATEGORY_SCORE_CAPS.items())
        if win_score > best_score:
            best_score = win_score
        # Rank query-bearing windows by specificity tier (entity > spec > kw) so early cues/generic words never drop late anchors.
        if (cat_scores["entity"] + cat_scores["spec"] + cat_scores["kw"]) > 0:
            spec_tier = 2 if cat_scores["entity"] > 0 else (1 if cat_scores["spec"] > 0 else 0)
            cand_key = (spec_tier, win_score)
            if cand_key > best_query_key:
                best_query_key = cand_key
                best_query_span = (left, right)
    if best_query_span is None:
        return best_score, None
    best_hits = ordered[best_query_span[0] : best_query_span[1] + 1]
    return best_query_key[1], _window_anchor_pos(best_hits)


def _score_appendix_section(
    header: str,
    body: str,
    signals: _ClosureQuerySignals,
) -> tuple[int, int, int | None]:
    score = 0
    lbl_m = _SECTION_LABEL_RE.match(header.strip())
    if lbl_m:
        label = lbl_m.group(1).upper()
        if label in signals.app_refs:
            score += 120 if "." in label else 100
        elif label.split(".", 1)[0] in signals.app_refs:
            score += 100

    if header and (signals.query_tokens or signals.specific_tokens):
        hdr_lower = header.lower()
        hdr_toks = set(_BODY_LOWER_TOKEN_RE.findall(hdr_lower))
        hdr_spec_hits = len(signals.specific_tokens & hdr_toks)
        hdr_kw_hits = len(signals.query_tokens & (hdr_toks - signals.specific_tokens))
        score += min(48, 18 * hdr_spec_hits + 12 * hdr_kw_hits)

    for name, _, hdr_pat in _INTENT_SIGNAL_PATTERNS:
        if header and name in signals.intent_flags and hdr_pat.search(header):
            score += 20
            break

    hits = _collect_body_evidence_hits(body, signals)
    global_body_score = _compute_hit_totals(hits)
    win_score, anchor_pos = _best_localized_window(hits)
    # Combine global coverage with localized cluster density while keeping cue-only sections < 20.
    has_non_cue = any(h[1] != "cue" for h in hits)
    score += global_body_score + (win_score // 2 if has_non_cue else 0)
    return score, _classify_appendix_section_tier(header), anchor_pos


def _water_fill_caps(lengths: list[int], budget: int, *, first_sep: int) -> list[int]:
    """Allocate exact progressive water-filled caps so short sections donate slack to large ones."""
    m = len(lengths)
    while m > 0:
        content_budget = budget - first_sep - 2 * (m - 1)
        if content_budget < 0:
            m -= 1
            continue
        caps = [0] * m
        rem_budget = content_budget
        rem_count = m
        for i in sorted(range(m), key=lambda idx: lengths[idx]):
            alloc = min(lengths[i], rem_budget // rem_count)
            caps[i] = alloc
            rem_budget -= alloc
            rem_count -= 1
        # Never assign a trimmed section below 300 chars; drop lowest-priority slot and refill.
        if any(caps[i] < lengths[i] and caps[i] < 300 for i in range(m)):
            m -= 1
            continue
        return caps
    return []


def _pack_section_group(
    sections: list[tuple[int, str, str, int | None]],
    *,
    avail: int,
    chosen: dict[int, str],
    used: int,
    fair_share: bool,
) -> tuple[int, bool]:
    if not sections:
        return used, False
    if fair_share:
        first_sep = 2 if chosen else 0
        caps = _water_fill_caps([len(s[2]) for s in sections], avail - used, first_sep=first_sep)
        if not caps:
            return used, True
        omitted = len(caps) < len(sections)
        for (idx, _hdr, body, anchor_pos), cap in zip(sections, caps):
            sep_cost = 2 if chosen else 0
            remaining = avail - used - sep_cost
            slice_limit = min(remaining, cap)
            if len(body) <= slice_limit:
                piece = body
            elif anchor_pos is None:
                piece = _trim_section_to_budget(body, slice_limit)
            else:
                piece = _trim_section_to_budget(body, slice_limit, anchor_pos=anchor_pos)
            if not piece:
                omitted = True
                continue
            chosen[idx] = piece
            used += len(piece) + sep_cost
        return used, omitted

    omitted = False
    for idx, _hdr, body, anchor_pos in sections:
        sep_cost = 2 if chosen else 0
        remaining = avail - used - sep_cost
        if remaining <= 0 or (remaining < 300 and len(body) > remaining):
            return used, True
        if len(body) <= remaining:
            piece = body
        elif anchor_pos is None:
            piece = _trim_section_to_budget(body, remaining)
        else:
            piece = _trim_section_to_budget(body, remaining, anchor_pos=anchor_pos)
        if not piece:
            omitted = True
            continue
        chosen[idx] = piece
        used += len(piece) + sep_cost
    return used, omitted


def _select_monolithic_appendix(
    compacted: str,
    signals: _ClosureQuerySignals,
    max_chars: int,
) -> tuple[str, bool]:
    fallback_out, _ = _truncate_body_head_tail(compacted, max_chars, head_ratio=0.85)
    score, _tier, anchor_pos = _score_appendix_section("", compacted, signals)
    if anchor_pos is None or score <= 0:
        return fallback_out, True
    m_pos = fallback_out.find("[... middle section omitted")
    if m_pos != -1:
        m_end = fallback_out.find("...]", m_pos)
        actual_head_end = len(fallback_out[:m_pos].rstrip())
        actual_tail_len = len(fallback_out[m_end + 4 :].lstrip()) if m_end != -1 else 0
        actual_tail_start = len(compacted) - actual_tail_len
        if anchor_pos + 250 <= actual_head_end or (
            actual_tail_len > 250 and anchor_pos >= actual_tail_start + 250
        ):
            return fallback_out, True
    anchored = _trim_section_to_budget(compacted, max_chars, anchor_pos=anchor_pos)
    return (anchored if anchored else fallback_out), True


def select_targeted_appendix_sections(
    appendix_text: str,
    open_gaps: list[dict[str, Any]],
    claims_by_id: dict[str, dict[str, Any]] | None = None,
    *,
    max_chars: int = 48000,
) -> tuple[str, bool]:
    """Select appendix sections targeting `open_gaps` within `max_chars` (read-only closure)."""
    # Cases: empty appendix / max_chars <= 0 / fits whole / 0-1 sections / matched + Tier-0 fallback / ultra-tight budget.
    compacted = _compact_appendix_noise(appendix_text)
    if not compacted or max_chars <= 0:
        return "", bool(compacted)
    if len(compacted) <= max_chars:
        return compacted, False

    signals = _extract_closure_query_signals(open_gaps, claims_by_id)
    sections = _split_appendix_sections(compacted)
    if len(sections) <= 1:
        return _select_monolithic_appendix(compacted, signals, max_chars)

    omission_note = "\n\n[... lower-priority appendix sections omitted for uniform token budget ...]"
    if max_chars <= len(omission_note) + 40:
        return _truncate_body_head_tail(compacted, max_chars, head_ratio=0.85)
    avail = max_chars - len(omission_note)

    matched: list[tuple[int, int, int, str, str, int | None]] = []
    fallback: list[tuple[int, int, str, str, int | None]] = []
    for idx, hdr, body in sections:
        score, tier, anchor_pos = _score_appendix_section(hdr, body, signals)
        if score >= 20:
            matched.append((score, tier, idx, hdr, body, anchor_pos))
        else:
            fallback.append((tier, idx, hdr, body, anchor_pos))

    matched.sort(key=lambda item: (-item[0], item[1], item[2]))
    fallback.sort(key=lambda item: (item[0], item[1]))

    chosen: dict[int, str] = {}
    used = 0
    matched_secs = [(idx, hdr, body, anchor_pos) for _, _, idx, hdr, body, anchor_pos in matched]
    used, omit_matched = _pack_section_group(
        matched_secs, avail=avail, chosen=chosen, used=used, fair_share=True
    )
    omit_fallback = False
    for tier in (0, 1, 2):
        tier_secs = [(idx, hdr, body, anchor_pos) for t, idx, hdr, body, anchor_pos in fallback if t == tier]
        used, tier_omit = _pack_section_group(
            tier_secs, avail=avail, chosen=chosen, used=used, fair_share=(tier == 0)
        )
        omit_fallback = omit_fallback or tier_omit

    if not chosen:
        return _truncate_body_head_tail(compacted, max_chars, head_ratio=0.85)

    ordered = "\n\n".join(chosen[i] for i in sorted(chosen))
    needs_note = omit_matched or omit_fallback or len(ordered) < len(compacted)
    if needs_note:
        return f"{ordered}{omission_note}".strip()[:max_chars], True
    return ordered, False


def _truncate_body_head_tail(clean_text: str, budget: int, *, head_ratio: float = 0.80) -> tuple[str, bool]:
    """Uniform head+tail truncation preserving sentence/paragraph boundaries."""
    if len(clean_text) <= budget:
        return clean_text, False
    omission_marker = (
        "\n\n[... middle section omitted due to uniform cohort character budget; "
        "record omitted material as unobservable rather than nonexistent ...]\n\n"
    )
    # Boundary cases: budget <= 0, budget < len(stripped_marker), avail < 40, normal budget.
    stripped_marker = omission_marker.strip()
    if budget <= 0 or budget < len(stripped_marker):
        return "", True
    avail = budget - len(omission_marker)
    if avail < 40:
        return stripped_marker, True
    head_budget = int(head_ratio * avail)
    tail_budget = avail - head_budget

    head_raw = clean_text[:head_budget]
    last_para = head_raw.rfind("\n\n")
    last_sent = head_raw.rfind(". ")
    if last_para > int(0.80 * head_budget):
        head_part = head_raw[:last_para].strip()
    elif last_sent > int(0.80 * head_budget):
        head_part = head_raw[: last_sent + 1].strip()
    else:
        head_part = head_raw.strip()

    tail_raw = clean_text[-tail_budget:] if tail_budget > 0 else ""
    first_para = tail_raw.find("\n\n")
    if 0 < first_para < int(0.25 * max(tail_budget, 1)):
        tail_part = tail_raw[first_para + 2 :].strip()
    else:
        tail_part = tail_raw.strip()

    combined = f"{head_part}{omission_marker}{tail_part}".strip() if tail_part else f"{head_part}{omission_marker}".strip()
    return combined, True


def _sanitize_text_block(
    text: str,
    *,
    known_authors: list[str] | None = None,
    title_to_scrub: str | None = None,
) -> str:
    """Apply aggressive multi-pass sanitization to remove all identifying/venue/award cues."""
    # Preserve math notation while normalizing ligatures and full-width letters before redaction.
    text = _normalize_pdf_compat(text)

    # Pass 1: Protect technical standards before stripping publisher acronyms
    text = re.sub(r"(?i)\bIEEE\s*[- ]?\s*754\b", "FP-754", text)
    text = re.sub(r"(?i)\bIEEE\s*[- ]?\s*802\.\d+[a-z]*\b", "STD-802", text)

    # Pass 2: Drop entire lines matching copyright / proceedings / award / arXiv banners
    cleaned_lines: list[str] = []
    skip_acm_ref_block = False
    for ln in text.splitlines():
        s = ln.strip()
        if re.match(r"(?i)^(?:ACM\s+Reference\s+Format|CCS\s+Concepts)\s*:?", s):
            skip_acm_ref_block = True
            continue
        if skip_acm_ref_block:
            if not s or re.match(r"(?i)^(?:#{1,3}\s*|\d+\.?\s+|[IVX]+\.?\s+)?(?:1\s+)?Introduction\b", s):
                skip_acm_ref_block = False
            else:
                # End block after short copyright/citation lines
                if len(s) > 220 and not _looks_like_copyright_or_footer(s):
                    skip_acm_ref_block = False
                else:
                    continue

        if any(p.match(s) for p in _LINE_DROP_PATTERNS):
            continue
        # Drop lines that are predominantly emails or copyright notices
        if _looks_like_copyright_or_footer(s) and len(s) < 260:
            if re.search(
                rf"(?i)(?:Permission to make|ACM ISBN|10\.1145|10\.1109|Authorized licensed|{_COPYRIGHT_NOTICE}|©|Reference Format|Corresponding author)",
                s,
            ):
                continue
        cleaned_lines.append(ln)

    text = "\n".join(cleaned_lines)

    # Pass 3: Inline redactions (URLs including line-wrapped URLs, emails, arXiv IDs, DOIs, copyright snippets, awards, venues)
    text = _WRAPPED_URL_RE.sub("[ANONYMIZED_URL]", text)
    text = re.sub(r"(?i)(?:https?://\S+|www\.\S+)", "[ANONYMIZED_URL]", text)
    text = re.sub(r"(?i)(?:(?:github|gitlab|huggingface)\.(?:com|co)/\S+|[\w.-]+\.github\.io\b\S*)", "[ANONYMIZED_URL]", text)
    text = re.sub(r"(?:\{[^{}\n]*\}|[A-Za-z0-9._%+-]+)@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[ANONYMIZED_EMAIL]", text)
    text = re.sub(r"(?i)\barxiv\s*:\s*\d{4}\.\d{4,5}(?:v\d+)?\b", "[PREPRINT_ID]", text)
    text = re.sub(r"(?i)\bdoi\s*[:/]?\s*10\.\d{4,9}/\s*\S*", "[DOI_REDACTED]", text)
    text = re.sub(r"10\.(?:1145|1109)/\s*\S*", "[DOI_REDACTED]", text)
    text = re.sub(r"(?i)97[89]-[0-9]-[0-9]{3,5}-[0-9]{3,5}(?:-[0-9X])?", "[ISBN_REDACTED]", text)
    text = re.sub(r"(?i)©\s*\d{4}[^\n]*", "", text)
    text = re.sub(r"(?i)copyright\s*(?:©|\(c\))?\s*\d{4}[^\n]*", "", text)
    text = re.sub(r"(?i)permission\s+to\s+make\s+digital\s+or\s+hard\s+copies[^\n]*", "", text)
    text = re.sub(r"(?i)authorized\s+licensed\s+use\s+limited\s+to[^\n]*", "", text)
    text = re.sub(r"(?i)acm\s+reference\s+format[^\n]*", "", text)
    # Catch copyright patterns that survive Pass 2 line-length caps or wrapped line breaks.
    text = AUDIT_PATTERNS["publisher_copyright"].sub("[COPYRIGHT_REDACTED]", text)

    # Redact award & decision markers
    text = AUDIT_PATTERNS["award_or_decision"].sub("[REDACTED]", text)
    text = AUDIT_PATTERNS["venue_banner"].sub("[VENUE]", text)
    text = AUDIT_PATTERNS["venue_acronym"].sub("[VENUE]", text)

    # Pass 4: Scrub known author names (full names >= 5 chars, avoiding tiny 2-letter tokens)
    if known_authors:
        # Sort longest first so full names are scrubbed cleanly
        uniq_authors = sorted(
            {_normalize_pdf_compat(a).strip() for a in known_authors if a and len(a.strip()) >= 5},
            key=len,
            reverse=True,
        )
        for author in uniq_authors:
            pat = _author_pattern(author)
            if pat is not None:
                text = pat.sub("[AUTHOR]", text)

    # Pass 5: Optionally scrub exact verbatim paper title if requested (prevents title-lookup memorization)
    if title_to_scrub and len(title_to_scrub.strip()) >= 15:
        t_clean = re.sub(r"\s+", " ", _normalize_pdf_compat(title_to_scrub).strip())
        # Scrub full title and subtitle if long enough
        t_pat = re.compile(re.escape(t_clean).replace(r"\ ", r"\s+"), flags=re.IGNORECASE)
        text = t_pat.sub("[MANUSCRIPT_TITLE]", text)

    # Pass 6: Flag unreadable PDF glyph runs without guessing math, strip null bytes, normalize whitespace
    text = text.replace("\x00", "")
    text = _DAMAGED_GLYPH_RE.sub("[UNREADABLE_GLYPH]", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def audit_blinding(
    blind_text: str,
    *,
    known_authors: list[str] | None = None,
    forbidden_title: str | None = None,
) -> tuple[bool, list[str]]:
    """Programmatically verify zero leakage of venue, author, copyright, award, or URL cues.

    Returns:
        (passed: bool, findings: list[str])
    """
    norm_text = _normalize_pdf_compat(blind_text)
    findings: list[str] = []
    for name, pat in AUDIT_PATTERNS.items():
        m = pat.search(norm_text)
        if m:
            snippet = norm_text[max(0, m.start() - 25) : min(len(norm_text), m.end() + 25)]
            findings.append(f"{name}: matched {m.group(0)!r} in {snippet!r}")

    if known_authors:
        for author in known_authors:
            author = _normalize_pdf_compat(author).strip()
            if len(author) >= 6:
                pat = _author_pattern(author)
                if pat is not None:
                    m = pat.search(norm_text)
                    if m:
                        findings.append(f"author_leak: matched {m.group(0)!r}")

    if forbidden_title and len(forbidden_title.strip()) >= 15:
        t_clean = re.sub(r"\s+", " ", _normalize_pdf_compat(forbidden_title).strip())
        t_pat = re.compile(re.escape(t_clean).replace(r"\ ", r"\s+"), flags=re.IGNORECASE)
        if t_pat.search(norm_text):
            findings.append(f"title_leak: verbatim title found ({t_clean[:50]!r})")

    return (len(findings) == 0), findings


def blind_paper(
    paper: RawPaper,
    anon_id: str,
    *,
    max_body_chars: int = 16000,
    max_abstract_chars: int = 2400,
    include_title: bool = False,
    strict: bool = True,
    preserve_technical_appendix: bool = False,
    inline_appendix: bool = True,
) -> BlindedPaper:
    """Convert a RawPaper into a uniformly formatted, length-equalized BlindedPaper."""
    raw_text = paper.raw_text
    known_authors = list(paper.authors)

    # Extract abstract & body, stripping preamble
    abstract_text, body_text, preamble_names = _strip_preamble_keep_from_abstract(
        raw_text, explicit_abstract=paper.abstract, title=paper.title
    )
    known_authors.extend(preamble_names)

    title_to_scrub = None if include_title else paper.title
    clean_abstract = _sanitize_text_block(
        abstract_text, known_authors=known_authors, title_to_scrub=title_to_scrub
    )[:max_abstract_chars].strip()

    visibility: dict[str, Any]
    clean_app_compacted = ""
    if preserve_technical_appendix:
        main_raw, app_raw, split_meta = split_body_and_technical_appendix(body_text)
        clean_main = _sanitize_text_block(
            main_raw, known_authors=known_authors, title_to_scrub=title_to_scrub
        )
        clean_app = (
            _sanitize_text_block(app_raw, known_authors=known_authors, title_to_scrub=title_to_scrub)
            if app_raw
            else ""
        )
        clean_app_compacted = _compact_appendix_noise(clean_app) if clean_app else ""
        app_available = bool(clean_app)
        # Main-Body-First priority: never truncate the main body just to reserve space for appendices.
        clean_body, body_truncated = _truncate_body_head_tail(clean_main, max_body_chars)
        app_part = ""
        app_truncated = False
        if inline_appendix:
            remaining_budget = max(0, max_body_chars - len(clean_body))
            if app_available and remaining_budget >= 400:
                app_part, app_truncated = _budget_technical_appendix(clean_app, remaining_budget)
            app_included = bool(app_part)
            app_chars_kept = len(app_part)
        else:
            app_included = False
            app_chars_kept = 0

        visibility = {
            "body_truncated": body_truncated,
            "appendix_available": app_available,
            "appendix_included": app_included,
            "appendix_truncated": app_truncated,
            "body_chars_raw": len(clean_main),
            "body_chars_kept": len(clean_body),
            "appendix_chars_raw": len(clean_app),
            "appendix_chars_kept": app_chars_kept,
            "mid_sentence_guard_triggered": bool(split_meta.get("mid_sentence_guard_triggered", False)),
        }
    else:
        body_text = _strip_terminal_sections(body_text)
        clean_main = _sanitize_text_block(
            body_text, known_authors=known_authors, title_to_scrub=title_to_scrub
        )
        clean_body, body_truncated = _truncate_body_head_tail(clean_main, max_body_chars)
        app_part = ""
        app_available = False
        visibility = {
            "body_truncated": body_truncated,
            "appendix_available": False,
            "appendix_included": False,
            "appendix_truncated": False,
            "body_chars_raw": len(clean_main),
            "body_chars_kept": len(clean_body),
            "appendix_chars_raw": 0,
            "appendix_chars_kept": 0,
            "mid_sentence_guard_triggered": False,
        }

    sections = [f"# [{anon_id}]"]
    if include_title and paper.title:
        clean_title = _sanitize_text_block(paper.title, known_authors=known_authors)
        sections.append(f"## Title\n{clean_title}")
    sections.append(f"## Abstract\n{clean_abstract}")
    sections.append(f"## Main Body\n{clean_body}")
    if inline_appendix:
        if app_part:
            sections.append(f"## Technical Appendix (Sanitized Proofs & Extended Results)\n{app_part}")
        elif app_available:
            sections.append(
                "## Technical Appendix\n"
                "[... technical appendix omitted due to uniform cohort character budget; "
                "record omitted material as unobservable rather than nonexistent ...]"
            )

    blind_text = "\n\n".join(sections)

    passed, findings = audit_blinding(
        blind_text,
        known_authors=known_authors,
        forbidden_title=title_to_scrub,
    )
    if clean_app_compacted and not inline_appendix:
        app_passed, app_findings = audit_blinding(
            clean_app_compacted,
            known_authors=known_authors,
            forbidden_title=title_to_scrub,
        )
        passed = passed and app_passed
        findings.extend(f"appendix:{f}" for f in app_findings)
    if strict and not passed:
        raise ValueError(
            f"Blinding audit FAILED for {paper.paper_id} ({anon_id}): {findings[:5]}"
        )

    return BlindedPaper(
        anon_id=anon_id,
        blind_text=blind_text,
        char_count=len(blind_text),
        audit_passed=passed,
        audit_findings=findings,
        visibility=visibility,
        appendix_text=clean_app_compacted,
    )


def blind_pdf_file(
    pdf_path: str | Path,
    *,
    paper_id: str | None = None,
    title: str = "",
    authors: list[str] | None = None,
    venue: str = "",
    year: int | None = None,
    label: str = "",
) -> RawPaper:
    """Load a PDF file via geometry-aware extraction into a RawPaper ready for blinding."""
    p = Path(pdf_path)
    out_pages, meta_authors, meta_title = _extract_cleaned_pages(p)
    raw_text = re.sub(
        r"([A-Za-z])-\n([a-z])", r"\1\2", "\n\n".join(page for page in out_pages if page)
    )
    stripped_len = len(raw_text.strip())
    # Scope the <200-char floor to multi-page PDFs so 1-page title-only drafts still load.
    if stripped_len == 0 or (len(out_pages) >= 2 and stripped_len < 200):
        raise ValueError(
            f"PDF contains insufficient extractable text ({stripped_len} chars across "
            f"{len(out_pages)} page(s)); it appears scanned or image-only: {p}"
        )
    main_body_pages = count_main_body_pages_from_pages(out_pages)
    all_authors = list(authors or []) + meta_authors
    return RawPaper(
        paper_id=paper_id or p.stem,
        title=title or meta_title,
        raw_text=raw_text,
        authors=all_authors,
        source_path=str(p),
        venue=venue,
        year=year,
        label=label,
        metadata={"main_body_pages": main_body_pages},
    )


def create_sealed_pool(
    candidate: RawPaper | None,
    references: list[RawPaper],
    *,
    max_body_chars: int = 70000,
    include_title: bool = False,
    strict: bool = True,
    preserve_technical_appendix: bool = True,
) -> SealedPool:
    """Cryptographically shuffle candidate + reference papers and seal the identity map."""
    items: list[tuple[bool, RawPaper]] = [(False, r) for r in references]
    if candidate is not None:
        items.append((True, candidate))

    rng = secrets.SystemRandom()
    rng.shuffle(items)

    blinded_papers: list[BlindedPaper] = []
    key_map: dict[str, dict[str, Any]] = {}
    candidate_anon_id: str | None = None

    for idx, (is_cand, raw) in enumerate(items, start=1):
        anon_id = f"Paper_{idx:02d}"
        bp = blind_paper(
            raw,
            anon_id,
            max_body_chars=max_body_chars,
            include_title=include_title,
            strict=strict,
            preserve_technical_appendix=preserve_technical_appendix,
        )
        blinded_papers.append(bp)
        key_map[anon_id] = {
            "paper_id": raw.paper_id,
            "is_candidate": is_cand,
            "title": raw.title,
            "venue": raw.venue,
            "year": raw.year,
            "label": raw.label,
            "source_path": raw.source_path,
            "char_count": bp.char_count,
            "audit_passed": bp.audit_passed,
        }
        if is_cand:
            candidate_anon_id = anon_id

    return SealedPool(
        papers=blinded_papers,
        key_map=key_map,
        candidate_anon_id=candidate_anon_id,
    )


def _author_pattern(author: str) -> re.Pattern[str] | None:
    """Compile a flexible word-bounded regex for a multi-token author name (supports dotted suffixes)."""
    parts = [re.escape(p) for p in author.split() if len(p) >= 2]
    if len(parts) < 2:
        return None
    return re.compile(r"(?<!\w)" + r"\s+".join(parts) + r"(?!\w)", flags=re.IGNORECASE)


_PAGE0_CAPTION_RE = re.compile(r"^(?:Figure|Fig\.?|Table)\s*1\s*(?:[:.\-–—]|$)", re.I)
_ANY_CAPTION_RE = re.compile(r"^(?:Figure|Fig\.?|Table)\s*\d+\s*(?:[:.\-–—]|$)", re.I)
_INTRO_OR_ABSTRACT_RE = re.compile(r"^(?:#{1,4}\s*)?(?:abstract\b|1\.?\s+introduction\b|I\.?\s+introduction\b)", re.I)
_BADGE_SHORT_TEXT_RE = re.compile(r"(?i)\b(?:results?\s+(?:reproduced|replicated)|acm|ieee|usenix)\b")
_PREAMBLE_AUTHOR_HINT_RE = re.compile(
    r"(?i)(?:@|university|institute|college|department|school|laboratory|lab\b|research|"
    r"google|microsoft|meta|nvidia|intel|amd|amazon|apple|ibm|equal\s+contribution|"
    r"correspond(?:ing|ence)|https?://|github\.com)"
)


@dataclass
class _Page0Context:
    page: pymupdf.Page
    w_pt: float
    h_pt: float
    text_blocks: list[tuple[pymupdf.Rect, str]]
    figure_prims: list[pymupdf.Rect]
    table_prims: list[pymupdf.Rect]
    copyright_rects: list[pymupdf.Rect]
    forbidden_rects: list[pymupdf.Rect]
    caption_blocks: list[tuple[pymupdf.Rect, str]]
    abstract_y0: float | None
    author_end_y1: float | None


def _page_text_blocks(page: pymupdf.Page) -> list[tuple[pymupdf.Rect, str]]:
    return [
        (pymupdf.Rect(float(b[0]), float(b[1]), float(b[2]), float(b[3])), str(b[4]).strip())
        for b in (page.get_text("blocks") or [])
        if len(b) >= 7 and b[6] == 0 and str(b[4]).strip()
    ]


def _extract_pdf_known_authors(
    doc: pymupdf.Document,
    p0_blocks: list[tuple[pymupdf.Rect, str]],
    first_visual_y0: float | None,
) -> list[str]:
    """Collect deduplicated author names from PDF metadata and Page 0 pre-figure preamble."""
    meta_title, names = _detect_pdf_title_and_authors(doc)
    abs_y0 = min((r.y0 for r, txt in p0_blocks if re.match(r"^(?:#{1,4}\s*)?abstract\b", txt, re.I)), default=None)
    if abs_y0 is not None:
        cutoff_y = min(abs_y0, first_visual_y0) if first_visual_y0 is not None else abs_y0
        preamble_lines = [
            ln.strip()
            for r, txt in sorted(p0_blocks, key=lambda item: (item[0].y0, item[0].x0))
            if r.y1 <= cutoff_y + 4.0
            for ln in txt.splitlines()
            if ln.strip()
        ]
        if len(preamble_lines) > 1:
            names.extend(_extract_names_from_preamble("\n".join(preamble_lines[1:]), title=meta_title))

    deduped: list[str] = []
    seen: set[str] = set()
    for n in names:
        norm = " ".join(n.split())
        if len(norm) >= 5 and norm.lower() not in seen:
            seen.add(norm.lower())
            deduped.append(norm)
    return deduped


def _mask_pdf_rects_on_image(
    draw: Any,
    rects: list[pymupdf.Rect],
    clip_rect: pymupdf.Rect,
    img_size: tuple[int, int],
) -> None:
    """Paint white boxes over PDF-space rects mapped into a clipped image."""
    img_w, img_h = img_size
    sx = float(img_w) / max(float(clip_rect.width), 1.0)
    sy = float(img_h) / max(float(clip_rect.height), 1.0)
    for r in rects:
        inter = pymupdf.Rect(r) & clip_rect
        if inter.is_empty:
            continue
        x0 = max(0, int((inter.x0 - clip_rect.x0) * sx) - 2)
        y0 = max(0, int((inter.y0 - clip_rect.y0) * sy) - 2)
        x1 = min(img_w, int((inter.x1 - clip_rect.x0) * sx) + 2)
        y1 = min(img_h, int((inter.y1 - clip_rect.y0) * sy) + 2)
        if x1 > x0 and y1 > y0:
            draw.rectangle([x0, y0, x1, y1], fill="white")


def _mask_technical_standards(txt: str) -> str:
    txt = re.sub(r"(?i)\bIEEE\s*[- ]?\s*754\b", lambda m: "F" * len(m.group(0)), txt)
    return re.sub(r"(?i)\bIEEE\s*[- ]?\s*802\.\d+[a-z]*\b", lambda m: "S" * len(m.group(0)), txt)


def _collect_sensitive_text_rects(
    page: pymupdf.Page,
    clip_rect: pymupdf.Rect,
    *,
    author_pats: list[re.Pattern[str]],
) -> tuple[list[pymupdf.Rect], list[pymupdf.Rect]]:
    """Return (all_sensitive_text_rects, badge_specific_text_rects) inside `clip_rect`."""
    lines_by_key: dict[tuple[int, int], list[tuple[pymupdf.Rect, str]]] = {}
    for w in page.get_text("words", clip=clip_rect) or []:
        if len(w) >= 8:
            lines_by_key.setdefault((int(w[5]), int(w[6])), []).append(
                (pymupdf.Rect(float(w[0]), float(w[1]), float(w[2]), float(w[3])), str(w[4]))
            )

    blocks_by_id: dict[int, list[list[tuple[pymupdf.Rect, str]]]] = {}
    for (bno, _), wlist in sorted(lines_by_key.items()):
        blocks_by_id.setdefault(bno, []).append(wlist)

    redact_rects: list[pymupdf.Rect] = []
    badge_rects: list[pymupdf.Rect] = []
    scan_pats = [*AUDIT_PATTERNS.values(), *author_pats]
    award_pat = AUDIT_PATTERNS["award_or_decision"]

    def _scan_indexed(text: str, entries: list[tuple[int, int, pymupdf.Rect]], patterns: list[re.Pattern[str]]) -> None:
        masked = _mask_technical_standards(text)
        for pat in patterns:
            for m in pat.finditer(masked):
                matched = [r for ws, we, r in entries if we > m.start() and ws < m.end()]
                redact_rects.extend(matched)
                if pat is award_pat:
                    badge_rects.extend(matched)

    for line_items in blocks_by_id.values():
        block_entries: list[tuple[int, int, pymupdf.Rect]] = []
        block_parts: list[str] = []
        cursor = 0
        for wlist in line_items:
            line_entries: list[tuple[int, int, pymupdf.Rect]] = []
            line_parts: list[str] = []
            lcur = 0
            line_union = pymupdf.Rect()
            for idx, (wr, wt) in enumerate(wlist):
                if idx > 0:
                    line_parts.append(" ")
                    lcur += 1
                    cursor += 1
                line_parts.append(wt)
                line_entries.append((lcur, lcur + len(wt), wr))
                block_entries.append((cursor, cursor + len(wt), wr))
                line_union |= wr
                lcur += len(wt)
                cursor += len(wt)

            line_txt = "".join(line_parts)
            line_chk = _mask_technical_standards(line_txt).strip()
            if any(p.match(line_chk) for p in _VISUAL_LINE_DROP_PATTERNS):
                redact_rects.append(line_union)
                if award_pat.search(line_txt) or _BADGE_SHORT_TEXT_RE.search(line_txt):
                    badge_rects.append(line_union)
            else:
                _scan_indexed(line_txt, line_entries, scan_pats)
                if len(line_chk) <= 60 and _BADGE_SHORT_TEXT_RE.search(line_chk):
                    badge_rects.append(line_union)

            block_parts.extend((line_txt, "\n"))
            cursor += 1

        if len(line_items) > 1:
            _scan_indexed("".join(block_parts), block_entries, [*scan_pats, _WRAPPED_URL_RE])

    return redact_rects, badge_rects


def _find_interior_badge_rects(
    page: pymupdf.Page,
    badge_text_rects: list[pymupdf.Rect],
    blocked_digests: set[bytes],
) -> list[pymupdf.Rect]:
    """Identify graphical/vector badges on interior pages while preserving real figures."""
    w_pt = float(page.rect.width) or 612.0
    h_pt = float(page.rect.height) or 792.0
    caption_rects = [r for r, txt in _page_text_blocks(page) if _ANY_CAPTION_RE.match(txt)]

    visual_cands: list[tuple[pymupdf.Rect, bytes | None]] = [
        (pymupdf.Rect(im["bbox"]), im.get("digest"))
        for im in (page.get_image_info(hashes=True) or [])
        if pymupdf.Rect(im["bbox"]).width >= 10 and pymupdf.Rect(im["bbox"]).height >= 10
    ] + [
        (pymupdf.Rect(dr), None)
        for dr in (page.cluster_drawings(x_tolerance=6, y_tolerance=6) or [])
        if pymupdf.Rect(dr).width >= 12 and pymupdf.Rect(dr).height >= 12
    ]

    to_mask: list[pymupdf.Rect] = []
    for r, digest in visual_cands:
        is_badge_sized = r.width <= 0.35 * w_pt and r.height <= 0.30 * h_pt
        if digest and is_badge_sized and digest in blocked_digests:
            to_mask.append(r)
            continue
        if is_badge_sized and any((r + (-36, -36, 36, 36)).intersects(br) for br in badge_text_rects):
            to_mask.append(r)
            continue
        is_small_icon = (
            r.width <= 0.22 * w_pt and r.height <= 0.16 * h_pt and (r.width * r.height) <= 0.025 * w_pt * h_pt
        )
        in_extended_edge = r.y1 < 0.16 * h_pt or r.y0 > 0.84 * h_pt or r.x1 < 0.12 * w_pt or r.x0 > 0.88 * w_pt
        if is_small_icon and in_extended_edge:
            in_tight_top_bottom = r.y1 < 0.13 * h_pt or r.y0 > 0.87 * h_pt
            near_caption = (not in_tight_top_bottom) and any((c + (-24, -90, 24, 50)).intersects(r) for c in caption_rects)
            near_large_fig = any(
                (other is not r)
                and (other.width >= 0.25 * w_pt or other.height >= 0.18 * h_pt)
                and (other + (-24, -24, 24, 24)).intersects(r)
                for other, _ in visual_cands
            )
            if not near_caption and not near_large_fig:
                to_mask.append(r)
    return to_mask


def _collect_page0_visuals(
    page: pymupdf.Page,
    w_pt: float,
    h_pt: float,
) -> tuple[list[pymupdf.Rect], list[pymupdf.Rect]]:
    """Collect valid figure and table visual primitives on Page 0 outside header/footer bands."""
    top_banner_y, footer_y = 0.08 * h_pt, 0.90 * h_pt

    def _valid(r: pymupdf.Rect, *, allow_thin_cluster: bool = False) -> bool:
        if r.width < 18 or r.height < 12 or r.y1 <= top_banner_y or r.y0 >= footer_y:
            return False
        if not allow_thin_cluster and (r.width / max(r.height, 1.0) > 25.0 and r.height < 18):
            return False
        return not (r.width > 0.82 * w_pt and r.height > 0.72 * h_pt)

    fig_prims = [
        r
        for r in (
            [pymupdf.Rect(im["bbox"]) for im in (page.get_image_info(xrefs=False) or [])]
            + [pymupdf.Rect(dr) for dr in (page.cluster_drawings(x_tolerance=10, y_tolerance=10) or [])]
        )
        if _valid(r)
    ]
    tbl_prims = [
        pymupdf.Rect(dr)
        for dr in (page.cluster_drawings(x_tolerance=12, y_tolerance=42, final_filter=False) or [])
        if _valid(pymupdf.Rect(dr), allow_thin_cluster=True)
    ]
    return fig_prims, tbl_prims


def _merge_rect_cluster(
    seeds: list[pymupdf.Rect],
    candidates: list[pymupdf.Rect],
    *,
    gap_x: float = 24.0,
    gap_y: float = 28.0,
) -> tuple[list[pymupdf.Rect], pymupdf.Rect]:
    """Transitively expand `seeds` with nearby `candidates` and return (members, union_rect)."""
    linked = list(seeds)
    union = pymupdf.Rect(seeds[0])
    for s in seeds[1:]:
        union |= s
    changed = True
    while changed:
        changed = False
        for c in candidates:
            if c not in linked and (union + (-gap_x, -gap_y, gap_x, gap_y)).intersects(c):
                linked.append(c)
                union |= c
                changed = True
    return linked, union


def _crop_passes_page0_guardrails(
    ctx: _Page0Context,
    crop: pymupdf.Rect,
    allowed_caption: pymupdf.Rect | None,
    linked_visuals: list[pymupdf.Rect],
) -> bool:
    """Enforce fail-closed Page 0 figure crop boundaries."""
    if crop.width < 0.22 * ctx.w_pt or crop.height < 0.08 * ctx.h_pt or (crop.width * crop.height) < 0.02 * ctx.w_pt * ctx.h_pt:
        return False
    if crop.width > 0.94 * ctx.w_pt and crop.height > 0.72 * ctx.h_pt:
        return False
    if crop.y0 < 0.08 * ctx.h_pt or crop.y1 > 0.90 * ctx.h_pt:
        return False
    if crop.y1 > 0.65 * ctx.h_pt:
        for cr in ctx.copyright_rects:
            if (cr + (-24, -24, 24, 24)).intersects(crop):
                return False
            if crop.y1 > 0.78 * ctx.h_pt and min(crop.x1, cr.x1) > max(crop.x0, cr.x0) - 20:
                return False
    if any((fr + (-4, -4, 4, 4)).intersects(crop) for fr in ctx.forbidden_rects):
        return False

    for br, btxt in ctx.text_blocks:
        if allowed_caption is not None and br == allowed_caption:
            continue
        br_in = br & ctx.page.rect
        inside_visual = (
            len(btxt) < 120
            and not _INTRO_OR_ABSTRACT_RE.match(btxt)
            and any(
                not (vr & br_in).is_empty and ((vr & br_in).get_area() / max(br_in.get_area(), 1.0)) >= 0.60
                for vr in linked_visuals
            )
        )
        if inside_visual:
            continue
        inter = br & crop
        if not inter.is_empty and inter.width >= 40.0 and inter.height >= 6.0 and (len(btxt) >= 120 or _INTRO_OR_ABSTRACT_RE.match(btxt)):
            return False
    return True


def _build_page0_context(
    page: pymupdf.Page,
    author_pats: list[re.Pattern[str]],
    text_blocks: list[tuple[pymupdf.Rect, str]],
    visuals: tuple[list[pymupdf.Rect], list[pymupdf.Rect]],
) -> _Page0Context:
    w_pt, h_pt = float(page.rect.width) or 612.0, float(page.rect.height) or 792.0
    fig_prims, tbl_prims = visuals
    top_banner_y, footer_y = 0.08 * h_pt, 0.90 * h_pt
    substantial = [r for r in (fig_prims + tbl_prims) if r.width >= 0.20 * w_pt and r.height >= 0.07 * h_pt]

    copyright_rects = [
        r
        for r, txt in text_blocks
        if (r.y0 > 0.65 * h_pt and (_looks_like_copyright_or_footer(txt) or _looks_like_banner_or_venue(txt)))
        or (r.y0 > 0.78 * h_pt and bool(_PREAMBLE_AUTHOR_HINT_RE.search(txt)))
    ]
    abstract_y0 = min(
        (r.y0 for r, txt in text_blocks if r.y0 >= top_banner_y and _INTRO_OR_ABSTRACT_RE.match(txt)),
        default=None,
    )
    caption_blocks = [
        (r, txt)
        for r, txt in text_blocks
        if top_banner_y <= r.y0 and r.y1 <= footer_y and _PAGE0_CAPTION_RE.match(txt)
        and not (r.y0 > 0.65 * h_pt and _looks_like_copyright_or_footer(txt))
    ]
    caption_set = {id(r) for r, _ in caption_blocks}

    preamble_limit = abstract_y0 if abstract_y0 is not None else 0.40 * h_pt
    first_visual_y0 = min((r.y0 for r in substantial), default=preamble_limit)
    forbidden_rects = [r for r, _ in text_blocks if r.y1 <= top_banner_y or r.y0 >= footer_y] + copyright_rects
    author_end_y1: float | None = None
    for r, txt in sorted(text_blocks, key=lambda item: (item[0].y0, item[0].x0)):
        if r.y0 >= preamble_limit or id(r) in caption_set:
            continue
        if any((vp + (-8, -8, 8, 8)).intersects(r) for vp in substantial):
            continue
        if r.y1 <= first_visual_y0 + 4.0 or _PREAMBLE_AUTHOR_HINT_RE.search(txt) or any(p.search(txt) for p in author_pats):
            forbidden_rects.append(r)
            author_end_y1 = r.y1 if author_end_y1 is None else max(author_end_y1, r.y1)

    return _Page0Context(
        page=page, w_pt=w_pt, h_pt=h_pt, text_blocks=text_blocks,
        figure_prims=fig_prims, table_prims=tbl_prims,
        copyright_rects=copyright_rects, forbidden_rects=forbidden_rects,
        caption_blocks=caption_blocks, abstract_y0=abstract_y0, author_end_y1=author_end_y1,
    )


def _render_verified_page0_crop(
    ctx: _Page0Context,
    union_r: pymupdf.Rect,
    cap_r: pymupdf.Rect | None,
    linked: list[pymupdf.Rect],
    *,
    dpi: int,
    author_pats: list[re.Pattern[str]],
) -> Any | None:
    from PIL import Image, ImageDraw

    crop = pymupdf.Rect(
        max(0.0, union_r.x0 - 4.0), max(0.0, union_r.y0 - 4.0),
        min(ctx.w_pt, union_r.x1 + 4.0), min(ctx.h_pt, union_r.y1 + 4.0),
    )
    if not _crop_passes_page0_guardrails(ctx, crop, cap_r, linked):
        return None
    pix = ctx.page.get_pixmap(dpi=dpi, clip=crop)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    redact_rects, _ = _collect_sensitive_text_rects(ctx.page, crop, author_pats=author_pats)
    _mask_pdf_rects_on_image(ImageDraw.Draw(img), redact_rects, crop, img.size)
    return img


def _find_caption_anchored_crop(
    ctx: _Page0Context,
    *,
    dpi: int,
    author_pats: list[re.Pattern[str]],
) -> Any | None:
    ordered = sorted(
        ctx.caption_blocks,
        key=lambda item: (1 if item[1].lower().startswith("table") else 0, item[0].y0, item[0].x0),
    )
    for cap_r, cap_txt in ordered:
        is_table = cap_txt.lower().startswith("table")
        is_wide = cap_r.width > 0.50 * ctx.w_pt or (cap_r.x0 < 0.42 * ctx.w_pt and cap_r.x1 > 0.58 * ctx.w_pt)
        x_lo = 0.0 if is_wide else max(0.0, cap_r.x0 - 36.0, 0.45 * ctx.w_pt if cap_r.x0 >= 0.46 * ctx.w_pt else 0.0)
        x_hi = ctx.w_pt if is_wide else min(ctx.w_pt, cap_r.x1 + 36.0, 0.55 * ctx.w_pt if cap_r.x1 <= 0.54 * ctx.w_pt else ctx.w_pt)
        col_prims = [
            p for p in ((ctx.figure_prims + ctx.table_prims) if is_table else ctx.figure_prims)
            if p.x1 > x_lo + 10 and p.x0 < x_hi - 10 and (is_wide or not (p.x0 < x_lo - 40 and p.x1 > x_hi + 40))
        ]
        for direction in (("above", "below") if is_table else ("above",)):
            seeds = [
                p for p in col_prims
                if (
                    -10.0 <= (cap_r.y0 - p.y1) <= 0.10 * ctx.h_pt
                    if direction == "above"
                    else -10.0 <= (p.y0 - cap_r.y1) <= 0.08 * ctx.h_pt
                )
            ]
            if not seeds:
                continue
            scoped = [p for p in col_prims if (p.y1 <= cap_r.y0 + 10.0 if direction == "above" else p.y0 >= cap_r.y1 - 10.0)]
            linked, union = _merge_rect_cluster(seeds, scoped)
            img = _render_verified_page0_crop(ctx, union | cap_r, cap_r, linked, dpi=dpi, author_pats=author_pats)
            if img is not None:
                return img
    return None


def _find_teaser_crop(
    ctx: _Page0Context,
    *,
    dpi: int,
    author_pats: list[re.Pattern[str]],
) -> Any | None:
    if ctx.abstract_y0 is None or ctx.author_end_y1 is None or (ctx.abstract_y0 - ctx.author_end_y1) < 0.11 * ctx.h_pt:
        return None
    teaser_prims = sorted(
        (p for p in ctx.figure_prims if p.y0 >= max(0.08 * ctx.h_pt, ctx.author_end_y1 + 4.0) and p.y1 <= ctx.abstract_y0 - 4.0),
        key=lambda r: (r.y0, r.x0),
    )
    clusters: list[tuple[list[pymupdf.Rect], pymupdf.Rect]] = []
    seen_ids: set[int] = set()
    for p in teaser_prims:
        if id(p) in seen_ids:
            continue
        cl, cu = _merge_rect_cluster([p], teaser_prims)
        seen_ids.update(id(x) for x in cl)
        if cu.width >= 0.25 * ctx.w_pt and cu.height >= 0.09 * ctx.h_pt:
            clusters.append((cl, cu))
    if len(clusters) != 1:
        return None
    cl, cu = clusters[0]
    cap_match = next(
        (cr for cr, _ in ctx.caption_blocks if -8.0 <= (cr.y0 - cu.y1) <= 36.0 and cr.y1 <= ctx.abstract_y0),
        None,
    )
    return _render_verified_page0_crop(ctx, cu | cap_match if cap_match else cu, cap_match, cl, dpi=dpi, author_pats=author_pats)


def _extract_page0_blind_figure(
    page: pymupdf.Page,
    *,
    dpi: int = 110,
    author_pats: list[re.Pattern[str]] = (),
    text_blocks: list[tuple[pymupdf.Rect, str]] | None = None,
    visuals: tuple[list[pymupdf.Rect], list[pymupdf.Rect]] | None = None,
) -> Any | None:
    """Fail-closed extraction of a clean Figure 1 / Table 1 / pre-Abstract teaser from Page 0."""
    w_pt, h_pt = float(page.rect.width) or 612.0, float(page.rect.height) or 792.0
    blocks = _page_text_blocks(page) if text_blocks is None else text_blocks
    vis = _collect_page0_visuals(page, w_pt, h_pt) if visuals is None else visuals
    ctx = _build_page0_context(page, author_pats, blocks, vis)
    return (
        _find_caption_anchored_crop(ctx, dpi=dpi, author_pats=author_pats)
        or _find_teaser_crop(ctx, dpi=dpi, author_pats=author_pats)
    )


def _paste_tile_preserve_aspect(im: Any, tw: int, th: int) -> Any:
    """Resize `im` cleanly into a `(tw, th)` white tile without stretching cropped aspect ratios."""
    from PIL import Image

    if im.width == tw and im.height == th:
        return im
    tile = Image.new("RGB", (tw, th), "white")
    scale = min(float(tw) / max(im.width, 1), float(th) / max(im.height, 1))
    nw, nh = max(1, int(round(im.width * scale))), max(1, int(round(im.height * scale)))
    tile.paste(im.resize((nw, nh), Image.Resampling.LANCZOS), ((tw - nw) // 2, (th - nh) // 2))
    return tile


def render_blind_page_montages(
    pdf_path: str | Path,
    out_dir: str | Path,
    *,
    max_montages: int = 3,
    dpi: int = 110,
    tile_max_width: int = 650,
) -> list[Path]:
    """Render strictly blinded Page 0 figure/table crop (fail-closed) + interior PDF pages into 2x2 JPEG montages.

    Blinding guarantees:
    - On Page 0: never renders the full page; extracts only a verified, fail-closed Figure 1 / Table 1 /
      pre-Abstract teaser crop that avoids banners, footers, copyright boxes, title/author blocks, and
      small isolated icons, with in-crop sensitive text white-masked. Skips Page 0 on any ambiguity.
    - On interior pages (Page 1+): stops at References / Bibliography / Acknowledgments / Funding / Appendix
      (white-masking from mid-page headings downward), white-masks outer margins (9% top/bottom, 6% left/right)
      and bare line numbers outside the body text column,
      white-masks sensitive text boxes (venues, awards/decisions, URLs, emails, arXiv IDs, authors), and masks
      interior graphical/vector badges (repeated Page 0 logos/stamps, badge-text neighbors, and extended-margin icons).
    """
    from PIL import Image, ImageDraw

    pdf_p = Path(pdf_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open(str(pdf_p))
    n_pages = len(doc)
    if n_pages == 0:
        doc.close()
        return []

    p0 = doc[0]
    p0_w, p0_h = float(p0.rect.width) or 612.0, float(p0.rect.height) or 792.0
    p0_blocks = _page_text_blocks(p0)
    p0_visuals = _collect_page0_visuals(p0, p0_w, p0_h)
    first_vis_y0 = min(
        (r.y0 for r in (p0_visuals[0] + p0_visuals[1]) if r.width >= 0.20 * p0_w and r.height >= 0.07 * p0_h),
        default=None,
    )
    all_authors = _extract_pdf_known_authors(doc, p0_blocks, first_vis_y0)
    author_pats = [
        p
        for p in (_author_pattern(a) for a in sorted(all_authors, key=len, reverse=True))
        if p is not None
    ]

    page0_digests: set[bytes] = set()
    digest_pages: Counter[bytes] = Counter()
    max_interior = max_montages * 4
    for pidx in range(min(n_pages, 1 + max_interior)):
        p = doc[pidx]
        pw, ph = float(p.rect.width) or 612.0, float(p.rect.height) or 792.0
        seen_on_p = {
            im["digest"]
            for im in (p.get_image_info(hashes=True) or [])
            if im.get("digest") and pymupdf.Rect(im["bbox"]).width <= 0.35 * pw and pymupdf.Rect(im["bbox"]).height <= 0.30 * ph
        }
        if pidx == 0:
            page0_digests = seen_on_p
        for dig in seen_on_p:
            digest_pages[dig] += 1
    blocked_digests = page0_digests | {dig for dig, cnt in digest_pages.items() if cnt >= 2}

    page_imgs: list[Image.Image] = []
    if max_interior > 0:
        p0_crop = _extract_page0_blind_figure(
            p0, dpi=dpi, author_pats=author_pats, text_blocks=p0_blocks, visuals=p0_visuals
        )
        if p0_crop is not None:
            page_imgs.append(p0_crop)

    for page_idx in range(1, min(n_pages, 1 + max_interior)):
        if len(page_imgs) >= max_interior:
            break
        page = doc[page_idx]
        h_pt = float(page.rect.height) or 792.0
        blocks = page.get_text("blocks")

        # Check if a terminal section (Acknowledgments / References / Appendix) starts on this page
        term_y0_frac: float | None = None
        for b in blocks:
            if len(b) < 7 or b[6] != 0:
                continue
            btxt = str(b[4]).strip()
            if any(
                _is_terminal_heading(btxt, m) and not _is_wrapped_appendix_prose_match(btxt, m)
                for m in _TERMINAL_SECTION_RE.finditer(btxt)
            ):
                y0_f = float(b[1]) / h_pt
                if term_y0_frac is None or y0_f < term_y0_frac:
                    term_y0_frac = y0_f

        # If terminal section begins near top of page (y0 < 15%), stop before this page completely
        if term_y0_frac is not None and term_y0_frac < 0.15:
            break

        pix = page.get_pixmap(dpi=dpi)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        w, h = img.size
        draw = ImageDraw.Draw(img)

        # Mask sensitive text & interior badges before outer-margin masks
        redact_rects, badge_text_rects = _collect_sensitive_text_rects(
            page, page.rect, author_pats=author_pats
        )
        badge_visual_rects = _find_interior_badge_rects(page, badge_text_rects, blocked_digests)
        line_number_rects = list(_margin_number_lines(page).values())
        _mask_pdf_rects_on_image(draw, [*redact_rects, *badge_visual_rects, *line_number_rects], page.rect, (w, h))

        # Mask running headers/footers and side margins (line numbers / marginalia)
        draw.rectangle([0, 0, w, int(0.09 * h)], fill="white")
        draw.rectangle([0, int(0.91 * h), w, h], fill="white")
        draw.rectangle([0, 0, int(0.06 * w), h], fill="white")
        draw.rectangle([int(0.94 * w), 0, w, h], fill="white")

        # Mask any mid-page Acknowledgments / References / Appendix region and stop afterward
        if term_y0_frac is not None:
            cut_px = max(int(0.09 * h), int((term_y0_frac - 0.01) * h))
            draw.rectangle([0, cut_px, w, h], fill="white")
            page_imgs.append(img)
            break

        page_imgs.append(img)

    doc.close()
    if not page_imgs:
        return []

    montages: list[Path] = []
    for g in range(0, len(page_imgs), 4):
        chunk = page_imgs[g : g + 4]
        tw = max(im.width for im in chunk)
        th = max(im.height for im in chunk)
        scale = min(1.0, float(tile_max_width) / max(tw, 1))
        sw, sh = max(1, int(tw * scale)), max(1, int(th * scale))
        cols = 2 if len(chunk) > 1 else 1
        rows = 2 if len(chunk) > 2 else 1
        grid = Image.new("RGB", (sw * cols, sh * rows), "white")
        for idx, im in enumerate(chunk):
            r_im = _paste_tile_preserve_aspect(im, sw, sh)
            gx = (idx % cols) * sw
            gy = (idx // cols) * sh
            grid.paste(r_im, (gx, gy))
        out_p = out / f"page_m{len(montages) + 1}.jpg"
        grid.save(out_p, format="JPEG", quality=82)
        montages.append(out_p)
    return montages


def compute_equalized_cohort_budget(
    references: list[RawPaper],
    *,
    max_body_chars: int = 70000,
    max_montages: int = 3,
    length_headroom: float = 1.15,
    preserve_technical_appendix: bool = False,
    inline_appendix: bool = True,
) -> tuple[int, int]:
    """Compute uniform (body_chars, max_montages) caps matched to the reference venue's page format.

    Prevents a long draft (e.g., 13-page preprint) from getting 2x more text and 3x more page
    montages than short-format conference peers (e.g., 6-page DAC/ASP-DAC/DATE papers).
    """
    if not references:
        return max_body_chars, max_montages

    ref_chars: list[int] = []
    ref_body_raw: list[int] = []
    ref_pages: list[int] = []
    for r in references:
        bp = blind_paper(
            r,
            "Paper_00",
            max_body_chars=max_body_chars,
            include_title=False,
            strict=False,
            preserve_technical_appendix=preserve_technical_appendix,
            inline_appendix=inline_appendix,
        )
        ref_chars.append(bp.char_count)
        ref_body_raw.append(int((bp.visibility or {}).get("body_chars_raw", bp.char_count)))
        if r.source_path and Path(r.source_path).suffix.lower() == ".pdf" and Path(r.source_path).exists():
            try:
                with pymupdf.open(str(r.source_path)) as doc:
                    ref_pages.append(len(doc))
            except Exception:
                pass

    med_chars = sorted(ref_chars)[len(ref_chars) // 2]
    eff_total = int(round(med_chars * length_headroom))
    if preserve_technical_appendix and ref_body_raw:
        med_body = sorted(ref_body_raw)[len(ref_body_raw) // 2]
        eff_main = int(round(med_body * max(length_headroom, 1.25)))
        eff_chars = min(max_body_chars, max(12000, max(eff_main, eff_total)))
    else:
        eff_chars = min(max_body_chars, max(12000, eff_total))

    eff_montages = max_montages
    if ref_pages:
        med_pages = sorted(ref_pages)[len(ref_pages) // 2]
        if med_pages <= 7:
            eff_montages = min(max_montages, 1)
        elif med_pages <= 11:
            eff_montages = min(max_montages, 2)
    return eff_chars, eff_montages
