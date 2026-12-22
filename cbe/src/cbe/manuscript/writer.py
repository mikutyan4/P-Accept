"""Controlled academic prose writer grounded in sealed artifacts and verified citations."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cbe.contracts import (
    _BANNED_WRITER_TOKENS_RE,
    ContractError,
    IsolationViolationError,
    RenderTicket,
    WriterTicket,
)
from cbe.manuscript.skill_loader import load_optional_skill_excerpt

_REQUIRED_SECTION_FIELDS: tuple[str, ...] = (
    "title",
    "abstract",
    "introduction",
    "related_work",
    "method",
    "experiments",
    "limitations",
    "conclusion",
)
_OPTIONAL_SECTION_FIELDS: tuple[str, ...] = ("reproducibility_note",)
_NO_EMDASH_FIELDS: frozenset[str] = frozenset({"title", "abstract", "introduction"})
_MAX_ABSTRACT_WORDS = 250
_MAX_SECTION_WORDS = 700
_MAX_TOTAL_WORDS = 3500
_CITE_KEY_RE = re.compile(r"\\(?:no)?cite[a-zA-Z*]*\s*(?:\[[^\]]*\]\s*){0,2}\{([^}]+)\}")
_DANGEROUS_MACRO_RE = re.compile(
    r"\\(?:input|endinput|include|write|openout|closeout|newwrite|openin|closein|read|newread|"
    r"immediate|def|gdef|edef|xdef|let|futurelet|newcommand|renewcommand|providecommand|"
    r"catcode|csname|endcsname|expandafter|scantokens|detokenize|makeatletter|"
    r"includegraphics|bibliography|bibliographystyle|usepackage|documentclass|stop|bye|dump)(?![a-zA-Z@])"
    r"|\\(?:begin|end)\s*\{\s*document\s*\}"
)
_PROTECTED_SPAN_RE = re.compile(
    r"(\\(?:no)?cite[a-zA-Z*]*\s*(?:\[[^\]]*\]\s*){0,2}\{[^}]*\}|\\(?:eq)?ref\{[^}]*\}|\$\$[^$]+\$\$|\\\[[\s\S]+?\\\]|\$[^$\n]+\$)"
)
_UNICODE_MATH_MAP: tuple[tuple[str, str], ...] = (
    ("≥", r"\geq"),
    ("≤", r"\leq"),
    ("±", r"\pm"),
    ("×", r"\times"),
    ("→", r"\to"),
    ("←", r"\leftarrow"),
    ("≈", r"\approx"),
    ("≠", r"\neq"),
    ("α", r"\alpha"),
    ("β", r"\beta"),
    ("γ", r"\gamma"),
    ("δ", r"\delta"),
    ("σ", r"\sigma"),
    ("μ", r"\mu"),
    ("λ", r"\lambda"),
)
_UNESCAPED_SPECIAL_RE = re.compile(r"(?<!\\)((?:\\\\)*)([%#&_])")
_UNESCAPED_DOLLAR_RE = re.compile(r"(?<!\\)((?:\\\\)*)\$")

_DISTILLED_WRITING_GUIDANCE = (
    "Style principles: sharp motivation -> concrete gap -> key insight -> peer contrast -> claim-evidenced narrative. "
    "Use the Press-Release Principle: lead with verified strengths and clear causal claims; avoid self-undermining qualifiers "
    "and lab-log narration in the abstract, introduction, and conclusion. Scope caveats strictly inside the limitations section. "
    "Never use em-dashes or triple hyphens in title, abstract, or introduction. Never invent numbers or citations."
)


@dataclass(frozen=True)
class DraftedManuscriptSections:
    """Validated multi-section manuscript prose ready for deterministic LaTeX assembly."""

    title: str
    abstract: str
    introduction: str
    related_work: str
    method: str
    experiments: str
    limitations: str
    conclusion: str
    reproducibility_note: str = ""


@dataclass(frozen=True)
class WriterRequest:
    """Firewalled sealed inputs for controlled S14 academic prose drafting."""

    cluster_id: str
    sealed_evidence: Mapping[str, Any]
    verified_bib_keys: frozenset[str]
    writer_tickets: Sequence[WriterTicket] = ()
    render_tickets: Sequence[RenderTicket] = ()
    sealed_run: bool = False
    skill_roots: Sequence[Path] | None = None


def _count_words(text: str) -> int:
    return len(text.split())


def _extract_cite_keys(text: str) -> list[str]:
    keys: list[str] = []
    for raw_group in _CITE_KEY_RE.findall(text):
        for piece in raw_group.split(","):
            key = piece.strip()
            if key and key not in keys:
                keys.append(key)
    return keys


def _replace_unicode_math(segment: str, *, wrap_math: bool) -> str:
    updated = segment
    for symbol, macro in _UNICODE_MATH_MAP:
        if symbol not in updated:
            continue
        replacement = f"${macro}$" if wrap_math else macro
        updated = updated.replace(symbol, replacement)
    return updated


def _is_math_span(chunk: str) -> bool:
    return (
        (chunk.startswith("$$") and chunk.endswith("$$"))
        or (chunk.startswith(r"\[") and chunk.endswith(r"\]"))
        or (chunk.startswith("$") and chunk.endswith("$"))
    )


def sanitize_section_latex(raw_text: str) -> str:
    """Convert Unicode math symbols to LaTeX and escape bare specials/dollars outside safe spans."""
    parts = _PROTECTED_SPAN_RE.split(raw_text)
    sanitized: list[str] = []
    for idx, chunk in enumerate(parts):
        if idx % 2 == 1:
            sanitized.append(_replace_unicode_math(chunk, wrap_math=False) if _is_math_span(chunk) else chunk)
        else:
            escaped = _UNESCAPED_SPECIAL_RE.sub(r"\1\\\2", chunk)
            escaped = _UNESCAPED_DOLLAR_RE.sub(r"\1\\$", escaped)
            sanitized.append(_replace_unicode_math(escaped, wrap_math=True))
    return "".join(sanitized).strip()


def _check_field_safety(field_name: str, text: str, verified_bib_keys: frozenset[str]) -> None:
    if _BANNED_WRITER_TOKENS_RE.search(text):
        raise IsolationViolationError(f"Writer firewall blocked banned token in section {field_name!r}.")
    if field_name in _NO_EMDASH_FIELDS and ("—" in text or "---" in text):
        raise ContractError(f"Em-dash forbidden in section {field_name!r}.")
    dangerous = _DANGEROUS_MACRO_RE.search(text)
    if dangerous is not None:
        raise ContractError(f"Forbidden LaTeX macro {dangerous.group(0)!r} in section {field_name!r}.")
    unknown_keys = [key for key in _extract_cite_keys(text) if key not in verified_bib_keys]
    if unknown_keys:
        raise ContractError(f"Unverified citation key(s) in section {field_name!r}: {unknown_keys}.")


def _check_word_caps(sections: Mapping[str, str]) -> None:
    if _count_words(sections["abstract"]) > _MAX_ABSTRACT_WORDS:
        raise ContractError(f"Section 'abstract' exceeds {_MAX_ABSTRACT_WORDS} words.")
    total_words = 0
    for name, text in sections.items():
        words = _count_words(text)
        total_words += words
        if name != "abstract" and name != "title" and words > _MAX_SECTION_WORDS:
            raise ContractError(f"Section {name!r} exceeds {_MAX_SECTION_WORDS} words.")
    if total_words > _MAX_TOTAL_WORDS:
        raise ContractError(f"Drafted manuscript exceeds {_MAX_TOTAL_WORDS} total words.")


def validate_draft_sections(
    raw_doc: Mapping[str, Any],
    verified_bib_keys: frozenset[str],
) -> DraftedManuscriptSections:
    """Validate section schema, firewall tokens, citations, macros, em-dashes, and word caps."""
    if not isinstance(raw_doc, Mapping):
        raise ContractError("Drafted manuscript payload must be a JSON object.")
    collected: dict[str, str] = {}
    for field_name in _REQUIRED_SECTION_FIELDS:
        raw_val = raw_doc.get(field_name)
        if not isinstance(raw_val, str) or not raw_val.strip():
            raise ContractError(f"Drafted manuscript requires non-empty string section {field_name!r}.")
        cleaned = raw_val.strip()
        _check_field_safety(field_name, cleaned, verified_bib_keys)
        collected[field_name] = cleaned
    for field_name in _OPTIONAL_SECTION_FIELDS:
        raw_val = raw_doc.get(field_name, "")
        if raw_val is None:
            raw_val = ""
        if not isinstance(raw_val, str):
            raise ContractError(f"Optional section {field_name!r} must be a string.")
        cleaned = raw_val.strip()
        if cleaned:
            _check_field_safety(field_name, cleaned, verified_bib_keys)
        collected[field_name] = cleaned
    _check_word_caps(collected)
    return DraftedManuscriptSections(**collected)


def _format_ticket_context(
    writer_tickets: Sequence[WriterTicket],
    render_tickets: Sequence[RenderTicket],
) -> list[dict[str, str]]:
    serialized: list[dict[str, str]] = []
    for ticket in writer_tickets:
        serialized.append(
            {
                "kind": ticket.ticket_type.value,
                "claim_id": ticket.claim_id,
                "span": ticket.span,
                "closure_criterion": ticket.closure_criterion,
            }
        )
    for ticket in render_tickets:
        serialized.append(
            {
                "kind": "render",
                "claim_id": ticket.claim_id,
                "ref": ticket.figure_or_section_ref,
                "closure_criterion": ticket.closure_criterion,
            }
        )
    return serialized


def build_writer_prompts(req: WriterRequest) -> tuple[str, str]:
    """Construct firewalled system and user prompts for S14 academic prose generation."""
    guidance_blocks = [_DISTILLED_WRITING_GUIDANCE]
    for skill_name in ("bestpaper-writing", "anti-defensive-writing"):
        loaded = load_optional_skill_excerpt(
            skill_name,
            skill_roots=req.skill_roots,
            sealed_run=req.sealed_run,
            max_chars=1200,
        )
        if loaded is not None:
            guidance_blocks.append(f"Reference guidance ({loaded.skill_name}, sha256={loaded.sha256[:12]}):\n{loaded.excerpt}")
    system_prompt = (
        "Draft publication-ready academic manuscript sections for S14 from sealed evidence only. "
        "Return a JSON object with required non-empty string keys: "
        + ", ".join(_REQUIRED_SECTION_FIELDS)
        + ", and optional string key 'reproducibility_note'. "
        "Only cite keys present in 'verified_bib_keys' using \\cite{key}. "
        "Never include scores, review commentary, dangerous LaTeX macros, or unverified numbers.\n\n"
        + "\n\n".join(guidance_blocks)
    )
    payload = {
        "cluster_id": req.cluster_id,
        "verified_bib_keys": sorted(req.verified_bib_keys),
        "sealed_evidence": dict(req.sealed_evidence),
        "revision_tickets": _format_ticket_context(req.writer_tickets, req.render_tickets),
    }
    user_prompt = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    return system_prompt, user_prompt


def draft_manuscript_sections(
    req: WriterRequest,
    call_json_fn: Callable[[str, str, Callable[[Mapping[str, Any]], None]], tuple[Mapping[str, Any], Any]],
) -> tuple[DraftedManuscriptSections, Any]:
    """Invoke controlled writer JSON backend, validate output, and return sections with usage."""
    system_prompt, user_prompt = build_writer_prompts(req)
    bib_keys = req.verified_bib_keys

    def _validate(doc: Mapping[str, Any]) -> None:
        validate_draft_sections(doc, bib_keys)

    raw_doc, usage = call_json_fn(system_prompt, user_prompt, _validate)
    return validate_draft_sections(raw_doc, bib_keys), usage
