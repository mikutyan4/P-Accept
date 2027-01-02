"""Conservative ACL and ICML 2027 reference checks from visible PDF text and positions."""

import re
import unicodedata

_YEAR = r"(?:18|19|20)\d{2}[a-z]?"
_NAME = r"(?:[A-ZÀ-Þ][^\W\d_]*(?:[-'’][^\W\d_]+)*)"
_CITE = re.compile(
    rf"\b({_NAME})(?: et al\.| (?:&|and) {_NAME})?(?:,\s*|\s*\()({_YEAR}(?:,\s*{_YEAR})*)\b"
)
_AUTHOR = re.compile(r"^((?:[\w'’\-]{1,24} ){0,3}[^\W\d_][\w'’\-]{0,40}),\s*[A-ZÀ-Þ]\.")
_NUMBER = re.compile(r"^(?:\[\d+\]|\d{1,3}[.)]\s)")
_END = re.compile(r"^(?:appendi(?:x|ces)\b|supplement(?:ary material)?$|[A-Z]\.\s+[A-Z])", re.I)
_UNRESOLVED = re.compile(r"\[\s*\?+\s*\]|\(\s*\?+\s*\)|[;(]\s*\?+\s*[;)]|\\cite[pt]?\{[^}]+\}|(?<!\w)\?{2,}(?!\w)")


def _name_key(name: str) -> str:
    # Cope with extracted accent marks and name particles without exposing surnames.
    ascii_base = unicodedata.normalize("NFKD", name.split()[-1].casefold())
    return "".join(c for c in ascii_base if c.isalpha())


def _join(lines):
    return " ".join(re.sub(r"(?<=\w)-\n(?=\w)", "", "\n".join(lines)).split())


def _icml_entries(rows):
    """Group wrapped lines by author initials, independent of indentation errors."""
    entries = []
    offsets = []
    for x, line in rows:
        author = _AUTHOR.match(line)
        # A justified line can be split into several spans far from the column edge.
        if author and (x < 100 or 295 < x < 350):
            entries.append((author[1], [line]))
        elif entries:
            entries[-1][1].append(line)
            margin = 55.4 if x < 295 else 307.4
            if -4 < x - margin < 40:
                offsets.append(x - margin)
    return entries, offsets


def _acl_offset(x: float) -> float:
    # A4 with 25 mm margins, 77 mm columns and a 6 mm gutter, in PDF points.
    return x - (70.9 if x < 295 else 306.1)


def _acl_entries(rows):
    """ACL natbib prints given names first and the year after the author list."""
    entries, offsets = [], []
    for x, line in rows:
        # Each entry starts flush with its column. Names may wrap across lines.
        offset = _acl_offset(x)
        if abs(offset) < 4:
            entries.append((line, [line]))
        elif entries:
            entries[-1][1].append(line)
            if -4 < offset < 40:
                offsets.append(offset)
    return entries, offsets


def _entry_key(author, lines, venue):
    text = _join(lines)
    if venue == "ACL":
        # Take the year immediately after the names, not a date in the title.
        m = re.match(rf"(.+?)\.\s+({_YEAR})\b", text)
        if m:
            first = re.split(r", | and ", m[1], maxsplit=1)[0]
            if first.strip():
                return _name_key(first), m[2]
    else:
        text = re.split(r"\b(?:https?://|doi:|URL )", text, maxsplit=1)[0]
        years = re.findall(rf"\b{_YEAR}\b", text)
        if years:
            return _name_key(author), years[-1]
    return None


def check_references(rows: list[tuple[float, str]], heading, add, venue: str):
    """Return only counts and advice. Ambiguous matches should never block review."""
    start = next((i for i, (_, line) in enumerate(rows)
                  if (m := heading.fullmatch(line)) and m.lastgroup == "references"), len(rows))
    body = _join(line for _, line in rows[:start])
    refs = []
    for x, line in rows[start + 1:]:
        if _END.match(line) or heading.fullmatch(line):
            break
        refs.append((x, line))

    problems = []
    if _UNRESOLVED.search(body):
        problems.append("Resolve citation placeholders and rebuild the PDF.")
    # The final number of a wrapped page range can look like a list marker.
    numbered = sum(bool(_NUMBER.match(line)) for x, line in refs
                   if venue != "ACL" or abs(_acl_offset(x)) < 4 or line.startswith("["))
    if numbered >= 2 or (numbered and re.search(r"\[\d+\]", body)):
        problems.append(f"Replace numbered references with {venue} author–year citations.")
    if problems:
        add("reference_format", "risk", " ".join(problems))
        return
    if start == len(rows) or not refs:
        add("reference_format", "review", "No readable bibliography found. Check the References section.")
        return

    entries, offsets = _acl_entries(refs) if venue == "ACL" else _icml_entries(refs)
    issues = []
    if heading.fullmatch(rows[start][1])["num"]:
        issues.append("use an unnumbered heading")
    if numbered:
        issues.append("check reference numbering")
    if not entries:
        issues.append("check author names and publication years")
    indent = 11 if venue == "ACL" else 10
    if offsets and sum(abs(x - indent) > 2.5 for x in offsets) * 2 >= len(offsets):
        issues.append(f"use {indent} pt hanging indents")

    keys = [key for author, lines in entries if (key := _entry_key(author, lines, venue))]
    if len(keys) != len(entries):
        issues.append("check missing publication years")
    if len(set(keys)) != len(keys):
        issues.append("check ambiguous author–year pairs")
    order = [name for name, _ in keys] if venue == "ACL" else keys
    if order != sorted(order):
        issues.append("check alphabetical order" if venue == "ACL" else "check alphabetical order and dates")
    cited = {(_name_key(name), year) for name, years in _CITE.findall(body)
             for year in re.findall(_YEAR, years)}
    if not cited:
        issues.append("check author–year citations")
    else:
        missing = cited.difference(keys)
        if missing:
            issues.append(f"unmatched citations ({len(missing)})")
        unmatched = set(keys) - cited
        if unmatched:
            issues.append(f"unmatched references ({len(unmatched)})")
    for group in re.findall(r"\(([^()]{1,500})\)", body):
        if venue == "ICML" and ";" in group:
            years = [year for _, dates in _CITE.findall(group) for year in re.findall(_YEAR, dates)]
            if years != sorted(years):
                issues.append("order grouped citations by year")
                break
    if issues:
        advice = ". ".join(s[0].upper() + s[1:] for s in issues)
        add("reference_format", "review", f"Verify the bibliography. {advice}.")
    else:
        add("reference_format", "pass", f"Matched {len(entries)} references to author–year citations. No obvious format issues.")
