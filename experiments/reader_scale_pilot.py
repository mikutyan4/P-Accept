"""Offline diagnostic pilot for English conference PDFs. No P-Accept scores or model calls."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import unicodedata
from pathlib import Path

import pymupdf

ABSTRACT = re.compile(r"(?im)^[ \t]*abstract[ \t]*$")
INTRO = re.compile(r"(?im)^[ \t]*(?:1|I)\.?\s+introduction[ \t]*$")
WORD = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")
NUMBER = re.compile(r"[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?")
MATH = re.compile(r"[=≤≥≡∂±→×]")
RELATIONS = re.compile(r"[=≤≥≡∂]")
CITATION = re.compile(r"\([^()]*\b(?:19|20)\d\d[a-z]?\b[^()]*\)|\[[^\[\]]*\d[^\[\]]*\]")


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def clean(text: str) -> str:
    # Keep explicit lexical hyphens. Rejoin a broken word with its next line.
    text = re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])", "-", text)
    text = re.sub(r"(?i)project page:\s*https?://\S+", "", text)
    text = re.sub(r"https?://\S+", "", text)
    return normalize(text)


def sections(page: str) -> tuple[str, str]:
    abstract, intro = list(ABSTRACT.finditer(page)), list(INTRO.finditer(page))
    if len(abstract) != 1 or len(intro) != 1 or abstract[0].end() >= intro[0].start():
        raise ValueError("Expected one Abstract followed by 1 Introduction on page one")
    a = clean(page[abstract[0].end():intro[0].start()])
    lead = page[intro[0].end():]
    lead = re.split(r"(?im)^\s*(?:arXiv:|\d+\s*$|(?:figure|table)\s+\d+[:.])", lead)[0]
    return a, clean(lead)


def sentences(text: str) -> list[str]:
    # Exclude common citation strings and protect abbreviations in running prose.
    text = CITATION.sub(" ", text)
    text = re.sub(r"(?i)\b(?:e\.g|i\.e|et al|vs|fig|eq|sec|dr)\.", lambda m: m[0][:-1], text)
    return [normalize(s) for s in re.split(r"(?<=[.!?])\s+", text) if WORD.search(s)]


def measure(text: str) -> dict:
    parts = sentences(text)
    sizes = [len(WORD.findall(s)) for s in parts]
    if not sizes or sum(sizes) < 20:
        raise ValueError("Too little extractable prose")
    total = sum(sizes)
    multi = [sum(len(w) > 1 for w in WORD.findall(s)) for s in parts]
    numeric = len(NUMBER.findall(CITATION.sub(" ", text)))
    return {
        "words": total, "sentences": len(sizes), "sentence_lengths": sizes,
        "mean_sentence": round(statistics.mean(sizes), 2), "longest_sentence": max(sizes),
        "mean_without_single_letters": round(statistics.mean(multi), 2),
        "longest_without_single_letters": max(multi), "numbers": numeric, "numbers_per_100_words": round(100 * numeric / total, 2),
        "selected_symbols": len(MATH.findall(text)),
        "relation_or_derivative_symbols": len(RELATIONS.findall(text)),
        "percent_signs": text.count("%"),
        "longest_excerpt": parts[sizes.index(max(sizes))],
    }


def equation_markers(doc: pymupdf.Document) -> dict:
    """Consecutive (1), (2), ... markers aligned at a common right edge on the first ten pages."""
    hits = []
    for page in doc[:10]:
        for _, _, right, _, word, *_ in page.get_text("words"):
            if right >= 0.77 * page.rect.width and re.fullmatch(r"\([1-9][0-9]?\)", word):
                hits.append((page.number + 1, right, int(word[1:-1])))
    best = []
    for i, (_, edge, label) in enumerate(hits):
        if label != 1:
            continue
        pages = []
        for page_num, x, n in hits[i:]:
            if abs(x - edge) <= 2 and n == len(pages) + 1:
                pages.append(page_num)
        if len(pages) > len(best):
            best = pages
    return {"numbered_markers": len(best), "marker_pages": best,
            "peak_per_page": max((best.count(p) for p in set(best)), default=0)}


def verify_inventory(doc: pymupdf.Document, row: dict) -> dict:
    """Check the literal PDF evidence for a human-coded observation, not its interpretation."""
    if not row.get("evidence") or not row.get("scope"):
        raise ValueError("An inventory entry needs a scope and evidence")
    for item in row["evidence"]:
        page, quote = item["page"], normalize(item["text"])
        if not quote or not 1 <= page <= len(doc) or quote not in normalize(doc[page - 1].get_text()):
            raise ValueError(f"Unmatched evidence on page {page}: {quote!r}")
    return row


def inspect_pdf(path: Path, inventory: dict | None) -> dict:
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    row = {"sha256": sha}
    with pymupdf.open(path) as doc:
        row["first_ten_pages"] = equation_markers(doc)
        if inventory is not None:
            row["inventory"] = verify_inventory(doc, inventory[sha]) if sha in inventory else None
        try:
            abstract, intro = sections(doc[0].get_text())
            row["abstract"] = measure(abstract)
            first = sentences(intro)[:3]
            if len(first) != 3 or not first[-1].endswith((".", "?", "!")):
                raise ValueError("Need three complete opening sentences on page one")
            row["intro_opening"] = measure(" ".join(first))
        except ValueError as exc:
            row["extraction_warning"] = str(exc)
    return row


def compare(candidate: dict, peers: list[dict]) -> dict:
    if len({r["sha256"] for r in [candidate, *peers]}) != len(peers) + 1:
        raise ValueError("Duplicate PDF in cohort")
    result = {}
    for section in ("abstract", "intro_opening", "first_ten_pages"):
        if section not in candidate:
            continue
        result[section] = {}
        for metric, value in candidate[section].items():
            if not isinstance(value, (int, float)):
                continue
            values = [row[section][metric] for row in peers if section in row]
            if values:
                result[section][metric] = {
                    "candidate": value, "peer_n": len(values), "peer_median": statistics.median(values),
                    "peer_max": max(values), "peers_below": sum(v < value for v in values),
                    "peers_equal": values.count(value),
                }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--refs-dir", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, help="Optional private, PDF-hash-keyed JSON evidence")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text(encoding="utf-8")) if args.inventory else None
    peers = sorted(args.refs_dir.glob("*.pdf"))
    if not peers:
        parser.error("No peer PDFs")
    if args.out.suffix.lower() != ".json" or args.out.exists():
        parser.error("Choose a new JSON file for the private results")
    rows = [inspect_pdf(p, inventory) for p in [args.candidate, *peers]]
    result = {"version": 1, "pymupdf": pymupdf.VersionBind, "candidate": rows[0], "peers": rows[1:],
              "comparison": compare(rows[0], rows[1:])}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, ensure_ascii=False)
        out.write("\n")


if __name__ == "__main__":
    main()
