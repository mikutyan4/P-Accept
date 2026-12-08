"""Loaders for OpenReview HuggingFace JSONL, local proceedings PDFs, and public arXiv fetchers."""

from __future__ import annotations

import ast
import json
import random
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from p_accept.blind import RawPaper, blind_pdf_file


def normalize_iclr_decision(decision_str: str) -> tuple[int | None, str]:
    """Normalize diverse OpenReview ICLR decision strings into (y_accept, tier).

    Returns:
        (1, 'oral'|'spotlight'|'poster'|'accept'), (0, 'reject'), or (None, 'other')
    """
    s = (decision_str or "").strip().lower()
    if not s:
        return None, "unknown"
    if "withdraw" in s or "desk reject" in s:
        return None, "withdrawn"
    if "accept" in s:
        if "oral" in s or "top 5%" in s or "notable-top-5%" in s:
            return 1, "oral"
        if "spotlight" in s or "top 25%" in s or "notable-top-25%" in s:
            return 1, "spotlight"
        if "poster" in s:
            return 1, "poster"
        return 1, "accept"
    if "reject" in s:
        return 0, "reject"
    return None, "other"


def _extract_decision_and_ratings_from_related_notes(raw_notes: Any) -> tuple[str, list[float]]:
    """Safely parse `related_notes` from ICLR_merged_cleaned_huggingface.jsonl using ast.literal_eval."""
    decision = ""
    ratings: list[float] = []
    if not raw_notes:
        return decision, ratings

    obj = raw_notes
    if isinstance(raw_notes, str):
        try:
            obj = ast.literal_eval(raw_notes)
        except Exception:
            # Regex fallback if truncated/malformed literal
            m = re.search(r"'decision'\s*:\s*(?:\{'value'\s*:\s*)?'([^']+)'", raw_notes)
            if m:
                decision = m.group(1)
            for rm in re.finditer(r"'rating'\s*:\s*(?:\{'value'\s*:\s*)?['\"]?(\d+(?:\.\d+)?)", raw_notes):
                ratings.append(float(rm.group(1)))
            return decision, ratings

    def _unwrap(val: Any) -> Any:
        if isinstance(val, dict) and "value" in val:
            return val["value"]
        return val

    def _walk(node: Any) -> None:
        nonlocal decision
        if isinstance(node, dict):
            if "decision" in node and not decision:
                v = _unwrap(node["decision"])
                if isinstance(v, str) and v.strip():
                    decision = v.strip()
            if "rating" in node:
                v = _unwrap(node["rating"])
                if isinstance(v, (int, float)):
                    ratings.append(float(v))
                elif isinstance(v, str):
                    m = re.match(r"\s*(\d+(?:\.\d+)?)", v)
                    if m:
                        ratings.append(float(m.group(1)))
            for child in node.values():
                if isinstance(child, (dict, list, tuple)):
                    _walk(child)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)

    _walk(obj)
    return decision, ratings


def load_iclr_2026_records(
    jsonl_path: str | Path,
    *,
    min_text_chars: int = 3000,
    max_records: int | None = None,
) -> list[dict[str, Any]]:
    """Load parsed records from HuggingFace WENJINLIU/Paper-Review-Dataset `ICLR_2026.jsonl`."""
    records: list[dict[str, Any]] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = row.get("context") or row.get("content") or ""
            if len(text) < min_text_chars:
                continue
            y, tier = normalize_iclr_decision(str(row.get("decision", "")))
            if y is None:
                continue

            avg_rating = None
            if row.get("avg_rating") not in (None, "", "None"):
                try:
                    avg_rating = float(row["avg_rating"])
                except (TypeError, ValueError):
                    avg_rating = None

            authors_raw = row.get("authors") or []
            if isinstance(authors_raw, str):
                authors = [a.strip() for a in authors_raw.split(",") if a.strip()]
            elif isinstance(authors_raw, list):
                authors = [str(a).strip() for a in authors_raw if str(a).strip()]
            else:
                authors = []

            records.append(
                {
                    "paper_id": f"ICLR2026_{row.get('id', len(records))}",
                    "openreview_id": str(row.get("id", "")),
                    "title": str(row.get("title", "")),
                    "authors": authors,
                    "abstract": str(row.get("abstract", "")),
                    "raw_text": text,
                    "venue": "ICLR",
                    "year": 2026,
                    "y_accept": y,
                    "tier": tier,
                    "decision": str(row.get("decision", "")),
                    "avg_rating": avg_rating,
                    "review_ratings": str(row.get("review_ratings", "")),
                }
            )
            if max_records is not None and len(records) >= max_records:
                break
    return records


def load_iclr_merged_records(
    jsonl_path: str | Path,
    *,
    years: set[int] | None = None,
    min_text_chars: int = 3000,
    max_records: int | None = None,
) -> list[dict[str, Any]]:
    """Load parsed records from `ICLR_merged_cleaned_huggingface.jsonl` (ICLR 2023-2025)."""
    records: list[dict[str, Any]] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            try:
                yr = int(str(row.get("year", "")).strip())
            except ValueError:
                continue
            if years is not None and yr not in years:
                continue
            text = row.get("content") or row.get("context") or ""
            if len(text) < min_text_chars:
                continue

            decision_str = str(row.get("decision") or "")
            ratings: list[float] = []
            if not decision_str or row.get("avg_rating") is None:
                d_parsed, r_parsed = _extract_decision_and_ratings_from_related_notes(
                    row.get("related_notes")
                )
                if not decision_str:
                    decision_str = d_parsed
                ratings = r_parsed

            y, tier = normalize_iclr_decision(decision_str)
            if y is None:
                continue

            avg_rating = float(np.mean(ratings)) if ratings else None
            authors_raw = row.get("authors") or []
            if isinstance(authors_raw, str):
                authors = [a.strip() for a in authors_raw.split(",") if a.strip()]
            elif isinstance(authors_raw, list):
                authors = [str(a).strip() for a in authors_raw if str(a).strip()]
            else:
                authors = []

            records.append(
                {
                    "paper_id": f"ICLR{yr}_{row.get('id', len(records))}",
                    "openreview_id": str(row.get("id", "")),
                    "title": str(row.get("title", "")),
                    "authors": authors,
                    "abstract": str(row.get("abstract", "")),
                    "raw_text": text,
                    "venue": "ICLR",
                    "year": yr,
                    "y_accept": y,
                    "tier": tier,
                    "decision": decision_str,
                    "avg_rating": avg_rating,
                }
            )
            if max_records is not None and len(records) >= max_records:
                break
    return records


def record_to_raw_paper(rec: dict[str, Any]) -> RawPaper:
    return RawPaper(
        paper_id=rec["paper_id"],
        title=rec.get("title", ""),
        raw_text=rec["raw_text"],
        authors=rec.get("authors", []),
        abstract=rec.get("abstract", ""),
        venue=rec.get("venue", ""),
        year=rec.get("year"),
        label=rec.get("tier", ""),
        metadata={
            k: v
            for k, v in rec.items()
            if k not in ("raw_text", "abstract", "authors")
        },
    )


def load_arch_venue_papers(
    venue_key: str,
    manifest_path: str | Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load (award_papers, regular_papers) metadata for an architecture venue-year (e.g., 'ISCA_2025')."""
    import os

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    env_root = os.environ.get(manifest.get("library_root_env", "P_ACCEPT_ARCH_LIB"), "")
    raw_root = env_root or manifest.get("library_root", "")
    if not raw_root:
        raise FileNotFoundError(
            "Set environment variable P_ACCEPT_ARCH_LIB to your local architecture proceedings PDF root."
        )
    lib_root = Path(raw_root)
    v_info = manifest["venues"][venue_key]
    idx_path = (
        lib_root / v_info["index_rel_path"]
        if "index_rel_path" in v_info
        else Path(v_info["index_file"])
    )
    index_data = json.loads(idx_path.read_text(encoding="utf-8"))

    award_ids = {p["id"]: p for p in v_info["award_papers"]}
    awards: list[dict[str, Any]] = []
    regulars: list[dict[str, Any]] = []

    for entry in index_data.get("papers", []):
        pid = entry["id"]
        rel_path = entry["path"]
        abs_path = lib_root / rel_path
        if not abs_path.exists():
            continue
        item = {
            "paper_id": pid,
            "title": entry.get("title", ""),
            "abs_path": str(abs_path),
            "venue": v_info["conference"],
            "year": int(v_info["year"]),
            "is_award": pid in award_ids,
            "award_type": award_ids[pid]["award"] if pid in award_ids else "regular",
        }
        if pid in award_ids:
            awards.append(item)
        else:
            regulars.append(item)
    return awards, regulars


def load_local_pdf_dir(pdf_dir: str | Path, *, venue: str = "", year: int | None = None, limit: int = 20) -> list[RawPaper]:
    """Load up to `limit` PDFs from a local directory as RawPaper objects."""
    d = Path(pdf_dir)
    pdfs = sorted(d.glob("*.pdf"))[:limit]
    return [
        blind_pdf_file(p, paper_id=p.stem, venue=venue, year=year, label="reference")
        for p in pdfs
    ]


def fetch_arxiv_references(
    venue: str,
    year: int,
    out_dir: str | Path,
    *,
    count: int = 10,
    topic: str = "",
) -> list[Path]:
    """Download up to `count` arXiv PDFs matching a venue+year comment/title query."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    query_parts = [f'all:"{venue} {year}"']
    if topic:
        query_parts.append(f'all:"{topic}"')
    q = urllib.parse.quote(" AND ".join(query_parts))
    url = f"https://export.arxiv.org/api/query?search_query={q}&start=0&max_results={count * 2}&sortBy=relevance"
    req = urllib.request.Request(url, headers={"User-Agent": "P-Accept/0.1 (research tool)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        xml_data = resp.read()

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(xml_data)
    saved: list[Path] = []
    for entry in root.findall("atom:entry", ns):
        if len(saved) >= count:
            break
        id_url = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
        arxiv_id = id_url.rsplit("/", 1)[-1]
        if not arxiv_id:
            continue
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        dest = out / f"{venue}_{year}_{arxiv_id.replace('/', '_')}.pdf"
        if not dest.exists():
            try:
                preq = urllib.request.Request(pdf_url, headers={"User-Agent": "P-Accept/0.1"})
                with urllib.request.urlopen(preq, timeout=45) as pr:
                    dest.write_bytes(pr.read())
            except Exception:
                continue
        saved.append(dest)
    return saved


def select_reference_pool(
    candidate_text: str,
    pool_records: list[dict[str, Any]],
    *,
    k: int = 10,
    strategy: str = "random",  # "random" or "topic_matched"
    seed: int = 42,
    exclude_id: str | None = None,
) -> list[dict[str, Any]]:
    """Select K reference papers from a pool of accepted papers (random or TF-IDF topic-matched)."""
    eligible = [r for r in pool_records if r.get("paper_id") != exclude_id]
    if len(eligible) <= k:
        return list(eligible)

    if strategy == "random":
        rng = random.Random(seed)
        return rng.sample(eligible, k)

    if strategy == "topic_matched":
        docs = [candidate_text] + [
            (r.get("abstract") or r.get("raw_text", "")[:2500]) for r in eligible
        ]
        vec = TfidfVectorizer(max_features=5000, stop_words="english")
        mat = vec.fit_transform(docs)
        sims = (mat[0] @ mat[1:].T).toarray().ravel()
        top_idx = np.argsort(-sims)[:k]
        return [eligible[int(i)] for i in top_idx]

    raise ValueError(f"Unknown selection strategy: {strategy!r}")
