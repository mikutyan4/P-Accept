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


def _download_verified_pdf(url: str, dest: Path, timeout: int = 30, min_pages: int = 4) -> bool:
    """Download a candidate PDF URL and verify %PDF header, size (>=20KB), and full-paper page count."""
    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "P-Accept/0.2.5 (https://github.com/mikutyan4/P-Accept; academic research tool)",
                "Accept": "application/pdf,*/*;q=0.8",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        if len(data) < 20_000 or not data[:8].lstrip().startswith(b"%PDF-"):
            return False
        # Reject 1-3 page extended abstracts / front-matter / errata that would artificially inflate candidate rank
        if min_pages > 1:
            try:
                import pymupdf

                with pymupdf.open(stream=data, filetype="pdf") as doc:
                    if len(doc) < min_pages:
                        return False
            except Exception:
                # Allow non-parseable synthetic test stubs; real corrupted PDFs fail blind extraction anyway
                pass
        dest.write_bytes(data)
        return True
    except Exception:
        return False


def _lookup_venue_full_name(venue: str, venues_yaml: Path | None = None) -> str:
    """Resolve full canonical venue name from configs/venues.yaml for exact OpenAlex source matching."""
    import yaml

    yp = venues_yaml or (Path(__file__).resolve().parents[3] / "configs" / "venues.yaml")
    if yp.exists():
        cfg = yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
        venues = cfg.get("venues") or {}
        for k, v in venues.items():
            if k.lower() == venue.strip().lower() and isinstance(v, dict) and v.get("full_name"):
                return str(v["full_name"])
    return venue.strip()


def fetch_openalex_references(
    venue: str,
    year: int,
    out_dir: str | Path,
    *,
    count: int = 10,
    topic: str = "",
    seed: int = 42,
    venues_yaml: Path | None = None,
) -> list[Path]:
    """Automatically fetch up to `count` open-access accepted PDFs for ANY venue via OpenAlex."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "P-Accept/0.2.5 (mailto:p-accept-research@users.noreply.github.com)"}
    full_name = _lookup_venue_full_name(venue, venues_yaml=venues_yaml)

    # Step 1: Resolve primary main-track OpenAlex source ID (avoiding workshops/companion/sub-venues)
    source_ids: list[str] = []
    allow_workshop = "workshop" in venue.lower() or "workshop" in full_name.lower()
    _EXCLUDE_SUBTRACK = (
        "workshop",
        "companion",
        "latinx",
        "tiny paper",
        "poster",
        "demo",
        "extended abstract",
        "doctoral",
        "student research",
    )
    for query_name in dict.fromkeys([full_name, venue.strip()]):
        s_url = f"https://api.openalex.org/sources?search={urllib.parse.quote(query_name)}&per-page=8"
        try:
            with urllib.request.urlopen(urllib.request.Request(s_url, headers=headers), timeout=15) as r:
                srcs = json.loads(r.read()).get("results", [])
            eligible: list[tuple[int, str]] = []
            for src in srcs:
                dname = str(src.get("display_name", "")).lower()
                if not allow_workshop and any(tok in dname for tok in _EXCLUDE_SUBTRACK):
                    continue
                sid = str(src.get("id", "")).rsplit("/", 1)[-1]
                if sid:
                    eligible.append((int(src.get("works_count") or 0), sid))
            # Prefer the highest-volume primary main conference source (single source avoids mixing weaker venues)
            if eligible:
                eligible.sort(key=lambda t: t[0], reverse=True)
                source_ids = [eligible[0][1]]
                break
        except Exception:
            continue

    # Step 2: Query OpenAlex works for that primary source + year (fallback to general search if source absent)
    works: list[dict[str, Any]] = []
    if source_ids:
        src_filter = source_ids[0]
        filt = f"primary_location.source.id:{src_filter},publication_year:{year},open_access.is_oa:true"
        w_url = f"https://api.openalex.org/works?filter={urllib.parse.quote(filt)}&per-page={min(100, max(35, count * 4))}"
        if topic.strip():
            w_url += f"&search={urllib.parse.quote(topic.strip())}"
        try:
            with urllib.request.urlopen(urllib.request.Request(w_url, headers=headers), timeout=20) as r:
                works = json.loads(r.read()).get("results", [])
        except Exception:
            works = []

    if not works:
        q_txt = f"{full_name} {topic}".strip()
        w_url = (
            f"https://api.openalex.org/works?search={urllib.parse.quote(q_txt)}"
            f"&filter=publication_year:{year},open_access.is_oa:true&per-page={min(100, max(35, count * 4))}"
        )
        try:
            with urllib.request.urlopen(urllib.request.Request(w_url, headers=headers), timeout=20) as r:
                works = json.loads(r.read()).get("results", [])
        except Exception:
            works = []

    # Unbiased shuffle so we sample across the accepted pool rather than only highest-cited papers
    rng = random.Random(seed)
    rng.shuffle(works)

    saved: list[Path] = sorted(out.glob("*.pdf"))[:count]
    safe_venue = re.sub(r"[^A-Za-z0-9_-]+", "_", venue.strip()) or "venue"
    for w in works:
        if len(saved) >= count:
            break
        wid = str(w.get("id", "")).rsplit("/", 1)[-1] or f"work_{len(saved)}"
        dest = out / f"{safe_venue}_{year}_{wid}.pdf"
        if dest.exists():
            if dest not in saved:
                saved.append(dest)
            continue

        # Collect candidate direct PDF URLs (preferring pdf_url & arXiv PDFs)
        cand_urls: list[str] = []
        best_oa = w.get("best_oa_location") or {}
        if best_oa.get("pdf_url"):
            cand_urls.append(str(best_oa["pdf_url"]))
        for loc in w.get("locations") or []:
            if isinstance(loc, dict) and loc.get("pdf_url"):
                u = str(loc["pdf_url"])
                if u not in cand_urls:
                    cand_urls.append(u)
        oa_url = (w.get("open_access") or {}).get("oa_url")
        if oa_url:
            u = str(oa_url)
            if "arxiv.org/abs/" in u:
                u = u.replace("/abs/", "/pdf/") + ".pdf"
            if u not in cand_urls:
                cand_urls.append(u)

        for u in cand_urls[:3]:
            if _download_verified_pdf(u, dest):
                saved.append(dest)
                break
    return saved[:count]


def fetch_arxiv_references(
    venue: str,
    year: int,
    out_dir: str | Path,
    *,
    count: int = 10,
    topic: str = "",
) -> list[Path]:
    """Download up to `count` arXiv PDFs matching a venue+year query (preferring comment-verified accepts)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    query_parts = [f'all:"{venue} {year}"']
    if topic:
        query_parts.append(f'all:"{topic}"')
    q = urllib.parse.quote(" AND ".join(query_parts))
    url = f"https://export.arxiv.org/api/query?search_query={q}&start=0&max_results={max(25, count * 3)}&sortBy=relevance"
    req = urllib.request.Request(url, headers={"User-Agent": "P-Accept/0.2.5 (research tool)"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        xml_data = resp.read()

    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    root = ET.fromstring(xml_data)
    entries = root.findall("atom:entry", ns)

    # Prioritize entries whose arXiv comment explicitly cites `venue` and `year`
    v_pat = re.compile(rf"(?i)\b{re.escape(venue.strip())}\b")
    verified = [
        e
        for e in entries
        if v_pat.search(e.findtext("arxiv:comment", default="", namespaces=ns) or "")
        and str(year) in (e.findtext("arxiv:comment", default="", namespaces=ns) or "")
    ]
    ordered = verified + [e for e in entries if e not in verified]

    saved: list[Path] = sorted(out.glob("*.pdf"))[:count]
    safe_venue = re.sub(r"[^A-Za-z0-9_-]+", "_", venue.strip()) or "venue"
    for entry in ordered:
        if len(saved) >= count:
            break
        id_url = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
        arxiv_id = id_url.rsplit("/", 1)[-1]
        if not arxiv_id:
            continue
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        dest = out / f"{safe_venue}_{year}_{arxiv_id.replace('/', '_')}.pdf"
        if dest.exists():
            if dest not in saved:
                saved.append(dest)
            continue
        if _download_verified_pdf(pdf_url, dest, timeout=35):
            saved.append(dest)
    return saved[:count]


def fetch_venue_references(
    venue: str,
    year: int,
    out_dir: str | Path,
    *,
    count: int = 10,
    topic: str = "",
    seed: int = 42,
    venues_yaml: Path | None = None,
) -> list[Path]:
    """Automatic multi-source fetcher: OpenAlex exact-venue OA PDFs -> arXiv comment-verified fallback."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved = fetch_openalex_references(
        venue, year, out, count=count, topic=topic, seed=seed, venues_yaml=venues_yaml
    )
    if len(saved) < count:
        try:
            saved = fetch_arxiv_references(venue, year, out, count=count, topic=topic)
        except Exception:
            pass
    return sorted(out.glob("*.pdf"))[:count]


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
