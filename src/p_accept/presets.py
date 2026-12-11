"""Local accepted-paper catalogs and open-access PDF retrieval."""

from __future__ import annotations

import gzip
import hashlib
import http.client
import json
import os
import re
import tempfile
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pymupdf
from sklearn.feature_extraction.text import TfidfVectorizer

_VENUES = {
    name.casefold(): name
    for name in (
        "NeurIPS", "ICLR", "ICML", "CVPR", "ICCV", "ECCV", "ACL", "EMNLP",
        "AAAI", "COLM", "KDD", "ISCA", "ASPLOS", "MICRO", "HPCA", "DAC",
        "OSDI", "SOSP", "SIGMOD", "CHI", "CCS",
    )
}
_VENUES["nips"] = "NeurIPS"
_ATOM = {"atom": "http://www.w3.org/2005/Atom"}
_FEATURED_TIERS = {"oral", "spotlight"}
_HTTP_ERRORS = (OSError, ValueError, http.client.HTTPException)
_HEADERS = {"User-Agent": "P-Accept (academic research tool)"}


def _presets_dir() -> Path:
    override = os.environ.get("P_ACCEPT_PRESETS_DIR")
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parents[2] / "data" / "presets"


def list_presets() -> list[dict]:
    """Read the available venue-year entries from the local catalog."""
    try:
        with (_presets_dir() / "manifest.json").open(encoding="utf-8") as manifest:
            return json.load(manifest)["presets"]
    except FileNotFoundError:
        return []


def normalize_venue_name(venue: str) -> str:
    """Return the canonical spelling for known venue acronyms."""
    venue = venue.strip()
    return _VENUES.get(venue.casefold(), venue)


def resolve_preset(
    venue: str, target_year: int | None = None, ref_year: int | None = None
) -> dict | None:
    """Resolve the requested reference year against available catalogs."""
    name = normalize_venue_name(venue).casefold()
    entries = sorted(
        (entry for entry in list_presets() if normalize_venue_name(entry["venue"]).casefold() == name),
        key=lambda entry: int(entry["year"]),
    )
    if not entries:
        return None
    if ref_year is not None:
        return next((entry for entry in reversed(entries) if int(entry["year"]) <= ref_year), entries[0])
    if target_year is not None:
        return next((entry for entry in reversed(entries) if int(entry["year"]) < target_year), entries[0])
    return entries[-1]


def load_preset_papers(preset_entry: dict) -> list[dict]:
    """Decompress a catalog's paper records."""
    with gzip.open(_presets_dir() / preset_entry["filename"], "rt", encoding="utf-8") as papers:
        return json.load(papers)


def title_tokens(title: str) -> set[str]:
    normalized = unicodedata.normalize("NFKC", title).casefold()
    return set(re.findall(r"[^\W_]+", normalized))


def title_jaccard(first: set[str], second: set[str]) -> float:
    union = first | second
    return len(first & second) / len(union) if union else 0.0


def search_preset_peers(
    candidate_text: str,
    venue: str,
    *,
    target_year: int | None = None,
    ref_year: int | None = None,
    top_k: int = 25,
    candidate_title: str = "",
    balanced_tiers: bool = True,
) -> tuple[dict | None, list[dict]]:
    """Rank the accepted catalog by local TF-IDF cosine similarity."""
    preset = resolve_preset(venue, target_year=target_year, ref_year=ref_year)
    if preset is None or top_k <= 0:
        return preset, []
    papers = load_preset_papers(preset)
    if not papers:
        return preset, []

    documents = []
    for paper in papers:
        title = paper.get("title") or ""
        keywords = paper.get("keywords") or ""
        if isinstance(keywords, list):
            keywords = " ".join(keywords)
        documents.append(f"{title} {title} {paper.get('area') or ''} {keywords}")
    query = f"{candidate_title} {candidate_title} {candidate_text[:3000]}"
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=25000)
    try:
        matrix = vectorizer.fit_transform(documents)
    except ValueError as exc:
        if "empty vocabulary" not in str(exc):
            raise
        scores = np.zeros(len(papers))
    else:
        scores = (vectorizer.transform([query]) @ matrix.T).toarray().ravel()

    tiers = {paper.get("tier") for paper in papers}
    cap = max(3, int(round(0.30 * top_k))) if (
        balanced_tiers and "poster" in tiers and tiers & _FEATURED_TIERS
    ) else top_k
    candidate_tokens = title_tokens(candidate_title)
    matches = []
    featured = 0
    for i in np.argsort(-scores, kind="stable"):
        paper = papers[i]
        if candidate_tokens and title_jaccard(candidate_tokens, title_tokens(paper.get("title") or "")) >= 0.80:
            continue
        if paper.get("tier") in _FEATURED_TIERS:
            if featured >= cap:
                continue
            featured += 1
        matches.append({**paper, "similarity": round(float(scores[i]), 4)})
        if len(matches) == top_k:
            break
    return preset, matches


def _read_url(url: str, timeout: int) -> bytes:
    request = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def resolve_arxiv_pdf_by_title(title: str, *, timeout: int = 12) -> tuple[str | None, str | None]:
    """Find an arXiv PDF only when its title closely matches the catalog title."""
    tokens = title_tokens(title)
    if not tokens:
        return None, None
    phrase = " ".join(re.findall(r"[^\W_]+", title))
    query = urllib.parse.urlencode({"search_query": f'ti:"{phrase}"', "max_results": 5})
    try:
        root = ET.fromstring(_read_url(f"https://export.arxiv.org/api/query?{query}", timeout))
    except _HTTP_ERRORS + (ET.ParseError,):
        return None, None

    best_score = 0.0
    result = (None, None)
    for entry in root.findall("atom:entry", _ATOM):
        score = title_jaccard(tokens, title_tokens(entry.findtext("atom:title", "", _ATOM)))
        arxiv_id = entry.findtext("atom:id", "", _ATOM).strip().partition("/abs/")[2]
        if arxiv_id and score >= 0.85 and score > best_score:
            result = (arxiv_id, _arxiv_pdf_url(arxiv_id))
            best_score = score
    return result


def _arxiv_pdf_url(arxiv_id: str) -> str:
    return f"https://arxiv.org/pdf/{arxiv_id.removesuffix('.pdf')}.pdf"


def _normalize_doi(doi: str) -> str:
    doi = doi.strip().casefold().removeprefix("doi:")
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi).strip()


def _openalex_pdf_by_doi(doi: str, timeout: int) -> str | None:
    url = f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(_normalize_doi(doi))}"
    try:
        work = json.loads(_read_url(url, timeout))
    except _HTTP_ERRORS:
        return None
    for location in [work.get("best_oa_location"), *(work.get("locations") or [])]:
        if location and location.get("pdf_url") and location.get("is_oa", True):
            return location["pdf_url"]
    return None


def paper_identity_keys(paper: dict) -> set[tuple[str, str]]:
    """Build cross-provider keys from paper metadata and known PDF URLs."""
    keys = set()
    tokens = title_tokens(paper.get("title") or "")
    if tokens:
        keys.add(("title", " ".join(sorted(tokens))))
    doi = _normalize_doi(paper.get("doi") or "")
    if doi:
        keys.add(("doi", doi))
    if paper.get("arxiv_id"):
        keys.add(("arxiv", re.sub(r"v\d+$", "", paper["arxiv_id"])))
    for field in ("pdf_url", "download_url", "url"):
        if not paper.get(field):
            continue
        url = urllib.parse.urlsplit(paper[field])
        host = (url.hostname or "").removeprefix("www.")
        if host in {"arxiv.org", "export.arxiv.org"} and url.path.startswith(("/abs/", "/pdf/")):
            arxiv_id = url.path.split("/", 2)[2].removesuffix(".pdf")
            keys.add(("arxiv", re.sub(r"v\d+$", "", arxiv_id)))
        if host:
            keys.add(("url", urllib.parse.urlunsplit(("", host, url.path, url.query, ""))))
    return keys


def is_valid_pdf(data: bytes) -> bool:
    """Check the PDF signature and confirm the full paper has at least four pages."""
    if not data.startswith(b"%PDF-"):
        return False
    try:
        with pymupdf.open(stream=data, filetype="pdf") as document:
            return not document.is_repaired and len(document) >= 4
    except (RuntimeError, ValueError):
        return False


def _pdf_candidates(paper: dict, timeout: int):
    arxiv_id = paper.get("arxiv_id")
    direct = paper.get("pdf_url")
    if arxiv_id:
        yield _arxiv_pdf_url(arxiv_id), arxiv_id
    if direct:
        yield direct, None
    host = urllib.parse.urlsplit(direct).hostname if direct else None
    if not direct or host == "openreview.net" or (host and host.endswith(".openreview.net")):
        resolved_id, url = resolve_arxiv_pdf_by_title(paper.get("title") or "", timeout=min(timeout, 12))
        if url:
            yield url, resolved_id
        if not direct and paper.get("doi"):
            url = _openalex_pdf_by_doi(paper["doi"], timeout)
            if url:
                yield url, None


def _cache_path(paper: dict, cache_dir: Path) -> Path:
    identifier = str(paper.get("id") or paper.get("arxiv_id") or paper.get("doi") or paper.get("title") or "")
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", identifier).strip("_")
    if not safe or safe != identifier or len(safe) > 160:
        digest = hashlib.sha256(identifier.encode()).hexdigest()[:12]
        safe = f"{safe[:150] or 'paper'}_{digest}"
    return cache_dir / f"{safe}.pdf"


def _cache_pdf(path: Path, data: bytes) -> None:
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temporary:
            temp_path = Path(temporary.name)
            temporary.write(data)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def download_preset_peers(
    preset_entry: dict,
    matches: list[dict],
    *,
    k: int = 10,
    cache_dir: Path | None = None,
    max_attempts: int = 40,
    timeout: int = 25,
) -> dict:
    """Collect up to k unique, verified peer PDFs in descending similarity order."""
    if cache_dir is None:
        cache_dir = Path.home() / ".cache" / "p-accept" / "peers" / f"{preset_entry['slug']}_{preset_entry['year']}"
    paths: list[Path] = []
    records: list[dict] = []
    seen: set[tuple[str, str]] = set()
    cache_dir.mkdir(parents=True, exist_ok=True)
    ranked = sorted(matches, key=lambda paper: paper.get("similarity", 0), reverse=True)
    for paper in ranked[:max(0, max_attempts)]:
        if len(paths) >= k:
            break
        dest = _cache_path(paper, cache_dir)
        if dest in paths or paper_identity_keys(paper) & seen:
            continue
        record = {**paper}
        try:
            cached = is_valid_pdf(dest.read_bytes())
        except FileNotFoundError:
            cached = False
        if not cached:
            tried = set()
            for url, arxiv_id in _pdf_candidates(paper, timeout):
                source = {**paper, "download_url": url}
                if arxiv_id:
                    source["arxiv_id"] = arxiv_id
                if url in tried or paper_identity_keys(source) & seen:
                    continue
                tried.add(url)
                try:
                    data = _read_url(url, timeout)
                except _HTTP_ERRORS:
                    continue
                if is_valid_pdf(data):
                    _cache_pdf(dest, data)
                    record = source
                    break
            else:
                continue
        paths.append(dest)
        records.append(record)
        seen.update(paper_identity_keys(record))
    return {"preset": preset_entry, "pdf_paths": paths, "fetched_records": records, "suggestions": matches[:15]}
