"""Blind, independent comparisons against a separate oral / award panel."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
from typing import Any
import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer

from p_accept.blind import (
    RawPaper,
    _strip_preamble_keep_from_abstract,
    blind_pdf_file,
    compute_equalized_cohort_budget,
    create_sealed_pool,
)
from p_accept.evaluators import CheckpointStore, create_evaluator
from p_accept.presets import (
    download_preset_peers,
    is_valid_pdf,
    normalize_venue_name,
    paper_identity_keys,
    read_peer_provenance,
    search_preset_peers,
    title_jaccard,
    title_tokens,
)
from p_accept.protocol import PoolAuditResult, _paper_content_hash, audit_reference_pool
from p_accept.ranking import run_direct_pairwise_verification

ORAL_K = 3
ORAL_TIERS = frozenset({"oral", "award"})


def eligible(positioning: dict[str, Any]) -> bool:
    """Use the final veto-aware verdict, never rounded percentages or a second score."""
    return positioning["tier_key"] in {"accept", "strong_accept"}


def _identity(record: dict) -> set[tuple[str, str]]:
    fields = {k: v for k, v in record.items() if isinstance(v, str)}
    if fields.get("source_url"):
        fields["download_url"] = fields["source_url"]
    keys = paper_identity_keys(fields)
    for key in ("id", "paper_id", "openreview_id"):
        if record.get(key):
            keys.add(("id", str(record[key]).casefold()))
    return keys


def _text_hash(paper: RawPaper) -> str:
    """Catch renamed or re-encoded copies even when PDF metadata differs."""
    text = "".join(paper.raw_text.casefold().split())
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _compact(text: str) -> str:
    return "".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def _matches_heading(title: str, openings: list[str]) -> bool:
    # PDF metadata is often empty. Match a complete catalog title across
    # line breaks and hyphenation near the start of the first page as well.
    key = _compact(title)
    return len(key) >= 18 and any(key in opening for opening in openings)


def search_oral_peers(
    candidate: RawPaper, venue: str, *, ref_year: int | None, target_year: int | None = None, top_k: int,
) -> tuple[dict | None, list[dict]]:
    preset, matches = search_preset_peers(
        _topic(candidate), venue, ref_year=ref_year, target_year=target_year, top_k=top_k + 1,
        candidate_title=candidate.title, allowed_tiers=ORAL_TIERS,
    )
    expected_year = ref_year if ref_year is not None else (target_year - 1 if target_year else None)
    if preset is None or (expected_year is not None and int(preset["year"]) != expected_year):
        return None, []
    opening = [_compact(candidate.raw_text[:550])]
    return preset, [p for p in matches if not _matches_heading(p.get("title") or "", opening)][:top_k]


def oral_references(
    candidate: RawPaper,
    first_refs: list[RawPaper],
    venue: str,
    year: int,
    *,
    directory: Path,
    fetch: bool,
) -> PoolAuditResult:
    """Find separate, explicitly tiered peers. Never fill shortages with posters."""
    seen: set[tuple[str, str]] = set()
    hashes = set()
    forbidden_titles = []
    openings = []
    for paper in [candidate, *first_refs]:
        path = Path(paper.source_path)
        meta = read_peer_provenance(path.parent).get(path.name, {}) if paper.source_path else {}
        seen.update(_identity(meta))
        seen.update(_identity({"paper_id": paper.paper_id, "title": paper.title}))
        hashes.update((_paper_content_hash(paper), _text_hash(paper)))
        openings.append(_compact(paper.raw_text[:550]))
        forbidden_titles.extend(title_tokens(s) for s in (paper.title, meta.get("title")) if isinstance(s, str) and s)

    def distinct(record: dict) -> bool:
        title = str(record.get("title") or "")
        if _matches_heading(title, openings):
            return False
        tokens = title_tokens(title)
        return not (_identity(record) & seen) and not any(
            title_jaccard(tokens, prior) >= 0.8 for prior in forbidden_titles
        )

    if fetch:
        preset, matches = search_oral_peers(candidate, venue, ref_year=year, top_k=30)
        if preset is None:
            return closest_pool(candidate, [], k=ORAL_K)
        matches = [p for p in matches if distinct(p)]
        if len(matches) < ORAL_K:
            return closest_pool(candidate, [], k=ORAL_K)
        result = download_preset_peers(
            preset, matches, k=ORAL_K + 2, cache_dir=directory, max_attempts=10, timeout=12
        )
        paths = result["pdf_paths"]
    else:
        paths = sorted(directory.glob("*.pdf"))

    provenance = read_peer_provenance(directory)
    peers = []
    for path in paths:
        meta = provenance.get(path.name, {})
        tier = str(meta.get("tier") or "").strip().casefold()
        if (
            tier not in ORAL_TIERS
            or not isinstance(meta.get("title"), str) or not meta["title"].strip()
            or normalize_venue_name(str(meta.get("venue", ""))) != normalize_venue_name(venue)
            or str(meta.get("year")) != str(year)
            or not distinct(meta)
        ):
            continue
        try:
            if not is_valid_pdf(path.read_bytes()):
                continue
            paper = blind_pdf_file(
                path, paper_id=str(meta.get("paper_id") or path.stem),
                title=meta["title"], venue=venue, year=year, label=tier,
            )
        except (OSError, RuntimeError, ValueError):
            continue
        identity = {"paper_id": paper.paper_id, "title": paper.title}
        digests = {_paper_content_hash(paper), _text_hash(paper)}
        if hashes & digests or not distinct(identity) or not paper.raw_text.strip():
            continue
        seen.update(_identity(meta) | _identity(identity))
        hashes.update(digests)
        openings.append(_compact(paper.raw_text[:550]))
        if paper.title:
            forbidden_titles.append(title_tokens(paper.title))
        peers.append(paper)
    return closest_pool(candidate, peers, k=ORAL_K, provenance=provenance)


def _topic(paper: RawPaper) -> str:
    """Match on abstracts, avoiding shared citation strings in introductions."""
    abstract = paper.metadata.get("topic_abstract") or paper.abstract
    if not abstract:
        abstract = _strip_preamble_keep_from_abstract(paper.raw_text, title=paper.title)[0]
        # Geometry-based PDF extraction sometimes places both headings after
        # the first page, in reverse order. The paragraph after "Abstract"
        # can then be a caption, plot label or fragment of the introduction.
        opening = paper.raw_text[:4500]
        misplaced = re.search(r"(?i)\bintroduction\s+abstract\b", opening)
        caption = re.compile(r"(?i)^(figure|table|fig\.)\s*\d")
        if misplaced or len(abstract.split()) < 20 or caption.match(abstract):
            paragraphs = re.split(r"\n\s*\n", opening[:misplaced.start()] if misplaced else opening)
            abstract = next((
                p for p in paragraphs if len(p.split()) >= 35 and not caption.match(p) and "@" not in p
            ), opening[:1600])
    return f"{paper.title}\n{paper.title}\n{abstract or paper.raw_text[:1600]}"


def closest_pool(
    candidate: RawPaper,
    peers: list[RawPaper],
    *,
    k: int,
    provenance: dict[str, dict] | None = None,
) -> PoolAuditResult:
    """Select by content, then check relevance on exactly the peers being scored."""
    pool = audit_reference_pool(candidate, peers, required_k=k, peer_provenance=provenance)
    if len(pool.valid_refs) <= k:
        return pool
    corpus = [_topic(p) for p in [candidate, *pool.valid_refs]]
    try:
        vectors = TfidfVectorizer(
            stop_words="english", token_pattern=r"(?u)\b[^\W\d_][\w-]{2,}\b", sublinear_tf=True,
        ).fit_transform(corpus)
    except ValueError:  # Empty vocabulary. Do not substitute an arbitrary panel.
        return audit_reference_pool(candidate, [], required_k=k)
    scores = (vectors[0] @ vectors[1:].T).toarray().ravel()
    area = candidate.metadata.get("area")
    # Raw PDFs often lack area tags. The vectorizer also drops short terms
    # such as RL. Give the same small bonus for a shared abbreviation the
    # draft explicitly defines and repeats, never for arbitrary capital letters.
    terms = set()
    if not area:
        terms = {
            term for term in re.findall(r"\(([A-Z][A-Z0-9]{1,6})\)", corpus[0])
            if len(re.findall(rf"\b{term}\b", corpus[0])) >= 3
        }
    for i, paper in enumerate(pool.valid_refs):
        if (area and area == paper.metadata.get("area")) or any(
            re.search(rf"\b{term}\b", corpus[i + 1]) for term in terms
        ):
            scores[i] += 0.08
    ranked = sorted(range(len(scores)), key=lambda i: -scores[i])

    def check(indices: list[int]) -> PoolAuditResult:
        return audit_reference_pool(
            candidate, [pool.valid_refs[i] for i in indices[:k]], required_k=k, peer_provenance=provenance
        )

    best = check(ranked)
    if best.low_relevance:
        # If the abstract and main text disagree, rank a short topic-matched
        # list by the existing relevance metric. Keep the exact same audit
        # and cutoff for the final k papers.
        return check(sorted(ranked[:2 * k], key=lambda i: -pool.peer_audits[i].topic_similarity))
    return best


def evaluate_oral_pool(
    candidate: RawPaper,
    pool: PoolAuditResult,
    *,
    model: str,
    workers: int,
    checkpoint: CheckpointStore | None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare with three vetted anchors. Identities and tiers stay outside the evaluator."""
    refs = pool.valid_refs
    if len(refs) != ORAL_K or pool.low_relevance or any(r.label not in ORAL_TIERS for r in refs):
        raise ValueError("Need three relevant oral or award papers.")
    budget, _ = compute_equalized_cohort_budget(refs)
    sealed = create_sealed_pool(candidate, refs, max_body_chars=budget, strict=True)
    texts = {sealed.key_map[p.anon_id]["paper_id"]: p.blind_text for p in sealed.papers}
    if len(texts) != ORAL_K + 1:
        raise ValueError("The oral panel contains duplicate identities.")
    duel = run_direct_pairwise_verification(
        candidate.paper_id, texts[candidate.paper_id], [(r.paper_id, texts[r.paper_id]) for r in refs],
        create_evaluator(model), seed=seed, checkpoint=checkpoint, workers=workers,
        bidirectional=True, prompt_version="oral_v1_mainbody", strict=True,
    )
    # Win credit distinguishes agreement from order flips. Margins distinguish
    # narrow from decisive wins even at a perfect win rate.
    raw = 0.5 * duel.pw_win_rate + 0.5 * (duel.pw_margin_mean + 3) / 6
    if not math.isfinite(raw) or not 0 <= raw <= 1 or len(duel.anchor_details) != ORAL_K:
        raise ValueError("Incomplete oral comparison.")
    return {
        "status": "scored",
        "raw_score": raw,
        "references": [
            {**p.to_dict(), "tier": r.label} for p, r in zip(pool.peer_audits, refs)
        ],
        "mean_topic_similarity": pool.mean_topic_similarity,
        "pairwise": duel.to_dict(),
    }
