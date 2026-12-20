"""Grounded L1/L2/L3 Extract funnel reusing P-Accept presets with strict temporal guards."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from p_accept.presets import resolve_preset, search_preset_peers, title_jaccard, title_tokens

from cbe.contracts import ContractError
from cbe.state.memory import EpistemicMemory

FEATURED_TIERS: frozenset[str] = frozenset({"award", "oral", "spotlight"})
REGULAR_TIERS: frozenset[str] = frozenset({"poster", "main"})
MAX_REASONING_HOPS = 2

_ENGINEERING_NOISE_RE = re.compile(
    r"\b(?:cuda\s+version|dependency\s+conflict|pip\s+install|hardcoded\s+path|"
    r"missing\s+weights?|dead\s+url|broken\s+dataloader|oom\s+on\s+import|dockerfile|wheel\s+build)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExtractQuery:
    """Bounded query driving L1 contrastive preset retrieval."""

    topic_text: str
    venue: str
    cutoff_year: int
    top_k_per_tier: int = 5
    candidate_title: str = ""


@dataclass(frozen=True)
class ContrastivePair:
    """Featured-tier paper paired against a close poster/main neighbor."""

    featured_paper: dict[str, Any]
    regular_peer: dict[str, Any]
    shared_venue: str
    shared_year: int


@dataclass(frozen=True)
class Level1Problem:
    """Provenance-linked Q1 = (O, E, C, U) record with hard-coded planned status."""

    problem_id: str
    source_channel: str
    observation_text: str
    expectation_text: str
    conditions_text: str
    unknowns: tuple[str, ...]
    assumption_text: str
    distribution_digest: str
    evidence_status: str = "planned"


@dataclass(frozen=True)
class ReasoningHop:
    """One bounded abductive step; stops unless it adds a new testable prediction."""

    hop_index: int
    source_ids: tuple[str, ...]
    candidate_hypothesis: str
    new_testable_prediction: str


def resolve_preset_without_future_leak(venue: str, cutoff_year: int) -> dict[str, Any]:
    """Guard against presets.py:121 returning an earliest catalog newer than cutoff_year."""
    preset = resolve_preset(venue, ref_year=cutoff_year)
    if preset is None:
        raise ContractError(f"No preset catalog available for venue {venue!r}.")
    if int(preset["year"]) > cutoff_year:
        raise ContractError(
            f"Temporal leakage blocked: earliest {venue} preset is {preset['year']} > cutoff_year {cutoff_year}."
        )
    return preset


def is_engineering_noise(statement: str) -> bool:
    """Filter dependency, CUDA, IO, and path bugs out of scientific Q1 extraction."""
    return bool(_ENGINEERING_NOISE_RE.search(statement))


def _peer_key(paper: dict[str, Any]) -> str:
    return str(paper.get("paper_id") or paper.get("openreview_id") or paper.get("title") or "").strip().lower()


def _match_regular_peer(
    featured_paper: dict[str, Any],
    regular_matches: Sequence[dict[str, Any]],
    used_regular_keys: set[str],
) -> dict[str, Any] | None:
    featured_tokens = title_tokens(str(featured_paper.get("title") or ""))
    candidates: list[tuple[float, str, dict[str, Any]]] = []
    for regular_peer in regular_matches:
        peer_id = _peer_key(regular_peer)
        if peer_id in used_regular_keys:
            continue
        peer_tokens = title_tokens(str(regular_peer.get("title") or ""))
        similarity = title_jaccard(featured_tokens, peer_tokens)
        if similarity >= 0.80:
            continue
        candidates.append((similarity, peer_id, regular_peer))
    if not candidates:
        return None
    candidates.sort(key=lambda row: (-row[0], row[1]))
    chosen_id, chosen_peer = candidates[0][1], candidates[0][2]
    used_regular_keys.add(chosen_id)
    return chosen_peer


def build_tier_a1_contrast_pairs(query: ExtractQuery) -> list[ContrastivePair]:
    """Pair featured (award/oral/spotlight) peers against distinct poster/main neighbors."""
    preset = resolve_preset_without_future_leak(query.venue, query.cutoff_year)
    _, featured_matches = search_preset_peers(
        query.topic_text, query.venue, ref_year=query.cutoff_year,
        top_k=query.top_k_per_tier, candidate_title=query.candidate_title,
        balanced_tiers=False, allowed_tiers=FEATURED_TIERS,
    )
    _, regular_matches = search_preset_peers(
        query.topic_text, query.venue, ref_year=query.cutoff_year,
        top_k=max(query.top_k_per_tier * 2, 10), candidate_title=query.candidate_title,
        balanced_tiers=False, allowed_tiers=REGULAR_TIERS,
    )
    used_regular_keys: set[str] = set()
    pairs: list[ContrastivePair] = []
    for featured_paper in featured_matches:
        regular_peer = _match_regular_peer(featured_paper, regular_matches, used_regular_keys)
        if regular_peer is not None:
            pairs.append(ContrastivePair(featured_paper, regular_peer, str(preset["venue"]), int(preset["year"])))
    return pairs


def filter_level1_problems(
    problems: Sequence[Level1Problem],
    memory: EpistemicMemory,
) -> tuple[list[Level1Problem], int]:
    """Drop engineering-noise entries, ECL-known confounders, and ERL D1 repeats."""
    ecl_sigs = memory.ecl_signatures()
    admitted: list[Level1Problem] = []
    dropped_noise = 0
    for problem in problems:
        if problem.evidence_status != "planned":
            raise ContractError("Inference cannot upgrade Extract evidence_status beyond 'planned'.")
        combined_text = f"{problem.observation_text} {problem.expectation_text}"
        if is_engineering_noise(combined_text):
            dropped_noise += 1
            continue
        if problem.assumption_text.strip().lower() in ecl_sigs:
            continue
        if memory.is_blocked_by_erl(problem.assumption_text, problem.distribution_digest):
            continue
        admitted.append(problem)
    return admitted, dropped_noise


def validate_reasoning_chain(hops: Sequence[ReasoningHop]) -> list[ReasoningHop]:
    """Enforce <= 2 abductive hops and halt when a hop adds no new testable prediction."""
    if len(hops) > MAX_REASONING_HOPS:
        raise ContractError(f"Reasoning depth {len(hops)} exceeds hard cap {MAX_REASONING_HOPS}.")
    seen_predictions: set[str] = set()
    accepted: list[ReasoningHop] = []
    for idx, hop in enumerate(hops, start=1):
        normalized_pred = re.sub(r"\s+", " ", hop.new_testable_prediction.strip().lower())
        if not normalized_pred or normalized_pred in seen_predictions:
            break
        if hop.hop_index != idx:
            raise ContractError(f"Expected hop_index={idx}, got {hop.hop_index}.")
        seen_predictions.add(normalized_pred)
        accepted.append(hop)
    return accepted
