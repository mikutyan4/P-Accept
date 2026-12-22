"""Grounded L1/L2/L3 Extract funnel reusing P-Accept presets with strict temporal guards."""

from __future__ import annotations

import json
import math
import os
import re
import statistics
import tempfile
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from p_accept.presets import (
    list_presets,
    load_preset_papers,
    normalize_venue_name,
    resolve_preset,
    search_preset_peers,
    title_jaccard,
    title_tokens,
)

from cbe.contracts import ContractError, IsolationViolationError
from cbe.enums import FsmState
from cbe.state.memory import EpistemicMemory

FEATURED_TIERS: frozenset[str] = frozenset({"award", "oral", "spotlight"})
REGULAR_TIERS: frozenset[str] = frozenset({"poster", "main"})
MAX_REASONING_HOPS = 2
CROSS_SUBFIELD_VAULT_REL = Path("runtime") / "vault" / "cross_subfield_operators.json"
CROSS_SUBFIELD_SCHEMA = "cbe.v1.cross_subfield_vault"
_MAX_TOPIC_COS_ORTHOGONAL = 0.25
_MIN_MECH_COS_ORTHOGONAL = 0.45
_VAULT_TOP_OPERATORS = 25
_VAULT_UNSEAL_STATES: frozenset[FsmState] = frozenset(
    {
        FsmState.S9_5_M2M_PREP,
        FsmState.S10_GATE_4_5_EVAL,
        FsmState.S11A_DIAG_NOTE,
        FsmState.S12_CONTRACT_LOCK,
        FsmState.S13_ARIS_SCALE,
        FsmState.S14_DRAFT_AND_AUDIT,
        FsmState.S15_GAP_ROUTER,
        FsmState.S16_SCIENCE_FREEZE,
        FsmState.S17_SEALED_EVAL,
        FsmState.T_COMPLETED_SEALED,
    }
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "beyond", "both", "by", "can",
        "for", "from", "has", "have", "how", "in", "into", "is", "it", "its", "more",
        "not", "of", "on", "or", "our", "over", "such", "than", "that", "the", "their",
        "these", "this", "those", "through", "to", "toward", "towards", "under", "use",
        "used", "using", "via", "was", "we", "were", "what", "when", "where", "which",
        "while", "who", "why", "will", "with", "within", "without",
    }
)
_MECHANISM_TERMS: frozenset[str] = frozenset(
    {
        "adaptive", "aggregation", "align", "alignment", "allocate", "allocation",
        "amortized", "anomaly", "approximation", "bandit", "bayesian", "bias", "bootstrap",
        "bottleneck", "bound", "bounds", "budget", "buffer", "cache", "caching", "calibrate",
        "calibrated", "calibration", "causal", "clustering", "compress", "compression",
        "confounder", "consensus", "constraint", "constraints", "contrastive", "control",
        "convex", "correction", "counterfactual", "covariance", "decompose", "decomposition",
        "detection", "diagnostic", "differential", "diffusion", "distill", "distillation",
        "distributed", "dual", "dynamic", "efficiency", "energy", "entropy", "equilibrium",
        "equivariant", "estimate", "estimation", "extrapolation", "factorize", "factorization",
        "federated", "feedback", "filter", "filtering", "fusion", "gate", "gating", "gradient",
        "graph", "greedy", "hashing", "hierarchical", "index", "indexing", "interpolation",
        "intervention", "invariant", "iterative", "kernel", "latency", "mask", "masking",
        "matching", "memory", "monotonic", "normalization", "normalize", "online", "optimization",
        "optimize", "overhead", "parallel", "pareto", "partition", "permutation", "pipeline",
        "planning", "policy", "pooling", "primal", "privacy", "projection", "prune", "pruning",
        "quantize", "quantization", "ranking", "recovery", "refine", "refinement", "regret",
        "regularization", "regularize", "relaxation", "replication", "residual", "retrieval",
        "retrieve", "reward", "reweight", "reweighting", "robust", "robustness", "route",
        "routing", "sample", "sampling", "schedule", "scheduling", "search", "sharding",
        "sketching", "sparse", "sparsity", "spectral", "speculative", "stability", "streaming",
        "surrogate", "threshold", "throughput", "tradeoff", "transfer", "uncertainty",
        "variance", "variational", "verification", "verify",
    }
)
_CANDIDATE_TEXT_FIELDS: tuple[str, ...] = (
    "assumption", "assumption_text", "assumption_sig", "title", "summary",
    "regime", "regime_text", "regime_sig", "distribution_digest",
)
_ERL_TEXT_FIELDS: tuple[str, ...] = (*_CANDIDATE_TEXT_FIELDS, "fatality_witness")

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


@dataclass(frozen=True)
class ExtractInnovationConfig:
    """Bounded configuration for zero-LLM contrastive extraction and MMR selection."""

    top_k_neighbors: int = 120
    min_twin_cosine: float = 0.35
    max_twin_cosine: float = 0.92
    dirichlet_alpha: float = 0.5
    mmr_lambda: float = 0.7
    erl_veto_cosine: float = 0.80
    top_terms: int = 8
    max_candidates: int = 5


@dataclass(frozen=True)
class TopicalTwin:
    """Featured paper matched to a distinct same-topic Regular peer."""

    featured_paper: dict[str, Any]
    regular_peer: dict[str, Any]
    cosine_similarity: float
    shared_venue: str
    shared_year: int


@dataclass(frozen=True)
class ContrastiveExtractResult:
    """Complete S1 zero-LLM output keeping cross-subfield hints vault-sealed."""

    twins: tuple[TopicalTwin, ...]
    positive_zeta_terms: tuple[tuple[str, float], ...]
    negative_zeta_traps: tuple[tuple[str, float], ...]
    promoted_ecl_seeds: tuple[dict[str, Any], ...]
    selected_candidates: tuple[dict[str, Any], ...]
    vault_operator_count: int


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
        similarity = title_jaccard(featured_tokens, title_tokens(str(regular_peer.get("title") or "")))
        if similarity < 0.80:
            candidates.append((similarity, peer_id, regular_peer))
    if not candidates:
        return None
    candidates.sort(key=lambda row: (-row[0], row[1]))
    used_regular_keys.add(candidates[0][1])
    return candidates[0][2]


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
        if is_engineering_noise(f"{problem.observation_text} {problem.expectation_text}"):
            dropped_noise += 1
        elif problem.assumption_text.strip().lower() in ecl_sigs:
            continue
        elif not memory.is_blocked_by_erl(problem.assumption_text, problem.distribution_digest):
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


def _atomic_write_private_json(target_path: Path, payload: Mapping[str, Any]) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(target_path.parent, 0o700)
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target_path.parent, suffix=".tmp", delete=False
        ) as handle:
            temp_path = Path(handle.name)
            os.chmod(temp_path, 0o600)
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, target_path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _load_unique_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    seen_ids: set[str] = set()
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parsed = json.loads(line)
        rec_id = str(parsed.get("record_id") or "")
        if rec_id and rec_id in seen_ids:
            continue
        if rec_id:
            seen_ids.add(rec_id)
        rows.append(parsed)
    return rows


def _paper_text(paper: Mapping[str, Any]) -> str:
    keywords = paper.get("keywords") or ""
    if isinstance(keywords, list):
        keywords = " ".join(str(part) for part in keywords)
    parts = (paper.get("title") or "", paper.get("abstract") or "", keywords, paper.get("area") or "")
    return " ".join(str(part) for part in parts if part)


def _tokenize_content(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).lower()
    return [tok for tok in _TOKEN_RE.findall(normalized) if len(tok) > 1 and tok not in _STOPWORDS]


def _ngram_counts(tokens: Sequence[str], n_min: int, n_max: int) -> Counter[str]:
    counts: Counter[str] = Counter()
    total = len(tokens)
    for size in range(n_min, n_max + 1):
        for idx in range(total - size + 1):
            counts[" ".join(tokens[idx : idx + size])] += 1
    return counts


def _build_tfidf_vectors(texts: Sequence[str]) -> list[dict[str, float]]:
    if not texts:
        return []
    doc_counts = [_ngram_counts(_tokenize_content(text), 1, 2) for text in texts]
    doc_freq: Counter[str] = Counter()
    for counts in doc_counts:
        doc_freq.update(counts.keys())
    n_docs = len(doc_counts)
    vectors: list[dict[str, float]] = []
    for counts in doc_counts:
        weighted = {
            term: (1.0 + math.log(tf)) * (math.log((1.0 + n_docs) / (1.0 + doc_freq[term])) + 1.0)
            for term, tf in counts.items()
        }
        norm = math.sqrt(sum(weight * weight for weight in weighted.values())) or 1.0
        vectors.append({term: weight / norm for term, weight in weighted.items()})
    return vectors


def _build_inverted_index(vectors: Sequence[Mapping[str, float]]) -> dict[str, list[tuple[int, float]]]:
    index: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for doc_idx, vector in enumerate(vectors):
        for term, weight in vector.items():
            index[term].append((doc_idx, weight))
    return index


def _inverted_dot_scores(
    query_vec: Mapping[str, float],
    index: Mapping[str, list[tuple[int, float]]],
) -> dict[int, float]:
    scores: dict[int, float] = defaultdict(float)
    for term, q_weight in query_vec.items():
        for doc_idx, d_weight in index.get(term, ()):
            scores[doc_idx] += q_weight * d_weight
    return scores


def _sparse_cosine(first: Mapping[str, float], second: Mapping[str, float]) -> float:
    small, large = (first, second) if len(first) <= len(second) else (second, first)
    return sum(weight * large[term] for term, weight in small.items() if term in large)


def _stamp_venue_year(papers: Sequence[dict[str, Any]], venue: str, year: int) -> list[dict[str, Any]]:
    return [{**paper, "venue": paper.get("venue") or venue, "year": paper.get("year") or year} for paper in papers]


def _candidate_twin_edges(
    featured_papers: Sequence[dict[str, Any]],
    regular_papers: Sequence[dict[str, Any]],
    cfg: ExtractInnovationConfig,
) -> list[tuple[float, int, int]]:
    vectors = _build_tfidf_vectors([_paper_text(paper) for paper in (*featured_papers, *regular_papers)])
    feat_vecs, reg_vecs = vectors[: len(featured_papers)], vectors[len(featured_papers) :]
    reg_index = _build_inverted_index(reg_vecs)
    feat_titles = [title_tokens(str(paper.get("title") or "")) for paper in featured_papers]
    reg_titles = [title_tokens(str(paper.get("title") or "")) for paper in regular_papers]
    edges: list[tuple[float, int, int]] = []
    for f_idx, f_vec in enumerate(feat_vecs):
        for r_idx, cos_sim in _inverted_dot_scores(f_vec, reg_index).items():
            if not (cfg.min_twin_cosine <= cos_sim <= cfg.max_twin_cosine):
                continue
            if title_jaccard(feat_titles[f_idx], reg_titles[r_idx]) < 0.80:
                edges.append((cos_sim, f_idx, r_idx))
    return edges


def _select_distinct_twins(
    edges: Sequence[tuple[float, int, int]],
    featured_papers: Sequence[dict[str, Any]],
    regular_papers: Sequence[dict[str, Any]],
) -> list[TopicalTwin]:
    used_f: set[int] = set()
    used_r: set[int] = set()
    twins: list[TopicalTwin] = []
    for cos_sim, f_idx, r_idx in edges:
        if f_idx in used_f or r_idx in used_r:
            continue
        used_f.add(f_idx)
        used_r.add(r_idx)
        feat, reg = featured_papers[f_idx], regular_papers[r_idx]
        twins.append(TopicalTwin(feat, reg, round(float(cos_sim), 6), str(feat.get("venue") or ""), int(feat.get("year") or 0)))
    return twins


def pair_topical_twins(
    featured_papers: Sequence[dict[str, Any]],
    regular_papers: Sequence[dict[str, Any]],
    cfg: ExtractInnovationConfig | None = None,
) -> list[TopicalTwin]:
    """Pair Featured papers with distinct closest Regular twins in the target cosine band."""
    if not featured_papers or not regular_papers:
        return []
    edges = _candidate_twin_edges(featured_papers, regular_papers, cfg or ExtractInnovationConfig())
    edges.sort(key=lambda edge: (-edge[0], _peer_key(featured_papers[edge[1]]), _peer_key(regular_papers[edge[2]])))
    return _select_distinct_twins(edges, featured_papers, regular_papers)


def _collect_ngram_corpus_counts(texts: Sequence[str]) -> Counter[str]:
    totals: Counter[str] = Counter()
    for text in texts:
        totals.update(_ngram_counts(_tokenize_content(text), 2, 3))
    return totals


def _dirichlet_zeta_scores(
    feat_counts: Counter[str],
    reg_counts: Counter[str],
    alpha: float,
) -> list[tuple[str, float]]:
    vocab = sorted(set(feat_counts) | set(reg_counts))
    if not vocab:
        return []
    y_a = np.asarray([feat_counts.get(term, 0) for term in vocab], dtype=np.float64) + alpha
    y_b = np.asarray([reg_counts.get(term, 0) for term in vocab], dtype=np.float64) + alpha
    den_a = np.maximum(float(y_a.sum()) - y_a, 1e-12)
    den_b = np.maximum(float(y_b.sum()) - y_b, 1e-12)
    delta = np.log(y_a / den_a) - np.log(y_b / den_b)
    zeta = delta / np.sqrt((1.0 / y_a) + (1.0 / y_b))
    return [(term, round(float(score), 6)) for term, score in zip(vocab, zeta, strict=True)]


def compute_dirichlet_log_odds(
    featured_texts: Sequence[str],
    regular_texts: Sequence[str],
    cfg: ExtractInnovationConfig | None = None,
) -> tuple[tuple[tuple[str, float], ...], tuple[tuple[str, float], ...]]:
    """Compute Monroe's Dirichlet-smoothed log-odds z-scores over 2..3-grams."""
    if not featured_texts or not regular_texts:
        return (), ()
    active_cfg = cfg or ExtractInnovationConfig()
    if active_cfg.dirichlet_alpha <= 0.0:
        raise ContractError("dirichlet_alpha must be strictly positive.")
    scored = _dirichlet_zeta_scores(
        _collect_ngram_corpus_counts(featured_texts),
        _collect_ngram_corpus_counts(regular_texts),
        active_cfg.dirichlet_alpha,
    )
    positives = sorted((pair for pair in scored if pair[1] > 0.0), key=lambda pair: (-pair[1], pair[0]))
    negatives = sorted((pair for pair in scored if pair[1] < 0.0), key=lambda pair: (pair[1], pair[0]))
    return tuple(positives[: active_cfg.top_terms]), tuple(negatives[: active_cfg.top_terms])


def _group_ecl_protocol_confounders(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for entry in rows:
        if entry.get("kind") == "protocol_confounder" and entry.get("h0_class"):
            grouped[str(entry["h0_class"])].append(entry)
    return grouped


def _ecl_group_metrics(entries: Sequence[Mapping[str, Any]]) -> tuple[list[str], int, float | None]:
    high_tier = sorted({str(pid) for entry in entries for pid in (entry.get("high_tier_papers") or ())})
    explicit_occ = max((int(entry.get("occurrence_count") or 0) for entry in entries), default=0)
    occ_count = max(len(entries), len(high_tier), explicit_occ)
    ratios = [float(entry["absorption_ratio"]) for entry in entries if entry.get("absorption_ratio") is not None]
    median_ratio = round(float(statistics.median(ratios)), 6) if ratios else None
    return high_tier, occ_count, median_ratio


def _evaluate_ecl_group(
    h0_class: str,
    entries: Sequence[Mapping[str, Any]],
    thresholds: tuple[int, float],
) -> dict[str, Any] | None:
    min_count, min_ratio = thresholds
    high_tier, occ_count, median_ratio = _ecl_group_metrics(entries)
    qualifies = (occ_count >= min_count and median_ratio >= min_ratio) if median_ratio is not None else len(high_tier) >= min_count
    if not qualifies:
        return None
    return {
        "candidate_id": f"ecl-inv-{h0_class}", "title": f"Confounder inversion: {h0_class}",
        "summary": f"Invert recurring confounder class {h0_class} into a primary diagnostic.",
        "h0_class": h0_class, "origin": "ecl_confounder_inversion",
        "consequential_diagnostic": True, "evidence_status": "planned",
        "supported_high_tier_papers": high_tier, "occurrence_count": occ_count,
        "median_absorption_ratio": median_ratio,
        "relevance_score": median_ratio if median_ratio is not None else 0.85,
    }


def promote_ecl_confounders_to_q1(
    run_dir: Path,
    min_count: int = 3,
    min_absorption_ratio: float = 0.50,
) -> list[dict[str, Any]]:
    """Promote recurring ECL protocol confounders into planned Q1 diagnostic candidates."""
    rows = _load_unique_jsonl(EpistemicMemory(run_dir).ecl_path)
    grouped = _group_ecl_protocol_confounders(rows)
    promoted: list[dict[str, Any]] = []
    for h0_class in sorted(grouped):
        candidate = _evaluate_ecl_group(h0_class, grouped[h0_class], (min_count, min_absorption_ratio))
        if candidate is not None:
            promoted.append(candidate)
    return promoted


def _extract_fields_text(record: Mapping[str, Any], fields: Sequence[str]) -> str:
    return " ".join(str(record[name]) for name in fields if record.get(name))


def _is_disconfirmed_erl_record(row: Mapping[str, Any]) -> bool:
    state = str(row.get("gate_b_state") or "DISCONFIRMED").upper()
    return state == "DISCONFIRMED"


def _veto_against_erl(
    candidates: Sequence[dict[str, Any]],
    erl_records: Sequence[dict[str, Any]],
    veto_cosine: float,
) -> list[dict[str, Any]]:
    erl_texts = [_extract_fields_text(row, _ERL_TEXT_FIELDS) for row in erl_records if _is_disconfirmed_erl_record(row)]
    erl_texts = [text for text in erl_texts if text.strip()]
    if not erl_texts:
        return list(candidates)
    admitted: list[dict[str, Any]] = []
    for candidate in candidates:
        cand_text = _extract_fields_text(candidate, _CANDIDATE_TEXT_FIELDS)
        max_cos = max(
            (_sparse_cosine(*_build_tfidf_vectors([cand_text, erl_text])) for erl_text in erl_texts),
            default=0.0,
        )
        if max_cos < veto_cosine:
            admitted.append(candidate)
    return admitted


def _candidate_relevance_scores(candidates: Sequence[dict[str, Any]]) -> list[float]:
    raw = [float(cand.get("relevance_score", cand.get("score", 1.0))) for cand in candidates]
    peak = max(raw, default=0.0)
    return [val / peak for val in raw] if peak > 1.0 else raw


def _mmr_candidate_key(
    idx: int,
    vectors: Sequence[Mapping[str, float]],
    selected: Sequence[int],
    weighted_score: tuple[float, float],
) -> tuple[float, int]:
    score, mmr_lambda = weighted_score
    redundancy = max((_sparse_cosine(vectors[idx], vectors[sel]) for sel in selected), default=0.0)
    return (mmr_lambda * score - (1.0 - mmr_lambda) * redundancy, -idx)


def _mmr_select_indices(
    vectors: Sequence[Mapping[str, float]],
    scores: Sequence[float],
    cfg: ExtractInnovationConfig,
) -> list[int]:
    remaining = list(range(len(vectors)))
    selected: list[int] = []
    while remaining and len(selected) < cfg.max_candidates:
        if not selected:
            best = max(remaining, key=lambda idx: (scores[idx], -idx))
        else:
            best = max(remaining, key=lambda idx: _mmr_candidate_key(idx, vectors, selected, (scores[idx], cfg.mmr_lambda)))
        selected.append(best)
        remaining.remove(best)
    return selected


def select_diverse_extract_candidates(
    candidates: Sequence[dict[str, Any]],
    erl_records: Sequence[dict[str, Any]],
    cfg: ExtractInnovationConfig | None = None,
) -> list[dict[str, Any]]:
    """Apply ERL assumption-regime cosine veto followed by MMR diversity selection."""
    if not candidates:
        return []
    active_cfg = cfg or ExtractInnovationConfig()
    admitted = _veto_against_erl(candidates, erl_records, active_cfg.erl_veto_cosine)
    if not admitted:
        return []
    vectors = _build_tfidf_vectors([_extract_fields_text(cand, _CANDIDATE_TEXT_FIELDS) for cand in admitted])
    scores = _candidate_relevance_scores(admitted)
    return [admitted[idx] for idx in _mmr_select_indices(vectors, scores, active_cfg)]


def _mechanism_vector(text: str) -> dict[str, float]:
    normalized = unicodedata.normalize("NFKC", text).lower()
    counts = Counter(tok for tok in _TOKEN_RE.findall(normalized) if tok in _MECHANISM_TERMS)
    if not counts:
        return {}
    weighted = {term: 1.0 + math.log(tf) for term, tf in counts.items()}
    norm = math.sqrt(sum(weight * weight for weight in weighted.values()))
    return {term: weight / norm for term, weight in weighted.items()}


def _is_orthogonal_preset(preset: Mapping[str, Any], query_meta: tuple[str, str, int]) -> bool:
    canonical_venue, domain_key, cutoff_year = query_meta
    if int(preset["year"]) > cutoff_year:
        return False
    if normalize_venue_name(str(preset["venue"])).casefold() == canonical_venue:
        return False
    preset_domain = str(preset.get("domain") or "")
    return not (domain_key and preset_domain and preset_domain.casefold() == domain_key)


def _load_orthogonal_featured_papers(
    venue: str,
    domain: str,
    cutoff_year: int,
) -> list[tuple[str, int, str, dict[str, Any]]]:
    query_meta = (normalize_venue_name(venue).casefold(), domain.casefold(), cutoff_year)
    collected: list[tuple[str, int, str, dict[str, Any]]] = []
    for preset in list_presets():
        if not _is_orthogonal_preset(preset, query_meta):
            continue
        p_venue, p_year, p_domain = str(preset["venue"]), int(preset["year"]), str(preset.get("domain") or "")
        for paper in load_preset_papers(preset):
            if str(paper.get("tier") or "").lower() in FEATURED_TIERS:
                collected.append((p_venue, p_year, p_domain, paper))
    return collected


def _score_orthogonal_operator(
    query_vecs: tuple[Mapping[str, float], Mapping[str, float]],
    item_vecs: tuple[Mapping[str, float], Mapping[str, float]],
    item_meta: tuple[str, int, str, dict[str, Any]],
) -> dict[str, Any] | None:
    cos_topic = _sparse_cosine(query_vecs[0], item_vecs[0])
    cos_mech = _sparse_cosine(query_vecs[1], item_vecs[1])
    if not (cos_topic < _MAX_TOPIC_COS_ORTHOGONAL and cos_mech > _MIN_MECH_COS_ORTHOGONAL):
        return None
    venue, year, domain, paper = item_meta
    return {
        "paper_id": str(paper.get("id") or _peer_key(paper)), "title": str(paper.get("title") or ""),
        "venue": venue, "year": year, "domain": domain, "tier": str(paper.get("tier") or ""),
        "cos_topic": round(float(cos_topic), 6), "cos_mechanism": round(float(cos_mech), 6),
        "shared_mechanism_terms": sorted(set(query_vecs[1]) & set(item_vecs[1])),
    }


def _rank_orthogonal_operators(
    query_text: str,
    items: Sequence[tuple[str, int, str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    topic_vecs = _build_tfidf_vectors([query_text, *(_paper_text(item[3]) for item in items)])
    q_mech = _mechanism_vector(query_text)
    if not q_mech or not topic_vecs:
        return []
    operators: list[dict[str, Any]] = []
    for idx, item in enumerate(items, start=1):
        hit = _score_orthogonal_operator((topic_vecs[0], q_mech), (topic_vecs[idx], _mechanism_vector(_paper_text(item[3]))), item)
        if hit is not None:
            operators.append(hit)
    operators.sort(key=lambda row: (-row["cos_mechanism"], row["cos_topic"], row["paper_id"]))
    return operators[:_VAULT_TOP_OPERATORS]


def write_cross_subfield_operator_vault(
    query: ExtractQuery,
    run_dir: Path,
    cfg: ExtractInnovationConfig | None = None,
) -> int:
    """Scan orthogonal venues (year <= cutoff_year) and seal hits inside runtime/vault/."""
    del cfg
    preset = resolve_preset_without_future_leak(query.venue, query.cutoff_year)
    items = _load_orthogonal_featured_papers(query.venue, str(preset.get("domain") or ""), query.cutoff_year)
    query_text = f"{query.candidate_title} {query.topic_text}".strip()
    capped = _rank_orthogonal_operators(query_text, items)
    payload = {
        "schema_version": CROSS_SUBFIELD_SCHEMA, "query_venue": str(preset["venue"]),
        "cutoff_year": query.cutoff_year, "operator_count": len(capped), "operators": capped,
    }
    _atomic_write_private_json(run_dir / CROSS_SUBFIELD_VAULT_REL, payload)
    return len(capped)


def unseal_cross_subfield_operator_vault(run_dir: Path, fsm_state: FsmState) -> list[dict[str, Any]]:
    """Return sealed cross-subfield operator hints only at S9_5_M2M_PREP or later."""
    if fsm_state not in _VAULT_UNSEAL_STATES:
        raise IsolationViolationError(
            f"Cross-subfield operator vault cannot be unsealed at {fsm_state.value}; requires S9_5_M2M_PREP or later."
        )
    vault_path = run_dir / CROSS_SUBFIELD_VAULT_REL
    if not vault_path.is_file():
        return []
    payload = json.loads(vault_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != CROSS_SUBFIELD_SCHEMA:
        raise ContractError(f"Unexpected cross-subfield vault schema: {payload.get('schema_version')!r}.")
    return list(payload.get("operators") or ())


def _build_zeta_candidates(
    positive_terms: Sequence[tuple[str, float]],
    twins: Sequence[TopicalTwin],
    venue: str,
) -> list[dict[str, Any]]:
    max_zeta = max((score for _, score in positive_terms), default=1.0) or 1.0
    candidates: list[dict[str, Any]] = []
    for idx, (term, zeta_score) in enumerate(positive_terms):
        anchor_title = str(twins[idx % len(twins)].featured_paper.get("title") or "") if twins else venue
        candidates.append(
            {
                "candidate_id": f"zeta-{idx + 1}", "title": f"Contrastive factor: {term}",
                "summary": f"Test whether {term} explains Featured separation near {anchor_title}.",
                "assumption": term, "regime": venue, "origin": "contrastive_zeta_twin",
                "evidence_status": "planned", "relevance_score": round(float(zeta_score / max_zeta), 6),
            }
        )
    return candidates


def _retrieve_tier_neighbors(query: ExtractQuery, tiers: frozenset[str], top_k: int) -> list[dict[str, Any]]:
    _, matches = search_preset_peers(
        query.topic_text, query.venue, ref_year=query.cutoff_year, top_k=top_k,
        candidate_title=query.candidate_title, balanced_tiers=False, allowed_tiers=tiers,
    )
    return matches


def run_innovative_extract(
    query: ExtractQuery,
    run_dir: Path,
    cfg: ExtractInnovationConfig | None = None,
) -> ContrastiveExtractResult:
    """Execute zero-LLM S1 contrastive extraction with vault-sealed cross-subfield hints."""
    active_cfg = cfg or ExtractInnovationConfig()
    preset = resolve_preset_without_future_leak(query.venue, query.cutoff_year)
    venue, year = str(preset["venue"]), int(preset["year"])
    featured = _stamp_venue_year(_retrieve_tier_neighbors(query, FEATURED_TIERS, active_cfg.top_k_neighbors), venue, year)
    regular = _stamp_venue_year(_retrieve_tier_neighbors(query, REGULAR_TIERS, active_cfg.top_k_neighbors), venue, year)
    twins = tuple(pair_topical_twins(featured, regular, active_cfg))
    feat_texts = [_paper_text(t.featured_paper) for t in twins] or [_paper_text(p) for p in featured]
    reg_texts = [_paper_text(t.regular_peer) for t in twins] or [_paper_text(p) for p in regular]
    pos_zeta, neg_zeta = compute_dirichlet_log_odds(feat_texts, reg_texts, active_cfg)
    promoted_ecl = tuple(promote_ecl_confounders_to_q1(run_dir))
    pool = [*promoted_ecl, *_build_zeta_candidates(pos_zeta, twins, venue)]
    selected = tuple(select_diverse_extract_candidates(pool, _load_unique_jsonl(EpistemicMemory(run_dir).erl_path), active_cfg))
    return ContrastiveExtractResult(twins, pos_zeta, neg_zeta, promoted_ecl, selected, write_cross_subfield_operator_vault(query, run_dir, active_cfg))
