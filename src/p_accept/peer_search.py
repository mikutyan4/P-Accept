"""Offline retrieval by topic, approach and evaluation setting.

The shipped ICLR indexes contain unordered term IDs for three parts of each
abstract and a low-rank term projection. They contain no reviews or decisions.
The lexical scorer works on other catalogs and local PDFs without an index.
"""
from __future__ import annotations

from collections import Counter
from enum import IntEnum
from functools import lru_cache
from pathlib import Path
import re
import unicodedata

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize

_WORD = re.compile(r"[^\W_]+")
_METHOD = re.compile(
    r"\b(?:we (?:introduce|propose|present|develop|design|derive|formulate)|"
    r"our (?:approach|method|model|framework|algorithm)|to (?:address|overcome|tackle))\b", re.I)
_EVALUATION = re.compile(
    r"\b(?:benchmarks?|experiments?|datasets?|evaluat\w+|empirical\w*|outperform\w*|"
    r"accuracy|ablation\w*|results? (?:show|demonstrate)|compared (?:to|with))\b", re.I)
_STOP = ENGLISH_STOP_WORDS | {"paper", "propose", "proposed", "introduce", "demonstrate", "show"}


class Contribution(IntEnum):
    """Stable byte codes in the offline search index. Never passed to reviewers."""

    UNKNOWN = 0
    THEORY = 1
    METHOD = 2
    HYBRID = 3


# Require a claim about this work. Background citations, "learning theory" as a
# subject, and mentions of experiments alone do not identify a contribution.
_PROOF = re.compile(
    r"\b(?:we (?:also |further |first |formally |rigorously )?(?:prove|disprove|theoretically (?:show|establish))"
    r"|(?:we |this (?:work|paper) |our (?:analysis|results?) )"
    r"(?:(?:also|further|then) )?(?:deriv\w*|establish\w*|provid\w*|characteriz\w*|obtain\w*|show\w*|giv\w*|present\w*|propos\w*)"
    r"[^.!?]{0,155}\b(?:bounds?|theorems?|proofs?|impossibility|sample complexity|"
    r"convergence rates?|minimax rates?|(?:theoretical|uniform|formal|convergence|performance) guarantees?|"
    r"(?:necessary|sufficient|sample.size) conditions?|(?:exact|closed.form) (?:expressions?|formulas?)|"
    r"(?:rigorous|theoretical|finite.sample|non.asymptotic) (?:analysis|characterization))"
    r"|our (?:new |matching |tight )*(?:lower|upper) bounds?"
    r"|(?:our|the proposed) (?:method|algorithm) (?:provably|is guaranteed to)"
    r"|(?:and|also) prove (?:that|a|an|its|their|our))\b", re.I)
_FORMAL_TITLE = re.compile(
    r"\b(?:(?:tight|upper|lower|regret|generalization|convergence|error|risk) bounds?"
    r"|minimax (?:optimality|rates?)|impossibility|sample complexity|provably|theorems?"
    r"|theoretical (?:analysis|guarantees)|convergence (?:of|rates?))\b", re.I)
_INVENTION = re.compile(
    r"\b(?:we (?:also |further |then |first )?(?:introduce|propose|present|develop|design|construct)"
    r"|this (?:paper|work) (?:introduces|proposes|presents|develops))\b"
    r"[^.!?]{0,135}\b(?:algorithms?|architectures?|methods?|approach|optimizer|strategy|"
    r"models?|framework|pipelines?|techniques?|training scheme|loss function|networks?|mechanism)\b", re.I)
_IMPLEMENTATION = re.compile(
    r"\b(?:our (?:method|model|algorithm|approach|framework|architecture)|"
    r"(?:we |this paper )(?:introduce|propose|present|develop|design)\b[^.!?]{0,60})"
    r"[^.!?]{0,100}\b(?:achiev\w+|outperform\w*|surpass\w*|improv\w+|reduc\w+)\b", re.I)
_TESTED = re.compile(
    r"\b(?:experiments?|benchmarks?|datasets?|ablations?|empirically|outperform\w*|"
    r"state.of.the.art|accuracy|we evaluate|empirical results)\b", re.I)

_BENCH_AREA = re.compile(r"\bdatasets?\s+and\s+benchmarks?\b", re.I)
_NON_BENCH_DATASET_TOPIC = re.compile(
    r"\bdatasets?\s+(?:distillation|condensation|pruning|selection|compression|shift|bias|memorization|"
    r"watermark\w*|poison\w*|unlearning|attribution|valuation|cleaning|augmentation|synthesis|generation)\b",
    re.I,
)
_BENCH_TITLE_STRONG = re.compile(
    r"(?:^|[\s:(])(?:[A-Za-z0-9α-ωΑ-Ω$\\{}^_-]{2,24}(?:-?Bench(?:mark)?|Arena)\b"
    r"|(?:A |An |The )?(?:[\w-]+\s+){0,3}(?:Benchmark(?:ing)?|Evaluation (?:Suite|Benchmark|Framework|Platform)|Testbed)\b"
    r"|Benchmarking\b"
    r"|Stress-Testing\b[^:]{0,60}\bModels?\b)",
    re.I,
)
_BENCH_TITLE_ON_GUARD = re.compile(
    r"\b(?:on|for|across|beyond|in|from|via|using|with)\s+(?:the\s+)?[A-Za-z0-9-]{2,24}(?:-?Bench(?:mark)?|Arena)\b",
    re.I,
)
_BENCH_TITLE_DATASET = re.compile(
    r"(?::\s*(?:A |An |The )?(?:[\w-]+\s+){0,5}(?:Dataset|Benchmark|Corpus|Suite|Exam|Arena)\b"
    r"|\b(?:A |An )?(?:New |Large-Scale |Comprehensive |Multimodal |Synthetic |Open )?(?:[\w-]+\s+){0,2}(?:Dataset|Benchmark|Corpus)\s+for\b)",
    re.I,
)
_BENCH_ABSTRACT_CLAIM = re.compile(
    r"(?:\b(?:we\s+(?:also\s+|first\s+|here\s+|hereby\s+)?(?:introduce|present|propose|construct|build|release|curate|create|develop|establish)"
    r"|this\s+(?:paper|work)\s+(?:introduces|presents|proposes|constructs|releases|curates|establishes)"
    r"|we\s+fill\s+this\s+gap\s+with"
    r"|(?:and|also)\s+(?:introduce|present|release|curate|construct))\s+)"
    r"(?:(?:the\s+)?[A-Z][A-Za-z0-9$\\{}^_-]*(?:\s+[A-Z0-9][A-Za-z0-9$\\{}^_-]*){0,5}(?:\s*\([A-Za-z0-9-]{2,16}\))?\s*,\s*)?"
    r"(?:a|an|the|our)?\s*(?:new\s+|first\s+|largest\s+|publicly\s+available\s+|large-scale\s+|comprehensive\s+|open\s+|standardized\s+|unified\s+|synthetic\s+|challenging\s+|multimodal\s+|diverse\s+|realistic\s+)*"
    r"(?:[\w-]+\s+){0,4}"
    r"(?:benchmark(?:ing)?(?:\s+(?:suite|framework|dataset|platform))?|dataset|evaluation\s+(?:suite|benchmark|framework|platform)|testbed|arena|corpus|exam)\b",
    re.I,
)
_BENCH_ABSTRACT_NAMED = re.compile(
    r"\b(?:we\s+(?:also\s+|first\s+|here\s+)?(?:introduce|present|propose|release|construct)|(?:and|also)\s+(?:introduce|present|release))\s+"
    r"[A-Za-z0-9α-ωΑ-Ω$\\{}^_-]{2,24}(?:-?Bench(?:mark)?|Arena)\b",
    re.I,
)
# Distinguish primary benchmark papers from method papers that introduce a secondary test suite for their own model.
_PRIMARY_METHOD_WIN = re.compile(
    r"\b(?:we\s+(?:propose|introduce|present|develop|adapt|design)\s+(?:a\s+|an\s+|the\s+)?[^.!?]{0,80}\b(?:model|method|algorithm|framework|architecture|predictor|reinforcement learning framework)\b"
    r"[^.!?]{0,220}?\b(?:outperform\w*|improv\w+\s+on\s+the\s+strongest|state-of-the-art|surpass\w*)\b"
    r"|we\s+further\s+propose\s+[A-Z][A-Za-z0-9-]+\s*,\s*(?:a|an)\s+[^.!?]{0,60}\b(?:method|model|framework|algorithm|approach)\b"
    r"|our\s+(?:model|method|algorithm)\s+(?:reaches|achieves|outperforms|improves\s+on))",
    re.I,
)


def _has_benchmark_title(title: str) -> bool:
    if not title or _NON_BENCH_DATASET_TOPIC.search(title):
        return False
    if _BENCH_TITLE_DATASET.search(title):
        return True
    match = _BENCH_TITLE_STRONG.search(title)
    if not match:
        return False
    return not _BENCH_TITLE_ON_GUARD.search(title) or ":" in title[:match.end() + 2] or match.start() < 3


def _has_benchmark_abstract(abstract: str) -> bool:
    text = " ".join(abstract[:3000].split())
    if not text:
        return False
    claimed = bool(_BENCH_ABSTRACT_NAMED.search(text)) or any(
        not _NON_BENCH_DATASET_TOPIC.search(text[m.start():m.end() + 24])
        for m in _BENCH_ABSTRACT_CLAIM.finditer(text)
    )
    return claimed and not _PRIMARY_METHOD_WIN.search(text)


def is_benchmark_paper(title: str, abstract: str = "", area: str = "") -> bool:
    """Identify papers whose primary contribution is a benchmark, dataset, or evaluation suite."""
    if area and _BENCH_AREA.search(area):
        return True
    return _has_benchmark_title(title) or _has_benchmark_abstract(abstract)


def benchmark_mismatch_flags(
    query_title: str, query_abstract: str, peer_specs: list[tuple[str, str, str]]
) -> list[bool]:
    """Flag peers whose benchmark/non-benchmark class disagrees with the query."""
    query_is_benchmark = is_benchmark_paper(query_title, query_abstract)
    return [is_benchmark_paper(title, abstract, area) != query_is_benchmark for title, abstract, area in peer_specs]


def contribution_type(title: str, abstract: str) -> Contribution:
    """Identify strong signals only. A paper can contribute both a method and a proof."""
    text = " ".join(abstract[:3000].split())
    formal = _PROOF.search(text) or _FORMAL_TITLE.search(title)
    method = (_INVENTION.search(text) or _IMPLEMENTATION.search(text)) and _TESTED.search(text)
    if formal:
        return Contribution.HYBRID if method else Contribution.THEORY
    return Contribution.METHOD if method else Contribution.UNKNOWN


def contribution_weights(query: Contribution, peers: np.ndarray) -> np.ndarray:
    """Discount conflicting evidence without creating relevance or dropping scarce peers."""
    if query not in (Contribution.THEORY, Contribution.METHOD):
        return np.ones(len(peers), dtype=np.float32)
    opposite = Contribution.METHOD if query == Contribution.THEORY else Contribution.THEORY
    return np.where(peers == opposite, 0.5, 1.0).astype(np.float32)


def terms(text: str) -> list[str]:
    words = _WORD.findall(unicodedata.normalize("NFKC", text).casefold())
    return [w for w in words if len(w) > 1 and not w.isdecimal() and w not in _STOP]


def facets(text: str) -> tuple[str, str, str]:
    """Assign sentences by cues. Omit missing evidence instead of inventing a match."""
    problem, method, evidence = [], [], []
    for sentence in re.split(r"(?<=[.!?])\s+", text[:3000].strip()):
        if _METHOD.search(sentence):
            method.append(sentence)
        elif _EVALUATION.search(sentence):
            evidence.append(sentence)
        elif method:
            method.append(sentence)
        else:
            problem.append(sentence)
    return " ".join(problem), " ".join(method), " ".join(evidence)


def _phrases(text: str) -> list[str]:
    words = terms(text)
    return words + [a + " " + b for a, b in zip(words, words[1:])]


def _features(title: str, keywords: str, area: str, body: list[str]) -> Counter:
    # Boost title occurrences. Never create bigrams between unordered abstract terms.
    return Counter(_phrases(title) * 3 + _phrases(keywords) * 2 + terms(area) + body)


def _counts(rows: list[Counter], vocabulary: dict[str, int]) -> sparse.csr_matrix:
    values, indices, ptr = [], [], [0]
    for row in rows:
        for word, count in row.items():
            if word in vocabulary:
                values.append(count)
                indices.append(vocabulary[word])
        ptr.append(len(values))
    return sparse.csr_matrix((values, indices, ptr), shape=(len(rows), len(vocabulary)), dtype=np.float32)


def _bm25(rows: list[Counter]):
    vocab = dict.fromkeys(word for row in rows for word in row)
    vocab = {word: i for i, word in enumerate(vocab)}
    matrix = _counts(rows, vocab)
    if not vocab:
        return vocab, matrix
    length = np.asarray(matrix.sum(axis=1)).ravel()
    df = np.bincount(matrix.indices, minlength=len(vocab))
    idf = np.log((len(rows) + 1) / (df + 0.5))
    # BM25 term saturation with mild length normalization for sparse catalog metadata.
    penalty = 1.2 * (0.5 + 0.5 * length / length.mean())
    matrix.data *= 2.2 / (matrix.data + np.repeat(penalty, np.diff(matrix.indptr)))
    matrix.data *= idf[matrix.indices]
    return vocab, matrix


def _project(rows, vocab, basis):
    counts = _counts(rows, vocab)
    counts.data = np.log1p(counts.data)
    return normalize(counts @ basis)


def _unit(scores):
    peak = float(scores.max(initial=0))
    return np.maximum(scores, 0) / peak if peak > 0 else np.zeros_like(scores)


class PeerIndex:
    """Only publication metadata and abstract features enter retrieval."""

    def __init__(self, records, index_path: Path | None = None):
        self.vectors = None
        self.contributions = None
        extra = [[] for _ in records]
        if index_path is not None:
            with np.load(index_path, allow_pickle=False) as index:
                if index["ids"].tolist() != [row[0] for row in records]:
                    raise ValueError("Peer index does not match the preset. Rebuild the search index.")
                if "contribution" in index:
                    kinds = index["contribution"]
                    if (kinds.shape != (len(records),) or kinds.dtype != np.uint8
                            or np.any(kinds > Contribution.HYBRID)):
                        raise ValueError("Invalid contribution codes in the peer index.")
                    self.contributions = kinds
                words = index["terms"].tolist()
                self.vocab = {term: i for i, term in enumerate(words)}
                self.basis = np.zeros((len(words), int(index["dimensions"])), dtype=np.float32)
                np.put_along_axis(self.basis, index["axes"], index["values"].astype(np.float32), axis=1)
                self.basis *= index["scale"][:, None]
                vectors = []
                for facet in ("problem", "method", "evaluation"):
                    bags = [[words[i] for i in row if i >= 0] for row in index[facet].tolist()]
                    for body, bag in zip(extra, bags):
                        body.extend(bag)
                    vectors.append(_project([Counter(bag) for bag in bags], self.vocab, self.basis))
                self.vectors = vectors
        if self.contributions is None:
            self.contributions = np.array([contribution_type(t, a) for _, t, _, _, a in records], dtype=np.uint8)
        rows = [_features(title, keywords, area, body or terms(abstract))
                for (_, title, keywords, area, abstract), body in zip(records, extra)]
        self.words, self.matrix = _bm25(rows)

    def score(self, title: str, abstract: str) -> np.ndarray:
        scores = self.topic_scores(title, abstract)
        return scores * contribution_weights(contribution_type(title, abstract), self.contributions)

    def topic_scores(self, title: str, abstract: str) -> np.ndarray:
        query = Counter(_phrases(title) * 3 + _phrases(abstract[:3000]))
        weights = _counts([query], self.words)
        weights.data = np.log1p(weights.data)
        lexical = _unit((self.matrix @ weights.T).toarray().ravel())
        if self.vectors is None:
            return lexical

        problem, method, evidence = facets(abstract)
        parts = [Counter(terms(title) * 2 + terms(problem)), Counter(terms(method)), Counter(terms(evidence))]
        projected = _project(parts, self.vocab, self.basis)
        semantic = np.zeros_like(lexical)
        weight = 0.0
        for share, docs, q in zip((0.55, 0.30, 0.15), self.vectors, projected):
            if np.any(q):
                semantic += share * np.maximum(0, np.einsum("ij,j->i", docs, q))
                weight += share
        if weight == 0:
            return lexical
        return np.clip(0.60 * lexical + 0.40 * semantic / weight, 0, 1)


@lru_cache(maxsize=2)
def _catalog_index(records, path, stamp):
    return PeerIndex(records, path)


def catalog_scores(papers, title: str, abstract: str, path: Path | None = None):
    def record(p):
        tags = p.get("keywords") or ""
        if isinstance(tags, list):
            tags = " ".join(tags)
        return (p.get("id"), p.get("title") or "", tags, p.get("area") or "", p.get("abstract") or "")
    rows = tuple(record(p) for p in papers)
    index = _catalog_index(rows, path, path.stat().st_mtime_ns if path else None)
    return index.score(title, abstract)


def local_scores(title: str, abstract: str, peers: list[tuple[str, str]]) -> np.ndarray:
    """Never cache private queries or local manuscripts."""
    rows = [(None, t, "", "", body[:3000]) for t, body in peers]
    return PeerIndex(rows).score(title, abstract)
