"""Experimental scale screen for reports only. Never used by a judge or calibrator."""

from __future__ import annotations

import re
from decimal import Decimal
from statistics import median
from typing import Any, Iterable

# Require an explicit unit. Keep dataset, task, training volume and model counts separate.
_WORDS = "one two three four five six seven eight nine ten eleven twelve".split()
_COUNT = re.compile(
    r"(?<![\w.,])(?P<number>\d{1,3}(?:,\d{3})+|\d{1,12}(?:\.\d{1,6})?|"
    + "|".join(_WORDS)
    + r")(?P<suffix>[kmb]?)\b[\s-]+"
    r"(?:(?:real-world|public|distinct|independent|training|pretraining|test|evaluation)\s+)?"
    r"(?P<unit>datasets?|tasks?|benchmarks?|environments?|queries|corpora|domains?|"
    r"tokens?|windows?|time points?|parameters?|models?|(?:[a-z]+-[a-z]+ )?forecasters?)\b(?!-)",
    re.I,
)
_EXCLUDE = re.compile(
    r"\b(?:baselines?|competitors?|prior work|previous work|future work|would|could|"
    r"proposed for|hypothetical|frozen|backbones?|instead of|versus|vs\.?|against|"
    r"existing|filtering|screened|reference model|models (?:range|span))\b", re.I
)
_GENERIC = set("a an and for in of on the to with using learning model models neural deep".split())


def _topics(dossier: dict) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", dossier.get("research_area", "").lower())) - _GENERIC


def _counts(dossier: dict, source: str) -> dict[str, int]:
    """Find positive quantities in the primary study description and corroborate in blind text."""
    route = dossier.get("routing_hypotheses") or dossier.get("routing") or {}
    if route.get("evidence_paradigm") not in {"empirical", "hybrid"}:
        return {}
    fields = [route.get("rationale", ""), dossier.get("paper_core_claim", "")]
    for claim in dossier.get("claims", []):
        # The scope field can enumerate all baseline sizes in a comparison table.
        fields.append(claim.get("statement", ""))
    source = " ".join(source.lower().split())
    quantities = set(re.findall(r"(?<![\w.])\d+(?:\.\d+)?[kmb]\b", source))
    counts: dict[str, int] = {}
    for field in fields:
        for part in re.split(r"(?<=[.!?;])\s+|\s+(?=(?:versus|against|vs\.)\s)", field, flags=re.I):
            if _EXCLUDE.search(part):
                continue
            for match in _COUNT.finditer(part):
                raw, suffix, unit = (s.lower() for s in match.groups())
                if raw in _WORDS and suffix:
                    continue
                if raw in _WORDS:
                    value = _WORDS.index(raw) + 1
                else:
                    value = Decimal(raw.replace(",", ""))
                is_model = unit.startswith("model") or "forecaster" in unit
                if suffix and (is_model or unit.startswith("parameter")):
                    # Parameter totals frequently appear as standalone table cells.
                    if raw + suffix not in quantities:
                        continue
                    unit = "parameters"
                elif is_model:  # A count of compared models may include baselines.
                    continue
                else:
                    phrase = re.escape(" ".join(match.group().lower().split()))
                    if not re.search(r"(?<![\w.,])" + phrase + r"\b(?!-)", source):
                        continue
                    if unit not in {"queries", "corpora"}:
                        unit = unit.rstrip("s") + "s"
                n = value * {"": 1, "k": 1_000, "m": 1_000_000, "b": 1_000_000_000}[suffix]
                if n > 0 and n == int(n):
                    counts[unit] = max(counts.get(unit, 0), int(n))
    return counts


def assess_scale(
    dossier: dict, source: str, peers: Iterable[tuple[dict, str]]
) -> dict[str, Any] | None:
    """Compare like units in related Stage 1 papers. Insufficient evidence is not Low."""
    target = _counts(dossier, source)
    topics = _topics(dossier)
    if not target or not topics:
        return None
    related = []
    for other, text in peers:
        terms = _topics(other)
        if topics == terms or len(topics & terms) >= 2:
            related.append(_counts(other, text))

    comparisons = {}
    levels = ("Low", "Moderate", "High")
    worst = 0
    for unit, value in target.items():
        values = [p[unit] for p in related if unit in p]
        if len(values) < 3:
            continue
        mid = median(values)
        # Provisional guardrails, not fitted probabilities or a measure of author intent.
        if value < min(values) and value * 4 <= mid:
            index = 2
        elif value * 2 <= mid:
            index = 1
        else:
            index = 0
        worst = max(worst, index)
        comparisons[unit] = {
            "candidate": value, "peer_count": len(values), "peer_median": mid,
            "peer_min": min(values), "level": levels[index],
        }
    if not comparisons:
        return None
    return {"basis": "experimental_scale_v1", "level": levels[worst], "comparisons": comparisons}


def warning_labels(warning: Any, *, zh: bool = False) -> tuple[str, str, str] | None:
    """Only fixed labels can be displayed, including when re-rendering external JSON."""
    names = {"Low": "低", "Moderate": "中", "High": "高"}
    level = warning.get("level") if isinstance(warning, dict) else None
    if not isinstance(level, str) or level not in names:
        return None
    if zh:
        return "过拟合预警", names[level], "仅依据实验规模 · 不影响评分"
    return "Overfitting warning", level, "Experimental scale only · Score unchanged"
