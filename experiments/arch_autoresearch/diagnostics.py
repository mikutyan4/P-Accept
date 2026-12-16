"""Turn ranked weaknesses into testable suggestions without copying reviewer prose."""

from __future__ import annotations

import re
from typing import Any

from p_accept.ranking import DIMENSIONS_V2

_SIGNALS = {
    "workload_coverage": r"\b(workloads?|benchmarks?|traces?|spec\s*cpu\w*|parsec)\b",
    "simulator_validity": r"\b(simulat\w*|cycle[- ]accurat\w*|gem5|champsim|sniper)\b",
    "hardware_cost": r"\b(rtl|synthesi[sz]\w*|area|power|energy|thermal\w*|ppa|timing closure)\b",
    "baseline_fairness": r"\b(baselines?|iso[- ]\w+|unfair comparisons?|apples[- ]to[- ]apples)\b",
}

# Only these keys enter the session. The templates describe a proposed test, never a result.
HYPOTHESES = {
    "workload_coverage": {
        "hypothesis": "The reported gains generalize beyond the current workload mix.",
        "test": "Hold out a workload family and report per-workload speedups, including regressions.",
    },
    "simulator_validity": {
        "hypothesis": "The speedup survives realistic timing and contention.",
        "test": "Validate cycle counts against hardware or RTL, then sweep memory latency and bandwidth.",
    },
    "hardware_cost": {
        "hypothesis": "The advantage survives implementation costs and thermal limits.",
        "test": "Synthesize both designs at one process corner. Compare area, timing and power at equal thermal limits.",
    },
    "baseline_fairness": {
        "hypothesis": "The design beats the strongest tuned baseline at equal resource budgets.",
        "test": "Match area, bandwidth and tuning effort, then report paired results on identical inputs.",
    },
    "novelty": {
        "hypothesis": "The new mechanism adds value beyond the closest prior design.",
        "test": "Add just that mechanism to the prior design and measure its marginal benefit.",
    },
    "methodology": {
        "hypothesis": "The result is robust to the most uncertain modeling assumption.",
        "test": "Sweep that assumption across a justified range and report where the conclusion changes.",
    },
    "experiments": {
        "hypothesis": "The proposed mechanism accounts for the observed improvement.",
        "test": "Disable it while holding the remaining design fixed and compare per-workload results.",
    },
    "clarity": {
        "hypothesis": "A reader can reproduce the headline result from the revised description.",
        "test": "Document the configuration and metric definition, then have a reader reconstruct one figure.",
    },
    "veto_resistance": {
        "hypothesis": "The central claim survives the strongest counterexample.",
        "test": "Exercise the suspected failure case and bound the claim to the range supported by evidence.",
    },
}


def diagnose(percentiles: dict[str, float], dossier: dict[str, Any]) -> tuple[str, list[str]]:
    """Keep the weakest ranked dimension separate from domain-specific signals."""
    dimensions = (dim for dim in DIMENSIONS_V2 if dim != "overall")
    weakest = min(dimensions, key=percentiles.__getitem__)
    gaps = dossier.get("key_weaknesses_and_gaps") or []
    if dossier.get("fatal_flaw_severity") in {"major", "fatal"}:
        gaps = [dossier.get("fatal_flaw_reason"), *gaps]

    findings = []
    for gap in gaps:
        if not isinstance(gap, str):
            continue
        for aspect, pattern in _SIGNALS.items():
            if aspect not in findings and re.search(pattern, gap, re.IGNORECASE):
                findings.append(aspect)
    return weakest, findings or [weakest]
