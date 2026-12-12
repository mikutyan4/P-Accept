"""Post-calibration of the probability of one real committee decision.

All inputs are downstream of the original positioning and veto checks. We
never reinterpret the de-noised merit estimate as a committee probability.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from scipy.special import expit, logit

from p_accept import RESOURCE_ROOT
from p_accept.calibration import POSITIONING_TIERS
from p_accept.oral import eligible

ASTRA = "codex:gpt-6.3-astra"
ASTRA_PROFILE = RESOURCE_ROOT / "configs" / "adjusted_codex_gpt-6.3-astra.json"
ACCEPT_LIFT = next(t["min_llr"] for t in POSITIONING_TIERS if t["key"] == "accept")
STRONG_LIFT = next(t["min_llr"] for t in POSITIONING_TIERS if t["key"] == "strong_accept")
# Two tier widths bound the extrapolation beyond observed accepted peers.
HEADROOM = 2 * (STRONG_LIFT - ACCEPT_LIFT)


@dataclass(frozen=True)
class AcceptanceProfile:
    model: str
    intercept: float
    slope: float
    n_decisions: int
    n_accepted: int
    # (raw oral score, probability mass among accepted controls), in ascending order
    accepted_distribution: list[list[float]]

    def __post_init__(self) -> None:
        if not math.isfinite(self.intercept) or not (0 < self.slope < math.inf):
            raise ValueError("The calibration must be finite and increasing.")
        if not 0 < self.n_accepted < self.n_decisions:
            raise ValueError("Both accepted and rejected control papers are required.")
        mass, previous = 0.0, -1.0
        for score, weight in self.accepted_distribution:
            if not (0 <= score <= 1 and previous < score and 0 < weight <= 1):
                raise ValueError("Invalid accepted-paper reference distribution.")
            previous = score
            mass += weight
        if not math.isclose(mass, 1.0, abs_tol=1e-8):
            raise ValueError("Accepted-paper weights must sum to one.")

    def percentile(self, raw: float) -> float:
        """Weighted midrank with a half observation in each tail for small samples."""
        if not 0 <= raw <= 1:
            raise ValueError("Oral score outside [0, 1].")
        x = round(raw, 8)
        rank = sum(weight * (0.5 if score == x else 1.0)
                   for score, weight in self.accepted_distribution if score <= x)
        return (self.n_accepted * rank + 0.5) / (self.n_accepted + 1)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> AcceptanceProfile:
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def profile_for_run(args: Any, payload: dict[str, Any]) -> AcceptanceProfile | None:
    """Do not silently reuse the Astra fit for another model or a custom score."""
    model = args.model.replace("codex-cli:", "codex:", 1)
    receipt = payload["protocol_audit"]
    evaluator = ASTRA.replace("codex:", "codex-cli:")
    if (
        model != ASTRA or getattr(args, "ensemble_model", None)
        or getattr(args, "weights", None) or getattr(args, "pairwise_weights", None)
        # The legacy CLI falls back to its listwise weights if the pairwise
        # weight file is missing. Check the actual run, not just the options.
        or payload["calibration"].get("alpha_pw") != 0.35
        or payload["ranking"].get("model") != evaluator
        or payload.get("pairwise", {}).get("model") != evaluator
        or getattr(args, "max_chars", None) not in (None, 70_000)
        or receipt.get("k_refs") != 10 or receipt.get("permutations") != 3
        or not all(receipt.get(k) for k in (
            "compliant", "vision", "independent_dims", "pairwise",
            "bidirectional_pairwise", "blinding_audit_passed", "noise_scaling",
        ))
        or not ASTRA_PROFILE.exists()
    ):
        return None
    profile = AcceptanceProfile.load(ASTRA_PROFILE)
    if profile.model != model:
        raise ValueError("Unexpected model in the acceptance calibration file.")
    return profile


def adjusted_probability(
    p_single_shot: float,
    prior: float,
    *,
    quality: float | None,
    profile: AcceptanceProfile | None = None,
) -> tuple[float, float]:
    """Return first-only and adjusted single-committee probabilities, respectively.

    With a panel, only the positive excess over the Accept threshold changes.
    The extra lift is continuous at the boundary, increases in both scores and
    has slope at most that of stage one. Saturating the excess leaves room for
    disagreement among committees even after a sweep against the first pool.
    """
    if not 0 < prior < 1 or not 0 <= p_single_shot <= 1:
        raise ValueError("Invalid committee probability or venue rate.")
    if quality is not None and not 0 <= quality <= 1:
        raise ValueError("Invalid oral standing.")
    base = float(logit(prior))
    z = float(logit(min(max(p_single_shot, 1e-12), 1 - 1e-12))) - base
    intercept, slope = (profile.intercept, profile.slope) if profile else (0.0, 1.0)
    first = float(expit(base + intercept + slope * z)) if profile else p_single_shot
    if quality is None or z <= ACCEPT_LIFT:
        return first, first
    delta = z - ACCEPT_LIFT
    bounded = HEADROOM * delta / (HEADROOM + delta)
    extra = bounded * (0.2 + 0.8 * quality)
    return first, float(expit(base + intercept + slope * (ACCEPT_LIFT + extra)))


def apply_adjustment(
    calibration: dict[str, Any],
    oral: dict[str, Any],
    profile: AcceptanceProfile | None,
) -> None:
    """Append fields without overwriting original scores, intervals or verdict."""
    quality = None
    if eligible(calibration["positioning"]) and oral["status"] == "scored":
        raw = float(oral["raw_score"])
        quality = profile.percentile(raw) if profile else raw
        oral["accepted_percentile"] = quality if profile else None
    first, adjusted = adjusted_probability(
        calibration["p_single_shot"], calibration["venue_accept_rate"],
        quality=quality, profile=profile,
    )
    method = "first_only"
    if quality is not None:
        method = "accepted_midrank" if profile else "raw_oral"
    calibration.update(
        p_first_committee=first,
        p_accept_adjusted=adjusted,
        adjustment={
            "model": profile.model if profile else None,
            "experimental": profile is not None or quality is not None,
            "n_decisions": profile.n_decisions if profile else 0,
            "n_accepted": profile.n_accepted if profile else 0,
            "oral_used": quality is not None,
            "method": method,
        },
    )
