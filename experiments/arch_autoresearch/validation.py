"""Select revisions on development peers and measure paired changes on held-out peers."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from .pools import peer_keys, split_pool
from .schema import _validate_probability, load_arch_venues

Revision = TypeVar("Revision")
Report = dict[str, Any]


@dataclass(frozen=True)
class _Score:
    p_accept: float
    overall: float
    settings: dict
    peers: frozenset[str]
    identities: frozenset[tuple[str, str]]
    candidate_sha256: str | None = field(repr=False)

    def candidate_id(self, pool: str, iteration: int) -> str:
        """Require a full file digest only when pairing a development and held-out score."""
        digest = self.candidate_sha256
        context = f"candidate_sha256 in {pool} report for iteration {iteration}"
        if digest is None or digest == "":
            raise ValueError(f"Missing {context}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise ValueError(f"Invalid {context}, expected 64 hexadecimal digits")
        return digest.lower()


def _settings(report: Report) -> dict:
    audit = report["protocol_audit"]
    calibration = report["calibration"]
    factors = ("venue_accept_rate", "venue_noise_gamma", "recency_logit_offset", "alpha_pw")
    return {
        "venue": report["venue"],
        "year": report["year"],
        "model": report["ranking"]["model"],
        **{k: audit[k] for k in ("ref_year", "pipeline", "permutations", "vision", "k_refs")},
        **{k: calibration.get(k) for k in factors},
    }


def _score(report: Report) -> _Score:
    """Extract only the measurements and comparison controls from a P-Accept report."""
    audit = report["protocol_audit"]
    if not (audit["compliant"] and audit["blinding_audit_passed"] and audit["offline_isolated"]):
        raise ValueError("Validation requires standard, blind, offline evaluations")
    peers = audit["references"]
    hashes = frozenset(peer["sha256_short"] for peer in peers)
    if len(hashes) != len(peers) or len(hashes) != audit["k_refs"] or not all(hashes):
        raise ValueError("Missing or repeated Stage 1 peer hashes")
    top = report.get("oral_comparison") or {}
    top_peers = top["references"] if top.get("status") == "scored" else []
    identities = set()
    for peer in peers + top_peers:
        identities.update(peer_keys(peer["sha256_short"], peer))

    p_accept = float(report["calibration"]["p_accept"])
    overall = float(report["ranking"]["dim_percentiles"]["overall"])
    _validate_probability(p_accept, "p_accept")
    _validate_probability(overall, "overall")
    return _Score(
        p_accept=p_accept,
        overall=overall,
        settings=_settings(report),
        peers=hashes,
        identities=frozenset(identities),
        candidate_sha256=report.get("candidate_sha256"),
    )


def _check_pool(scores: Sequence[_Score]) -> None:
    first = scores[0]
    if any(s.settings != first.settings or s.peers != first.peers for s in scores[1:]):
        raise ValueError("Comparisons within a pool require fixed peers and evaluator settings")


def _changes(before: _Score, after: _Score) -> dict[str, float]:
    return {"p_accept": after.p_accept - before.p_accept, "overall": after.overall - before.overall}


def compare_revisions(
    revisions: Sequence[Revision],
    development: Callable[[Revision], Report],
    heldout: Callable[[Revision], Report] | None = None,
) -> dict:
    """Evaluate an ordered series. With no held-out reader, only plan the final pair."""
    if len(revisions) < 2:
        raise ValueError("Supply the original manuscript and at least one revision")
    dev = [_score(development(revision)) for revision in revisions]
    _check_pool(dev)
    if dev[0].settings["venue"] not in load_arch_venues():
        raise ValueError("Expected an architecture or EDA venue")

    # Always compare a revision to the original, including when every revision regressed.
    best = max(range(1, len(dev)), key=lambda i: (dev[i].p_accept, i))
    result: dict[str, Any] = {
        "iterations": len(dev),
        "selected_iteration": best + 1,
    }
    if heldout is not None:
        # Validate both development identities before opening either held-out report.
        expected = [(i, dev[i].candidate_id("development", i + 1)) for i in (0, best)]
        pair = []
        for i, digest in expected:
            score = _score(heldout(revisions[i]))
            if score.candidate_id("heldout", i + 1) != digest:
                raise ValueError(f"Candidate SHA-256 mismatch between pools for iteration {i + 1}")
            pair.append(score)
        _check_pool(pair)
        if pair[0].settings != dev[0].settings:
            raise ValueError("Keep evaluation settings fixed across development and held-out pools")
        seen = set().union(*(score.identities for score in dev))
        if any(seen.intersection(score.identities) for score in pair):
            raise ValueError("Development and held-out peers overlap")
        result["heldout_delta"] = _changes(*pair)
    result["development_delta"] = _changes(dev[0], dev[best])
    return result


def paired_summary(deltas: Sequence[float]) -> dict:
    """Resample manuscripts, keeping each original and selected revision together."""
    if not deltas:
        raise ValueError("At least one paired change is required")
    values = np.asarray(deltas, dtype=float)
    interval = None
    if len(values) > 1:
        rng = np.random.default_rng(42)
        draws = rng.choice(values, size=(2000, len(values)))
        interval = np.quantile(draws.mean(axis=1), [0.025, 0.975]).tolist()
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "mean_ci95": interval,
        "improved": int((values > 0).sum()),
        "unchanged": int((values == 0).sum()),
        "regressed": int((values < 0).sum()),
    }


def analyze(manifest: Path, *, plan: bool = False) -> dict:
    """Replay existing reports locally. Never invoke an evaluator or download papers."""
    cases = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(cases, dict) or not cases:
        raise ValueError("The study needs at least one manuscript")

    def read(path: str) -> Report:
        return json.loads((manifest.parent / path).read_text(encoding="utf-8"))

    results = {}
    for case_id, revisions in cases.items():
        try:
            results[case_id] = compare_revisions(
                revisions,
                lambda item: read(item["development"]),
                None if plan else lambda item: read(item["heldout"]),
            )
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"Manuscript {case_id}: {exc}") from exc
    output = {"n_manuscripts": len(results), "manuscripts": results}
    if not plan:
        output["paired_changes"] = {
            pool: {
                metric: paired_summary([r[pool][metric] for r in results.values()])
                for metric in ("p_accept", "overall")
            }
            for pool in ("development_delta", "heldout_delta")
        }
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.arch_autoresearch.validation", description=__doc__
    )
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("split", help="Create disjoint local reference folders")
    split.add_argument("source", type=Path)
    split.add_argument("destination", type=Path)
    split.add_argument("--seed", type=int, default=42)
    compare = commands.add_parser("compare", help="Analyze a batch of local reports")
    compare.add_argument("manifest", type=Path)
    compare.add_argument(
        "--plan", action="store_true", help="Select revisions without opening held-out reports"
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "split":
            split_pool(args.source, args.destination, seed=args.seed)
            return
        result = analyze(args.manifest, plan=args.plan)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
