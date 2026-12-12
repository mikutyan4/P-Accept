"""Measure sensitivity to a disjoint oral panel without changing the fitted model.

Default mode replays the published numerical results without a model. Use
--dry-run to check the alternate panels, then --evaluate to run fresh duels.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from p_accept.adjusted import adjusted_probability
from p_accept.evaluators import CheckpointStore
from p_accept.oral import ORAL_K, closest_pool, eligible, evaluate_oral_pool

if __package__:
    from .astra_data import _margins, read
    from .fit_astra import ASTRA, OUT, PRIOR, cross_fit, fit, write_json
    from .run_astra import load_pool
else:
    from astra_data import _margins, read
    from fit_astra import ASTRA, OUT, PRIOR, cross_fit, fit, write_json
    from run_astra import load_pool


def repeat_panels(rows, folder, workers, dry_run):
    """Use the next relevant panel for every eligible draft, regardless of score or label."""
    refs = load_pool(folder, "oral")
    indices = {r["paper_id"]: i for i, r in enumerate(read(folder / "test.json"))}
    checkpoint = None if dry_run else CheckpointStore(folder / "astra_stability.jsonl")
    repeats = []
    for row in rows:
        if not eligible(row["positioning"]):
            continue
        pid = row["paper_id"]
        candidate, = load_pool(folder, "test", limit=1, offset=indices[pid])
        excluded = set(row["oral_ids"] + row["ref_ids"] + [pid])
        audit = closest_pool(candidate, [r for r in refs if r.paper_id not in excluded], k=ORAL_K)
        available = len(audit.valid_refs) == ORAL_K and not audit.low_relevance
        print(pid, "alternative panel" if available else "unavailable", audit.mean_topic_similarity, flush=True)
        if not available:
            repeats.append({"paper_id": pid, "status": "unavailable"})
            continue
        if dry_run:
            continue
        result = evaluate_oral_pool(candidate, audit, model=ASTRA, workers=workers, checkpoint=checkpoint)
        pw = result["pairwise"]
        if pw["model"] != ASTRA.replace("codex:", "codex-cli:") or pw["candidate_key"] != pid:
            raise ValueError(f"Unexpected judge or candidate for {pid}")
        repeats.append({
            "paper_id": pid, "status": "scored", "oral_ids": pw["anchor_keys"],
            "oral_margins": _margins(pw), "oral_raw": result["raw_score"],
        })
    return repeats


def assess_stability(rows, repeats, oral_ids):
    """Apply the identical out-of-fold profile to both panels, holding stage one fixed."""
    predictions = cross_fit(rows)
    gated = [r for r in predictions if r["gated"]]
    if [r["paper_id"] for r in repeats] != [r["paper_id"] for r in gated]:
        raise ValueError("Provide every eligible paper exactly once in manifest order.")
    profiles = {f: fit([r for r in predictions if r["fold"] != f]) for f in {r["fold"] for r in gated}}
    pairs = []
    for r, other in zip(gated, repeats):
        if other["status"] == "unavailable":
            continue
        ids = other["oral_ids"]
        if (
            other["status"] != "scored" or len(ids) != ORAL_K or len(set(ids)) != ORAL_K
            or not set(ids) <= oral_ids or set(ids) & set(r["ref_ids"] + r["oral_ids"] + [r["paper_id"]])
        ):
            raise ValueError("Alternate peers must be distinct, disjoint and oral.")
        margins = np.array(other["oral_margins"])
        if margins.shape != (ORAL_K, 2) or not np.isin(abs(margins), [1, 2, 3]).all():
            raise ValueError("Require both margins against each alternate peer.")
        raw = ((margins > 0).mean() + (margins.mean() + 3) / 6) / 2
        if not math.isclose(raw, other["oral_raw"], abs_tol=1e-8):
            raise ValueError("Alternate raw score and margins disagree.")
        profile = profiles[r["fold"]]
        q = profile.percentile(float(raw))
        _, p = adjusted_probability(r["p_single_shot"], PRIOR, profile=profile, quality=q)
        pairs.append([raw - r["oral_raw"], q - r["percentile_oof"], p - r["adjusted_oof"]])
    changes = {}
    if pairs:
        for key, col in zip(("oral_raw", "percentile_oof", "adjusted_oof"), np.abs(pairs).T):
            changes[key] = {name: float(fn(col)) for name, fn in (
                ("mean", np.mean), ("median", np.median), ("max", np.max)
            )}
    return {"eligible": len(gated), "paired": len(pairs), "absolute_change": changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=OUT / "iclr2025.json")
    parser.add_argument("--results", type=Path, default=OUT / "stability.json")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/astra"))
    parser.add_argument("--workers", type=int, default=6)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--evaluate", action="store_true", help="Make real GPT-6.3-Astra calls for eligible papers")
    args = parser.parse_args()
    data = read(args.features)
    if data["model"] != ASTRA:
        parser.error(f"Expected {ASTRA} evaluations")
    cohort = read(OUT / "cohort.json")
    oral_ids = {r["paper_id"] for r in cohort["oral"] if r["tier"] == "oral"}
    if args.dry_run or args.evaluate:
        for role in ("oral", "test"):
            local = read(args.data_dir / f"{role}.json")
            if [{k: r[k] for k in cohort[role][0]} for r in local] != cohort[role]:
                raise ValueError(f"Unexpected {role} manifest")
        repeats = repeat_panels(data["rows"], args.data_dir, args.workers, args.dry_run)
        if args.dry_run:
            return
    else:
        repeats = read(args.results)["rows"]
    summary = assess_stability(data["rows"], repeats, oral_ids)
    if args.evaluate:
        write_json(args.results, {"model": ASTRA, "summary": summary, "rows": repeats})
    print(summary)


if __name__ == "__main__":
    main()
