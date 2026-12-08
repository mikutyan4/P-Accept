"""Experiment 4: Zero-Shot Cross-Domain Validation on Non-OpenReview Computer Architecture Venues.

Evaluates whether P-Accept—using the EXACT OpenReview-fitted calibration model with ZERO
architecture retraining and each venue's historical acceptance rate prior pi_v—cleanly
separates Best Papers from Regular Accepted Papers across:
  - ISCA 2025 (refs: ISCA 2024) & ISCA 2026 (refs: ISCA 2025)
  - ASPLOS 2025 (refs: ASPLOS 2024) & ASPLOS 2026 (refs: ASPLOS 2025)
  - MICRO 2025 (refs: MICRO 2024)
  - HPCA 2026 (refs: HPCA 2025)
Also runs naive absolute rubric scoring on the exact same blind architecture papers
for direct head-to-head comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

from p_accept.calibration import FEATURE_COLUMNS, PriorAdjustedCalibrator, bootstrap_ci
from p_accept.cli import lookup_venue_accept_rate
from p_accept.dossier import TechnicalDossier, extract_dossier
from p_accept.evaluators import CheckpointStore, create_evaluator
from p_accept.fetchers.datasets import select_reference_pool
from p_accept.ranking import DIMENSIONS, evaluate_naive_absolute, run_comparative_ranking

ROOT = Path(__file__).resolve().parents[1]
ARCH_DATA_PATH = ROOT / "data" / "processed" / "arch_validation.json"
DEFAULT_WEIGHTS = ROOT / "configs" / "calibration_weights.json"
OUT_DIR = ROOT / "results"


def run_for_model(
    model_spec: str,
    arch_data: dict[str, Any],
    calibrator: PriorAdjustedCalibrator,
    *,
    k_refs: int = 10,
    n_perm: int = 3,
    max_workers: int = 10,
) -> dict[str, Any]:
    safe_tag = model_spec.replace(":", "_").replace("/", "_")
    ckpt_dossier = CheckpointStore(ROOT / "results" / "raw_evals" / f"arch_dossiers_{safe_tag}.jsonl")
    ckpt_rank = CheckpointStore(ROOT / "results" / "raw_evals" / f"arch_ranking_{safe_tag}.jsonl")
    ckpt_naive = CheckpointStore(ROOT / "results" / "raw_evals" / f"arch_naive_{safe_tag}.jsonl")

    evaluator = create_evaluator(model_spec)
    papers = arch_data["papers"]

    # Step 1: Extract blind Stage A dossiers for all unique architecture papers (candidates + refs)
    all_pids = sorted(papers.keys())
    print(f"[{model_spec}] Stage A: Extracting blind dossiers for {len(all_pids)} architecture papers...")
    dossiers: dict[str, TechnicalDossier] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {
            ex.submit(extract_dossier, pid, papers[pid]["blind_text"], evaluator, checkpoint=ckpt_dossier): pid
            for pid in all_pids
        }
        done = 0
        for fut in as_completed(futs):
            pid = futs[fut]
            dossiers[pid] = fut.result()
            done += 1
            if done % 40 == 0 or done == len(all_pids):
                print(f"  Stage A progress: {done}/{len(all_pids)}")

    # Step 2: Build evaluation jobs for every test paper across all 6 venue-years
    eval_jobs: list[dict[str, Any]] = []
    for pair in arch_data["pairs"]:
        test_vk = pair["test_venue_key"]
        ref_vk = pair["ref_venue_key"]
        ref_pool_recs = [papers[pid] for pid in pair["ref_pool_ids"]]
        test_pids = [(pid, True) for pid in pair["award_ids"]] + [(pid, False) for pid in pair["regular_ids"]]
        for idx, (pid, is_award) in enumerate(test_pids):
            p = papers[pid]
            det_seed = int(hashlib.sha256(f"archref:{test_vk}:{pid}".encode("utf-8")).hexdigest()[:16], 16)
            chosen_refs = select_reference_pool(
                p["blind_text"][:2000],
                ref_pool_recs,
                k=k_refs,
                strategy="random",
                seed=det_seed,
                exclude_id=pid,
            )
            eval_jobs.append(
                {
                    "paper_id": pid,
                    "test_venue_key": test_vk,
                    "ref_venue_key": ref_vk,
                    "venue": p["venue"],
                    "year": int(p["year"]),
                    "title": p["title"],
                    "is_award": is_award,
                    "award_type": p["award_type"],
                    "ref_ids": [r["paper_id"] for r in chosen_refs],
                }
            )

    print(f"[{model_spec}] Stage B + Naive baseline on {len(eval_jobs)} architecture test papers (K={k_refs}, M={n_perm})...")

    def _eval_one(job: dict[str, Any]) -> dict[str, Any]:
        pid = job["paper_id"]
        cand_dos = dossiers[pid]
        ref_doss = [dossiers[rid] for rid in job["ref_ids"]]
        rank_res = run_comparative_ranking(
            cand_dos,
            ref_doss,
            evaluator,
            n_permutations=n_perm,
            seed=42,
            checkpoint=ckpt_rank,
        )
        naive_res = evaluate_naive_absolute(
            pid,
            papers[pid]["blind_text"],
            job["venue"],
            evaluator,
            condition="blind",
            checkpoint=ckpt_naive,
        )
        pi_v = lookup_venue_accept_rate(job["venue"], year=job["year"])
        feats = rank_res.feature_dict()
        cal_pred = calibrator.predict_with_ci(
            feats,
            venue_accept_rate=pi_v,
            k_refs=k_refs,
            perm_std_overall=rank_res.perm_std_overall,
        )
        return {
            **job,
            "venue_accept_rate": pi_v,
            "p_accept": cal_pred["p_accept"],
            "p_accept_ci90": [cal_pred["ci_low"], cal_pred["ci_high"]],
            "features": feats,
            "dim_percentiles": rank_res.dim_percentiles,
            "dim_mean_ranks": rank_res.dim_mean_ranks,
            "pl_margin": rank_res.pl_margin,
            "rel_score_z": rank_res.rel_score_z,
            "perm_std_overall": rank_res.perm_std_overall,
            "naive_overall_score": naive_res["overall_score"],
            "naive_verbalized_p": naive_res["verbalized_p_accept"],
            "naive_decision": naive_res["decision"],
        }

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_eval_one, j) for j in eval_jobs]
        done = 0
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 20 == 0 or done == len(eval_jobs):
                print(f"  Eval progress: {done}/{len(eval_jobs)}")

    # Compute pooled & per-venue separation metrics
    y_award = np.array([1 if r["is_award"] else 0 for r in rows], dtype=int)
    p_cal = np.array([r["p_accept"] for r in rows], dtype=float)
    r_ov = np.array([r["features"]["r_overall"] for r in rows], dtype=float)
    naive_s = np.array([r["naive_overall_score"] for r in rows], dtype=float)
    naive_p = np.array([r["naive_verbalized_p"] for r in rows], dtype=float)

    def _sep_stats(scores: np.ndarray) -> dict[str, Any]:
        best_v = scores[y_award == 1]
        reg_v = scores[y_award == 0]
        auc_pt, auc_lo, auc_hi = bootstrap_ci(y_award, scores, roc_auc_score, n_boot=2000)
        u_stat, p_val = stats.mannwhitneyu(best_v, reg_v, alternative="greater")
        return {
            "auroc": auc_pt,
            "auroc_ci95": [auc_lo, auc_hi],
            "mann_whitney_u": float(u_stat),
            "mann_whitney_p_one_sided": float(p_val),
            "best_mean": float(np.mean(best_v)),
            "best_median": float(np.median(best_v)),
            "regular_mean": float(np.mean(reg_v)),
            "regular_median": float(np.median(reg_v)),
            "mean_lift": float(np.mean(best_v) - np.mean(reg_v)),
        }

    by_venue: dict[str, Any] = {}
    for pair in arch_data["pairs"]:
        vk = pair["test_venue_key"]
        sub = [r for r in rows if r["test_venue_key"] == vk]
        ys = np.array([1 if r["is_award"] else 0 for r in sub], dtype=int)
        ps = np.array([r["p_accept"] for r in sub], dtype=float)
        rs = np.array([r["features"]["r_overall"] for r in sub], dtype=float)
        ns = np.array([r["naive_overall_score"] for r in sub], dtype=float)
        by_venue[vk] = {
            "n_best": int(np.sum(ys == 1)),
            "n_regular": int(np.sum(ys == 0)),
            "p_accept_auroc": float(roc_auc_score(ys, ps)) if len(np.unique(ys)) == 2 else None,
            "r_overall_auroc": float(roc_auc_score(ys, rs)) if len(np.unique(ys)) == 2 else None,
            "naive_score_auroc": float(roc_auc_score(ys, ns)) if len(np.unique(ys)) == 2 else None,
            "best_mean_p_accept": float(np.mean(ps[ys == 1])),
            "regular_mean_p_accept": float(np.mean(ps[ys == 0])),
            "best_mean_r_overall": float(np.mean(rs[ys == 1])),
            "regular_mean_r_overall": float(np.mean(rs[ys == 0])),
            "best_mean_naive_score": float(np.mean(ns[ys == 1])),
            "regular_mean_naive_score": float(np.mean(ns[ys == 0])),
        }

    # Separate 2026-only anti-memorization slice!
    rows_2026 = [r for r in rows if r["year"] == 2026]
    y26 = np.array([1 if r["is_award"] else 0 for r in rows_2026], dtype=int)
    p26 = np.array([r["p_accept"] for r in rows_2026], dtype=float)
    r26 = np.array([r["features"]["r_overall"] for r in rows_2026], dtype=float)
    n26 = np.array([r["naive_overall_score"] for r in rows_2026], dtype=float)

    summary = {
        "model": model_spec,
        "k_refs": k_refs,
        "n_perm": n_perm,
        "n_total": len(rows),
        "n_best": int(np.sum(y_award == 1)),
        "n_regular": int(np.sum(y_award == 0)),
        "pooled_p_accept": _sep_stats(p_cal),
        "pooled_r_overall": _sep_stats(r_ov),
        "pooled_naive_score": _sep_stats(naive_s),
        "pooled_naive_verbalized_p": _sep_stats(naive_p),
        "year_2026_only": {
            "n_best": int(np.sum(y26 == 1)),
            "n_regular": int(np.sum(y26 == 0)),
            "p_accept_auroc": float(roc_auc_score(y26, p26)) if len(np.unique(y26)) == 2 else None,
            "r_overall_auroc": float(roc_auc_score(y26, r26)) if len(np.unique(y26)) == 2 else None,
            "naive_score_auroc": float(roc_auc_score(y26, n26)) if len(np.unique(y26)) == 2 else None,
            "best_mean_p_accept": float(np.mean(p26[y26 == 1])),
            "regular_mean_p_accept": float(np.mean(p26[y26 == 0])),
        },
        "by_venue": by_venue,
        "rows": rows,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["openrouter:openai/gpt-5.4-mini", "openrouter:google/gemini-3-flash-preview"],
    )
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--permutations", type=int, default=3)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    arch_data = json.loads(ARCH_DATA_PATH.read_text(encoding="utf-8"))
    calibrator = PriorAdjustedCalibrator.load(args.weights)

    all_results: dict[str, Any] = {}
    for m in args.models:
        res = run_for_model(m, arch_data, calibrator, k_refs=args.k, n_perm=args.permutations, max_workers=args.workers)
        all_results[m] = res
        pa = res["pooled_p_accept"]
        ro = res["pooled_r_overall"]
        na = res["pooled_naive_score"]
        print(f"\n=== EXP 4 SUMMARY ({m}) ===")
        print(f"  P-Accept Calibrated P(Accept): AUROC={pa['auroc']:.3f} {pa['auroc_ci95']}, p={pa['mann_whitney_p_one_sided']:.4g}, Best={pa['best_mean']:.3f} vs Reg={pa['regular_mean']:.3f}")
        print(f"  P-Accept Rank Percentile r:    AUROC={ro['auroc']:.3f} {ro['auroc_ci95']}, p={ro['mann_whitney_p_one_sided']:.4g}, Best={ro['best_mean']:.3f} vs Reg={ro['regular_mean']:.3f}")
        print(f"  Naive Absolute Score (1-10):   AUROC={na['auroc']:.3f} {na['auroc_ci95']}, p={na['mann_whitney_p_one_sided']:.4g}, Best={na['best_mean']:.2f} vs Reg={na['regular_mean']:.2f}")
        print(f"  2026-only anti-mem slice:      P-Accept AUROC={res['year_2026_only']['p_accept_auroc']:.3f}, Naive AUROC={res['year_2026_only']['naive_score_auroc']:.3f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "exp4_arch_validation.json"
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved Experiment 4 results to {out_path}")


if __name__ == "__main__":
    main()
