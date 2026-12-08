"""Final Flagship Holdout Test: GPT-6.2-Astra (Codex CLI) using FROZEN GPT-6.2-Sol calibration weights.

Tests zero-shot transfer across model upgrades (ZERO retraining!) on:
  1. Held-out ICLR 2025 Test (N=60 stratified: 26 Accept + 34 Reject, K=10 format-matched PDF refs, M=1)
  2. Held-out Computer Architecture (ALL 15 Best Papers + 30 Regular Papers across ISCA/ASPLOS/MICRO/HPCA, K=10, M=1)

Writes results/final_flagship_astra.json. 100% resumable via JSONL checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

from p_accept.calibration import FEATURE_COLUMNS, PriorAdjustedCalibrator, bootstrap_ci, evaluate_predictions
from p_accept.cli import lookup_venue_accept_rate
from p_accept.dossier import TechnicalDossier, extract_dossier
from p_accept.evaluators import CheckpointStore, create_evaluator
from p_accept.ranking import evaluate_naive_absolute, run_comparative_ranking

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RAW = ROOT / "results" / "raw_evals"
WEIGHTS = ROOT / "configs" / "calibration_weights.json"
MODEL_SPEC = "codex:gpt-6.2-astra"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    ev = create_evaluator(MODEL_SPEC)
    cal = PriorAdjustedCalibrator.load(WEIGHTS)
    meta = json.loads((PROC / "openreview_meta.json").read_text(encoding="utf-8"))

    ck_dos_or = CheckpointStore(RAW / "or_dossiers_codex_gpt-6.2-astra.jsonl")
    ck_rank_or = CheckpointStore(RAW / "or_ranking_codex_gpt-6.2-astra.jsonl")
    ck_naive_or = CheckpointStore(RAW / "or_naive_codex_gpt-6.2-astra.jsonl")
    ck_dos_arch = CheckpointStore(RAW / "arch_dossiers_codex_gpt-6.2-astra.jsonl")
    ck_rank_arch = CheckpointStore(RAW / "arch_ranking_codex_gpt-6.2-astra.jsonl")
    ck_naive_arch = CheckpointStore(RAW / "arch_naive_codex_gpt-6.2-astra.jsonl")

    # 1. Stratified 60-paper held-out ICLR 2025 slice (26 Accept [all 6 Oral + 8 Spot + 12 Poster] + 34 Reject)
    test_all = json.loads((PROC / "openreview_test.json").read_text(encoding="utf-8"))
    refs_all = json.loads((PROC / "openreview_test_refs.json").read_text(encoding="utf-8"))
    rng = random.Random(2026)
    orals = [r for r in test_all if r["tier"] == "oral"]
    spots = [r for r in test_all if r["tier"] == "spotlight"]
    posts = [r for r in test_all if r["tier"] == "poster"]
    rejs = [r for r in test_all if r["y_accept"] == 0]
    test60 = orals[:6] + rng.sample(spots, min(8, len(spots))) + rng.sample(posts, min(12, len(posts))) + rng.sample(rejs, min(34, len(rejs)))
    refs25 = refs_all[:25]

    print(f"[GPT-6.2-Astra] Part 1 (ICLR 2025 N={len(test60)}, 25 refs): extracting Stage A dossiers...")
    or_uniq = {r["paper_id"]: r for r in test60 + refs25}
    or_dos: dict[str, TechnicalDossier] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(extract_dossier, pid, rec["blind_text"], ev, checkpoint=ck_dos_or): pid for pid, rec in or_uniq.items()}
        done = 0
        for fut in as_completed(futs):
            or_dos[futs[fut]] = fut.result()
            done += 1
            if done % 25 == 0 or done == len(or_uniq):
                print(f"  OR Stage A: {done}/{len(or_uniq)}")

    print(f"[GPT-6.2-Astra] Part 1: running Stage B (K=10, M=1) + Naive baseline on {len(test60)} papers...")
    def _eval_or(rec: dict[str, Any]) -> dict[str, Any]:
        pid = rec["paper_id"]
        elig = [r["paper_id"] for r in refs25 if r["paper_id"] != pid]
        s = int(hashlib.sha256(f"astra_or:{pid}".encode()).hexdigest()[:16], 16)
        chosen = random.Random(s).sample(elig, 10)
        rr = run_comparative_ranking(or_dos[pid], [or_dos[rid] for rid in chosen], ev, n_permutations=1, seed=42, checkpoint=ck_rank_or)
        nv = evaluate_naive_absolute(pid, rec["blind_text"], "ICLR", ev, condition="blind", checkpoint=ck_naive_or)
        f = rr.feature_dict()
        x = np.array([[f[c] for c in FEATURE_COLUMNS]])
        p_cal = float(cal.predict_proba(x, venue_accept_rate=meta["pi_test"])[0])
        return {
            "paper_id": pid, "y_accept": int(rec["y_accept"]), "tier": rec["tier"], "avg_rating": rec.get("avg_rating"),
            **f, "p_accept": p_cal, "naive_score": nv["overall_score"], "naive_p": nv["verbalized_p_accept"],
        }

    or_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_eval_or, rec) for rec in test60]
        done = 0
        for fut in as_completed(futs):
            or_rows.append(fut.result())
            done += 1
            if done % 20 == 0 or done == len(test60):
                print(f"  OR Stage B+Naive: {done}/{len(test60)}")

    y_or = np.array([r["y_accept"] for r in or_rows], dtype=int)
    rt_or = np.array([r["avg_rating"] if r["avg_rating"] is not None else np.nan for r in or_rows], dtype=float)
    p_or = np.array([r["p_accept"] for r in or_rows], dtype=float)
    np_or = np.array([r["naive_p"] for r in or_rows], dtype=float)
    ns_or = np.array([r["naive_score"] for r in or_rows], dtype=float)
    or_res = {
        "n": len(or_rows),
        "p_accept_frozen_cal": evaluate_predictions(y_or, p_or, ratings=rt_or, true_venue_rate=meta["pi_test"]),
        "naive_verbalized_p": evaluate_predictions(y_or, np_or, ratings=rt_or, true_venue_rate=meta["pi_test"]),
        "naive_mean_score": float(np.mean(ns_or)),
        "r_overall_auc": float(roc_auc_score(y_or, [r["r_overall"] for r in or_rows])),
        "tier_mean_p_accept": {t: float(np.mean([r["p_accept"] for r in or_rows if r["tier"] == t])) for t in ("reject", "poster", "spotlight", "oral") if any(r["tier"] == t for r in or_rows)},
        "rows": or_rows,
    }
    print(
        f"[GPT-6.2-Astra ICLR 2025] Naive: AUC={or_res['naive_verbalized_p']['roc_auc']:.3f} ECE={or_res['naive_verbalized_p']['ece']:.3f} PredP={or_res['naive_verbalized_p']['mean_pred_prob']:.3f} MeanScore={or_res['naive_mean_score']:.2f} | "
        f"P-Accept (frozen): AUC={or_res['p_accept_frozen_cal']['roc_auc']:.3f} ECE={or_res['p_accept_frozen_cal']['ece']:.3f} PredP={or_res['p_accept_frozen_cal']['mean_pred_prob']:.3f} rho={or_res['p_accept_frozen_cal'].get('spearman_rating',0):.3f}"
    )

    # 2. Computer Architecture Zero-Shot (ALL 15 Best + 30 Regular, same fixed 10 refs/venue as Gemini Plan B!)
    arch = json.loads((PROC / "arch_validation.json").read_text(encoding="utf-8"))
    papers = arch["papers"]
    subset = []
    need_arch: dict[str, dict[str, Any]] = {}
    for pair in arch["pairs"]:
        refs10 = pair["ref_pool_ids"][:10]
        for pid in pair["award_ids"] + pair["regular_ids"][:5]:
            subset.append((pair["test_venue_key"], pid, refs10))
            need_arch[pid] = papers[pid]
        for rid in refs10:
            need_arch[rid] = papers[rid]

    print(f"\n[GPT-6.2-Astra] Part 2 (Architecture 15 Best + 30 Regular, {len(need_arch)} unique PDFs): Stage A...")
    arch_dos: dict[str, TechnicalDossier] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(extract_dossier, pid, rec["blind_text"], ev, checkpoint=ck_dos_arch): pid for pid, rec in need_arch.items()}
        done = 0
        for fut in as_completed(futs):
            arch_dos[futs[fut]] = fut.result()
            done += 1
            if done % 25 == 0 or done == len(need_arch):
                print(f"  Arch Stage A: {done}/{len(need_arch)}")

    print(f"[GPT-6.2-Astra] Part 2: Stage B (K=10, M=1) + Naive baseline on {len(subset)} architecture papers...")
    def _eval_arch(item: tuple[str, str, list[str]]) -> dict[str, Any]:
        vk, pid, refs10 = item
        p = papers[pid]
        rr = run_comparative_ranking(arch_dos[pid], [arch_dos[rid] for rid in refs10], ev, n_permutations=1, seed=42, checkpoint=ck_rank_arch)
        nv = evaluate_naive_absolute(pid, p["blind_text"], p["venue"], ev, condition="blind", checkpoint=ck_naive_arch)
        f = rr.feature_dict()
        pi_v = lookup_venue_accept_rate(p["venue"], year=int(p["year"]))
        x = np.array([[f[c] for c in FEATURE_COLUMNS]])
        p_cal = float(cal.predict_proba(x, venue_accept_rate=pi_v)[0])
        return {
            "paper_id": pid, "venue_key": vk, "venue": p["venue"], "year": int(p["year"]), "is_award": bool(p["is_award"]),
            **f, "p_accept": p_cal, "naive_score": nv["overall_score"], "naive_p": nv["verbalized_p_accept"],
        }

    arch_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_eval_arch, it) for it in subset]
        done = 0
        for fut in as_completed(futs):
            arch_rows.append(fut.result())
            done += 1
            if done % 15 == 0 or done == len(subset):
                print(f"  Arch Stage B+Naive: {done}/{len(subset)}")

    ya = np.array([int(r["is_award"]) for r in arch_rows], dtype=int)
    def _sep(key: str) -> dict[str, Any]:
        v = np.array([r[key] for r in arch_rows], dtype=float)
        pt, lo, hi = bootstrap_ci(ya, v, roc_auc_score, n_boot=2000)
        _, pv = stats.mannwhitneyu(v[ya == 1], v[ya == 0], alternative="greater")
        return {"auroc": pt, "auroc_ci95": [lo, hi], "mann_whitney_p": float(pv), "best_mean": float(v[ya == 1].mean()), "regular_mean": float(v[ya == 0].mean())}

    arch_res = {
        "n_best": int(ya.sum()), "n_regular": int((1 - ya).sum()),
        "p_accept_frozen_cal": _sep("p_accept"),
        "r_overall": _sep("r_overall"),
        "naive_score": _sep("naive_score"),
        "naive_p": _sep("naive_p"),
        "pct_best_scored_below_6": float(np.mean([r["naive_score"] < 6.0 for r in arch_rows if r["is_award"]])),
        "rows": arch_rows,
    }
    print(
        f"[GPT-6.2-Astra Arch] P-Accept AUROC={arch_res['p_accept_frozen_cal']['auroc']:.3f} (p={arch_res['p_accept_frozen_cal']['mann_whitney_p']:.4g}) | "
        f"Naive AUROC={arch_res['naive_score']['auroc']:.3f} (Best mean={arch_res['naive_score']['best_mean']:.2f}, <6: {100*arch_res['pct_best_scored_below_6']:.0f}%)"
    )

    out = {"model": MODEL_SPEC, "calibrator": "frozen GPT-6.2-Sol ICLR 2023 weights", "exp2_iclr25": or_res, "exp4_arch": arch_res}
    out_p = ROOT / "results" / "final_flagship_astra.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
