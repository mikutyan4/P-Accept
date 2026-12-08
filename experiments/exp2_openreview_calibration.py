"""Experiment 2: P-Accept Calibration & Held-Out Benchmark on OpenReview (ICLR).

Protocol:
  - Strict temporal split:
      * Calibration split: ICLR cal_year (N=120 stratified at true pi_cal), anchored to prior-year accepted refs.
      * Held-out Test split: ICLR test_year (N=120 stratified at true pi_test), anchored to disjoint cal_year accepted refs.
      * Bonus anti-memorization tier split: ICLR 2026 (20 Oral vs 40 Poster), anchored to disjoint test_year accepted refs.
  - Runs BOTH a conservative GPT-series model AND an optimistic Gemini-series model end-to-end so we can measure:
      1. Calibration & distribution matching (ECE, Brier, Log-Loss, mean pred vs true rate, Reliability diagram).
      2. Discrimination (ROC-AUC, PR-AUC, Spearman rho with OpenReview avg_rating, tiered Oral > Spotlight > Poster > Reject).
      3. Inter-model consistency BEFORE (naive absolute) vs AFTER (P-Accept comparative ranking + calibration):
         mean score gap collapse & inter-model Spearman correlation lift!
  - Compares calibration models: Naive Verbalized P, Naive Linear Score, 1D Platt, 1D Beta, 1D Isotonic,
    and Multi-Dimensional PriorAdjustedCalibrator (saving final weights to configs/calibration_weights.json!).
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

from p_accept.calibration import (
    FEATURE_COLUMNS,
    BetaCalibrator,
    IsotonicPriorCalibrator,
    PriorAdjustedCalibrator,
    evaluate_predictions,
)
from p_accept.dossier import TechnicalDossier, extract_dossier
from p_accept.evaluators import CheckpointStore, create_evaluator
from p_accept.fetchers.datasets import select_reference_pool
from p_accept.ranking import evaluate_naive_absolute, run_comparative_ranking

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "results"
CONFIGS_DIR = ROOT / "configs"


def run_split_for_model(
    model_spec: str,
    candidates: list[dict[str, Any]],
    ref_pool: list[dict[str, Any]],
    *,
    split_name: str,
    k_refs: int = 10,
    n_perm: int = 3,
    max_workers: int = 10,
    run_naive: bool = True,
) -> list[dict[str, Any]]:
    safe_tag = model_spec.replace(":", "_").replace("/", "_")
    ckpt_dos = CheckpointStore(ROOT / "results" / "raw_evals" / f"or_dossiers_{safe_tag}.jsonl")
    ckpt_rank = CheckpointStore(ROOT / "results" / "raw_evals" / f"or_ranking_{safe_tag}.jsonl")
    # Reuse exp1_naive_failures.jsonl for test_2025 so we never redo naive calls!
    naive_ckpt_path = (
        ROOT / "results" / "raw_evals" / "exp1_naive_failures.jsonl"
        if split_name == "test_2025"
        else ROOT / "results" / "raw_evals" / f"or_naive_{safe_tag}.jsonl"
    )
    ckpt_naive = CheckpointStore(naive_ckpt_path)

    evaluator = create_evaluator(model_spec)

    # Deduplicated papers for Stage A
    unique_papers = {r["paper_id"]: r for r in list(candidates) + list(ref_pool)}
    print(f"[{model_spec}] ({split_name}) Stage A: {len(unique_papers)} unique blind papers...")
    dossiers: dict[str, TechnicalDossier] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {
            ex.submit(extract_dossier, pid, rec["blind_text"], evaluator, checkpoint=ckpt_dos): pid
            for pid, rec in unique_papers.items()
        }
        done = 0
        for fut in as_completed(futs):
            pid = futs[fut]
            dossiers[pid] = fut.result()
            done += 1
            if done % 40 == 0 or done == len(unique_papers):
                print(f"  Stage A ({split_name}): {done}/{len(unique_papers)}")

    # Stage B comparative ranking (+ naive baseline on same blind text)
    print(f"[{model_spec}] ({split_name}) Stage B: {len(candidates)} candidates (K={k_refs}, M={n_perm})...")

    def _eval_cand(idx: int, rec: dict[str, Any]) -> dict[str, Any]:
        pid = rec["paper_id"]
        det_seed = int(hashlib.sha256(f"refsel:{split_name}:{pid}".encode("utf-8")).hexdigest()[:16], 16)
        chosen_refs = select_reference_pool(
            rec.get("abstract_snippet") or rec["blind_text"][:2000],
            ref_pool,
            k=k_refs,
            strategy="random",
            seed=det_seed,
            exclude_id=pid,
        )
        ref_ids = [r["paper_id"] for r in chosen_refs]
        rank_res = run_comparative_ranking(
            dossiers[pid],
            [dossiers[rid] for rid in ref_ids],
            evaluator,
            n_permutations=n_perm,
            seed=42,
            checkpoint=ckpt_rank,
        )
        naive_res = (
            evaluate_naive_absolute(
                pid, rec["blind_text"], "ICLR", evaluator, condition="blind", checkpoint=ckpt_naive
            )
            if run_naive
            else None
        )
        feats = rank_res.feature_dict()
        return {
            "paper_id": pid,
            "year": rec["year"],
            "y_accept": int(rec["y_accept"]),
            "tier": rec["tier"],
            "avg_rating": rec.get("avg_rating"),
            "ref_ids": ref_ids,
            **feats,
            "dim_percentiles": rank_res.dim_percentiles,
            "dim_mean_ranks": rank_res.dim_mean_ranks,
            "rel_score_candidate": rank_res.rel_score_candidate,
            "rel_score_ref_mean": rank_res.rel_score_ref_mean,
            "naive_overall_score": naive_res["overall_score"] if naive_res else None,
            "naive_verbalized_p": naive_res["verbalized_p_accept"] if naive_res else None,
        }

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_eval_cand, i, c) for i, c in enumerate(candidates)]
        done = 0
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 25 == 0 or done == len(candidates):
                print(f"  Stage B ({split_name}): {done}/{len(candidates)}")

    # Preserve original order
    order_idx = {c["paper_id"]: i for i, c in enumerate(candidates)}
    rows.sort(key=lambda r: order_idx.get(r["paper_id"], 0))
    return rows


def extract_X_y(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.array([[float(r[c]) for c in FEATURE_COLUMNS] for r in rows], dtype=float)
    y = np.array([int(r["y_accept"]) for r in rows], dtype=int)
    ratings = np.array(
        [float(r["avg_rating"]) if r.get("avg_rating") is not None else np.nan for r in rows],
        dtype=float,
    )
    return X, y, ratings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["openrouter:openai/gpt-5.4-mini", "openrouter:google/gemini-3-flash-preview"],
    )
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--permutations", type=int, default=3)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    meta = json.loads((PROC_DIR / "openreview_meta.json").read_text(encoding="utf-8"))
    cal_data = json.loads((PROC_DIR / "openreview_cal.json").read_text(encoding="utf-8"))
    cal_refs = json.loads((PROC_DIR / "openreview_cal_refs.json").read_text(encoding="utf-8"))
    test_data = json.loads((PROC_DIR / "openreview_test.json").read_text(encoding="utf-8"))
    test_refs = json.loads((PROC_DIR / "openreview_test_refs.json").read_text(encoding="utf-8"))
    iclr26_tier = json.loads((PROC_DIR / "iclr26_tier_test.json").read_text(encoding="utf-8"))
    iclr26_refs = json.loads((PROC_DIR / "iclr26_refs.json").read_text(encoding="utf-8"))

    pi_test = float(meta["pi_test"])
    all_out: dict[str, Any] = {"meta": meta, "models": {}, "inter_model_comparison": {}}

    per_model_cal_rows: dict[str, list[dict[str, Any]]] = {}
    per_model_test_rows: dict[str, list[dict[str, Any]]] = {}
    per_model_test_probs: dict[str, np.ndarray] = {}

    for m_idx, m in enumerate(args.models):
        cal_rows = run_split_for_model(
            m, cal_data, cal_refs, split_name=f"cal_{meta['cal_year']}", k_refs=args.k, n_perm=args.permutations, max_workers=args.workers, run_naive=False
        )
        test_rows = run_split_for_model(
            m, test_data, test_refs, split_name=f"test_{meta['test_year']}", k_refs=args.k, n_perm=args.permutations, max_workers=args.workers, run_naive=True
        )
        iclr26_rows = run_split_for_model(
            m, iclr26_tier, iclr26_refs, split_name="iclr26_tier", k_refs=args.k, n_perm=args.permutations, max_workers=args.workers, run_naive=True
        )

        per_model_cal_rows[m] = cal_rows
        per_model_test_rows[m] = test_rows

        X_cal, y_cal, _ = extract_X_y(cal_rows)
        X_test, y_test, r_test = extract_X_y(test_rows)

        # 1. Fit Multi-Dimensional PriorAdjustedCalibrator on calibration split ONLY
        cal_multi = PriorAdjustedCalibrator.fit(
            X_cal,
            y_cal,
            FEATURE_COLUMNS,
            metadata={"trained_on": f"ICLR_{meta['cal_year']}", "model": m, "n_cal": len(y_cal)},
        )
        p_multi = cal_multi.predict_proba(X_test, venue_accept_rate=pi_test)
        per_model_test_probs[m] = p_multi

        # 2. Fit 1D Platt scaling on r_overall alone
        cal_1d = PriorAdjustedCalibrator.fit(
            X_cal[:, [0]], y_cal, ("r_overall",), metadata={"trained_on": f"ICLR_{meta['cal_year']}", "model": m}
        )
        p_1d = cal_1d.predict_proba(X_test[:, [0]], venue_accept_rate=pi_test)

        # 3. Fit 1D Beta calibration on r_overall
        cal_beta = BetaCalibrator().fit(X_cal[:, 0], y_cal)
        p_beta = cal_beta.predict_proba(X_test[:, 0], venue_accept_rate=pi_test)

        # 4. Fit 1D Isotonic calibration on r_overall
        cal_iso = IsotonicPriorCalibrator().fit(X_cal[:, 0], y_cal)
        p_iso = cal_iso.predict_proba(X_test[:, 0], venue_accept_rate=pi_test)

        # 5. Naive baselines on the exact same test papers
        p_naive_verb = np.array([float(r["naive_verbalized_p"]) for r in test_rows], dtype=float)
        p_naive_lin = np.clip((np.array([float(r["naive_overall_score"]) for r in test_rows]) - 1.0) / 9.0, 0.01, 0.99)

        # Evaluate all methods on held-out test split
        methods_eval = {
            "naive_verbalized_p": evaluate_predictions(y_test, p_naive_verb, ratings=r_test, true_venue_rate=pi_test),
            "naive_linear_score": evaluate_predictions(y_test, p_naive_lin, ratings=r_test, true_venue_rate=pi_test),
            "p_accept_1d_platt": evaluate_predictions(y_test, p_1d, ratings=r_test, true_venue_rate=pi_test),
            "p_accept_1d_beta": evaluate_predictions(y_test, p_beta, ratings=r_test, true_venue_rate=pi_test),
            "p_accept_1d_isotonic": evaluate_predictions(y_test, p_iso, ratings=r_test, true_venue_rate=pi_test),
            "p_accept_multidim": evaluate_predictions(y_test, p_multi, ratings=r_test, true_venue_rate=pi_test),
        }

        # Tier ordering check (Reject < Poster < Spotlight < Oral)
        tier_stats: dict[str, Any] = {}
        for tier in ("reject", "poster", "spotlight", "oral"):
            idxs = [i for i, r in enumerate(test_rows) if r["tier"] == tier]
            if idxs:
                tier_stats[tier] = {
                    "n": len(idxs),
                    "mean_p_accept": float(np.mean(p_multi[idxs])),
                    "mean_r_overall": float(np.mean([test_rows[i]["r_overall"] for i in idxs])),
                    "mean_naive_score": float(np.mean([test_rows[i]["naive_overall_score"] for i in idxs])),
                    "mean_openreview_rating": float(np.nanmean(r_test[idxs])) if not np.all(np.isnan(r_test[idxs])) else None,
                }

        # ICLR 2026 Oral vs Poster zero-shot tier validation (post-cutoff anti-memorization check!)
        X26, _, r26 = extract_X_y(iclr26_rows)
        y26_oral = np.array([1 if r["tier"] == "oral" else 0 for r in iclr26_rows], dtype=int)
        p26_multi = cal_multi.predict_proba(X26, venue_accept_rate=0.285)
        n26_score = np.array([float(r["naive_overall_score"]) for r in iclr26_rows], dtype=float)
        rho26_p, p_rho26_p = stats.spearmanr(p26_multi, r26)
        rho26_n, p_rho26_n = stats.spearmanr(n26_score, r26)
        u26, mw26_p = stats.mannwhitneyu(p26_multi[y26_oral == 1], p26_multi[y26_oral == 0], alternative="greater")

        iclr26_summary = {
            "n_oral": int(np.sum(y26_oral == 1)),
            "n_poster": int(np.sum(y26_oral == 0)),
            "p_accept_oral_vs_poster_auroc": float(roc_auc_score(y26_oral, p26_multi)),
            "r_overall_oral_vs_poster_auroc": float(roc_auc_score(y26_oral, X26[:, 0])),
            "naive_score_oral_vs_poster_auroc": float(roc_auc_score(y26_oral, n26_score)),
            "oral_mean_p_accept": float(np.mean(p26_multi[y26_oral == 1])),
            "poster_mean_p_accept": float(np.mean(p26_multi[y26_oral == 0])),
            "mann_whitney_p_one_sided": float(mw26_p),
            "spearman_p_accept_vs_rating": float(rho26_p),
            "spearman_p_accept_pvalue": float(p_rho26_p),
            "spearman_naive_vs_rating": float(rho26_n),
            "spearman_naive_pvalue": float(p_rho26_n),
        }

        # Save per-model calibration weights
        safe_tag = m.replace(":", "_").replace("/", "_")
        cal_multi.save(CONFIGS_DIR / f"calibration_weights_{safe_tag}.json")

        # Attach predicted probs onto test_rows for plotting
        for i, row in enumerate(test_rows):
            row["p_accept_multidim"] = float(p_multi[i])
            row["p_accept_1d_platt"] = float(p_1d[i])
            row["p_accept_1d_beta"] = float(p_beta[i])
            row["p_accept_1d_isotonic"] = float(p_iso[i])

        all_out["models"][m] = {
            "calibrator_weights": {
                "feature_names": cal_multi.feature_names,
                "weights": cal_multi.weights,
                "intercept": cal_multi.intercept,
                "c_reg": cal_multi.c_reg,
                "train_prevalence": cal_multi.train_prevalence,
            },
            "held_out_metrics": methods_eval,
            "tier_ordering": tier_stats,
            "iclr26_oral_vs_poster": iclr26_summary,
            "cal_rows": cal_rows,
            "test_rows": test_rows,
            "iclr26_rows": iclr26_rows,
        }

        print(f"\n=== EXP 2 HELD-OUT ICLR {meta['test_year']} SUMMARY ({m}) ===")
        for k_m, mv in methods_eval.items():
            print(
                f"  {k_m:24s} | AUC={mv['roc_auc']:.3f} {mv['roc_auc_ci95']} | PR-AUC={mv['pr_auc']:.3f} | "
                f"Brier={mv['brier']:.3f} | ECE={mv['ece']:.3f} | PredRate={mv['mean_pred_prob']:.3f} (true={pi_test:.3f}) | "
                f"Spearman={mv.get('spearman_rating', 0):.3f}"
            )
        print(
            f"  ICLR 2026 Oral vs Poster | P-Accept AUC={iclr26_summary['p_accept_oral_vs_poster_auroc']:.3f} "
            f"(p={iclr26_summary['mann_whitney_p_one_sided']:.4g}, rho={iclr26_summary['spearman_p_accept_vs_rating']:.3f}) | "
            f"Naive AUC={iclr26_summary['naive_score_oral_vs_poster_auroc']:.3f} (rho={iclr26_summary['spearman_naive_vs_rating']:.3f})"
        )

    # Fit a model-agnostic pooled calibrator across ALL evaluated models so configs/calibration_weights.json works universally!
    pooled_X = np.vstack([extract_X_y(per_model_cal_rows[m])[0] for m in args.models])
    pooled_y = np.concatenate([extract_X_y(per_model_cal_rows[m])[1] for m in args.models])
    pooled_cal = PriorAdjustedCalibrator.fit(
        pooled_X,
        pooled_y,
        FEATURE_COLUMNS,
        metadata={
            "trained_on": f"ICLR_{meta['cal_year']}_pooled_multi_model",
            "models": args.models,
            "n_samples": int(len(pooled_y)),
        },
    )
    pooled_cal.save(CONFIGS_DIR / "calibration_weights.json")
    print(f"\nSaved universal multi-model calibration weights -> {CONFIGS_DIR / 'calibration_weights.json'}")

    # Inter-Model Consistency Comparison (Model 0 vs Model 1: Before vs After P-Accept!)
    if len(args.models) >= 2:
        m0, m1 = args.models[0], args.models[1]
        r0, r1 = per_model_test_rows[m0], per_model_test_rows[m1]
        n0 = np.array([float(r["naive_overall_score"]) for r in r0])
        n1 = np.array([float(r["naive_overall_score"]) for r in r1])
        vp0 = np.array([float(r["naive_verbalized_p"]) for r in r0])
        vp1 = np.array([float(r["naive_verbalized_p"]) for r in r1])
        ro0 = np.array([float(r["r_overall"]) for r in r0])
        ro1 = np.array([float(r["r_overall"]) for r in r1])
        p0 = per_model_test_probs[m0]
        p1 = per_model_test_probs[m1]

        # Also evaluate cross-model transfer (using pooled calibrator on both!)
        p0_pool = pooled_cal.predict_proba(extract_X_y(r0)[0], venue_accept_rate=pi_test)
        p1_pool = pooled_cal.predict_proba(extract_X_y(r1)[0], venue_accept_rate=pi_test)

        inter = {
            "model_a": m0,
            "model_b": m1,
            "naive_score_mean_gap": float(abs(np.mean(n0) - np.mean(n1))),
            "naive_score_mae": float(np.mean(np.abs(n0 - n1))),
            "naive_score_spearman": float(stats.spearmanr(n0, n1)[0]),
            "naive_verbalized_p_mean_gap": float(abs(np.mean(vp0) - np.mean(vp1))),
            "naive_verbalized_p_mae": float(np.mean(np.abs(vp0 - vp1))),
            "naive_verbalized_p_spearman": float(stats.spearmanr(vp0, vp1)[0]),
            "p_accept_rank_pct_mean_gap": float(abs(np.mean(ro0) - np.mean(ro1))),
            "p_accept_rank_pct_spearman": float(stats.spearmanr(ro0, ro1)[0]),
            "p_accept_cal_p_mean_gap": float(abs(np.mean(p0) - np.mean(p1))),
            "p_accept_cal_p_mae": float(np.mean(np.abs(p0 - p1))),
            "p_accept_cal_p_spearman": float(stats.spearmanr(p0, p1)[0]),
            "p_accept_pooled_cal_mean_gap": float(abs(np.mean(p0_pool) - np.mean(p1_pool))),
            "p_accept_pooled_cal_mae": float(np.mean(np.abs(p0_pool - p1_pool))),
            "p_accept_pooled_cal_spearman": float(stats.spearmanr(p0_pool, p1_pool)[0]),
        }
        all_out["inter_model_comparison"] = inter
        print("\n=== INTER-MODEL CONSISTENCY: BEFORE vs. AFTER P-ACCEPT ===")
        print(f"  Naive Verbalized P:     mean gap = {inter['naive_verbalized_p_mean_gap']:.3f}, MAE = {inter['naive_verbalized_p_mae']:.3f}, Spearman = {inter['naive_verbalized_p_spearman']:.3f}")
        print(f"  P-Accept Rank Pct (r):  mean gap = {inter['p_accept_rank_pct_mean_gap']:.3f}, Spearman = {inter['p_accept_rank_pct_spearman']:.3f}")
        print(f"  P-Accept Calibrated P:  mean gap = {inter['p_accept_cal_p_mean_gap']:.3f}, MAE = {inter['p_accept_cal_p_mae']:.3f}, Spearman = {inter['p_accept_cal_p_spearman']:.3f}")
        print(f"  P-Accept Pooled Cal P:  mean gap = {inter['p_accept_pooled_cal_mean_gap']:.3f}, MAE = {inter['p_accept_pooled_cal_mae']:.3f}, Spearman = {inter['p_accept_pooled_cal_spearman']:.3f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "exp2_openreview_calibration.json"
    out_path.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print(f"\nSaved Experiment 2 results to {out_path}")


if __name__ == "__main__":
    main()
