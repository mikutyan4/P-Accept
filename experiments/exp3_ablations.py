"""Experiment 3: Controlled Ablation Studies on Held-Out OpenReview Validation Subset.

Ablates one factor at a time on a fixed 45-paper held-out ICLR subset (18 Accept + 27 Reject):
  1. Comparative Ranking vs. Naive Absolute Scoring (same blind text & model)
  2. Strict Blind vs. Owner-Framed (and vs. Unblinded/Title-included)
  3. Reference Pool Size: K in {3, 5, 10, 15}
  4. Reference Selection Strategy: Random prior-year accepted vs. TF-IDF Topic-Matched
  5. Position-Bias Mitigation: M=1 single pass vs. M=3 vs. M=5 shuffled permutations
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

from p_accept.calibration import FEATURE_COLUMNS, PriorAdjustedCalibrator, evaluate_predictions
from p_accept.dossier import TechnicalDossier, extract_dossier
from p_accept.evaluators import CheckpointStore, create_evaluator
from p_accept.fetchers.datasets import select_reference_pool
from p_accept.ranking import evaluate_naive_absolute, run_comparative_ranking

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "results"
DEFAULT_WEIGHTS = ROOT / "configs" / "calibration_weights.json"


def eval_config(
    name: str,
    subset: list[dict[str, Any]],
    ref_pool: list[dict[str, Any]],
    dossiers: dict[str, TechnicalDossier],
    evaluator: Any,
    calibrator: PriorAdjustedCalibrator,
    pi_v: float,
    ckpt_rank: CheckpointStore,
    *,
    k_refs: int = 10,
    n_perm: int = 3,
    strategy: str = "random",
    max_workers: int = 10,
) -> dict[str, Any]:
    def _one(rec: dict[str, Any]) -> dict[str, Any]:
        pid = rec["paper_id"]
        det_seed = int(hashlib.sha256(f"abl:{strategy}:{k_refs}:{pid}".encode("utf-8")).hexdigest()[:16], 16)
        chosen = select_reference_pool(
            rec.get("abstract_snippet") or rec["blind_text"][:2000],
            ref_pool,
            k=k_refs,
            strategy=strategy,
            seed=det_seed,
            exclude_id=pid,
        )
        rr = run_comparative_ranking(
            dossiers[pid],
            [dossiers[r["paper_id"]] for r in chosen],
            evaluator,
            n_permutations=n_perm,
            seed=42,
            checkpoint=ckpt_rank,
        )
        feats = rr.feature_dict()
        X = np.array([[float(feats[c]) for c in FEATURE_COLUMNS]], dtype=float)
        p = float(calibrator.predict_proba(X, venue_accept_rate=pi_v)[0])
        return {
            "paper_id": pid,
            "y_accept": int(rec["y_accept"]),
            "avg_rating": rec.get("avg_rating"),
            "p_accept": p,
            "r_overall": rr.dim_percentiles["overall"],
            "perm_std_overall": rr.perm_std_overall,
        }

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_one, rec) for rec in subset]
        for fut in as_completed(futs):
            rows.append(fut.result())

    y = np.array([r["y_accept"] for r in rows], dtype=int)
    p = np.array([r["p_accept"] for r in rows], dtype=float)
    r_ov = np.array([r["r_overall"] for r in rows], dtype=float)
    ratings = np.array([float(r["avg_rating"]) if r["avg_rating"] is not None else np.nan for r in rows])

    metrics = evaluate_predictions(y, p, ratings=ratings, true_venue_rate=pi_v)
    metrics["mean_perm_std"] = float(np.mean([r["perm_std_overall"] for r in rows]))
    metrics["r_overall_auc"] = float(evaluate_predictions(y, np.clip(r_ov, 0.01, 0.99))["roc_auc"])
    print(
        f"  {name:34s} | AUC={metrics['roc_auc']:.3f} | Brier={metrics['brier']:.3f} | "
        f"ECE={metrics['ece']:.3f} | Spearman={metrics.get('spearman_rating', 0):.3f} | perm_std={metrics['mean_perm_std']:.3f}"
    )
    return {"config": name, "k_refs": k_refs, "n_perm": n_perm, "strategy": strategy, "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="openrouter:openai/gpt-5.4-mini")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    meta = json.loads((PROC_DIR / "openreview_meta.json").read_text(encoding="utf-8"))
    test_data = json.loads((PROC_DIR / "openreview_test.json").read_text(encoding="utf-8"))
    test_refs = json.loads((PROC_DIR / "openreview_test_refs.json").read_text(encoding="utf-8"))
    abl_ids = set(json.loads((PROC_DIR / "exp3_ablation_ids.json").read_text(encoding="utf-8")))

    subset = [r for r in test_data if r["paper_id"] in abl_ids]
    pi_v = float(meta["pi_test"])

    safe_tag = args.model.replace(":", "_").replace("/", "_")
    # Reuse Stage A dossiers from Exp 2!
    ckpt_dos = CheckpointStore(ROOT / "results" / "raw_evals" / f"or_dossiers_{safe_tag}.jsonl")
    ckpt_rank = CheckpointStore(ROOT / "results" / "raw_evals" / f"exp3_ablations_{safe_tag}.jsonl")
    # Reuse Exp 1 blind/owner naive calls on the same ICLR 2025 papers (no duplicate calls)
    ckpt_naive = CheckpointStore(ROOT / "results" / "raw_evals" / "exp1_naive_failures.jsonl")

    evaluator = create_evaluator(args.model)
    calibrator = PriorAdjustedCalibrator.load(args.weights)

    # Ensure all dossiers exist (fast cache hit from Exp 2!)
    dossiers: dict[str, TechnicalDossier] = {}
    unique_papers = {r["paper_id"]: r for r in subset + test_refs}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(extract_dossier, pid, rec["blind_text"], evaluator, checkpoint=ckpt_dos): pid
            for pid, rec in unique_papers.items()
        }
        for fut in as_completed(futs):
            dossiers[futs[fut]] = fut.result()

    print(f"=== EXP 3 ABLATIONS ({args.model}, N={len(subset)} held-out papers) ===")
    ablation_results: list[dict[str, Any]] = []

    # 1. Naive Absolute Baselines (Blind vs Owner-Framed) on exact same 45 papers
    for cond in ("blind", "owner"):
        n_rows = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(
                    evaluate_naive_absolute,
                    rec["paper_id"],
                    rec["blind_text"],
                    "ICLR",
                    evaluator,
                    condition=cond,
                    checkpoint=ckpt_naive,
                )
                for rec in subset
            ]
            for fut in as_completed(futs):
                n_rows.append(fut.result())
        by_id = {r["paper_key"]: r for r in n_rows}
        y = np.array([rec["y_accept"] for rec in subset], dtype=int)
        p_v = np.array([float(by_id[rec["paper_id"]]["verbalized_p_accept"]) for rec in subset], dtype=float)
        ratings = np.array([float(rec["avg_rating"]) if rec.get("avg_rating") is not None else np.nan for rec in subset])
        m_n = evaluate_predictions(y, p_v, ratings=ratings, true_venue_rate=pi_v)
        print(
            f"  {'Naive Absolute (' + cond + ')':34s} | AUC={m_n['roc_auc']:.3f} | Brier={m_n['brier']:.3f} | "
            f"ECE={m_n['ece']:.3f} | Spearman={m_n.get('spearman_rating', 0):.3f} | MeanP={m_n['mean_pred_prob']:.3f}"
        )
        ablation_results.append({"config": f"naive_absolute_{cond}", "metrics": m_n})

    # 2. Reference Pool Size K in {3, 5, 10, 15} (with M=3, random)
    for k_val in (3, 5, 10, 15):
        ablation_results.append(
            eval_config(
                f"P-Accept (K={k_val}, M=3, random)",
                subset,
                test_refs,
                dossiers,
                evaluator,
                calibrator,
                pi_v,
                ckpt_rank,
                k_refs=k_val,
                n_perm=3,
                strategy="random",
                max_workers=args.workers,
            )
        )

    # 3. Topic-Matched vs Random References (K=10, M=3)
    ablation_results.append(
        eval_config(
            "P-Accept (K=10, M=3, topic_matched)",
            subset,
            test_refs,
            dossiers,
            evaluator,
            calibrator,
            pi_v,
            ckpt_rank,
            k_refs=10,
            n_perm=3,
            strategy="topic_matched",
            max_workers=args.workers,
        )
    )

    # 4. Position-Bias Mitigation: M in {1, 5} (M=3 already computed above)
    for m_val in (1, 5):
        ablation_results.append(
            eval_config(
                f"P-Accept (K=10, M={m_val}, random)",
                subset,
                test_refs,
                dossiers,
                evaluator,
                calibrator,
                pi_v,
                ckpt_rank,
                k_refs=10,
                n_perm=m_val,
                strategy="random",
                max_workers=args.workers,
            )
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "exp3_ablations.json"
    out_path.write_text(
        json.dumps({"model": args.model, "n_papers": len(subset), "ablations": ablation_results}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved Experiment 3 results to {out_path}")


if __name__ == "__main__":
    main()
