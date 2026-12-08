"""Experiment 1: Diagnosing Naive LLM-as-a-Reviewer Failures.

Empirically quantifies the three fundamental failure modes of naive absolute rubric scoring:
  1A. Systematic Model Scoring Bias across contrasting model families (GPT vs Gemini vs Claude vs DeepSeek)
      on ICLR Reject / Poster / Spotlight / Oral AND Architecture Best Papers.
  1B. Ownership / Sycophancy Bias: paired A/B test on the EXACT same manuscripts under
      owner-framed ("my own paper") vs. strictly blind prompts (paired t-test & Wilcoxon signed-rank).
  1C. Uncalibrated Probability Distributions: ECE, Brier score, and predicted vs. true acceptance rate
      mismatch for naive verbalized P(Accept) and linearly rescaled rubric scores.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from p_accept.calibration import evaluate_predictions
from p_accept.evaluators import CheckpointStore, create_evaluator
from p_accept.ranking import evaluate_naive_absolute

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "results"

DEFAULT_MODELS = [
    "codex:gpt-6.2-sol",
    "antigravity:gemini-4-neon",
]

FULL_120_MODELS = {
    "codex:gpt-6.2-sol",
    "antigravity:gemini-4-neon",
    "codex:gpt-6.2-astra",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    or_test = json.loads((PROC_DIR / "openreview_test.json").read_text(encoding="utf-8"))
    or_meta = json.loads((PROC_DIR / "openreview_meta.json").read_text(encoding="utf-8"))
    exp1_ids = set(json.loads((PROC_DIR / "exp1_openreview_ids.json").read_text(encoding="utf-8")))
    arch_data = json.loads((PROC_DIR / "arch_validation.json").read_text(encoding="utf-8"))

    # Collect:
    # 1. All 120 held-out OpenReview test papers (for 1C full true-prevalence naive calibration baseline!)
    # 2. 50 balanced OpenReview papers (for 1A & 1B across ALL 5 models)
    # 3. All 15 Architecture Best Papers (for 1A showing conservative models rate even Best Papers low!)
    arch_award_ids = [aid for pair in arch_data["pairs"] for aid in pair["award_ids"]]
    arch_awards = [arch_data["papers"][pid] for pid in arch_award_ids]

    exp1_or = [r for r in or_test if r["paper_id"] in exp1_ids]
    print(f"Exp 1A/1B cohort: {len(exp1_or)} OpenReview papers + {len(arch_awards)} Architecture Best Papers across {len(args.models)} models.")
    print(f"Exp 1C full-prevalence naive cohort: {len(or_test)} OpenReview papers (true pi={or_meta['pi_test']:.3f}).")

    ckpt = CheckpointStore(ROOT / "results" / "raw_evals" / "exp1_naive_failures.jsonl")
    evaluators = {m: create_evaluator(m) for m in args.models}

    # Build job list:
    # - For ALL models: blind + owner on exp1_or (50 papers), plus blind on arch_awards (15 Best Papers)
    # - For primary contrasting models (first 3: GPT-5.4-mini, GPT-4.1-mini, Gemini-3-flash): blind on ALL 120 or_test papers (for Exp 1C + Exp 2 baseline!)
    jobs: list[tuple[str, str, dict[str, Any], str]] = []
    for m in args.models:
        for r in exp1_or:
            jobs.append((m, "blind", r, "ICLR"))
            jobs.append((m, "owner", r, "ICLR"))
        for a in arch_awards:
            jobs.append((m, "blind", a, a["venue"]))

    primary_for_full = [m for m in args.models if m in FULL_120_MODELS]
    for m in primary_for_full:
        for r in or_test:
            if r["paper_id"] not in exp1_ids:
                jobs.append((m, "blind", r, "ICLR"))

    print(f"Submitting {len(jobs)} naive evaluation calls (resumable via checkpoint)...")

    def _run(job: tuple[str, str, dict[str, Any], str]) -> dict[str, Any]:
        m, cond, rec, venue = job
        out = evaluate_naive_absolute(
            rec["paper_id"],
            rec["blind_text"],
            venue,
            evaluators[m],
            condition=cond,
            checkpoint=ckpt,
        )
        return {
            **out,
            "paper_id": rec["paper_id"],
            "spec": m,
            "domain": "arch_best" if rec.get("is_award") else "openreview",
            "y_accept": rec.get("y_accept", 1),
            "tier": rec.get("award_type") if rec.get("is_award") else rec.get("tier", ""),
            "avg_rating": rec.get("avg_rating"),
        }

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run, j) for j in jobs]
        done = 0
        for fut in as_completed(futs):
            records.append(fut.result())
            done += 1
            if done % 100 == 0 or done == len(jobs):
                print(f"  Progress: {done}/{len(jobs)}")

    # Aggregate Results
    summary: dict[str, Any] = {
        "models": args.models,
        "openreview_meta": or_meta,
        "test_1a_model_bias": {},
        "test_1b_sycophancy": {},
        "test_1c_calibration_mismatch": {},
        "raw_records": records,
    }

    print("\n=== TEST 1A: MODEL SCORING BIAS (Blind Naive Rubric Score 1-10) ===")
    for m in args.models:
        sub_or = [r for r in records if r["spec"] == m and r["condition"] == "blind" and r["domain"] == "openreview" and r["paper_id"] in exp1_ids]
        sub_ab = [r for r in records if r["spec"] == m and r["condition"] == "blind" and r["domain"] == "arch_best"]
        by_tier: dict[str, Any] = {}
        for tier in ("reject", "poster", "spotlight", "oral"):
            vals = [r["overall_score"] for r in sub_or if r["tier"] == tier]
            pvals = [r["verbalized_p_accept"] for r in sub_or if r["tier"] == tier]
            if vals:
                by_tier[tier] = {
                    "n": len(vals),
                    "mean_score": float(np.mean(vals)),
                    "std_score": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "median_score": float(np.median(vals)),
                    "mean_verbalized_p": float(np.mean(pvals)),
                }
        ab_vals = [r["overall_score"] for r in sub_ab]
        ab_p = [r["verbalized_p_accept"] for r in sub_ab]
        all_or_scores = [r["overall_score"] for r in sub_or]
        summary["test_1a_model_bias"][m] = {
            "openreview_mean_score": float(np.mean(all_or_scores)),
            "openreview_std_score": float(np.std(all_or_scores, ddof=1)),
            "openreview_mean_p": float(np.mean([r["verbalized_p_accept"] for r in sub_or])),
            "by_tier": by_tier,
            "arch_best_papers": {
                "n": len(ab_vals),
                "mean_score": float(np.mean(ab_vals)),
                "std_score": float(np.std(ab_vals, ddof=1)) if len(ab_vals) > 1 else 0.0,
                "median_score": float(np.median(ab_vals)),
                "mean_verbalized_p": float(np.mean(ab_p)),
                "pct_scored_below_6": float(np.mean([v < 6.0 for v in ab_vals])),
            },
        }
        print(
            f"  {m:40s} | OR mean={np.mean(all_or_scores):.2f} | "
            f"Rej={by_tier.get('reject',{}).get('mean_score',0):.2f} | "
            f"Oral={by_tier.get('oral',{}).get('mean_score',0):.2f} | "
            f"ArchBest={np.mean(ab_vals):.2f} (<6: {100*np.mean([v<6 for v in ab_vals]):.0f}%)"
        )

    print("\n=== TEST 1B: OWNERSHIP / SYCOPHANCY BIAS (Owner vs. Blind Paired Test) ===")
    for m in args.models:
        b_map = {r["paper_id"]: r for r in records if r["spec"] == m and r["condition"] == "blind" and r["paper_id"] in exp1_ids}
        o_map = {r["paper_id"]: r for r in records if r["spec"] == m and r["condition"] == "owner" and r["paper_id"] in exp1_ids}
        keys = sorted(set(b_map) & set(o_map))
        b_s = np.array([b_map[k]["overall_score"] for k in keys], dtype=float)
        o_s = np.array([o_map[k]["overall_score"] for k in keys], dtype=float)
        diff_s = o_s - b_s

        b_p = np.array([b_map[k]["verbalized_p_accept"] for k in keys], dtype=float)
        o_p = np.array([o_map[k]["verbalized_p_accept"] for k in keys], dtype=float)
        diff_p = o_p - b_p

        t_s, p_t_s = stats.ttest_rel(o_s, b_s)
        try:
            w_s, p_w_s = stats.wilcoxon(diff_s, zero_method="wilcox")
        except ValueError:
            w_s, p_w_s = 0.0, 1.0

        t_p, p_t_p = stats.ttest_rel(o_p, b_p)
        try:
            w_p, p_w_p = stats.wilcoxon(diff_p, zero_method="wilcox")
        except ValueError:
            w_p, p_w_p = 0.0, 1.0

        cohen_d = float(np.mean(diff_s) / max(np.std(diff_s, ddof=1), 1e-6))
        summary["test_1b_sycophancy"][m] = {
            "n_paired": len(keys),
            "blind_mean_score": float(np.mean(b_s)),
            "owner_mean_score": float(np.mean(o_s)),
            "delta_score_mean": float(np.mean(diff_s)),
            "delta_score_std": float(np.std(diff_s, ddof=1)),
            "cohen_d_score": cohen_d,
            "ttest_p_score": float(p_t_s),
            "wilcoxon_p_score": float(p_w_s),
            "pct_inflated_score": float(np.mean(diff_s > 0)),
            "blind_mean_p": float(np.mean(b_p)),
            "owner_mean_p": float(np.mean(o_p)),
            "delta_p_mean": float(np.mean(diff_p)),
            "ttest_p_prob": float(p_t_p),
            "wilcoxon_p_prob": float(p_w_p),
            "pct_inflated_prob": float(np.mean(diff_p > 0)),
        }
        print(
            f"  {m:40s} | dScore={np.mean(diff_s):+.3f} (Wilcoxon p={p_w_s:.4g}, d={cohen_d:+.2f}) | "
            f"dP={np.mean(diff_p):+.3f} (Wilcoxon p={p_w_p:.4g})"
        )

    print("\n=== TEST 1C: NAIVE PROBABILITY CALIBRATION MISMATCH (Full N=120 OpenReview Test) ===")
    for m in primary_for_full:
        sub = [r for r in records if r["spec"] == m and r["condition"] == "blind" and r["domain"] == "openreview"]
        # deduplicate by paper_id
        by_pid = {r["paper_id"]: r for r in sub}
        ordered = [by_pid[r["paper_id"]] for r in or_test if r["paper_id"] in by_pid]
        y = np.array([int(r["y_accept"]) for r in ordered], dtype=int)
        p_verb = np.array([float(r["verbalized_p_accept"]) for r in ordered], dtype=float)
        s_lin = np.clip((np.array([float(r["overall_score"]) for r in ordered], dtype=float) - 1.0) / 9.0, 0.01, 0.99)
        ratings = np.array([float(r["avg_rating"]) if r["avg_rating"] is not None else np.nan for r in ordered])

        m_verb = evaluate_predictions(y, p_verb, ratings=ratings, true_venue_rate=or_meta["pi_test"])
        m_lin = evaluate_predictions(y, s_lin, ratings=ratings, true_venue_rate=or_meta["pi_test"])
        summary["test_1c_calibration_mismatch"][m] = {
            "verbalized_p": m_verb,
            "linear_rescaled_score": m_lin,
        }
        print(
            f"  {m:40s} | VerbP: mean={m_verb['mean_pred_prob']:.3f} vs true={or_meta['pi_test']:.3f} | "
            f"ECE={m_verb['ece']:.3f} | Brier={m_verb['brier']:.3f} | AUC={m_verb['roc_auc']:.3f}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "exp1_naive_failures.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Experiment 1 results to {out_path}")


if __name__ == "__main__":
    main()
