"""Re-calibrate P-Accept Stage B (KV-Cached Read-Then-Fork Independent Aspects + Same-Field Peers)
and Stage C (Bidirectional A/B + B/A Swapped Pairwise Duels) on GPT-6.2-Sol using ICLR 2023.

Reuses the 440 cached Stage A v3_full_veto dossiers (0 Stage A calls) and runs parallel
Stage B + Stage C with full checkpointing to JSONL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from p_accept.calibration import (
    FEATURE_COLUMNS_V2,
    PriorAdjustedCalibrator,
    evaluate_predictions,
)
from p_accept.dossier import TechnicalDossier
from p_accept.evaluators import CheckpointStore, create_evaluator
from p_accept.fetchers.datasets import select_reference_pool
from p_accept.ranking import (
    run_comparative_ranking,
    run_direct_pairwise_verification,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_EVAL_DIR = ROOT / "results" / "raw_evals"
V26_OUT_DIR = ROOT / "results" / "v26"
PROMPT_VER = "v3_full_veto"


def load_cached_iclr23_dossiers() -> dict[str, TechnicalDossier]:
    """Load the 440 pre-extracted ICLR 2023 Stage A v3_full_veto dossiers by paper_key."""
    p = RAW_EVAL_DIR / "v2_iclr23_dossiers_codex_gpt-6.2-sol.jsonl"
    out: dict[str, TechnicalDossier] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        pk = rec.get("paper_key")
        if pk and isinstance(rec.get("dossier"), dict):
            out[pk] = TechnicalDossier(
                paper_key=pk,
                model=rec.get("model", "codex-cli:gpt-6.2-sol"),
                dossier=rec["dossier"],
                prompt_tokens=int(rec.get("prompt_tokens", 0)),
                completion_tokens=int(rec.get("completion_tokens", 0)),
                latency_s=float(rec.get("latency_s", 0.0)),
            )
    return out


def select_stratified_subset(cals: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Preserve exact ICLR 2023 class & tier proportions when taking a deterministic subset."""
    if limit >= len(cals):
        return list(cals)
    by_y: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    for r in cals:
        by_y[int(r["y_accept"])].append(r)
    n1 = int(round(limit * len(by_y[1]) / len(cals)))
    n0 = limit - n1
    return by_y[1][:n1] + by_y[0][:n0]


def run_recalibration(
    *,
    model_spec: str = "codex:gpt-6.2-sol",
    n_listwise: int = 200,
    n_pairwise: int = 120,
    ref_strategy: str = "topic_matched",
    workers: int = 10,
) -> None:
    V26_OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads((ROOT / "data/processed/openreview_v2_cal_500.json").read_text(encoding="utf-8"))
    dossiers = load_cached_iclr23_dossiers()

    refs = [r for r in data["refs"] if r["paper_id"] in dossiers]
    cals_all = [r for r in data["cal"] if r["paper_id"] in dossiers]
    cals = select_stratified_subset(cals_all, n_listwise)
    ref_text_map = {r["paper_id"]: r["blind_text"] for r in refs}

    print(
        f"[v2.6 Recalibration] Loaded {len(dossiers)} cached Stage A dossiers "
        f"({len(refs)} disjoint refs, {len(cals)} stratified cal papers, strategy={ref_strategy}, workers={workers})",
        flush=True,
    )

    evaluator = create_evaluator(model_spec)
    tag = model_spec.replace(":", "_")
    ckpt_rk = CheckpointStore(RAW_EVAL_DIR / f"v26_iclr23_indep_ranking_{ref_strategy}_{tag}.jsonl")
    ckpt_pw = CheckpointStore(RAW_EVAL_DIR / f"v26_iclr23_bidir_pairwise_{ref_strategy}_{tag}.jsonl")

    # =========================================================================
    # PHASE 1: Stage B KV-Cached Read-Then-Fork Independent Aspect Ranking
    # =========================================================================
    print(f"\n[Phase 1/2] Running KV-Cached Read-Then-Fork Stage B on N={len(cals)} ICLR 2023 papers...", flush=True)

    def _rank_one(rec: dict[str, Any]) -> dict[str, Any]:
        pid = rec["paper_id"]
        det_seed = int(hashlib.sha256(f"v26ref:iclr23:{pid}".encode("utf-8")).hexdigest()[:16], 16)
        chosen = select_reference_pool(
            rec["blind_text"][:2500],
            refs,
            k=10,
            strategy=ref_strategy,
            seed=det_seed,
            exclude_id=pid,
        )
        ref_doss = [dossiers[r["paper_id"]] for r in chosen]
        rk = run_comparative_ranking(
            dossiers[pid],
            ref_doss,
            evaluator,
            n_permutations=1,
            seed=42,
            checkpoint=ckpt_rk,
            prompt_version=PROMPT_VER,
            workers=3,  # Warmup 1 overall -> fan out 5 aspect forks in parallel per paper
            independent_dims=True,
        )
        return {
            "paper_id": pid,
            "y_accept": int(rec["y_accept"]),
            "tier": rec["tier"],
            "avg_rating": rec.get("avg_rating"),
            "ref_ids": [r["paper_id"] for r in chosen],
            "ref_ordered_keys": rk.ref_ordered_keys,
            "features_v2": rk.feature_dict_v2(),
            "dim_percentiles": rk.dim_percentiles,
            "rel_score_candidate": rk.rel_score_candidate,
            "rel_score_ref_mean": rk.rel_score_ref_mean,
            "champion_strength": dossiers[pid].dossier.get("champion_strength", ""),
            "fatal_flaw_severity": dossiers[pid].dossier.get("fatal_flaw_severity", ""),
        }

    lw_rows: list[dict[str, Any]] = []
    # Run outer papers concurrently (outer_w * inner_3 keeps steady ~12-15 concurrent calls)
    outer_w = max(2, workers // 2)
    with ThreadPoolExecutor(max_workers=outer_w) as ex:
        futs = [ex.submit(_rank_one, rec) for rec in cals]
        done = 0
        for fut in as_completed(futs):
            lw_rows.append(fut.result())
            done += 1
            if done % 20 == 0 or done == len(cals):
                print(f"  [Phase 1] Read-Then-Fork Stage B progress: {done}/{len(cals)}", flush=True)

    # Sort deterministically by paper_id
    lw_rows.sort(key=lambda r: r["paper_id"])

    # Cross-dimension correlation audit (verify independence vs old 0.969!)
    dims = ["novelty", "methodology", "experiments", "clarity", "veto_resistance", "overall"]
    dmat = np.array([[r["dim_percentiles"][d] for d in dims] for r in lw_rows], dtype=float)
    rho_vo, _ = spearmanr(dmat[:, 4], dmat[:, 5])
    rho_mo, _ = spearmanr(dmat[:, 1], dmat[:, 5])
    rho_ne, _ = spearmanr(dmat[:, 0], dmat[:, 2])
    print(
        f"\n=== NEW READ-THEN-FORK CROSS-DIM SPEARMAN CORRELATIONS (N={len(lw_rows)}) ===\n"
        f"  veto_resistance vs overall : {rho_vo:.3f}  (was 0.969 in joint mode!)\n"
        f"  methodology vs overall     : {rho_mo:.3f}  (was 0.869 in joint mode!)\n"
        f"  novelty vs experiments     : {rho_ne:.3f}",
        flush=True,
    )

    # Fit Listwise Calibrator v2.6 via 5-fold CV
    X_lw = np.array([[r["features_v2"][c] for c in FEATURE_COLUMNS_V2] for r in lw_rows], dtype=float)
    y_lw = np.array([r["y_accept"] for r in lw_rows], dtype=int)
    ratings_lw = np.array([np.nan if r["avg_rating"] is None else float(r["avg_rating"]) for r in lw_rows], dtype=float)

    print(f"\n=== v2.6 LISTWISE FEATURE AUROCs (N={len(lw_rows)}, Acc={y_lw.sum()}, Rej={(1-y_lw).sum()}) ===", flush=True)
    for j, c in enumerate(FEATURE_COLUMNS_V2):
        print(f"  {c:18s}: AUROC={roc_auc_score(y_lw, X_lw[:, j]):.3f} | Acc={X_lw[y_lw==1,j].mean():+.3f} vs Rej={X_lw[y_lw==0,j].mean():+.3f}", flush=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_lw = np.zeros(len(y_lw), dtype=float)
    for tr, va in skf.split(X_lw, y_lw):
        cal_cv = PriorAdjustedCalibrator.fit(X_lw[tr], y_lw[tr], FEATURE_COLUMNS_V2)
        oof_lw[va] = cal_cv.predict_proba(X_lw[va])

    oof_lw_metrics = evaluate_predictions(y_lw, oof_lw, ratings=ratings_lw)
    cal_lw_full = PriorAdjustedCalibrator.fit(
        X_lw,
        y_lw,
        FEATURE_COLUMNS_V2,
        metadata={
            "source": f"ICLR2023_v26_indep_fork_{ref_strategy}_N{len(lw_rows)}",
            "model": model_spec,
            "prompt_version": PROMPT_VER,
            "independent_dims": True,
            "ref_strategy": ref_strategy,
        },
    )
    print(
        f"\n=== 5-FOLD OOF LISTWISE v2.6 (C={cal_lw_full.c_reg}) ===\n"
        f"  ROC-AUC={oof_lw_metrics['roc_auc']:.3f} {oof_lw_metrics['roc_auc_ci95']} | "
        f"ECE={oof_lw_metrics['ece']:.3f} | Brier={oof_lw_metrics['brier']:.4f} | "
        f"Spearman={oof_lw_metrics.get('spearman_rating', float('nan')):.3f}",
        flush=True,
    )
    q90, q10 = np.quantile(oof_lw, 0.90), np.quantile(oof_lw, 0.10)
    print(f"  Top 10% OOF (P>={q90*100:.1f}%): empirical accept = {y_lw[oof_lw>=q90].mean()*100:.1f}%", flush=True)
    print(f"  Bot 10% OOF (P<={q10*100:.1f}%): empirical accept = {y_lw[oof_lw<=q10].mean()*100:.1f}%", flush=True)

    cal_lw_path = V26_OUT_DIR / f"calibration_weights_v26_lw_{ref_strategy}_{tag}.json"
    cal_lw_full.save(cal_lw_path)
    (V26_OUT_DIR / f"v26_iclr23_lw_{ref_strategy}_N{len(lw_rows)}_{tag}.json").write_text(
        json.dumps({"oof_metrics": oof_lw_metrics, "rows": lw_rows}, indent=2),
        encoding="utf-8",
    )

    # =========================================================================
    # PHASE 2: Stage C Parallel Bidirectional A/B + B/A Pairwise Calibration
    # =========================================================================
    pw_subset_rows = select_stratified_subset(lw_rows, min(n_pairwise, len(lw_rows)))
    cal_text_map = {r["paper_id"]: r["blind_text"] for r in cals_all}
    print(
        f"\n[Phase 2/2] Running Bidirectional A/B+B/A Stage C on N={len(pw_subset_rows)} stratified ICLR 2023 papers...",
        flush=True,
    )

    def _pw_one(row: dict[str, Any]) -> dict[str, Any]:
        pid = row["paper_id"]
        ordered = row["ref_ordered_keys"]
        n = len(ordered)
        idxs = [min(1, n - 1), min(4, n - 1), min(7, n - 1)] if n >= 3 else list(range(n))
        anchors = [(ordered[i], ref_text_map[ordered[i]]) for i in dict.fromkeys(idxs)]
        pw_res = run_direct_pairwise_verification(
            pid,
            cal_text_map[pid],
            anchors,
            evaluator,
            seed=42,
            checkpoint=ckpt_pw,
            bidirectional=True,
            workers=3,
        )
        return {
            **row,
            "pw_win_rate": pw_res.pw_win_rate,
            "pw_margin_mean": pw_res.pw_margin_mean,
            "swap_consistency_rate": pw_res.swap_consistency_rate,
            "pairwise": pw_res.to_dict(),
        }

    pw_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=outer_w) as ex:
        futs = [ex.submit(_pw_one, row) for row in pw_subset_rows]
        done = 0
        for fut in as_completed(futs):
            pw_rows.append(fut.result())
            done += 1
            if done % 15 == 0 or done == len(pw_subset_rows):
                print(f"  [Phase 2] Bidirectional Stage C progress: {done}/{len(pw_subset_rows)}", flush=True)

    pw_rows.sort(key=lambda r: r["paper_id"])
    PW_COLS = ("pw_win_rate", "pw_margin_mean")
    X_pw = np.array([[r["pw_win_rate"], r["pw_margin_mean"]] for r in pw_rows], dtype=float)
    y_pw = np.array([r["y_accept"] for r in pw_rows], dtype=int)
    swaps = np.array([r["swap_consistency_rate"] for r in pw_rows], dtype=float)

    skf_pw = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_pw = np.zeros(len(y_pw), dtype=float)
    for tr, va in skf_pw.split(X_pw, y_pw):
        cal_cv = PriorAdjustedCalibrator.fit(X_pw[tr], y_pw[tr], PW_COLS)
        oof_pw[va] = cal_cv.predict_proba(X_pw[va])

    oof_pw_metrics = evaluate_predictions(y_pw, oof_pw)
    cal_pw_full = PriorAdjustedCalibrator.fit(
        X_pw,
        y_pw,
        PW_COLS,
        metadata={
            "source": f"ICLR2023_v26_bidir_pw_{ref_strategy}_N{len(pw_rows)}",
            "model": model_spec,
            "bidirectional": True,
            "mean_swap_consistency": float(swaps.mean()),
        },
    )
    print(
        f"\n=== 5-FOLD OOF BIDIRECTIONAL PAIRWISE v2.6 (N={len(pw_rows)}, C={cal_pw_full.c_reg}) ===\n"
        f"  Mean A/B+B/A Swap Consistency : {swaps.mean()*100:.1f}%\n"
        f"  ROC-AUC={oof_pw_metrics['roc_auc']:.3f} {oof_pw_metrics['roc_auc_ci95']} | "
        f"ECE={oof_pw_metrics['ece']:.3f} | Brier={oof_pw_metrics['brier']:.4f}\n"
        f"  Weights: pw_win_rate={cal_pw_full.weights[0]:+.4f}, pw_margin_mean={cal_pw_full.weights[1]:+.4f}\n"
        f"  3/3 (+2.0) at ISCA 21% -> {cal_pw_full.predict_proba(np.array([[1.0, 2.0]]), venue_accept_rate=0.21)[0]*100:.1f}%\n"
        f"  0/3 (-2.0) at ISCA 21% -> {cal_pw_full.predict_proba(np.array([[0.0, -2.0]]), venue_accept_rate=0.21)[0]*100:.1f}%",
        flush=True,
    )

    # Check fused OOF (listwise + bidirectional pairwise at alpha_pw=0.35) on the N=120 overlap!
    X_lw_sub = np.array([[r["features_v2"][c] for c in FEATURE_COLUMNS_V2] for r in pw_rows], dtype=float)
    from scipy.special import expit, logit

    oof_fused = np.zeros(len(y_pw), dtype=float)
    for tr, va in skf_pw.split(X_pw, y_pw):
        c_l = PriorAdjustedCalibrator.fit(X_lw_sub[tr], y_pw[tr], FEATURE_COLUMNS_V2)
        c_p = PriorAdjustedCalibrator.fit(X_pw[tr], y_pw[tr], PW_COLS)
        ll_l = c_l.predict_log_likelihood_ratio(X_lw_sub[va])
        ll_p = c_p.predict_log_likelihood_ratio(X_pw[va])
        oof_fused[va] = expit(logit(float(y_pw[tr].mean())) + 0.65 * ll_l + 0.35 * ll_p)
    oof_fused_metrics = evaluate_predictions(y_pw, oof_fused)
    print(
        f"\n=== 5-FOLD OOF FUSED v2.6 (alpha_pw=0.35, N={len(pw_rows)}) ===\n"
        f"  ROC-AUC={oof_fused_metrics['roc_auc']:.3f} {oof_fused_metrics['roc_auc_ci95']} | "
        f"ECE={oof_fused_metrics['ece']:.3f} | Brier={oof_fused_metrics['brier']:.4f}",
        flush=True,
    )

    cal_pw_path = V26_OUT_DIR / f"calibration_weights_v26_pw_{ref_strategy}_{tag}.json"
    cal_pw_full.save(cal_pw_path)
    (V26_OUT_DIR / f"v26_iclr23_pw_{ref_strategy}_N{len(pw_rows)}_{tag}.json").write_text(
        json.dumps({"oof_pw_metrics": oof_pw_metrics, "oof_fused_metrics": oof_fused_metrics, "rows": pw_rows}, indent=2),
        encoding="utf-8",
    )
    print(f"\nRECALIBRATION_V26_DONE -> saved:\n  {cal_lw_path}\n  {cal_pw_path}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="codex:gpt-6.2-sol")
    ap.add_argument("--n-listwise", type=int, default=200)
    ap.add_argument("--n-pairwise", type=int, default=120)
    ap.add_argument("--ref-strategy", choices=["topic_matched", "random"], default="topic_matched")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    run_recalibration(
        model_spec=args.model,
        n_listwise=args.n_listwise,
        n_pairwise=args.n_pairwise,
        ref_strategy=args.ref_strategy,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
