"""Held-out ICLR 2025 cross-model benchmark for P-Accept v2.6 (GPT-6.2-Sol vs. GPT-6.2-Astra).

Evaluates the exact canonical N=60 stratified held-out ICLR 2025 test set
(6 Oral, 8 Spotlight, 12 Poster, 34 Reject) using the shipped frozen v2.6
ICLR 2023 calibrators (fitted solely on GPT-6.2-Sol):
  - Stage A: 70k full-body blind text + blind-masked page montages (v3_full_veto)
  - Stage B: Same-field topic_matched K=10 prior-year accepted peers + KV-cached Read-Then-Fork independent 6-aspect ranking
  - Stage C: Parallel bidirectional A/B + B/A Advocate+Skeptic pairwise duels vs. #2 / #5 / #8 anchors
  - Stage D: Frozen v2.6 Bayesian prior-odds + Arbuzov noise scaling + Oracle Consensus Merit P(Accept)

All stages checkpoint every call to `results/raw_evals/` so runs are fully resumable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from p_accept.blind import blind_paper, blind_pdf_file, render_blind_page_montages
from p_accept.calibration import (
    DEFAULT_FORWARD_YEAR_RECENCY_OFFSET,
    PriorAdjustedCalibrator,
    evaluate_predictions,
    predict_fused_with_ci,
)
from p_accept.dossier import TechnicalDossier, extract_dossier
from p_accept.evaluators import CheckpointStore, create_evaluator
from p_accept.fetchers.datasets import select_reference_pool
from p_accept.ranking import (
    run_comparative_ranking,
    run_direct_pairwise_verification,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_EVAL_DIR = ROOT / "results" / "raw_evals"
V26_OUT_DIR = ROOT / "results" / "v26"
ARXIV_DIR = ROOT / "data" / "raw" / "arxiv_iclr2025"

V26_LW_WEIGHTS = ROOT / "configs" / "calibration_weights_v2_codex_gpt-6.2-sol.json"
V26_PW_WEIGHTS = ROOT / "configs" / "calibration_weights_v25_pairwise_sol.json"

PROMPT_VER = "v3_full_veto"
PI_ICLR25_DECIDED = 0.433  # exact decided acceptance rate of the N=60 ICLR 2025 split (26/60)
PI_ICLR25_VENUE = 0.317    # official ICLR 2025 overall acceptance rate
ICLR_NOISE_V = 1.18
ICLR_N_REV = 3.8


def _find_pdf(rec: dict[str, Any]) -> Path | None:
    sp = rec.get("source_path") or ""
    if sp and Path(sp).exists():
        return Path(sp)
    aid = rec.get("arxiv_id") or rec.get("openreview_id") or ""
    pid = rec.get("paper_id", "")
    for cand in [ARXIV_DIR / f"{aid}.pdf", ARXIV_DIR / f"{pid}.pdf"]:
        if cand.exists():
            return cand
    for p in ARXIV_DIR.glob("*.pdf"):
        if aid and aid in p.name:
            return p
        if pid and pid.split("_")[-1] in p.name:
            return p
    return None


def _load_canonical_n60_and_refs() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, float], dict[str, float]]:
    ast_rows = json.loads((ROOT / "results/final_flagship_astra.json").read_text(encoding="utf-8"))["exp2_iclr25"]["rows"]
    sol_rows = json.loads((ROOT / "results/exp2_openreview_calibration.json").read_text(encoding="utf-8"))["models"]["codex:gpt-6.2-sol"]["test_rows"]
    sol_naive_map = {
        r["paper_id"]: float(r["naive_verbalized_p"])
        for r in sol_rows
        if r.get("naive_verbalized_p") is not None
    }
    ast_naive_map = {r["paper_id"]: float(r["naive_p"]) for r in ast_rows if r.get("naive_p") is not None}

    target_ids = [r["paper_id"] for r in ast_rows]
    test_meta_map = {r["paper_id"]: r for r in json.loads((ROOT / "data/processed/openreview_test.json").read_text(encoding="utf-8"))}
    ref_meta = json.loads((ROOT / "data/processed/openreview_test_refs.json").read_text(encoding="utf-8"))

    test_recs: list[dict[str, Any]] = []
    for pid in target_ids:
        rec = test_meta_map[pid]
        pdf_p = _find_pdf(rec)
        if pdf_p is not None:
            test_recs.append({**rec, "pdf_path": str(pdf_p)})
    ref_recs: list[dict[str, Any]] = []
    for r in ref_meta:
        pdf_p = _find_pdf(r)
        if pdf_p is not None:
            ref_recs.append({**r, "pdf_path": str(pdf_p)})
    return test_recs, ref_recs, sol_naive_map, ast_naive_map


def _load_cached_dossiers_by_pid(ckpt_path: Path) -> dict[str, TechnicalDossier]:
    out: dict[str, TechnicalDossier] = {}
    if not ckpt_path.exists():
        return out
    for line in ckpt_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        pk = rec.get("paper_key")
        if pk and isinstance(rec.get("dossier"), dict):
            out[pk] = TechnicalDossier(
                paper_key=pk,
                model=rec.get("model", ""),
                dossier=rec["dossier"],
                prompt_tokens=int(rec.get("prompt_tokens", 0)),
                completion_tokens=int(rec.get("completion_tokens", 0)),
                latency_s=float(rec.get("latency_s", 0.0)),
            )
    return out


def _extract_pdf_dossier_blind(
    pid: str,
    pdf_path: Path,
    evaluator: Any,
    ckpt: CheckpointStore,
    cached_by_pid: dict[str, TechnicalDossier],
    *,
    title: str = "",
    use_vision: bool = True,
) -> tuple[TechnicalDossier, str]:
    """Blind PDF (70k text + 3 blind interior montages) and extract/reuse Stage A dossier."""
    raw = blind_pdf_file(pdf_path, paper_id=pid, title=title, venue="ICLR")
    bp = blind_paper(raw, "Paper_01", max_body_chars=70000, include_title=False, strict=False)

    if pid in cached_by_pid:
        return cached_by_pid[pid], bp.blind_text

    with tempfile.TemporaryDirectory(prefix="p_accept_v26_m_") as td:
        imgs = None
        if use_vision:
            m_paths = render_blind_page_montages(pdf_path, Path(td) / "doc_01", max_montages=3)
            imgs = [str(p) for p in m_paths] if m_paths else None
        dos = extract_dossier(
            pid,
            bp.blind_text,
            evaluator,
            checkpoint=ckpt,
            prompt_version=PROMPT_VER,
            image_paths=imgs,
        )
    return dos, bp.blind_text


def _select_anchors(ref_ordered_keys: list[str], ref_blind_map: dict[str, str], n_anchors: int = 3) -> list[tuple[str, str]]:
    k = len(ref_ordered_keys)
    if k == 0:
        return []
    if k <= n_anchors:
        idxs = list(range(k))
    else:
        idxs = sorted({min(k - 1, max(0, int(round((k - 1) * q)))) for q in (0.15, 0.50, 0.80)})
    return [(ref_ordered_keys[i], ref_blind_map[ref_ordered_keys[i]]) for i in idxs if ref_ordered_keys[i] in ref_blind_map]


def run_single_model(model_spec: str, *, workers: int = 10, limit: int | None = None) -> dict[str, Any]:
    V26_OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_recs, ref_recs, sol_naive_map, ast_naive_map = _load_canonical_n60_and_refs()
    if limit is not None:
        test_recs = test_recs[:limit]

    tag = model_spec.replace(":", "_")
    evaluator = create_evaluator(model_spec)
    # Reuse Sol's existing v2_iclr25 Stage A dossier cache directly (identical prompt_version=v3_full_veto!)
    ckpt_dos_path = RAW_EVAL_DIR / f"v2_iclr25_dossiers_{tag}.jsonl"
    ckpt_dos = CheckpointStore(ckpt_dos_path)
    cached_by_pid = _load_cached_dossiers_by_pid(ckpt_dos_path)
    ckpt_rk = CheckpointStore(RAW_EVAL_DIR / f"v26_iclr25_indep_ranking_topic_matched_{tag}.jsonl")
    ckpt_pw = CheckpointStore(RAW_EVAL_DIR / f"v26_iclr25_bidir_pairwise_topic_matched_{tag}.jsonl")

    all_recs = {r["paper_id"]: r for r in test_recs + ref_recs}
    n_cached = sum(1 for pid in all_recs if pid in cached_by_pid)
    print(f"[v2.6 ICLR25 {model_spec}] Stage A: {len(all_recs)} PDFs ({n_cached} cached, {len(all_recs)-n_cached} to extract, workers={workers})...", flush=True)

    dossiers: dict[str, TechnicalDossier] = {}
    blind_texts: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(_extract_pdf_dossier_blind, pid, Path(rec["pdf_path"]), evaluator, ckpt_dos, cached_by_pid, title=rec.get("title", ""), use_vision=True): pid
            for pid, rec in all_recs.items()
        }
        done = 0
        for fut in as_completed(futs):
            pid = futs[fut]
            try:
                dos, btxt = fut.result()
                dossiers[pid] = dos
                blind_texts[pid] = btxt
            except Exception as exc:
                print(f"  [WARN {model_spec}] Stage A failed for {pid}: {exc}", flush=True)
            done += 1
            if done % 20 == 0 or done == len(all_recs):
                print(f"  [{model_spec}] Stage A: {done}/{len(all_recs)}", flush=True)

    valid_refs = [r for r in ref_recs if r["paper_id"] in dossiers]
    valid_tests = [r for r in test_recs if r["paper_id"] in dossiers]
    cal_lw = PriorAdjustedCalibrator.load(V26_LW_WEIGHTS)
    cal_pw = PriorAdjustedCalibrator.load(V26_PW_WEIGHTS)

    print(f"[v2.6 ICLR25 {model_spec}] Stage B+C: {len(valid_tests)} test PDFs (same-field K=10, Read-Then-Fork + bidir A/B+B/A)...", flush=True)

    def _eval_one(rec: dict[str, Any]) -> dict[str, Any]:
        pid = rec["paper_id"]
        det_seed = int(hashlib.sha256(f"v26ref:iclr25:{pid}".encode("utf-8")).hexdigest()[:16], 16)
        q = (rec.get("title", "") + "\n" + (rec.get("abstract_snippet") or rec.get("blind_text", "")[:2500])).strip()
        chosen = select_reference_pool(q, valid_refs, k=10, strategy="topic_matched", seed=det_seed, exclude_id=pid)
        ref_doss = [dossiers[r["paper_id"]] for r in chosen]

        rk = run_comparative_ranking(
            dossiers[pid],
            ref_doss,
            evaluator,
            n_permutations=1,
            seed=42,
            checkpoint=ckpt_rk,
            prompt_version=PROMPT_VER,
            workers=3,
            independent_dims=True,
        )
        anchors = _select_anchors(rk.ref_ordered_keys, blind_texts, n_anchors=3)
        pw = run_direct_pairwise_verification(
            pid,
            blind_texts[pid],
            anchors,
            evaluator,
            seed=42,
            checkpoint=ckpt_pw,
            bidirectional=True,
            workers=3,
        )

        feats = rk.feature_dict_v2()
        pw_feats = {"pw_win_rate": pw.pw_win_rate, "pw_margin_mean": pw.pw_margin_mean}

        # Evaluate at BOTH exact decided split rate (0.433, for calibration metrics) AND official ICLR 2025 rate (0.317, user-facing)
        pred_split = predict_fused_with_ci(
            cal_lw,
            cal_pw,
            feats,
            pw_feats,
            venue_accept_rate=PI_ICLR25_DECIDED,
            alpha_pw=0.35,
            venue_noise_ratio=ICLR_NOISE_V,
            venue_n_reviewers=ICLR_N_REV,
            recency_logit_offset=0.0,
            k_refs=len(chosen),
            perm_std_overall=rk.perm_std_overall,
            seed=42,
        )
        pred_venue = predict_fused_with_ci(
            cal_lw,
            cal_pw,
            feats,
            pw_feats,
            venue_accept_rate=PI_ICLR25_VENUE,
            alpha_pw=0.35,
            venue_noise_ratio=ICLR_NOISE_V,
            venue_n_reviewers=ICLR_N_REV,
            recency_logit_offset=DEFAULT_FORWARD_YEAR_RECENCY_OFFSET,
            k_refs=len(chosen),
            perm_std_overall=rk.perm_std_overall,
            seed=42,
        )
        naive_map = sol_naive_map if "sol" in model_spec else ast_naive_map
        return {
            "paper_id": pid,
            "y_accept": int(rec["y_accept"]),
            "tier": rec["tier"],
            "avg_rating": rec.get("avg_rating"),
            "naive_p": naive_map.get(pid),
            "ref_ids": [r["paper_id"] for r in chosen],
            "features_v2": feats,
            "dim_percentiles": rk.dim_percentiles,
            "pw_win_rate": pw.pw_win_rate,
            "pw_margin_mean": pw.pw_margin_mean,
            "swap_consistency_rate": pw.swap_consistency_rate,
            "p_oracle_split": pred_split["p_accept"],
            "p_1shot_split": pred_split["p_single_shot"],
            "p_oracle_venue": pred_venue["p_accept"],
            "p_1shot_venue": pred_venue["p_single_shot"],
            "p_listwise_venue": pred_venue["p_listwise"],
            "p_pairwise_venue": pred_venue["p_pairwise"],
        }

    rows: list[dict[str, Any]] = []
    outer_w = max(2, workers // 2)
    with ThreadPoolExecutor(max_workers=outer_w) as ex:
        futs = [ex.submit(_eval_one, rec) for rec in valid_tests]
        done = 0
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 10 == 0 or done == len(valid_tests):
                print(f"  [{model_spec}] Stage B+C progress: {done}/{len(valid_tests)}", flush=True)

    rows.sort(key=lambda r: r["paper_id"])
    y = np.array([r["y_accept"] for r in rows], dtype=int)
    p_1shot = np.array([r["p_1shot_split"] for r in rows], dtype=float)
    p_oracle_v = np.array([r["p_oracle_venue"] for r in rows], dtype=float)
    p_1shot_v = np.array([r["p_1shot_venue"] for r in rows], dtype=float)
    ratings = np.array([np.nan if r["avg_rating"] is None else float(r["avg_rating"]) for r in rows], dtype=float)

    metrics_1shot = evaluate_predictions(y, p_1shot, ratings=ratings, true_venue_rate=PI_ICLR25_DECIDED)
    metrics_oracle = evaluate_predictions(y, p_oracle_v, ratings=ratings, true_venue_rate=PI_ICLR25_VENUE)

    tier_oracle: dict[str, float] = {}
    tier_1shot: dict[str, float] = {}
    for t in ["reject", "poster", "spotlight", "oral"]:
        sub = [r for r in rows if r["tier"] == t]
        if sub:
            tier_oracle[t] = float(np.mean([r["p_oracle_venue"] for r in sub]))
            tier_1shot[t] = float(np.mean([r["p_1shot_venue"] for r in sub]))

    out = {
        "model": model_spec,
        "n": len(rows),
        "metrics_1shot_split": metrics_1shot,
        "metrics_oracle_venue": metrics_oracle,
        "tier_mean_oracle": tier_oracle,
        "tier_mean_1shot": tier_1shot,
        "mean_swap_consistency": float(np.mean([r["swap_consistency_rate"] for r in rows])),
        "rows": rows,
    }
    out_p = V26_OUT_DIR / f"v26_iclr25_N{len(rows)}_{tag}.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"\n[DONE {model_spec}] N={len(rows)} | AUROC={metrics_1shot['roc_auc']:.3f} | "
        f"1-shot ECE={metrics_1shot['ece']:.3f} | Spearman={metrics_1shot.get('spearman_rating', 0):.3f}\n"
        f"  Oracle tier means (pi=31.7%): " + " < ".join(f"{t}={tier_oracle.get(t,0)*100:.1f}%" for t in ["reject", "poster", "spotlight", "oral"]) +
        f"\n  Saved -> {out_p}",
        flush=True,
    )
    return out


def merge_crossmodel(sol_path: Path, ast_path: Path) -> None:
    sol = json.loads(sol_path.read_text(encoding="utf-8"))
    ast = json.loads(ast_path.read_text(encoding="utf-8"))
    s_map = {r["paper_id"]: r for r in sol["rows"]}
    a_map = {r["paper_id"]: r for r in ast["rows"]}
    common = sorted(set(s_map) & set(a_map))

    def _align_stats(xs: list[float], ys: list[float]) -> dict[str, float]:
        xa, ya = np.array(xs, dtype=float), np.array(ys, dtype=float)
        rho = float(spearmanr(xa, ya).statistic)
        pear = float(np.corrcoef(xa, ya)[0, 1])
        return {
            "mean_gap": float(abs(xa.mean() - ya.mean())),
            "mae": float(np.mean(np.abs(xa - ya))),
            "spearman": rho,
            "pearson": pear,
            "x_mean": float(xa.mean()),
            "y_mean": float(ya.mean()),
        }

    sol_rows_e2 = json.loads((ROOT / "results/exp2_openreview_calibration.json").read_text(encoding="utf-8"))["models"]["codex:gpt-6.2-sol"]["test_rows"]
    sol_naive_fallback = {
        r["paper_id"]: float(r["naive_verbalized_p"])
        for r in sol_rows_e2
        if r.get("naive_verbalized_p") is not None
    }
    matched_rows = []
    for pid in common:
        sr, ar = s_map[pid], a_map[pid]
        matched_rows.append(
            {
                "paper_id": pid,
                "y_accept": sr["y_accept"],
                "tier": sr["tier"],
                "avg_rating": sr["avg_rating"],
                "sol_naive_p": sr["naive_p"] if sr["naive_p"] is not None else sol_naive_fallback.get(pid),
                "astra_naive_p": ar["naive_p"],
                "sol_p_oracle": sr["p_oracle_venue"],
                "astra_p_oracle": ar["p_oracle_venue"],
                "sol_p_1shot": sr["p_1shot_venue"],
                "astra_p_1shot": ar["p_1shot_venue"],
                "ens_p_oracle": 0.5 * (sr["p_oracle_venue"] + ar["p_oracle_venue"]),
                "ens_p_1shot": 0.5 * (sr["p_1shot_venue"] + ar["p_1shot_venue"]),
            }
        )

    valid_naive = [r for r in matched_rows if r["sol_naive_p"] is not None and r["astra_naive_p"] is not None]
    y = np.array([r["y_accept"] for r in matched_rows], dtype=int)
    ratings = np.array([np.nan if r["avg_rating"] is None else float(r["avg_rating"]) for r in matched_rows], dtype=float)
    ens_metrics = evaluate_predictions(y, np.array([r["ens_p_oracle"] for r in matched_rows]), ratings=ratings, true_venue_rate=PI_ICLR25_VENUE)

    summary = {
        "n_matched": len(matched_rows),
        "sol_summary": {k: sol[k] for k in ["model", "n", "metrics_1shot_split", "metrics_oracle_venue", "tier_mean_oracle", "tier_mean_1shot", "mean_swap_consistency"]},
        "astra_summary": {k: ast[k] for k in ["model", "n", "metrics_1shot_split", "metrics_oracle_venue", "tier_mean_oracle", "tier_mean_1shot", "mean_swap_consistency"]},
        "ensemble_metrics_oracle": ens_metrics,
        "inter_model": {
            "naive": _align_stats([r["sol_naive_p"] for r in valid_naive], [r["astra_naive_p"] for r in valid_naive]),
            "v26_oracle": _align_stats([r["sol_p_oracle"] for r in matched_rows], [r["astra_p_oracle"] for r in matched_rows]),
            "v26_1shot": _align_stats([r["sol_p_1shot"] for r in matched_rows], [r["astra_p_1shot"] for r in matched_rows]),
        },
        "rows": matched_rows,
    }
    out_p = V26_OUT_DIR / f"v26_iclr25_crossmodel_N{len(matched_rows)}.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== CROSS-MODEL MERGE (N={len(matched_rows)}) -> {out_p} ===")
    print("  Naive     :", summary["inter_model"]["naive"])
    print("  v2.6 Orac :", summary["inter_model"]["v26_oracle"])
    print("  v2.6 1sht :", summary["inter_model"]["v26_1shot"])
    print(f"  Ensemble AUROC={ens_metrics['roc_auc']:.3f}, Spearman={ens_metrics.get('spearman_rating', 0):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="Run a single model (e.g. codex:gpt-6.2-sol or codex:gpt-6.2-astra)")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--merge", action="store_true", help="Merge Sol & Astra outputs into cross-model summary")
    args = ap.parse_args()

    if args.merge:
        sol_p = sorted(V26_OUT_DIR.glob("v26_iclr25_N*_codex_gpt-6.2-sol.json"))[-1]
        ast_p = sorted(V26_OUT_DIR.glob("v26_iclr25_N*_codex_gpt-6.2-astra.json"))[-1]
        merge_crossmodel(sol_p, ast_p)
    elif args.model:
        run_single_model(args.model, workers=args.workers, limit=args.limit)
    else:
        raise SystemExit("Pass --model <spec> or --merge")


if __name__ == "__main__":
    main()
