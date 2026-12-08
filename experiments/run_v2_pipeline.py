"""P-Accept v2 Pipeline: Full-Paper + Blind-Masked Vision + Veto-Aware Calibration.

Supports modular, resumable, checkpointed execution across:
  - iclr23_cal    : Full-body (70k chars) ICLR 2023 calibration (pilot limit=60 or full limit=400+, M=1)
  - iclr25_test   : Held-out ICLR 2025 PDFs (70k chars + blind-masked page montages, M=1)
  - arch_val      : Zero-shot Architecture Best vs. Regular PDFs (70k chars + blind-masked vision, M=1)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from p_accept.blind import blind_paper, blind_pdf_file, render_blind_page_montages
from p_accept.calibration import (
    FEATURE_COLUMNS_V2,
    PriorAdjustedCalibrator,
    bootstrap_ci,
    clip_prob,
    evaluate_predictions,
    expected_calibration_error,
)
from p_accept.cli import lookup_venue_accept_rate
from p_accept.dossier import TechnicalDossier, extract_dossier
from p_accept.evaluators import CheckpointStore, create_evaluator
from p_accept.fetchers.datasets import select_reference_pool
from p_accept.ranking import DIMENSIONS_V2, run_comparative_ranking

ROOT = Path(__file__).resolve().parents[1]
RAW_EVAL_DIR = ROOT / "results" / "raw_evals"
V2_OUT_DIR = ROOT / "results" / "v2"
V2_WEIGHTS_PATH = ROOT / "configs" / "calibration_weights_v2_codex_gpt-6.2-sol.json"
MONTAGE_CACHE = ROOT / "data" / "cache" / "v2_montages"

PROMPT_VER = "v3_full_veto"
MAX_BODY_CHARS = 70000


def _ensure_montages(pdf_path: Path, cache_tag: str, max_montages: int = 3) -> list[Path]:
    out_dir = MONTAGE_CACHE / cache_tag
    existing = sorted(out_dir.glob("*.jpg")) if out_dir.exists() else []
    if existing:
        return existing
    return render_blind_page_montages(pdf_path, out_dir, max_montages=max_montages)


def _extract_pdf_dossier(
    paper_key: str,
    pdf_path: Path,
    evaluator: Any,
    ckpt: CheckpointStore,
    *,
    title: str = "",
    venue: str = "",
    use_vision: bool = True,
) -> TechnicalDossier:
    # Fast cache check BEFORE touching PDF/images so resume is instant
    cache_key = CheckpointStore.make_key(
        "dossier", PROMPT_VER, "vis" if use_vision else "txt", evaluator.provider, evaluator.model, paper_key
    )
    cached = ckpt.get(cache_key)
    if cached is not None and isinstance(cached.get("dossier"), dict):
        return TechnicalDossier(
            paper_key=paper_key,
            model=cached.get("model", evaluator.model),
            dossier=cached["dossier"],
            prompt_tokens=int(cached.get("prompt_tokens", 0)),
            completion_tokens=int(cached.get("completion_tokens", 0)),
            latency_s=float(cached.get("latency_s", 0.0)),
        )

    raw = blind_pdf_file(pdf_path, paper_id=paper_key, title=title, venue=venue)
    bp = blind_paper(raw, "Manuscript", max_body_chars=MAX_BODY_CHARS, include_title=False, strict=True)
    imgs = _ensure_montages(pdf_path, paper_key, max_montages=3) if use_vision else None
    return extract_dossier(
        paper_key,
        bp.blind_text,
        evaluator,
        checkpoint=ckpt,
        prompt_version=PROMPT_VER,
        image_paths=imgs,
    )


def run_iclr23_cal(model_spec: str, limit: int = 500, n_refs_pool: int = 50, workers: int = 12) -> dict[str, Any]:
    data = json.loads((ROOT / "data/processed/openreview_v2_cal_500.json").read_text())
    refs = data["refs"][:n_refs_pool]
    cals = data["cal"][:limit]

    evaluator = create_evaluator(model_spec)
    tag = model_spec.replace(":", "_")
    ckpt_dos = CheckpointStore(RAW_EVAL_DIR / f"v2_iclr23_dossiers_{tag}.jsonl")
    ckpt_rk = CheckpointStore(RAW_EVAL_DIR / f"v2_iclr23_ranking_{tag}.jsonl")

    all_papers = {r["paper_id"]: r for r in refs + cals}
    all_pids = sorted(all_papers.keys())
    print(f"[v2 ICLR23 cal] Stage A: {len(all_pids)} full-body papers (limit={limit}, refs={len(refs)}, workers={workers})...")

    dossiers: dict[str, TechnicalDossier] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(
                extract_dossier,
                pid,
                all_papers[pid]["blind_text"],
                evaluator,
                checkpoint=ckpt_dos,
                prompt_version=PROMPT_VER,
            ): pid
            for pid in all_pids
        }
        done = 0
        for fut in as_completed(futs):
            pid = futs[fut]
            dossiers[pid] = fut.result()
            done += 1
            if done % 25 == 0 or done == len(all_pids):
                print(f"  Stage A progress: {done}/{len(all_pids)}", flush=True)

    print(f"[v2 ICLR23 cal] Stage B: ranking {len(cals)} papers vs K=10 refs (M=1, workers={workers})...")

    def _rank_one(rec: dict[str, Any]) -> dict[str, Any]:
        pid = rec["paper_id"]
        det_seed = int(hashlib.sha256(f"v2ref:iclr23:{pid}".encode("utf-8")).hexdigest()[:16], 16)
        chosen = select_reference_pool(rec["blind_text"][:2000], refs, k=10, strategy="random", seed=det_seed, exclude_id=pid)
        ref_doss = [dossiers[r["paper_id"]] for r in chosen]
        rk = run_comparative_ranking(
            dossiers[pid],
            ref_doss,
            evaluator,
            n_permutations=1,
            seed=42,
            checkpoint=ckpt_rk,
            prompt_version=PROMPT_VER,
        )
        return {
            "paper_id": pid,
            "y_accept": rec["y_accept"],
            "tier": rec["tier"],
            "avg_rating": rec["avg_rating"],
            "ref_ids": [r["paper_id"] for r in chosen],
            "features_v2": rk.feature_dict_v2(),
            "dim_percentiles": rk.dim_percentiles,
            "rel_score_candidate": rk.rel_score_candidate,
            "rel_score_ref_mean": rk.rel_score_ref_mean,
            "champion_strength": dossiers[pid].dossier.get("champion_strength", ""),
            "fatal_flaw_severity": dossiers[pid].dossier.get("fatal_flaw_severity", ""),
        }

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_rank_one, rec) for rec in cals]
        done = 0
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 25 == 0 or done == len(cals):
                print(f"  Stage B progress: {done}/{len(cals)}", flush=True)

    # Fit Calibrator v2 and report 5-fold CV metrics!
    X = np.array([[r["features_v2"][c] for c in FEATURE_COLUMNS_V2] for r in rows], dtype=float)
    y = np.array([r["y_accept"] for r in rows], dtype=int)
    ratings = np.array([np.nan if r["avg_rating"] is None else float(r["avg_rating"]) for r in rows], dtype=float)

    print(f"\n=== v2 ICLR 2023 FEATURE AUROCs (N={len(rows)}, Acc={y.sum()}, Rej={(1-y).sum()}) ===")
    for j, c in enumerate(FEATURE_COLUMNS_V2):
        print(f"  {c:18s}: AUROC={roc_auc_score(y, X[:, j]):.3f} | Acc={X[y==1,j].mean():+.3f} vs Rej={X[y==0,j].mean():+.3f}")

    # 5-fold OOF evaluation of PriorAdjustedCalibrator
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_p = np.zeros(len(y), dtype=float)
    for tr, va in skf.split(X, y):
        cal_cv = PriorAdjustedCalibrator.fit(X[tr], y[tr], FEATURE_COLUMNS_V2)
        oof_p[va] = cal_cv.predict_proba(X[va])

    oof_metrics = evaluate_predictions(y, oof_p, ratings=ratings)
    cal_full = PriorAdjustedCalibrator.fit(
        X,
        y,
        FEATURE_COLUMNS_V2,
        metadata={"source": f"ICLR2023_v2_full_body_N{len(rows)}", "model": model_spec, "prompt_version": PROMPT_VER},
    )

    print(f"\n=== 5-FOLD CV CALIBRATOR v2 (N={len(rows)}, C={cal_full.c_reg}) ===")
    print(
        f"  OOF ROC-AUC={oof_metrics['roc_auc']:.3f} {oof_metrics['roc_auc_ci95']} | "
        f"ECE={oof_metrics['ece']:.3f} | Brier={oof_metrics['brier']:.3f} | "
        f"Spearman vs rating={oof_metrics.get('spearman_rating', float('nan')):.3f}"
    )
    print(f"  OOF P range: [{oof_p.min()*100:.1f}%, {oof_p.max()*100:.1f}%]")
    # Tail sharpness check!
    q90 = np.quantile(oof_p, 0.90)
    q10 = np.quantile(oof_p, 0.10)
    print(f"  Top 10% OOF (P >= {q90*100:.1f}%, n={(oof_p>=q90).sum()}): empirical Accept rate = {y[oof_p>=q90].mean()*100:.1f}%")
    print(f"  Bot 10% OOF (P <= {q10*100:.1f}%, n={(oof_p<=q10).sum()}): empirical Accept rate = {y[oof_p<=q10].mean()*100:.1f}%")
    print("  Learned weights:")
    for c, wt in sorted(zip(FEATURE_COLUMNS_V2, cal_full.weights), key=lambda t: -t[1]):
        print(f"    {c:18s}: {wt:+.4f}")

    # Check theoretical ISCA 21% range!
    perfect = np.array([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 4.0, 2.5, 0.5]])
    worst = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -4.0, -2.5, -0.5]])
    p_isca_max = float(cal_full.predict_proba(perfect, venue_accept_rate=0.21)[0])
    p_isca_min = float(cal_full.predict_proba(worst, venue_accept_rate=0.21)[0])
    print(f"  Theoretical ISCA (pi=21%) range: [{p_isca_min*100:.1f}%, {p_isca_max*100:.1f}%]")

    # Save weights only when full calibration (>= 200 papers) or requested
    V2_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = V2_OUT_DIR / f"v2_iclr23_cal_N{len(rows)}_{tag}.json"
    out_json.write_text(json.dumps({"oof_metrics": oof_metrics, "rows": rows}, indent=2), encoding="utf-8")
    if len(rows) >= 200:
        cal_full.save(V2_WEIGHTS_PATH)
        print(f"Saved frozen v2 calibration weights -> {V2_WEIGHTS_PATH}")
    else:
        pilot_w = V2_OUT_DIR / f"pilot_v2_weights_N{len(rows)}.json"
        cal_full.save(pilot_w)
        print(f"Saved pilot v2 weights -> {pilot_w}")

    return {"oof_metrics": oof_metrics, "cal": cal_full}


def run_iclr25_test(model_spec: str, workers: int = 10, use_vision: bool = True) -> dict[str, Any]:
    """Validate frozen v2 calibrator out-of-time on held-out ICLR 2025 PDFs (full body + vision)."""
    test_meta = json.loads((ROOT / "data/processed/openreview_test.json").read_text())
    ref_meta = json.loads((ROOT / "data/processed/openreview_test_refs.json").read_text())
    arxiv_dir = ROOT / "data/raw/arxiv_iclr2025"

    # Match each record to its local PDF on disk
    def _find_pdf(rec: dict[str, Any]) -> Path | None:
        sp = rec.get("source_path") or ""
        if sp and Path(sp).exists():
            return Path(sp)
        aid = rec.get("arxiv_id") or rec.get("openreview_id") or ""
        pid = rec.get("paper_id", "")
        for cand in [arxiv_dir / f"{aid}.pdf", arxiv_dir / f"{pid}.pdf"]:
            if cand.exists():
                return cand
        # Match by prefix in arxiv_dir
        for p in arxiv_dir.glob("*.pdf"):
            if aid and aid in p.name:
                return p
            if pid and pid.split("_")[-1] in p.name:
                return p
        return None

    test_recs = []
    for r in test_meta:
        pdf_p = _find_pdf(r)
        if pdf_p is not None:
            test_recs.append({**r, "pdf_path": str(pdf_p)})
    ref_recs = []
    for r in ref_meta:
        pdf_p = _find_pdf(r)
        if pdf_p is not None:
            ref_recs.append({**r, "pdf_path": str(pdf_p)})

    print(f"[v2 ICLR25 test] Found PDFs: {len(test_recs)}/{len(test_meta)} test, {len(ref_recs)}/{len(ref_meta)} refs")
    evaluator = create_evaluator(model_spec)
    tag = model_spec.replace(":", "_")
    ckpt_dos = CheckpointStore(RAW_EVAL_DIR / f"v2_iclr25_dossiers_{tag}.jsonl")
    ckpt_rk = CheckpointStore(RAW_EVAL_DIR / f"v2_iclr25_ranking_{tag}.jsonl")

    all_recs = {r["paper_id"]: r for r in test_recs + ref_recs}
    dossiers: dict[str, TechnicalDossier] = {}
    failed_pids: set[str] = set()
    print(f"[v2 ICLR25 test] Stage A: {len(all_recs)} full-body PDFs (vision={use_vision}, workers={workers})...")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(
                _extract_pdf_dossier,
                pid,
                Path(rec["pdf_path"]),
                evaluator,
                ckpt_dos,
                title=rec.get("title", ""),
                venue="ICLR",
                use_vision=use_vision,
            ): pid
            for pid, rec in all_recs.items()
        }
        done = 0
        for fut in as_completed(futs):
            pid = futs[fut]
            try:
                dossiers[pid] = fut.result()
            except Exception as exc:
                print(f"  [WARN] skipping {pid}: {exc}")
                failed_pids.add(pid)
            done += 1
            if done % 20 == 0 or done == len(all_recs):
                print(f"  Stage A progress: {done}/{len(all_recs)}", flush=True)

    valid_refs = [r for r in ref_recs if r["paper_id"] in dossiers]
    valid_tests = [r for r in test_recs if r["paper_id"] in dossiers]
    cal = PriorAdjustedCalibrator.load(V2_WEIGHTS_PATH)
    pi_iclr25 = 0.430  # exact decided rate of ICLR 2025 benchmark split

    print(f"[v2 ICLR25 test] Stage B: {len(valid_tests)} test PDFs vs K=10 refs (M=1, workers={workers})...")

    def _eval_one(rec: dict[str, Any]) -> dict[str, Any]:
        pid = rec["paper_id"]
        det_seed = int(hashlib.sha256(f"v2ref:iclr25:{pid}".encode("utf-8")).hexdigest()[:16], 16)
        chosen = select_reference_pool("", valid_refs, k=10, strategy="random", seed=det_seed, exclude_id=pid)
        rk = run_comparative_ranking(
            dossiers[pid],
            [dossiers[r["paper_id"]] for r in chosen],
            evaluator,
            n_permutations=1,
            seed=42,
            checkpoint=ckpt_rk,
            prompt_version=PROMPT_VER,
        )
        fv2 = rk.feature_dict_v2()
        X_one = np.array([[fv2[c] for c in cal.feature_names]], dtype=float)
        p_cal = float(cal.predict_proba(X_one, venue_accept_rate=pi_iclr25)[0])
        return {
            "paper_id": pid,
            "y_accept": rec["y_accept"],
            "tier": rec["tier"],
            "avg_rating": rec.get("avg_rating"),
            "p_accept": p_cal,
            "features_v2": fv2,
            "dim_percentiles": rk.dim_percentiles,
        }

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_eval_one, r) for r in valid_tests]
        done = 0
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 20 == 0 or done == len(valid_tests):
                print(f"  Stage B progress: {done}/{len(valid_tests)}", flush=True)

    y = np.array([r["y_accept"] for r in rows], dtype=int)
    p = np.array([r["p_accept"] for r in rows], dtype=float)
    ratings = np.array([np.nan if r["avg_rating"] is None else float(r["avg_rating"]) for r in rows], dtype=float)
    metrics = evaluate_predictions(y, p, ratings=ratings, true_venue_rate=pi_iclr25)

    print(f"\n=== HELD-OUT ICLR 2025 v2 RESULTS (N={len(rows)}) ===")
    print(
        f"  ROC-AUC={metrics['roc_auc']:.3f} {metrics['roc_auc_ci95']} | "
        f"ECE={metrics['ece']:.3f} | Brier={metrics['brier']:.3f} | "
        f"Spearman vs rating={metrics.get('spearman_rating', float('nan')):.3f} | "
        f"P range=[{p.min()*100:.1f}%, {p.max()*100:.1f}%]"
    )
    for tier in ["reject", "poster", "spotlight", "oral"]:
        sub = [r["p_accept"] for r in rows if r["tier"] == tier]
        if sub:
            print(f"  Tier {tier:10s} (n={len(sub):2d}): mean P={np.mean(sub)*100:5.1f}% (med={np.median(sub)*100:5.1f}%)")

    V2_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = V2_OUT_DIR / f"v2_iclr25_test_{tag}.json"
    out_p.write_text(json.dumps({"metrics": metrics, "rows": rows}, indent=2), encoding="utf-8")
    print(f"Saved ICLR 2025 v2 results -> {out_p}")
    return {"metrics": metrics, "rows": rows}


def run_arch_val(model_spec: str, max_reg_per_venue: int = 8, workers: int = 10, use_vision: bool = True) -> dict[str, Any]:
    """Zero-shot Architecture Best Paper vs Regular Accepted Paper validation (70k + vision)."""
    arch_data = json.loads((ROOT / "data/processed/arch_validation.json").read_text())
    papers = arch_data["papers"]
    evaluator = create_evaluator(model_spec)
    tag = model_spec.replace(":", "_")
    ckpt_dos = CheckpointStore(RAW_EVAL_DIR / f"v2_arch_dossiers_{tag}.jsonl")
    ckpt_rk = CheckpointStore(RAW_EVAL_DIR / f"v2_arch_ranking_{tag}.jsonl")

    # Select all 15 Best Papers + up to max_reg_per_venue Regulars per venue-year (~15 Best + 48 Regular)
    eval_jobs: list[dict[str, Any]] = []
    needed_pids: set[str] = set()
    for pair in arch_data["pairs"]:
        test_vk = pair["test_venue_key"]
        ref_pool_recs = [papers[pid] for pid in pair["ref_pool_ids"]]
        reg_ids = pair["regular_ids"][:max_reg_per_venue]
        test_pids = [(pid, True) for pid in pair["award_ids"]] + [(pid, False) for pid in reg_ids]
        for pid, is_award in test_pids:
            p = papers[pid]
            det_seed = int(hashlib.sha256(f"archref:{test_vk}:{pid}".encode("utf-8")).hexdigest()[:16], 16)
            chosen_refs = select_reference_pool("", ref_pool_recs, k=10, strategy="random", seed=det_seed, exclude_id=pid)
            rids = [r["paper_id"] for r in chosen_refs]
            needed_pids.add(pid)
            needed_pids.update(rids)
            eval_jobs.append({
                "paper_id": pid,
                "test_venue_key": test_vk,
                "venue": p["venue"],
                "year": int(p["year"]),
                "title": p["title"],
                "is_award": is_award,
                "award_type": p["award_type"],
                "ref_ids": rids,
            })

    print(f"[v2 Arch Val] Stage A: {len(needed_pids)} unique PDFs (full 70k + vision={use_vision}, workers={workers})...")
    dossiers: dict[str, TechnicalDossier] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(
                _extract_pdf_dossier,
                pid,
                Path(papers[pid]["abs_path"]),
                evaluator,
                ckpt_dos,
                title=papers[pid].get("title", ""),
                venue=papers[pid].get("venue", ""),
                use_vision=use_vision,
            ): pid
            for pid in sorted(needed_pids)
        }
        done = 0
        for fut in as_completed(futs):
            pid = futs[fut]
            try:
                dossiers[pid] = fut.result()
            except Exception as exc:
                print(f"  [WARN] skipping {pid}: {exc}")
            done += 1
            if done % 20 == 0 or done == len(needed_pids):
                print(f"  Stage A progress: {done}/{len(needed_pids)}", flush=True)

    # Filter out any job whose candidate or >2 refs failed blinding
    valid_jobs = [
        j for j in eval_jobs
        if j["paper_id"] in dossiers and sum(1 for rid in j["ref_ids"] if rid in dossiers) >= 8
    ]
    for j in valid_jobs:
        j["ref_ids"] = [rid for rid in j["ref_ids"] if rid in dossiers]

    cal = PriorAdjustedCalibrator.load(V2_WEIGHTS_PATH)
    print(f"[v2 Arch Val] Stage B: {len(valid_jobs)} test papers vs prior-year refs (M=1, workers={workers})...")

    def _eval_one(job: dict[str, Any]) -> dict[str, Any]:
        pid = job["paper_id"]
        rk = run_comparative_ranking(
            dossiers[pid],
            [dossiers[rid] for rid in job["ref_ids"]],
            evaluator,
            n_permutations=1,
            seed=42,
            checkpoint=ckpt_rk,
            prompt_version=PROMPT_VER,
        )
        fv2 = rk.feature_dict_v2()
        pi_v = lookup_venue_accept_rate(job["venue"], year=job["year"])
        pred = cal.predict_with_ci(fv2, venue_accept_rate=pi_v, k_refs=len(job["ref_ids"]), perm_std_overall=rk.perm_std_overall)
        return {
            **job,
            "venue_accept_rate": pi_v,
            "p_accept": pred["p_accept"],
            "p_accept_ci90": [pred["ci_low"], pred["ci_high"]],
            "features_v2": fv2,
            "dim_percentiles": rk.dim_percentiles,
            "rel_score_candidate": rk.rel_score_candidate,
            "rel_score_ref_mean": rk.rel_score_ref_mean,
            "champion_strength": dossiers[pid].dossier.get("champion_strength", ""),
            "fatal_flaw_severity": dossiers[pid].dossier.get("fatal_flaw_severity", ""),
        }

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_eval_one, j) for j in valid_jobs]
        done = 0
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 15 == 0 or done == len(eval_jobs):
                print(f"  Stage B progress: {done}/{len(eval_jobs)}", flush=True)

    y = np.array([1 if r["is_award"] else 0 for r in rows], dtype=int)
    p = np.array([r["p_accept"] for r in rows], dtype=float)
    auc_pt, auc_lo, auc_hi = bootstrap_ci(y, p, roc_auc_score, n_boot=2000)
    u_stat, p_val = stats.mannwhitneyu(p[y == 1], p[y == 0], alternative="greater")

    rows26 = [r for r in rows if r["year"] == 2026]
    y26 = np.array([1 if r["is_award"] else 0 for r in rows26], dtype=int)
    p26 = np.array([r["p_accept"] for r in rows26], dtype=float)
    auc26 = float(roc_auc_score(y26, p26)) if len(np.unique(y26)) == 2 else None

    summary = {
        "model": model_spec,
        "n_best": int(y.sum()),
        "n_regular": int((1 - y).sum()),
        "auroc": auc_pt,
        "auroc_ci95": [auc_lo, auc_hi],
        "mann_whitney_p": float(p_val),
        "best_mean_p": float(p[y == 1].mean()),
        "best_median_p": float(np.median(p[y == 1])),
        "best_max_p": float(p[y == 1].max()),
        "regular_mean_p": float(p[y == 0].mean()),
        "regular_median_p": float(np.median(p[y == 0])),
        "year_2026_auroc": auc26,
        "rows": rows,
    }
    print(f"\n=== ZERO-SHOT ARCH BEST vs REGULAR v2 (Best={y.sum()}, Reg={(1-y).sum()}) ===")
    print(
        f"  AUROC={auc_pt:.3f} [{auc_lo:.3f}, {auc_hi:.3f}] (p={p_val:.4g}) | "
        f"Best mean={summary['best_mean_p']*100:.1f}% (med={summary['best_median_p']*100:.1f}%, max={summary['best_max_p']*100:.1f}%) "
        f"vs Reg mean={summary['regular_mean_p']*100:.1f}% (med={summary['regular_median_p']*100:.1f}%) | "
        f"2026-only AUROC={auc26:.3f}"
    )

    V2_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = V2_OUT_DIR / f"v2_arch_val_{tag}.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Arch v2 results -> {out_p}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["iclr23_cal", "iclr25_test", "arch_val"], required=True)
    ap.add_argument("--model", default="codex:gpt-6.2-sol")
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--refs", type=int, default=50)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max-reg-per-venue", type=int, default=8)
    ap.add_argument("--no-vision", action="store_true")
    args = ap.parse_args()

    if args.mode == "iclr23_cal":
        run_iclr23_cal(args.model, limit=args.limit, n_refs_pool=args.refs, workers=args.workers)
    elif args.mode == "iclr25_test":
        run_iclr25_test(args.model, workers=args.workers, use_vision=not args.no_vision)
    elif args.mode == "arch_val":
        run_arch_val(args.model, max_reg_per_venue=args.max_reg_per_venue, workers=args.workers, use_vision=not args.no_vision)


if __name__ == "__main__":
    main()
