"""Blind v2.6 cross-model benchmark on the clean ICLR 2025 v1 PDFs."""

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
PROCESSED_DIR = ROOT / "data" / "processed"
N_TEST = 60
N_REFS = 45
TIERS = ("desk_rejected", "withdrawn", "reject", "poster", "spotlight", "oral")

V26_LW_WEIGHTS = ROOT / "configs" / "calibration_weights_v2_codex_gpt-6.2-sol.json"
V26_PW_WEIGHTS = ROOT / "configs" / "calibration_weights_v25_pairwise_sol.json"

PROMPT_VER = "v3_full_veto"
PI_ICLR25_VENUE = 0.317    # official ICLR 2025 overall acceptance rate
ICLR_NOISE_V = 1.18
ICLR_N_REV = 3.8


def _load_split() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tests = json.loads((PROCESSED_DIR / "iclr2025_clean_v1_test.json").read_text(encoding="utf-8"))
    refs = json.loads((PROCESSED_DIR / "iclr2025_clean_v1_refs.json").read_text(encoding="utf-8"))
    if len(tests) != N_TEST or len(refs) != N_REFS:
        raise ValueError(f"Expected {N_TEST} clean tests and {N_REFS} clean references")
    if len({r["paper_id"] for r in tests + refs}) != N_TEST + N_REFS:
        raise ValueError("Clean test and reference IDs must be unique and disjoint")
    if any(int(r.get("y_accept", 1)) != 1 for r in refs):
        raise ValueError("The clean reference pool must contain only accepted papers")

    pdfs = set()
    for rec in tests + refs:
        source = rec.get("pdf_path") or rec.get("source_path")
        if not source:
            raise ValueError(f"No PDF path for {rec['paper_id']}")
        pdf_path = (ROOT / source).resolve(strict=True)
        if not pdf_path.is_file() or pdf_path in pdfs:
            raise ValueError(f"Expected a distinct PDF file for {rec['paper_id']}: {pdf_path}")
        pdfs.add(pdf_path)
        rec["pdf_path"] = pdf_path
        with pdf_path.open("rb") as pdf:
            rec["pdf_sha256"] = hashlib.file_digest(pdf, "sha256").hexdigest()
    return tests, refs


def _extract_pdf_dossier_blind(
    rec: dict[str, Any],
    evaluator: Any,
    checkpoint: CheckpointStore,
) -> tuple[TechnicalDossier, str]:
    pid, pdf_path = rec["paper_id"], rec["pdf_path"]
    raw = blind_pdf_file(pdf_path, paper_id=pid, title=rec.get("title") or "", venue="ICLR")
    bp = blind_paper(raw, "Paper_01", max_body_chars=70000, include_title=False, strict=True)
    with tempfile.TemporaryDirectory(prefix="p_accept_v26_clean_") as td:
        images = render_blind_page_montages(pdf_path, Path(td) / "doc_01", max_montages=3)
        dossier = extract_dossier(
            pid,
            bp.blind_text,
            evaluator,
            checkpoint=checkpoint,
            prompt_version=PROMPT_VER,
            image_paths=images,
        )
    return dossier, bp.blind_text


def _evaluate_naive(
    pid: str, blind_text: str, evaluator: Any, checkpoint: CheckpointStore
) -> dict[str, Any]:
    text_hash = hashlib.sha256(blind_text.encode("utf-8")).hexdigest()
    key = checkpoint.make_key("clean_naive_v1", evaluator.provider, evaluator.model, pid, text_hash)
    cached = checkpoint.get(key)
    if cached is not None:
        return cached

    response = evaluator.complete_json(
        "You are an offline peer reviewer. Judge the anonymized manuscript solely on the supplied text. "
        "Do not infer its identity or actual decision. Output only a JSON object.",
        "Assess this manuscript for possible acceptance at a top machine learning conference. "
        "Return two numeric fields: "
        "overall_score from 1 (strong reject) to 10 (strong accept), and acceptance_probability "
        "from 0.0 to 1.0.\n\n" + blind_text,
        temperature=0.0,
        max_tokens=256,
    )
    parsed = response.parsed or {}
    score = float(parsed["overall_score"])
    probability = float(parsed["acceptance_probability"])
    if not (1 <= score <= 10 and 0 <= probability <= 1):
        raise ValueError(f"Naive evaluator returned an out-of-range score or probability for {pid}")
    record = {
        "paper_id": pid,
        "overall_score": score,
        "acceptance_probability": probability,
    }
    checkpoint.put(key, record)
    return record


def _select_anchors(ref_ordered_keys: list[str], blind_texts: dict[str, str]) -> list[tuple[str, str]]:
    if len(ref_ordered_keys) != 10:
        raise ValueError("Stage C requires all ten references ranked in Stage B")
    keys = [ref_ordered_keys[i] for i in (1, 4, 7)]
    return [(key, blind_texts[key]) for key in keys]


def run_single_model(model_spec: str, *, workers: int = 10) -> dict[str, Any]:
    test_recs, ref_recs = _load_split()
    V26_OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = model_spec.replace(":", "_")
    evaluator = create_evaluator(model_spec)
    ckpt_dos = CheckpointStore(RAW_EVAL_DIR / f"v26_iclr25_clean_dossiers_{tag}.jsonl")
    ckpt_naive = CheckpointStore(RAW_EVAL_DIR / f"v26_iclr25_clean_naive_{tag}.jsonl")
    ckpt_rk = CheckpointStore(RAW_EVAL_DIR / f"v26_iclr25_clean_ranking_{tag}.jsonl")
    ckpt_pw = CheckpointStore(RAW_EVAL_DIR / f"v26_iclr25_clean_pairwise_{tag}.jsonl")
    cal_lw = PriorAdjustedCalibrator.load(V26_LW_WEIGHTS)
    cal_pw = PriorAdjustedCalibrator.load(V26_PW_WEIGHTS)

    all_recs = test_recs + ref_recs
    print(f"[{model_spec}] Stage A: {len(all_recs)} clean PDFs (workers={workers})", flush=True)
    dossiers: dict[str, TechnicalDossier] = {}
    blind_texts: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {
            ex.submit(_extract_pdf_dossier_blind, rec, evaluator, ckpt_dos): rec["paper_id"]
            for rec in all_recs
        }
        for done, future in enumerate(as_completed(futures), start=1):
            pid = futures[future]
            dossiers[pid], blind_texts[pid] = future.result()
            if done % 20 == 0 or done == len(all_recs):
                print(f"  [{model_spec}] Stage A: {done}/{len(all_recs)}", flush=True)

    def topic_text(rec: dict[str, Any]) -> str:
        abstract = rec.get("abstract") or rec.get("abstract_snippet")
        if not abstract:
            abstract = blind_texts[rec["paper_id"]].split("## Main Body", 1)[0]
        return f"{rec.get('title') or ''}\n{abstract}".strip()

    topic_refs = [{**rec, "abstract": topic_text(rec)} for rec in ref_recs]
    print(f"[{model_spec}] Naive baseline and Stages B–D: {len(test_recs)} clean PDFs", flush=True)

    def _eval_one(rec: dict[str, Any]) -> dict[str, Any]:
        pid = rec["paper_id"]
        naive = _evaluate_naive(pid, blind_texts[pid], evaluator, ckpt_naive)
        chosen = select_reference_pool(topic_text(rec), topic_refs, k=10, strategy="topic_matched", exclude_id=pid)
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
        anchors = _select_anchors(rk.ref_ordered_keys, blind_texts)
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

        pred_venue = predict_fused_with_ci(
            cal_lw,
            cal_pw,
            feats,
            pw_feats,
            venue_accept_rate=PI_ICLR25_VENUE,
            alpha_pw=0.35,
            venue_noise_ratio=ICLR_NOISE_V,
            venue_n_reviewers=ICLR_N_REV,
            recency_logit_offset=0.0,
            k_refs=len(chosen),
            perm_std_overall=rk.perm_std_overall,
            seed=42,
        )
        return {
            "paper_id": pid,
            "pdf_sha256": rec["pdf_sha256"],
            "y_accept": int(rec["y_accept"]),
            "tier": rec["tier"],
            "avg_rating": rec.get("avg_rating"),
            "naive_p": naive["acceptance_probability"],
            "naive_overall_score": naive["overall_score"],
            "ref_ids": [r["paper_id"] for r in chosen],
            "features_v2": feats,
            "dim_percentiles": rk.dim_percentiles,
            "pw_win_rate": pw.pw_win_rate,
            "pw_margin_mean": pw.pw_margin_mean,
            "swap_consistency_rate": pw.swap_consistency_rate,
            "p_oracle_venue": pred_venue["p_accept"],
            "p_1shot_venue": pred_venue["p_single_shot"],
            "p_listwise_venue": pred_venue["p_listwise"],
            "p_pairwise_venue": pred_venue["p_pairwise"],
        }

    rows: list[dict[str, Any]] = []
    outer_w = max(1, workers // 2)
    with ThreadPoolExecutor(max_workers=outer_w) as ex:
        futs = [ex.submit(_eval_one, rec) for rec in test_recs]
        done = 0
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 10 == 0 or done == len(test_recs):
                print(f"  [{model_spec}] Stage B+C progress: {done}/{len(test_recs)}", flush=True)

    rows.sort(key=lambda r: r["paper_id"])
    out = {
        "model": model_spec,
        "n": len(rows),
        "metrics_naive": _metrics(rows, "naive_p"),
        "metrics_oracle_venue": _metrics(rows, "p_oracle_venue"),
        "metrics_1shot_venue": _metrics(rows, "p_1shot_venue"),
        "tier_mean_oracle": _tier_means(rows, "p_oracle_venue"),
        "tier_mean_1shot": _tier_means(rows, "p_1shot_venue"),
        "mean_swap_consistency": float(np.mean([r["swap_consistency_rate"] for r in rows])),
        "rows": rows,
    }
    out_p = V26_OUT_DIR / f"v26_iclr25_clean_N{len(rows)}_{tag}.json"
    out_p.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[DONE {model_spec}] N={len(rows)} -> {out_p}", flush=True)
    return out


def _finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _metrics(rows: list[dict[str, Any]], probability_key: str) -> dict[str, Any]:
    ratings = np.array([r["avg_rating"] for r in rows], dtype=float)
    metrics = evaluate_predictions(
        np.array([r["y_accept"] for r in rows], dtype=int),
        np.array([r[probability_key] for r in rows], dtype=float),
        ratings=ratings,
        true_venue_rate=PI_ICLR25_VENUE,
    )
    for key in ("spearman_rating", "spearman_pvalue"):
        metrics[key] = _finite_or_none(metrics.get(key, np.nan))
    return metrics


def _tier_means(rows: list[dict[str, Any]], probability_key: str) -> dict[str, float | None]:
    means = {}
    for tier in TIERS:
        values = [r[probability_key] for r in rows if r["tier"] == tier]
        means[tier] = float(np.mean(values)) if values else None
    return means


def merge_crossmodel(sol_path: Path, ast_path: Path) -> None:
    sol = json.loads(sol_path.read_text(encoding="utf-8"))
    ast = json.loads(ast_path.read_text(encoding="utf-8"))
    s_map = {r["paper_id"]: r for r in sol["rows"]}
    a_map = {r["paper_id"]: r for r in ast["rows"]}
    if len(s_map) != N_TEST or len(a_map) != N_TEST or s_map.keys() != a_map.keys():
        raise ValueError(f"Both models must cover the same {N_TEST} clean papers")

    def _align_stats(x_key: str, y_key: str) -> dict[str, float | None]:
        xa = np.array([r[x_key] for r in matched_rows], dtype=float)
        ya = np.array([r[y_key] for r in matched_rows], dtype=float)
        varies = np.ptp(xa) > 0 and np.ptp(ya) > 0
        return {
            "mean_gap": float(abs(xa.mean() - ya.mean())),
            "mae": float(np.mean(np.abs(xa - ya))),
            "spearman": _finite_or_none(spearmanr(xa, ya).statistic) if varies else None,
            "pearson": _finite_or_none(np.corrcoef(xa, ya)[0, 1]) if varies else None,
            "x_mean": float(xa.mean()),
            "y_mean": float(ya.mean()),
        }

    matched_rows = []
    for pid in sorted(s_map):
        sr, ar = s_map[pid], a_map[pid]
        if sr["pdf_sha256"] != ar["pdf_sha256"]:
            raise ValueError(f"Model outputs used different clean PDFs for {pid}")
        matched_rows.append(
            {
                "paper_id": pid,
                "pdf_sha256": sr["pdf_sha256"],
                "y_accept": sr["y_accept"],
                "tier": sr["tier"],
                "avg_rating": sr["avg_rating"],
                "sol_naive_p": sr["naive_p"],
                "astra_naive_p": ar["naive_p"],
                "sol_p_oracle": sr["p_oracle_venue"],
                "astra_p_oracle": ar["p_oracle_venue"],
                "sol_p_1shot": sr["p_1shot_venue"],
                "astra_p_1shot": ar["p_1shot_venue"],
                "ens_p_oracle": 0.5 * (sr["p_oracle_venue"] + ar["p_oracle_venue"]),
                "ens_p_1shot": 0.5 * (sr["p_1shot_venue"] + ar["p_1shot_venue"]),
            }
        )

    ens_metrics = _metrics(matched_rows, "ens_p_oracle")
    summary = {
        "n_matched": len(matched_rows),
        "sol_summary": {key: value for key, value in sol.items() if key != "rows"},
        "astra_summary": {key: value for key, value in ast.items() if key != "rows"},
        "ensemble_metrics_oracle": ens_metrics,
        "ensemble_metrics_1shot": _metrics(matched_rows, "ens_p_1shot"),
        "ensemble_tier_mean_oracle": _tier_means(matched_rows, "ens_p_oracle"),
        "inter_model": {
            "naive": _align_stats("sol_naive_p", "astra_naive_p"),
            "v26_oracle": _align_stats("sol_p_oracle", "astra_p_oracle"),
            "v26_1shot": _align_stats("sol_p_1shot", "astra_p_1shot"),
        },
        "rows": matched_rows,
    }
    out_p = V26_OUT_DIR / f"v26_iclr25_clean_crossmodel_N{len(matched_rows)}.json"
    out_p.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\n=== CROSS-MODEL MERGE (N={len(matched_rows)}) -> {out_p} ===")
    print("  Naive     :", summary["inter_model"]["naive"])
    print("  v2.6 Orac :", summary["inter_model"]["v26_oracle"])
    print("  v2.6 1sht :", summary["inter_model"]["v26_1shot"])
    print(f"  Ensemble AUROC={ens_metrics['roc_auc']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", help="Run a single model, e.g. codex:gpt-6.2-sol")
    mode.add_argument("--merge", action="store_true", help="Merge the Sol and Astra clean runs")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be positive")

    if args.merge:
        merge_crossmodel(
            V26_OUT_DIR / f"v26_iclr25_clean_N{N_TEST}_codex_gpt-6.2-sol.json",
            V26_OUT_DIR / f"v26_iclr25_clean_N{N_TEST}_codex_gpt-6.2-astra.json",
        )
    else:
        run_single_model(args.model, workers=args.workers)


if __name__ == "__main__":
    main()
