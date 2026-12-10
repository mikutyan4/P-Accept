"""Blind v2.7 cross-model benchmark on the clean ICLR 2025 v1 PDFs."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from p_accept.blind import blind_paper, blind_pdf_file
from p_accept.calibration import PriorAdjustedCalibrator, predict_fused_with_ci
from p_accept.cli import lookup_venue_params
from p_accept.dossier import TechnicalDossier
from p_accept.evaluators import CheckpointStore, create_evaluator
from p_accept.fetchers.datasets import select_reference_pool
from p_accept.ranking import (
    run_comparative_ranking,
    run_direct_pairwise_verification,
)

from run_v26_iclr25_clean_crossmodel import (
    N_TEST,
    RAW_EVAL_DIR,
    ROOT,
    V26_LW_WEIGHTS,
    V26_PW_WEIGHTS,
    _finite_or_none,
    _load_split,
    _metrics,
    _select_anchors,
    _tier_means,
)

V27_OUT_DIR = ROOT / "results" / "v27"
PROMPT_VER = "v3_full_veto"
DEFAULT_MODELS = "codex:gpt-6.2-sol,codex:gpt-6.2-astra"
PI_ICLR25_VENUE, ICLR_NOISE_V, ICLR_N_REV = lookup_venue_params(
    "ICLR", 2025, ROOT / "configs" / "venues.yaml"
)


def _read_checkpoint_by_id(path: Path, id_field: str) -> dict[str, dict[str, Any]]:
    records = {}
    with path.open(encoding="utf-8") as checkpoint:
        for line in checkpoint:
            if line.strip():
                record = json.loads(line)
                records[record[id_field]] = record
    return records


def _blind_text(rec: dict[str, Any]) -> str:
    raw = blind_pdf_file(
        rec["pdf_path"], paper_id=rec["paper_id"], title=rec.get("title") or "", venue="ICLR"
    )
    return blind_paper(raw, "Paper_01", max_body_chars=70000, include_title=False, strict=True).blind_text


def run_single_model(model_spec: str, *, workers: int = 10) -> dict[str, Any]:
    test_recs, ref_recs = _load_split()
    V27_OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = model_spec.replace(":", "_")
    evaluator = create_evaluator(model_spec)
    dossier_rows = _read_checkpoint_by_id(
        RAW_EVAL_DIR / f"v26_iclr25_clean_dossiers_{tag}.jsonl", "paper_key"
    )
    naive_rows = _read_checkpoint_by_id(
        RAW_EVAL_DIR / f"v26_iclr25_clean_naive_{tag}.jsonl", "paper_id"
    )
    ranking_path = RAW_EVAL_DIR / f"v26_iclr25_clean_ranking_{tag}.jsonl"
    if not ranking_path.is_file():
        raise FileNotFoundError(f"Missing v2.6 ranking checkpoint: {ranking_path}")
    ckpt_rk = CheckpointStore(ranking_path)
    ckpt_pw = CheckpointStore(RAW_EVAL_DIR / f"v27_iclr25_clean_pairwise_{tag}.jsonl")
    cal_lw = PriorAdjustedCalibrator.load(V26_LW_WEIGHTS)
    cal_pw = PriorAdjustedCalibrator.load(V26_PW_WEIGHTS)

    all_recs = test_recs + ref_recs
    dossiers: dict[str, TechnicalDossier] = {}
    for rec in all_recs:
        pid = rec["paper_id"]
        if pid not in dossier_rows:
            raise ValueError(f"Missing v2.6 dossier for {model_spec}/{pid}")
        fields = {key: dossier_rows[pid][key] for key in TechnicalDossier.__dataclass_fields__}
        dossiers[pid] = TechnicalDossier(**fields)
    missing_naive = {rec["paper_id"] for rec in test_recs} - naive_rows.keys()
    if missing_naive:
        raise ValueError(f"Missing v2.6 naive records for {model_spec}: {sorted(missing_naive)}")

    print(f"[{model_spec}] Blinding {len(all_recs)} PDFs for Stage C (workers={workers})", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        blind_texts = dict(zip((rec["paper_id"] for rec in all_recs), ex.map(_blind_text, all_recs)))

    def topic_text(rec: dict[str, Any]) -> str:
        abstract = rec.get("abstract") or rec.get("abstract_snippet")
        if not abstract:
            abstract = blind_texts[rec["paper_id"]].split("## Main Body", 1)[0]
        return f"{rec.get('title') or ''}\n{abstract}".strip()

    topic_refs = [{**rec, "abstract": topic_text(rec)} for rec in ref_recs]
    print(f"[{model_spec}] Stages B–D with cached naive baseline: {len(test_recs)} clean PDFs", flush=True)

    def _eval_one(rec: dict[str, Any]) -> dict[str, Any]:
        pid = rec["paper_id"]
        naive = naive_rows[pid]
        chosen = select_reference_pool(topic_text(rec), topic_refs, k=10, strategy="topic_matched", exclude_id=pid)
        ref_doss = [dossiers[r["paper_id"]] for r in chosen]

        rk = run_comparative_ranking(
            dossiers[pid],
            ref_doss,
            evaluator,
            n_permutations=3,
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
    out_p = V27_OUT_DIR / f"v27_iclr25_clean_N{len(rows)}_{tag}.json"
    out_p.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[DONE {model_spec}] N={len(rows)} -> {out_p}", flush=True)
    return out


def merge_crossmodel(outputs: list[dict[str, Any]]) -> None:
    by_model = [{row["paper_id"]: row for row in output["rows"]} for output in outputs]
    paper_ids = sorted(by_model[0])
    if len(paper_ids) != N_TEST or any(rows.keys() != by_model[0].keys() for rows in by_model):
        raise ValueError(f"Models must cover the same {N_TEST} clean papers")

    matched_rows = []
    for pid in paper_ids:
        rows = [model_rows[pid] for model_rows in by_model]
        if len({row["pdf_sha256"] for row in rows}) != 1:
            raise ValueError(f"Model outputs used different clean PDFs for {pid}")
        matched_rows.append({
            **{key: rows[0][key] for key in ("paper_id", "pdf_sha256", "y_accept", "tier", "avg_rating")},
            "ens_p_oracle": float(np.mean([row["p_oracle_venue"] for row in rows])),
            "ens_p_1shot": float(np.mean([row["p_1shot_venue"] for row in rows])),
        })

    inter_model = []
    for i, left in enumerate(by_model):
        for j in range(i + 1, len(by_model)):
            right = by_model[j]
            comparison = {"models": [outputs[i]["model"], outputs[j]["model"]]}
            for label, key in (
                ("naive", "naive_p"),
                ("v27_oracle", "p_oracle_venue"),
                ("v27_1shot", "p_1shot_venue"),
            ):
                x = np.array([left[pid][key] for pid in paper_ids])
                y = np.array([right[pid][key] for pid in paper_ids])
                varies = np.ptp(x) > 0 and np.ptp(y) > 0
                comparison[label] = {
                    "mean_gap": float(abs(x.mean() - y.mean())),
                    "mae": float(np.mean(np.abs(x - y))),
                    "spearman": _finite_or_none(spearmanr(x, y).statistic) if varies else None,
                    "pearson": _finite_or_none(np.corrcoef(x, y)[0, 1]) if varies else None,
                    "x_mean": float(x.mean()),
                    "y_mean": float(y.mean()),
                }
            inter_model.append(comparison)

    summary = {
        "n_matched": len(matched_rows),
        "model_summaries": [{key: value for key, value in output.items() if key != "rows"} for output in outputs],
        "ensemble_metrics_oracle": _metrics(matched_rows, "ens_p_oracle"),
        "ensemble_metrics_1shot": _metrics(matched_rows, "ens_p_1shot"),
        "ensemble_tier_mean_oracle": _tier_means(matched_rows, "ens_p_oracle"),
        "inter_model": inter_model,
        "rows": matched_rows,
    }
    out_path = V27_OUT_DIR / f"v27_iclr25_clean_crossmodel_N{N_TEST}.json"
    out_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[DONE cross-model] N={N_TEST} -> {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=DEFAULT_MODELS, help="Comma-separated model specs")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    models = [model.strip() for model in args.models.split(",")]
    if not all(models) or len(set(models)) != len(models):
        parser.error("--models must list distinct, non-empty model specs")
    outputs = [run_single_model(model, workers=args.workers) for model in models]
    if len(outputs) > 1:
        merge_crossmodel(outputs)


if __name__ == "__main__":
    main()
