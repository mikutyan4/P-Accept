"""P-Accept v2.5 Pipeline: Unfiltered Evaluation (incl. Withdrawals) + Arbuzov Venue Noise +
Direct Full-Paper Advocate/Skeptic Pairwise Verification + 2-Model Codex Ensemble (Sol + Astra).

Modes:
  - withdrawn_eval : Run Stage A+B on downloaded ICLR 2025 withdrawn/desk_rejected PDFs,
                     evaluate unfiltered ICLR 2025 across all 6 submission tiers.
  - pairwise_cal   : Run 3-anchor direct full-paper Advocate+Skeptic pairwise verification on
                     stratified ICLR 2023 calibration pool (N=120) and fit pairwise calibrator.
  - arch_v25       : Zero-shot Architecture Best vs Regular (N=45) with Direct Pairwise + Sol+Astra ensemble.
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
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from p_accept.blind import blind_paper, blind_pdf_file, render_blind_page_montages
from p_accept.calibration import (
    FEATURE_COLUMNS_V2,
    FEATURE_COLUMNS_V25,
    PriorAdjustedCalibrator,
    bootstrap_ci,
    evaluate_predictions,
    expected_calibration_error,
)
from p_accept.cli import lookup_venue_params
from p_accept.dossier import TechnicalDossier, extract_dossier
from p_accept.evaluators import CheckpointStore, create_evaluator
from p_accept.fetchers.datasets import select_reference_pool
from p_accept.ranking import (
    DIMENSIONS_V2,
    run_comparative_ranking,
    run_direct_pairwise_verification,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_EVAL_DIR = ROOT / "results" / "raw_evals"
V2_DIR = ROOT / "results" / "v2"
V25_DIR = ROOT / "results" / "v25"
V25_LISTWISE_WEIGHTS = ROOT / "configs" / "calibration_weights_v2_codex_gpt-6.2-sol.json"
V25_FULL_WEIGHTS = ROOT / "configs" / "calibration_weights_v25_pairwise_sol.json"
MONTAGE_CACHE = ROOT / "data" / "cache" / "v2_montages"

PROMPT_VER = "v3_full_veto"
MAX_BODY_CHARS = 70000

# Target unfiltered ICLR stratum shares (Arbuzov et al. 2026 / OpenReview: ~31.7% Accept, ~44.3% Decided Reject, ~24.0% Withdrawn)
TARGET_STRATUM_WEIGHTS = {
    "accept": 0.317,
    "reject": 0.443,
    "withdrawn": 0.240,
}


def _check_quota_error(exc: Exception) -> None:
    msg = str(exc).lower()
    if any(k in msg for k in ("usage limit", "quota", "rate limit", "too many requests", "429", "limit reached", "out of usage", "out of credits")):
        print("\n" + "=" * 72, file=sys.stderr)
        print("QUOTA_LIMIT_HIT: Codex usage limit detected. All completed calls are safely checkpointed.", file=sys.stderr)
        print(f"Error detail: {exc}", file=sys.stderr)
        print("=" * 72 + "\n", file=sys.stderr)
        sys.exit(42)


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


def _compute_stratum_weights(strata: list[str]) -> np.ndarray:
    """Compute Horvitz-Thompson sample weights so (accept, reject, withdrawn) match true ICLR shares."""
    counts = {k: sum(1 for s in strata if s == k) for k in TARGET_STRATUM_WEIGHTS}
    n_total = len(strata)
    sw = np.zeros(n_total, dtype=float)
    for i, s in enumerate(strata):
        target = TARGET_STRATUM_WEIGHTS.get(s, 0.24)
        cnt = max(counts.get(s, 1), 1)
        sw[i] = (target * n_total) / cnt
    return sw


def _select_3_anchors_from_ref_order(
    cand_key: str,
    ref_keys: list[str],
    ckpt_rk: CheckpointStore,
    evaluator: Any,
    seed: int = 42,
) -> list[str]:
    """Select the #2, #5, and #8 ranked reference peers from the cached Stage B permutation 0 ranking."""
    import random

    n_items = 1 + len(ref_keys)
    seed_material = f"{seed}:{cand_key}:{','.join(ref_keys)}:0"
    perm_seed = int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(perm_seed)
    order = list(range(n_items))
    rng.shuffle(order)
    anon_to_idx = {f"Paper_{pos+1:02d}": idx for pos, idx in enumerate(order)}

    cache_key = CheckpointStore.make_key(
        "rank_perm", PROMPT_VER, evaluator.provider, evaluator.model, cand_key, ref_keys, 0, seed
    )
    cached = ckpt_rk.get(cache_key)
    if cached and isinstance(cached.get("parsed"), dict):
        rk_obj = cached["parsed"].get("rankings") or {}
        ov_list = rk_obj.get("overall") or []
        ranked_ref_keys: list[str] = []
        for aid in ov_list:
            ac = str(aid).strip("[]() ")
            if ac in anon_to_idx:
                idx = anon_to_idx[ac]
                if idx > 0:
                    rk = ref_keys[idx - 1]
                    if rk not in ranked_ref_keys:
                        ranked_ref_keys.append(rk)
        for rk in ref_keys:
            if rk not in ranked_ref_keys:
                ranked_ref_keys.append(rk)
    else:
        ranked_ref_keys = list(ref_keys)

    # Pick top-tier (#2 -> idx 1), median (#5 -> idx 4), lower-accepted (#8 -> idx 7)
    n_r = len(ranked_ref_keys)
    picks = [min(1, n_r - 1), min(4, n_r - 1), min(7, n_r - 1)]
    out: list[str] = []
    for p in picks:
        if ranked_ref_keys[p] not in out:
            out.append(ranked_ref_keys[p])
    for rk in ranked_ref_keys:
        if len(out) >= 3:
            break
        if rk not in out:
            out.append(rk)
    return out[:3]


def run_withdrawn_eval(model_spec: str, workers: int = 8) -> dict[str, Any]:
    """Evaluate withdrawn/desk-rejected PDFs, fit unfiltered stratum-weighted v2.5-listwise calibrator."""
    w_split = json.loads((ROOT / "data/processed/iclr2025_withdrawn_split.json").read_text())
    cal_w = w_split["cal_withdrawn"]
    test_w = w_split["test_withdrawn"]
    all_w = cal_w + test_w

    # Reuse the 45 already-cached ICLR 2025 accepted reference PDFs!
    ref_meta = json.loads((ROOT / "data/processed/openreview_test_refs.json").read_text())
    evaluator = create_evaluator(model_spec)
    tag = model_spec.replace(":", "_")
    ckpt_dos = CheckpointStore(RAW_EVAL_DIR / f"v2_iclr25_dossiers_{tag}.jsonl")
    ckpt_rk = CheckpointStore(RAW_EVAL_DIR / f"v2_iclr25_ranking_{tag}.jsonl")

    # Load cached ref dossiers (all 45 already cached in v2_iclr25_dossiers!)
    ref_dossiers: dict[str, TechnicalDossier] = {}
    valid_refs: list[dict[str, Any]] = []
    for r in ref_meta:
        pid = r["paper_id"]
        ck = CheckpointStore.make_key("dossier", PROMPT_VER, "vis", evaluator.provider, evaluator.model, pid)
        cached = ckpt_dos.get(ck)
        if cached and isinstance(cached.get("dossier"), dict):
            ref_dossiers[pid] = TechnicalDossier(paper_key=pid, model=cached.get("model", evaluator.model), dossier=cached["dossier"])
            valid_refs.append(r)
    print(f"[v2.5 withdrawn] Loaded {len(valid_refs)} cached ICLR 2025 accepted ref dossiers.")

    # Stage A on all withdrawn/desk_rejected PDFs (full 70k + blind-masked vision)
    print(f"[v2.5 withdrawn] Stage A on {len(all_w)} withdrawn/desk_rejected PDFs (workers={workers})...")
    w_dossiers: dict[str, TechnicalDossier] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(
                _extract_pdf_dossier,
                r["paper_id"],
                Path(r["pdf_path"]),
                evaluator,
                ckpt_dos,
                title=r.get("title", ""),
                venue="ICLR",
                use_vision=True,
            ): r["paper_id"]
            for r in all_w
        }
        done = 0
        for fut in as_completed(futs):
            pid = futs[fut]
            try:
                w_dossiers[pid] = fut.result()
            except Exception as exc:
                _check_quota_error(exc)
                print(f"  [WARN] skipping {pid}: {exc}")
            done += 1
            if done % 20 == 0 or done == len(all_w):
                print(f"  Stage A progress: {done}/{len(all_w)}", flush=True)

    valid_w = [r for r in all_w if r["paper_id"] in w_dossiers]
    print(f"[v2.5 withdrawn] Stage B on {len(valid_w)} withdrawn/desk_rejected PDFs vs K=10 refs (workers={workers})...")

    def _rank_w(rec: dict[str, Any]) -> dict[str, Any]:
        pid = rec["paper_id"]
        det_seed = int(hashlib.sha256(f"v2ref:iclr25:{pid}".encode("utf-8")).hexdigest()[:16], 16)
        chosen = select_reference_pool("", valid_refs, k=10, strategy="random", seed=det_seed, exclude_id=pid)
        rk = run_comparative_ranking(
            w_dossiers[pid],
            [ref_dossiers[r["paper_id"]] for r in chosen],
            evaluator,
            n_permutations=1,
            seed=42,
            checkpoint=ckpt_rk,
            prompt_version=PROMPT_VER,
        )
        return {
            "paper_id": pid,
            "y_accept": 0,
            "tier": rec["tier"],
            "avg_rating": rec.get("avg_rating"),
            "pdf_path": rec["pdf_path"],
            "ref_ids": [r["paper_id"] for r in chosen],
            "features_v2": rk.feature_dict_v2(),
            "dim_percentiles": rk.dim_percentiles,
            "rel_score_candidate": rk.rel_score_candidate,
            "rel_score_ref_mean": rk.rel_score_ref_mean,
            "champion_strength": w_dossiers[pid].dossier.get("champion_strength", ""),
            "fatal_flaw_severity": w_dossiers[pid].dossier.get("fatal_flaw_severity", ""),
        }

    w_rows_map: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_rank_w, r): r["paper_id"] for r in valid_w}
        done = 0
        for fut in as_completed(futs):
            pid = futs[fut]
            try:
                w_rows_map[pid] = fut.result()
            except Exception as exc:
                _check_quota_error(exc)
                print(f"  [WARN] Stage B failed {pid}: {exc}")
            done += 1
            if done % 20 == 0 or done == len(valid_w):
                print(f"  Stage B progress: {done}/{len(valid_w)}", flush=True)

    cal_w_rows = [w_rows_map[r["paper_id"]] for r in cal_w if r["paper_id"] in w_rows_map]
    test_w_rows = [w_rows_map[r["paper_id"]] for r in test_w if r["paper_id"] in w_rows_map]

    # Combine 400 cached ICLR 2023 rows + cal_w_rows with exact stratum weighting!
    iclr23 = json.loads((V2_DIR / f"v2_iclr23_cal_N400_{tag}.json").read_text())["rows"]
    comb_rows = []
    strata = []
    for r in iclr23:
        comb_rows.append(r)
        strata.append("accept" if r["y_accept"] == 1 else "reject")
    for r in cal_w_rows:
        comb_rows.append(r)
        strata.append("withdrawn")

    X = np.array([[r["features_v2"][c] for c in FEATURE_COLUMNS_V2] for r in comb_rows], dtype=float)
    y = np.array([r["y_accept"] for r in comb_rows], dtype=int)
    sw = _compute_stratum_weights(strata)

    # 5-fold OOF check
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(y))
    for tr, va in skf.split(X, y):
        cc = PriorAdjustedCalibrator.fit(X[tr], y[tr], FEATURE_COLUMNS_V2, sample_weight=sw[tr])
        oof[va] = cc.predict_proba(X[va])
    cal_unfiltered = PriorAdjustedCalibrator.fit(
        X,
        y,
        FEATURE_COLUMNS_V2,
        sample_weight=sw,
        train_noise_ratio=2.73,
        train_n_reviewers=3.8,
        metadata={
            "source": f"Unfiltered_ICLR2023_N400_plus_Withdrawn_N{len(cal_w_rows)}",
            "stratum_weights": TARGET_STRATUM_WEIGHTS,
            "model": model_spec,
        },
    )
    cal_unfiltered.save(V25_LISTWISE_WEIGHTS)

    print(f"\n=== v2.5 UNFILTERED CALIBRATION (N={len(comb_rows)}: Acc={y.sum()}, DecRej={strata.count('reject')}, Withdrawn={strata.count('withdrawn')}) ===")
    print(f"  5-fold OOF ROC-AUC={roc_auc_score(y, oof, sample_weight=sw):.3f} | Unweighted AUC={roc_auc_score(y, oof):.3f} | ECE={expected_calibration_error(y, oof):.3f} | C={cal_unfiltered.c_reg} | prev={cal_unfiltered.train_prevalence:.3f}")
    # Check withdrawn mean rank vs Accept & Reject
    print(
        f"  Mean r_overall: Accept={np.mean([r['features_v2']['r_overall'] for r in iclr23 if r['y_accept']==1]):.3f} | "
        f"Decided-Reject={np.mean([r['features_v2']['r_overall'] for r in iclr23 if r['y_accept']==0]):.3f} | "
        f"Withdrawn/Desk={np.mean([r['features_v2']['r_overall'] for r in cal_w_rows]):.3f}"
    )

    # Evaluate strictly held-out UNFILTERED ICLR 2025 test set (117 existing + test_w_rows)!
    iclr25_existing = json.loads((V2_DIR / f"v2_iclr25_test_{tag}.json").read_text())["rows"]
    unfilt_25 = iclr25_existing + test_w_rows
    X25 = np.array([[r["features_v2"][c] for c in FEATURE_COLUMNS_V2] for r in unfilt_25], dtype=float)
    y25 = np.array([r["y_accept"] for r in unfilt_25], dtype=int)
    rat25 = np.array([np.nan if r.get("avg_rating") is None else float(r["avg_rating"]) for r in unfilt_25], dtype=float)
    pi25, v25, m25 = lookup_venue_params("ICLR", 2025)
    p25 = cal_unfiltered.predict_proba(X25, venue_accept_rate=pi25, venue_noise_ratio=v25, venue_n_reviewers=m25)
    m25_eval = evaluate_predictions(y25, p25, ratings=rat25, true_venue_rate=pi25)

    print(f"\n=== HELD-OUT UNFILTERED ICLR 2025 (N={len(unfilt_25)}: Acc={y25.sum()}, Rej={(1-y25).sum()}, incl. {len(test_w_rows)} withdrawn) ===")
    print(
        f"  ROC-AUC={m25_eval['roc_auc']:.3f} {m25_eval['roc_auc_ci95']} | ECE={m25_eval['ece']:.3f} | "
        f"Brier={m25_eval['brier']:.3f} | Spearman vs rating={m25_eval.get('spearman_rating', float('nan')):.3f} | "
        f"P range=[{p25.min()*100:.1f}%, {p25.max()*100:.1f}%]"
    )
    for tier in ["desk_rejected", "withdrawn", "reject", "poster", "spotlight", "oral"]:
        idx = [i for i, r in enumerate(unfilt_25) if r["tier"] == tier]
        if idx:
            print(f"  Tier {tier:14s} (n={len(idx):2d}): mean P={p25[idx].mean()*100:5.1f}% (med={np.median(p25[idx])*100:5.1f}%)")

    # Check theoretical ISCA (21%, v=2.0, m=5.0) range!
    pi_i, v_i, m_i = lookup_venue_params("ISCA", 2026)
    perf = np.array([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 4.0, 2.5, 0.5]])
    wrst = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -4.0, -2.5, -0.5]])
    print(
        f"  ISCA (pi=21%, v={v_i}, m={m_i}, gamma={cal_unfiltered.venue_noise_gamma(v_i, m_i):.3f}) "
        f"theoretical range: [{cal_unfiltered.predict_proba(wrst, pi_i, venue_noise_ratio=v_i, venue_n_reviewers=m_i)[0]*100:.1f}%, "
        f"{cal_unfiltered.predict_proba(perf, pi_i, venue_noise_ratio=v_i, venue_n_reviewers=m_i)[0]*100:.1f}%]"
    )

    V25_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "cal_withdrawn_rows": cal_w_rows,
        "test_withdrawn_rows": test_w_rows,
        "iclr25_unfiltered_metrics": m25_eval,
    }
    (V25_DIR / f"v25_withdrawn_{tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_pairwise_cal(model_spec: str, n_cal_pw: int = 120, workers: int = 10) -> dict[str, Any]:
    """Run 3-anchor direct full-paper Advocate+Skeptic pairwise checks on pure same-domain ICLR 2023 cal set & fit v2.5 full calibrator."""
    tag = model_spec.replace(":", "_")
    evaluator = create_evaluator(model_spec)

    # Pure same-domain ICLR 2023 (zero arXiv-vs-OpenReview format confound!)
    d23 = json.loads((ROOT / "data/processed/openreview_v2_cal_500.json").read_text())
    texts_by_id: dict[str, str] = {r["paper_id"]: r["blind_text"] for r in d23["refs"] + d23["cal"]}
    iclr23_rows = json.loads((V2_DIR / f"v2_iclr23_cal_N400_{tag}.json").read_text())["rows"]

    acc_rows = [r for r in iclr23_rows if r["y_accept"] == 1]
    rej_rows = [r for r in iclr23_rows if r["y_accept"] == 0]
    orals_spots = [r for r in acc_rows if r["tier"] in ("oral", "spotlight")]
    posters = [r for r in acc_rows if r["tier"] == "poster"]
    n_acc = min(len(acc_rows), int(round(n_cal_pw * 0.42)))
    n_rej = min(len(rej_rows), n_cal_pw - n_acc)
    sel_acc = (orals_spots + posters)[:n_acc]
    sel_rej = rej_rows[:n_rej]
    selected = [(r, "accept") for r in sel_acc] + [(r, "reject") for r in sel_rej]

    ckpt_rk23 = CheckpointStore(RAW_EVAL_DIR / f"v2_iclr23_ranking_{tag}.jsonl")
    ckpt_pw = CheckpointStore(RAW_EVAL_DIR / f"v25_pairwise_cal_{tag}.jsonl")

    print(f"[v2.5 pairwise_cal] Running 3-anchor direct full-paper Advocate+Skeptic pairwise on {len(selected)} pure ICLR 2023 papers ({len(selected)*3} calls, workers={workers})...")

    def _run_one(item: tuple[dict[str, Any], str]) -> dict[str, Any]:
        rec, stratum = item
        pid = rec["paper_id"]
        ref_ids = rec["ref_ids"]
        anchors = _select_3_anchors_from_ref_order(pid, ref_ids, ckpt_rk23, evaluator, seed=42)
        anchor_pairs = [(rk, texts_by_id[rk]) for rk in anchors if rk in texts_by_id]
        pw = run_direct_pairwise_verification(
            pid, texts_by_id[pid], anchor_pairs, evaluator, seed=42, checkpoint=ckpt_pw
        )
        fv25 = {**rec["features_v2"], "pw_win_rate": pw.pw_win_rate, "pw_margin_mean": pw.pw_margin_mean}
        return {
            **rec,
            "stratum": stratum,
            "features_v25": fv25,
            "pairwise": pw.to_dict(),
        }

    pw_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one, it) for it in selected]
        done = 0
        for fut in as_completed(futs):
            try:
                pw_rows.append(fut.result())
            except Exception as exc:
                _check_quota_error(exc)
                print(f"  [WARN] pairwise cal failed: {exc}")
            done += 1
            if done % 15 == 0 or done == len(selected):
                print(f"  Pairwise cal progress: {done}/{len(selected)}", flush=True)

    X = np.array([[r["features_v25"][c] for c in FEATURE_COLUMNS_V25] for r in pw_rows], dtype=float)
    y = np.array([r["y_accept"] for r in pw_rows], dtype=int)

    print(f"\n=== v2.5 FULL FEATURE AUROCs ON PURE ICLR 2023 (N={len(pw_rows)}, Acc={y.sum()}, Rej={(1-y).sum()}) ===")
    for j, c in enumerate(FEATURE_COLUMNS_V25):
        print(f"  {c:18s}: AUC={roc_auc_score(y, X[:,j]):.3f} | Acc={X[y==1,j].mean():+.3f} vs Rej={X[y==0,j].mean():+.3f}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(y))
    for tr, va in skf.split(X, y):
        cc = PriorAdjustedCalibrator.fit(X[tr], y[tr], FEATURE_COLUMNS_V25)
        oof[va] = cc.predict_proba(X[va])

    cal_v25 = PriorAdjustedCalibrator.fit(
        X,
        y,
        FEATURE_COLUMNS_V25,
        train_noise_ratio=2.73,
        train_n_reviewers=3.8,
        metadata={"source": f"ICLR2023_v25_Full_Pairwise_N{len(pw_rows)}", "model": model_spec},
    )
    cal_v25.save(V25_FULL_WEIGHTS)

    print(f"\n=== v2.5 FULL CALIBRATOR (N={len(pw_rows)}, C={cal_v25.c_reg}, prev={cal_v25.train_prevalence:.3f}) ===")
    print(f"  5-fold OOF AUC={roc_auc_score(y, oof):.3f} | ECE={expected_calibration_error(y, oof):.3f} | OOF range=[{oof.min()*100:.1f}%, {oof.max()*100:.1f}%]")
    for c, wt in sorted(zip(FEATURE_COLUMNS_V25, cal_v25.weights), key=lambda t: -t[1]):
        print(f"    {c:18s}: {wt:+.4f}")

    pi_i, v_i, m_i = lookup_venue_params("ISCA", 2026)
    perf = np.array([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 4.0, 2.5, 0.5, 1.0, 3.0]])
    wrst = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -4.0, -2.5, -0.5, 0.0, -3.0]])
    print(
        f"  ISCA (pi=21%, v={v_i}, m={m_i}, gamma={cal_v25.venue_noise_gamma(v_i, m_i):.3f}) "
        f"theoretical range: [{cal_v25.predict_proba(wrst, pi_i, venue_noise_ratio=v_i, venue_n_reviewers=m_i)[0]*100:.1f}%, "
        f"{cal_v25.predict_proba(perf, pi_i, venue_noise_ratio=v_i, venue_n_reviewers=m_i)[0]*100:.1f}%]"
    )

    V25_DIR.mkdir(parents=True, exist_ok=True)
    (V25_DIR / f"v25_pairwise_cal_{tag}.json").write_text(json.dumps({"rows": pw_rows}, indent=2), encoding="utf-8")
    return {"cal": cal_v25, "rows": pw_rows}


def run_arch_v25(workers: int = 8, include_astra: bool = True) -> dict[str, Any]:
    """Zero-shot Architecture Best vs Regular (15 Best vs 30 Reg) with Direct Pairwise + Sol+Astra ensemble."""
    arch_data = json.loads((ROOT / "data/processed/arch_validation.json").read_text())
    papers = arch_data["papers"]
    v2_sol = json.loads((V2_DIR / "v2_arch_val_codex_gpt-6.2-sol.json").read_text())["rows"]

    ev_sol = create_evaluator("codex:gpt-6.2-sol")
    ckpt_rk_sol = CheckpointStore(RAW_EVAL_DIR / "v2_arch_ranking_codex_gpt-6.2-sol.jsonl")
    ckpt_pw_sol = CheckpointStore(RAW_EVAL_DIR / "v25_arch_pairwise_codex_gpt-6.2-sol.jsonl")

    # Extract 70k blind texts for all needed arch PDFs (CPU only, ~10s)
    needed_pids = set()
    for r in v2_sol:
        needed_pids.add(r["paper_id"])
        needed_pids.update(r["ref_ids"])

    print(f"[v2.5 arch] Loading 70k blind text for {len(needed_pids)} arch PDFs...")
    arch_texts: dict[str, str] = {}
    for pid in sorted(needed_pids):
        raw = blind_pdf_file(Path(papers[pid]["abs_path"]), paper_id=pid, title=papers[pid].get("title", ""), venue=papers[pid].get("venue", ""))
        bp = blind_paper(raw, "Manuscript", max_body_chars=MAX_BODY_CHARS, include_title=False, strict=False)
        arch_texts[pid] = bp.blind_text

    # Step 1: 3-anchor Direct Full-Paper Advocate+Skeptic Pairwise on Sol (45 * 3 = 135 calls)
    print(f"[v2.5 arch] Running 3-anchor direct pairwise (Sol) on {len(v2_sol)} arch papers (workers={workers})...")

    def _pw_one(rec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        pid = rec["paper_id"]
        anchors = _select_3_anchors_from_ref_order(pid, rec["ref_ids"], ckpt_rk_sol, ev_sol, seed=42)
        anchor_pairs = [(rk, arch_texts[rk]) for rk in anchors if rk in arch_texts]
        pw = run_direct_pairwise_verification(pid, arch_texts[pid], anchor_pairs, ev_sol, seed=42, checkpoint=ckpt_pw_sol)
        return pid, pw.to_dict()

    pw_sol_map: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_pw_one, r) for r in v2_sol]
        done = 0
        for fut in as_completed(futs):
            try:
                pid, pw_d = fut.result()
                pw_sol_map[pid] = pw_d
            except Exception as exc:
                _check_quota_error(exc)
                raise
            done += 1
            if done % 15 == 0 or done == len(v2_sol):
                print(f"  Arch pairwise (Sol) progress: {done}/{len(v2_sol)}", flush=True)

    # Step 2 (optional): GPT-6.2-Astra Stage A + Stage B on the exact same 45 papers for 2-model ensemble!
    astra_map: dict[str, dict[str, Any]] = {}
    if include_astra:
        ev_astra = create_evaluator("codex:gpt-6.2-astra")
        ckpt_dos_a = CheckpointStore(RAW_EVAL_DIR / "v2_arch_dossiers_codex_gpt-6.2-astra.jsonl")
        ckpt_rk_a = CheckpointStore(RAW_EVAL_DIR / "v2_arch_ranking_codex_gpt-6.2-astra.jsonl")
        print(f"[v2.5 arch] Stage A (Astra) on {len(needed_pids)} arch PDFs (70k+vision, workers={workers})...")
        dossiers_a: dict[str, TechnicalDossier] = {}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(
                    _extract_pdf_dossier,
                    pid,
                    Path(papers[pid]["abs_path"]),
                    ev_astra,
                    ckpt_dos_a,
                    title=papers[pid].get("title", ""),
                    venue=papers[pid].get("venue", ""),
                    use_vision=True,
                ): pid
                for pid in sorted(needed_pids)
            }
            done = 0
            for fut in as_completed(futs):
                pid = futs[fut]
                try:
                    dossiers_a[pid] = fut.result()
                except Exception as exc:
                    _check_quota_error(exc)
                    raise
                done += 1
                if done % 25 == 0 or done == len(needed_pids):
                    print(f"  Arch Astra Stage A: {done}/{len(needed_pids)}", flush=True)

        print(f"[v2.5 arch] Stage B (Astra) on {len(v2_sol)} arch papers (workers={workers})...")

        def _rk_a(rec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            pid = rec["paper_id"]
            rk = run_comparative_ranking(
                dossiers_a[pid],
                [dossiers_a[rid] for rid in rec["ref_ids"]],
                ev_astra,
                n_permutations=1,
                seed=42,
                checkpoint=ckpt_rk_a,
                prompt_version=PROMPT_VER,
            )
            return pid, {"features_v2": rk.feature_dict_v2(), "dim_percentiles": rk.dim_percentiles}

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_rk_a, r) for r in v2_sol]
            done = 0
            for fut in as_completed(futs):
                try:
                    pid, d_a = fut.result()
                    astra_map[pid] = d_a
                except Exception as exc:
                    _check_quota_error(exc)
                    raise
                done += 1
                if done % 15 == 0 or done == len(v2_sol):
                    print(f"  Arch Astra Stage B: {done}/{len(v2_sol)}", flush=True)

    # Score with v2.5 Full Calibrator + Arbuzov Venue Noise!
    cal_full = PriorAdjustedCalibrator.load(V25_FULL_WEIGHTS)
    cal_lw = PriorAdjustedCalibrator.load(V25_LISTWISE_WEIGHTS)

    out_rows = []
    for r in v2_sol:
        pid = r["paper_id"]
        pi_v, noise_v, m_rev = lookup_venue_params(r["venue"], year=r["year"])
        pw_d = pw_sol_map[pid]

        # Sol-only v2.5 features
        fv25_sol = {**r["features_v2"], "pw_win_rate": pw_d["pw_win_rate"], "pw_margin_mean": pw_d["pw_margin_mean"]}
        p_sol_v25 = cal_full.predict_with_ci(
            fv25_sol, venue_accept_rate=pi_v, venue_noise_ratio=noise_v, venue_n_reviewers=m_rev, k_refs=len(r["ref_ids"])
        )

        # Sol + Astra ensemble features (average all 9 listwise features across Sol & Astra, plus direct pairwise!)
        if pid in astra_map:
            fa = astra_map[pid]["features_v2"]
            fv25_ens = {
                **{c: 0.5 * (r["features_v2"][c] + fa[c]) for c in FEATURE_COLUMNS_V2},
                "pw_win_rate": pw_d["pw_win_rate"],
                "pw_margin_mean": pw_d["pw_margin_mean"],
            }
            p_ens_v25 = cal_full.predict_with_ci(
                fv25_ens, venue_accept_rate=pi_v, venue_noise_ratio=noise_v, venue_n_reviewers=m_rev, k_refs=len(r["ref_ids"])
            )
            p_astra_lw = float(
                cal_lw.predict_proba(
                    np.array([[fa[c] for c in FEATURE_COLUMNS_V2]]),
                    venue_accept_rate=pi_v,
                    venue_noise_ratio=noise_v,
                    venue_n_reviewers=m_rev,
                )[0]
            )
        else:
            fv25_ens = fv25_sol
            p_ens_v25 = p_sol_v25
            p_astra_lw = None

        out_rows.append({
            "paper_id": pid,
            "test_venue_key": r["test_venue_key"],
            "venue": r["venue"],
            "year": r["year"],
            "title": r["title"],
            "is_award": r["is_award"],
            "pi_v": pi_v,
            "p_sol_v25": p_sol_v25["p_accept"],
            "p_ens_v25": p_ens_v25["p_accept"],
            "p_ens_ci90": [p_ens_v25["ci_low"], p_ens_v25["ci_high"]],
            "p_astra_lw": p_astra_lw,
            "pw_win_rate": pw_d["pw_win_rate"],
            "pw_margin_mean": pw_d["pw_margin_mean"],
            "features_v25_ens": fv25_ens,
        })

    y = np.array([1 if r["is_award"] else 0 for r in out_rows], dtype=int)
    for label, key in [("Sol v2.5 (Listwise+PW+Noise)", "p_sol_v25"), ("Sol+Astra Ensemble v2.5", "p_ens_v25"), ("Pairwise Margin Only", "pw_margin_mean")]:
        arr = np.array([r[key] for r in out_rows], dtype=float)
        auc, lo, hi = bootstrap_ci(y, arr, roc_auc_score, n_boot=2000)
        _, pv = stats.mannwhitneyu(arr[y == 1], arr[y == 0], alternative="greater")
        if key != "pw_margin_mean":
            print(
                f"=== {label} ===\n"
                f"  AUROC={auc:.3f} [{lo:.3f}, {hi:.3f}] (p={pv:.4g}) | "
                f"Best mean={arr[y==1].mean()*100:.1f}% (med={np.median(arr[y==1])*100:.1f}%, max={arr[y==1].max()*100:.1f}%) "
                f"vs Reg mean={arr[y==0].mean()*100:.1f}% (med={np.median(arr[y==0])*100:.1f}%)"
            )
        else:
            print(f"=== {label}: AUROC={auc:.3f} (p={pv:.4g}) | Best={arr[y==1].mean():+.2f} vs Reg={arr[y==0].mean():+.2f} ===")

    y26 = np.array([1 if r["is_award"] else 0 for r in out_rows if r["year"] == 2026], dtype=int)
    p26 = np.array([r["p_ens_v25"] for r in out_rows if r["year"] == 2026], dtype=float)
    print(f"  2026-only Anti-Memorization AUROC (Ensemble v2.5) = {roc_auc_score(y26, p26):.3f}")

    print("\n  All 15 Best Papers (Ensemble v2.5):")
    for r in sorted([x for x in out_rows if x["is_award"]], key=lambda x: -x["p_ens_v25"]):
        print(f"    {r['test_venue_key']:11s} {r['paper_id']:14s} | P_ens={r['p_ens_v25']*100:5.1f}% (Sol={r['p_sol_v25']*100:4.1f}%) | PW={r['pw_win_rate']*3:.0f}/3 ({r['pw_margin_mean']:+.2f}) | {r['title'][:52]}")

    V25_DIR.mkdir(parents=True, exist_ok=True)
    (V25_DIR / "v25_arch_val.json").write_text(json.dumps({"rows": out_rows}, indent=2), encoding="utf-8")
    return {"rows": out_rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["withdrawn_eval", "pairwise_cal", "arch_v25"], required=True)
    ap.add_argument("--model", default="codex:gpt-6.2-sol")
    ap.add_argument("--n-cal-pw", type=int, default=120)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-astra", action="store_true")
    args = ap.parse_args()

    if args.mode == "withdrawn_eval":
        run_withdrawn_eval(args.model, workers=args.workers)
    elif args.mode == "pairwise_cal":
        run_pairwise_cal(args.model, n_cal_pw=args.n_cal_pw, workers=args.workers)
    elif args.mode == "arch_v25":
        run_arch_v25(workers=args.workers, include_astra=not args.no_astra)


if __name__ == "__main__":
    main()
