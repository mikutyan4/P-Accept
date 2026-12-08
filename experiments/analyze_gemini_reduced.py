"""Analyze Gemini 4 Neon Plan B results (M=1, compacted dossiers) vs. GPT-6.2-Sol & GPT-6.2-Astra.

- Exp 2: ICLR 2025 held-out test (116 cached papers, M=1, K=10 from 43 cached refs).
  Gemini features are scored with the FROZEN GPT-6.2-Sol calibrator (ZERO Gemini fitting!)
  to test true zero-shot cross-model calibration transfer & inter-model alignment.
- Exp 4: ALL 15 Architecture Best Papers + 30 Regular Accepted Papers (5 per venue x 6 venues),
  fixed 10 prior-year refs per venue, M=1, venue acceptance prior pi_v.

Reads only cached JSONL checkpoints (zero model calls). Writes results/gemini_reduced_analysis.json.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

from p_accept.calibration import FEATURE_COLUMNS, PriorAdjustedCalibrator, bootstrap_ci, evaluate_predictions
from p_accept.cli import lookup_venue_accept_rate
from p_accept.dossier import extract_dossier
from p_accept.evaluators import CheckpointStore, create_evaluator
from p_accept.ranking import run_comparative_ranking

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RAW = ROOT / "results" / "raw_evals"
GPT = "codex:gpt-6.2-sol"
GEM = "antigravity:gemini-4-neon"
N_PERM = 1


def gem_features(ev, dos_ck, rank_ck, cand_pid, cand_text, ref_items):
    try:
        cand = extract_dossier(cand_pid, cand_text, ev, checkpoint=dos_ck)
        refs = [extract_dossier(rid, txt, ev, checkpoint=dos_ck) for rid, txt in ref_items]
        return run_comparative_ranking(
            cand,
            refs,
            ev,
            n_permutations=N_PERM,
            seed=42,
            checkpoint=rank_ck,
            prompt_version="v2_compact",
        )
    except RuntimeError:
        return None


def naive_lookup(stores, venue, pid):
    k = CheckpointStore.make_key("naive_abs", "v1", "blind", venue, "antigravity", "gemini-4-neon", pid)
    for s in stores:
        r = s.get(k)
        if r is not None:
            return r
    return None


def main() -> None:
    ev = create_evaluator(GEM)
    cal = PriorAdjustedCalibrator.load(ROOT / "configs" / "calibration_weights_codex_gpt-6.2-sol.json")
    meta = json.loads((PROC / "openreview_meta.json").read_text(encoding="utf-8"))
    exp1_naive = CheckpointStore(RAW / "exp1_naive_failures.jsonl")
    out: dict = {
        "calibrator": "frozen GPT-6.2-Sol ICLR 2023 weights (zero Gemini fitting)",
        "n_perm_gemini": N_PERM,
    }

    # ------------------------------------------------------------ Exp 2 (ICLR 2025 held-out test)
    test = json.loads((PROC / "openreview_test.json").read_text(encoding="utf-8"))
    refs = json.loads((PROC / "openreview_test_refs.json").read_text(encoding="utf-8"))
    ref_by = {r["paper_id"]: r for r in refs}
    dos_ck = CheckpointStore(RAW / "or_dossiers_antigravity_gemini-4-neon.jsonl")
    rank_ck = CheckpointStore(RAW / "or_ranking_antigravity_gemini-4-neon.jsonl")
    gpt_rows = {
        r["paper_id"]: r
        for r in json.loads((ROOT / "results" / "exp2_openreview_calibration.json").read_text(encoding="utf-8"))["models"][GPT]["test_rows"]
    }

    cached_refs = [
        r for r in refs
        if dos_ck.get(CheckpointStore.make_key("dossier", "v2_forensic", "antigravity", "gemini-4-neon", r["paper_id"])) is not None
    ]

    rows = []
    for rec in test:
        pid = rec["paper_id"]
        elig = [r for r in cached_refs if r["paper_id"] != pid]
        seed_val = int(hashlib.sha256(f"refsel_cached:test_2025:{pid}".encode("utf-8")).hexdigest()[:16], 16)
        ref_ids = [r["paper_id"] for r in random.Random(seed_val).sample(elig, min(10, len(elig)))]
        rr = gem_features(ev, dos_ck, rank_ck, pid, rec["blind_text"], [(rid, ref_by[rid]["blind_text"]) for rid in ref_ids])
        nv = naive_lookup([exp1_naive], "ICLR", pid)
        if rr is None or nv is None or pid not in gpt_rows:
            continue
        f = rr.feature_dict()
        x = np.array([[f[c] for c in FEATURE_COLUMNS]])
        rows.append({
            "paper_id": pid,
            "y_accept": int(rec["y_accept"]),
            "tier": rec["tier"],
            "avg_rating": rec.get("avg_rating"),
            **f,
            "p_accept": float(cal.predict_proba(x, venue_accept_rate=meta["pi_test"])[0]),
            "naive_score": float(nv["overall_score"]),
            "naive_p": float(nv["verbalized_p_accept"]),
            "gpt_p_accept": float(gpt_rows[pid]["p_accept_multidim"]),
            "gpt_r_overall": float(gpt_rows[pid]["r_overall"]),
            "gpt_naive_score": float(gpt_rows[pid]["naive_overall_score"]),
            "gpt_naive_p": float(gpt_rows[pid]["naive_verbalized_p"]),
        })

    if len(rows) >= 20:
        y = np.array([r["y_accept"] for r in rows], dtype=int)
        rt = np.array([r["avg_rating"] if r["avg_rating"] is not None else np.nan for r in rows], dtype=float)
        g = lambda k: np.array([r[k] for r in rows], dtype=float)
        out["exp2"] = {
            "n": len(rows),
            "gemini_naive_verbalized_p": evaluate_predictions(y, g("naive_p"), ratings=rt, true_venue_rate=meta["pi_test"]),
            "gemini_p_accept_gpt_calibrator": evaluate_predictions(y, g("p_accept"), ratings=rt, true_venue_rate=meta["pi_test"]),
            "gemini_r_overall_auc": float(roc_auc_score(y, g("r_overall"))),
            "inter_model": {
                "naive_score_mean_gap": float(abs(g("naive_score").mean() - g("gpt_naive_score").mean())),
                "naive_score_mae": float(np.mean(np.abs(g("naive_score") - g("gpt_naive_score")))),
                "naive_score_spearman": float(stats.spearmanr(g("naive_score"), g("gpt_naive_score"))[0]),
                "naive_p_mean_gap": float(abs(g("naive_p").mean() - g("gpt_naive_p").mean())),
                "naive_p_mae": float(np.mean(np.abs(g("naive_p") - g("gpt_naive_p")))),
                "naive_p_spearman": float(stats.spearmanr(g("naive_p"), g("gpt_naive_p"))[0]),
                "r_overall_mean_gap": float(abs(g("r_overall").mean() - g("gpt_r_overall").mean())),
                "r_overall_spearman": float(stats.spearmanr(g("r_overall"), g("gpt_r_overall"))[0]),
                "p_accept_mean_gap": float(abs(g("p_accept").mean() - g("gpt_p_accept").mean())),
                "p_accept_mae": float(np.mean(np.abs(g("p_accept") - g("gpt_p_accept")))),
                "p_accept_spearman": float(stats.spearmanr(g("p_accept"), g("gpt_p_accept"))[0]),
            },
            "tier_mean_p_accept": {
                t: float(np.mean([r["p_accept"] for r in rows if r["tier"] == t]))
                for t in ("reject", "poster", "spotlight", "oral")
                if any(r["tier"] == t for r in rows)
            },
            "tier_mean_r_overall": {
                t: float(np.mean([r["r_overall"] for r in rows if r["tier"] == t]))
                for t in ("reject", "poster", "spotlight", "oral")
                if any(r["tier"] == t for r in rows)
            },
            "rows": rows,
        }
        e = out["exp2"]
        print(
            f"[Exp 2 Gemini 4 Neon] N={len(rows)} | Naive AUC={e['gemini_naive_verbalized_p']['roc_auc']:.3f} ECE={e['gemini_naive_verbalized_p']['ece']:.3f} | "
            f"P-Accept (frozen GPT cal) AUC={e['gemini_p_accept_gpt_calibrator']['roc_auc']:.3f} Brier={e['gemini_p_accept_gpt_calibrator']['brier']:.3f} "
            f"ECE={e['gemini_p_accept_gpt_calibrator']['ece']:.3f} PredRate={e['gemini_p_accept_gpt_calibrator']['mean_pred_prob']:.3f} "
            f"Spearman={e['gemini_p_accept_gpt_calibrator'].get('spearman_rating', 0):.3f}"
        )
        print(f"[Exp 2 Inter-Model GPT vs Gemini] {json.dumps({k: round(v, 3) for k, v in e['inter_model'].items()})}")
        print(f"[Exp 2 Tier P(Accept)] {json.dumps({k: round(v, 3) for k, v in e['tier_mean_p_accept'].items()})}")
    else:
        print(f"[Exp 2] Only {len(rows)} complete rows; skipping.")

    # ------------------------------------------------------------ Exp 4 (Architecture zero-shot)
    arch = json.loads((PROC / "arch_validation.json").read_text(encoding="utf-8"))
    papers = arch["papers"]
    adck = CheckpointStore(RAW / "arch_dossiers_antigravity_gemini-4-neon.jsonl")
    arck = CheckpointStore(RAW / "arch_ranking_antigravity_gemini-4-neon.jsonl")
    anck = CheckpointStore(RAW / "arch_naive_antigravity_gemini-4-neon.jsonl")
    gpt4 = {
        r["paper_id"]: r
        for r in json.loads((ROOT / "results" / "exp4_arch_validation.json").read_text(encoding="utf-8"))[GPT]["rows"]
    }

    arows = []
    for pair in arch["pairs"]:
        refs10 = pair["ref_pool_ids"][:10]
        for pid in pair["award_ids"] + pair["regular_ids"][:5]:
            p = papers[pid]
            rr = gem_features(ev, adck, arck, pid, p["blind_text"], [(rid, papers[rid]["blind_text"]) for rid in refs10])
            nv = naive_lookup([anck, exp1_naive], p["venue"], pid)
            if rr is None or nv is None:
                continue
            f = rr.feature_dict()
            pi_v = lookup_venue_accept_rate(p["venue"], year=int(p["year"]))
            x = np.array([[f[c] for c in FEATURE_COLUMNS]])
            arows.append({
                "paper_id": pid,
                "venue_key": pair["test_venue_key"],
                "year": int(p["year"]),
                "is_award": bool(p["is_award"]),
                **f,
                "p_accept": float(cal.predict_proba(x, venue_accept_rate=pi_v)[0]),
                "naive_score": float(nv["overall_score"]),
                "naive_p": float(nv["verbalized_p_accept"]),
                "gpt_p_accept": gpt4.get(pid, {}).get("p_accept"),
                "gpt_naive_score": gpt4.get(pid, {}).get("naive_overall_score"),
            })

    if arows and len({r["is_award"] for r in arows}) == 2:
        ya = np.array([int(r["is_award"]) for r in arows], dtype=int)

        def sep(key):
            v = np.array([r[key] for r in arows], dtype=float)
            pt, lo, hi = bootstrap_ci(ya, v, roc_auc_score, n_boot=2000)
            _, pv = stats.mannwhitneyu(v[ya == 1], v[ya == 0], alternative="greater")
            return {
                "auroc": pt,
                "auroc_ci95": [lo, hi],
                "mann_whitney_p": float(pv),
                "best_mean": float(v[ya == 1].mean()),
                "regular_mean": float(v[ya == 0].mean()),
            }

        out["exp4"] = {
            "n_best": int(ya.sum()),
            "n_regular": int((1 - ya).sum()),
            "gemini_p_accept": sep("p_accept"),
            "gemini_r_overall": sep("r_overall"),
            "gemini_naive_score": sep("naive_score"),
            "gemini_naive_p": sep("naive_p"),
            "gpt_same_subset_p_accept": sep("gpt_p_accept") if all(r["gpt_p_accept"] is not None for r in arows) else None,
            "gpt_same_subset_naive_score": sep("gpt_naive_score") if all(r["gpt_naive_score"] is not None for r in arows) else None,
            "rows": arows,
        }
        e = out["exp4"]
        print(
            f"[Exp 4 Gemini 4 Neon] Best={e['n_best']} Reg={e['n_regular']} | "
            f"P-Accept AUROC={e['gemini_p_accept']['auroc']:.3f} {e['gemini_p_accept']['auroc_ci95']} (p={e['gemini_p_accept']['mann_whitney_p']:.4g}) | "
            f"r_overall AUROC={e['gemini_r_overall']['auroc']:.3f} | "
            f"Naive AUROC={e['gemini_naive_score']['auroc']:.3f} (p={e['gemini_naive_score']['mann_whitney_p']:.4g})"
        )
        if e["gpt_same_subset_p_accept"]:
            print(
                f"[Exp 4 GPT-6.2-Sol same 45 papers] P-Accept AUROC={e['gpt_same_subset_p_accept']['auroc']:.3f} "
                f"vs Naive AUROC={e['gpt_same_subset_naive_score']['auroc']:.3f}"
            )
    else:
        print(f"[Exp 4] Only {len(arows)} complete rows; skipping.")

    out_p = ROOT / "results" / "gemini_reduced_analysis.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
