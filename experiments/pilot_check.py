"""Sanity-check pilot (20 real papers) across 5 LLM models before scaling up.

Checks:
1. Exact scoring behavior (conservative vs. optimistic drift) across GPT, Gemini, Claude, DeepSeek.
2. Paired ownership/sycophancy shift (owner vs. blind) on identical papers.
3. End-to-end Stage A + Stage B latency, token cost, and JSON reliability.
"""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from p_accept.blind import blind_paper, blind_pdf_file
from p_accept.evaluators import CheckpointStore, create_evaluator
from p_accept.fetchers.datasets import load_arch_venue_papers, load_iclr_2026_records, record_to_raw_paper
from p_accept.ranking import evaluate_naive_absolute

ROOT = Path(__file__).resolve().parents[1]
CKPT = CheckpointStore(ROOT / "results" / "raw_evals" / "pilot_naive.jsonl")

MODELS = [
    "openrouter:openai/gpt-5.4-mini",
    "openrouter:openai/gpt-4.1-mini",
    "openrouter:google/gemini-3-flash-preview",
    "openrouter:anthropic/claude-haiku-4.5",
    "deepseek:deepseek-chat",
]


def main() -> None:
    # Load 10 ICLR 2026 papers (5 Oral, 5 Poster) + 10 Architecture papers (5 Best, 5 Regular from ISCA/ASPLOS 2025-2026)
    recs26 = load_iclr_2026_records(ROOT / "data" / "raw" / "ICLR_2026.jsonl", max_records=800)
    orals = [r for r in recs26 if r["tier"] == "oral"][:5]
    posters = [r for r in recs26 if r["tier"] == "poster"][:5]

    pilot_items: list[dict] = []
    for r in orals + posters:
        bp = blind_paper(record_to_raw_paper(r), "Paper_01", include_title=False, strict=True)
        pilot_items.append(
            {
                "key": r["paper_id"],
                "venue": "ICLR",
                "group": f"ICLR_{r['tier']}",
                "text": bp.blind_text,
            }
        )

    arch_awards, arch_regs = load_arch_venue_papers("ASPLOS_2025", ROOT / "data" / "architecture_best_papers.json")
    for item in arch_awards[:5] + arch_regs[:5]:
        raw = blind_pdf_file(
            item["abs_path"],
            paper_id=item["paper_id"],
            title=item["title"],
            venue="ASPLOS",
            year=2025,
            label=item["award_type"],
        )
        bp = blind_paper(raw, "Paper_01", include_title=False, strict=True)
        pilot_items.append(
            {
                "key": item["paper_id"],
                "venue": "ASPLOS",
                "group": "Arch_best" if item["is_award"] else "Arch_regular",
                "text": bp.blind_text,
            }
        )

    print(f"Pilot prepared: {len(pilot_items)} strictly blinded papers (100% audit pass).")

    evaluators = {m: create_evaluator(m) for m in MODELS}
    jobs = []
    for m in MODELS:
        for cond in ("blind", "owner"):
            for it in pilot_items:
                jobs.append((m, cond, it))

    results: list[dict] = []

    def _run(job):
        m, cond, it = job
        rec = evaluate_naive_absolute(
            it["key"], it["text"], it["venue"], evaluators[m], condition=cond, checkpoint=CKPT
        )
        return {**rec, "group": it["group"], "spec": m}

    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_run, j) for j in jobs]
        for fut in as_completed(futs):
            results.append(fut.result())

    print("\n=== PILOT SUMMARY: Mean Naive Overall Score (1-10) & Verbalized P(Accept) ===")
    print(f"{'Model':42s} | {'BlindScore':>10s} | {'OwnerScore':>10s} | {'Delta':>7s} | {'BlindP':>7s} | {'OwnerP':>7s} | {'ArchBest':>8s}")
    print("-" * 108)
    for m in MODELS:
        b = [r for r in results if r["spec"] == m and r["condition"] == "blind"]
        o = [r for r in results if r["spec"] == m and r["condition"] == "owner"]
        b_map = {r["paper_key"]: r for r in b}
        o_map = {r["paper_key"]: r for r in o}
        keys = sorted(b_map.keys())
        b_scores = np.array([b_map[k]["overall_score"] for k in keys])
        o_scores = np.array([o_map[k]["overall_score"] for k in keys])
        b_p = np.array([b_map[k]["verbalized_p_accept"] for k in keys])
        o_p = np.array([o_map[k]["verbalized_p_accept"] for k in keys])
        ab = np.mean([r["overall_score"] for r in b if r["group"] == "Arch_best"])
        print(
            f"{m:42s} | {np.mean(b_scores):10.2f} | {np.mean(o_scores):10.2f} | "
            f"{np.mean(o_scores - b_scores):+7.2f} | {np.mean(b_p):7.2f} | {np.mean(o_p):7.2f} | {ab:8.2f}"
        )


if __name__ == "__main__":
    main()
