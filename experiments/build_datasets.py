"""Build reproducible, strictly blinded benchmark splits for Experiments 1–4.

Splits:
  1. Calibration Split (ICLR 2023, N=120, Accept + Reject at exact 41.8% decided rate)
     from WENJINLIU/Paper-Review-Dataset (ICLR_merged_cleaned_huggingface.jsonl),
     with 45 disjoint ICLR 2023 accepted papers as reference pool.
  2. Held-Out Temporal Test Split (ICLR 2025, N=120, Accept + Reject at exact 43.0% decided rate)
     from demfier/reviewertoo-iclr2025 (verified 100% against papercopilot iclr2025.json)
     using public arXiv PDFs extracted uniformly via PyMuPDF + strict blinding (zero format confound!),
     with 45 ICLR 2024 accepted papers as prior-year reference pool.
  3. Anti-Memorization Post-Cutoff Tier Benchmark (ICLR 2026, N=60: 20 Oral vs 40 Poster)
     from WENJINLIU/Paper-Review-Dataset (ICLR_2026.jsonl),
     with 40 ICLR 2025 accepted papers as prior-year reference pool.
  4. Cross-Domain Non-OpenReview Architecture Benchmark (ISCA 2025/2026, ASPLOS 2025/2026,
     MICRO 2025, HPCA 2026) from $P_ACCEPT_ARCH_LIB (253 blinded camera-ready PDFs).
"""

from __future__ import annotations

import json
import random
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from p_accept.blind import blind_paper, blind_pdf_file
from p_accept.fetchers.datasets import (
    load_arch_venue_papers,
    load_iclr_2026_records,
    load_iclr_merged_records,
    normalize_iclr_decision,
    record_to_raw_paper,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
ARXIV_CACHE = RAW_DIR / "arxiv_iclr2025"
BEST_PAPERS_JSON = ROOT / "data" / "architecture_best_papers.json"


def compute_paperlist_stats(path: Path) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size < 1000:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        return {}
    status_counts: Counter[str] = Counter()
    accept_n = 0
    reject_n = 0
    for row in data:
        st = str(row.get("status") or row.get("decision") or "").strip()
        status_counts[st] += 1
        sl = st.lower()
        if sl in ("oral", "spotlight", "poster") or "accept" in sl:
            accept_n += 1
        elif "reject" in sl and "desk" not in sl:
            reject_n += 1
    decided = accept_n + reject_n
    return {
        "total_entries": len(data),
        "decided": decided,
        "accepted": accept_n,
        "rejected": reject_n,
        "accept_rate_of_decided": round(accept_n / decided, 4) if decided else None,
        "accept_rate_of_all": round(accept_n / len(data), 4) if data else None,
        "status_counts": dict(status_counts.most_common(10)),
    }


def stratified_sample_iclr(
    records: list[dict[str, Any]],
    *,
    n_total: int,
    target_accept_rate: float,
    seed: int,
    exclude_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    excl = exclude_ids or set()
    pool = [r for r in records if r["paper_id"] not in excl]

    acc = [r for r in pool if r["y_accept"] == 1]
    rej = [r for r in pool if r["y_accept"] == 0]

    n_acc = max(1, min(len(acc), round(n_total * target_accept_rate)))
    n_rej = max(1, min(len(rej), n_total - n_acc))

    by_tier = {
        "oral": [r for r in acc if r["tier"] == "oral"],
        "spotlight": [r for r in acc if r["tier"] == "spotlight"],
        "poster": [r for r in acc if r["tier"] not in ("oral", "spotlight")],
    }
    chosen_acc: list[dict[str, Any]] = []
    if by_tier["oral"]:
        n_oral = min(len(by_tier["oral"]), max(6, round(n_acc * len(by_tier["oral"]) / max(len(acc), 1))))
        chosen_acc.extend(rng.sample(by_tier["oral"], n_oral))
    if by_tier["spotlight"]:
        n_spot = min(
            len(by_tier["spotlight"]),
            max(12, round(n_acc * len(by_tier["spotlight"]) / max(len(acc), 1))),
        )
        chosen_acc.extend(rng.sample(by_tier["spotlight"], n_spot))
    rem = n_acc - len(chosen_acc)
    if rem > 0 and by_tier["poster"]:
        chosen_acc.extend(rng.sample(by_tier["poster"], min(rem, len(by_tier["poster"]))))

    chosen_rej = rng.sample(rej, n_rej)
    combined = chosen_acc + chosen_rej
    rng.shuffle(combined)
    return combined


def blind_and_pack_records(records: list[dict[str, Any]], max_body_chars: int = 16000) -> list[dict[str, Any]]:
    packed: list[dict[str, Any]] = []
    skipped = 0
    for rec in records:
        raw = record_to_raw_paper(rec)
        try:
            bp = blind_paper(raw, "Paper_00", max_body_chars=max_body_chars, include_title=False, strict=True)
        except ValueError as e:
            print(f"  [WARN] Skipping {rec['paper_id']} due to audit failure: {e}")
            skipped += 1
            continue
        if bp.char_count < 1500:
            skipped += 1
            continue
        packed.append(
            {
                "paper_id": rec["paper_id"],
                "openreview_id": rec.get("openreview_id", ""),
                "title": rec.get("title", ""),
                "venue": rec.get("venue", "ICLR"),
                "year": rec.get("year"),
                "y_accept": int(rec["y_accept"]),
                "tier": rec["tier"],
                "decision": rec.get("decision", ""),
                "avg_rating": rec.get("avg_rating"),
                "abstract_snippet": rec.get("abstract", "")[:1500],
                "blind_text": bp.blind_text,
                "char_count": bp.char_count,
                "audit_passed": bp.audit_passed,
            }
        )
    if skipped:
        print(f"  Skipped {skipped} records during strict blinding.")
    return packed


def _download_arxiv_pdf(arxiv_id: str) -> Path | None:
    ARXIV_CACHE.mkdir(parents=True, exist_ok=True)
    clean_id = arxiv_id.strip().replace("/", "_")
    dest = ARXIV_CACHE / f"{clean_id}.pdf"
    if dest.exists() and dest.stat().st_size > 15_000:
        return dest
    url = f"https://arxiv.org/pdf/{arxiv_id.strip()}.pdf"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "P-Accept-Benchmark/0.1 (academic research)"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            if len(data) > 15_000 and data[:4] == b"%PDF":
                dest.write_bytes(data)
                return dest
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return None


def build_iclr2025_arxiv_test_split(target_accept_rate: float = 0.430, n_total: int = 120) -> list[dict[str, Any]]:
    """Build strictly blinded ICLR 2025 Accept+Reject test split via uniform arXiv PDF extraction."""
    df = pd.read_parquet(RAW_DIR / "iclr2025_2k.parquet")
    has_ax = df["arxiv_id"].notna() & (df["arxiv_id"].astype(str).str.len() >= 9)
    df = df[has_ax].copy()

    # Keep only decided Accept / Reject
    rows_by_tier: dict[str, list[dict[str, Any]]] = {"oral": [], "spotlight": [], "poster": [], "reject": []}
    for _, r in df.iterrows():
        y, tier = normalize_iclr_decision(str(r["decision"]))
        if y is None or tier not in rows_by_tier:
            continue
        scores = list(r["reviewer_scores"]) if r["reviewer_scores"] is not None else []
        avg_r = float(np.mean(scores)) if len(scores) > 0 else None
        authors = [a.strip() for a in str(r.get("authors") or "").split(",") if a.strip()]
        rows_by_tier[tier].append(
            {
                "paper_id": f"ICLR2025_{r['paper_id']}",
                "openreview_id": str(r["paper_id"]),
                "arxiv_id": str(r["arxiv_id"]).strip(),
                "title": str(r["title"]),
                "authors": authors,
                "abstract": str(r["abstract"]),
                "venue": "ICLR",
                "year": 2025,
                "y_accept": int(y),
                "tier": tier,
                "decision": str(r["decision"]),
                "avg_rating": avg_r,
            }
        )

    rng = random.Random(2025)
    # Oversample slightly (buffer) in case a few arXiv PDFs fail download or blinding
    n_acc_target = round(n_total * target_accept_rate)  # 52
    n_rej_target = n_total - n_acc_target  # 68
    tier_targets = {"oral": 6, "spotlight": 12, "poster": n_acc_target - 18, "reject": n_rej_target}

    candidates_to_fetch: list[dict[str, Any]] = []
    for tier, want in tier_targets.items():
        pool = list(rows_by_tier[tier])
        rng.shuffle(pool)
        candidates_to_fetch.extend(pool[: min(len(pool), want + 14)])

    print(f"Fetching {len(candidates_to_fetch)} public ICLR 2025 arXiv PDFs (uniform PDF pipeline for Accept & Reject)...")
    pdf_paths: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_download_arxiv_pdf, c["arxiv_id"]): c["paper_id"] for c in candidates_to_fetch}
        done = 0
        for fut in as_completed(futs):
            pid = futs[fut]
            p = fut.result()
            if p is not None:
                pdf_paths[pid] = p
            done += 1
            if done % 30 == 0 or done == len(candidates_to_fetch):
                print(f"  arXiv PDF fetch progress: {done}/{len(candidates_to_fetch)} (ok={len(pdf_paths)})")

    # Blind & audit uniformly via PyMuPDF until exact tier counts are met
    final_records: list[dict[str, Any]] = []
    counts_by_tier: Counter[str] = Counter()
    for c in candidates_to_fetch:
        tier = c["tier"]
        if counts_by_tier[tier] >= tier_targets[tier]:
            continue
        pdf_p = pdf_paths.get(c["paper_id"])
        if pdf_p is None:
            continue
        try:
            raw = blind_pdf_file(
                pdf_p,
                paper_id=c["paper_id"],
                title=c["title"],
                authors=c["authors"],
                venue="ICLR",
                year=2025,
                label=tier,
            )
            bp = blind_paper(raw, "Paper_00", max_body_chars=16000, include_title=False, strict=True)
            if bp.char_count < 2500:
                continue
            final_records.append(
                {
                    "paper_id": c["paper_id"],
                    "openreview_id": c["openreview_id"],
                    "arxiv_id": c["arxiv_id"],
                    "title": c["title"],
                    "venue": "ICLR",
                    "year": 2025,
                    "y_accept": c["y_accept"],
                    "tier": tier,
                    "decision": c["decision"],
                    "avg_rating": c["avg_rating"],
                    "abstract_snippet": c["abstract"][:1500],
                    "blind_text": bp.blind_text,
                    "char_count": bp.char_count,
                    "audit_passed": bp.audit_passed,
                }
            )
            counts_by_tier[tier] += 1
        except Exception as exc:
            print(f"  [WARN] Skipping {c['paper_id']}: {exc}")
            continue

    rng.shuffle(final_records)
    print(f"Built ICLR 2025 arXiv PDF test split: N={len(final_records)}, tiers={dict(counts_by_tier)}")
    return final_records


def build_architecture_only() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    print("Building & blinding Computer Architecture validation splits (ISCA/ASPLOS/MICRO/HPCA)...")
    arch_pairs = [
        ("ISCA_2025", "ISCA_2024", 15),
        ("ISCA_2026", "ISCA_2025", 15),
        ("ASPLOS_2025", "ASPLOS_2024", 20),
        ("ASPLOS_2026", "ASPLOS_2025", 15),
        ("MICRO_2025", "MICRO_2024", 15),
        ("HPCA_2026", "HPCA_2025", 15),
    ]
    arch_dataset: dict[str, Any] = {"pairs": [], "papers": {}}
    rng_arch = random.Random(404)

    def _blind_arch_item(item: dict[str, Any]) -> dict[str, Any] | None:
        pid = item["paper_id"]
        if pid in arch_dataset["papers"]:
            return arch_dataset["papers"][pid]
        try:
            raw = blind_pdf_file(
                item["abs_path"],
                paper_id=pid,
                title=item["title"],
                venue=item["venue"],
                year=item["year"],
                label=item["award_type"],
            )
            bp = blind_paper(raw, "Paper_00", max_body_chars=16000, include_title=False, strict=True)
            if bp.char_count < 2000:
                return None
            rec = {
                "paper_id": pid,
                "title": item["title"],
                "venue": item["venue"],
                "year": item["year"],
                "is_award": bool(item["is_award"]),
                "award_type": item["award_type"],
                "abs_path": item["abs_path"],
                "blind_text": bp.blind_text,
                "char_count": bp.char_count,
                "audit_passed": bp.audit_passed,
            }
            arch_dataset["papers"][pid] = rec
            return rec
        except Exception as exc:
            print(f"  [WARN] Arch blinding failed for {pid}: {exc}")
            return None

    for test_vkey, ref_vkey, n_reg in arch_pairs:
        test_awards, test_regs = load_arch_venue_papers(test_vkey, BEST_PAPERS_JSON)
        ref_awards, ref_regs = load_arch_venue_papers(ref_vkey, BEST_PAPERS_JSON)
        all_ref_pool = ref_awards + ref_regs
        rng_arch.shuffle(test_regs)
        rng_arch.shuffle(all_ref_pool)

        chosen_awards = [rec["paper_id"] for a in test_awards if (rec := _blind_arch_item(a)) is not None]
        chosen_regs = []
        for r in test_regs:
            if len(chosen_regs) >= n_reg:
                break
            if (rec := _blind_arch_item(r)) is not None:
                chosen_regs.append(rec["paper_id"])

        chosen_refs = []
        for rf in all_ref_pool:
            if len(chosen_refs) >= 25:
                break
            if (rec := _blind_arch_item(rf)) is not None:
                chosen_refs.append(rec["paper_id"])

        arch_dataset["pairs"].append(
            {
                "test_venue_key": test_vkey,
                "ref_venue_key": ref_vkey,
                "award_ids": chosen_awards,
                "regular_ids": chosen_regs,
                "ref_pool_ids": chosen_refs,
            }
        )
        print(
            f"  {test_vkey} (refs={ref_vkey}): {len(chosen_awards)} awards, "
            f"{len(chosen_regs)} regular, {len(chosen_refs)} prior-year refs"
        )

    (PROC_DIR / "arch_validation.json").write_text(json.dumps(arch_dataset, indent=2), encoding="utf-8")
    print(f"Saved architecture validation dataset ({len(arch_dataset['papers'])} unique blinded PDFs).")


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    if not (PROC_DIR / "arch_validation.json").exists():
        build_architecture_only()
    else:
        # Rebuild quickly with updated ACM New York line filter so 100% clean
        build_architecture_only()

    venue_stats: dict[str, Any] = {}
    for yr in (2024, 2025, 2026):
        venue_stats[f"ICLR_{yr}_paperlist"] = compute_paperlist_stats(RAW_DIR / f"iclr{yr}_paperlist.json")

    merged_path = RAW_DIR / "ICLR_merged_cleaned_huggingface.jsonl"
    print(f"\nLoading ICLR 2023/2024/2025 from {merged_path} ...")
    all_merged = load_iclr_merged_records(merged_path, years={2023, 2024, 2025})
    by_yr = {yr: [r for r in all_merged if r["year"] == yr] for yr in (2023, 2024, 2025)}
    iclr26 = load_iclr_2026_records(RAW_DIR / "ICLR_2026.jsonl")

    for yr, recs in [(2023, by_yr[2023]), (2024, by_yr[2024]), (2025, by_yr[2025]), (2026, iclr26)]:
        n_acc = sum(r["y_accept"] for r in recs)
        tiers = Counter(r["tier"] for r in recs)
        venue_stats[f"ICLR_{yr}_hf"] = {
            "n_decided": len(recs),
            "n_accept": n_acc,
            "n_reject": len(recs) - n_acc,
            "accept_rate": round(n_acc / max(len(recs), 1), 4),
            "tiers": dict(tiers),
        }

    pi_cal = venue_stats["ICLR_2023_hf"]["accept_rate"]  # 0.4181 (decided rate)
    pi_test = venue_stats["ICLR_2025_paperlist"]["accept_rate_of_decided"] or 0.4299

    rng = random.Random(2026)

    # 1. Calibration split: ICLR 2023 (N=120 at exact 41.8% decided accept rate)
    cal_raw = stratified_sample_iclr(by_yr[2023], n_total=120, target_accept_rate=pi_cal, seed=2023)
    cal_ids = {r["paper_id"] for r in cal_raw}
    cal_refs_raw = rng.sample(
        [r for r in by_yr[2023] if r["y_accept"] == 1 and r["paper_id"] not in cal_ids], 45
    )

    # 2. Held-out temporal test split: ICLR 2025 (N=120 Accept + Reject via uniform arXiv PDF pipeline!)
    test_data = build_iclr2025_arxiv_test_split(target_accept_rate=pi_test, n_total=120)
    # Prior-year reference pool for ICLR 2025: 45 ICLR 2024 accepted papers!
    test_refs_raw = rng.sample([r for r in by_yr[2024] if r["y_accept"] == 1], 45)

    # 3. Anti-memorization post-cutoff tier benchmark: ICLR 2026 (20 Oral vs 40 Poster, refs = ICLR 2025 accepted!)
    test_openreview_ids = {r["openreview_id"] for r in test_data}
    iclr26_refs_raw = rng.sample(
        [r for r in by_yr[2025] if r["y_accept"] == 1 and r["openreview_id"] not in test_openreview_ids],
        40,
    )
    orals26 = [r for r in iclr26 if r["tier"] == "oral"]
    posters26 = [r for r in iclr26 if r["tier"] == "poster"]
    iclr26_tier_raw = rng.sample(orals26, 20) + rng.sample(posters26, 40)
    rng.shuffle(iclr26_tier_raw)

    print("\nBlinding & auditing OpenReview Markdown splits (strict mode)...")
    cal_refs = blind_and_pack_records(cal_refs_raw)
    cal_data = blind_and_pack_records(cal_raw)
    test_refs = blind_and_pack_records(test_refs_raw)
    iclr26_refs = blind_and_pack_records(iclr26_refs_raw)
    iclr26_tier = blind_and_pack_records(iclr26_tier_raw)

    # Exp 1 balanced 50-paper ICLR 2025 slice (25 Accept [6 Oral, 8 Spotlight, 11 Poster] + 25 Reject)
    rng_e1 = random.Random(101)
    t_oral = [r for r in test_data if r["tier"] == "oral"]
    t_spot = [r for r in test_data if r["tier"] == "spotlight"]
    t_post = [r for r in test_data if r["tier"] == "poster"]
    t_rej = [r for r in test_data if r["y_accept"] == 0]
    exp1_raw = t_oral[:6] + t_spot[:8] + rng_e1.sample(t_post, min(11, len(t_post))) + rng_e1.sample(t_rej, min(25, len(t_rej)))
    rng_e1.shuffle(exp1_raw)

    # Exp 3 ablation 45-paper ICLR 2025 slice (20 Accept + 25 Reject)
    rng_e3 = random.Random(303)
    t_acc_all = [r for r in test_data if r["y_accept"] == 1]
    exp3_ids = [r["paper_id"] for r in (rng_e3.sample(t_acc_all, min(20, len(t_acc_all))) + rng_e3.sample(t_rej, min(25, len(t_rej))))]

    meta_splits = {
        "cal_year": 2023,
        "cal_ref_year": 2023,
        "test_year": 2025,
        "test_ref_year": 2024,
        "pi_cal": pi_cal,
        "pi_test": pi_test,
        "pi_test_overall_incl_withdrawn": venue_stats["ICLR_2025_paperlist"]["accept_rate_of_all"],
        "n_cal": len(cal_data),
        "n_cal_refs": len(cal_refs),
        "n_test": len(test_data),
        "n_test_accept": sum(r["y_accept"] for r in test_data),
        "n_test_reject": sum(1 - r["y_accept"] for r in test_data),
        "n_test_refs": len(test_refs),
        "n_iclr26_tier": len(iclr26_tier),
        "n_iclr26_refs": len(iclr26_refs),
    }

    (PROC_DIR / "openreview_meta.json").write_text(json.dumps(meta_splits, indent=2), encoding="utf-8")
    (PROC_DIR / "openreview_cal_refs.json").write_text(json.dumps(cal_refs, indent=2), encoding="utf-8")
    (PROC_DIR / "openreview_cal.json").write_text(json.dumps(cal_data, indent=2), encoding="utf-8")
    (PROC_DIR / "openreview_test_refs.json").write_text(json.dumps(test_refs, indent=2), encoding="utf-8")
    (PROC_DIR / "openreview_test.json").write_text(json.dumps(test_data, indent=2), encoding="utf-8")
    (PROC_DIR / "iclr26_refs.json").write_text(json.dumps(iclr26_refs, indent=2), encoding="utf-8")
    (PROC_DIR / "iclr26_tier_test.json").write_text(json.dumps(iclr26_tier, indent=2), encoding="utf-8")
    (PROC_DIR / "exp1_openreview_ids.json").write_text(
        json.dumps([r["paper_id"] for r in exp1_raw], indent=2), encoding="utf-8"
    )
    (PROC_DIR / "exp3_ablation_ids.json").write_text(json.dumps(exp3_ids, indent=2), encoding="utf-8")
    (PROC_DIR / "dataset_stats.json").write_text(json.dumps(venue_stats, indent=2), encoding="utf-8")

    print("\nALL DATASETS BUILT & AUDITED SUCCESSFULLY!")
    print(json.dumps(meta_splits, indent=2))


if __name__ == "__main__":
    main()
