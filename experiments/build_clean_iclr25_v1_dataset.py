"""Build the ICLR 2025 test and reference manifests from early arXiv v1 PDFs."""

from __future__ import annotations

import json
import logging
import math
import random
import re
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Any

import pandas as pd
import pymupdf
import requests
from sklearn.metrics import roc_auc_score

from p_accept.blind import blind_paper, blind_pdf_file

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
TEST_TARGETS = {
    "oral": 4,
    "spotlight": 6,
    "poster": 14,
    "reject": 20,
    "withdrawn": 12,
    "desk_rejected": 4,
}
ACCEPTED_TIERS = ("oral", "spotlight", "poster")
DECISION_TO_TIER = {
    "accept (oral)": "oral",
    "accept (spotlight)": "spotlight",
    "accept (poster)": "poster",
    "reject": "reject",
    "withdrawn": "withdrawn",
    "desk rejected": "desk_rejected",
}
ARXIV_ID = re.compile(r"([0-9]{2}(?:0[1-9]|1[0-2])\.[0-9]{5})(?:v[1-9][0-9]*)?")
REFERENCE_COUNT = 45
WORKERS = 4
REQUEST_INTERVAL = 0.2
REQUEST_LOCK = Lock()
next_request_at = 0.0

Record = dict[str, Any]


def load_candidates() -> dict[str, list[Record]]:
    frame = pd.read_parquet(RAW_DIR / "iclr2025_2k.parquet")
    pools: dict[str, list[Record]] = {tier: [] for tier in TEST_TARGETS}
    seen_arxiv = set()
    seen_openreview = set()
    for row in frame.sort_values("paper_id", kind="stable").itertuples(index=False):
        match = ARXIV_ID.fullmatch(row.arxiv_id) if isinstance(row.arxiv_id, str) else None
        tier = DECISION_TO_TIER.get(str(row.decision).strip().lower())
        if match is None or match[1][:4] > "2411" or tier is None or pd.isna(row.paper_id):
            continue
        arxiv_id = match[1]
        openreview_id = str(row.paper_id)
        if arxiv_id in seen_arxiv or openreview_id in seen_openreview:
            continue
        seen_arxiv.add(arxiv_id)
        seen_openreview.add(openreview_id)
        scores = [] if row.reviewer_scores is None else list(row.reviewer_scores)
        ratings = [float(score) for score in scores if pd.notna(score)]
        ratings = [rating for rating in ratings if math.isfinite(rating)]
        pools[tier].append({
            "paper_id": f"ICLR2025_{openreview_id}",
            "openreview_id": openreview_id,
            "arxiv_id": arxiv_id,
            "title": "" if pd.isna(row.title) else str(row.title),
            "abstract": "" if pd.isna(row.abstract) else str(row.abstract),
            "decision": str(row.decision),
            "tier": tier,
            "y_accept": int(tier in ACCEPTED_TIERS),
            "avg_rating": mean(ratings) if ratings else None,
            "authors": [name.strip() for name in str(row.authors).split(",") if name.strip()]
            if pd.notna(row.authors) else [],
        })

    rng = random.Random(2025)
    for pool in pools.values():
        rng.shuffle(pool)
    return pools


def wait_for_request_slot() -> None:
    global next_request_at
    with REQUEST_LOCK:
        time.sleep(max(0.0, next_request_at - time.monotonic()))
        next_request_at = time.monotonic() + REQUEST_INTERVAL


def download_pdf(arxiv_id: str, directory: Path) -> Path | None:
    version = f"{arxiv_id}v1"
    destination = directory / f"{version}.pdf"
    if destination.is_file():
        return destination

    for attempt in range(3):
        try:
            wait_for_request_slot()
            response = requests.get(
                f"https://arxiv.org/pdf/{version}.pdf",
                timeout=(10, 60),
                headers={"User-Agent": "P-Accept/1.0 (ICLR 2025 research dataset)"},
            )
            response.raise_for_status()
            final_url = response.url.split("?", 1)[0]
            if not final_url.endswith((f"/pdf/{version}", f"/pdf/{version}.pdf")):
                raise ValueError(f"unexpected PDF URL {response.url}")
            if not response.content.startswith(b"%PDF-"):
                raise ValueError("response lacks a PDF header")
            atomic_write(destination, response.content)
            return destination
        except (requests.RequestException, ValueError) as error:
            if attempt == 2:
                logging.warning("Skipping %s after three attempts (%s)", version, error)
            else:
                time.sleep(2 ** attempt)
    return None


def validate_pdf(path: Path, candidate: Record) -> bool:
    # Run PyMuPDF and the blinding pipeline on the main thread.
    try:
        with path.open("rb") as source:
            if source.read(5) != b"%PDF-":
                raise ValueError("missing PDF header")
        with pymupdf.open(path) as pdf:
            if pdf.page_count < 4:
                raise ValueError("fewer than four pages")
            readable_chars = sum(len(page.get_text().strip()) for page in pdf)
            if readable_chars < 4000:
                raise ValueError(f"only {readable_chars} extracted text characters")
        raw = blind_pdf_file(
            path, paper_id=candidate["paper_id"], title=candidate["title"],
            authors=candidate["authors"], venue="ICLR", year=2025,
            label=candidate["tier"],
        )
        blinded = blind_paper(raw, "Paper_00", strict=False)
        if not blinded.audit_passed:
            raise ValueError(f"blinding audit failed ({', '.join(blinded.audit_findings)})")
    except (ValueError, RuntimeError) as error:
        logging.warning("Skipping %s (%s)", path.name, error)
        return False
    return True


def collect(
    executor: ThreadPoolExecutor,
    candidates: Iterator[Record],
    count: int,
    directory: Path,
) -> list[Record]:
    records = []
    while len(records) < count:
        batch = list(islice(candidates, min(WORKERS, count - len(records))))
        if not batch:
            break
        futures = [
            executor.submit(download_pdf, candidate["arxiv_id"], directory)
            for candidate in batch
        ]
        # Consume in shuffled order so network timing cannot change selection.
        for candidate, future in zip(batch, futures):
            path = future.result()
            if path is None:
                continue
            if not validate_pdf(path, candidate):
                path.unlink()
                continue
            record = {key: value for key, value in candidate.items() if key != "authors"}
            records.append({**record, "pdf_path": str(path.relative_to(ROOT))})
    return records


def reference_targets(pools: dict[str, list[Record]]) -> dict[str, int]:
    # Match official ICLR 2025 accepted tier proportions (~78% Poster, ~16% Spotlight, ~6% Oral)
    # so the reference cohort reflects a true accepted conference pool rather than oversampling Orals/Spotlights.
    return {"poster": 35, "spotlight": 7, "oral": 3}


def atomic_write(path: Path, content: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
        try:
            temporary.write(content)
            temporary.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def print_summary(test: list[Record], references: list[Record]) -> None:
    for name, records in (("Test", test), ("References", references)):
        frame = pd.DataFrame(records)
        summary = frame.groupby("tier").agg(
            count=("paper_id", "size"),
            rated=("avg_rating", "count"),
            mean=("avg_rating", "mean"),
            min=("avg_rating", "min"),
            max=("avg_rating", "max"),
        )
        print(f"\n{name} (N={len(records)})")
        print(summary.reindex([tier for tier in TEST_TARGETS if tier in summary.index])
              .to_string(float_format=lambda value: f"{value:.3f}", na_rep="—"))
    rated = pd.DataFrame(test).dropna(subset=["avg_rating"])
    auc = (
        f"{roc_auc_score(rated['y_accept'], rated['avg_rating']):.3f}"
        if rated["y_accept"].nunique() == 2 else "undefined"
    )
    print(f"\nTest human rating AUROC vs y_accept (N={len(rated)}/{len(test)} rated) = {auc}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    pools = load_candidates()
    test_dir = RAW_DIR / "arxiv_iclr2025_clean_v1"
    ref_dir = RAW_DIR / "arxiv_iclr2025_clean_v1_refs"
    for directory in (test_dir, ref_dir, PROCESSED_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    test = []
    references = []
    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        for tier, count in TEST_TARGETS.items():
            selected = collect(executor, iter(pools[tier]), count, test_dir)
            if len(selected) != count:
                raise RuntimeError(f"Test tier {tier}: found {len(selected)} valid PDFs, need {count}")
            test.extend(selected)

        test_ids = {record["arxiv_id"] for record in test}
        reference_pools = {
            tier: [record for record in pools[tier] if record["arxiv_id"] not in test_ids]
            for tier in ACCEPTED_TIERS
        }
        targets = reference_targets(reference_pools)
        queues = {tier: iter(pool) for tier, pool in reference_pools.items()}
        for tier, count in targets.items():
            references.extend(collect(executor, queues[tier], count, ref_dir))

        # If a tier runs out, fill its deficit from the largest remaining tier pools.
        by_pool_size = sorted(reference_pools, key=lambda tier: len(reference_pools[tier]), reverse=True)
        for tier in by_pool_size:
            deficit = REFERENCE_COUNT - len(references)
            references.extend(collect(executor, queues[tier], deficit, ref_dir))
        if len(references) != REFERENCE_COUNT:
            raise RuntimeError(f"Found {len(references)} valid reference PDFs, need {REFERENCE_COUNT}")

    for split, records in (("test", test), ("refs", references)):
        path = PROCESSED_DIR / f"iclr2025_clean_v1_{split}.json"
        content = json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False)
        atomic_write(path, (content + "\n").encode("utf-8"))
    print_summary(test, references)


if __name__ == "__main__":
    main()
