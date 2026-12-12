"""Replay blinded GPT-6.3-Astra evaluations on hash-pinned public ICLR v1 drafts.

Measure the oral panel for every candidate so the percentile can include *all*
accepted controls. Only gated rows use the second signal for prediction.
No decisions, reviews or numerical ratings are sent to the evaluator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import pymupdf

from p_accept.adjusted import ASTRA
from p_accept.blind import blind_pdf_file
from p_accept.cli import build_parser, evaluate_accepted_pool
from p_accept.evaluators import CheckpointStore
from p_accept.oral import ORAL_K, closest_pool, evaluate_oral_pool


def load_pool(folder, role, limit=None, offset=0):
    rows = json.loads((folder / f"{role}.json").read_text(encoding="utf-8"))
    papers = []
    for row in rows[offset:][:limit]:
        path = folder / "pdfs" / f"{row['arxiv_id']}v1.pdf"
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["pdf_sha256"]:
            raise ValueError(f"Unexpected PDF for {row['paper_id']}")
        paper = blind_pdf_file(
            path, paper_id=row["paper_id"], title=row["title"], authors=row["authors"],
            venue="ICLR", year=2025, label=row["tier"] if role != "test" else "",
        )
        # Matching metadata stays out of both the dossier and the duels.
        paper.metadata.update(topic_abstract=row["abstract"], area=row["area"], pdf_sha256=row["pdf_sha256"])
        papers.append(paper)
        pymupdf.TOOLS.store_shrink(100)
    return papers


def run(folder: Path, stage: str, workers: int, limit: int | None, dry_run: bool, offset: int = 0):
    if offset < 0 or (limit is not None and limit <= 0):
        raise ValueError("The offset must be nonnegative and the limit must be positive.")
    output = folder / stage
    output.mkdir(parents=True, exist_ok=True)
    ckpt = CheckpointStore(folder / "astra.jsonl")
    candidates = load_pool(folder, "test", limit, offset)
    references = load_pool(folder, "refs" if stage == "first" else "oral")
    k = 10 if stage == "first" else ORAL_K
    if {p.paper_id for p in candidates} & {r.paper_id for r in references}:
        raise ValueError("Overlapping candidates and references")
    if stage == "oral" and any(r.label != "oral" for r in references):
        raise ValueError("Oral reference labels required")
    print(f"{stage} • {len(candidates)} drafts / {len(references)} references • {len(ckpt)} cached calls")
    for i, cand in enumerate(candidates, offset + 1):
        dest = output / f"{cand.paper_id}.json"
        audit = closest_pool(cand, references, k=k)
        if len(audit.valid_refs) != k or audit.low_relevance:
            raise ValueError(f"Insufficient panel: {cand.paper_id} {audit.issues}")
        if dest.exists():
            previous = json.loads(dest.read_text(encoding="utf-8"))
            refs = previous["reference_pool" if stage == "first" else "references"]
            if (
                previous.get("candidate_sha256") != cand.metadata["pdf_sha256"]
                or [r["paper_id"] for r in refs] != [r.paper_id for r in audit.valid_refs]
            ):
                raise ValueError(f"Stale result for {cand.paper_id}: check the PDF and selected panel")
            continue
        print(f"{i} {cand.paper_id} sim={audit.mean_topic_similarity:.3f} • {time.strftime('%H:%M:%S')}", flush=True)
        if dry_run:
            continue
        if stage == "first":
            opts = build_parser().parse_args([
                "evaluate", "--candidate", cand.source_path, "--venue", "ICLR", "--year", "2025",
                "--ref-year", "2025", "--model", ASTRA, "--workers", str(workers),
            ])
            result = evaluate_accepted_pool(opts, cand, audit, 2025, "arxiv_v1_benchmark", ckpt)
        else:
            result = evaluate_oral_pool(cand, audit, model=ASTRA, workers=workers, checkpoint=ckpt)
        result["candidate_sha256"] = cand.metadata["pdf_sha256"]
        pending = dest.with_suffix(".tmp")
        pending.write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")
        pending.replace(dest)
        pymupdf.TOOLS.store_shrink(100)
        print(f"Completed {stage} for {cand.paper_id}, {len(ckpt)} cached calls", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/astra"))
    parser.add_argument("--stage", choices=["first", "oral"], required=True)
    parser.add_argument("--offset", type=int, default=0, help="Skip this many candidates in manifest order")
    parser.add_argument("--limit", type=int, help="Maximum number of candidates after the offset")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run(args.data_dir, args.stage, args.workers, args.limit, args.dry_run, args.offset)
