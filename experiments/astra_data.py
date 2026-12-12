"""Reconstruct the pinned Astra cohort or export numerical model outputs.

Only public IDs, labels, checksums and numerical measurements belong in Git.
Keep all paper text, images, dossiers, local paths and raw answers in data/raw.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

from p_accept.ranking import ComparativeRankResult

if __package__:
    from .fit_astra import ASTRA, OUT, PRIOR, write_json
else:
    from fit_astra import ASTRA, OUT, PRIOR, write_json

METADATA_SHA256 = "570937359bd2eeeb11e3a432c41ae608660ac12347727b7506010ac6a4847a86"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(folder, manifest):
    """Recover role manifests from the public ReviewerToo 2k table and v1 PDFs."""
    import pandas as pd
    import requests

    metadata = folder / "iclr2025_2k.parquet"
    if hashlib.sha256(metadata.read_bytes()).hexdigest() != METADATA_SHA256:
        raise ValueError("Expected the pinned ReviewerToo ICLR 2025 metadata table.")
    table = pd.read_parquet(metadata).set_index("paper_id", verify_integrity=True)
    directory = folder / "pdfs"
    directory.mkdir(parents=True, exist_ok=True)
    next_request = 0.0
    seen = set()
    for role, records in manifest.items():
        pool = []
        for record in records:
            pid = record["paper_id"].removeprefix("ICLR2025_")
            meta = table.loc[pid]
            arxiv_id = meta.arxiv_id
            decision = meta.decision.removeprefix("accept (").removesuffix(")")
            if decision != record["tier"] or arxiv_id != record["arxiv_id"] or arxiv_id in seen:
                raise ValueError(f"Label or manuscript mismatch for {pid}")
            seen.add(arxiv_id)
            dest = directory / f"{arxiv_id}v1.pdf"
            if not dest.is_file():
                time.sleep(max(0, next_request - time.monotonic()))
                next_request = time.monotonic() + 3.1
                resp = requests.get(f"https://arxiv.org/pdf/{arxiv_id}v1", timeout=(12, 60),
                                    headers={"User-Agent": "P-Accept/1.0 (academic paper evaluation study)"})
                resp.raise_for_status()
                if hashlib.sha256(resp.content).hexdigest() != record["pdf_sha256"]:
                    raise ValueError(f"Unexpected download for {pid}")
                dest.write_bytes(resp.content)
            if hashlib.sha256(dest.read_bytes()).hexdigest() != record["pdf_sha256"]:
                raise ValueError(f"Unexpected PDF for {pid}")
            pool.append(dict(record, authors=[a.strip() for a in meta.authors.split(",") if a.strip()],
                             title=meta.title, abstract=meta.abstract, area=meta.primary_area,
                             y_accept=int(record["tier"] != "reject")))
        write_json(folder / f"{role}.json", pool)


def _margins(pw):
    """Recover all signed comparisons in anchor order, without publishing critiques."""
    pairs = [[d["margin_cand_first"], d["margin_ref_first"]] for d in pw["anchor_details"]]
    signed = [m for pair in pairs for m in pair]
    if len(signed) != 6 or not all(
        not isinstance(m, bool) and m in (-3, -2, -1, 1, 2, 3) for m in signed
    ):
        raise ValueError(f"Invalid pairwise margins for {pw['candidate_key']}")
    if (
        not math.isclose(sum(m > 0 for m in signed) / 6, pw["pw_win_rate"], abs_tol=1e-8)
        or not math.isclose(sum(signed) / 6, pw["pw_margin_mean"], abs_tol=1e-8)
    ):
        raise ValueError(f"Pairwise summaries and margins disagree for {pw['candidate_key']}")
    return pairs


def export(folder, manifest):
    """Check all panel identities, models and protocol flags before fitting."""
    groups = {role: {r["paper_id"]: r for r in pool} for role, pool in manifest.items()}
    all_rows = [r for pool in manifest.values() for r in pool]
    for key in ("paper_id", "pdf_sha256", "arxiv_id"):
        if len({r[key] for r in all_rows}) != len(all_rows):
            raise ValueError(f"Repeated {key} in the cohort")
    if any(r["tier"] != "oral" for r in manifest["oral"]):
        raise ValueError("All second-panel references must be oral papers")
    if any(r["tier"] not in {"poster", "spotlight", "oral"} for r in manifest["refs"]):
        raise ValueError("Expected accepted first-panel references")
    model = ASTRA.replace("codex:", "codex-cli:")
    rows = []
    for pid, record in groups["test"].items():
        first = read(folder / "first" / f"{pid}.json")
        oral = read(folder / "oral" / f"{pid}.json")
        cal, rank, audit = first["calibration"], first["ranking"], first["protocol_audit"]
        refs = [r["paper_id"] for r in first["reference_pool"]]
        upper = [r["paper_id"] for r in oral["references"]]
        if (
            rank["model"] != model or rank["candidate_key"] != pid
            or first["candidate_sha256"] != record["pdf_sha256"] or oral["candidate_sha256"] != record["pdf_sha256"]
            or first["venue"] != "ICLR" or first["year"] != 2025 or first["ref_year"] != 2025
            or cal["venue_accept_rate"] != PRIOR or cal["recency_logit_offset"] != 0
            or cal["alpha_pw"] != 0.35 or rank["n_permutations"] != 3
            or not all(audit[k] for k in ("compliant", "vision", "independent_dims", "bidirectional_pairwise",
                                          "blinding_audit_passed", "noise_scaling"))
            or len(refs) != 10 or len(set(refs)) != 10 or not set(refs) <= groups["refs"].keys()
            or len(upper) != 3 or len(set(upper)) != 3 or not set(upper) <= groups["oral"].keys()
            or oral["status"] != "scored" or upper != oral["pairwise"]["anchor_keys"]
        ):
            raise ValueError(f"Unexpected provenance or protocol for {pid}")
        for panel, role in ((first["reference_pool"], "refs"), (oral["references"], "oral")):
            if any(r["sha256_short"] != groups[role][r["paper_id"]]["pdf_sha256"][:12] for r in panel):
                raise ValueError(f"Unrecognized reference PDF for {pid}")
        for result, allowed in ((first, refs), (oral, upper)):
            pw = result["pairwise"]
            if (
                pw["model"] != model or pw["candidate_key"] != pid or not pw["bidirectional"]
                or len(set(pw["anchor_keys"])) != 3 or not set(pw["anchor_keys"]) <= set(allowed)
                or pw["n_anchors"] != 3 or len(pw["anchor_details"]) != 3
                or [d["ref_key"] for d in pw["anchor_details"]] != pw["anchor_keys"]
            ):
                raise ValueError(f"Invalid duels for {pid}")
        first_margins = _margins(first["pairwise"])
        margins = _margins(oral["pairwise"])
        reconstructed = sum((int(m > 0) + (m + 3) / 6) / 2 for pair in margins for m in pair) / 6
        if not math.isclose(reconstructed, oral["raw_score"], abs_tol=1e-8):
            raise ValueError(f"Oral margins and score disagree for {pid}")
        rows.append({
            "paper_id": pid, "tier": record["tier"], "y_accept": int(record["tier"] != "reject"),
            "p_single_shot": cal["p_single_shot"], "p_oracle": cal["p_accept"],
            "overall_percentile": rank["dim_percentiles"]["overall"],
            "first_features": ComparativeRankResult(**rank).feature_dict_v2(),
            "first_anchor_ids": first["pairwise"]["anchor_keys"],
            "first_margins": first_margins,
            "first_win_rate": first["pairwise"]["pw_win_rate"],
            "positioning": {k: cal["positioning"][k] for k in ("tier_key", "veto_capped")},
            "ref_ids": refs, "oral_ids": upper,
            "oral_margins": margins,
            "oral_raw": oral["raw_score"],
        })
    return {"model": ASTRA, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "export"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/astra"))
    parser.add_argument("--manifest", type=Path, default=OUT / "cohort.json")
    parser.add_argument("--features", type=Path, default=OUT / "iclr2025.json")
    args = parser.parse_args()
    cohort = read(args.manifest)
    if args.command == "prepare":
        prepare(args.data_dir, cohort)
    else:
        write_json(args.features, export(args.data_dir, cohort))
