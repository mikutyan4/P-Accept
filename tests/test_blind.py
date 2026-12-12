"""Automated blinding & leakage-audit unit tests (synthetic + all 26 real architecture Best Papers)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pymupdf
import numpy as np
import pytest
from PIL import Image

from p_accept.blind import (
    RawPaper,
    audit_blinding,
    blind_paper,
    blind_pdf_file,
    create_sealed_pool,
    render_blind_page_montages,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BEST_PAPERS_JSON = REPO_ROOT / "data" / "architecture_best_papers.json"


def test_synthetic_blinding_strips_all_cues() -> None:
    raw = RawPaper(
        paper_id="SYN-001",
        title="HyperAccel: Ultra-Fast Matrix Multiplication on Custom Silicon",
        authors=["Alice Zhang", "Bob Smith"],
        raw_text="""Published as a conference paper at ICLR 2025
HyperAccel: Ultra-Fast Matrix Multiplication on Custom Silicon
Alice Zhang, Bob Smith
Stanford University
alice@stanford.edu, bob@stanford.edu
arXiv:2501.12345v2

Abstract
We introduce a novel systolic architecture that achieves 4.2x speedup using IEEE 754 arithmetic.
Our code is available at https://github.com/alicezhang/hyperaccel.
This paper won the Best Paper Award at ISCA 2025.

1 Introduction
In this work, Alice Zhang and colleagues study matrix multiplication.
Permission to make digital or hard copies of all or part of this work for personal or classroom use.
© 2025 IEEE. DOI: 10.1109/ISCA.2025.00012

2 Methodology
We design a hierarchical buffer with 16-way banked SRAM and achieve 92% utilization.

Acknowledgments
Supported by NSF grant 123456.

References
[1] Vaswani et al., NeurIPS 2017.
""",
        venue="ICLR",
        year=2025,
        label="oral",
    )

    bp = blind_paper(raw, "Paper_01", include_title=False, strict=True)
    assert bp.audit_passed, f"Unexpected audit findings: {bp.audit_findings}"
    assert "Alice Zhang" not in bp.blind_text
    assert "Bob Smith" not in bp.blind_text
    assert "alice@stanford.edu" not in bp.blind_text
    assert "ICLR" not in bp.blind_text
    assert "ISCA" not in bp.blind_text
    assert "Best Paper" not in bp.blind_text
    assert "github.com" not in bp.blind_text
    assert "arXiv" not in bp.blind_text
    assert "NSF grant" not in bp.blind_text
    assert "Vaswani" not in bp.blind_text
    assert "FP-754" in bp.blind_text  # technical content preserved!
    assert "16-way banked SRAM" in bp.blind_text


def test_audit_catches_injected_leaks() -> None:
    dirty = "# [Paper_01]\n## Abstract\nAccepted at NeurIPS 2025! Best Paper Award! Email: test@mit.edu"
    passed, findings = audit_blinding(dirty, known_authors=["Jane Doe"])
    assert not passed
    assert len(findings) >= 3


def test_sealed_pool_shuffles_and_separates_manifest(tmp_path: Path) -> None:
    cand = RawPaper("CAND", "Candidate Paper Title Here", "Abstract\nNovel method.\n1 Introduction\nDetails.")
    refs = [
        RawPaper(f"REF_{i}", f"Reference Paper Title {i} Long", f"Abstract\nRef {i} method.\n1 Introduction\nBody {i}.")
        for i in range(5)
    ]
    pool = create_sealed_pool(cand, refs, strict=True)
    assert len(pool.papers) == 6
    assert pool.candidate_anon_id in pool.key_map
    assert pool.key_map[pool.candidate_anon_id]["is_candidate"] is True

    arena, manifest = pool.save(tmp_path / "arena", tmp_path / "sealed")
    assert len(list(arena.glob("Paper_*.md"))) == 6
    assert manifest.exists()
    assert not (arena / "sealed_manifest.json").exists()


def test_render_blind_page_montages_skips_page0_and_masks_terminal_sections(tmp_path: Path) -> None:
    pdf_path = tmp_path / "synthetic.pdf"
    doc = pymupdf.open()
    # Page 0: dark title/author banner (must be skipped completely)
    p0 = doc.new_page(width=600, height=800)
    p0.draw_rect(pymupdf.Rect(50, 50, 550, 750), fill=(0, 0, 0))
    p0.insert_text((80, 120), "Author Name — Stanford University", fontsize=18)

    # Page 1: header band + interior dark diagram + footer band
    p1 = doc.new_page(width=600, height=800)
    p1.draw_rect(pymupdf.Rect(0, 0, 600, 50), fill=(0, 0, 0))  # running header (should be masked white)
    p1.draw_rect(pymupdf.Rect(150, 250, 450, 550), fill=(0.1, 0.1, 0.1))  # interior figure (should remain dark!)
    p1.draw_rect(pymupdf.Rect(0, 750, 600, 800), fill=(0, 0, 0))  # running footer (should be masked white)

    # Page 2: body top + References mid-page + dark content below References (should be masked white)
    p2 = doc.new_page(width=600, height=800)
    p2.insert_text((100, 200), "4 Evaluation Results", fontsize=14)
    p2.insert_text((100, 400), "References", fontsize=14)
    p2.draw_rect(pymupdf.Rect(100, 440, 500, 700), fill=(0, 0, 0))

    doc.save(pdf_path)
    doc.close()

    montages = render_blind_page_montages(pdf_path, tmp_path / "montages", max_montages=2)
    assert len(montages) == 1
    assert montages[0].exists()
    # Montage filename must be completely opaque (never embed source PDF filename!)
    assert montages[0].name == "page_m1.jpg"
    arr = np.asarray(Image.open(montages[0]).convert("L"))
    # 2 interior pages pack into a 1x2 horizontal strip: left is Page 1, right is Page 2
    _, w = arr.shape
    q1 = arr[:, : w // 2]
    q2 = arr[:, w // 2 :]
    # Page 1 header & footer bands masked white; center interior diagram preserved dark
    assert float(q1[: int(q1.shape[0] * 0.07), :].mean()) > 245.0
    assert float(q1[int(q1.shape[0] * 0.93) :, :].mean()) > 245.0
    assert float(q1[int(q1.shape[0] * 0.35) : int(q1.shape[0] * 0.65), int(q1.shape[1] * 0.35) : int(q1.shape[1] * 0.65)].mean()) < 100.0
    # Page 2 bottom half (below "References") masked white
    assert float(q2[int(q2.shape[0] * 0.58) :, :].mean()) > 245.0


def test_stage_a_zero_candidate_header_and_filename_leak(tmp_path: Path) -> None:
    from p_accept.dossier import extract_dossier
    from p_accept.evaluators.base import BaseOfflineEvaluator, EvalResponse

    seen_prompts: list[str] = []

    class _CaptureEval(BaseOfflineEvaluator):
        provider = "mock"
        model = "mock-blind"

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            seen_prompts.append(user_prompt)
            return EvalResponse(
                model="mock-blind",
                provider="mock",
                raw_text="{}",
                parsed={"research_area": "eda", "fatal_flaw_severity": "minor", "champion_strength": "solid"},
            )

    ev = _CaptureEval()
    # 1. Both # [Candidate] and # [Ref_01] headers MUST be neutralized to # [Manuscript]
    extract_dossier("p_cand", "# [Candidate]\n\n## Abstract\nMethod A.", ev, prompt_version="v3_full_veto")
    extract_dossier("p_ref", "# [Ref_01]\n\n## Abstract\nMethod B.", ev, prompt_version="v3_full_veto")
    assert len(seen_prompts) == 2
    for pr in seen_prompts:
        assert "# [Manuscript]" in pr
        assert "[Candidate]" not in pr
        assert "[Ref_01]" not in pr

    # 2. Role-revealing image directory names (cand/ or ref_01/) MUST be rejected
    bad_img = tmp_path / "cand" / "page_m1.jpg"
    bad_img.parent.mkdir(parents=True, exist_ok=True)
    bad_img.write_bytes(b"fake")
    with pytest.raises(ValueError, match="role-revealing image path"):
        extract_dossier("p_cand2", "# [Paper_01]\n\nBody.", ev, prompt_version="v3_full_veto", image_paths=[bad_img])

    # 3. Neutral image directory names (doc_03/page_m1.jpg) pass cleanly
    good_img = tmp_path / "doc_03" / "page_m1.jpg"
    good_img.parent.mkdir(parents=True, exist_ok=True)
    good_img.write_bytes(b"fake")
    td = extract_dossier("p_ok", "# [Paper_03]\n\nBody.", ev, prompt_version="v3_full_veto", image_paths=[good_img])
    assert td.dossier["research_area"] == "eda"

    # A graph-only change must invalidate an otherwise identical cached review.
    from p_accept.evaluators.base import CheckpointStore
    cache = CheckpointStore(tmp_path / "cache.jsonl")
    def review():
        return extract_dossier("p_ok", "# [Paper_03]\n\nBody.", ev, checkpoint=cache,
                               prompt_version="v3_full_veto", image_paths=[good_img])
    review()
    review()
    assert len(cache) == 1 and len(seen_prompts) == 4
    good_img.write_bytes(b"updated")
    review()
    assert len(cache) == 2 and len(seen_prompts) == 5


@pytest.mark.skipif(not BEST_PAPERS_JSON.exists(), reason="Architecture best-paper manifest unavailable")
def test_all_26_real_architecture_best_papers_pass_strict_blinding() -> None:
    lib_root_str = os.environ.get("P_ACCEPT_ARCH_LIB", "")
    if not lib_root_str or not Path(lib_root_str).exists():
        pytest.skip("Set P_ACCEPT_ARCH_LIB to local architecture proceedings PDF root to run 26-PDF audit")
    lib_root = Path(lib_root_str)
    manifest = json.loads(BEST_PAPERS_JSON.read_text(encoding="utf-8"))
    checked = 0
    for vkey, vinfo in manifest["venues"].items():
        for ap in vinfo["award_papers"]:
            pdf_path = lib_root / ap["rel_path"]
            if not pdf_path.exists():
                continue
            raw = blind_pdf_file(
                pdf_path,
                paper_id=ap["id"],
                title=ap["title"],
                venue=vinfo["conference"],
                year=vinfo["year"],
                label=ap["award"],
            )
            bp = blind_paper(raw, "Paper_01", max_body_chars=16000, include_title=False, strict=True)
            assert bp.audit_passed, f"{ap['id']} failed audit: {bp.audit_findings}"
            assert bp.char_count >= 2500, f"{ap['id']} extracted too little text ({bp.char_count} chars)"
            checked += 1
    assert checked == 26, f"Expected 26 verified Best Papers, checked {checked}"
