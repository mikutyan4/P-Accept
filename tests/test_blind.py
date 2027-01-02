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
    _author_pattern,
    _budget_technical_appendix,
    _extract_page0_blind_figure,
    _strip_terminal_sections,
    audit_blinding,
    blind_paper,
    blind_pdf_file,
    count_main_body_pages_from_pages,
    create_sealed_pool,
    extract_pdf_text_geometry_clean,
    render_blind_page_montages,
    split_body_and_technical_appendix,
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
                parsed={
                    "research_area": "eda",
                    "novelty_and_delta_audit": "Novel hardware delta.",
                    "methodology_and_soundness_audit": "Sound derivations.",
                    "full_evaluation_and_visual_audit": "Strong benchmarks.",
                    "writing_and_presentation_audit": "Clear writing.",
                    "fatal_flaw_severity": "minor",
                    "fatal_flaw_reason": "Minor missing ablation.",
                    "champion_strength": "solid",
                    "champion_reason": "Solid engineering improvement.",
                    "key_strengths": ["Fast kernel"],
                    "key_weaknesses_and_gaps": ["Need wider sweep"],
                },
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


def test_wrapped_lowercase_references_line_is_not_a_section_header() -> None:
    """A sentence wrapped so that "references." sits alone on a line must not truncate the body."""
    intro = "1. Introduction\n" + "We study few-shot detection with a handful of normal images. " * 40
    setup = (
        "4.1. Setup\nFor each seed all detectors share the same\nreferences.\n"
        "Evaluation Metrics. We report AUROC.\n"
    )
    results = "4.2. Results\n" + "Table 1 shows consistent gains over every baseline. " * 30
    body = intro + setup + results + "\nReferences\n[1] A. Author. Some paper. 2024.\n"
    stripped = _strip_terminal_sections(body)
    assert "Evaluation Metrics" in stripped
    assert "Table 1 shows consistent gains" in stripped
    assert "[1] A. Author" not in stripped


@pytest.mark.parametrize("header", ["References", "REFERENCES", "5. References", "Appendix", "Acknowledgments"])
def test_capitalized_terminal_headers_are_still_stripped(header: str) -> None:
    body = "1. Introduction\n" + "Main text of the paper. " * 60 + f"\n{header}\n" + "Tail material that must be removed.\n"
    stripped = _strip_terminal_sections(body)
    assert "Main text of the paper." in stripped
    assert "Tail material that must be removed." not in stripped


@pytest.mark.parametrize(
    "leak_phrase",
    [
        "Accept (Poster)",
        "Accept (Oral).",
        "Accept (Spotlight), camera ready",
        "Decision: Accept (Poster) ",
        "Accept: poster",
        "Accept: Oral.",
        "Artifacts Available",
        "Artifacts Evaluated",
        "Artifact Functional",
        "Artifact Reusable",
        "Proceedings of the '25 Symposium",
    ],
)
def test_audit_and_redaction_catch_decision_and_badge_boundaries(leak_phrase: str) -> None:
    dirty = f"# [Paper_01]\n## Abstract\nResult summary.\n## Main Body\nStatus: {leak_phrase}\nEnd."
    passed, findings = audit_blinding(dirty)
    assert not passed, f"audit_blinding missed {leak_phrase!r}"
    assert findings

    raw = RawPaper(
        paper_id="SYN-BOUNDARY",
        title="Neutral Technical Architecture Title",
        authors=["John Smith Jr."],
        raw_text=(
            "Abstract\nWe evaluate a hardware design with IEEE 754 arithmetic.\n"
            f"1 Introduction\n{leak_phrase}\nJohn Smith Jr. evaluated feedback paths.\n"
        ),
    )
    bp = blind_paper(raw, "Paper_01", include_title=False, strict=True)
    assert bp.audit_passed
    assert leak_phrase not in bp.blind_text
    assert "John Smith Jr." not in bp.blind_text
    assert "FP-754" in bp.blind_text
    assert "feedback" in bp.blind_text


def test_award_redaction_does_not_overmatch_normal_prose() -> None:
    raw = RawPaper(
        paper_id="SYN-SAFE",
        title="Statistical Bounds for Distributed Systems",
        raw_text=(
            "Abstract\nWe accept the standard posteriori bound and improve feedback latency.\n"
            "1 Introduction\nOur results use IEEE 754 floating-point units.\n"
        ),
    )
    bp = blind_paper(raw, "Paper_02", include_title=False, strict=True)
    assert bp.audit_passed
    assert "accept the standard posteriori bound" in bp.blind_text
    assert "feedback latency" in bp.blind_text


@pytest.mark.parametrize(
    "award",
    [
        "Outstanding Paper Award",
        "Best Student Paper",
        "Young Scientist Award",
        "Best Resource Paper",
        "Best Social Impact",
        "Distinguished Artifact Award",
    ],
)
def test_award_names_are_blinded_and_audited(award) -> None:
    raw = RawPaper(
        paper_id="SYN-AWARD",
        title="A Study of Systems",
        raw_text=(
            "Abstract\nWe study systems.\n"
            f"1 Introduction\nThis work received the {award} at the conference.\n"
        ),
    )
    bp = blind_paper(raw, "Paper_01", include_title=True, strict=False)
    core = award.split(" Award")[0].lower()
    assert core not in bp.blind_text.lower()
    passed, findings = audit_blinding(f"Received the {award} at the conference.")
    assert not passed
    assert any("award" in str(f).lower() for f in findings)


def test_interior_page_masks_textual_and_graphical_badges_while_preserving_figures(tmp_path: Path) -> None:
    import io

    buf_logo = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 10, 10)).save(buf_logo, format="PNG")
    logo_bytes = buf_logo.getvalue()

    buf_corner = io.BytesIO()
    Image.new("RGB", (48, 48), (15, 15, 15)).save(buf_corner, format="PNG")
    corner_bytes = buf_corner.getvalue()

    pdf_path = tmp_path / "interior_badges.pdf"
    doc = pymupdf.open()

    # Page 0: no Figure 1 (only title/author + repeated venue logo -> Page 0 must be skipped)
    p0 = doc.new_page(width=600, height=800)
    p0.insert_text((80, 100), "Title Without Figures", fontsize=16)
    p0.insert_image(pymupdf.Rect(500, 80, 560, 140), stream=logo_bytes)

    # Page 1: interior page with 4 badge leaks + 1 legitimate Figure 2
    p1 = doc.new_page(width=600, height=800)
    # 1) Textual leaks inside interior body (below 9% top margin y=72)
    p1.insert_text((80, 120), "Accept (Poster) - Artifacts Available", fontsize=12)
    p1.insert_text((80, 150), "Code: https://github.com/alice/secret-repo arXiv:2501.12345v2", fontsize=11)
    # 2) Repeated Page 0 logo placed inside interior body
    p1.insert_image(pymupdf.Rect(470, 180, 530, 240), stream=logo_bytes)
    # 3) Vector badge next to "Artifact Evaluated" text
    p1.draw_rect(pymupdf.Rect(80, 260, 140, 310), fill=(0, 0, 0))
    p1.insert_text((148, 290), "Artifact Evaluated", fontsize=11)
    # 4) Uncaptioned corner icon just below top 9% mask (y=76..112 < 0.14*800)
    p1.insert_image(pymupdf.Rect(535, 76, 575, 112), stream=corner_bytes)
    # 5) Legitimate centered Figure 2 + year tick label "2024" inside diagram
    p1.draw_rect(pymupdf.Rect(160, 380, 440, 560), fill=(0.1, 0.1, 0.1))
    p1.insert_text((160, 580), "Figure 2: Pipeline comparison.", fontsize=11)
    p1.insert_text((280, 610), "2024", fontsize=11)

    doc.save(pdf_path)
    doc.close()

    montages = render_blind_page_montages(pdf_path, tmp_path / "m_badges", max_montages=1, dpi=110)
    assert len(montages) == 1
    arr = np.asarray(Image.open(montages[0]).convert("L"))
    mh, mw = arr.shape
    sx, sy = mw / 600.0, mh / 800.0

    def _mean_box(x0: float, y0: float, x1: float, y1: float) -> float:
        return float(arr[int(y0 * sy) : int(y1 * sy), int(x0 * sx) : int(x1 * sx)].mean())

    # All 4 interior leaks masked white
    assert _mean_box(80, 108, 300, 126) > 245.0
    assert _mean_box(115, 138, 430, 156) > 245.0
    assert _mean_box(470, 180, 530, 240) > 245.0
    assert _mean_box(80, 260, 140, 310) > 245.0
    assert _mean_box(535, 76, 575, 112) > 245.0
    # Legitimate Figure 2 preserved dark & "2024" axis label not wiped
    assert _mean_box(180, 400, 420, 540) < 60.0
    assert float(arr[int(597 * sy) : int(613 * sy), int(278 * sx) : int(312 * sx)].min()) < 100.0


def test_page0_extracts_right_column_figure1_and_redacts_in_crop_text(tmp_path: Path) -> None:
    pdf_path = tmp_path / "page0_fig1.pdf"
    doc = pymupdf.open()
    p0 = doc.new_page(width=600, height=800)
    p0.insert_text((60, 28), "Published as a conference paper at ICLR 2025", fontsize=10)
    p0.insert_text((80, 80), "My Paper Title: Fast Neural Kernels", fontsize=15)
    p0.insert_text((80, 115), "Alice Zhang, Bob Smith — Stanford University", fontsize=10)
    p0.insert_text((80, 132), "alice@stanford.edu", fontsize=9)
    p0.insert_text((50, 175), "Abstract\nWe propose a fast kernel method.", fontsize=10)
    # Right-column Figure 1 + caption containing a secret URL
    p0.draw_rect(pymupdf.Rect(320, 175, 550, 315), fill=(0.08, 0.08, 0.08))
    p0.insert_text((320, 332), "Figure 1: Overview. https://github.com/alice/secret", fontsize=9)

    p1 = doc.new_page(width=600, height=800)
    p1.draw_rect(pymupdf.Rect(150, 250, 450, 550), fill=(0.15, 0.15, 0.15))

    doc.save(pdf_path)
    doc.close()

    montages = render_blind_page_montages(pdf_path, tmp_path / "m_p0", max_montages=1)
    assert len(montages) == 1
    arr = np.asarray(Image.open(montages[0]).convert("L"))
    # 2 tiles horizontally (Page 0 Figure 1 crop + Page 1): left tile is Page 0 crop
    left_tile = arr[:, : arr.shape[1] // 2]
    # Dark Figure 1 diagram is present in left tile, while URL is white-masked
    assert float(left_tile.min()) < 50.0

    # Direct verification of _extract_page0_blind_figure crop content
    doc2 = pymupdf.open(pdf_path)
    pats = [p for p in (_author_pattern("Alice Zhang"),) if p is not None]
    crop_img = _extract_page0_blind_figure(doc2[0], dpi=110, author_pats=pats)
    doc2.close()
    assert crop_img is not None
    carr = np.asarray(crop_img.convert("L"))
    # Upper 70% of crop is the dark diagram; bottom-right caption URL is white-masked
    assert float(carr[int(carr.shape[0] * 0.15) : int(carr.shape[0] * 0.65), int(carr.shape[1] * 0.15) : int(carr.shape[1] * 0.85)].mean()) < 50.0
    assert float(carr[int(carr.shape[0] * 0.86) :, int(carr.shape[1] * 0.50) :].mean()) > 240.0


def test_page0_extracts_pre_abstract_teaser_and_table1(tmp_path: Path) -> None:
    import io

    buf = io.BytesIO()
    Image.new("RGB", (400, 140), (20, 20, 20)).save(buf, format="PNG")

    # 1. Pre-Abstract CVPR/NeurIPS Teaser
    teaser_pdf = tmp_path / "teaser.pdf"
    doc = pymupdf.open()
    p0 = doc.new_page(width=600, height=800)
    p0.insert_text((80, 85), "Teaser Paper Title", fontsize=15)
    p0.insert_text((80, 118), "Jane Doe, MIT  jane@mit.edu", fontsize=10)
    p0.insert_image(pymupdf.Rect(90, 155, 510, 305), stream=buf.getvalue())
    p0.insert_text((90, 322), "Figure 1: Visual teaser above abstract.", fontsize=10)
    p0.insert_text((60, 365), "Abstract\nTeaser papers place Figure 1 before Abstract.", fontsize=10)
    doc.save(teaser_pdf)
    doc.close()

    doc_t = pymupdf.open(teaser_pdf)
    teaser_img = _extract_page0_blind_figure(doc_t[0], dpi=110, author_pats=[])
    doc_t.close()
    assert teaser_img is not None
    tarr = np.asarray(teaser_img.convert("L"))
    assert float(tarr[int(tarr.shape[0] * 0.2) : int(tarr.shape[0] * 0.7), :].mean()) < 60.0

    # 2. Booktabs-style Table 1 on Page 0
    table_pdf = tmp_path / "table1.pdf"
    doc2 = pymupdf.open()
    pt = doc2.new_page(width=600, height=800)
    pt.insert_text((80, 85), "Paper With Table 1", fontsize=15)
    pt.insert_text((80, 118), "Jane Doe, MIT", fontsize=10)
    pt.insert_text((60, 165), "Abstract\nSummary.", fontsize=10)
    pt.insert_text((60, 215), "Table 1: Benchmark results.", fontsize=10)
    pt.draw_line((60, 228), (340, 228), width=1.2)
    pt.insert_text((65, 244), "Method    Score", fontsize=9)
    pt.draw_line((60, 252), (340, 252), width=0.8)
    pt.insert_text((65, 274), "Ours      94.1%", fontsize=9)
    pt.draw_line((60, 288), (340, 288), width=1.2)
    doc2.save(table_pdf)
    doc2.close()

    doc_tb = pymupdf.open(table_pdf)
    tb_img = _extract_page0_blind_figure(doc_tb[0], dpi=110, author_pats=[])
    doc_tb.close()
    assert tb_img is not None


def test_page0_fail_closed_guardrails_reject_unsafe_or_ambiguous_crops(tmp_path: Path) -> None:
    import io

    # 1. Figure touching top header banner (y < 0.08*h = 64) -> must skip Page 0
    p_banner = tmp_path / "fail_banner.pdf"
    d1 = pymupdf.open()
    p0 = d1.new_page(width=600, height=800)
    p0.draw_rect(pymupdf.Rect(100, 40, 500, 220), fill=(0.1, 0.1, 0.1))
    p0.insert_text((100, 236), "Figure 1: Overlaps top banner.", fontsize=10)
    d1.save(p_banner)
    d1.close()
    assert render_blind_page_montages(p_banner, tmp_path / "out1") == []

    # 2. Figure touching bottom-left copyright area (y > 0.65*h = 520 near copyright block) -> must skip
    p_copy = tmp_path / "fail_copyright.pdf"
    d2 = pymupdf.open()
    p0 = d2.new_page(width=600, height=800)
    p0.insert_text((60, 90), "Title\nAlice Author, MIT", fontsize=12)
    p0.insert_text((60, 150), "Abstract\nText.", fontsize=10)
    p0.draw_rect(pymupdf.Rect(55, 520, 280, 640), fill=(0.1, 0.1, 0.1))
    p0.insert_text((55, 655), "Figure 1: Too close to copyright.", fontsize=10)
    p0.insert_text((55, 680), "Permission to make digital or hard copies\n© 2025 ACM.", fontsize=9)
    d2.save(p_copy)
    d2.close()
    assert render_blind_page_montages(p_copy, tmp_path / "out2") == []

    # 3. Small isolated icon (e.g., ACM Artifact Badge 60x50) -> must skip
    buf_icon = io.BytesIO()
    Image.new("RGB", (60, 50), (0, 0, 0)).save(buf_icon, format="PNG")
    p_icon = tmp_path / "fail_icon.pdf"
    d3 = pymupdf.open()
    p0 = d3.new_page(width=600, height=800)
    p0.insert_text((60, 90), "Title\nAlice Author", fontsize=12)
    p0.insert_text((60, 150), "Abstract\nText.", fontsize=10)
    p0.insert_image(pymupdf.Rect(200, 260, 260, 310), stream=buf_icon.getvalue())
    p0.insert_text((180, 325), "Figure 1: Tiny icon.", fontsize=10)
    d3.save(p_icon)
    d3.close()
    assert render_blind_page_montages(p_icon, tmp_path / "out3") == []

    # 4. Prose contamination between figure parts (ambiguous boundary) -> must skip
    p_prose = tmp_path / "fail_prose.pdf"
    d4 = pymupdf.open()
    p0 = d4.new_page(width=600, height=800)
    p0.insert_text((60, 90), "Title\nAlice Author", fontsize=12)
    p0.insert_text((60, 150), "Abstract\nShort abstract.", fontsize=10)
    p0.draw_rect(pymupdf.Rect(80, 210, 500, 310), fill=(0.1, 0.1, 0.1))
    p0.insert_text(
        (80, 325),
        "1 Introduction " + "This is a long body prose paragraph embedded in the gap. " * 6,
        fontsize=9,
    )
    p0.insert_text((80, 390), "Figure 1: Ambiguous gap.", fontsize=10)
    d4.save(p_prose)
    d4.close()
    assert render_blind_page_montages(p_prose, tmp_path / "out4") == []

    # 5. Bottom affiliation footnote without '@' (y > 0.78*h) near Figure 1 -> must skip
    p_foot = tmp_path / "fail_bottom_affil.pdf"
    d5 = pymupdf.open()
    p0 = d5.new_page(width=600, height=800)
    p0.insert_text((60, 90), "Title\nAlice Author", fontsize=12)
    p0.insert_text((60, 150), "Abstract\nShort abstract.", fontsize=10)
    p0.draw_rect(pymupdf.Rect(60, 520, 300, 625), fill=(0.1, 0.1, 0.1))
    p0.insert_text((60, 640), "Figure 1: Bottom figure.", fontsize=10)
    p0.insert_text((60, 665), "1 Stanford University, 2 MIT", fontsize=9)
    d5.save(p_foot)
    d5.close()
    assert render_blind_page_montages(p_foot, tmp_path / "out5") == []


def test_multiline_title_without_metadata_does_not_mask_interior_diagram_labels(tmp_path: Path) -> None:
    pdf_path = tmp_path / "multiline_title.pdf"
    doc = pymupdf.open()
    # Empty metadata title + 2-line large title whose 2nd line has capitalized non-skip words
    p0 = doc.new_page(width=600, height=800)
    p0.insert_text((80, 90), "Adaptive Routing for", fontsize=18)
    p0.insert_text((80, 115), "Token Pruning", fontsize=18)
    p0.insert_text((80, 145), "Alice Zhang", fontsize=10)
    p0.insert_text((60, 190), "Abstract\nWe study routing.", fontsize=10)

    p1 = doc.new_page(width=600, height=800)
    p1.draw_rect(pymupdf.Rect(150, 220, 450, 420), fill=(0.95, 0.95, 0.95), color=(0, 0, 0))
    p1.insert_text((240, 320), "Token Pruning", fontsize=14, color=(0, 0, 0))
    p1.insert_text((240, 355), "Alice Zhang", fontsize=14, color=(0, 0, 0))
    doc.save(pdf_path)
    doc.close()

    montages = render_blind_page_montages(pdf_path, tmp_path / "m_ml", max_montages=1, dpi=110)
    assert len(montages) == 1
    arr = np.asarray(Image.open(montages[0]).convert("L"))
    mh, mw = arr.shape
    sx, sy = mw / 600.0, mh / 800.0
    # "Token Pruning" (2nd title line) MUST remain visible (dark ink), while "Alice Zhang" is masked white
    assert float(arr[int(306 * sy) : int(325 * sy), int(238 * sx) : int(340 * sx)].min()) < 100.0
    assert float(arr[int(341 * sy) : int(360 * sy), int(238 * sx) : int(330 * sx)].mean()) > 235.0


@pytest.mark.parametrize(
    "isbn_snippet",
    [
        "In this long line of technical text " + "explaining memory banking behavior " * 10
        + "ACM ISBN 979-8-4007-1234-5/24/06 appears inline without breaking the sentence.",
        "Technical discussion mentioning ACM\nISBN 979-8-4007-1234-5 wrapped across a newline boundary.",
    ],
)
def test_acm_isbn_long_line_and_wrapped_newline_are_sanitized(isbn_snippet: str) -> None:
    raw = RawPaper(
        paper_id="SYN-ISBN",
        title="Memory Banking Efficiency Analysis",
        raw_text=f"Abstract\nWe evaluate banking.\n\n1 Introduction\n{isbn_snippet}\n\n2 Evaluation\nThroughput improves.\n",
    )
    bp = blind_paper(raw, "Paper_01", include_title=False, strict=True)
    passed, findings = audit_blinding(bp.blind_text)
    assert bp.audit_passed
    assert passed, f"Unexpected audit findings: {findings}"
    assert "979-8-4007-1234-5" not in bp.blind_text
    assert "Throughput improves." in bp.blind_text


def test_symmetric_pdf_compat_math_preservation_and_damaged_glyph_hygiene() -> None:
    """Ligatures/full-width chars normalize symmetrically without corrupting math or bypassing title blinding."""
    dirty_text = (
        "Abstract\nWe study efﬁcient ﬂow with ＩＣＬＲ 2025 bounds.\n\n"
        "1 Introduction\nTitle echo: The Efﬁcient Learning Algorithm.\n"
        "Equations: x², O(n²), 10⁻⁴, ℝⁿ, ½, x₁, θ ≤ γ, x ∈ ℝ, p(x) ∥ pθ(x), "
        "E\x01\x02log pθ\x03 − \ufffd\ufffd + \ue001\uf025\U000f0001.\n"
        "Tab\tand newline preserved."
    )
    title = "The Efﬁcient Learning Algorithm"
    cand = RawPaper(paper_id="C", title=title, raw_text=dirty_text)
    ref = RawPaper(paper_id="R", title=title, raw_text=dirty_text)
    bp_c = blind_paper(cand, "Paper_01", strict=True)
    bp_r = blind_paper(ref, "Paper_01", strict=True)
    assert bp_c.blind_text == bp_r.blind_text
    assert bp_c.audit_passed and bp_r.audit_passed
    # Compatibility ligatures normalized, full-width venue redacted, and ligature title scrubbed
    assert "efficient flow" in bp_c.blind_text
    assert "ICLR" not in bp_c.blind_text and "ＩＣＬＲ" not in bp_c.blind_text
    assert "The Efficient Learning Algorithm" not in bp_c.blind_text
    assert "The Efﬁcient Learning Algorithm" not in bp_c.blind_text
    assert "[MANUSCRIPT_TITLE]" in bp_c.blind_text
    # Direct audit_blinding catches unredacted ligature/normalized title mismatches
    leaked_ok, leaked_findings = audit_blinding("The Efficient Learning Algorithm", forbidden_title=title)
    assert not leaked_ok and any("title_leak" in f for f in leaked_findings)
    # Valid math notation preserved verbatim
    for token in ("x²", "O(n²)", "10⁻⁴", "ℝⁿ", "½", "x₁", "θ ≤ γ", "x ∈ ℝ", "p(x) ∥ pθ(x)"):
        assert token in bp_c.blind_text, f"Math token corrupted: {token!r}"
    assert "Tab\tand newline preserved." in bp_c.blind_text
    assert bp_c.blind_text.count("[UNREADABLE_GLYPH]") == 4
    for bad in ("\x01", "\x02", "\x03", "\ufffd", "\ue001", "\uf025", "\U000f0001"):
        assert bad not in bp_c.blind_text


@pytest.mark.parametrize(
    "heading",
    [
        "A Background",
        "A Notation",
        "A Dataset",
        "A Experimental Details",
        "A Implementation",
        "A.1 Setup",
        "A\nImplementation Details",
        "A\nRELATED WORKS",
        "Appendix A",
        "APPENDIX\n\nA\nTRAINING AND IMPLEMENTATION DETAILS",
        "Appendix\n\nA. Approximate equivalence and variance",
        "I. Proof of Main Theorem",
    ],
)
def test_technical_appendix_detects_all_conference_heading_formats(heading: str) -> None:
    """High-recall detection of ICLR/NeurIPS/ICML post-References technical appendix headers."""
    main = "1 Introduction\n" + ("Core empirical and theoretical contribution. " * 60) + "\n5 Conclusion\nMain findings hold.\n"
    refs = "References\n[1] A. Author and B. Writer. Prior study. 2024.\n"
    app = f"{heading}\nLemma 1: Under bounded gradient variance, the estimator converges at rate O(n^-1/2).\n"
    main_b, tech_app, meta = split_body_and_technical_appendix(main + "\n" + refs + "\n" + app)
    assert meta["appendix_available"] is True
    assert "Main findings hold." in main_b
    assert "Prior study." not in main_b
    assert "Prior study." not in tech_app
    assert "Lemma 1:" in tech_app


def test_technical_appendix_strips_post_references_boilerplate_and_llm_disclosures() -> None:
    """Ethics/Reproducibility/LLM-Usage/Checklist declarations after References must never leak into appendix."""
    main = "1 Introduction\n" + ("We propose a sparse routing mechanism. " * 60) + "\n5 Conclusion\nDone.\n"
    tail = (
        "References\n[1] Jane Roe. Foundation models. 2024.\n\n"
        "Ethics Statement\nThis paper raises no ethical concerns.\n\n"
        "Reproducibility Statement\nAll random seeds and scripts are documented.\n\n"
        "Use of Large Language Models\nLLMs were used solely to polish grammar.\n\n"
        "NeurIPS Paper Checklist\n1. Claims: [Yes] The abstract reflects our contributions.\n\n"
        "A\nTHE USE OF LARGE LANGUAGE MODELS\nWe used an LLM for spelling checks.\n\n"
        "A.1\nPROMPTING POLICY\nNo LLM generated proofs.\n\n"
        "B\nPROOFS OF MAIN THEOREMS\nTheorem 3.1: The spectral gap is bounded below by gamma/2.\n\n"
        "References\n[A1] Secondary Appendix Citation. 2023.\n"
    )
    main_b, tech_app, meta = split_body_and_technical_appendix(main + "\n" + tail)
    assert meta["appendix_available"] is True
    assert "Done." in main_b
    assert "Theorem 3.1:" in tech_app
    for forbidden in (
        "Foundation models",
        "no ethical concerns",
        "All random seeds and scripts",
        "solely to polish grammar",
        "The abstract reflects",
        "spelling checks",
        "No LLM generated proofs",
        "Secondary Appendix Citation",
    ):
        assert forbidden not in tech_app, f"Boilerplate leaked into appendix: {forbidden!r}"


def test_pure_paper_without_appendix_never_leaks_references_or_checklists() -> None:
    """References with author initials/wrapped paper titles and checklists must produce empty appendix."""
    main = "1 Introduction\n" + ("We evaluate low-rank compression across language benchmarks. " * 65) + "\n5 Conclusion\nSummary.\n"
    refs = (
        "References\n"
        "A. Taylan Cemgil, Sumedh Ghaisas, Krishnamurthy Dvijotham, and Pushmeet Kohli.\n"
        "Robust classification via smoothing. Journal of ML, 2023.\n\n"
        "Smith, J. and Doe,\n"
        "A. Rethinking thinking tokens: Llms as improvement\n"
        "arXiv preprint arXiv:2503.20783, 2025.\n\n"
        "A Recurrent Depth Approach. arxiv:2502.05171[cs].\n\n"
        "J. Shortcut learning in generalist robot policies: The role of data diversity. 2024.\n\n"
        "P.\nMcCrory, Consensus statement on metrics. 2023.\n\n"
        "Ethics Statement\nNo human subjects were involved.\n\n"
        "Reproducibility Statement\nCode will be released.\n\n"
        "NeurIPS Paper Checklist\n1. Claims: [Yes]\n"
    )
    main_b, tech_app, meta = split_body_and_technical_appendix(main + "\n" + refs)
    assert meta["appendix_available"] is False
    assert tech_app == ""
    assert "Summary." in main_b
    assert "Cemgil" not in main_b


def test_mid_body_appendix_and_supplementary_prose_never_splits_main_body() -> None:
    """Inline/wrapped prose sentences mentioning Appendix A.3, Supplementary Material, or 'A setup ...' stay in body."""
    body = (
        "1 Introduction\n" + ("Main narrative discussing sparse attention kernels. " * 55) + "\n\n"
        "3 Method\n"
        "Appendix A.3 provides the model architecture and parameter counts.\n"
        "Appendix C.4.2 illustrates their complementary diagnostic value across tasks.\n"
        "We compare five functional families (Supplementary\n"
        "Appendix A) use 1,200/800/1,000 train/val/test samples on each split.\n"
        "Extended tables appear in Supplementary\n"
        "Appendix A, Tables S1-S10), replacing static baselines.\n"
        "Full derivations are deferred to\n"
        "Supplementary Material.\n"
        "supplementary material. The complete codebase will be open-sourced.\n"
        "A setup script loads the checkpoint and runs all five seeds.\n"
        "A preliminary attempt to harmonize features failed under shift.\n\n"
        "5 Conclusion\nFinal main-body conclusion stays intact.\n\n"
        "References\n[1] Prior work. 2024.\n\n"
        "A. Experimental Details\nBatch size is 256 with cosine learning rate decay.\n"
    )
    main_b, tech_app, meta = split_body_and_technical_appendix(body)
    assert meta["appendix_available"] is True
    assert "Final main-body conclusion stays intact." in main_b
    assert "Appendix A.3 provides the model architecture" in main_b
    assert "A setup script loads the checkpoint" in main_b
    assert "Batch size is 256" in tech_app
    assert "Final main-body conclusion" not in tech_app


def test_technical_appendix_full_remaining_budget_and_overflow_prioritization() -> None:
    """Appendices fitting inside max_body_chars stay intact; overflow prioritizes proofs/ablations over related work."""
    main_body = "1 Introduction\n" + ("Main body technical exposition with concrete findings. " * 120)
    toc = "Appendix Contents\n" + "\n".join(f"A.{i} Section {i} " + (". " * 35) + f"{10 + i}" for i in range(1, 25))
    rel_work = "A. Extended Related Work\n" + ("Historical survey of prior literature and taxonomy. " * 260)
    proofs = "B. Proofs of Main Theorems\nTheorem 1 proof: " + ("Applying Cauchy-Schwarz and concentration bounds yields delta. " * 120)
    ablations = "C. Additional Ablation Studies\nTable 9 ablation: " + ("Removing component X drops accuracy by 4.2 points across 5 seeds. " * 120)
    impl = "D. Implementation and Hyperparameter Details\n" + ("AdamW lr=3e-4, weight_decay=0.01, batch=512 on 8 GPUs. " * 120)

    raw = RawPaper(
        paper_id="BUDGET1",
        title="Full Remaining Budget Appendix Test",
        abstract="We evaluate full remaining appendix budget and overflow prioritization.",
        raw_text=f"{main_body}\n\nReferences\n[1] Ref. 2024.\n\n{toc}\n\n{rel_work}\n\n{proofs}\n\n{ablations}\n\n{impl}\n",
    )

    # Case 1: Fits inside 70,000 total budget -> keeps 100% of clean technical appendix (with TOC dots compacted)
    bp_full = blind_paper(raw, "Paper_01", max_body_chars=70000, include_title=False, strict=True, preserve_technical_appendix=True)
    assert bp_full.audit_passed
    assert bp_full.visibility["body_truncated"] is False
    assert bp_full.visibility["appendix_included"] is True
    assert bp_full.visibility["appendix_truncated"] is False
    assert bp_full.visibility["appendix_chars_kept"] > 30000
    full_app = bp_full.blind_text.split("## Technical Appendix (Sanitized Proofs & Extended Results)", 1)[1]
    assert ". . . . . . . . ." not in full_app
    for sec_title in (
        "A. Extended Related Work",
        "B. Proofs of Main Theorems",
        "C. Additional Ablation Studies",
        "D. Implementation and Hyperparameter Details",
    ):
        assert sec_title in full_app

    # Case 2: Overflows total budget -> preserves full Main Body and prioritizes Proofs/Ablations/Impl over Related Work
    budget = 24000
    bp_ovf = blind_paper(raw, "Paper_02", max_body_chars=budget, include_title=False, strict=True, preserve_technical_appendix=True)
    assert bp_ovf.audit_passed
    assert bp_ovf.visibility["body_truncated"] is False
    assert bp_ovf.visibility["appendix_included"] is True
    assert bp_ovf.visibility["appendix_truncated"] is True
    remaining = budget - bp_ovf.visibility["body_chars_kept"]
    assert bp_ovf.visibility["appendix_chars_kept"] <= remaining

    app_text = bp_ovf.blind_text.split("## Technical Appendix (Sanitized Proofs & Extended Results)", 1)[1]
    assert ". . . . . . . . ." not in app_text
    assert "B. Proofs of Main Theorems" in app_text
    assert "C. Additional Ablation Studies" in app_text
    assert "D. Implementation and Hyperparameter Details" in app_text
    assert app_text.index("B. Proofs of Main Theorems") < app_text.index("C. Additional Ablation Studies")
    assert app_text.index("C. Additional Ablation Studies") < app_text.index("D. Implementation and Hyperparameter Details")
    assert "A. Extended Related Work" not in app_text

    # Tight boundary budgets (400..473) must strictly obey len(out) <= budget
    for tight_budget in (400, 440):
        trimmed, is_trunc = _budget_technical_appendix(full_app, tight_budget)
        assert is_trunc is True and len(trimmed) <= tight_budget


def test_generic_details_and_low_priority_overlap_tier_classification() -> None:
    from p_accept.blind import _classify_appendix_section_tier

    expected = {
        "Additional Details": 1,
        "Additional Material": 1,
        "Proof Details": 0,
        "Implementation Details": 0,
        "Additional Ablation Details": 0,
        "Proofs and Limitations": 0,
        "Extended Results": 0,
        "Error Analysis": 0,
        "Statistical Analysis": 0,
        "Ablations": 0,
        "Main Proofs": 0,
        "Prompts and Details": 2,
        "Prompt Details": 2,
        "Details of Limitations": 2,
        "Qualitative Results": 2,
        "Qualitative Analysis": 2,
        "Limitations": 2,
    }
    for heading, tier in expected.items():
        assert _classify_appendix_section_tier(heading) == tier, f"{heading!r} expected tier {tier}"


def test_tier0_non_dilution_and_equal_share_preserves_ablations() -> None:
    def _build_app(first_heading: str) -> str:
        return (
            f"A. {first_heading}\n" + ("Generic supplementary note about setup formatting. " * 25) + "\n\n"
            "B. Main Proofs\n" + ("Theorem proof step applying Hoeffding inequality cleanly. " * 25) + "\n\n"
            "C. Ablations\n" + ("Ablation removing gating drops accuracy by 3.4 points. " * 25) + "\n\n"
            "D. Limitations\n" + ("Outer boundary caveat on extreme low-resource regime. " * 25)
        )

    for budget in (1800, 3200):
        app_det, trunc_det = _budget_technical_appendix(_build_app("Additional Details"), budget)
        app_mat, trunc_mat = _budget_technical_appendix(_build_app("Additional Material"), budget)
        assert trunc_det is True and trunc_mat is True
        assert "B. Main Proofs" in app_det and "C. Ablations" in app_det
        assert "B. Main Proofs" in app_mat and "C. Ablations" in app_mat
        assert app_det == app_mat

    three_tier0 = (
        "A. Main Proofs\n" + ("Theorem proof step applying concentration inequality. " * 25) + "\n\n"
        "B. Ablations\n" + ("Ablation removing core gate hurts accuracy clearly. " * 25) + "\n\n"
        "C. Implementation Details\n" + ("AdamW lr=1e-4 batch=128 cosine schedule 100 epochs. " * 25)
    )
    out, is_trunc = _budget_technical_appendix(three_tier0, 1800)
    assert is_trunc is True and len(out) <= 1800
    for title in ("A. Main Proofs", "B. Ablations", "C. Implementation Details"):
        assert title in out


def test_truncate_body_head_tail_strict_tight_budget() -> None:
    from p_accept.blind import _truncate_body_head_tail

    sample = "Sentence one with technical content. " * 60
    for budget in (0, 50, 140, 400, 440, 1000):
        out, is_trunc = _truncate_body_head_tail(sample, budget)
        assert is_trunc is True
        assert len(out) <= budget, f"budget={budget} exceeded: len={len(out)}"


def test_appendix_omission_marker_when_available_but_excluded() -> None:
    main_body = "1 Introduction\n" + ("Main technical narrative sentence. " * 120)
    app = "References\n[1] Prior work. 2024.\n\nA. Main Proofs\nTheorem 1: Full proof omitted under budget."
    raw = RawPaper(
        paper_id="OMIT_APP",
        title="Appendix Omission Marker Test",
        abstract="Short abstract.",
        raw_text=f"{main_body}\n\n{app}",
    )
    # Main body is ~4200 chars; budget 4400 leaves <400 chars remaining after main body.
    bp = blind_paper(raw, "Paper_01", max_body_chars=4400, preserve_technical_appendix=True)
    assert bp.audit_passed
    assert bp.visibility["appendix_available"] is True
    assert bp.visibility["appendix_included"] is False
    assert bp.visibility["appendix_chars_kept"] == 0
    assert "[... technical appendix omitted" in bp.blind_text
    assert "## Technical Appendix (Sanitized Proofs & Extended Results)" not in bp.blind_text


def test_ten_tier0_headings_tight_budget_never_emit_markerless_stubs() -> None:
    from p_accept.blind import _trim_section_to_budget
    from p_accept.ranking import _is_excerpt_truncated

    ten_tier0 = "\n\n".join(
        f"{chr(65 + i)}. Proof of Lemma {i + 1}\n" + ("Detailed proof step with concentration bound. " * 10)
        for i in range(10)
    )
    # Tight budget leaving avail=420 after the 74-char omission_note (fair_cap=42 < len(marker)+40)
    omission_note_len = len("\n\n[... lower-priority appendix sections omitted for uniform token budget ...]")
    tight_budget = 420 + omission_note_len
    out, is_trunc = _budget_technical_appendix(ten_tier0, tight_budget)
    assert is_trunc is True
    assert len(out) <= tight_budget
    assert _is_excerpt_truncated(out) is True
    assert _trim_section_to_budget("A. Proof of Lemma 1\n" + ("x" * 200), 42) == ""
    assert _trim_section_to_budget("A. Proof of Lemma 1\n" + ("x" * 200), 82) == ""
    marked = _trim_section_to_budget("A. Proof of Lemma 1\n" + ("x" * 200), 100)
    assert "[... section trimmed for token budget ...]" in marked and len(marked) <= 100


def test_inline_appendix_false_separates_body_audits_appendix_and_restores_stage_c() -> None:
    main_body = "1 Introduction\n" + ("Main technical narrative sentence. " * 40)
    app = (
        "References\n[1] Prior work. 2024.\n\n"
        "A. Main Proofs\nTheorem 1: Full proof establishing bound 0.91 across seeds.\n\n"
        "B. Ablations\nTable 4 shows removing gate drops F1 from 84.2 to 79.5."
    )
    raw = RawPaper(
        paper_id="SEP_APP",
        title="Separate Appendix Mode Test",
        abstract="Short abstract.",
        raw_text=f"{main_body}\n\n{app}",
        authors=["Dr. Unique Authorname"],
    )
    bp = blind_paper(raw, "Paper_01", max_body_chars=12000, preserve_technical_appendix=True, inline_appendix=False)
    assert bp.audit_passed is True
    assert "## Technical Appendix" not in bp.blind_text
    assert "[... technical appendix omitted" not in bp.blind_text
    assert "Theorem 1" not in bp.blind_text
    assert "Theorem 1" in bp.appendix_text
    assert "84.2" in bp.appendix_text
    assert bp.visibility["appendix_available"] is True
    assert bp.visibility["appendix_included"] is False
    assert bp.visibility["appendix_truncated"] is False
    assert bp.visibility["appendix_chars_kept"] == 0
    assert bp.visibility["appendix_chars_raw"] > 0

    full = bp.full_blind_text_with_appendix()
    assert "## Technical Appendix (Sanitized Proofs & Extended Results)" in full
    assert "Theorem 1" in full
    # Idempotent if already present
    assert bp.full_blind_text_with_appendix() == full
    bp_inlined = blind_paper(raw, "Paper_01", max_body_chars=12000, preserve_technical_appendix=True, inline_appendix=True)
    assert bp_inlined.full_blind_text_with_appendix() == bp_inlined.blind_text

    # Appendix-only leak (non-redacted title inside appendix) is caught when inline_appendix=False
    leaky_raw = RawPaper(
        paper_id="LEAK_APP",
        title="Quantum Hyperbolic Flamingo Networks",
        abstract="Clean abstract without title.",
        raw_text=f"{main_body}\n\nReferences\n[1] Prior.\n\nA. Code Notes\nSee Quantum Hyperbolic Flamingo Networks.",
    )
    from p_accept.blind import audit_blinding

    ok, findings = audit_blinding("See Quantum Hyperbolic Flamingo Networks.", forbidden_title=leaky_raw.title)
    assert ok is False and findings
    # Note: blind_paper scrubs title automatically; verify explicit audit_blinding invocation on appendix_text
    bp_clean = blind_paper(
        leaky_raw, "Paper_02", max_body_chars=12000, strict=True, preserve_technical_appendix=True, inline_appendix=False
    )
    assert bp_clean.audit_passed is True
    assert "quantum hyperbolic flamingo networks" not in bp_clean.appendix_text.lower()


def test_inline_appendix_false_strict_audit_catches_unscrubbed_appendix_leak(monkeypatch) -> None:
    import p_accept.blind as blind_mod

    main_body = "1 Introduction\n" + ("Main technical narrative sentence. " * 20)
    raw = RawPaper(
        paper_id="APP_LEAK_STRICT",
        title="Clean Title",
        abstract="Clean abstract.",
        raw_text=f"{main_body}\n\nReferences\n[1] Prior.\n\nA. Proofs\nAppendix text.",
    )
    orig_audit = blind_mod.audit_blinding

    def _fake_audit(text: str, **kwargs):
        if "Appendix text." in text:
            return False, ["url_leak: simulated appendix leak"]
        return orig_audit(text, **kwargs)

    monkeypatch.setattr(blind_mod, "audit_blinding", _fake_audit)
    with pytest.raises(ValueError, match="appendix:url_leak"):
        blind_paper(raw, "Paper_01", max_body_chars=12000, strict=True, preserve_technical_appendix=True, inline_appendix=False)


def test_select_targeted_appendix_sections_refs_keywords_fallback_and_budget() -> None:
    from p_accept.blind import select_targeted_appendix_sections

    app = (
        "A. Limitations\n" + ("Minor outer caveat unrelated to core proof. " * 30) + "\n\n"
        "B. Additional Details\n" + ("Generic supplementary formatting note. " * 30) + "\n\n"
        "C. Convergence Analysis\nTheorem 2 proves spectral contraction with Eq. 5 rate bound. "
        + ("Detailed algebraic step of theorem proof. " * 30) + "\n\n"
        "D. Extended Ablations\nTable 9 evaluates cosine annealing and gradient clipping. "
        + ("Measured F1 score across five seeds. " * 30)
    )
    # Explicit reference to Appendix C / Theorem 2 / Table 9 outranks earlier sections A & B.
    gaps = [
        {
            "claim_id": "C1",
            "detail": "Proof of Theorem 2 deferred to Appendix C using Eq. 5.",
            "causal_path": "Unverified bound",
            "source_spans": ["App. C", "Table 9"],
        }
    ]
    excerpt, truncated = select_targeted_appendix_sections(app, gaps, max_chars=2200)
    assert truncated is True
    assert len(excerpt) <= 2200
    assert "C. Convergence Analysis" in excerpt
    assert "D. Extended Ablations" in excerpt
    assert "A. Limitations" not in excerpt

    # Keyword-only match selects matching section
    kw_gaps = [{"claim_id": "C1", "detail": "Missing annealing clipping control.", "causal_path": "x", "source_spans": []}]
    kw_excerpt, kw_trunc = select_targeted_appendix_sections(app, kw_gaps, max_chars=1500)
    assert kw_trunc is True and len(kw_excerpt) <= 1500
    assert "D. Extended Ablations" in kw_excerpt

    # Zero match falls back to Tier-0 (C & D outrank A & B)
    fb_gaps = [{"claim_id": "C1", "detail": "Completely unrelated zeppelin xylophone.", "causal_path": "x", "source_spans": []}]
    fb_excerpt, fb_trunc = select_targeted_appendix_sections(app, fb_gaps, max_chars=1600)
    assert fb_trunc is True and len(fb_excerpt) <= 1600
    assert "C. Convergence Analysis" in fb_excerpt or "D. Extended Ablations" in fb_excerpt

    # Empty, fits whole, and ultra-tight budgets
    assert select_targeted_appendix_sections("", gaps, max_chars=1000) == ("", False)
    whole, w_trunc = select_targeted_appendix_sections(app, gaps, max_chars=len(app) + 50)
    assert w_trunc is False and "A. Limitations" in whole and "D. Extended Ablations" in whole
    for tight in (0, 20, 80, 150, 400):
        t_out, t_trunc = select_targeted_appendix_sections(app, gaps, max_chars=tight)
        assert t_trunc is True and len(t_out) <= tight


def test_budget_technical_appendix_decrements_rem_slots_on_skipped_slice(monkeypatch) -> None:
    import p_accept.blind as blind_mod

    three_tier0 = (
        "A. Main Proofs\n" + ("P" * 500) + "\n\n"
        "B. Ablations\n" + ("A" * 350) + "\n\n"
        "C. Implementation Details\n" + ("I" * 350)
    )
    orig_trim = blind_mod._trim_section_to_budget
    seen_limits: list[int] = []

    def _spy_trim(section: str, limit: int) -> str:
        seen_limits.append(limit)
        if section.startswith("A. Main Proofs"):
            return ""
        return orig_trim(section, limit)

    monkeypatch.setattr(blind_mod, "_trim_section_to_budget", _spy_trim)
    omission_len = len("\n\n[... lower-priority appendix sections omitted for uniform token budget ...]")
    budget = 700 + omission_len
    out, is_trunc = _budget_technical_appendix(three_tier0, budget)
    assert is_trunc is True and len(out) <= budget
    # After A is skipped, remaining=700 must be split over 2 remaining slots (350 each), floored at 300.
    assert seen_limits[0] == 300
    assert seen_limits[1] == 700 // 2
    assert "B. Ablations" in out and "C. Implementation Details" in out


def test_ten_matched_sections_tight_budget_keeps_top_match_and_truncate_never_markerless() -> None:
    from p_accept.blind import _classify_appendix_section_tier, _truncate_body_head_tail, select_targeted_appendix_sections

    assert _classify_appendix_section_tier("Reproducibility Checklist") == 0
    assert _classify_appendix_section_tier("Reproducible Experiments") == 0

    ten_matched = "\n\n".join(
        f"{chr(65 + i)}. Proof of Lemma {i + 1}\n"
        + (f"Special targetproof keyword for Theorem 2 Eq. 5. " if i == 0 else "Lemma proof step. ")
        + ("Detailed proof derivation with concentration bound. " * 10)
        for i in range(10)
    )
    omission_note_len = len("\n\n[... lower-priority appendix sections omitted for uniform token budget ...]")
    tight_budget = 420 + omission_note_len
    gaps = [
        {
            "claim_id": "C1, C2",
            "detail": "Missing targetproof proof of Theorem 2 Eq. 5.",
            "causal_path": "Unverified",
            "source_spans": ["App. A"],
        }
    ]
    out, is_trunc = select_targeted_appendix_sections(ten_matched, gaps, max_chars=tight_budget)
    assert is_trunc is True and len(out) <= tight_budget
    assert "A. Proof of Lemma 1" in out and "targetproof" in out

    # Tiny budgets never return an unmarked raw slice
    sample = "Sentence one with technical content. " * 40
    assert _truncate_body_head_tail(sample, 0) == ("", True)
    assert _truncate_body_head_tail(sample, 50) == ("", True)
    tiny_out, tiny_trunc = _truncate_body_head_tail(sample, 140)
    assert tiny_trunc is True and len(tiny_out) <= 140
    assert "middle section omitted" in tiny_out


def test_generic_heading_late_table_no_app_ref_selected_and_retained_intact() -> None:
    from p_accept.blind import select_targeted_appendix_sections

    table_block = (
        "Table 12: ResNet-50 and WMT-14 baseline comparison\n"
        "Method | Acc ± std | Delta | LR | Seeds\n"
        "PriorBaseline | 86.2 ± 0.4 | −1.8 | 1e-4 | 5\n"
        "OurMethod | 91.7 ± 0.2 | +3.7 | 1e-4 | 5"
    )
    filler_a = "Background prose discussing general modeling assumptions and notation. " * 45
    filler_b = "Supplementary qualitative notes without relevant experimental controls. " * 45
    filler_d_head = "Additional narrative commentary describing dataset splits and preprocessing checks. " * 100
    assert len(filler_d_head) > 7900
    filler_d_tail = "Further general discussion of hardware utilization and logging intervals. " * 80
    app = (
        f"A. Background Notes\n{filler_a}\n\n"
        f"B. Qualitative Notes\n{filler_b}\n\n"
        f"C. Empty Stub\n\n"
        f"D. Additional Experiments\n{filler_d_head}\n\n{table_block}\n\n{filler_d_tail}"
    )
    # Main-body gap has NO explicit appendix letter and NO explicit table number.
    gaps = [
        {
            "claim_id": "C1",
            "detail": "Missing baseline comparison on ResNet-50 and WMT-14 with learning rate and seed std.",
            "causal_path": "Unverified empirical gain over baseline",
            "source_spans": ["Sec. 4"],
        }
    ]
    out, is_trunc = select_targeted_appendix_sections(app, gaps, max_chars=4000)
    assert is_trunc is True
    assert len(out) <= 4000
    assert "D. Additional Experiments" in out
    assert table_block in out
    assert "[... section trimmed for token budget ...]" in out
    assert "A. Background Notes" not in out


def test_monolithic_60k_headingless_appendix_retains_late_table_and_tight_bounds() -> None:
    from p_accept.blind import select_targeted_appendix_sections
    from p_accept.rubric import V41_CLOSURE_MAX_APPENDIX_CHARS

    assert V41_CLOSURE_MAX_APPENDIX_CHARS == 48000
    target_table = (
        "GSM8K Ablation Table: LoRA-r16 vs FullFT\n"
        "Variant | Score ± std | Epochs | LR\n"
        "FullFT | 78.4 ± 0.3 | 3 | 2e-5\n"
        "LoRA-r16 | 77.9 ± 0.2 | 3 | 1e-4"
    )
    head_pad = "Generic supplementary prose paragraph covering setup conventions. " * 530
    tail_pad = "Trailing boilerplate prose paragraph summarizing evaluation scripts. " * 380
    assert len(head_pad) >= 34000
    mono = f"{head_pad}\n\n{target_table}\n\n{tail_pad}"
    assert len(mono) >= 60000
    gaps = [
        {
            "claim_id": "C2",
            "detail": "Missing GSM8K ablation comparing LoRA-r16 and FullFT across epochs and learning rate.",
            "causal_path": "Unverified ablation",
            "source_spans": [],
        }
    ]

    out_48k, trunc_48k = select_targeted_appendix_sections(mono, gaps)
    assert trunc_48k is True and len(out_48k) <= 48000
    assert target_table in out_48k

    out_4k, trunc_4k = select_targeted_appendix_sections(mono, gaps, max_chars=4000)
    assert trunc_4k is True and len(out_4k) <= 4000
    assert target_table in out_4k
    assert "section trimmed for token budget" in out_4k

    for tight in (0, 50, 140, 420, 1000):
        t_out, t_trunc = select_targeted_appendix_sections(mono, gaps, max_chars=tight)
        assert t_trunc is True and len(t_out) <= tight


def test_select_targeted_appendix_48k_latency_and_late_entity_ref() -> None:
    import time
    from p_accept.blind import select_targeted_appendix_sections

    late_ref_block = "Theorem 9: Tight generalization bound <= 0.041 via McDiarmid inequality. Q.E.D."
    body_pad = "Routine algebraic commentary with unrelated symbols and notation. " * 220
    app = (
        f"A. Early Details\n{body_pad}\n\n"
        f"B. Miscellaneous\n{body_pad}\n\n"
        f"C. Extra Material\n{body_pad}\n\n{late_ref_block}\n\n" + ("Trailing note. " * 60)
    )
    assert len(app) >= 44000
    gaps = [
        {
            "claim_id": "C3",
            "detail": "Proof of Theorem 9 missing in main body.",
            "causal_path": "Unverified theorem",
            "source_spans": ["Theorem 9"],
        }
    ]
    t0 = time.perf_counter()
    out, is_trunc = select_targeted_appendix_sections(app, gaps, max_chars=3000)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 200.0, f"select_targeted_appendix_sections took {elapsed_ms:.1f}ms"
    assert is_trunc is True and len(out) <= 3000
    assert "C. Extra Material" in out
    assert late_ref_block in out


def test_carbon_audit_bug1_entity_ref_regex_abbrevs_and_dotted_ids() -> None:
    from p_accept.blind import _canonical_entity_refs

    sample = (
        "See Thm. 1, Lem. 2, Prop. 2, Cor. 1, Tab. 4, Alg. 1, Fig. 3, Eq. 5, "
        "Eq. (7), Equation (12), Table D.3, Lemma B.2, Theorem A.1, Figure E.2."
    )
    refs = _canonical_entity_refs(sample)
    expected = {
        ("theorem", "1"),
        ("lemma", "2"),
        ("proposition", "2"),
        ("corollary", "1"),
        ("table", "4"),
        ("algorithm", "1"),
        ("figure", "3"),
        ("equation", "5"),
        ("equation", "7"),
        ("equation", "12"),
        ("table", "D.3"),
        ("lemma", "B.2"),
        ("theorem", "A.1"),
        ("figure", "E.2"),
    }
    assert expected.issubset(refs)


def test_carbon_audit_bug2_early_cue_cluster_does_not_suppress_late_anchor() -> None:
    from p_accept.blind import select_targeted_appendix_sections

    early_cues = "Summary notes mentioning baseline ablation hyperparameter 81.2 ± 0.4 before results."
    filler = "General commentary describing formatting and logging conventions without targets. " * 190
    target = "Target result: DeepSeek-R1 achieves 92.3 on our evaluation split."
    assert len(filler) > 14000
    app = (
        f"A. Unrelated Notes\n{'Minor caveat unrelated to experiment. ' * 80}\n\n"
        f"D. Additional Experiments\n{early_cues}\n\n{filler}\n\n{target}\n\n{'Trailing text. ' * 60}"
    )
    gaps = [
        {
            "claim_id": "C1",
            "detail": "Missing DeepSeek-R1 baseline ablation evaluation.",
            "causal_path": "Unverified",
            "source_spans": [],
        }
    ]
    out, is_trunc = select_targeted_appendix_sections(app, gaps, max_chars=2500)
    assert is_trunc is True and len(out) <= 2500
    assert "D. Additional Experiments" in out
    assert target in out

    # Pure cue-only early paragraph (0 query/entity/spec hits) must also never nullify late anchor.
    pure_cue_hits = [
        (200, "cue", "q:base", 4),
        (240, "cue", "q:abla", 4),
        (280, "cue", "q:pm", 4),
        (320, "cue", "q:num", 4),
        (15000, "spec", "deepseek-r1", 14),
    ]
    from p_accept.blind import _best_localized_window

    win_score, anchor_pos = _best_localized_window(pure_cue_hits)
    assert win_score == 14 and anchor_pos == 15000


def test_carbon_audit_bug3_quant_cue_redos_and_spaced_equals() -> None:
    import time
    from p_accept.blind import (
        _QUANT_EVIDENCE_CUE_RE,
        _collect_body_evidence_hits,
        _extract_closure_query_signals,
    )

    adversarial = "batch" + (" " * 50000) + "X"
    t0 = time.perf_counter()
    assert _QUANT_EVIDENCE_CUE_RE.findall(adversarial) == []
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"_QUANT_EVIDENCE_CUE_RE took {elapsed_ms:.1f}ms on 50k spaces"

    spaced = "We set lr = 1e-4, batch = 64, and batch size = 64."
    hits = _QUANT_EVIDENCE_CUE_RE.findall(spaced)
    assert len(hits) == 3

    signals = _extract_closure_query_signals(
        [{"claim_id": "C1", "detail": "Missing lr hyperparameter setup.", "causal_path": "x", "source_spans": []}],
        None,
    )
    h1 = _collect_body_evidence_hits("lr=1e-4", signals)
    h2 = _collect_body_evidence_hits("lr   = 1e-4", signals)
    assert [h[2] for h in h1 if h[1] == "cue"] == [h[2] for h in h2 if h[1] == "cue"]


def test_carbon_audit_bug4_case_sensitive_app_ref_and_markdown_labels() -> None:
    from p_accept.blind import _SECTION_LABEL_RE, _extract_closure_query_signals

    prose_signals = _extract_closure_query_signals(
        [
            {
                "claim_id": "C1",
                "detail": "In this section a baseline fails; supplementary a priori note; app a user reports error.",
                "causal_path": "x",
                "source_spans": [],
            }
        ],
        None,
    )
    assert prose_signals.app_refs == frozenset()

    real_signals = _extract_closure_query_signals(
        [
            {
                "claim_id": "C1",
                "detail": "Deferred to App. C, Appendix B, and Sec. D.2.",
                "causal_path": "x",
                "source_spans": [],
            }
        ],
        None,
    )
    assert {"C", "B", "D", "D.2"}.issubset(real_signals.app_refs)

    for hdr, expected in (
        ("## Appendix A: Proofs", "A"),
        ("### B.2 Extended Ablations", "B.2"),
        ("**C.1 Hyperparameters**", "C.1"),
    ):
        m = _SECTION_LABEL_RE.match(hdr)
        assert m is not None and m.group(1) == expected


def test_carbon_audit_bug5_monolithic_snapped_head_dead_zone() -> None:
    from p_accept.blind import select_targeted_appendix_sections

    # No sentence/para break across chars ~23k..44k forces _truncate_body_head_tail backward snap.
    head_ok = "Early narrative setup block with normal sentences. " * 450  # ~22,950 chars
    no_break_a = ("xword " * 1450)  # ~8,700 chars without '.' or '\n\n'
    target = "GSM8K_DEADZONE_TABLE LoRA-r16=77.9 FullFT=78.4"
    no_break_b = ("yword " * 1800)  # ~10,800 chars without '.' or '\n\n'
    tail_ok = "Trailing boilerplate narrative block with normal sentences. " * 220
    mono = f"{head_ok}\n\n{no_break_a}{target}{no_break_b}\n\n{tail_ok}"
    assert len(mono) > 52000
    gaps = [
        {
            "claim_id": "C1",
            "detail": "Missing GSM8K_DEADZONE_TABLE ablation for LoRA-r16.",
            "causal_path": "Unverified",
            "source_spans": [],
        }
    ]
    out, is_trunc = select_targeted_appendix_sections(mono, gaps, max_chars=48000)
    assert is_trunc is True and len(out) <= 48000
    assert target in out


def test_carbon_audit_bug6_stage_c_restores_omitted_inline_appendix() -> None:
    main_body = "1 Introduction\n" + ("Main technical narrative sentence. " * 120)
    app = "References\n[1] Prior work. 2024.\n\nA. Main Proofs\nTheorem 1: UNIQUE_STAGE_C_PROOF_MARKER."
    raw = RawPaper(
        paper_id="OMIT_STAGE_C",
        title="Stage C Restoration Test",
        abstract="Short abstract.",
        raw_text=f"{main_body}\n\n{app}",
    )
    bp = blind_paper(raw, "Paper_01", max_body_chars=4400, preserve_technical_appendix=True, inline_appendix=True)
    assert bp.visibility["appendix_available"] is True
    assert bp.visibility["appendix_included"] is False
    assert "[... technical appendix omitted" in bp.blind_text
    full = bp.full_blind_text_with_appendix()
    assert "## Technical Appendix (Sanitized Proofs & Extended Results)" in full
    assert "UNIQUE_STAGE_C_PROOF_MARKER" in full
    assert "[... technical appendix omitted" not in full


def test_carbon_audit_edge_1a_tail_anchor_and_pack_section_group_exact_fit() -> None:
    from p_accept.blind import _pack_section_group, _trim_section_to_budget

    # Edge Case 1A: len(section) == limit + 1 with anchor right at tail.
    tail_tok = "TAIL_ANCHOR_KEEP_ME"
    sec = "H. Header\n" + ("a" * (1872 - len("H. Header\n") - len(tail_tok) + 1)) + tail_tok
    assert len(sec) == 1873
    out = _trim_section_to_budget(sec, 1872, anchor_pos=sec.index(tail_tok))
    assert len(out) <= 1872
    assert tail_tok in out

    # _pack_section_group exact fit: [9000, 800, 200] + 4 sep chars = 10004 <= 10010.
    chosen: dict[int, str] = {}
    secs = [
        (0, "A", "a" * 9000, None),
        (1, "B", "b" * 800, None),
        (2, "C", "c" * 200, None),
    ]
    used, omitted = _pack_section_group(secs, avail=10010, chosen=chosen, used=0, fair_share=True)
    assert omitted is False
    assert used == 10004
    assert [len(chosen[i]) for i in (0, 1, 2)] == [9000, 800, 200]


def test_isolation_blocker1_wrapped_all_caps_appendix_and_plus_in_title() -> None:
    main_body = "1 Introduction\n" + ("Main narrative text with results. " * 60)
    refs = "References\n[1] Smith et al. Deep Learning. 2024.\nURL https://arxiv.org/abs/2401.00001."
    cases = [
        (
            "A\nPERFORMANCE-MATCHED LOOPED AND NON-LOOPED MODELS\n"
            "Including Ouro-2.6B (Zhu et al., 2025) and Qwen3-8B (Yang et al., 2025).\n\n"
            "B\nADDITIONAL CONTROLS\n" + ("Control detail sentence. " * 30)
        ),
        (
            "A\nRELATED WORK\n"
            "Ross & Bagnell (2010) show per-state error bounds.\n\n"
            "B\nPROOFS OF MAIN BOUNDS\n" + ("Theorem proof derivation. " * 30)
        ),
        (
            "A\nANTECEDENTS OF THE i+1 CONSTRUCTION, AND RELATED CURRICULA\n"
            "Krashen (1982) and Vygotsky (1978) motivate curriculum design.\n\n"
            "B\nPROOFS\n" + ("Detailed lemma proof step. " * 30)
        ),
    ]
    for i, app in enumerate(cases):
        raw = RawPaper(
            paper_id=f"ISO_B1_{i}",
            title="Synthetic Appendix Entry Test",
            abstract="Short abstract.",
            raw_text=f"{main_body}\n\n{refs}\n{app}",
        )
        bp = blind_paper(raw, "Paper_01", max_body_chars=12000, preserve_technical_appendix=True, inline_appendix=False)
        assert bp.audit_passed is True
        assert bp.visibility["appendix_available"] is True
        assert "PROOFS" in bp.appendix_text or "ADDITIONAL CONTROLS" in bp.appendix_text

    # Bibliography line containing year MUST still NOT trigger appendix entry.
    bib_only = RawPaper(
        paper_id="ISO_B1_BIB",
        title="Bib Only Paper",
        abstract="Short abstract.",
        raw_text=f"{main_body}\n\n{refs}\nA\nSURVEY OF DEEP LEARNING. 2024.\n",
    )
    bp_bib = blind_paper(bib_only, "Paper_01", max_body_chars=12000, preserve_technical_appendix=True, inline_appendix=False)
    assert bp_bib.visibility["appendix_available"] is False


def test_isolation_blocker2_water_filling_prevents_top_section_starvation() -> None:
    from p_accept.blind import _pack_section_group, _water_fill_caps

    # Exact water-filling: 4 tiny headers + 10 short sections + 1 huge #1 section must donate all slack.
    lengths = [18000] + [40] * 4 + [500] * 10
    caps = _water_fill_caps(lengths, 15000, first_sep=0)
    assert len(caps) == len(lengths)
    for i in range(1, len(lengths)):
        assert caps[i] == lengths[i]
    # Huge #1 section receives all remaining budget (15000 - 28 seps - 5160 short = 9812).
    assert caps[0] == 15000 - 2 * (len(lengths) - 1) - sum(lengths[1:])

    # Through _pack_section_group, #1 section preserves late table instead of chopping to 15000//15=1000.
    late_tbl = "Table 14: Exact comparison target retained under water-filling."
    big = "I\nRL TRAINING COMPARISON\n" + ("Training note. " * 400) + f"\n\n{late_tbl}\n\n" + ("Tail note. " * 700)
    secs = [(0, "I", big, big.index(late_tbl))]
    for j in range(1, 5):
        secs.append((j, f"H{j}", f"H{j} " + ("x" * 35), None))
    for j in range(5, 15):
        secs.append((j, f"S{j}", f"S{j}\n" + ("s" * 495), None))
    chosen: dict[int, str] = {}
    used, omitted = _pack_section_group(secs, avail=15000, chosen=chosen, used=0, fair_share=True)
    assert omitted is False and used <= 15000
    assert late_tbl in chosen[0]
    assert "RL TRAINING COMPARISON" in chosen[0]  # MAJOR #3 wrapped 2-line header preserved!

    # Tight budget never assigns < 300 to trimmed sections.
    tight_caps = _water_fill_caps([600] * 10, 420, first_sep=0)
    assert tight_caps == [420]


def test_isolation_major3_wrapped_two_line_header_preserved() -> None:
    from p_accept.blind import _extract_section_header, _trim_section_to_budget

    sec = (
        "I\nRL TRAINING COMPARISON BETWEEN OURS AND AGENT0\n"
        + ("Filler prose before target table. " * 200)
        + "\n\nTABLE_LATE_TOKEN 91.4 ± 0.2\n\n"
        + ("Trailing prose after target table. " * 100)
    )
    hdr = _extract_section_header(sec, 1200)
    assert hdr == "I\nRL TRAINING COMPARISON BETWEEN OURS AND AGENT0"
    trimmed = _trim_section_to_budget(sec, 1200, anchor_pos=sec.index("TABLE_LATE_TOKEN"))
    assert len(trimmed) <= 1200
    assert "I\nRL TRAINING COMPARISON BETWEEN OURS AND AGENT0" in trimmed
    assert "TABLE_LATE_TOKEN" in trimmed


def test_isolation_minor4_plural_and_range_references() -> None:
    from p_accept.blind import _extract_closure_query_signals

    gaps = [
        {
            "claim_id": "C1",
            "detail": (
                "Deferred to Appendices A, B.1, B.2, and C; also Apps. D.6.1 and F; "
                "App. B.4–B.5; Appendices G–I. See Tables 14–16, Tables 22 and 25, "
                "Figs. 3–4, Theorems 1, 2, Lemmas B.1 and B.2, Equations (7) and (8)."
            ),
            "causal_path": "Unverified",
            "source_spans": [],
        }
    ]
    sig = _extract_closure_query_signals(gaps, None)
    assert {"A", "B", "B.1", "B.2", "B.4", "B.5", "C", "D", "D.6.1", "F", "G", "H", "I"}.issubset(sig.app_refs)
    assert {
        ("table", "14"), ("table", "15"), ("table", "16"), ("table", "22"), ("table", "25"),
        ("figure", "3"), ("figure", "4"),
        ("theorem", "1"), ("theorem", "2"),
        ("lemma", "B.1"), ("lemma", "B.2"),
        ("equation", "7"), ("equation", "8"),
    }.issubset(sig.entity_refs)

    # Strict case-sensitivity still blocks lowercase prose hijacks.
    prose_sig = _extract_closure_query_signals(
        [{"claim_id": "C1", "detail": "In these sections a baseline fails; appendices a priori.", "causal_path": "x", "source_spans": []}],
        None,
    )
    assert prose_sig.app_refs == frozenset()


def test_carbon_final_polish_roman_blank_hdr_ranges_and_smallcaps_bib() -> None:
    from p_accept.blind import (
        _expand_dotted_or_alpha_range,
        _extract_section_header,
        _is_mostly_upper_header,
    )

    assert _extract_section_header("II\nEXTENDED ABLATIONS\nbody line", 1200) == "II\nEXTENDED ABLATIONS"
    assert _extract_section_header("Appendix A\n\nPROOFS OF BOUNDS\nbody line", 1200) == "Appendix A\n\nPROOFS OF BOUNDS"
    assert _expand_dotted_or_alpha_range("B.1", "4") == ["B.1", "B.2", "B.3", "B.4"]
    assert _expand_dotted_or_alpha_range("b.1", "B.3") == ["b.1", "b.2", "b.3"]
    assert _expand_dotted_or_alpha_range("A1", "A4") == ["A1", "A2", "A3", "A4"]
    assert _is_mostly_upper_header("A\nRELATED WORK") is True
    assert _is_mostly_upper_header("A. VASWANI, N. SHAZEER,") is False
    assert _is_mostly_upper_header("A. VASWANI, N. SHAZEER, ATTENTION") is False


def test_render_blind_page_montages_wrapped_appendix_a_vs_heading(tmp_path: Path) -> None:
    def _make_pdf(path: Path, page1_head: str) -> None:
        doc = pymupdf.open()
        doc.new_page(width=612, height=792).insert_text((72, 90), "Sparse Routing for Mixtures", fontsize=16)
        p1 = doc.new_page(width=612, height=792)
        p1.insert_text((72, 90), page1_head, fontsize=10)
        p1.draw_rect(pymupdf.Rect(150, 350, 450, 550), fill=(0.1, 0.1, 0.1))
        doc.new_page(width=612, height=792).draw_rect(pymupdf.Rect(150, 250, 450, 550), fill=(0.1, 0.1, 0.1))
        doc.save(path)
        doc.close()

    wrapped_pdf = tmp_path / "wrapped_app.pdf"
    _make_pdf(wrapped_pdf, "Proofs of all lemmas are deferred to\nAppendix\nA")
    montages = render_blind_page_montages(wrapped_pdf, tmp_path / "m_wrapped", max_montages=1)
    assert len(montages) == 1
    w, h = Image.open(montages[0]).size
    assert w > h

    heading_pdf = tmp_path / "heading_app.pdf"
    _make_pdf(heading_pdf, "Appendix\nA Proofs")
    assert render_blind_page_montages(heading_pdf, tmp_path / "m_heading", max_montages=1) == []


@pytest.mark.parametrize("checklist_heading", ["NeurIPS Paper Checklist", "Paper Checklist"])
def test_paper_checklist_dropped_from_technical_appendix(checklist_heading: str) -> None:
    intro = "We study sparse neural routing and evaluate latency across hardware accelerators. " * 25
    raw_text = (
        "Sparse Routing Study\n\n"
        "Abstract\nWe propose a sparse routing architecture.\n\n"
        f"1 Introduction\n{intro}\n\n"
        "References\n[1] A. Author. Prior Work. 2024.\n\n"
        "Appendix A: Proofs\nLemma 1 proof details show bounded variance.\n\n"
        f"{checklist_heading}\n"
        "1. Claims\nQuestion: Do the main claims match the results?\nAnswer: [Yes]\n"
    )

    _main_body, tech_app, meta = split_body_and_technical_appendix(raw_text)
    assert meta["appendix_available"] is True
    assert "Lemma 1 proof details" in tech_app
    assert checklist_heading not in tech_app
    assert "Do the main claims match" not in tech_app

    bp = blind_paper(
        RawPaper("SYN-CHK", "Sparse Routing Study", raw_text),
        "Paper_01",
        max_body_chars=70000,
        preserve_technical_appendix=True,
        strict=True,
    )
    assert bp.audit_passed
    assert "Lemma 1 proof details" in bp.blind_text
    assert checklist_heading not in bp.blind_text
    assert "Do the main claims match" not in bp.blind_text


def test_count_main_body_pages_handles_empty_and_pure_image_pages() -> None:
    body = "We evaluate the routing kernel with measured throughput and latency bounds. " * 20
    refs = "References\n[1] A. Author. Prior Work. 2024."

    assert count_main_body_pages_from_pages([]) == 0
    assert count_main_body_pages_from_pages(["", "   \n", ""]) == 0
    assert count_main_body_pages_from_pages([body, "", body, refs]) == 3
    assert count_main_body_pages_from_pages([body, body, refs, "", ""]) == 2


def test_blind_pdf_file_rejects_scanned_or_textless_pdfs(tmp_path: Path) -> None:
    blank_pdf = tmp_path / "blank.pdf"
    doc = pymupdf.open()
    doc.new_page(width=612, height=792).draw_rect(pymupdf.Rect(50, 50, 550, 750), fill=(0.2, 0.2, 0.2))
    doc.save(blank_pdf)
    doc.close()
    with pytest.raises(ValueError, match="insufficient extractable text"):
        blind_pdf_file(blank_pdf)

    sparse_pdf = tmp_path / "sparse_scan.pdf"
    doc2 = pymupdf.open()
    doc2.new_page(width=612, height=792).insert_text((72, 120), "Page one header", fontsize=12)
    doc2.new_page(width=612, height=792).insert_text((72, 120), "Scan artifact", fontsize=12)
    doc2.save(sparse_pdf)
    doc2.close()
    with pytest.raises(ValueError, match="insufficient extractable text"):
        blind_pdf_file(sparse_pdf)


def test_extract_and_blind_pdf_preserve_25_page_appendix_and_skip_blank_joins(tmp_path: Path) -> None:
    # 1. 25-page PDF: pp. 1-10 body, pp. 11-21 References, pp. 22-25 Technical Appendix
    pdf_25 = tmp_path / "long_appendix.pdf"
    doc = pymupdf.open()
    body_para = "We evaluate our distributed compiler pass with careful ablations across benchmarks. " * 12
    for pno in range(1, 26):
        page = doc.new_page(width=612, height=792)
        if pno == 1:
            page.insert_text((72, 90), "Distributed Compiler Optimizations", fontsize=16)
            page.insert_textbox(pymupdf.Rect(72, 140, 540, 700), f"Abstract\nSummary.\n\n1 Introduction\n{body_para}", fontsize=10)
        elif pno <= 10:
            page.insert_textbox(pymupdf.Rect(72, 90, 540, 700), f"{pno} Section {pno}\n{body_para}", fontsize=10)
        elif pno == 11:
            page.insert_textbox(pymupdf.Rect(72, 90, 540, 700), f"References\n[1] Author {pno}. Reference entry text. 2024.", fontsize=10)
        elif pno <= 21:
            page.insert_textbox(pymupdf.Rect(72, 90, 540, 700), f"[{pno}] Author {pno}. Reference entry text. 2024.", fontsize=10)
        elif pno == 22:
            page.insert_textbox(pymupdf.Rect(72, 90, 540, 700), f"Appendix A: Extended Proofs\nProof details on page {pno}.", fontsize=10)
        else:
            page.insert_textbox(pymupdf.Rect(72, 90, 540, 700), f"Extended lemma marker PAGE_{pno}_PROOF.", fontsize=10)
    doc.save(pdf_25)
    doc.close()

    raw = blind_pdf_file(pdf_25, paper_id="LONG25")
    assert raw.metadata["main_body_pages"] == 10
    assert "PAGE_25_PROOF" in raw.raw_text

    extracted, _, _ = extract_pdf_text_geometry_clean(pdf_25)
    assert "PAGE_25_PROOF" in extracted

    _main_body, tech_app, meta = split_body_and_technical_appendix(raw.raw_text)
    assert meta["appendix_available"] is True
    assert "PAGE_25_PROOF" in tech_app

    # 2. Pure-image interior page preserves physical page count without blank-line pollution in raw_text
    pdf_img = tmp_path / "interior_img.pdf"
    doc_img = pymupdf.open()
    doc_img.new_page(width=612, height=792).insert_textbox(pymupdf.Rect(72, 90, 540, 700), f"1 Intro\n{body_para}", fontsize=10)
    doc_img.new_page(width=612, height=792).draw_rect(pymupdf.Rect(100, 100, 500, 600), fill=(0.1, 0.1, 0.1))
    doc_img.new_page(width=612, height=792).insert_textbox(pymupdf.Rect(72, 90, 540, 700), f"2 Eval\n{body_para}", fontsize=10)
    doc_img.new_page(width=612, height=792).insert_textbox(pymupdf.Rect(72, 90, 540, 700), "References\n[1] Ref. 2024.", fontsize=10)
    doc_img.save(pdf_img)
    doc_img.close()

    raw_img = blind_pdf_file(pdf_img, paper_id="IMG4")
    assert raw_img.metadata["main_body_pages"] == 3
    assert "\n\n\n" not in raw_img.raw_text
