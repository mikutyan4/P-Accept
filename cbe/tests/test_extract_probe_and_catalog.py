"""Tests for Extract, S0 flight-check, Gate A/B, BPS MDL, Y_new, M2M, and offline catalog."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from cbe.contracts import ContractError
from cbe.enums import GateB
from cbe.manuscript.catalog import (
    REQUIRED_AUDIT_RECEIPTS,
    ProofAuditReceiptSpec,
    build_figure_manifest,
    build_verified_bib_catalog,
    emit_proof_audit_receipt,
    verify_four_freeze_receipts,
    verify_offline_citations,
)
from cbe.primitives.extract import (
    ExtractQuery,
    Level1Problem,
    ReasoningHop,
    build_tier_a1_contrast_pairs,
    filter_level1_problems,
    resolve_preset_without_future_leak,
    validate_reasoning_chain,
)
from cbe.primitives.probe_engine import (
    GateAReport,
    M2MOperatorSpec,
    MdlModelSpec,
    ObservationOutcome,
    S0FlightCheckInput,
    YNewEvaluation,
    classify_gate_b,
    compare_mdl_models,
    evaluate_s0_flight_check,
    evaluate_y_new_interval,
    render_diagnostic_note_markdown,
    score_bps_mdl,
    validate_m2m_operator,
)
from cbe.state.memory import EpistemicMemory


def test_extract_preset_l1_distinct_regular_peers_and_cutoff_guard() -> None:
    pairs = build_tier_a1_contrast_pairs(
        ExtractQuery("language model reasoning calibration", "ICLR", cutoff_year=2025, top_k_per_tier=3)
    )
    assert pairs and pairs[0].shared_year <= 2025
    regular_titles = [pair.regular_peer.get("title") for pair in pairs]
    assert len(set(regular_titles)) == len(regular_titles)
    with pytest.raises(ContractError, match="Temporal leakage"):
        resolve_preset_without_future_leak("ICLR", cutoff_year=1999)


def test_extract_noise_filter_and_two_hop_cap(tmp_path: Path) -> None:
    memory = EpistemicMemory(tmp_path)
    problems = [
        Level1Problem("Q1", "diff", "CUDA version conflict broke import", "run cleanly", "linux", (), "env", "D1"),
        Level1Problem("Q2", "diff", "Drop of 4pp under shift", "stable", "natural", (), "ln_assumption", "D1"),
    ]
    admitted, dropped = filter_level1_problems(problems, memory)
    assert dropped == 1 and [p.problem_id for p in admitted] == ["Q2"]
    with pytest.raises(ContractError, match="hard cap"):
        validate_reasoning_chain([ReasoningHop(i, ("Q2",), "h", f"pred {i}") for i in range(1, 4)])


def test_s0_allows_dotenv_blocks_eval_yaml_and_gate_b_guards() -> None:
    ok, reason = evaluate_s0_flight_check(S0FlightCheckInput((".env", "paths.yaml"), 74.2, 74.5, 0.5, 10.0, 25.0, ("data_dir",)))
    assert ok and reason == "flight_ok"
    bad_file, bad_reason = evaluate_s0_flight_check(S0FlightCheckInput(("configs/eval.yaml",), 74.2, 74.2, 0.5, 10.0, 25.0))
    assert not bad_file and "non_env_code_diff" in bad_reason
    bad_key, key_reason = evaluate_s0_flight_check(S0FlightCheckInput((".env",), 74.2, 74.2, 0.5, 10.0, 25.0, ("learning_rate",)))
    assert not bad_key and "scientific_config_key_diff" in key_reason

    inv_state, _ = classify_gate_b(GateAReport({"exit_zero": False}, {"n": True}), ObservationOutcome(frozenset({"H2"}), 3.0, 2.5))
    assert inv_state is GateB.INVALID
    amb_sub, amb_flag = classify_gate_b(GateAReport({"exit_zero": True}, {"n": True}), ObservationOutcome(frozenset({"H1", "H2"}), 1.2, 2.5))
    assert amb_sub is GateB.AMBIGUOUS and amb_flag is False
    sub_state, sub_flag = classify_gate_b(GateAReport({"exit_zero": True}, {"n": True}), ObservationOutcome(frozenset({"H2"}), 1.2, 2.5, confounders_excluded=True))
    assert sub_state is GateB.PERSISTENT and sub_flag is True
    with pytest.raises(ContractError, match="Contradictory"):
        classify_gate_b(GateAReport({"exit_zero": True}, {"n": True}), ObservationOutcome(frozenset({"H1"}), 1.2, 2.5, clean_disconfirmation=True))


def test_bps_mdl_rejects_m1_beating_m2_and_y_new_missing_track_a_forces_track_b() -> None:
    m0 = score_bps_mdl(MdlModelSpec("M0", "y = b0", 2, 1420.0, 4000, 1000))
    m1 = score_bps_mdl(MdlModelSpec("M1", "y = b0 + b1 * x", 2, 950.0, 4000, 1000))
    m2_worse = score_bps_mdl(MdlModelSpec("M2", "y = b0 + b1 * x * z", 3, 1090.0, 4000, 1000))
    assert abs(m0.data_codelength_bits - (1420.0 / math.log(2.0))) < 1e-3
    assert compare_mdl_models([m0, m1, m2_worse], min_required_gain_bps=0.05)["passed"] is False

    m2_best = score_bps_mdl(MdlModelSpec("M2", "y = b0 + b1 * x * z", 3, 800.0, 4000, 1000))
    assert compare_mdl_models([m0, m1, m2_best], min_required_gain_bps=0.05)["passed"] is True

    missing_reg = evaluate_y_new_interval(YNewEvaluation(-4.1, -2.3, (-4.5, -2.0), (-1.0, 1.0), delta_new=1.0, gate15_h2_region=None))
    assert missing_reg["passed"] is True and missing_reg["track_a_subset_ok"] is False
    with pytest.raises(ContractError, match="Invalid interval"):
        evaluate_y_new_interval(YNewEvaluation(-4.1, -2.3, (-1.0, -5.0), (-1.0, 1.0), delta_new=1.0))


def test_m2m_catalog_citations_figures_and_diagnostic_note_strip(tmp_path: Path) -> None:
    assert validate_m2m_operator(M2MOperatorSpec(1, 1, "single_intervention", True, "permute gate")) == []
    assert "operator_exceeds_bijective_cap_without_waiver" in validate_m2m_operator(
        M2MOperatorSpec(2, 1, "multi_component", True, "permute gate", mdl_beats_simpler_models=True, pi_multi_component_waiver=False)
    )
    with pytest.raises(ContractError, match="operator/M2M"):
        render_diagnostic_note_markdown("CL-1", GateB.RESOLVED, "Proposed operator: epsilon gate", ())
    with pytest.raises(ContractError, match="operator/M2M"):
        render_diagnostic_note_markdown("CL-1", GateB.RESOLVED, "Propose operator T_hack new module", ())

    catalog = build_verified_bib_catalog([{"id": "smith2025", "title": "Real Paper", "venue": "ICLR", "year": 2025}])
    with pytest.raises(ContractError, match="Conflicting duplicate"):
        build_verified_bib_catalog([{"id": "smith2025", "title": "Real Paper", "year": 2025}], [{"id": "smith2025", "title": "Fake", "year": 2025}])
    bracket_miss = verify_offline_citations(r"See \citep[Ch. 2]{missing2029} and \citet[p. 5][see]{smith2025}.", catalog)
    assert bracket_miss["verdict"] == "FAIL" and bracket_miss["missing_keys"] == ["missing2029"]

    fig_a = tmp_path / "a" / "fig.png"
    fig_b = tmp_path / "b" / "fig.png"
    fig_a.parent.mkdir()
    fig_b.parent.mkdir()
    fig_a.write_bytes(b"aaa")
    fig_b.write_bytes(b"bbb")
    manifest = build_figure_manifest([fig_a, fig_b], base_dir=tmp_path)
    assert set(manifest.keys()) == {"a/fig.png", "b/fig.png"}

    pdf_sha = "2" * 64
    contract_sha = "3" * 64
    for name in REQUIRED_AUDIT_RECEIPTS:
        if name == "PROOF_AUDIT.json":
            emit_proof_audit_receipt(ProofAuditReceiptSpec(tmp_path, "NOT_APPLICABLE", pdf_sha, contract_sha, "empirical only"))
        else:
            (tmp_path / name).write_text(json.dumps({"verdict": "PASS", "manuscript_pdf_sha256": pdf_sha, "research_contract_sha256": contract_sha}), encoding="utf-8")
    assert len(verify_four_freeze_receipts(tmp_path, pdf_sha, research_contract_sha256=contract_sha)) == 4
    with pytest.raises(ContractError, match="research_contract_sha256"):
        verify_four_freeze_receipts(tmp_path, pdf_sha, research_contract_sha256="4" * 64)
