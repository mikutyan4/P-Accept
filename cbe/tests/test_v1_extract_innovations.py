"""Tests for Wave 1A zero-LLM contrastive extraction innovations."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from cbe.contracts import IsolationViolationError
from cbe.enums import FsmState
from cbe.primitives.extract import (
    CROSS_SUBFIELD_SCHEMA,
    CROSS_SUBFIELD_VAULT_REL,
    ExtractInnovationConfig,
    ExtractQuery,
    compute_dirichlet_log_odds,
    pair_topical_twins,
    promote_ecl_confounders_to_q1,
    run_innovative_extract,
    select_diverse_extract_candidates,
    unseal_cross_subfield_operator_vault,
    write_cross_subfield_operator_vault,
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n"
    path.write_text(text, encoding="utf-8")


def _make_ecl_row(record_id: str, h0_class: str, high_tier: list[str], ratio: float | None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "record_id": record_id,
        "kind": "protocol_confounder",
        "h0_class": h0_class,
        "normalized_signature": f"sig-{record_id}",
        "source_papers": high_tier,
        "high_tier_papers": high_tier,
        "artifact_sha256": "a" * 64,
    }
    if ratio is not None:
        row["absorption_ratio"] = ratio
    return row


def test_topical_twin_pairing_band_and_clone_rejection() -> None:
    featured = [
        {"id": "f1", "title": "Sparse Routing Vision Transformers", "abstract": "token pruning adaptive compute image", "venue": "ICLR", "year": 2025},
        {"id": "f2", "title": "Quantum Lattice Boson Hamiltonian", "abstract": "condensed matter superconducting phase", "venue": "ICLR", "year": 2025},
    ]
    regular = [
        {"id": "r_clone", "title": "Sparse Routing Vision Transformers", "abstract": "token pruning adaptive compute image", "venue": "ICLR", "year": 2025},
        {"id": "r_twin", "title": "Efficient Sparse Routing Vision", "abstract": "token pruning dynamic budget routing", "venue": "ICLR", "year": 2025},
        {"id": "r_far", "title": "Traffic Flow Forecasting Urban Roads", "abstract": "satellite sensor highway congestion", "venue": "ICLR", "year": 2025},
    ]
    cfg = ExtractInnovationConfig(min_twin_cosine=0.35, max_twin_cosine=0.92)
    twins = pair_topical_twins(featured, regular, cfg)
    assert len(twins) == 1
    assert twins[0].featured_paper["id"] == "f1"
    assert twins[0].regular_peer["id"] == "r_twin"
    assert 0.35 <= twins[0].cosine_similarity <= 0.92
    assert twins[0].shared_venue == "ICLR" and twins[0].shared_year == 2025


def test_dirichlet_log_odds_separates_featured_and_trap_bigrams() -> None:
    featured = [
        "causal invariance intervention removes spurious correlation under domain shift",
        "causal invariance intervention improves worst group calibration",
        "causal invariance intervention stabilizes gradient dynamics",
        "causal invariance intervention reduces shortcut reliance",
    ]
    regular = [
        "prompt engineering wrapper adds heuristic reranking pipeline",
        "prompt engineering wrapper tweaks temperature sampling heuristic",
        "prompt engineering wrapper scales ensemble voting baseline",
        "prompt engineering wrapper tunes formatting template",
    ]
    pos_terms, neg_traps = compute_dirichlet_log_odds(featured, regular, ExtractInnovationConfig(top_terms=5))
    pos_names = [term for term, _ in pos_terms]
    neg_names = [term for term, _ in neg_traps]
    assert "causal invariance" in pos_names
    assert "prompt engineering" in neg_names
    assert all(score > 0.0 for _, score in pos_terms)
    assert all(score < 0.0 for _, score in neg_traps)


def test_ecl_confounder_inversion_thresholds_and_legacy_support(tmp_path: Path) -> None:
    rows = [
        _make_ecl_row("c1", "pad_bug", ["P1"], 0.60),
        _make_ecl_row("c2", "pad_bug", ["P2"], 0.55),
        _make_ecl_row("c3", "pad_bug", ["P3"], 0.72),
        _make_ecl_row("l1", "low_ratio", ["P4"], 0.20),
        _make_ecl_row("l2", "low_ratio", ["P5"], 0.30),
        _make_ecl_row("l3", "low_ratio", ["P6"], 0.85),
        _make_ecl_row("s1", "too_few", ["P7"], 0.90),
        _make_ecl_row("s2", "too_few", ["P8"], 0.95),
        _make_ecl_row("g1", "legacy_ok", ["H1", "H2", "H3"], None),
    ]
    _write_jsonl(tmp_path / "ecl_confounders.jsonl", rows)
    promoted = promote_ecl_confounders_to_q1(tmp_path)
    by_class = {entry["h0_class"]: entry for entry in promoted}
    assert set(by_class) == {"legacy_ok", "pad_bug"}
    assert by_class["pad_bug"]["origin"] == "ecl_confounder_inversion"
    assert by_class["pad_bug"]["consequential_diagnostic"] is True
    assert by_class["pad_bug"]["evidence_status"] == "planned"
    assert by_class["pad_bug"]["median_absorption_ratio"] == 0.6


def test_erl_cosine_veto_and_mmr_diversity_over_paraphrases() -> None:
    erl = [{"assumption_sig": "layer norm instability under distribution shift", "regime_sig": "imagenet c", "gate_b_state": "DISCONFIRMED"}]
    paraphrases = [
        {"candidate_id": f"dup-{i}", "assumption": "layer norm instability under distribution shift", "regime": "imagenet c extra", "relevance_score": 0.95}
        for i in range(2)
    ]
    mmr_pool = [
        {"candidate_id": f"p-{i}", "assumption": f"adaptive attention temperature scaling rule {i}", "regime": "nlp", "relevance_score": 0.90 - 0.01 * i}
        for i in range(5)
    ]
    orthogonal = [
        {"candidate_id": "orth-1", "assumption": "spectral Hessian curvature collapse", "regime": "vision", "relevance_score": 0.82},
        {"candidate_id": "orth-2", "assumption": "gradient noise variance anisotropy", "regime": "robotics", "relevance_score": 0.80},
    ]
    cfg = ExtractInnovationConfig(erl_veto_cosine=0.80, mmr_lambda=0.7, max_candidates=3)
    selected = select_diverse_extract_candidates([*paraphrases, *mmr_pool, *orthogonal], erl, cfg)
    ids = [row["candidate_id"] for row in selected]
    assert not any(cid.startswith("dup-") for cid in ids)
    assert len(ids) == 3
    assert "orth-1" in ids and "orth-2" in ids


def test_cross_subfield_vault_isolation_across_fsm_states(tmp_path: Path) -> None:
    query = ExtractQuery("language model reasoning calibration", "ICLR", cutoff_year=2025, top_k_per_tier=5)
    count = write_cross_subfield_operator_vault(query, tmp_path)
    vault_file = tmp_path / CROSS_SUBFIELD_VAULT_REL
    assert vault_file.is_file() and count > 0
    payload = json.loads(vault_file.read_text(encoding="utf-8"))
    assert payload["schema_version"] == CROSS_SUBFIELD_SCHEMA
    assert all(row["year"] <= 2025 and row["venue"] != "ICLR" for row in payload["operators"])
    assert all(row["cos_topic"] < 0.25 and row["cos_mechanism"] > 0.45 for row in payload["operators"])
    blocked_states = [
        FsmState.S0_INIT, FsmState.S1_EXTRACT, FsmState.S2_PORTFOLIO_SELECT,
        FsmState.S3_GATE_1_5_PREP, FsmState.S4_GATE_1_5_EVAL, FsmState.S5_SYNTHESIZE,
        FsmState.S6_S0_FLIGHT_CHECK, FsmState.S7_OBSERVE, FsmState.S8_COMPRESS, FsmState.S9_VERIFY_Y_NEW,
    ]
    for state in blocked_states:
        with pytest.raises(IsolationViolationError, match="S9_5_M2M_PREP"):
            unseal_cross_subfield_operator_vault(tmp_path, state)
    unsealed = unseal_cross_subfield_operator_vault(tmp_path, FsmState.S9_5_M2M_PREP)
    assert len(unsealed) == count


def test_run_innovative_extract_real_iclr_latency_and_no_vault_leak(tmp_path: Path) -> None:
    query = ExtractQuery("language model reasoning calibration", "ICLR", cutoff_year=2025)
    t0 = time.perf_counter()
    res = run_innovative_extract(query, tmp_path)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 500.0, f"run_innovative_extract took {elapsed_ms:.1f}ms (> 500ms budget)"
    assert len(res.twins) >= 1
    assert res.positive_zeta_terms and res.negative_zeta_traps
    assert res.selected_candidates and res.vault_operator_count > 0
    unsealed = unseal_cross_subfield_operator_vault(tmp_path, FsmState.S9_5_M2M_PREP)
    vault_titles = {row["title"] for row in unsealed}
    for candidate in res.selected_candidates:
        assert candidate.get("origin") != "cross_subfield_operator"
        assert candidate.get("title") not in vault_titles
