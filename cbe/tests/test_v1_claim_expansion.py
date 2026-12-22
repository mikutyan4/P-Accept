"""Tests for CBE v1 adaptive claim expansion, ratchet, Regime A cache, and OT2 routing."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from cbe.contracts import ContractError
from cbe.runtime.claim_expansion import (
    REGIME_A_CACHE_REL_PATH,
    REGIME_A_CACHE_SCHEMA,
    ClaimTestInput,
    ExpansionProposal,
    Ot2OutcomeInput,
    RegimeACache,
    VerifiedClaimReceipt,
    build_verified_envelope,
    evaluate_holm_claims,
    load_verified_envelope,
    ratchet_claim_envelope,
    round_alpha_budget,
    route_ot2_negative_outcome,
    save_verified_envelope,
)
from cbe.runtime.journal import OperationJournal
from cbe.runtime.stages import materialize_memory_intents
from cbe.state.memory import EpistemicMemory

_SHA_M1 = "a" * 64
_SHA_M2 = "b" * 64
_SHA_C1 = "1" * 64
_SHA_C2 = "2" * 64
_SHA_ART = "9" * 64


def _exact_sign_matrix(n_units: int) -> np.ndarray:
    n_total = 1 << n_units
    bits = (np.arange(n_total, dtype=np.uint32)[:, None] >> np.arange(n_units, dtype=np.uint32)) & 1
    return np.where(bits == 1, 1.0, -1.0)


def _paired_sign_flip_p(diffs: np.ndarray, direction: str, signs: np.ndarray) -> float:
    perm_means = (signs @ diffs) / float(diffs.size)
    obs = float(np.mean(diffs))
    if direction == "positive":
        return float(np.mean(perm_means >= obs - 1e-15))
    return float(np.mean(perm_means <= obs + 1e-15))


def _sample_null_round(rng: np.random.Generator, round_r: int, signs: np.ndarray) -> list[ClaimTestInput]:
    n_claims = int(rng.integers(1, 4))
    claims: list[ClaimTestInput] = []
    for idx in range(n_claims):
        diffs = rng.standard_normal(signs.shape[1])
        direction = "positive" if int(rng.integers(0, 2)) == 1 else "negative"
        p_val = _paired_sign_flip_p(diffs, direction, signs)
        claims.append(ClaimTestInput(f"r{round_r}_c{idx}", direction, float(np.mean(diffs)), p_val))
    return claims


def _make_receipt(claim_id: str, effect: float, round_r: int, sha: str = _SHA_C1) -> VerifiedClaimReceipt:
    return VerifiedClaimReceipt(claim_id, effect, 0.005, sha, round_r)


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_round_alpha_budget_exact_sums() -> None:
    assert round_alpha_budget(0.05, 0, max_forks=0) == pytest.approx(0.05)
    assert math.fsum(round_alpha_budget(0.05, r, max_forks=1) for r in range(2)) == 0.05
    assert [round_alpha_budget(0.05, r, max_forks=2) for r in range(3)] == [0.025, 0.0125, 0.0125]
    assert sum(round_alpha_budget(0.05, r, max_forks=2) for r in range(3)) == 0.05
    assert sum(round_alpha_budget(0.04, r, max_forks=3) for r in range(4)) == 0.04


def test_round_alpha_budget_rejects_invalid_inputs() -> None:
    with pytest.raises(ContractError):
        round_alpha_budget(0.05, 3, max_forks=2)
    with pytest.raises(ContractError):
        round_alpha_budget(0.5, 0, max_forks=2)
    with pytest.raises(ContractError):
        round_alpha_budget(0.0, 0, max_forks=2)
    with pytest.raises(ContractError):
        round_alpha_budget(0.05, -1, max_forks=2)
    with pytest.raises(ContractError):
        round_alpha_budget(0.05, 0, max_forks=-1)


def test_monte_carlo_null_fwer_across_adaptive_forks() -> None:
    rng = np.random.default_rng(42)
    signs = _exact_sign_matrix(10)
    alpha_total = 0.05
    max_forks = 2
    false_accept_seeds = 0
    for _ in range(60):
        any_false = False
        for round_r in range(max_forks + 1):
            claims = _sample_null_round(rng, round_r, signs)
            res = evaluate_holm_claims(claims, round_r, alpha_total=alpha_total, max_forks=max_forks)
            any_false = any_false or bool(res.accepted_claim_ids)
        false_accept_seeds += int(any_false)
    assert false_accept_seeds / 60.0 <= alpha_total + 0.03


def test_sign_reversal_rejected_despite_tiny_pvalue() -> None:
    pos_rev = ClaimTestInput("c_pos", "positive", -5.0, 1e-12)
    neg_rev = ClaimTestInput("c_neg", "negative", 3.0, 1e-12)
    margin_fail = ClaimTestInput("c_margin", "positive", 0.1, 1e-12, null_margin=0.2)
    res = evaluate_holm_claims([pos_rev, neg_rev, margin_fail], round_r=0, alpha_total=0.05, max_forks=2)
    assert res.accepted_claim_ids == ()
    assert len(res.rejected_claim_ids) == 3
    assert all(not v.direction_matched and v.reason == "SIGN_REVERSAL_REJECTED" for v in res.verdicts)


def test_holm_step_down_thresholds_and_halt() -> None:
    # round_r=0, alpha_total=0.06, max_forks=2 => alpha_r=0.03; thresholds: 0.01, 0.015, 0.03
    claims = [
        ClaimTestInput("c_late", "positive", 1.0, 0.020),
        ClaimTestInput("c_mid", "positive", 1.0, 0.016),
        ClaimTestInput("c_first", "positive", 1.0, 0.009),
    ]
    res = evaluate_holm_claims(claims, round_r=0, alpha_total=0.06, max_forks=2)
    assert res.alpha_r == pytest.approx(0.03)
    assert res.accepted_claim_ids == ("c_first",)
    assert res.rejected_claim_ids == ("c_mid", "c_late")
    assert [v.threshold_alpha for v in res.verdicts] == pytest.approx([0.01, 0.015, 0.03])
    assert [v.reason for v in res.verdicts] == ["ACCEPTED", "P_VALUE_ABOVE_THRESHOLD", "HOLM_STEP_DOWN_HALTED"]


def test_holm_step_down_accepts_all_and_empty_and_validates() -> None:
    empty = evaluate_holm_claims([], round_r=1, alpha_total=0.04, max_forks=2)
    assert empty.alpha_r == pytest.approx(0.01)
    assert empty.accepted_claim_ids == ()
    ok = evaluate_holm_claims(
        [ClaimTestInput("a", "positive", 0.5, 0.004), ClaimTestInput("b", "negative", -0.5, 0.009)],
        round_r=1,
        alpha_total=0.04,
        max_forks=2,
    )
    assert ok.accepted_claim_ids == ("a", "b")
    with pytest.raises(ContractError):
        evaluate_holm_claims([ClaimTestInput("x", "both", 1.0, 0.01)], round_r=0)
    with pytest.raises(ContractError):
        evaluate_holm_claims([ClaimTestInput("x", "positive", 1.0, 0.01)] * 2, round_r=0)


def test_ratchet_preserves_parent_on_metric_drift_and_degradation() -> None:
    parent = build_verified_envelope("CL-1", _SHA_M1, [_make_receipt("C1", 0.50, 0)], gate45_score=0.60)
    drift = ExpansionProposal(1, _SHA_M2, 0.50, (_make_receipt("C2", 0.30, 1, _SHA_C2),), 0.75, 0)
    d_drift = ratchet_claim_envelope(parent, drift)
    assert not d_drift.accepted and d_drift.active_envelope == parent
    assert d_drift.active_envelope.envelope_sha256 == parent.envelope_sha256
    assert d_drift.fallback_route == "S11A_DIAG_NOTE" and "PRIMARY_METRIC_DRIFT" in d_drift.reason_codes

    degraded = ExpansionProposal(1, _SHA_M1, 0.49, (_make_receipt("C2", 0.30, 1, _SHA_C2),), 0.75, 1)
    d_deg = ratchet_claim_envelope(parent, degraded)
    assert not d_deg.accepted and d_deg.active_envelope.envelope_sha256 == parent.envelope_sha256
    assert d_deg.fallback_route == "RETRY_EXPANSION" and "PARENT_CLAIM_DEGRADED" in d_deg.reason_codes


def test_ratchet_rejects_empty_and_no_gain_then_accepts_improvement() -> None:
    parent = build_verified_envelope("CL-1", _SHA_M1, [_make_receipt("C1", 0.50, 0)], gate45_score=0.60)
    bad = ExpansionProposal(1, _SHA_M1, 0.50, (), 0.60, 0)
    d_bad = ratchet_claim_envelope(parent, bad)
    assert not d_bad.accepted and d_bad.fallback_route == "S11A_DIAG_NOTE"
    assert set(d_bad.reason_codes) == {"NO_NEW_VERIFIED_CLAIMS", "REGIME_B_NO_GAIN"}

    good = ExpansionProposal(1, _SHA_M1, 0.50, (_make_receipt("C2", 0.25, 1, _SHA_C2),), 0.72, 1)
    d_good = ratchet_claim_envelope(parent, good)
    assert d_good.accepted and d_good.fallback_route is None and d_good.reason_codes == ()
    assert [c.claim_id for c in d_good.active_envelope.claims] == ["C1", "C2"]
    assert d_good.active_envelope.envelope_sha256 != parent.envelope_sha256


def test_verified_envelope_save_load_and_tamper_detection(tmp_path: Path) -> None:
    env = build_verified_envelope("CL-9", _SHA_M1, [_make_receipt("C1", 0.42, 0)], gate45_score=0.65)
    path = tmp_path / "envelope.json"
    save_verified_envelope(path, env)
    loaded = load_verified_envelope(path)
    assert loaded == env

    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["gate45_score"] = 0.99
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ContractError, match="digest mismatch"):
        load_verified_envelope(path)


def test_regime_a_cache_roundtrip_and_isolation(tmp_path: Path) -> None:
    cache = RegimeACache.for_run_dir(tmp_path)
    assert cache.cache_path == tmp_path / REGIME_A_CACHE_REL_PATH
    assert cache.get("CL-1", _SHA_C1) is None

    cache.put("CL-1", _SHA_C1, {"score": 0.71, "verdict": "PASS"})
    raw = json.loads(cache.cache_path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == REGIME_A_CACHE_SCHEMA
    assert f"CL-1:{_SHA_C1}" in raw["entries"]

    hit = cache.get("CL-1", _SHA_C1)
    assert hit == {"score": 0.71, "verdict": "PASS"}
    hit["score"] = 0.0
    assert cache.get("CL-1", _SHA_C1) == {"score": 0.71, "verdict": "PASS"}
    assert cache.get("CL-1", _SHA_C2) is None


def test_ot2_disconfirmed_writes_erl_only_zero_ecl(tmp_path: Path) -> None:
    intent = route_ot2_negative_outcome(
        Ot2OutcomeInput("CL-D", "DISCONFIRMED_ON_Y_NEW", "scale_bias", "h_scale", "reg_a", _SHA_ART)
    )
    assert intent.payload["gate_b_state"] == "DISCONFIRMED"
    assert "confounder" not in intent.payload

    with OperationJournal(tmp_path) as journal:
        journal.enqueue_memory_intent(intent)
        assert materialize_memory_intents(tmp_path, journal) == 1
    mem = EpistemicMemory(tmp_path)
    assert len(_read_jsonl(mem.ecl_path)) == 0
    assert len(_read_jsonl(mem.erl_path)) == 1


def test_ot2_resolved_verified_writes_both(tmp_path: Path) -> None:
    res_intent = route_ot2_negative_outcome(
        Ot2OutcomeInput("CL-R", "RESOLVED_BY_CONFOUNDER", "prep_bug", "h_prep", "reg_b", _SHA_ART, 0.01)
    )
    assert res_intent.payload["gate_b_state"] == "RESOLVED" and "confounder" in res_intent.payload
    with OperationJournal(tmp_path) as journal:
        journal.enqueue_memory_intent(res_intent)
        assert materialize_memory_intents(tmp_path, journal) == 1
    res_mem = EpistemicMemory(tmp_path)
    assert len(_read_jsonl(res_mem.ecl_path)) == 1 and len(_read_jsonl(res_mem.erl_path)) == 1


def test_ot2_unverified_confounder_downgrades(tmp_path: Path) -> None:
    for idx, z_val in enumerate((None, 0.25, 0.40)):
        sub = tmp_path / f"case_{idx}"
        down_intent = route_ot2_negative_outcome(
            Ot2OutcomeInput("CL-U", "RESOLVED_BY_CONFOUNDER", "prep_bug", f"h_unv_{idx}", "reg_b", _SHA_ART, z_val)
        )
        assert down_intent.payload["gate_b_state"] == "DISCONFIRMED" and "confounder" not in down_intent.payload
        assert down_intent.payload["refutation"]["fatality_witness"] == "confounder_unverified_downgraded"
        with OperationJournal(sub) as journal:
            journal.enqueue_memory_intent(down_intent)
            assert materialize_memory_intents(sub, journal) == 1
        down_mem = EpistemicMemory(sub)
        assert len(_read_jsonl(down_mem.ecl_path)) == 0 and len(_read_jsonl(down_mem.erl_path)) == 1
