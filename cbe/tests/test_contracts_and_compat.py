"""Tests for frozen prompt pinning, strict configs, Merkle locks, enums, and scope guards."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cbe.contracts import (
    ClaimScope,
    ContractBuildRequest,
    ContractDriftError,
    ContractError,
    Epoch15Payload,
    Epoch45Payload,
    Epoch48Payload,
    IsolationViolationError,
    ResearchContract,
    WriterTicket,
    build_research_contract,
    compare_claim_scopes,
    load_strict_gate_policy,
    validate_ticket_kinds,
    verify_contract_lock,
    verify_contract_merkle_chain,
    verify_p_accept_prompt_bundle,
    write_contract_lock,
)
from cbe.enums import EvidenceGapStatus, GateB, TicketKind, VerificationStatus
from cbe.state.budgets import load_outer_policy


def test_verify_p_accept_prompt_bundle_live() -> None:
    digests = verify_p_accept_prompt_bundle()
    assert digests["v41p_prompt_digest"] == "105e1ee188c5"
    assert digests["prompt_bundle_sha256"] == "2ea7fd4f3698e704c4d27af27142f63a1024a3d21171dcca83bf6eef0866350a"


def test_non_str_enums_do_not_cross_equal() -> None:
    assert EvidenceGapStatus.CONTRADICTED != VerificationStatus.CONTRADICTED
    assert EvidenceGapStatus.CONTRADICTED != "contradicted"
    assert GateB.PERSISTENT != "PERSISTENT"


def test_strict_yaml_configs_reject_unknown_and_float_coercion(tmp_path: Path) -> None:
    bad_policy = tmp_path / "outer.yaml"
    bad_policy.write_text("policy_version: cbe.outer_policy.v1\nunknown_toggle: true\n", encoding="utf-8")
    with pytest.raises(ContractError, match="Unsupported key"):
        load_outer_policy(bad_policy)

    coerced = tmp_path / "outer_float.yaml"
    coerced.write_text("policy_version: cbe.outer_policy.v1\nbudgets:\n  sealed_eval_invocations: 1.9\n", encoding="utf-8")
    with pytest.raises(ContractError, match="integer"):
        load_outer_policy(coerced)

    bad_gate = tmp_path / "gate.yaml"
    bad_gate.write_text("policy_version: cbe.gate_policy.v1\nmode: cbe_gate\nextra: 1\n", encoding="utf-8")
    with pytest.raises(ContractError, match="Unsupported key"):
        load_strict_gate_policy(bad_gate)
    assert load_strict_gate_policy(Path("cbe/configs/cbe_gate_policy.yaml"))["mode"] == "cbe_gate"


def test_outer_policy_rejects_sealed_eval_override(tmp_path: Path) -> None:
    bad_policy = tmp_path / "outer.yaml"
    bad_policy.write_text("policy_version: cbe.outer_policy.v1\nbudgets:\n  sealed_eval_invocations: 2\n", encoding="utf-8")
    with pytest.raises(ContractError, match="non-overridable"):
        load_outer_policy(bad_policy)


def test_three_epoch_merkle_lock_and_malformed_chain_rejection(tmp_path: Path) -> None:
    contract = build_research_contract(
        ContractBuildRequest(
            "CL-001",
            1,
            Epoch15Payload("reg1", "acc_pp", 2.5, {"datasets": ["A", "B"]}),
            Epoch45Payload("comp1", "ynew1", "g45"),
            Epoch48Payload("m2m1", "T_placebo", ("src/op.py",), ("C1", "C2")),
        )
    )
    digest = write_contract_lock(contract, tmp_path)
    verified = verify_contract_lock(tmp_path, digest, require_all_three=True)
    assert verified.digest() == digest

    with pytest.raises(ContractDriftError, match="non-empty"):
        verify_contract_merkle_chain(ResearchContract("CL-001", 1, {}))
    with pytest.raises(ContractDriftError, match="contiguous prefix"):
        verify_contract_merkle_chain(ResearchContract("CL-001", 1, {"epoch_4_8": contract.epochs["epoch_4_8"]}))
    with pytest.raises(ContractDriftError, match="contiguous prefix"):
        verify_contract_merkle_chain(
            ResearchContract("CL-001", 1, {"epoch_1_5": contract.epochs["epoch_1_5"], "epoch_4_8": contract.epochs["epoch_4_8"]})
        )
    with pytest.raises(ContractDriftError, match="Unknown"):
        verify_contract_merkle_chain(ResearchContract("CL-001", 1, {"epoch_bogus": {}}))

    contract_file = tmp_path / "research_contract.json"
    tampered = json.loads(contract_file.read_text(encoding="utf-8"))
    tampered["epochs"]["epoch_1_5"]["min_effect_delta"] = 1.0
    contract_file.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ContractDriftError):
        verify_contract_lock(tmp_path, digest)

    # Re-locking archives the prior revision before replacing.
    contract_file.write_text(
        json.dumps({"schema_version": "cbe.research_contract.v1", "cluster_id": contract.cluster_id, "contract_revision": 1, "epochs": contract.epochs}, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    rev2 = build_research_contract(
        ContractBuildRequest("CL-001", 2, Epoch15Payload("reg1", "acc_pp", 2.5, {"datasets": ["A"]}))
    )
    write_contract_lock(rev2, tmp_path)
    assert (tmp_path / f"research_contract.prev.{digest[:8]}.json").is_file()


def _base_scope() -> ClaimScope:
    return ClaimScope(
        claim_id="C1",
        predicate="drop",
        populations=frozenset({"A", "B"}),
        regimes=frozenset({"natural", "controlled"}),
        baseline_id="B_STAR",
        metric_id="acc_pp",
        minimum_effect=2.5,
        budget_class="matched",
        quantifier="all",
        continuous_range=(1.0, 5.0),
    )


def test_compare_claim_scopes_all_relations_and_renumber_guard() -> None:
    base = _base_scope()
    assert compare_claim_scopes(base, base) == "equal"
    narrow = ClaimScope(**{**base.__dict__, "populations": frozenset({"A"})})
    assert compare_claim_scopes(base, narrow) == "narrowed"
    expanded = ClaimScope(**{**base.__dict__, "populations": frozenset({"A", "B", "C"})})
    assert compare_claim_scopes(base, expanded) == "expanded"
    crossing = ClaimScope(**{**base.__dict__, "populations": frozenset({"A"}), "regimes": frozenset({"natural", "controlled", "ood"})})
    assert compare_claim_scopes(base, crossing) == "incomparable"
    renumbered = ClaimScope(**{**base.__dict__, "claim_id": "C99"})
    assert compare_claim_scopes(base, renumbered) == "incomparable"


def test_writer_ticket_firewall_blocks_kind_and_leaked_tokens() -> None:
    with pytest.raises(IsolationViolationError):
        validate_ticket_kinds([WriterTicket(TicketKind.EXPERIMENT_RERUN_REQUIRED, "C1", "sec", "run")])
    with pytest.raises(IsolationViolationError, match="firewall"):
        validate_ticket_kinds([WriterTicket(TicketKind.PROOF_OR_LOGIC_FIX, "C1", "rank 2, p_accept=0.9", "fix")])
