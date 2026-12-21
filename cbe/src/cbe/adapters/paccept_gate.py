"""Real Python API adapter over frozen p_accept.proposal and proposal_gate."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore, EvalResponse
from p_accept.proposal import (
    DeclaredPrior,
    PeerCardRecord,
    ProposalClaim,
    ProposalLedger,
    ProposalRunRequest,
    compute_measured_evidence_digest,
    compute_registered_contract_digest,
    run_proposal_check,
    v41p_prompt_digest,
)
from p_accept.proposal_gate import (
    FORBIDDEN_CALIBRATION_KEYS,
    AttemptKeyParts,
    GatePolicy,
    apply_policy,
    canonical_json_sha256,
    compute_attempt_key,
    compute_policy_digest,
)

from cbe.contracts import ContractError, GateExecutionContext, IsolationViolationError
from cbe.state.store import RunStore

GATE_1_5_STAGE = "Gate_1_5_Pre_Probe"
GATE_4_5_STAGE = "Gate_4_5_Post_Probe_ScaleUp"
_FORBIDDEN_EXPORT_KEYS = frozenset(
    FORBIDDEN_CALIBRATION_KEYS | {"p_accept", "calibration", "positioning_verdict"}
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class M2MOperatorLock:
    """Structured operator + placebo identities checked inside rendered Prosecutor prompts."""

    operator_token: str
    placebo_token: str
    lock_sha256: str


@dataclass(frozen=True)
class GateCallInput:
    """Bundled arguments for one deterministic Gate 1.5 or Gate 4.5 evaluation."""

    ledger: ProposalLedger
    peers: tuple[PeerCardRecord, ...]
    evaluator: BaseOfflineEvaluator
    checkpoint: CheckpointStore
    policy: GatePolicy
    context: GateExecutionContext
    gate_stage: str
    previous_record: Mapping[str, Any] | None = None
    operator_lock: M2MOperatorLock | None = None


class _ProsecutionCoverageEvaluator(BaseOfflineEvaluator):
    """Wraps an evaluator to capture rendered Prosecutor prompts for C-3 coverage audit."""

    def __init__(
        self,
        inner: BaseOfflineEvaluator,
        checkpoint: CheckpointStore | None = None,
        stage_id: str = "",
        operator_lock: M2MOperatorLock | None = None,
    ) -> None:
        self._inner = inner
        self.provider = inner.provider
        self.model = inner.model
        self.supports_vision = getattr(inner, "supports_vision", True)
        self._checkpoint = checkpoint
        self._stage_id = stage_id
        self._operator_lock = operator_lock
        self.prosecutor_prompts: list[str] = []

    def _record_prosecutor_prompt(self, user_prompt: str) -> None:
        if "COMPARATOR SET" not in user_prompt:
            return
        self.prosecutor_prompts.append(user_prompt)
        if self._checkpoint is None or self._operator_lock is None or not self._stage_id:
            return
        op_token = self._operator_lock.operator_token
        placebo_token = self._operator_lock.placebo_token
        if op_token.strip() and placebo_token.strip() and op_token in user_prompt and placebo_token in user_prompt:
            self._checkpoint.put(
                f"cbe_pros_cov:{self._stage_id}",
                {"lock_sha256": self._operator_lock.lock_sha256, "verified": True},
            )

    def complete_json(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> EvalResponse:
        self._record_prosecutor_prompt(user_prompt)
        return self._inner.complete_json(system_prompt, user_prompt, **kwargs)

    def queue_task(self, *args: Any, **kwargs: Any) -> Any:
        user_prompt = kwargs.get("user_prompt") if "user_prompt" in kwargs else (args[4] if len(args) > 4 else "")
        self._record_prosecutor_prompt(str(user_prompt))
        return self._inner.queue_task(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def assert_zero_calibration_leak(payload: Any, path: str = "$") -> None:
    """Recursively verify developmental gate exports contain zero calibrated keys."""
    if isinstance(payload, Mapping):
        for key, entry in payload.items():
            if str(key) in _FORBIDDEN_EXPORT_KEYS:
                raise IsolationViolationError(f"Forbidden calibration key {key!r} leaked at {path}.")
            assert_zero_calibration_leak(entry, f"{path}.{key}")
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes, bytearray)):
        for idx, entry in enumerate(payload):
            assert_zero_calibration_leak(entry, f"{path}[{idx}]")


def _require_nonempty_operator_lock(operator_lock: M2MOperatorLock) -> None:
    if not operator_lock.operator_token.strip() or not operator_lock.placebo_token.strip():
        raise ContractError("M2MOperatorLock requires non-empty operator_token and placebo_token.")


def _has_persisted_coverage(
    checkpoint: CheckpointStore,
    stage_id: str,
    operator_lock: M2MOperatorLock | None,
) -> bool:
    if operator_lock is None:
        return False
    cov_entry = checkpoint.get(f"cbe_pros_cov:{stage_id}")
    return (
        isinstance(cov_entry, Mapping)
        and cov_entry.get("verified") is True
        and cov_entry.get("lock_sha256") == operator_lock.lock_sha256
    )


def _validate_stage_admission(call: GateCallInput) -> None:
    if call.gate_stage not in {GATE_1_5_STAGE, GATE_4_5_STAGE}:
        raise ContractError(f"Unsupported gate_stage: {call.gate_stage!r}")
    if call.operator_lock is not None:
        _require_nonempty_operator_lock(call.operator_lock)
    delta = call.ledger.success_contract.min_effect_delta
    if delta is None or delta <= 0:
        raise ContractError("Automated CBE gates require positive finite min_effect_delta.")
    if call.gate_stage == GATE_1_5_STAGE and call.ledger.method_state != "locked_pre_method":
        raise ContractError("Gate 1.5 requires method_state='locked_pre_method'.")
    if call.gate_stage == GATE_4_5_STAGE:
        if call.previous_record is None:
            raise ContractError("Gate 4.5 requires sealed Gate 1.5 previous_record.")
        if call.ledger.method_state == "unlocked_verified" and call.operator_lock is None:
            raise ContractError("Unlocked Gate 4.5 vetting requires structured M2MOperatorLock.")
        if call.ledger.compress_summary.y_new_verified:
            has_ynew = any(
                exp.evidence_status == "measured" and exp.probe_kind == "y_new"
                for exp in call.ledger.experiments
            )
            if not has_ynew:
                raise ContractError("y_new_verified=True requires a measured probe_kind='y_new' experiment.")


def _validate_measured_uniqueness(ledger: ProposalLedger) -> None:
    seen_ids: set[str] = set()
    seen_artifacts: set[str] = set()
    measured_count = 0
    measured_primaries = 0
    for experiment in ledger.experiments:
        if experiment.exp_id in seen_ids:
            raise ContractError(f"Duplicate experiment exp_id: {experiment.exp_id!r}.")
        seen_ids.add(experiment.exp_id)
        if experiment.evidence_status != "measured":
            continue
        measured_count += 1
        if experiment.replication_passed is None:
            raise ContractError(f"Measured experiment {experiment.exp_id} requires explicit replication_passed.")
        sha = str(experiment.artifact_sha256 or "").strip()
        if not _HEX64_RE.match(sha):
            raise ContractError(f"Measured experiment {experiment.exp_id} requires 64-hex artifact_sha256, got {sha!r}.")
        if sha in seen_artifacts:
            raise ContractError(f"Duplicate artifact_sha256 reused across experiments: {sha}.")
        seen_artifacts.add(sha)
        if experiment.is_primary:
            measured_primaries += 1
    if measured_primaries > 1:
        raise ContractError("Multiple measured experiments marked is_primary=True.")
    if measured_count > 0 and measured_primaries == 0:
        raise ContractError("Measured ledger must designate one explicit is_primary=True experiment.")


def project_s9_5_operator_ledger(
    base_ledger: ProposalLedger,
    operator_claim_text: str,
    operator_h2_text: str,
    operator_priors: Sequence[DeclaredPrior] = (),
) -> ProposalLedger:
    """Unlock method.state for S9_5_M2M_PREP so Gate 4.5 vets T before 40 GPU-hr."""
    updated_claims = tuple(
        replace(claim, statement=f"{claim.statement} Proposed operator: {operator_claim_text.strip()}")
        if idx == 0
        else claim
        for idx, claim in enumerate(base_ledger.claims)
    )
    if not updated_claims:
        updated_claims = (ProposalClaim("C1", operator_claim_text.strip(), "registered_scope"),)
    updated_hyp = dict(base_ledger.problem_and_hypothesis)
    prior_h2 = str(updated_hyp.get("H2_alternative") or "").strip()
    updated_hyp["H2_alternative"] = f"{prior_h2} Operator: {operator_h2_text.strip()}".strip()
    merged_priors = tuple(base_ledger.declared_closest_priors) + tuple(operator_priors)
    return replace(
        base_ledger,
        method_state="unlocked_verified",
        contract_revision=base_ledger.contract_revision + 1,
        parent_contract_digest=compute_registered_contract_digest(base_ledger.to_dict()),
        claims=updated_claims,
        problem_and_hypothesis=updated_hyp,
        declared_closest_priors=merged_priors,
    )


def compute_stage_id(call: GateCallInput) -> str:
    """Compute CBE identity covering peer contents, replication, closures, seed, and profile."""
    prev_sha = canonical_json_sha256(call.previous_record) if call.previous_record is not None else None
    peer_contents = [(peer.paper_id, peer.title, peer.dossier.dossier) for peer in sorted(call.peers, key=lambda p: p.paper_id)]
    op_sha = call.operator_lock.lock_sha256 if call.operator_lock is not None else None
    return canonical_json_sha256(
        {
            "stage": call.gate_stage,
            "cluster_id": call.ledger.cluster_id,
            "contract_revision": call.ledger.contract_revision,
            "ledger_digest": canonical_json_sha256(call.ledger.to_dict()),
            "peer_contents_sha256": canonical_json_sha256(peer_contents),
            "evaluator": list(CheckpointStore.evaluator_key_parts(call.evaluator)),
            "context": asdict(call.context),
            "previous_record_sha256": prev_sha,
            "operator_lock_sha256": op_sha,
        }
    )


def _derive_native_attempt_key(call: GateCallInput) -> str:
    ledger_dict = call.ledger.to_dict()
    peer_set_digest = canonical_json_sha256(sorted(peer.paper_id for peer in call.peers))
    eval_ctx = canonical_json_sha256(
        {
            "engine": "v4_1p",
            "prompt_digest": v41p_prompt_digest(),
            "peer_set_digest": peer_set_digest,
            "evaluator": list(CheckpointStore.evaluator_key_parts(call.evaluator)),
            "policy_digest": compute_policy_digest(call.policy),
        }
    )
    return compute_attempt_key(
        AttemptKeyParts(
            cluster_id=call.ledger.cluster_id,
            gate_stage=call.gate_stage,
            registered_contract_digest=ledger_dict["registered_contract_digest"],
            measured_evidence_digest=compute_measured_evidence_digest(ledger_dict),
            evaluation_context_digest=eval_ctx,
        )
    )


def _verify_gate_record(record: Mapping[str, Any], call: GateCallInput) -> None:
    if record.get("calibrated") is not False or record.get("engine") != "v4_1p":
        raise IsolationViolationError("Gate record violated uncalibrated v4_1p firewall tags.")
    assert_zero_calibration_leak(record)
    replayed = apply_policy(record, call.policy)
    expected_native = record.get("native_routing_decision", record.get("routing_decision"))
    if replayed.routing_decision != expected_native:
        raise ContractError(f"Native policy replay mismatch: {replayed.routing_decision} != {expected_native}")


def _fsync_and_reopen_checkpoint(checkpoint: CheckpointStore) -> CheckpointStore:
    if checkpoint.path.is_file():
        with checkpoint.path.open("rb") as handle:
            os.fsync(handle.fileno())
    return CheckpointStore(checkpoint.path)


def _collect_non_addressable_vetoes(record: Mapping[str, Any]) -> list[str]:
    blocked_reasons: list[str] = []
    for objection in record.get("all_objections") or ():
        if objection.get("verdict") != "sustained":
            continue
        if objection.get("charge_type") == "cost_disproportion" and not objection.get("addressable_by_experiment", True):
            blocked_reasons.append("sustained_non_addressable_cost_disproportion")
        if objection.get("fatality_witness") and not objection.get("addressable_by_experiment", True):
            blocked_reasons.append("sustained_non_addressable_fatality_witness")
    return blocked_reasons


def enforce_operator_and_objections(
    record: dict[str, Any],
    call: GateCallInput,
    prosecutor_prompts: Sequence[str],
    *,
    coverage_verified: bool = False,
) -> dict[str, Any]:
    """Enforce C-3 Prosecutor operator/placebo coverage and non-addressable CBE vetoes."""
    if call.gate_stage != GATE_4_5_STAGE:
        return record
    if call.operator_lock is not None:
        _require_nonempty_operator_lock(call.operator_lock)
        if not coverage_verified:
            combined = "\n".join(prosecutor_prompts)
            if call.operator_lock.operator_token not in combined or call.operator_lock.placebo_token not in combined:
                raise ContractError(
                    "C-3 vetting failed: rendered Prosecutor prompt omitted operator_token or placebo_token."
                )
    blocked_reasons = _collect_non_addressable_vetoes(record)
    if blocked_reasons:
        record["native_routing_decision"] = record["routing_decision"]
        record["routing_decision"] = "stop_as_diagnostic_note"
        record["cbe_blocked_reasons"] = sorted(set(blocked_reasons))
    return record


_enforce_operator_and_objections = enforce_operator_and_objections


def recover_gate_45_from_checkpoint(call: GateCallInput) -> dict[str, Any] | None:
    """Recover a Gate record ONLY when full CBE stage_id index matches exactly."""
    stage_id = compute_stage_id(call)
    index_entry = call.checkpoint.get(f"cbe_stage_index:{stage_id}")
    if not isinstance(index_entry, Mapping):
        return None
    expected_key = _derive_native_attempt_key(call)
    if index_entry.get("stage_id") != stage_id or index_entry.get("attempt_key") != expected_key:
        return None
    cached = call.checkpoint.get(f"proposal_attempt:{expected_key}")
    if not isinstance(cached, Mapping) or not isinstance(cached.get("record"), Mapping):
        return None
    recovered = dict(cached["record"])
    if canonical_json_sha256(recovered) != index_entry.get("native_record_sha256"):
        return None
    if recovered.get("attempt_key") != expected_key:
        return None
    _verify_gate_record(recovered, call)
    recovered = enforce_operator_and_objections(
        recovered,
        call,
        (),
        coverage_verified=bool(index_entry.get("prosecutor_coverage_verified")),
    )
    recovered["cache_hit"] = True
    recovered["cache_reason"] = "cbe_stage_id_exact_match"
    recovered["stage_id"] = stage_id
    return recovered


def _append_gate_event(store: RunStore, stage_id: str, gate_record: Mapping[str, Any]) -> None:
    encoded = canonical_json_sha256(gate_record)
    store.commit_event(
        "GATE_RECORDED",
        {"stage_id": stage_id, "record_digest": encoded},
        lambda state, _ev: state,
    )


def _write_stage_index(call: GateCallInput, stage_id: str, gate_record: Mapping[str, Any], native_sha: str) -> None:
    call.checkpoint.put(
        f"cbe_stage_index:{stage_id}",
        {
            "stage_id": stage_id, "attempt_key": gate_record["attempt_key"],
            "native_record_sha256": native_sha, "prosecutor_coverage_verified": call.operator_lock is not None,
        },
    )


def _execute_and_index_gate(call: GateCallInput, stage_id: str) -> dict[str, Any]:
    wrapped_eval: BaseOfflineEvaluator = (
        _ProsecutionCoverageEvaluator(call.evaluator, call.checkpoint, stage_id, call.operator_lock)
        if call.operator_lock is not None
        else call.evaluator
    )
    request = ProposalRunRequest(
        ledger=call.ledger, peers=call.peers, evaluator=wrapped_eval, checkpoint=call.checkpoint,
        policy=call.policy, previous_record=call.previous_record, profile=call.context.profile,
        seed=call.context.seed, gate_stage=call.gate_stage,
    )
    gate_record = dict(run_proposal_check(request))
    _verify_gate_record(gate_record, call)
    native_sha = canonical_json_sha256(
        {k: v for k, v in gate_record.items() if k not in {"stage_id", "cbe_blocked_reasons", "native_routing_decision"}}
    )
    captured = wrapped_eval.prosecutor_prompts if isinstance(wrapped_eval, _ProsecutionCoverageEvaluator) else ()
    persisted_cov = _has_persisted_coverage(call.checkpoint, stage_id, call.operator_lock)
    gate_record = enforce_operator_and_objections(gate_record, call, captured, coverage_verified=persisted_cov)
    gate_record["stage_id"] = stage_id
    _write_stage_index(call, stage_id, gate_record, native_sha)
    _fsync_and_reopen_checkpoint(call.checkpoint)
    return gate_record


def evaluate_gate(call: GateCallInput, store: RunStore | None = None) -> dict[str, Any]:
    """Execute or strictly recover one Gate 1.5/4.5 call via P-Accept's frozen Python API."""
    if call.ledger.mode != "cbe_gate" or call.policy.mode != "cbe_gate":
        raise ContractError("Automated CBE gates require mode='cbe_gate' on both ledger and policy.")
    _validate_stage_admission(call)
    _validate_measured_uniqueness(call.ledger)
    stage_id = compute_stage_id(call)
    recovered = recover_gate_45_from_checkpoint(call)
    gate_record = recovered if recovered is not None else _execute_and_index_gate(call, stage_id)
    if store is not None:
        _append_gate_event(store, stage_id, gate_record)
    return gate_record
