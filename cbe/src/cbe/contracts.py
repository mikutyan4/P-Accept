"""Core CBE typed contracts, prompt bundle verification, Merkle locks, and scope guards."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from p_accept.proposal import v41p_prompt_digest
from p_accept.proposal_gate import canonical_json_sha256
from p_accept.resources import bundled_path

from cbe.enums import TicketKind

EXPECTED_V41P_DIGEST = "105e1ee188c5"
EXPECTED_PROMPT_BUNDLE_SHA256 = "2ea7fd4f3698e704c4d27af27142f63a1024a3d21171dcca83bf6eef0866350a"
FROZEN_PROMPT_SHA256: dict[str, str] = {
    "v41_stage_a_system.md": "438290112826203231b3fddf9d93696e9c7cbeaea978a3115de1e721da5f6cdb",
    "v41_stage_a_user.md": "dbe8047c111154f351cd7f32d35ec34a69500549e0f0975947c60ef711652748",
    "v41_stage_b_credibility_system.md": "5acd3eb1044a2cf7ebcbf787a5cbc2edc7c29542eba28262513cf91aa94a3918",
    "v41_stage_b_overall_system.md": "531b966ba377f9da0db4bda27d5b08ef216470bf083ec5961cf6f1f4ca5c2c5a",
    "v41_stage_b_value_system.md": "72c09b92d7cec3f9d51f66f8652e13cf1ed2ddc6f5df57a2396eb84129619b3a",
    "v41_stage_c_defender_system.md": "60a1fdd612da54fef83e384ce9f119367081db802c459b54575aa947fa121eb2",
    "v41_stage_c_judge_system.md": "38d37c7b6147f333f093d9765bb7e619693949299facfcbebffd5ab80951d8e0",
    "v41_stage_c_prosecutor_system.md": "043ad857c713dab60e6b509302c6366e5c18f1a834533862c8cbd9e1a1481caa",
    "v41_stage_c_user.md": "06a41448731eac3014aed93b2998f0576d5274d2a617cfddbffed673b68f657f",
    "v41p_stage_a_addendum.md": "6d84d2512ee506e16bf0219e0c8949ce19095f10c2ab0e487d8ae385df31b478",
    "v41p_stage_a_user.md": "b217374066b0c8ffcab7c439692f30b92095d3a770b166d62bd4ab8fc31f7a6a",
    "v41p_value_crosscheck_system.md": "0c3b7b99ce1b045fdf81c11806953280ff9f376d73ec6906485f9432cb40cebc",
    "v41p_value_prosecutor_system.md": "f36deac1fe5588cb38d979262e553c9101b7f9e167ac66327c30540337a7f043",
}


class ContractError(ValueError):
    """Raised when a CBE contract, config, or prompt freeze check fails."""


class ReconcileRequiredError(RuntimeError):
    """Raised when crash state or external claim status requires manual reconciliation."""


class ContractDriftError(RuntimeError):
    """Raised when a sealed research_contract.sha256 digest changes unexpectedly."""


class IsolationViolationError(RuntimeError):
    """Raised on unauthorized skill, path, calibration, or firewall access."""


class UnverifiedExternalError(NotImplementedError):
    """Raised when a live external runtime step lacks a configured concrete runner."""


@dataclass(frozen=True)
class GateExecutionContext:
    """Complete execution context complementing P-Accept's narrower native digest."""

    p_accept_commit: str
    prompt_bundle_sha256: str
    profile: str
    seed: int
    evaluator_identity: tuple[str, ...]
    peer_manifest_sha256: str
    native_policy_digest: str
    full_policy_sha256: str
    adapter_version: str = "cbe-1.0.0"


@dataclass(frozen=True)
class ClaimScope:
    """Structured claim envelope enabling exact Motte-and-Bailey comparison."""

    claim_id: str
    predicate: str
    populations: frozenset[str]
    regimes: frozenset[str]
    baseline_id: str
    metric_id: str
    minimum_effect: float
    budget_class: str
    quantifier: str
    continuous_range: tuple[float, float] | None = None


@dataclass(frozen=True)
class WriterTicket:
    """Firewall-safe four-field ticket exposed to isolated drafting workers."""

    ticket_type: TicketKind
    claim_id: str
    span: str
    closure_criterion: str


@dataclass(frozen=True)
class RenderTicket:
    """Visibility-recovery ticket routed to S14 compilation and figure refresh."""

    claim_id: str
    figure_or_section_ref: str
    visibility_issue: str
    closure_criterion: str


@dataclass(frozen=True)
class ExperimentTicket:
    """In-contract rerun ticket routed to S13 execution before S14 re-audit."""

    claim_id: str
    intervention_spec: str
    matched_constraints: str
    budget_cap_gpu_hours: float


@dataclass(frozen=True)
class Epoch15Payload:
    """First sealed Merkle epoch capturing Gate 1.5 preregistered commitments."""

    registered_contract_digest: str
    primary_metric: str
    min_effect_delta: float
    intended_scope: Mapping[str, Any]


@dataclass(frozen=True)
class Epoch45Payload:
    """Second Merkle epoch binding Compress MDL, Y_new artifact, and Gate 4.5 record."""

    compressed_explanation_sha256: str
    y_new_artifact_sha256: str
    gate45_record_sha256: str
    verified_envelope_sha256: str | None = None


@dataclass(frozen=True)
class Epoch48Payload:
    """Third Merkle epoch locking M2M operator, placebo control, and claim envelope."""

    m2m_lock_sha256: str
    placebo_id: str
    allowed_code_paths: tuple[str, ...]
    allowed_claim_envelope: tuple[str, ...]


_ALLOWED_WRITER_KINDS: frozenset[TicketKind] = frozenset(
    {
        TicketKind.CLARITY_ONLY,
        TicketKind.SCOPE_NARROWING_ALLOWED,
        TicketKind.PROOF_OR_LOGIC_FIX,
    }
)
_BANNED_WRITER_TOKENS_RE = re.compile(
    r"\b(?:p_accept|borda|percentile|stage_b|stage_c|prosecutor|defender|"
    r"r_v|r_h|u_vh_harm|pairwise|winner|listwise|rank\s*\d+|score\s*[:=])\b",
    re.IGNORECASE,
)
_EPOCH_ORDER: tuple[str, ...] = ("epoch_1_5", "epoch_4_5", "epoch_4_8")
_ALLOWED_CONTRACT_KEYS: frozenset[str] = frozenset(
    {"schema_version", "cluster_id", "contract_revision", "epochs"}
)
_GATE_POLICY_TOP_KEYS: frozenset[str] = frozenset(
    {"policy_version", "mode", "peer_cohort", "gate_1_5", "gate_4_5"}
)
_GATE_POLICY_NESTED_KEYS: dict[str, frozenset[str]] = {
    "peer_cohort": frozenset({"k_fixed", "j_nearest", "residual_partition_indices", "require_both_orders"}),
    "gate_1_5": frozenset(
        {
            "max_draft_revisions",
            "max_contract_forks_per_cluster",
            "tiebreak_votes_on_low_split",
            "low_cost_split_passes",
            "allow_consequential_diagnostic_bypass",
            "require_fatality_witness_for_kill",
        }
    ),
    "gate_4_5": frozenset(
        {
            "regime_b_upside_multiplier",
            "require_nearest_peer_distinction",
            "enforce_scale_up_necessity",
            "enforce_mdl_toy_guard",
        }
    ),
}


@dataclass(frozen=True)
class ContractBuildRequest:
    """Bundled epochs and identity for building a Merkle research contract."""

    cluster_id: str
    contract_revision: int
    epoch_15: Epoch15Payload
    epoch_45: Epoch45Payload | None = None
    epoch_48: Epoch48Payload | None = None


@dataclass(frozen=True)
class ResearchContract:
    """Append-only three-epoch Merkle research contract guarding ARIS handoffs."""

    cluster_id: str
    contract_revision: int
    epochs: dict[str, dict[str, Any]] = field(default_factory=dict)

    def digest(self) -> str:
        """Compute canonical research_contract.sha256 across all epochs."""
        return canonical_json_sha256(
            {
                "schema_version": "cbe.research_contract.v1",
                "cluster_id": self.cluster_id,
                "contract_revision": self.contract_revision,
                "epochs": self.epochs,
            }
        )


def compute_prompt_bundle_sha256(prompts_dir: Path | None = None) -> str:
    """Hash the 13 frozen v4_1 and v4_1p prompt files sorted by filename."""
    resolved_dir = prompts_dir if prompts_dir is not None else bundled_path("prompts")
    hasher = hashlib.sha256()
    for filename in sorted(FROZEN_PROMPT_SHA256):
        prompt_file = resolved_dir / filename
        if not prompt_file.is_file():
            raise ContractError(f"Missing frozen P-Accept prompt file: {prompt_file}")
        hasher.update(filename.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(prompt_file.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


def verify_p_accept_prompt_bundle(prompts_dir: Path | None = None) -> dict[str, str]:
    """Verify byte-level SHA-256 locks for all 9 v4_1 + 4 v4_1p prompts."""
    resolved_dir = prompts_dir if prompts_dir is not None else bundled_path("prompts")
    for filename, expected_sha in sorted(FROZEN_PROMPT_SHA256.items()):
        prompt_file = resolved_dir / filename
        if not prompt_file.is_file():
            raise ContractError(f"Frozen prompt missing: {prompt_file}")
        actual_sha = hashlib.sha256(prompt_file.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise ContractError(f"Frozen prompt drifted: {filename} ({actual_sha} != {expected_sha})")
    native_digest = v41p_prompt_digest()
    if native_digest != EXPECTED_V41P_DIGEST:
        raise ContractError(f"v41p_prompt_digest drifted: {native_digest} != {EXPECTED_V41P_DIGEST}")
    bundle_sha = compute_prompt_bundle_sha256(resolved_dir)
    if bundle_sha != EXPECTED_PROMPT_BUNDLE_SHA256:
        raise ContractError(f"Prompt bundle SHA-256 drifted: {bundle_sha} != {EXPECTED_PROMPT_BUNDLE_SHA256}")
    return {"v41p_prompt_digest": native_digest, "prompt_bundle_sha256": bundle_sha}


def load_strict_yaml_config(
    path: Path,
    allowed_keys: frozenset[str],
    expected_version: str | None = None,
) -> dict[str, Any]:
    """Load YAML mapping, rejecting unknown keys and mismatched policy_version."""
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, Mapping):
        raise ContractError(f"Config YAML at {path} must be a mapping.")
    unknown_keys = sorted(set(loaded.keys()) - allowed_keys)
    if unknown_keys:
        raise ContractError(f"Unsupported key(s) in {path.name}: {unknown_keys}")
    if expected_version is not None and loaded.get("policy_version") != expected_version:
        raise ContractError(
            f"Unsupported policy_version in {path.name}: {loaded.get('policy_version')!r} != {expected_version!r}"
        )
    return dict(loaded)


def load_strict_gate_policy(path: Path) -> dict[str, Any]:
    """Strictly validate cbe_gate_policy.yaml before handing off to P-Accept."""
    raw_cfg = load_strict_yaml_config(path, _GATE_POLICY_TOP_KEYS, expected_version="cbe.gate_policy.v1")
    for section_name, allowed in _GATE_POLICY_NESTED_KEYS.items():
        section = raw_cfg.get(section_name)
        if not isinstance(section, Mapping):
            raise ContractError(f"Gate policy section {section_name!r} must be a mapping.")
        unknown = sorted(set(section.keys()) - allowed)
        if unknown:
            raise ContractError(f"Unsupported key(s) in {path.name}.{section_name}: {unknown}")
    return raw_cfg


def _atomic_write_text(target_path: Path, content: str) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target_path.parent, suffix=".tmp", delete=False) as tmp:
            temp_path = Path(tmp.name)
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(temp_path, target_path)
        dir_fd = os.open(str(target_path.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _seal_epoch(parent_sha: str | None, fields: Mapping[str, Any]) -> dict[str, Any]:
    epoch_body = {"parent_epoch_sha256": parent_sha, **fields}
    epoch_sha = canonical_json_sha256(epoch_body)
    return {**epoch_body, "epoch_sha256": epoch_sha}


def build_research_contract(spec: ContractBuildRequest) -> ResearchContract:
    """Build a chained 1-, 2-, or 3-epoch Merkle research contract."""
    epochs: dict[str, dict[str, Any]] = {
        "epoch_1_5": _seal_epoch(None, asdict(spec.epoch_15)),
    }
    if spec.epoch_45 is not None:
        e45_fields = asdict(spec.epoch_45)
        if e45_fields.get("verified_envelope_sha256") is None:
            e45_fields.pop("verified_envelope_sha256", None)
        epochs["epoch_4_5"] = _seal_epoch(epochs["epoch_1_5"]["epoch_sha256"], e45_fields)
    if spec.epoch_48 is not None:
        if "epoch_4_5" not in epochs:
            raise ContractError("epoch_4_8 requires epoch_4_5 to be sealed first.")
        epochs["epoch_4_8"] = _seal_epoch(epochs["epoch_4_5"]["epoch_sha256"], asdict(spec.epoch_48))
    return ResearchContract(cluster_id=spec.cluster_id, contract_revision=spec.contract_revision, epochs=epochs)


def verify_contract_merkle_chain(contract: ResearchContract, *, require_all_three: bool = False) -> None:
    """Verify non-empty contiguous epoch prefix, parent links, and canonical SHA-256 digests."""
    epoch_keys = set(contract.epochs.keys())
    if not epoch_keys:
        raise ContractDriftError("ResearchContract epochs must be non-empty.")
    unknown_epochs = sorted(epoch_keys - set(_EPOCH_ORDER))
    if unknown_epochs:
        raise ContractDriftError(f"Unknown ResearchContract epoch(s): {unknown_epochs}")
    valid_prefixes = (
        frozenset(_EPOCH_ORDER[:1]),
        frozenset(_EPOCH_ORDER[:2]),
        frozenset(_EPOCH_ORDER),
    )
    if frozenset(epoch_keys) not in valid_prefixes:
        raise ContractDriftError(f"ResearchContract epochs must be a contiguous prefix, got {sorted(epoch_keys)}.")
    if require_all_three and len(epoch_keys) != 3:
        raise ContractDriftError("S13/ARIS execution requires all three sealed epochs (1.5, 4.5, 4.8).")
    expected_parent: str | None = None
    for epoch_name in _EPOCH_ORDER:
        if epoch_name not in contract.epochs:
            break
        epoch = contract.epochs[epoch_name]
        if not isinstance(epoch, Mapping):
            raise ContractDriftError(f"Epoch {epoch_name} must be a mapping.")
        if epoch.get("parent_epoch_sha256") != expected_parent:
            raise ContractDriftError(f"Merkle parent mismatch at {epoch_name}.")
        recorded_sha = epoch.get("epoch_sha256")
        body = {k: v for k, v in epoch.items() if k != "epoch_sha256"}
        computed_sha = canonical_json_sha256(body)
        if recorded_sha != computed_sha:
            raise ContractDriftError(f"Merkle digest mismatch at {epoch_name}.")
        expected_parent = computed_sha


def write_contract_lock(contract: ResearchContract, contract_dir: Path) -> str:
    """Archive any prior lock and atomically persist research_contract.json + .sha256."""
    verify_contract_merkle_chain(contract)
    contract_path = contract_dir / "research_contract.json"
    sha_path = contract_dir / "research_contract.sha256"
    if contract_path.is_file():
        prior_bytes = contract_path.read_text(encoding="utf-8")
        old_sha = sha_path.read_text(encoding="utf-8").strip()[:8] if sha_path.is_file() else hashlib.sha256(prior_bytes.encode("utf-8")).hexdigest()[:8]
        archive_path = contract_dir / f"research_contract.prev.{old_sha}.json"
        if not archive_path.exists():
            _atomic_write_text(archive_path, prior_bytes)
    digest = contract.digest()
    payload = {
        "schema_version": "cbe.research_contract.v1",
        "cluster_id": contract.cluster_id,
        "contract_revision": contract.contract_revision,
        "epochs": contract.epochs,
    }
    _atomic_write_text(
        contract_path,
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )
    _atomic_write_text(sha_path, f"{digest}\n")
    return digest


def verify_contract_lock(
    contract_dir: Path,
    expected_sha256: str,
    *,
    require_all_three: bool = False,
) -> ResearchContract:
    """Reload contract lock from disk and raise ContractDriftError on any tampering."""
    contract_path = contract_dir / "research_contract.json"
    sha_path = contract_dir / "research_contract.sha256"
    if not contract_path.is_file() or not sha_path.is_file():
        raise ContractDriftError(f"Missing contract lock files in {contract_dir}.")
    try:
        raw_contract = json.loads(contract_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ContractDriftError(f"Malformed research_contract.json in {contract_dir}: {exc}") from exc
    if not isinstance(raw_contract, Mapping):
        raise ContractDriftError("research_contract.json must be a JSON object.")
    unknown_top = sorted(set(raw_contract.keys()) - _ALLOWED_CONTRACT_KEYS)
    if unknown_top or raw_contract.get("schema_version") != "cbe.research_contract.v1":
        raise ContractDriftError(f"Unexpected contract schema or keys: {unknown_top}")
    contract = ResearchContract(
        cluster_id=str(raw_contract["cluster_id"]),
        contract_revision=int(raw_contract["contract_revision"]),
        epochs=dict(raw_contract["epochs"]),
    )
    verify_contract_merkle_chain(contract, require_all_three=require_all_three)
    actual_sha = contract.digest()
    sidecar_sha = sha_path.read_text(encoding="utf-8").strip()
    if actual_sha != expected_sha256 or sidecar_sha != expected_sha256:
        raise ContractDriftError(
            f"research_contract.sha256 drift: actual={actual_sha}, sidecar={sidecar_sha}, expected={expected_sha256}"
        )
    return contract


def _ranges_relation(
    contract_range: tuple[float, float] | None,
    revised_range: tuple[float, float] | None,
) -> str:
    if contract_range is None and revised_range is None:
        return "equal"
    if contract_range is None or revised_range is None:
        return "incomparable"
    c_low, c_high = contract_range
    r_low, r_high = revised_range
    if not all(math.isfinite(bound) for bound in (c_low, c_high, r_low, r_high)):
        raise ContractError("ClaimScope continuous_range bounds must be finite.")
    if c_low > c_high or r_low > r_high:
        raise ContractError("ClaimScope continuous_range must satisfy low <= high.")
    if r_low == c_low and r_high == c_high:
        return "equal"
    if c_low <= r_low and r_high <= c_high:
        return "narrowed"
    if r_low <= c_low and c_high <= r_high:
        return "expanded"
    return "incomparable"


def _scope_anchors_match(contract_scope: ClaimScope, revised_scope: ClaimScope) -> bool:
    return (
        contract_scope.claim_id == revised_scope.claim_id
        and contract_scope.predicate == revised_scope.predicate
        and contract_scope.baseline_id == revised_scope.baseline_id
        and contract_scope.metric_id == revised_scope.metric_id
        and contract_scope.budget_class == revised_scope.budget_class
        and contract_scope.quantifier == revised_scope.quantifier
    )


def compare_claim_scopes(contract_scope: ClaimScope, revised_scope: ClaimScope) -> str:
    """Compare structured ClaimScope envelopes for Motte-and-Bailey enforcement.

    Checks claim_id & fixed anchors -> incomparable; equal sets & range -> equal;
    strict subset -> narrowed; strict superset -> expanded; crossing -> incomparable.
    """
    if not math.isfinite(contract_scope.minimum_effect) or not math.isfinite(revised_scope.minimum_effect):
        raise ContractError("ClaimScope minimum_effect must be finite.")
    if not _scope_anchors_match(contract_scope, revised_scope):
        return "incomparable"
    range_rel = _ranges_relation(contract_scope.continuous_range, revised_scope.continuous_range)
    if range_rel == "incomparable":
        return "incomparable"
    pops_narrow = revised_scope.populations < contract_scope.populations
    pops_expand = revised_scope.populations > contract_scope.populations
    regs_narrow = revised_scope.regimes < contract_scope.regimes
    regs_expand = revised_scope.regimes > contract_scope.regimes
    has_narrow = pops_narrow or regs_narrow or revised_scope.minimum_effect < contract_scope.minimum_effect or range_rel == "narrowed"
    has_expand = pops_expand or regs_expand or revised_scope.minimum_effect > contract_scope.minimum_effect or range_rel == "expanded"
    if has_narrow and has_expand:
        return "incomparable"
    if (pops_narrow or revised_scope.populations == contract_scope.populations) and (regs_narrow or revised_scope.regimes == contract_scope.regimes) and not has_expand:
        return "narrowed" if has_narrow else "equal"
    if (pops_expand or revised_scope.populations == contract_scope.populations) and (regs_expand or revised_scope.regimes == contract_scope.regimes) and not has_narrow:
        return "expanded" if has_expand else "equal"
    return "incomparable"


def validate_writer_ticket_firewall(ticket: WriterTicket) -> None:
    """Verify a WriterTicket holds only allowed kinds and zero leaked evaluator signals."""
    if ticket.ticket_type not in _ALLOWED_WRITER_KINDS:
        raise IsolationViolationError(f"Illegal WriterTicket kind: {ticket.ticket_type.value}")
    serialized = json.dumps(
        {
            "ticket_type": ticket.ticket_type.value,
            "claim_id": ticket.claim_id,
            "span": ticket.span,
            "closure_criterion": ticket.closure_criterion,
        },
        ensure_ascii=False,
    )
    if _BANNED_WRITER_TOKENS_RE.search(serialized):
        raise IsolationViolationError(f"WriterTicket firewall blocked evaluator-leak token in {ticket.claim_id}.")


def validate_ticket_kinds(tickets: Sequence[WriterTicket | RenderTicket | ExperimentTicket]) -> None:
    """Assert every WriterTicket passes kind and evaluator-signal firewall validation."""
    for ticket in tickets:
        if isinstance(ticket, WriterTicket):
            validate_writer_ticket_firewall(ticket)
