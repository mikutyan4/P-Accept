"""Strict non-str Enum taxonomies preventing cross-system status conflation."""

from __future__ import annotations

from enum import Enum, IntEnum

from p_accept.proposal_gate import GATE_B_STATES


class FsmState(Enum):
    """Deterministic outer-loop lifecycle and suspension states."""

    S0_INIT = "S0_INIT"
    S1_EXTRACT = "S1_EXTRACT"
    S2_PORTFOLIO_SELECT = "S2_PORTFOLIO_SELECT"
    S3_GATE_1_5_PREP = "S3_GATE_1_5_PREP"
    S4_GATE_1_5_EVAL = "S4_GATE_1_5_EVAL"
    S5_SYNTHESIZE = "S5_SYNTHESIZE"
    S6_S0_FLIGHT_CHECK = "S6_S0_FLIGHT_CHECK"
    S7_OBSERVE = "S7_OBSERVE"
    S8_COMPRESS = "S8_COMPRESS"
    S9_VERIFY_Y_NEW = "S9_VERIFY_Y_NEW"
    S9_5_M2M_PREP = "S9_5_M2M_PREP"
    S10_GATE_4_5_EVAL = "S10_GATE_4_5_EVAL"
    S11A_DIAG_NOTE = "S11A_DIAG_NOTE"
    S12_CONTRACT_LOCK = "S12_CONTRACT_LOCK"
    S13_ARIS_SCALE = "S13_ARIS_SCALE"
    S14_DRAFT_AND_AUDIT = "S14_DRAFT_AND_AUDIT"
    S15_GAP_ROUTER = "S15_GAP_ROUTER"
    S16_SCIENCE_FREEZE = "S16_SCIENCE_FREEZE"
    S17_SEALED_EVAL = "S17_SEALED_EVAL"
    WAIT_HUMAN = "WAIT_HUMAN"
    WAIT_WORKER = "WAIT_WORKER"
    RECONCILE = "RECONCILE"
    CONTRACT_DRIFT_HALT = "CONTRACT_DRIFT_HALT"
    T_DIAGNOSTIC_NOTE = "T_DIAGNOSTIC_NOTE"
    T_EXHAUSTED = "T_EXHAUSTED"
    T_COMPLETED_SEALED = "T_COMPLETED_SEALED"


class EvidenceGapStatus(Enum):
    """Stage A technical_validity_audit.evidence_gaps[] four-state enum."""

    CONTRADICTED = "contradicted"
    UNSUPPORTED = "unsupported"
    UNOBSERVABLE = "unobservable"
    SCOPE_LIMITED = "scope_limited"


class EvidenceGapImpact(Enum):
    """Orthogonal v4_1 impact severity matching rubric.py V41_GAP_IMPACTS."""

    THESIS_FATAL = "thesis_fatal"
    LOCALIZED_CAVEAT = "localized_caveat"
    NONE = "none"
    UNDETERMINED = "undetermined"


class VerificationStatus(Enum):
    """P3 ablation and C2 Defender resolution six-state enum.

    Note: In C2 Defender output, SUPPORTED means manuscript evidence refuted
    the prosecutor charge — it must never emit a defect ticket.
    """

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    UNSUPPORTED = "unsupported"
    UNOBSERVABLE = "unobservable"
    SCOPE_LIMITED = "scope_limited"
    NOT_APPLICABLE = "not_applicable"


class GateB(Enum):
    """Experimental observation six-state routing enum."""

    INVALID = "INVALID"
    UNDERPOWERED = "UNDERPOWERED"
    DISCONFIRMED = "DISCONFIRMED"
    RESOLVED = "RESOLVED"
    PERSISTENT = "PERSISTENT"
    AMBIGUOUS = "AMBIGUOUS"


class ExecutionPurpose(Enum):
    """Disjoint compute execution purposes; DEBUG artifacts never enter evidence."""

    PRIMARY = "primary"
    DEBUG = "debug"
    POWER = "power"
    SPLIT = "split"
    REPLICATION = "replication"
    Y_NEW = "y_new"
    SCALE_UP = "scale_up"


class OperatingMode(Enum):
    """Execution autonomy profile governing PI checkpoint pauses."""

    INTERACTIVE_SCIENTIST = "interactive_scientist"
    SHADOW_AUTONOMOUS = "shadow_autonomous"
    BOUNDED_AUTONOMOUS = "bounded_autonomous"


class TicketKind(Enum):
    """Router defect action taxonomy, kept disjoint from source status enums."""

    EXPERIMENT_RERUN_REQUIRED = "experiment_rerun_required"
    PROOF_OR_LOGIC_FIX = "proof_or_logic_fix"
    VISIBILITY_RECOVERY = "visibility_recovery"
    SCOPE_NARROWING_ALLOWED = "scope_narrowing_allowed"
    CLARITY_ONLY = "clarity_only"
    REOPEN_GATE_4_5 = "reopen_gate_4_5"


class ExitCode(IntEnum):
    """Deterministic CLI exit codes for automated callers and resume loops."""

    OK = 0
    CONFIG_OR_CONTRACT_ERROR = 2
    AWAITING_WORKER = 3
    CONTRACT_DRIFT = 4
    BUDGET_OR_INFRA_PAUSED = 5
    RECONCILE_REQUIRED = 6
    ISOLATION_OR_FIREWALL_VIOLATION = 7
    AWAITING_HUMAN = 10


assert {state.value for state in GateB} == GATE_B_STATES, (
    "CBE GateB enum drifted from frozen p_accept.proposal_gate.GATE_B_STATES."
)
