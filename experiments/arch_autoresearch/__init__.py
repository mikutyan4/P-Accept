"""Blind evaluation and revision tracking for architecture and EDA manuscripts."""

from .diagnostics import HYPOTHESES, diagnose
from .runner import run_iteration
from .schema import (
    ARCH_DOMAINS,
    DEFAULT_VENUES_PATH,
    ArchVenueSpec,
    AutoresearchSession,
    IterationRecord,
    compute_iteration_delta,
    load_arch_venues,
    should_stop_loop,
)

__all__ = [
    "ARCH_DOMAINS",
    "DEFAULT_VENUES_PATH",
    "HYPOTHESES",
    "ArchVenueSpec",
    "AutoresearchSession",
    "IterationRecord",
    "compute_iteration_delta",
    "diagnose",
    "load_arch_venues",
    "run_iteration",
    "should_stop_loop",
]
