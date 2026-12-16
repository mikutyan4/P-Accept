"""Session schema, venue registry loader, and loop stopping criteria for architecture autoresearch."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

ARCH_DOMAINS: frozenset[str] = frozenset({"computer_architecture", "eda_hardware"})
DEFAULT_VENUES_PATH: Path = Path(__file__).resolve().parents[2] / "configs" / "venues.yaml"


def _validate_probability(value: float, field_name: str) -> None:
    if not (0.0 <= float(value) <= 1.0):
        raise ValueError(f"{field_name} must be in [0.0, 1.0], got {value!r}")


@dataclass(frozen=True)
class ArchVenueSpec:
    """Metadata and historical prior acceptance rates for an architecture/EDA venue."""

    name: str
    full_name: str
    domain: str
    default_accept_rate: float
    noise_ratio_v: float | None = None
    n_reviewers: float | None = None
    by_year: dict[int, dict[str, Any]] = field(default_factory=dict)

    def accept_rate_for_year(self, year: int) -> float:
        """Return year-specific acceptance rate if available, otherwise default_accept_rate."""
        year_entry = self.by_year.get(int(year))
        if isinstance(year_entry, dict) and "accept_rate" in year_entry:
            return float(year_entry["accept_rate"])
        return float(self.default_accept_rate)


def load_arch_venues(
    venues_path: Path | None = None,
    *,
    include_eda: bool = True,
) -> dict[str, ArchVenueSpec]:
    """Load computer architecture (and optionally EDA/hardware) venues from venues.yaml."""
    path = venues_path if venues_path is not None else DEFAULT_VENUES_PATH
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    allowed_domains = ARCH_DOMAINS if include_eda else frozenset({"computer_architecture"})
    venues_raw = raw.get("venues", {})
    specs: dict[str, ArchVenueSpec] = {}

    for name, entry in venues_raw.items():
        if not isinstance(entry, dict):
            continue
        domain = str(entry.get("domain", ""))
        if domain not in allowed_domains:
            continue

        raw_by_year = entry.get("by_year") or {}
        by_year = {
            int(yr): dict(meta)
            for yr, meta in raw_by_year.items()
            if isinstance(meta, dict)
        }

        specs[str(name)] = ArchVenueSpec(
            name=str(name),
            full_name=str(entry.get("full_name", name)),
            domain=domain,
            default_accept_rate=float(entry["default_accept_rate"]),
            noise_ratio_v=(
                float(entry["noise_ratio_v"])
                if entry.get("noise_ratio_v") is not None
                else None
            ),
            n_reviewers=(
                float(entry["n_reviewers"])
                if entry.get("n_reviewers") is not None
                else None
            ),
            by_year=by_year,
        )

    return specs


@dataclass
class IterationRecord:
    """Single blind-evaluation iteration within an architecture autoresearch loop."""

    iteration: int
    hypothesis: str
    revision_summary: str
    p_accept: float
    positioning_tier: str
    weakest_aspect: str
    stage2_score: float | None = None
    notes: str = ""
    stage2_status: str | None = None
    sanity_status: str | None = None
    diagnostics: list[str] = field(default_factory=list)
    comparison_key: str | None = None

    def __post_init__(self) -> None:
        if self.iteration < 1:
            raise ValueError(f"iteration must be >= 1, got {self.iteration!r}")
        _validate_probability(self.p_accept, "p_accept")
        if self.stage2_score is not None:
            _validate_probability(self.stage2_score, "stage2_score")

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IterationRecord:
        """Deserialize an IterationRecord from a dictionary."""
        return cls(
            iteration=int(data["iteration"]),
            hypothesis=str(data["hypothesis"]),
            revision_summary=str(data["revision_summary"]),
            p_accept=float(data["p_accept"]),
            positioning_tier=str(data["positioning_tier"]),
            weakest_aspect=str(data["weakest_aspect"]),
            stage2_score=(
                float(data["stage2_score"])
                if data.get("stage2_score") is not None
                else None
            ),
            notes=str(data.get("notes", "")),
            stage2_status=data.get("stage2_status"),
            sanity_status=data.get("sanity_status"),
            diagnostics=data.get("diagnostics", []),
            comparison_key=data.get("comparison_key"),
        )


@dataclass
class AutoresearchSession:
    """State and stopping-policy configuration for an architecture autoresearch session."""

    session_id: str
    venue: str
    target_year: int
    topic: str
    target_p_accept: float = 0.65
    max_iterations: int = 5
    patience: int = 2
    min_delta: float = 0.02
    iterations: list[IterationRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        _validate_probability(self.target_p_accept, "target_p_accept")
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be >= 1, got {self.max_iterations!r}")
        if self.patience < 1:
            raise ValueError(f"patience must be >= 1, got {self.patience!r}")
        if self.min_delta < 0.0:
            raise ValueError(f"min_delta must be >= 0.0, got {self.min_delta!r}")
        for expected_idx, record in enumerate(self.iterations, start=1):
            if record.iteration != expected_idx:
                raise ValueError(
                    f"iterations must be sequential starting at 1; "
                    f"expected {expected_idx}, got {record.iteration}"
                )

    def record_iteration(self, record: IterationRecord) -> None:
        """Append the next sequential IterationRecord to the session."""
        expected = len(self.iterations) + 1
        if record.iteration != expected:
            raise ValueError(
                f"Expected sequential iteration {expected}, got {record.iteration}"
            )
        self.iterations.append(record)

    def best_iteration(self) -> IterationRecord | None:
        """Return the iteration with the highest p_accept (latest on ties), or None."""
        if not self.iterations:
            return None
        return max(self.iterations, key=lambda rec: (rec.p_accept, rec.iteration))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full session to a JSON-compatible dictionary."""
        return {
            "session_id": self.session_id,
            "venue": self.venue,
            "target_year": self.target_year,
            "topic": self.topic,
            "target_p_accept": self.target_p_accept,
            "max_iterations": self.max_iterations,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "iterations": [rec.to_dict() for rec in self.iterations],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AutoresearchSession:
        """Deserialize an AutoresearchSession from a dictionary."""
        return cls(
            session_id=str(data["session_id"]),
            venue=str(data["venue"]),
            target_year=int(data["target_year"]),
            topic=str(data["topic"]),
            target_p_accept=float(data.get("target_p_accept", 0.65)),
            max_iterations=int(data.get("max_iterations", 5)),
            patience=int(data.get("patience", 2)),
            min_delta=float(data.get("min_delta", 0.02)),
            iterations=[
                IterationRecord.from_dict(item) for item in data.get("iterations", [])
            ],
        )

    def save_json(self, path: Path) -> Path:
        """Write session state to disk as UTF-8 JSON and return the target path."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return out_path

    @classmethod
    def load_json(cls, path: Path) -> AutoresearchSession:
        """Load session state from a UTF-8 JSON file."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


def compute_iteration_delta(records: list[IterationRecord]) -> float | None:
    """Return p_accept change between the last two iterations, or None if < 2 records."""
    if len(records) < 2:
        return None
    return records[-1].p_accept - records[-2].p_accept


def should_stop_loop(session: AutoresearchSession) -> tuple[bool, str]:
    """Evaluate stopping criteria for an autoresearch session."""
    if not session.iterations:
        return False, "no_iterations_yet"

    latest = session.iterations[-1]
    if latest.p_accept >= session.target_p_accept:
        return True, "target_p_accept_reached"

    if len(session.iterations) >= session.max_iterations:
        return True, "max_iterations_reached"

    running_best = session.iterations[0].p_accept
    stale_count = 0
    for rec in session.iterations[1:]:
        if rec.p_accept - running_best + 1e-12 >= session.min_delta:
            running_best = rec.p_accept
            stale_count = 0
        else:
            stale_count += 1

    if stale_count >= session.patience:
        return True, "patience_exhausted"

    return False, "continue"
