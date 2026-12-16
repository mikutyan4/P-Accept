"""Run one manuscript revision through the standard P-Accept CLI."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from p_accept.evaluators import CheckpointStore

from .diagnostics import diagnose
from .schema import (
    AutoresearchSession,
    IterationRecord,
    load_arch_venues,
    should_stop_loop,
)


def _evaluate(
    session: AutoresearchSession,
    candidate: Path,
    refs_dir: Path,
    oral_refs_dir: Path | None,
    model: str,
) -> dict[str, Any]:
    # Host tasks must outlive the temporary report if the pipeline pauses (exit 3).
    task_dir = Path.home() / ".cache" / "p-accept" / "arch" / CheckpointStore.make_key(session.session_id)
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.json"
        # Stage B seeds permutations from paper IDs, including the candidate's file stem.
        manuscript = Path(tmp) / ("paper.pdf" if candidate.suffix.lower() == ".pdf" else "paper.md")
        shutil.copyfile(candidate, manuscript)
        command = [
            sys.executable,
            "-m",
            "p_accept.cli",
            "evaluate",
            f"--candidate={manuscript}",
            f"--venue={session.venue}",
            f"--year={session.target_year}",
            f"--refs-dir={refs_dir}",
            f"--model={model}",
            f"--subagent-dir={task_dir}",
            f"--out={report}",
            "--no-pdf",
        ]
        if oral_refs_dir is not None:
            command.append(f"--oral-refs-dir={oral_refs_dir}")
        # Successful stdout contains the entire Markdown review. Keep it out of session logs.
        subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
        return json.loads(report.read_text(encoding="utf-8"))


def _comparison_key(report: dict[str, Any]) -> str:
    """Compare the audited Stage 1 cohort, independent of file names and blind order."""
    audit = report["protocol_audit"]
    return CheckpointStore.make_key(
        report["venue"],
        report["year"],
        report["ranking"]["model"],
        audit["pipeline"],
        audit["permutations"],
        audit["vision"],
        sorted(peer["sha256_short"] for peer in audit["references"]),
    )


def _record(
    iteration: int, hypothesis: str, revision_summary: str, report: dict[str, Any]
) -> IterationRecord:
    weakest, diagnostics = diagnose(report["ranking"]["dim_percentiles"], report["dossier"])
    calibration = report["calibration"]
    stage2 = report["oral_comparison"]
    return IterationRecord(
        iteration=iteration,
        hypothesis=hypothesis,
        revision_summary=revision_summary,
        p_accept=calibration["p_accept"],
        positioning_tier=calibration["positioning"]["label"],
        weakest_aspect=weakest,
        stage2_score=stage2["accepted_score"] if stage2["status"] == "scored" else None,
        stage2_status=stage2["status"],
        sanity_status=report["sanity_check"]["status"],
        diagnostics=diagnostics,
        comparison_key=_comparison_key(report),
    )


def run_iteration(
    session: AutoresearchSession,
    *,
    candidate: Path,
    refs_dir: Path,
    hypothesis: str,
    revision_summary: str,
    oral_refs_dir: Path | None = None,
    model: str = "auto",
) -> IterationRecord:
    """Append one completed evaluation. Revision metadata stays in the parent process."""
    stopped, reason = should_stop_loop(session)
    if stopped:
        raise ValueError(f"Session already stopped ({reason})")
    if session.venue not in load_arch_venues():
        raise ValueError(f"Unsupported architecture or EDA venue: {session.venue}")

    report = _evaluate(session, candidate, refs_dir, oral_refs_dir, model)
    record = _record(len(session.iterations) + 1, hypothesis, revision_summary, report)
    if session.iterations and session.iterations[-1].comparison_key not in (None, record.comparison_key):
        raise ValueError("Stage 1 peers or evaluation settings changed. Start a separate session.")
    session.record_iteration(record)
    return record
