"""Offline deterministic tests for architecture autoresearch."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from p_accept.cli import build_parser
from p_accept.protocol import validate_protocol_args

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.arch_autoresearch import (
    ARCH_DOMAINS,
    AutoresearchSession,
    IterationRecord,
    compute_iteration_delta,
    diagnose,
    load_arch_venues,
    runner,
    should_stop_loop,
)
from experiments.arch_autoresearch.__main__ import main


def _make_record(iteration: int, p_accept: float, stage2_score: float | None = None) -> IterationRecord:
    return IterationRecord(
        iteration=iteration,
        hypothesis=f"Hypothesis {iteration}",
        revision_summary=f"Revision {iteration}",
        p_accept=p_accept,
        positioning_tier="Borderline Accept" if p_accept >= 0.45 else "Borderline Reject",
        weakest_aspect="experiments",
        stage2_score=stage2_score,
        notes=f"note-{iteration}",
    )


def test_load_arch_venues_filtering_and_year_fallback() -> None:
    arch_only = load_arch_venues(include_eda=False)
    assert {"ISCA", "MICRO", "HPCA", "ASPLOS"} <= set(arch_only.keys())
    assert "ICLR" not in arch_only
    assert "DAC" not in arch_only
    assert all(spec.domain == "computer_architecture" for spec in arch_only.values())

    with_eda = load_arch_venues(include_eda=True)
    assert {"ISCA", "MICRO", "HPCA", "ASPLOS", "DAC", "ICCAD", "DATE", "ASP-DAC"} <= set(with_eda.keys())
    assert all(spec.domain in ARCH_DOMAINS for spec in with_eda.values())

    isca = with_eda["ISCA"]
    assert isca.accept_rate_for_year(2026) == pytest.approx(0.189)
    assert isca.accept_rate_for_year(2099) == pytest.approx(isca.default_accept_rate)


def test_session_recording_delta_and_json_roundtrip(tmp_path: Path) -> None:
    session = AutoresearchSession(
        session_id="arch-demo-01",
        venue="MICRO",
        target_year=2026,
        topic="3D-stacked HBM PIM microarchitecture",
        target_p_accept=0.70,
        max_iterations=5,
        patience=2,
        min_delta=0.02,
    )
    assert compute_iteration_delta(session.iterations) is None
    assert session.best_iteration() is None

    session.record_iteration(_make_record(1, 0.34))
    assert compute_iteration_delta(session.iterations) is None

    session.record_iteration(_make_record(2, 0.51, stage2_score=0.42))
    assert compute_iteration_delta(session.iterations) == pytest.approx(0.17)

    session.record_iteration(_make_record(3, 0.48))
    assert compute_iteration_delta(session.iterations) == pytest.approx(-0.03)
    best = session.best_iteration()
    assert best is not None
    assert best.iteration == 2
    assert best.p_accept == pytest.approx(0.51)

    saved_path = session.save_json(tmp_path / "nested" / "session.json")
    loaded = AutoresearchSession.load_json(saved_path)
    assert loaded == session


def test_should_stop_loop_all_conditions() -> None:
    base = AutoresearchSession(
        session_id="stop-check",
        venue="ISCA",
        target_year=2026,
        topic="Cycle-accurate systolic array",
        target_p_accept=0.65,
        max_iterations=4,
        patience=2,
        min_delta=0.02,
    )
    assert should_stop_loop(base) == (False, "no_iterations_yet")

    base.record_iteration(_make_record(1, 0.30))
    assert should_stop_loop(base) == (False, "continue")

    base.record_iteration(_make_record(2, 0.32))
    assert should_stop_loop(base) == (False, "continue")

    # Target reached overrides other checks.
    target_session = AutoresearchSession.from_dict(base.to_dict())
    target_session.record_iteration(_make_record(3, 0.65))
    assert should_stop_loop(target_session) == (True, "target_p_accept_reached")

    # Patience exhausted when 2 consecutive iterations fail to beat running_best by min_delta.
    patience_session = AutoresearchSession.from_dict(base.to_dict())
    patience_session.record_iteration(_make_record(3, 0.33))  # +0.01 < 0.02 (stale=1)
    assert should_stop_loop(patience_session) == (False, "continue")
    patience_session.max_iterations = 6
    patience_session.record_iteration(_make_record(4, 0.335))  # +0.015 < 0.02 (stale=2)
    assert should_stop_loop(patience_session) == (True, "patience_exhausted")

    # Max iterations reached before patience exhaustion.
    max_iter_session = AutoresearchSession.from_dict(base.to_dict())
    max_iter_session.record_iteration(_make_record(3, 0.40))
    max_iter_session.record_iteration(_make_record(4, 0.50))
    assert should_stop_loop(max_iter_session) == (True, "max_iterations_reached")


def test_validation_errors() -> None:
    with pytest.raises(ValueError, match="iteration must be >= 1"):
        _make_record(0, 0.5)

    with pytest.raises(ValueError, match="p_accept must be in"):
        _make_record(1, 1.05)

    with pytest.raises(ValueError, match="stage2_score must be in"):
        _make_record(1, 0.5, stage2_score=-0.01)

    with pytest.raises(ValueError, match="target_p_accept must be in"):
        AutoresearchSession(
            session_id="bad",
            venue="HPCA",
            target_year=2026,
            topic="Bad target",
            target_p_accept=1.2,
        )

    session = AutoresearchSession(
        session_id="seq-check",
        venue="ASPLOS",
        target_year=2026,
        topic="Sequential check",
    )
    session.record_iteration(_make_record(1, 0.4))
    with pytest.raises(ValueError, match="Expected sequential iteration 2"):
        session.record_iteration(_make_record(3, 0.5))


@pytest.fixture
def report() -> dict:
    return {
        "venue": "ISCA",
        "year": 2027,
        "calibration": {"p_accept": 0.58, "positioning": {"label": "Accept"}},
        "oral_comparison": {"status": "scored", "accepted_score": 0.42, "overall_percentile": 0.67},
        "sanity_check": {"status": "warn"},
        "ranking": {
            "model": "host-subagent:subagent",
            "dim_percentiles": {
                "overall": 0.10,
                "novelty": 0.80,
                "methodology": 0.60,
                "experiments": 0.25,
                "clarity": 0.50,
                "veto_resistance": 0.70,
            },
        },
        "dossier": {
            "key_strengths": ["Strong RTL synthesis results"],
            "key_weaknesses_and_gaps": ["PRIVATE_REVIEW: narrow workload coverage"],
        },
        "protocol_audit": {
            "pipeline": "v2.5",
            "permutations": 3,
            "vision": True,
            "references": [{"sha256_short": f"{i:012x}", "title": "PRIVATE_PEER"} for i in range(10)],
        },
    }


def test_diagnostics_prioritize_veto_then_ranked_gaps(report) -> None:
    percentiles = report["ranking"]["dim_percentiles"]
    dossier = {
        "fatal_flaw_severity": "major",
        "fatal_flaw_reason": "Unvalidated gem5 timings",
        "key_weaknesses_and_gaps": [
            "Missing RTL area, power and thermal data",
            "Weak baselines",
            "Too few traces",
            "No simulator validation",
        ],
    }
    assert diagnose(percentiles, dossier) == (
        "experiments",
        ["simulator_validity", "hardware_cost", "baseline_fairness", "workload_coverage"],
    )
    assert diagnose(percentiles, {"key_weaknesses_and_gaps": ["Missing ablation"]}) == (
        "experiments",
        ["experiments"],
    )


@pytest.fixture
def session_args(tmp_path: Path) -> tuple[Path, list[str]]:
    path = tmp_path / "session.json"
    draft = tmp_path / "private-draft.pdf"
    draft.write_bytes(b"synthetic manuscript")
    assert main(["init", str(path), "--venue", "ISCA", "--year", "2027", "--topic", "private-topic"]) == 0
    return path, [
        "run",
        str(path),
        "--candidate",
        str(draft),
        "--refs-dir",
        "peers",
        "--oral-refs-dir",
        "top",
        "--model",
        "host:subagent",
        "--hypothesis",
        "private-hypothesis",
        "--revision-summary",
        "private-summary",
    ]


def test_runner_uses_standard_protocol_and_saves_only_metadata(
    session_args, report, monkeypatch, capsys
) -> None:
    path, args = session_args
    outputs = []

    def evaluate(command, **kwargs):
        assert command[:4] == [sys.executable, "-m", "p_accept.cli", "evaluate"]
        private = ("private-topic", "private-hypothesis", "private-summary", "private-draft.pdf")
        assert all(value not in " ".join(command) for value in private)
        options = build_parser().parse_args(command[3:])
        assert Path(options.candidate).name == "paper.pdf"
        assert Path(options.candidate).read_bytes() == b"synthetic manuscript"
        assert validate_protocol_args(options) == []
        assert not options.no_oral and not options.no_cache
        assert (options.venue, options.year) == ("ISCA", 2027)
        assert (options.refs_dir, options.oral_refs_dir) == ("peers", "top")
        assert kwargs["check"] and kwargs["stdout"] == subprocess.PIPE
        outputs.append(Path(options.out))
        outputs[-1].write_text(json.dumps(report), encoding="utf-8")

    monkeypatch.setattr(subprocess, "run", evaluate)
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["suggestions"]["workload_coverage"]["test"]
    assert summary["delta"] is None
    assert not outputs[0].parent.exists()
    saved = path.read_text(encoding="utf-8")
    assert all(marker not in saved for marker in ("PRIVATE_REVIEW", "PRIVATE_PEER", "private-draft.pdf"))
    record = AutoresearchSession.load_json(path).iterations[0]
    assert record.p_accept == 0.58 and record.positioning_tier == "Accept"
    assert record.stage2_score == 0.42 and record.stage2_status == "scored"
    assert record.sanity_status == "warn" and record.diagnostics == ["workload_coverage"]


@pytest.mark.parametrize("status", ["below_threshold", "unavailable", "failed"])
def test_unscored_stage2_preserves_stage1(session_args, report, status, monkeypatch) -> None:
    path, args = session_args
    report["oral_comparison"] = {"status": status}
    monkeypatch.setattr(runner, "_evaluate", lambda *args: report)
    assert main(args) == 0
    record = AutoresearchSession.load_json(path).iterations[0]
    assert record.stage2_score is None and record.stage2_status == status
    assert record.p_accept == 0.58


def test_resume_phase1_session(session_args, report, monkeypatch) -> None:
    path, args = session_args
    legacy = json.loads(path.read_text(encoding="utf-8"))
    first = _make_record(1, 0.35).to_dict()
    for key in ("stage2_status", "sanity_status", "diagnostics", "comparison_key"):
        first.pop(key)
    legacy["iterations"].append(first)
    path.write_text(json.dumps(legacy), encoding="utf-8")
    monkeypatch.setattr(runner, "_evaluate", lambda *args: report)
    assert main(args) == 0
    original, revision = AutoresearchSession.load_json(path).iterations
    assert original == _make_record(1, 0.35)
    assert revision.iteration == 2 and revision.comparison_key


def test_resume_comparison_and_stop(session_args, report, monkeypatch, capsys) -> None:
    path, args = session_args
    monkeypatch.setattr(runner, "_evaluate", lambda *args: report)
    assert main(args) == 0
    capsys.readouterr()
    before = path.read_bytes()
    peers = report["protocol_audit"]["references"]
    peers[0]["sha256_short"] = "changed"
    assert main(args) == 1 and path.read_bytes() == before
    peers[0]["sha256_short"] = "000000000000"
    peers.reverse()
    report["calibration"]["p_accept"] = 0.67
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["best_iteration"] == 2
    assert summary["delta"] == pytest.approx(0.09)
    assert summary["stop_reason"] == "target_p_accept_reached"
    monkeypatch.setattr(runner, "_evaluate", lambda *args: pytest.fail("evaluated a stopped session"))
    assert main(args) == 1
    assert len(AutoresearchSession.load_json(path).iterations) == 2


@pytest.mark.parametrize("code", [2, 3])
def test_nonzero_exit_preserves_session_and_host_instructions(
    session_args, code, monkeypatch, capsys
) -> None:
    path, args = session_args
    before = path.read_bytes()

    def blocked(command, **kwargs):
        raise subprocess.CalledProcessError(code, command, output="tasks.json")

    monkeypatch.setattr(subprocess, "run", blocked)
    assert main(args) == code
    assert path.read_bytes() == before
    if code == 3:
        assert "tasks.json" in capsys.readouterr().err
