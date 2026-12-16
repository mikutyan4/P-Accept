"""Create a session or evaluate one revision from the repository root."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from p_accept.evaluators import EXIT_SUBAGENT_PENDING

from .diagnostics import HYPOTHESES
from .runner import run_iteration
from .schema import (
    AutoresearchSession,
    compute_iteration_delta,
    load_arch_venues,
    should_stop_loop,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m experiments.arch_autoresearch", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="Create a new session")
    init.add_argument("session", type=Path)
    init.add_argument("--venue", choices=sorted(load_arch_venues()), required=True)
    init.add_argument("--year", type=int, required=True)
    init.add_argument("--topic", required=True)
    init.add_argument("--target-p-accept", type=float, default=AutoresearchSession.target_p_accept)
    init.add_argument("--max-iterations", type=int, default=AutoresearchSession.max_iterations)
    init.add_argument("--patience", type=int, default=AutoresearchSession.patience)
    init.add_argument("--min-delta", type=float, default=AutoresearchSession.min_delta)

    run = commands.add_parser("run", help="Evaluate one revision and append it on success")
    run.add_argument("session", type=Path)
    run.add_argument("--candidate", type=Path, required=True)
    run.add_argument("--refs-dir", type=Path, required=True)
    run.add_argument("--oral-refs-dir", type=Path)
    run.add_argument("--model", default="auto")
    run.add_argument("--hypothesis", required=True)
    run.add_argument("--revision-summary", required=True)
    return parser


def _init(args: argparse.Namespace) -> None:
    if args.session.exists():
        raise ValueError(f"Session already exists: {args.session}")
    session = AutoresearchSession(
        session_id=uuid4().hex,
        venue=args.venue,
        target_year=args.year,
        topic=args.topic,
        target_p_accept=args.target_p_accept,
        max_iterations=args.max_iterations,
        patience=args.patience,
        min_delta=args.min_delta,
    )
    session.save_json(args.session)


def _run(args: argparse.Namespace) -> None:
    session = AutoresearchSession.load_json(args.session)
    record = run_iteration(
        session,
        candidate=args.candidate,
        refs_dir=args.refs_dir,
        oral_refs_dir=args.oral_refs_dir,
        model=args.model,
        hypothesis=args.hypothesis,
        revision_summary=args.revision_summary,
    )
    session.save_json(args.session)
    stopped, reason = should_stop_loop(session)
    summary = {
        **record.to_dict(),
        "delta": compute_iteration_delta(session.iterations),
        "best_iteration": session.best_iteration().iteration,
        "stop_reason": reason if stopped else None,
        "suggestions": {aspect: HYPOTHESES[aspect] for aspect in record.diagnostics},
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "init":
            _init(args)
        else:
            _run(args)
    except subprocess.CalledProcessError as exc:
        if exc.returncode == EXIT_SUBAGENT_PENDING:
            print(exc.stdout, file=sys.stderr)
        return exc.returncode
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
