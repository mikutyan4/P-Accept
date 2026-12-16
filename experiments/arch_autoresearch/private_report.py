"""Run one standard evaluation and save the private JSON used for paired validation."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

from p_accept.cli import build_parser


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.arch_autoresearch.private_report",
        usage="%(prog)s --candidate FILE --refs-dir DIR --venue VENUE --out REPORT.json [evaluate options]",
        description=__doc__,
        epilog="Other options follow 'p-accept evaluate --help'. This runs the evaluator and may use credits.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="Private JSON report with candidate_sha256"
    )
    options, forwarded = parser.parse_known_args(argv)
    args = build_parser().parse_args(["evaluate", *forwarded])
    output = options.out
    if not args.refs_dir or output.suffix.lower() != ".json":
        parser.error("Supply a fixed --refs-dir and a private --out path ending in .json")

    candidate = Path(args.candidate)
    if candidate.resolve() == output.resolve():
        parser.error("The report would overwrite the candidate")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        # A stable stem keeps the original filename out of the ranking seed.
        manuscript = Path(tmp) / ("paper.pdf" if candidate.suffix.lower() == ".pdf" else "paper.md")
        shutil.copyfile(candidate, manuscript)
        digest = hashlib.sha256(manuscript.read_bytes()).hexdigest()
        report = Path(tmp) / "report.json"
        args.candidate = str(manuscript)
        args.out = str(report)
        args.no_pdf = True
        # Pending host tasks must survive cleanup of the private manuscript copy.
        args.subagent_dir = args.subagent_dir or str(output.parent / ".p_accept_subagent")
        with redirect_stdout(io.StringIO()) as log:
            status = args.func(args)
        if status:
            print(log.getvalue(), file=sys.stderr, end="")
            return status

        # Attach the digest only after evaluation, outside prompts and rendered reports.
        payload = json.loads(report.read_text(encoding="utf-8"))
        payload["candidate"] = manuscript.name
        payload["candidate_sha256"] = digest
        report.chmod(0o600)
        report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        report.replace(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
