"""Narrow, non-interactive entry point for the installed Codex skill."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import jobs
from .library import EXAMPLE, INVALID, Library, PanelError, summary


def parser():
    app = argparse.ArgumentParser(description=__doc__)
    sub = app.add_subparsers(dest="action", required=True)
    sub.add_parser("example", help="Read the bundled Kinetix result without inference")
    sub.add_parser("settings", help="Check local ChatGPT sign-in and venue names without inference")
    history = sub.add_parser("history", help="Read a page of the local history")
    history.add_argument("--offset", type=int, default=0)
    for name in ("status", "stop"):
        sub.add_parser(name).add_argument("job")
    export = sub.add_parser("export", help="Render a local PDF without re-reviewing")
    export.add_argument("job")
    export.add_argument("--lang", required=True, choices=["en", "zh"])
    sub.add_parser("compare").add_argument("jobs", nargs="+")
    start = sub.add_parser("start", help="Start a new review using Codex quota")
    start.add_argument("--candidate", required=True, type=Path)
    start.add_argument("--venue", choices=jobs.VENUES)
    start.add_argument("--year", type=int)
    start.add_argument("--model", choices=jobs.MODELS)
    start.add_argument("--lang", choices=["en", "zh"])
    group = start.add_mutually_exclusive_group()
    group.add_argument("--baseline", help="Pin an earlier review's settings and available peers")
    group.add_argument("--retry", help="Resume from the same PDF and settings after an interruption")
    return app


def run(args, library):
    if args.action == "example":
        return dict(result=summary(EXAMPLE), report=str(EXAMPLE))
    if args.action == "settings":
        return dict(login=jobs.signed_in(), venues=jobs.VENUES, models=jobs.MODELS)
    if args.action == "history":
        return library.history(args.offset)
    if args.action == "compare":
        return library.compare(args.jobs)
    if args.action == "stop":
        return library.stop(args.job)
    if args.action == "export":
        return dict(report=str(library.pdf(args.job, args.lang)))
    if args.action == "status":
        result = library.status(args.job)
        if result.get("pdf"):
            result["report"] = str(library.pdf(args.job))
        return result
    previous = args.retry or args.baseline
    prior = library.status(previous, detail=False) if previous else {}
    settings = {k: getattr(args, k) if getattr(args, k) is not None else prior.get(k)
                for k in ("model", "lang", "venue", "year")}
    if not settings["venue"] or settings["year"] is None:
        raise PanelError("venueAndYearRequired")
    settings["model"] = settings["model"] or jobs.MODELS[0]
    settings["lang"] = settings["lang"] or "en"
    settings["baseline"] = args.baseline or prior.get("baseline", "")
    settings["retry"] = args.retry or ""
    return jobs.launch(library, args.candidate.resolve(strict=True), settings)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        response = run(args, Library())
    except PanelError as err:
        print(json.dumps(dict(error=str(err))), file=sys.stderr)
        return 2
    except INVALID:
        print(json.dumps(dict(error="invalidFileOrRecord")), file=sys.stderr)
        return 2
    print(json.dumps(response, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
