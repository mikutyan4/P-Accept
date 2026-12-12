"""Local review library. Only job IDs and display fields cross the panel boundary."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import time
from typing import Any

from p_accept import RESOURCE_ROOT

EXAMPLE = RESOURCE_ROOT / "examples/example_report_astra_Kinetix.pdf"
ID = re.compile(r"[0-9]{8}-[0-9]{6}-[a-z0-9_]{8}")
STALE_SECONDS = 120
ACTIVE = ("running", "stopping")
INVALID = (OSError, KeyError, ValueError, TypeError, AttributeError, OverflowError)


class PanelError(Exception):
    """A short error code, translated by the app without exposing local exceptions."""


def save(path: Path, data: dict) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf8", delete=False) as f:
        temp = Path(f.name)
        json.dump(data, f, allow_nan=False)
    try:
        # Windows can have a reader holding the previous snapshot briefly.
        for attempt in range(6):
            try:
                temp.replace(path)
                return
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(.03)
    finally:
        temp.unlink(missing_ok=True)


def load(path: Path) -> dict:
    if path.is_symlink() or path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Not a local review file")
    value = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def number(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("Invalid probability")
    return value


def valid_pdf(path: Path) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    with path.open("rb") as f:
        return b"%PDF-" in f.read(1024)


def model_name(name: str) -> str:
    return name.removeprefix("codex-cli:").removeprefix("codex:")


def project(data: dict, pdf: Path) -> dict:
    c, oral = data["calibration"], data["oral_comparison"]
    dossier = data["dossier"]
    scored = oral["status"] == "scored"
    percentile = oral.get("accepted_percentile") if scored else None
    refs = data["reference_pool"]
    high = oral.get("references", []) if scored else []
    # A panel signature makes comparisons auditable without sending PDF paths.
    def signature(pool):
        hashes = [r["sha256_short"] for r in pool]
        return hashlib.sha256(json.dumps(hashes).encode()).hexdigest() if hashes else None

    def notes(field):
        return [s[:3000] for s in (dossier.get(field) or [])[:10] if isinstance(s, str)]

    return dict(title=str(data["candidate_title"])[:512], venue=data["venue"], year=data["year"],
                refYear=data["ref_year"], model=model_name(data["ranking"]["model"]),
                tier=c["positioning"]["label"], merit=number(c["p_accept"]),
                original=number(c["p_single_shot"]), first=number(c["p_first_committee"]),
                adjusted=number(c["p_accept_adjusted"]), prior=number(c["venue_accept_rate"]),
                fitted=bool(c["adjustment"]["model"]), oral=oral["status"],
                score=number(oral["raw_score"]) if scored else None,
                percentile=number(percentile) if percentile is not None else None,
                dimensions={k: number(v) for k, v in data["ranking"]["dim_percentiles"].items()},
                strengths=notes("key_strengths"), weaknesses=notes("key_weaknesses_and_gaps"),
                peers=[str(r["title"])[:500] for r in refs],
                oralPeers=[str(r["title"])[:500] for r in high],
                panel=signature(refs), oralPanel=signature(high),
                permutation=hashlib.sha256(data["ranking"]["candidate_key"].encode()).hexdigest(),
                standard=data["protocol_audit"]["compliant"] is True, pdf=valid_pdf(pdf))


def summary(pdf: Path) -> dict:
    return project(load(pdf.with_suffix(".json")), pdf)


def compare(results: list[dict]) -> dict:
    """Compare each selection with the first. Missing second scores remain missing."""
    first = results[0]
    changes = []
    for r in results[1:]:
        differences = [key for key in ("venue", "year", "refYear", "model", "standard", "fitted", "panel", "permutation")
                       if first[key] != r[key]]
        if first["oralPanel"] and r["oralPanel"] and first["oralPanel"] != r["oralPanel"]:
            differences.append("oralPanel")
        delta = {key: r[key] - first[key] if r[key] is not None and first[key] is not None else None
                 for key in ("merit", "first", "score", "percentile", "adjusted")}
        delta["weaknesses"] = len(r["weaknesses"]) - len(first["weaknesses"])
        changes.append(dict(differences=differences, delta=delta))
    return dict(results=results, changes=changes)


class Library:
    def __init__(self, root: Path | None = None):
        self.root = (root or Path.home() / "P-Accept/reviews").resolve()

    def directory(self, job: str) -> Path:
        if not isinstance(job, str) or not ID.fullmatch(job):
            raise PanelError("unknownJob")
        folder = self.root / job
        if not folder.is_dir() or folder.resolve() != folder:
            raise PanelError("unknownJob")
        return folder

    def pdf(self, job: str, lang: str | None = None) -> Path:
        if lang is not None and lang not in ("en", "zh"):
            raise PanelError("invalid")
        if job == "example":
            if lang is not None:
                raise PanelError("invalid")
            return EXAMPLE
        folder = self.directory(job)
        pdf = folder / "report.pdf"
        if self.status(job, detail=False)["status"] != "done":
            raise PanelError("notReady")
        if lang:
            # Always leave the original PDF and the evidence JSON untouched.
            from p_accept.pdf_report import render_report_pdf
            pdf = folder / f"report.{lang}.pdf"
            try:
                with tempfile.TemporaryDirectory(dir=folder) as tmp:
                    rendered = Path(tmp) / "report.pdf"
                    render_report_pdf(load(folder / "report.json"), rendered, lang=lang)
                    if not valid_pdf(rendered):
                        raise PanelError("missingPdf")
                    rendered.replace(pdf)
            except (RuntimeError, *INVALID) as exc:
                raise PanelError("exportError") from exc
        if not valid_pdf(pdf):
            raise PanelError("missingPdf")
        return pdf

    def status(self, job: str, *, detail=True) -> dict[str, Any]:
        folder = self.directory(job)
        state = folder / "state.json"
        pdf = folder / "report.pdf"
        try:
            if state.exists():
                stored = load(state)
                info = {k: stored[k] for k in (
                    "job", "status", "started", "stage", "elapsed", "title", "venue", "year",
                    "model", "lang", "attempts", "computed", "cached", "error", "baseline",
                    "oral_started", "cleanup_failed",
                ) if k in stored}
                if info["job"] != job or not math.isfinite(info["started"]):
                    raise ValueError()
                if info["status"] in ACTIVE:
                    if time.time() - state.stat().st_mtime > STALE_SECONDS:
                        info.update(status="failed", error="interrupted")
                        if (folder / "report.json").exists():
                            try:
                                summary(pdf)
                            except INVALID:
                                pass
                            else:
                                info.update(status="done", stage="complete")
                                info.pop("error")
                    elif (folder / "stop").exists():
                        info.update(status="stopping")
            else:
                # v0.2.1 persisted reports without a job record.
                info = dict(job=job, status="done", started=time.mktime(time.strptime(job[:15], "%Y%m%d-%H%M%S")))
            if info["status"] == "done":
                result = summary(pdf)
                info.update({k: result[k] for k in ("venue", "year", "model", "tier", "adjusted", "pdf")})
                info["title"] = info.get("title") or result["title"]
                if detail:
                    info["result"] = result
            return info
        except INVALID as exc:
            raise PanelError("badReport") from exc

    def history(self, offset=0, limit=30) -> dict:
        if not 0 <= offset or not 1 <= limit <= 100:
            raise PanelError("invalid")
        if not self.root.is_dir():
            return dict(items=[], total=0, skipped=0)
        ids = sorted((d.name for d in self.root.iterdir() if ID.fullmatch(d.name) and
                      d.is_dir() and d.resolve() == d and
                      ((d / "report.json").exists() or (d / "state.json").exists())), reverse=True)
        items, skipped = [], 0
        for job in ids[offset:offset + limit]:
            try:
                items.append(self.status(job, detail=False))
            except PanelError:
                skipped += 1
        return dict(items=items, total=len(ids), skipped=skipped)

    def compare(self, jobs: list[str]) -> dict:
        if not 2 <= len(jobs) <= 4 or not all(isinstance(j, str) for j in jobs) or len(set(jobs)) != len(jobs):
            raise PanelError("invalid")
        results = []
        for job in jobs:
            info = self.status(job)
            if info["status"] != "done":
                raise PanelError("notReady")
            results.append(dict(info["result"], job=job, title=info["title"], started=info["started"]))
        return compare(results)

    def stop(self, job: str) -> dict:
        if self.status(job, detail=False)["status"] in ACTIVE:
            (self.directory(job) / "stop").touch(exist_ok=True)
        return self.status(job)
