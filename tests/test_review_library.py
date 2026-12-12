"""Offline contract tests for saved jobs, reference locking and restarts."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from p_accept.app import jobs, worker
from p_accept.app.library import EXAMPLE, STALE_SECONDS, Library, PanelError, load, save

FIRST = "20261201-123000-original"
NEXT = "20261202-123000-revision"
SETTINGS = dict(venue="ICLR", model="gpt-6.3-astra", lang="zh", year=2027)


def record(root, job=FIRST):
    dest = root / job
    dest.mkdir()
    data = load(EXAMPLE.with_suffix(".json"))
    data.update(year=2027, ref_year=2026)
    save(dest / "report.json", data)
    shutil.copyfile(EXAMPLE, dest / "report.pdf")
    return data


def running(root, job=FIRST):
    folder = root / job
    folder.mkdir()
    state = dict(job=job, title="paper.pdf", status="running", stage="peers", started=time.time(),
                 computed=0, attempts=0, cached=0, elapsed=0, digest=jobs.file_hash(EXAMPLE), **SETTINGS)
    save(folder / "state.json", state)
    return folder, state


def stub_launch(monkeypatch):
    calls = []

    def spawn(cmd, **kw):
        assert cmd[-2] == "p_accept.app.worker"
        calls.append((cmd, kw))
        return SimpleNamespace(wait=lambda: 0)

    monkeypatch.setattr(jobs, "signed_in", lambda: True)
    monkeypatch.setattr(subprocess, "Popen", spawn)
    return calls


def test_legacy_history_uses_job_time_and_hides_paths(tmp_path):
    record(tmp_path)
    record(tmp_path, NEXT)
    broken = tmp_path / "20261203-123000-damaged_"
    broken.mkdir()
    (broken / "report.json").write_text("{", encoding="utf8")
    (tmp_path / "stray").mkdir()
    lib = Library(tmp_path)
    first_page = lib.history(limit=2)
    assert first_page["total"] == 3 and first_page["skipped"] == 1
    assert first_page["items"][0]["job"] == NEXT
    assert lib.history(offset=2)["items"][0]["job"] == FIRST
    result = lib.status(FIRST)
    assert time.strftime("%Y%m%d-%H%M%S", time.localtime(result["started"])) == FIRST[:15]
    assert result["result"]["score"] is not None
    raw = json.dumps(result)
    assert all(k not in raw for k in ("source_path", "digest", "candidate_key", "paper_key"))
    lib.pdf(FIRST).unlink()
    assert not lib.status(FIRST)["result"]["pdf"]
    with pytest.raises(PanelError, match="missingPdf"):
        lib.pdf(FIRST)
    for job in ("../" + FIRST, str(EXAMPLE), "example", None, "../report.pdf"):
        with pytest.raises(PanelError, match="unknownJob"):
            lib.status(job)


def test_comparison_missing_score_and_different_panels(tmp_path):
    baseline = record(tmp_path)
    revised = record(tmp_path, NEXT)
    baseline["oral_comparison"] = dict(status="below_threshold")
    baseline["calibration"]["p_accept_adjusted"] = .20
    baseline["calibration"]["positioning"]["label"] = "Reject"
    baseline["calibration"]["adjustment"]["model"] = None
    save(tmp_path / FIRST / "report.json", baseline)
    revised["reference_pool"].reverse()
    revised["ranking"]["candidate_key"] = "CAND_second"
    revised["dossier"]["key_weaknesses_and_gaps"] = []
    save(tmp_path / NEXT / "report.json", revised)
    lib = Library(tmp_path)
    comparison = lib.compare([FIRST, NEXT])
    change, = comparison["changes"]
    assert change["differences"] == ["fitted", "panel", "permutation"]
    assert change["delta"]["score"] is None and change["delta"]["percentile"] is None
    assert change["delta"]["adjusted"] == pytest.approx(revised["calibration"]["p_accept_adjusted"] - .2)
    assert change["delta"]["weaknesses"] < 0
    for invalid in ([FIRST], [FIRST, FIRST], [FIRST] * 5, [FIRST, {}]):
        with pytest.raises(PanelError):
            lib.compare(invalid)


def test_stale_job_and_retry_require_exact_bytes(tmp_path, monkeypatch):
    calls = stub_launch(monkeypatch)
    folder, state = running(tmp_path)
    lib = Library(tmp_path)
    with pytest.raises(PanelError, match="alreadyRunning"):
        jobs.launch(lib, EXAMPLE, SETTINGS)
    old = time.time() - STALE_SECONDS - 2
    os.utime(folder / "state.json", (old, old))
    assert lib.status(FIRST)["error"] == "interrupted"
    wrong = tmp_path / "changed.pdf"
    wrong.write_bytes(b"%PDF-1.7\n")
    with pytest.raises(PanelError, match="wrongFile"):
        jobs.launch(lib, wrong, dict(SETTINGS, retry=FIRST))
    assert not calls
    state.update(paper_key="CAND_original")
    save(folder / "state.json", state)
    os.utime(folder / "state.json", (old, old))
    info = jobs.launch(lib, EXAMPLE, dict(SETTINGS, retry=FIRST))
    assert len(calls) == 1
    assert load(lib.directory(info["job"]) / "state.json")["paper_key"] == "CAND_original"
    assert info["status"] == "running" and "digest" not in info
    assert lib.stop(info["job"])["status"] == "stopping"
    worker.run(lib.directory(info["job"]), EXAMPLE)
    assert lib.status(info["job"])["status"] == "stopped" and EXAMPLE.is_file()


def test_request_stop_kills_only_running_child(tmp_path):
    folder, state = running(tmp_path)
    (folder / "stop").touch()
    # This is a real isolated child, never a model invocation.
    worker.monitor(folder, state, [sys.executable, "-I", "-c", "import time; time.sleep(20)"])
    assert state["status"] == "stopped"


def test_abort_and_cleanup_are_scoped_to_uploads(tmp_path):
    for job, uploaded in ((FIRST, False), (NEXT, True)):
        folder, state = running(tmp_path, job)
        state["web_upload"] = uploaded
        save(folder / "state.json", state)
        path = folder / "manuscript.pdf"
        path.write_bytes(b"%PDF-1.7 changed")
        worker.run(folder, path)
        assert path.exists() is not uploaded
        assert Library(tmp_path).status(job)["error"] == "changed"


def test_failed_worker_reports_quota_without_private_log(tmp_path):
    folder, state = running(tmp_path)
    cmd = [sys.executable, "-I", "-c", "print('usage limit reached for private account');exit(1)"]
    with pytest.raises(PanelError, match="^quotaError$"):
        worker.monitor(folder, state, cmd)
    assert "private" not in json.dumps(Library(tmp_path).status(FIRST))


def test_revision_reuses_exact_panel_and_paper_id(tmp_path, monkeypatch):
    calls = stub_launch(monkeypatch)
    payload = record(tmp_path)
    base = tmp_path / FIRST / "refs_ICLR_2026"
    for folder, refs in ((base, payload["reference_pool"]),
                         (base / "oral", payload["oral_comparison"]["references"])):
        folder.mkdir(parents=True)
        provenance = {}
        for i, r in enumerate(refs):
            name = f"{i}.pdf"
            path = folder / name
            path.write_bytes(b"%PDF-1.7\n" + bytes([i]))
            r.update(source_path="ignored/absolute/path/" + name, sha256_short=jobs.file_hash(path)[:12])
            provenance[name] = {"id": i}
        save(folder / "peer_provenance.json", provenance)
    save(tmp_path / FIRST / "report.json", payload)
    lib = Library(tmp_path)
    with pytest.raises(PanelError, match="mismatch"):
        jobs.launch(lib, EXAMPLE, dict(SETTINGS, baseline=FIRST, year=2026))
    args = dict(SETTINGS, baseline=FIRST)
    info = jobs.launch(lib, EXAMPLE, args, title="updated.pdf")
    assert load(calls[0][1]["cwd"] / "state.json")["paper_key"] == payload["ranking"]["candidate_key"]
    dest = lib.directory(info["job"])
    result = jobs.reuse(lib, dest, args)
    assert result == ["--oral-refs-dir", str(dest / base.name / "oral")]
    assert len(list(dest.rglob("*.pdf"))) == 13
    (base / "0.pdf").write_bytes(b"%PDF-altered")
    with pytest.raises(PanelError, match="missingPeers"):
        jobs.reuse(lib, tmp_path / "next", args)


def test_launch_failure_is_recoverable_and_does_not_delete_user_file(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "signed_in", lambda: True)
    def throw(*a, **kw):
        raise OSError("private error")
    monkeypatch.setattr(subprocess, "Popen", throw)
    lib = Library(tmp_path)
    with pytest.raises(PanelError, match="launch"):
        jobs.launch(lib, EXAMPLE, SETTINGS, web_upload=True)
    assert lib.history()["items"][0]["error"] == "launch"
    assert not list(tmp_path.rglob("manuscript.pdf")) and EXAMPLE.exists()
