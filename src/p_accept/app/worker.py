"""One worker per job. A disconnected panel never owns the evaluator's lifetime."""
from __future__ import annotations

import os
from pathlib import Path
from queue import Empty, Queue
import signal
import subprocess
import sys
import threading
import time

from p_accept.progress import PREFIX
from .jobs import HIDDEN, command, file_hash, reuse
from .library import Library, PanelError, load, save, summary

STAGES = ("extract", "peers", "blind", "dossiers", "ranking", "duels", "calibration",
          "oral", "forecast", "pdf")


def stop_tree(proc, job):
    if proc.poll() is not None:
        return
    if os.name == "nt":
        if job and job.handle:
            job.close()
        else:
            try:
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], timeout=10,
                               capture_output=True, creationflags=HIDDEN)
            except (OSError, subprocess.TimeoutExpired):
                pass
            if proc.poll() is None:
                proc.kill()
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait(timeout=10)


def read_lines(pipe, events):
    try:
        with pipe:
            for line in pipe:
                if line.startswith(PREFIX):
                    events.put(line[len(PREFIX):].strip())
                elif "Reference pool audit failed" in line or "valid same-field prior-year" in line:
                    events.put("peerShortage")
                elif any(w in line.lower() for w in ("usage limit", "rate limit", "quota exceeded", "429 too many")):
                    events.put("quotaError")
    finally:
        events.put(None)


def monitor(directory: Path, state: dict, cmd: list, *, clock=time.monotonic):
    env = dict(os.environ, P_ACCEPT_PLUGIN="1", P_ACCEPT_PROGRESS="1")
    if state.get("paper_key"):
        env["P_ACCEPT_PANEL_KEY"] = state["paper_key"]
    if state.get("baseline"):
        env["P_ACCEPT_PINNED"] = "1"
    job = None
    if os.name == "nt":
        from .winjob import Job
        job = Job()
    try:
        proc = subprocess.Popen(cmd, cwd=directory, env=env,
                                creationflags=HIDDEN, start_new_session=os.name != "nt",
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")
    except OSError:
        if job:
            job.close()
        raise
    if job:
        job.attach(proc)
    events = Queue()
    threading.Thread(target=read_lines, args=(proc.stdout, events), daemon=True).start()
    last = 0
    reason = "reviewError"
    try:
        while True:
            if (directory / "stop").exists() and proc.poll() is None:
                stop_tree(proc, job)
                state["status"] = "stopped"
                return
            try:
                event = events.get(timeout=.25)
            except Empty:
                event = ""
            if event is None:
                break
            if event in STAGES:
                state["stage"] = event
                if event == "oral":
                    state["oral_started"] = True
            elif event in ("computed", "cached", "attempt"):
                key = "attempts" if event == "attempt" else event
                state[key] += 1
            elif event in ("quotaError", "peerShortage"):
                reason = event
            if event or clock() - last >= 4:
                state["elapsed"] = max(0, int(time.time() - state["started"]))
                save(directory / "state.json", state)
                last = clock()
        code = proc.wait(timeout=15)
        if not (directory / "report.json").is_file():
            raise PanelError(reason)
        report = summary(directory / "report.pdf")
        if code or not report["pdf"]:
            state["error"] = "missingPdf"
        state.update(status="done", stage="complete")
    finally:
        if proc.poll() is None:
            stop_tree(proc, job)
        if job:
            job.close()


def run(directory: Path, path: Path):
    state = load(directory / "state.json")
    if state.get("job") != directory.name or state.get("status") != "running":
        raise PanelError("invalid")
    try:
        if (directory / "stop").exists():
            state["status"] = "stopped"
            return
        if file_hash(path) != state["digest"]:
            raise PanelError("changed")
        args = command(path, state, directory / "report.pdf")
        args += reuse(Library(directory.parent), directory, state)
        monitor(directory, state, args)
    except PanelError as e:
        state.update(status="failed", error=str(e))
    except Exception:
        state.update(status="failed", error="reviewError")
    finally:
        state["elapsed"] = max(0, int(time.time() - state["started"]))
        if state.get("web_upload") and path == directory / "manuscript.pdf":
            try:
                path.unlink(missing_ok=True)
            except OSError:
                state["cleanup_failed"] = True
        save(directory / "state.json", state)


if __name__ == "__main__":
    run(Path.cwd(), Path(sys.argv[1]))
