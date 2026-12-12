"""Start independent, resumable evaluations from trusted local selections."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import yaml

from p_accept import RESOURCE_ROOT
from .library import ACTIVE, ID, INVALID, Library, PanelError, load, save, valid_pdf

VENUES = list(yaml.safe_load((RESOURCE_ROOT / "configs/venues.yaml").read_text(encoding="utf8"))["venues"])
MODELS = ["gpt-6.3-astra", "gpt-6.2-sol"]
KEYS = {"openai": "OPENAI_API_KEY", "openrouter": "OPENROUTER_API_KEY", "gemini": "GEMINI_API_KEY"}
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CATALOG = load(RESOURCE_ROOT / "data/presets/manifest.json")["presets"]


def coverage():
    return {f"{p['venue']}-{p['year']}": dict(
        count=p["count"], oral=sum(p["tiers"].get(t, 0) for t in ("oral", "award"))
    ) for p in CATALOG}


def api_key_name(model: str) -> str:
    provider, _, name = model.partition(":")
    if provider not in KEYS or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9./_-]{0,150}", name):
        raise PanelError("invalidModel")
    return KEYS[provider]


def clean_env(model=None):
    env = {k: v for k, v in os.environ.items() if k.upper() == "CODEX_HOME" or
           not k.upper().startswith(("OPENAI_", "AZURE_OPENAI_", "CODEX_", "P_ACCEPT_", "PYTHON",
                                     "OPENROUTER_", "GEMINI_", "DEEPSEEK_", "ANTHROPIC_"))}
    if model and model not in MODELS:
        key = api_key_name(model)
        if not os.environ.get(key):
            raise PanelError("missingKey")
        env[key] = os.environ[key]
    return env


def signed_in():
    exe = shutil.which("codex.exe") or shutil.which("codex")
    if not exe:
        return False
    try:
        result = subprocess.run([exe, "login", "status"], cwd=RESOURCE_ROOT, env=clean_env(), timeout=8,
                                capture_output=True, creationflags=HIDDEN)
        return result.returncode == 0 and b"Logged in using ChatGPT" in result.stdout + result.stderr
    except (OSError, subprocess.TimeoutExpired):
        return False


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(piece)
    return digest.hexdigest()


def copy_panel(base: Path, dest: Path, refs: list, count: int) -> None:
    """Copy only verified members. Never dereference a report-supplied absolute path."""
    if len(refs) != count or base.resolve() != base:
        raise PanelError("missingPeers")
    sources = load(base / "peer_provenance.json")
    kept = {}
    dest.mkdir(parents=True, exist_ok=True)
    for ref in refs:
        name = Path(ref["source_path"].replace("\\", "/")).name
        path = base / name
        if (name not in sources or name in kept or path.suffix.lower() != ".pdf"
                or path.resolve().parent != base or not valid_pdf(path)):
            raise PanelError("missingPeers")
        shutil.copyfile(path, dest / name)
        if file_hash(dest / name)[:12] != ref["sha256_short"]:
            raise PanelError("missingPeers")
        kept[name] = sources[name]
    save(dest / "peer_provenance.json", kept)


def reuse(lib: Library, dest: Path, state: dict) -> list[str]:
    """Pin a completed run's peer sets. The standard CLI still checks relevance and eligibility."""
    if not state.get("baseline"):
        return []
    try:
        base = lib.directory(state["baseline"])
        report = load(base / "report.json")
        year = state["year"] - 1
        if (report["venue"] != state["venue"] or report["year"] != state["year"]
                or report["ref_year"] != year or not report["protocol_audit"]["compliant"]):
            raise PanelError("mismatch")
        folder = "refs_" + re.sub(r"[^a-zA-Z0-9]", "_", state["venue"]) + "_" + str(year)
        copy_panel(base / folder, dest / folder, report["reference_pool"], 10)
        oral = report["oral_comparison"]
        if oral["status"] == "scored":
            copy_panel(base / folder / "oral", dest / folder / "oral", oral["references"], 3)
            return ["--oral-refs-dir", str(dest / folder / "oral")]
        return []
    except INVALID as exc:
        raise PanelError("missingPeers") from exc


def command(path, args, pdf):
    model = args["model"]
    spec = "codex:" + model if model in MODELS else model
    return [sys.executable, "-I", "-X", "utf8", "-u", "-m", "p_accept.cli", "evaluate",
            "--candidate", str(path), "--venue", args["venue"], "--year", str(args["year"]),
            "--model", spec, "--lang", args["lang"], "--out", str(pdf)]


@contextmanager
def launch_lock(root: Path):
    """Serialize the check/create handoff between separate MCP and web processes."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".launch.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise PanelError("alreadyRunning") from exc
        yield


def launch(lib: Library, path: Path, args: dict, *, title="", web_upload=False, api_model=None):
    model = args["model"]
    if (model not in MODELS and (not api_model or model != api_model)
            or args["venue"] not in VENUES or type(args["year"]) is not int
            or not 2000 <= args["year"] <= 2100 or args["lang"] not in ("en", "zh")):
        raise PanelError("invalid")
    if model in MODELS and not signed_in():
        raise PanelError("login")
    if path.suffix.lower() != ".pdf" or not valid_pdf(path):
        raise PanelError("badPdf")
    env = clean_env(model)
    digest = file_hash(path)
    baseline = args.get("baseline", "")
    title = (title or path.name)[:255]
    if any(ord(c) < 32 for c in title) or Path(title).name != title:
        raise PanelError("badPdf")
    paper_key = "CAND_" + Path(title).stem
    if baseline:
        prior = lib.status(baseline, detail=False)
        if prior["status"] != "done" or any(prior[k] != args[k] for k in ("venue", "model", "year")):
            raise PanelError("mismatch")
        paper_key = load(lib.directory(baseline) / "report.json")["ranking"]["candidate_key"]
    if args.get("retry"):
        previous = load(lib.directory(args["retry"]) / "state.json")
        if (lib.status(args["retry"], detail=False)["status"] not in ("failed", "stopped")
                or previous["digest"] != digest or previous.get("baseline", "") != baseline
                or any(previous[k] != args[k] for k in ("venue", "model", "year"))):
            raise PanelError("wrongFile")
        paper_key = previous.get("paper_key", paper_key)
    if not isinstance(paper_key, str) or not paper_key.startswith("CAND_") or len(paper_key) > 512 or "\0" in paper_key:
        raise PanelError("badReport")
    with launch_lock(lib.root):
        for folder in lib.root.iterdir():
            if not ID.fullmatch(folder.name) or not (folder / "state.json").is_file():
                continue
            try:
                stored = load(lib.directory(folder.name) / "state.json")
                if stored.get("status") not in ACTIVE:
                    continue
                running = lib.status(folder.name, detail=False)["status"] in ACTIVE
            except (PanelError, *INVALID):
                continue
            if running:
                raise PanelError("alreadyRunning")
        directory = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=lib.root))
        state = dict(job=directory.name, title=title, model=model, venue=args["venue"],
                     year=args["year"], lang=args["lang"], digest=digest, baseline=baseline,
                     paper_key=paper_key, web_upload=web_upload,
                     started=time.time(), status="running", stage="extract", elapsed=0,
                     cached=0, computed=0, attempts=0)
        save(directory / "state.json", state)
        try:
            if web_upload:
                shutil.copyfile(path, directory / "manuscript.pdf")
                path = directory / "manuscript.pdf"
            # No browser URL, API key or upload body in command-line arguments.
            process = subprocess.Popen(
                [sys.executable, "-I", "-X", "utf8", "-m", "p_accept.app.worker", str(path)],
                cwd=directory, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, creationflags=HIDDEN, start_new_session=os.name != "nt")
            threading.Thread(target=process.wait, daemon=True).start()
        except OSError:
            (directory / "manuscript.pdf").unlink(missing_ok=True)
            state.update(status="failed", error="launch")
            save(directory / "state.json", state)
            raise PanelError("launch")
    return lib.status(directory.name)
