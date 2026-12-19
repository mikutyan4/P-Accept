"""Strict-offline CLI evaluator adapters (Codex CLI, Claude Code CLI).

Runs CLI tools inside a fresh empty temporary working directory with web search,
external tools, and user-level instruction/memory/settings layers disabled so
the evaluator cannot read local files, browse the internet, or leak personal
instructions into blind reviews.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from p_accept.evaluators.base import BaseOfflineEvaluator, EvalResponse, extract_json_object

DEFAULT_CODEX_EFFORT = "medium"
CODEX_REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "max", "ultra")


def _prepare_isolated_codex_env(tmpdir: Path) -> dict[str, str]:
    """Build an isolated ``CODEX_HOME`` environment for blind evaluation.

    ``codex exec --ignore-user-config`` only skips ``$CODEX_HOME/config.toml``;
    Codex still loads ``$CODEX_HOME/AGENTS.md``, ``AGENTS.override.md``, hooks,
    rules, skills, and memories from ``CODEX_HOME``. Copying only ``auth.json``
    into a private per-call directory strips personal instructions and state
    while preserving file-based and API-key authentication. When an existing
    ``CODEX_HOME`` has neither ``auth.json`` nor an API-key env var, preserve
    ``CODEX_HOME`` so OS-keyring credentials (keyed by ``CODEX_HOME`` path)
    continue to work.
    """
    env = dict(os.environ)
    raw_home = env.get("CODEX_HOME")
    source_home = Path(raw_home).expanduser() if raw_home else (Path.home() / ".codex")
    auth_file = source_home / "auth.json"
    has_api_key = bool(env.get("OPENAI_API_KEY") or env.get("CODEX_API_KEY"))

    if auth_file.is_file():
        isolated_home = tmpdir / "codex_home"
        isolated_home.mkdir(mode=0o700, exist_ok=True)
        dst_auth = isolated_home / "auth.json"
        with auth_file.open("rb") as src_fh:
            if os.name != "nt":
                fd = os.open(dst_auth, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd, "wb") as dst_fh:
                    shutil.copyfileobj(src_fh, dst_fh)
            else:
                with dst_auth.open("wb") as dst_fh:
                    shutil.copyfileobj(src_fh, dst_fh)
        env["CODEX_HOME"] = str(isolated_home)
    elif has_api_key or not source_home.exists():
        isolated_home = tmpdir / "codex_home"
        isolated_home.mkdir(mode=0o700, exist_ok=True)
        env["CODEX_HOME"] = str(isolated_home)

    return env


class CodexCLIOfflineEvaluator(BaseOfflineEvaluator):
    """Wraps `codex exec` in strict offline, read-only, empty-dir mode."""

    provider = "codex-cli"
    supports_vision: bool = True

    def __init__(
        self,
        model: str = "gpt-6-luna",
        timeout: float = 240.0,
        *,
        reasoning_effort: str | None = None,
    ) -> None:
        self.model = model
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort if reasoning_effort is not None else DEFAULT_CODEX_EFFORT
        if self.reasoning_effort not in CODEX_REASONING_EFFORTS:
            raise ValueError(f"Invalid Codex reasoning effort: {self.reasoning_effort!r}")

    @property
    def cache_options(self) -> tuple[str, ...]:
        # Keep existing checkpoints usable by default. Opt-in efforts get separate entries.
        return () if self.reasoning_effort == DEFAULT_CODEX_EFFORT else (self.reasoning_effort,)

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        schema_hint: dict[str, Any] | None = None,
        image_paths: list[str | Path] | None = None,
        retries: int = 3,
    ) -> EvalResponse:
        full_prompt = (
            f"SYSTEM INSTRUCTIONS:\n{system_prompt}\n\n"
            f"USER TASK:\n{user_prompt}\n\n"
            "Return ONLY a single valid JSON object with no surrounding markdown."
        ).replace("\x00", "")
        last_err: Exception | None = None
        for attempt in range(retries):
            t0 = time.perf_counter()
            with tempfile.TemporaryDirectory(prefix="p_accept_codex_") as tmpdir:
                tmp_root = Path(tmpdir)
                workdir = tmp_root / "work"
                workdir.mkdir(mode=0o700)
                out_file = tmp_root / "last_msg.txt"
                cmd = [
                    "codex",
                    "exec",
                    "--ephemeral",
                    "--ignore-user-config",
                    "--skip-git-repo-check",
                    "--sandbox",
                    "read-only",
                    "-m",
                    self.model,
                    "-c",
                    'web_search="disabled"',
                    "-c",
                    f'model_reasoning_effort="{self.reasoning_effort}"',
                    "-o",
                    str(out_file),
                ]
                for feature in ("apps", "plugins", "shell_tool", "unified_exec", "multi_agent"):
                    cmd.extend(["--disable", feature])
                if image_paths:
                    for img in image_paths:
                        img_p = Path(img)
                        if img_p.exists():
                            cmd.extend(["-i", str(img_p.resolve())])
                cmd.append("-")
                env = _prepare_isolated_codex_env(tmp_root)
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=str(workdir),
                        env=env,
                        input=full_prompt,
                        capture_output=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=self.timeout,
                        check=False,
                    )
                    latency = time.perf_counter() - t0
                    raw_text = out_file.read_text(encoding="utf-8") if out_file.exists() else proc.stdout
                    if proc.returncode != 0 and not raw_text.strip():
                        err_msg = proc.stderr[-600:]
                        raise RuntimeError(f"codex exec rc={proc.returncode}: {err_msg}")
                    parsed = extract_json_object(raw_text)
                    return EvalResponse(
                        model=self.model,
                        provider=self.provider,
                        raw_text=raw_text,
                        parsed=parsed,
                        latency_s=round(latency, 3),
                        offline_verified=True,
                    )
                except Exception as exc:
                    last_err = exc
                    msg_l = str(exc).lower()
                    # Fast-fail if Codex usage/quota limit is hit so caller can pause cleanly
                    if any(k in msg_l for k in ("usage limit", "quota", "rate limit", "too many requests", "429")):
                        time.sleep(5.0)
                    else:
                        time.sleep(2.0 ** (attempt + 1))

        raise RuntimeError(f"CodexCLIOfflineEvaluator failed: {last_err}") from last_err


class ClaudeCLIOfflineEvaluator(BaseOfflineEvaluator):
    """Wraps `claude -p --tools ""` in strict zero-tools offline mode."""

    provider = "claude-cli"
    supports_vision: bool = False

    def __init__(self, model: str | None = None, timeout: float = 180.0) -> None:
        self.model = model or "default"
        self.timeout = timeout

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        schema_hint: dict[str, Any] | None = None,
        image_paths: list[str | Path] | None = None,
        retries: int = 3,
    ) -> EvalResponse:
        last_err: Exception | None = None
        for attempt in range(retries):
            t0 = time.perf_counter()
            with tempfile.TemporaryDirectory(prefix="p_accept_claude_") as tmpdir:
                cmd = [
                    "claude",
                    "-p",
                    "--tools",
                    "",
                    "--strict-mcp-config",
                    "--setting-sources",
                    "local",
                    "--disable-slash-commands",
                    "--no-session-persistence",
                    "--system-prompt",
                    system_prompt,
                    "--output-format",
                    "json",
                ]
                if self.model != "default":
                    cmd.extend(["--model", self.model])
                cmd.append(user_prompt + "\n\nReturn ONLY a single valid JSON object.")
                env = {**os.environ, "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=tmpdir,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=self.timeout,
                        check=False,
                    )
                    latency = time.perf_counter() - t0
                    if proc.returncode != 0:
                        raise RuntimeError(f"claude rc={proc.returncode}: {proc.stderr[-500:]}")
                    envelope = json.loads(proc.stdout)
                    raw_text = envelope.get("result", proc.stdout)
                    parsed = extract_json_object(raw_text)
                    return EvalResponse(
                        model=self.model,
                        provider=self.provider,
                        raw_text=raw_text,
                        parsed=parsed,
                        latency_s=round(latency, 3),
                        offline_verified=True,
                    )
                except Exception as exc:
                    last_err = exc
                    time.sleep(2.0 ** (attempt + 1))

        raise RuntimeError(f"ClaudeCLIOfflineEvaluator failed: {last_err}") from last_err
