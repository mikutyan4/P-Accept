"""Strict-offline CLI evaluator adapters (Codex CLI, Claude Code CLI).

Runs CLI tools inside a fresh empty temporary working directory with web search
and external tools explicitly disabled so the evaluator cannot read local files
or browse the internet.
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
_HIGH_EFFORT_TIERS = frozenset({"high", "xhigh", "max", "ultra"})
DEFAULT_CODEX_TIMEOUT_S = 360.0
HIGH_EFFORT_CODEX_TIMEOUT_S = 1200.0
_CODEX_AUTH_STATE_FILES = (
    "auth.json",
    "models_cache.json",
    "version.json",
    "cap_sid",
    "installation_id",
)
_CODEX_DISABLED_FEATURES = (
    "apps",
    "plugins",
    "remote_plugin",
    "shell_tool",
    "unified_exec",
    "multi_agent",
    "multi_agent_v2",
)


def _prepare_isolated_codex_home(dest: Path) -> Path:
    """Create a minimal CODEX_HOME containing only auth/catalog state (no AGENTS.md, skills, or MCP config)."""
    dest.mkdir(parents=True, exist_ok=True)
    raw_home = (os.environ.get("CODEX_HOME") or "").strip()
    source_home = Path(raw_home).expanduser() if raw_home else (Path.home() / ".codex")
    if source_home.is_dir():
        for fname in _CODEX_AUTH_STATE_FILES:
            src = source_home / fname
            if src.is_file():
                try:
                    shutil.copy2(src, dest / fname)
                except OSError:
                    pass
    return dest


class CodexCLIOfflineEvaluator(BaseOfflineEvaluator):
    """Wraps `codex exec` in strict offline, read-only, empty-dir mode."""

    provider = "codex-cli"
    supports_vision: bool = True

    def __init__(
        self,
        model: str = "gpt-6-luna",
        timeout: float | None = None,
        *,
        reasoning_effort: str | None = None,
        service_tier: str | None = None,
    ) -> None:
        self.model = model
        self.reasoning_effort = reasoning_effort if reasoning_effort is not None else DEFAULT_CODEX_EFFORT
        if self.reasoning_effort not in CODEX_REASONING_EFFORTS:
            raise ValueError(f"Invalid Codex reasoning effort: {self.reasoning_effort!r}")
        if timeout is None:
            env_timeout = (os.environ.get("P_ACCEPT_CODEX_TIMEOUT") or "").strip()
            if env_timeout:
                self.timeout = float(env_timeout)
            else:
                self.timeout = (
                    HIGH_EFFORT_CODEX_TIMEOUT_S
                    if self.reasoning_effort in _HIGH_EFFORT_TIERS
                    else DEFAULT_CODEX_TIMEOUT_S
                )
        else:
            self.timeout = float(timeout)
        raw_tier = service_tier if service_tier is not None else (os.environ.get("P_ACCEPT_CODEX_SERVICE_TIER") or "")
        self.service_tier = raw_tier.strip() or None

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
                tmp_path = Path(tmpdir)
                out_file = tmp_path / "last_msg.txt"
                iso_home = _prepare_isolated_codex_home(tmp_path / "codex_home")
                codex_bin = shutil.which("codex") or "codex"
                cmd = [
                    codex_bin,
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
                    "-c",
                    'model_reasoning_summary="detailed"',
                    "-c",
                    'approval_policy="never"',
                    "-o",
                    str(out_file),
                ]
                if self.service_tier:
                    cmd.extend(["-c", f'service_tier="{self.service_tier}"'])
                for feature in _CODEX_DISABLED_FEATURES:
                    cmd.extend(["--disable", feature])
                if image_paths:
                    for img in image_paths:
                        img_p = Path(img)
                        if img_p.exists():
                            cmd.extend(["-i", str(img_p.resolve())])
                cmd.append("-")
                sub_env = dict(os.environ)
                sub_env["CODEX_HOME"] = str(iso_home)
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=tmpdir,
                        env=sub_env,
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
                claude_bin = shutil.which("claude") or "claude"
                cmd = [
                    claude_bin,
                    "-p",
                    "--tools",
                    "",
                    "--strict-mcp-config",
                    "--no-session-persistence",
                    "--system-prompt",
                    system_prompt,
                    "--output-format",
                    "json",
                ]
                if self.model != "default":
                    cmd.extend(["--model", self.model])
                cmd.append(user_prompt + "\n\nReturn ONLY a single valid JSON object.")
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=tmpdir,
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
