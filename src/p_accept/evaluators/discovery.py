"""Automatic detection of strict-offline evaluator backends with host-subagent fallback."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping

# Ordered API-key backends checked when no authenticated Codex CLI is available.
API_BACKEND_DEFAULTS: tuple[tuple[str, str, str, str], ...] = (
    ("gemini", "GEMINI_API_KEY", "gemini:gemini-2.5-pro", "P_ACCEPT_GEMINI_MODEL"),
    ("openai", "OPENAI_API_KEY", "openai:gpt-4.1", "P_ACCEPT_OPENAI_MODEL"),
    ("openrouter", "OPENROUTER_API_KEY", "openrouter:openai/gpt-4.1", "P_ACCEPT_OPENROUTER_MODEL"),
    ("deepseek", "DEEPSEEK_API_KEY", "deepseek:deepseek-chat", "P_ACCEPT_DEEPSEEK_MODEL"),
)

# Environment variable markers that identify an active AI agent host session.
# Non-Codex hosts are checked first so a non-Codex agent session (e.g., Antigravity,
# Claude Code, Gemini CLI, Cursor Agent, OpenCode) does not silently route into
# a locally installed Codex CLI and spend another vendor's quota.
_HOST_SESSION_MARKERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("antigravity", ("ANTIGRAVITY_AGENT", "ANTIGRAVITY_CONVERSATION_ID", "ANTIGRAVITY_TRAJECTORY_ID")),
    ("claude-code", ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")),
    ("gemini-cli", ("GEMINI_CLI",)),
    ("cursor", ("CURSOR_AGENT",)),
    ("opencode", ("OPENCODE",)),
    ("codex", ("CODEX_THREAD_ID", "CODEX_SANDBOX", "CODEX_SHELL")),
)


def detect_active_host(env: Mapping[str, str] | None = None) -> str | None:
    """Detect whether we are executing inside an active AI agent host session."""
    eff_env = os.environ if env is None else env
    for host_name, markers in _HOST_SESSION_MARKERS:
        if any((eff_env.get(var) or "").strip() for var in markers):
            return host_name
    return None


def _has_opencode_key(provider: str, home: Path | None = None) -> bool:
    auth_path = (home or Path.home()) / ".local" / "share" / "opencode" / "auth.json"
    if not auth_path.exists():
        return False
    try:
        data = json.loads(auth_path.read_text(encoding="utf-8"))
        entry = data.get(provider)
        return isinstance(entry, dict) and bool(entry.get("key"))
    except Exception:
        return False


def probe_ollama_model(base_url: str = "http://127.0.0.1:11434", timeout: float = 0.8) -> str | None:
    """Return the first installed local Ollama model tag if a daemon is reachable, else None."""
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        models = payload.get("models") or []
        for item in models:
            if isinstance(item, dict) and item.get("name"):
                return str(item["name"])
    except Exception:
        return None
    return None


def resolve_evaluator_spec(
    spec: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
    run_fn: Callable[..., Any] = subprocess.run,
    ollama_probe_fn: Callable[[], str | None] = probe_ollama_model,
    home: Path | None = None,
) -> tuple[str, str]:
    """Resolve `--model` into a concrete evaluator spec and a human-readable selection reason.

    Priority when `spec` is None or `'auto'`:
      0. Explicit `P_ACCEPT_MODEL` environment override (when set and not `'auto'`)
      1. Active non-Codex agent host session (Antigravity, Claude Code, Gemini CLI, Cursor Agent,
         OpenCode) -> `host:<P_ACCEPT_HOST_MODEL or 'subagent'>` so we respect the caller's host
         instead of silently consuming another vendor's local CLI quota
      2. Authenticated `codex` CLI (`codex login status`) -> `codex:<P_ACCEPT_CODEX_MODEL or 'gpt-6.2-sol'>`
      3. Configured API key (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `DEEPSEEK_API_KEY`)
      4. Installed `claude` CLI (`claude --version`) -> `claude:default`
      5. Running local Ollama daemon -> `ollama:<first_model>`
      6. Host-subagent fallback -> `host:subagent`
    """
    eff_env = os.environ if env is None else env
    raw = (spec or "auto").strip()
    low = raw.lower()

    if low in ("host", "host:auto", "subagent", "subagent:auto"):
        override = (eff_env.get("P_ACCEPT_HOST_MODEL") or "").strip()
        model_name = override or "subagent"
        return f"host:{model_name}", "explicit host subagent mode"

    if low != "auto":
        return raw, "explicit model spec"

    # 0. Explicit environment override (`P_ACCEPT_MODEL`)
    env_model = (eff_env.get("P_ACCEPT_MODEL") or "").strip()
    if env_model and env_model.lower() != "auto":
        if env_model.lower() in ("host", "host:auto", "subagent", "subagent:auto"):
            host_override = (eff_env.get("P_ACCEPT_HOST_MODEL") or "").strip() or "subagent"
            return f"host:{host_override}", "P_ACCEPT_MODEL environment override"
        return env_model, "P_ACCEPT_MODEL environment override"

    # 1. Respect active non-Codex agent host sessions instead of hijacking local Codex CLI quota
    active_host = detect_active_host(eff_env)
    if active_host is not None and active_host != "codex":
        host_model = (eff_env.get("P_ACCEPT_HOST_MODEL") or "").strip() or "subagent"
        return (
            f"host:{host_model}",
            f"active {active_host} host session detected (using isolated host subagents; "
            "pass --model <spec> or set P_ACCEPT_MODEL to use another backend)",
        )

    # 1. Authenticated Codex CLI
    if which_fn("codex"):
        try:
            proc = run_fn(
                ["codex", "login", "status"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if getattr(proc, "returncode", 1) == 0:
                codex_model = (eff_env.get("P_ACCEPT_CODEX_MODEL") or "").strip() or "gpt-6.2-sol"
                return f"codex:{codex_model}", "authenticated Codex CLI detected"
        except Exception:
            pass

    # 2. Configured API-key backends
    for provider, env_var, default_spec, model_override_var in API_BACKEND_DEFAULTS:
        if (eff_env.get(env_var) or "").strip() or _has_opencode_key(provider, home=home):
            override_m = (eff_env.get(model_override_var) or "").strip()
            resolved = f"{provider}:{override_m}" if override_m else default_spec
            return resolved, f"{env_var} credentials detected"

    # 3. Claude Code CLI
    if which_fn("claude"):
        try:
            proc = run_fn(
                ["claude", "--version"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if getattr(proc, "returncode", 1) == 0:
                return "claude:default", "Claude Code CLI detected"
        except Exception:
            pass

    # 4. Running local Ollama server
    ollama_tag = ollama_probe_fn()
    if ollama_tag:
        return f"ollama:{ollama_tag}", "running local Ollama server detected"

    # 5. Seamless fallback to host agent's built-in model via isolated subagents
    host_model = (eff_env.get("P_ACCEPT_HOST_MODEL") or "").strip() or "subagent"
    return (
        f"host:{host_model}",
        "no local CLI or API key backend detected; falling back to isolated host subagent mode",
    )
