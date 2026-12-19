"""Strict-offline CLI evaluator adapters (Codex CLI, Claude Code CLI).

Runs CLI tools inside a fresh empty temporary working directory with web search,
external tools, and user-level instruction/memory/settings layers disabled so
the evaluator cannot read local files, browse the internet, or leak personal
instructions into blind reviews.
"""

from __future__ import annotations

import errno
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from p_accept.evaluators.base import BaseOfflineEvaluator, EvalResponse, extract_json_object

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

DEFAULT_CODEX_EFFORT = "medium"
CODEX_REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "max", "ultra")
_CODEX_AUTH_SYNC_LOCK = threading.Lock()


def _parse_iso_timestamp(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp into UTC (compatible with Python 3.10+)."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    text = re.sub(r"\.(\d+)", lambda m: "." + m.group(1)[:6].ljust(6, "0"), text, count=1)
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _write_private_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` with ``0o600`` permissions on POSIX."""
    if os.name != "nt":
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
    else:
        path.write_bytes(data)


@contextmanager
def _codex_auth_lock(auth_dir: Path) -> Iterator[None]:
    """Serialize ``auth.json`` updates across threads and POSIX processes."""
    with _CODEX_AUTH_SYNC_LOCK:
        if fcntl is None:
            yield
            return
        lock_path = auth_dir / "auth.lock"
        fd: int | None = None
        locked = False
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                locked = True
            except OSError as exc:
                if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOLCK):
                    raise
            yield
        finally:
            if fd is not None:
                try:
                    if locked:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)


def _persist_refreshed_codex_auth(
    target_auth: Path,
    isolated_auth: Path,
    original_bytes: bytes,
) -> None:
    """Atomically sync OAuth token rotations back from the isolated ``CODEX_HOME``."""
    if not isolated_auth.is_file() or isolated_auth.is_symlink():
        return
    try:
        updated_bytes = isolated_auth.read_bytes()
    except OSError:
        return
    if updated_bytes == original_bytes or not updated_bytes.strip():
        return
    try:
        updated_obj = json.loads(updated_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return
    if not isinstance(updated_obj, dict):
        return

    try:
        with _codex_auth_lock(target_auth.parent):
            current_bytes = target_auth.read_bytes() if target_auth.is_file() else b""
            if current_bytes != original_bytes:
                try:
                    current_obj = json.loads(current_bytes.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    current_obj = None
                if isinstance(current_obj, dict):
                    updated_ts = _parse_iso_timestamp(updated_obj.get("last_refresh"))
                    current_ts = _parse_iso_timestamp(current_obj.get("last_refresh"))
                    if updated_ts is None or (current_ts is not None and updated_ts <= current_ts):
                        return

            fd, tmp_name = tempfile.mkstemp(prefix=".auth.", suffix=".tmp", dir=str(target_auth.parent))
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(updated_bytes)
                    fh.flush()
                if os.name != "nt":
                    os.chmod(tmp_path, 0o600)
                os.replace(tmp_path, target_auth)
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise
    except OSError:
        # Read-only credential mounts must not fail an otherwise completed call.
        return


@contextmanager
def _isolated_codex_env(tmpdir: Path) -> Iterator[dict[str, str]]:
    """Provide an isolated ``CODEX_HOME`` and persist OAuth token rotations on exit.

    ``codex exec --ignore-user-config`` only skips ``$CODEX_HOME/config.toml``;
    Codex still loads ``$CODEX_HOME/AGENTS.md``, ``AGENTS.override.md``, hooks,
    rules, skills, and memories from ``CODEX_HOME``. Copying only ``auth.json``
    into a private per-call directory strips personal instructions and state
    while preserving file-based and API-key authentication. If Codex rotates
    single-use OAuth refresh tokens during the call, the updated ``auth.json``
    is atomically synced back before cleanup. When an existing ``CODEX_HOME``
    has neither ``auth.json`` nor an API-key env var, ``CODEX_HOME`` is left
    unchanged so OS-keyring credentials (keyed by ``CODEX_HOME`` path) keep
    working.
    """
    env = dict(os.environ)
    raw_home = env.get("CODEX_HOME")
    source_home = Path(raw_home).expanduser() if raw_home else (Path.home() / ".codex")
    auth_file = source_home / "auth.json"
    has_api_key = bool(env.get("OPENAI_API_KEY") or env.get("CODEX_API_KEY"))

    target_auth: Path | None = None
    isolated_auth: Path | None = None
    original_bytes: bytes | None = None

    if auth_file.is_file():
        isolated_home = tmpdir / "codex_home"
        isolated_home.mkdir(mode=0o700, exist_ok=True)
        target_auth = auth_file.resolve()
        original_bytes = target_auth.read_bytes()
        isolated_auth = isolated_home / "auth.json"
        _write_private_bytes(isolated_auth, original_bytes)
        env["CODEX_HOME"] = str(isolated_home)
    elif has_api_key or not source_home.exists():
        isolated_home = tmpdir / "codex_home"
        isolated_home.mkdir(mode=0o700, exist_ok=True)
        env["CODEX_HOME"] = str(isolated_home)

    try:
        yield env
    finally:
        if target_auth is not None and isolated_auth is not None and original_bytes is not None:
            _persist_refreshed_codex_auth(target_auth, isolated_auth, original_bytes)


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
                try:
                    with _isolated_codex_env(tmp_root) as env:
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
