"""Strict-offline CLI evaluator adapters (Codex CLI, Claude Code CLI).

Runs CLI tools inside a fresh empty temporary working directory with web search,
external tools, and user-level instruction/memory/settings layers disabled so
the evaluator cannot read local files, browse the internet, or leak personal
instructions into blind reviews.
"""

from __future__ import annotations

import base64
import errno
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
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
_CODEX_AUTH_WATCH_INTERVAL_S = 0.05
_CODEX_AUTH_SIBLING_WAIT_S = 5.0
_CODEX_COORDINATORS_LOCK = threading.Lock()


@dataclass
class _CodexAuthSession:
    """Tracks an active isolated ``CODEX_HOME`` auth snapshot for live sync-back."""

    source_auth: Path
    target_auth: Path
    isolated_auth: Path
    initial_bytes: bytes
    disk_bytes: bytes
    base_bytes: bytes
    base_obj: dict[str, Any] | None
    last_synced_bytes: bytes
    refresh_lease_fd: int | None = None
    active_lock_fd: int | None = None


@dataclass
class _CodexAuthCoordinator:
    """Per-credential coordination state (never blocks unrelated ``CODEX_HOME`` dirs)."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    cond: threading.Condition = field(init=False)
    sessions: list[_CodexAuthSession] = field(default_factory=list)
    unpersisted_bytes: bytes | None = None
    unpersisted_source_bytes: bytes | None = None

    def __post_init__(self) -> None:
        self.cond = threading.Condition(self.lock)


_CODEX_AUTH_COORDINATORS: dict[Path, _CodexAuthCoordinator] = {}


def _get_codex_auth_coordinator(target_auth: Path) -> _CodexAuthCoordinator:
    with _CODEX_COORDINATORS_LOCK:
        coord = _CODEX_AUTH_COORDINATORS.get(target_auth)
        if coord is None:
            coord = _CodexAuthCoordinator()
            _CODEX_AUTH_COORDINATORS[target_auth] = coord
        return coord


def _parse_iso_timestamp(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp into UTC (compatible with Python 3.10+)."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    text = re.sub(r"\.(\d+)", lambda m: "." + m.group(1)[:6].ljust(6, "0"), text, count=1)
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _decode_jwt_claims(token: Any) -> dict[str, Any] | None:
    """Decode the unverified JSON payload of a JWT token string, if well-formed."""
    if not isinstance(token, str) or token.count(".") != 2:
        return None
    payload_b64 = token.split(".", 2)[1]
    padded = payload_b64 + "=" * (-len(payload_b64) % 4)
    try:
        claims = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return claims if isinstance(claims, dict) else None


def _decode_jwt_identity(token: Any) -> tuple[Any, ...] | None:
    """Extract account and login-session claims from a JWT payload.

    Includes ``auth_time`` and ``sid`` when present so a fresh interactive
    ``codex login`` for the same account has a distinct session identity from
    an older in-flight worker's grant.
    """
    claims = _decode_jwt_claims(token)
    if claims is None:
        return None
    auth_ns = claims.get("https://api.openai.com/auth")
    chatgpt_acct = auth_ns.get("chatgpt_account_id") if isinstance(auth_ns, dict) else None
    sub = claims.get("sub") if isinstance(claims.get("sub"), str) else None
    email = claims.get("email") if isinstance(claims.get("email"), str) else None
    acct = chatgpt_acct if isinstance(chatgpt_acct, str) else None
    raw_auth_time = claims.get("auth_time")
    auth_time = raw_auth_time if isinstance(raw_auth_time, (int, float, str)) else None
    sid = claims.get("sid") if isinstance(claims.get("sid"), str) else None
    if sub is None and email is None and acct is None and auth_time is None and sid is None:
        return None
    return (sub, email, acct, auth_time, sid)


def _is_codex_auth_likely_expired(doc: dict[str, Any]) -> bool:
    """Return ``True`` if an OAuth ``auth.json`` snapshot appears due for token refresh."""
    tokens = doc.get("tokens")
    if not isinstance(tokens, dict) or not tokens.get("refresh_token"):
        return False
    claims = _decode_jwt_claims(tokens.get("access_token"))
    if claims is not None:
        exp = claims.get("exp")
        if isinstance(exp, (int, float)) and exp <= time.time() + 60.0:
            return True
    last_refresh = _parse_iso_timestamp(doc.get("last_refresh"))
    if last_refresh is not None and (datetime.now(timezone.utc) - last_refresh).total_seconds() >= 8 * 86400:
        return True
    return False


def _effective_auth_mode(doc: dict[str, Any]) -> str:
    raw_mode = doc.get("auth_mode")
    if isinstance(raw_mode, str) and raw_mode.strip():
        return raw_mode.strip().lower()
    if doc.get("OPENAI_API_KEY"):
        return "apikey"
    if isinstance(doc.get("tokens"), dict):
        return "chatgpt"
    return "unknown"


def _codex_auth_identity(doc: dict[str, Any]) -> tuple[Any, ...]:
    """Build a login-session identity key so refreshes never overwrite a different login."""
    tokens = doc.get("tokens")
    has_tokens = isinstance(tokens, dict)
    account_id = tokens.get("account_id") if has_tokens else None
    jwt_id: tuple[Any, ...] | None = None
    if has_tokens:
        id_claims = _decode_jwt_identity(tokens.get("id_token"))
        access_claims = _decode_jwt_identity(tokens.get("access_token"))
        if id_claims is not None and access_claims is not None:
            jwt_id = tuple(a if a is not None else b for a, b in zip(id_claims, access_claims))
        else:
            jwt_id = id_claims or access_claims
    return (
        _effective_auth_mode(doc),
        doc.get("OPENAI_API_KEY"),
        has_tokens,
        account_id,
        jwt_id,
    )


def _has_valid_codex_credentials(doc: dict[str, Any], base_obj: dict[str, Any] | None) -> bool:
    """Verify ``doc`` retains required non-empty credentials for the original auth mode."""
    if not doc:
        return False
    tokens = doc.get("tokens")
    has_tokens_dict = isinstance(tokens, dict)
    has_api_key = isinstance(doc.get("OPENAI_API_KEY"), str) and bool(doc["OPENAI_API_KEY"].strip())
    if base_obj is not None:
        base_tokens = base_obj.get("tokens")
        if isinstance(base_tokens, dict):
            if not has_tokens_dict:
                return False
            for required_key in ("refresh_token", "access_token"):
                if isinstance(base_tokens.get(required_key), str) and base_tokens[required_key].strip():
                    val = tokens.get(required_key)
                    if not isinstance(val, str) or not val.strip():
                        return False
            return any(
                isinstance(tokens.get(k), str) and bool(tokens.get(k).strip())
                for k in ("refresh_token", "access_token", "id_token")
            )
        if base_obj.get("OPENAI_API_KEY"):
            return has_api_key
    has_oauth_token = has_tokens_dict and any(
        isinstance(tokens.get(k), str) and bool(tokens.get(k).strip())
        for k in ("refresh_token", "access_token", "id_token")
    )
    return has_oauth_token or has_api_key


def _parse_auth_dict(raw: bytes) -> dict[str, Any] | None:
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return obj if isinstance(obj, dict) else None


def _write_private_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` with ``0o600`` permissions on POSIX."""
    if os.name != "nt":
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
    else:
        path.write_bytes(data)


def _atomic_replace_auth(tmp_path: Path, target_auth: Path) -> None:
    """Atomically replace ``target_auth``, retrying transient sharing violations on Windows."""
    attempts = 5 if os.name == "nt" else 1
    for attempt in range(attempts):
        try:
            os.replace(tmp_path, target_auth)
            return
        except PermissionError:
            if attempt + 1 >= attempts:
                raise
            time.sleep(0.02)


def _try_acquire_refresh_lease(auth_dir: Path) -> tuple[int | None, bool]:
    """Try to acquire a non-blocking cross-process refresh lease on ``auth.refresh.lock``.

    Returns ``(fd, busy)``: ``fd`` is non-None when acquired; ``busy=True`` when
    another process or thread currently holds the lease.
    """
    if fcntl is None:
        return None, False
    lock_path = auth_dir / "auth.refresh.lock"
    fd: int | None = None
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd, False
    except BlockingIOError:
        if fd is not None:
            os.close(fd)
        return None, True
    except OSError:
        if fd is not None:
            os.close(fd)
        return None, False


def _close_flock_fd(fd: int | None) -> None:
    if fd is None:
        return
    try:
        if fcntl is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _release_refresh_lease(session: _CodexAuthSession) -> None:
    fd = session.refresh_lease_fd
    session.refresh_lease_fd = None
    _close_flock_fd(fd)


def _try_acquire_active_presence_lock(auth_dir: Path) -> int | None:
    """Acquire a non-blocking shared lock on ``auth.active.lock`` while a session runs."""
    if fcntl is None:
        return None
    lock_path = auth_dir / "auth.active.lock"
    fd: int | None = None
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return fd
    except OSError:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        return None


def _release_active_presence_lock(session: _CodexAuthSession) -> None:
    fd = session.active_lock_fd
    session.active_lock_fd = None
    _close_flock_fd(fd)


def _is_cross_process_worker_active(auth_dir: Path) -> bool:
    """Return ``True`` if another OS process currently holds ``auth.refresh.lock`` or ``auth.active.lock``."""
    fd, busy = _try_acquire_refresh_lease(auth_dir)
    _close_flock_fd(fd)
    if busy:
        return True
    if fcntl is None:
        return False
    lock_path = auth_dir / "auth.active.lock"
    if not lock_path.exists():
        return False
    probe_fd: int | None = None
    try:
        probe_fd = os.open(lock_path, os.O_RDWR, 0o600)
        fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _close_flock_fd(probe_fd)
        return False
    except BlockingIOError:
        if probe_fd is not None:
            try:
                os.close(probe_fd)
            except OSError:
                pass
        return True
    except OSError:
        if probe_fd is not None:
            try:
                os.close(probe_fd)
            except OSError:
                pass
        return False


def _effective_codex_auth_bytes(coordinator: _CodexAuthCoordinator, target_auth: Path) -> tuple[bytes, bytes]:
    """Return ``(effective_bytes, disk_bytes)`` honoring in-memory read-only fallbacks."""
    disk_bytes = target_auth.read_bytes()
    if (
        coordinator.unpersisted_bytes is not None
        and coordinator.unpersisted_source_bytes == disk_bytes
    ):
        return coordinator.unpersisted_bytes, disk_bytes
    return disk_bytes, disk_bytes


@contextmanager
def _posix_auth_file_lock(auth_dir: Path) -> Iterator[None]:
    """Acquire an advisory POSIX ``flock`` on ``auth.lock`` (caller holds coordinator lock)."""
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


def _sync_session_locked(coordinator: _CodexAuthCoordinator, session: _CodexAuthSession) -> bool:
    """Persist rotated credentials from ``session`` if valid and matching the active source login.

    Caller MUST hold ``coordinator.lock``. Returns ``True`` if ``target_auth`` was updated.
    Only advances ``session.last_synced_bytes`` on success or terminal rejection so transient
    I/O or external partial-write errors remain retryable by the live watcher.
    """
    if not session.isolated_auth.is_file() or session.isolated_auth.is_symlink():
        return False
    try:
        updated_bytes = session.isolated_auth.read_bytes()
    except OSError:
        return False
    if updated_bytes == session.last_synced_bytes or not updated_bytes.strip():
        return False
    updated_obj = _parse_auth_dict(updated_bytes)
    if updated_obj is None:
        # Leave last_synced_bytes unchanged in case Codex is mid-write.
        return False
    if not _has_valid_codex_credentials(updated_obj, session.base_obj):
        session.last_synced_bytes = updated_bytes
        return False
    if session.base_obj is not None and _codex_auth_identity(updated_obj) != _codex_auth_identity(session.base_obj):
        session.last_synced_bytes = updated_bytes
        return False

    try:
        with _posix_auth_file_lock(session.target_auth.parent):
            # Refuse to recreate deleted credentials (logout) or chase a retargeted symlink.
            if not session.source_auth.is_file() or not session.target_auth.is_file():
                session.last_synced_bytes = updated_bytes
                return False
            if session.source_auth.resolve() != session.target_auth:
                session.last_synced_bytes = updated_bytes
                return False

            current_bytes = session.target_auth.read_bytes()
            if current_bytes != session.base_bytes:
                current_obj = _parse_auth_dict(current_bytes)
                if current_obj is None:
                    # External writer may be mid-write; retry on the next tick.
                    return False
                if session.base_obj is None:
                    session.last_synced_bytes = updated_bytes
                    return False
                if _codex_auth_identity(current_obj) != _codex_auth_identity(session.base_obj):
                    session.last_synced_bytes = updated_bytes
                    return False
                updated_ts = _parse_iso_timestamp(updated_obj.get("last_refresh"))
                current_ts = _parse_iso_timestamp(current_obj.get("last_refresh"))
                if updated_ts is None or current_ts is None or updated_ts <= current_ts:
                    session.last_synced_bytes = updated_bytes
                    return False

            fd, tmp_name = tempfile.mkstemp(prefix=".auth.", suffix=".tmp", dir=str(session.target_auth.parent))
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(updated_bytes)
                    fh.flush()
                if os.name != "nt":
                    os.chmod(tmp_path, 0o600)
                _atomic_replace_auth(tmp_path, session.target_auth)
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise

            session.disk_bytes = updated_bytes
            session.base_bytes = updated_bytes
            session.base_obj = updated_obj
            session.last_synced_bytes = updated_bytes
            coordinator.unpersisted_bytes = None
            coordinator.unpersisted_source_bytes = None
            _release_refresh_lease(session)
            coordinator.cond.notify_all()
            return True
    except OSError as exc:
        if os.name != "nt" and exc.errno in (errno.EROFS, errno.EACCES):
            # Read-only credential mount: keep rotated tokens in-memory for this process and warn,
            # preserving the actual on-disk anchor and monotonicity across concurrent/repeated rotations.
            try:
                if not session.source_auth.is_file() or not session.target_auth.is_file():
                    session.last_synced_bytes = updated_bytes
                    return False
                if session.source_auth.resolve() != session.target_auth:
                    session.last_synced_bytes = updated_bytes
                    return False
                disk_now = session.target_auth.read_bytes()
            except OSError:
                session.last_synced_bytes = updated_bytes
                return False

            if disk_now != session.disk_bytes:
                session.last_synced_bytes = updated_bytes
                return False

            if (
                coordinator.unpersisted_bytes is not None
                and coordinator.unpersisted_source_bytes == disk_now
                and coordinator.unpersisted_bytes != session.base_bytes
            ):
                existing_obj = _parse_auth_dict(coordinator.unpersisted_bytes)
                if existing_obj is not None:
                    if session.base_obj is None or _codex_auth_identity(existing_obj) != _codex_auth_identity(session.base_obj):
                        session.last_synced_bytes = updated_bytes
                        return False
                    updated_ts = _parse_iso_timestamp(updated_obj.get("last_refresh"))
                    existing_ts = _parse_iso_timestamp(existing_obj.get("last_refresh"))
                    if updated_ts is None or existing_ts is None or updated_ts <= existing_ts:
                        session.last_synced_bytes = updated_bytes
                        return False

            coordinator.unpersisted_bytes = updated_bytes
            coordinator.unpersisted_source_bytes = disk_now
            session.disk_bytes = disk_now
            session.base_bytes = updated_bytes
            session.base_obj = updated_obj
            session.last_synced_bytes = updated_bytes
            _release_refresh_lease(session)
            coordinator.cond.notify_all()
            warnings.warn(
                f"Could not persist rotated Codex auth.json to read-only path {session.target_auth}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
        return False


def _flush_active_sessions_locked(coordinator: _CodexAuthCoordinator) -> bool:
    """Flush any in-flight OAuth rotations for ``coordinator``. Caller holds ``coordinator.lock``."""
    updated = False
    for active in list(coordinator.sessions):
        if _sync_session_locked(coordinator, active):
            updated = True
    return updated


def _watch_isolated_auth(
    coordinator: _CodexAuthCoordinator,
    session: _CodexAuthSession,
    stop_event: threading.Event,
) -> None:
    """Poll ``session.isolated_auth`` so mid-call OAuth rotations become visible immediately."""
    while not stop_event.wait(_CODEX_AUTH_WATCH_INTERVAL_S):
        try:
            raw = session.isolated_auth.read_bytes()
        except OSError:
            continue
        if raw == session.last_synced_bytes:
            continue
        with coordinator.lock:
            _sync_session_locked(coordinator, session)


def _is_codex_auth_refresh_error(msg_lower: str) -> bool:
    return any(
        needle in msg_lower
        for needle in (
            "refresh token",
            "refresh_token",
            "already used",
            "token was revoked",
            "unauthorized",
            "401",
            "authentication",
        )
    )


def _wait_for_sibling_codex_auth_refresh(
    session: _CodexAuthSession | None,
    *,
    timeout_s: float = _CODEX_AUTH_SIBLING_WAIT_S,
) -> bool:
    """Wait briefly for a concurrent worker or OS process to finish rotating ``auth.json``."""
    if session is None:
        return False
    coordinator = _get_codex_auth_coordinator(session.target_auth)
    deadline = time.monotonic() + timeout_s
    with coordinator.cond:
        while True:
            _flush_active_sessions_locked(coordinator)
            try:
                if session.target_auth.is_file():
                    effective_bytes, _ = _effective_codex_auth_bytes(coordinator, session.target_auth)
                    if effective_bytes != session.initial_bytes:
                        return True
            except OSError:
                return False

            siblings = [
                s
                for s in coordinator.sessions
                if s is not session and s.initial_bytes == session.initial_bytes
            ]
            other_proc_active = _is_cross_process_worker_active(session.target_auth.parent)
            if not siblings and not other_proc_active:
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            coordinator.cond.wait(timeout=min(_CODEX_AUTH_WATCH_INTERVAL_S, remaining))


@contextmanager
def _isolated_codex_env(tmpdir: Path) -> Iterator[tuple[dict[str, str], _CodexAuthSession | None]]:
    """Provide an isolated ``CODEX_HOME`` with live cross-worker/process OAuth coordination.

    ``codex exec --ignore-user-config`` only skips ``$CODEX_HOME/config.toml``;
    Codex still loads ``$CODEX_HOME/AGENTS.md``, ``AGENTS.override.md``, hooks,
    rules, skills, and memories from ``CODEX_HOME``. Copying only ``auth.json``
    into a private per-call directory strips personal instructions and state
    while preserving file-based and API-key authentication. Active workers
    coordinate OAuth refresh rotations live across threads and POSIX processes
    so concurrent calls see rotated tokens before long generations finish,
    without overwriting replacement logins or recreating deleted credentials.
    When an existing ``CODEX_HOME`` has neither ``auth.json`` nor an API-key
    env var, ``CODEX_HOME`` is left unchanged so OS-keyring credentials (keyed
    by ``CODEX_HOME`` path) keep working.
    """
    env = dict(os.environ)
    raw_home = env.get("CODEX_HOME")
    source_home = Path(raw_home).expanduser() if raw_home else (Path.home() / ".codex")
    auth_file = source_home / "auth.json"
    has_api_key = bool(env.get("OPENAI_API_KEY") or env.get("CODEX_API_KEY"))

    coordinator: _CodexAuthCoordinator | None = None
    session: _CodexAuthSession | None = None
    stop_event: threading.Event | None = None
    watcher: threading.Thread | None = None

    try:
        if auth_file.is_file():
            isolated_home = tmpdir / "codex_home"
            isolated_home.mkdir(mode=0o700, exist_ok=True)
            isolated_auth = isolated_home / "auth.json"
            try:
                max_retarget_attempts = 3
                for retarget_attempt in range(max_retarget_attempts):
                    target_auth = auth_file.resolve()
                    coordinator = _get_codex_auth_coordinator(target_auth)
                    retargeted = False
                    lease_fd: int | None = None
                    active_fd: int | None = None
                    try:
                        with coordinator.cond:
                            _flush_active_sessions_locked(coordinator)
                            original_bytes, disk_bytes = _effective_codex_auth_bytes(coordinator, target_auth)
                            original_obj = _parse_auth_dict(original_bytes)

                            if (
                                retarget_attempt + 1 < max_retarget_attempts
                                and original_obj is not None
                                and _is_codex_auth_likely_expired(original_obj)
                            ):
                                deadline = time.monotonic() + _CODEX_AUTH_SIBLING_WAIT_S
                                while True:
                                    _flush_active_sessions_locked(coordinator)
                                    if not auth_file.is_file():
                                        raise FileNotFoundError(auth_file)
                                    if auth_file.resolve() != target_auth:
                                        retargeted = True
                                        break
                                    current_bytes, disk_bytes = _effective_codex_auth_bytes(coordinator, target_auth)
                                    if current_bytes != original_bytes:
                                        original_bytes = current_bytes
                                        original_obj = _parse_auth_dict(original_bytes)
                                        break
                                    siblings = [s for s in coordinator.sessions if s.initial_bytes == original_bytes]
                                    lease_busy = False
                                    if not siblings:
                                        lease_fd, lease_busy = _try_acquire_refresh_lease(target_auth.parent)
                                        if not lease_busy:
                                            # Re-read once after taking the lease in case the prior holder just flushed.
                                            latest_bytes, disk_bytes = _effective_codex_auth_bytes(
                                                coordinator, target_auth
                                            )
                                            if latest_bytes != original_bytes:
                                                _close_flock_fd(lease_fd)
                                                lease_fd = None
                                                original_bytes = latest_bytes
                                                original_obj = _parse_auth_dict(original_bytes)
                                            break
                                    remaining = deadline - time.monotonic()
                                    if remaining <= 0:
                                        break
                                    coordinator.cond.wait(timeout=min(_CODEX_AUTH_WATCH_INTERVAL_S, remaining))

                            if retargeted:
                                continue

                            active_fd = _try_acquire_active_presence_lock(target_auth.parent)
                            _write_private_bytes(isolated_auth, original_bytes)

                            session = _CodexAuthSession(
                                source_auth=auth_file,
                                target_auth=target_auth,
                                isolated_auth=isolated_auth,
                                initial_bytes=original_bytes,
                                disk_bytes=disk_bytes,
                                base_bytes=original_bytes,
                                base_obj=original_obj,
                                last_synced_bytes=original_bytes,
                                refresh_lease_fd=lease_fd,
                                active_lock_fd=active_fd,
                            )
                            lease_fd = None
                            active_fd = None
                            coordinator.sessions.append(session)
                    finally:
                        _close_flock_fd(lease_fd)
                        _close_flock_fd(active_fd)
                    break
            except FileNotFoundError:
                coordinator = None
                session = None
                env["CODEX_HOME"] = str(isolated_home)
            else:
                if session is not None and coordinator is not None:
                    stop_event = threading.Event()
                    t = threading.Thread(
                        target=_watch_isolated_auth,
                        args=(coordinator, session, stop_event),
                        name="p-accept-codex-auth-sync",
                        daemon=True,
                    )
                    t.start()
                    watcher = t
                env["CODEX_HOME"] = str(isolated_home)
        elif has_api_key or not source_home.exists():
            isolated_home = tmpdir / "codex_home"
            isolated_home.mkdir(mode=0o700, exist_ok=True)
            env["CODEX_HOME"] = str(isolated_home)

        yield env, session
    finally:
        if stop_event is not None:
            stop_event.set()
        if watcher is not None and watcher.is_alive():
            watcher.join(timeout=2.0)
        if session is not None and coordinator is not None:
            with coordinator.cond:
                _sync_session_locked(coordinator, session)
                _release_refresh_lease(session)
                _release_active_presence_lock(session)
                try:
                    coordinator.sessions.remove(session)
                except ValueError:
                    pass
                coordinator.cond.notify_all()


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
                auth_session: _CodexAuthSession | None = None
                try:
                    with _isolated_codex_env(tmp_root) as (env, auth_session):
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
                    has_out_file = out_file.exists()
                    raw_text = out_file.read_text(encoding="utf-8") if has_out_file else proc.stdout
                    if proc.returncode != 0 and (not has_out_file or not raw_text.strip()):
                        err_msg = proc.stderr[-600:].strip() or proc.stdout[-300:].strip()
                        raise RuntimeError(f"codex exec rc={proc.returncode}: {err_msg}")
                    try:
                        parsed = extract_json_object(raw_text)
                    except ValueError as parse_exc:
                        if proc.returncode != 0:
                            detail = proc.stderr[-600:].strip() or raw_text[-300:].strip()
                            raise RuntimeError(f"codex exec rc={proc.returncode}: {detail}") from parse_exc
                        raise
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
                    if attempt + 1 < retries and _is_codex_auth_refresh_error(msg_l):
                        if _wait_for_sibling_codex_auth_refresh(auth_session):
                            continue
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
                        encoding="utf-8",
                        errors="replace",
                        timeout=self.timeout,
                        check=False,
                    )
                    latency = time.perf_counter() - t0
                    if proc.returncode != 0:
                        detail = proc.stderr[-500:].strip() or proc.stdout[-500:].strip()
                        raise RuntimeError(f"claude rc={proc.returncode}: {detail}")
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
