"""Sandboxed POSIX, OCI, SSH, and isolated workspace executors for CBE v1."""

from __future__ import annotations

import json
import math
import os
import posixpath
import re
import shlex
import shutil
import signal
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cbe.contracts import (
    ContractError,
    IsolationViolationError,
    ReconcileRequiredError,
    UnverifiedExternalError,
)
from cbe.enums import ExecutionPurpose
from cbe.state.store import atomic_write_json

_DEFAULT_SAFE_PATH = "/usr/local/bin:/usr/bin:/bin"
_SAFE_INHERITED_ENV_KEYS = ("PATH", "LANG", "LC_ALL")
_OCI_FORCED_ENV_KEYS = frozenset(
    {"HOME", "PYTHONDONTWRITEBYTECODE", "TMPDIR", "PYTHONPYCACHEPREFIX", "XDG_CACHE_HOME"}
)
_HOST_STATE_DIR_NAME = ".frontiersci_host_state"
_QUANTILE_COUNT = 99
_OPERATION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@:-]{0,254}$")
_ALLOWED_DELIVERY_PROFILES = frozenset({"workspace-falsify"})
_ALLOWED_BRIDGE_ENV_KEYS = ("FRONTIERSCI_BIN", "FRONTIERSCI_LAB_SOCK")
_SYNCED_PROMOTION_REASONS = frozenset({"decisions_updated_only", "promoted", "promoted_forced"})
_STRICT_PROMOTION_REJECT_EXIT = 3
_POLL_INTERVAL_SECONDS = 0.05
_DRAIN_TIMEOUT_SECONDS = 2.0


@dataclass(frozen=True)
class JobSpec:
    """Immutable specification for one isolated subprocess, OCI, or SSH job."""

    operation_id: str
    command: tuple[str, ...]
    cwd: Path
    purpose: ExecutionPurpose
    timeout_seconds: float = 300.0
    env_overrides: Mapping[str, str] = field(default_factory=dict)
    external_tmp_dir: Path | None = None
    lease_generation: int = 1


@dataclass(frozen=True)
class JobExecutionResult:
    """Outcome snapshot returned by any concrete executor."""

    operation_id: str
    returncode: int
    stdout: str
    stderr: str
    elapsed_seconds: float
    timed_out: bool
    artifact_dir: Path | None = None
    promotion_rejected: bool = False


@dataclass(frozen=True)
class OciConfig:
    """Container runtime configuration for OCIExecutor."""

    image: str
    runtime_binary: str | None = None
    cpus: float | None = None
    memory: str | None = None


@dataclass(frozen=True)
class SshTargetConfig:
    """Remote SSH host and base directory configuration for SSHExecutor."""

    host: str
    remote_base_dir: str
    ssh_binary: str = "ssh"
    scp_binary: str = "scp"


@dataclass(frozen=True)
class WorkspaceRunResult:
    """Structured result of invoking a workspace's ./run_dev.sh guard."""

    job: JobExecutionResult
    promoted: bool
    strict_promotion_rejected: bool
    decisions_synced: bool
    dev_loss: float | None = None
    incumbent_dev_loss: float | None = None
    budget_fraction: float | None = None
    promotion_count: int | None = None
    reason: str | None = None
    raw_outcome: dict[str, Any] | None = None


def _validate_operation_id(operation_id: str) -> str:
    if not _OPERATION_ID_RE.match(operation_id) or ".." in operation_id:
        raise ContractError(f"Invalid operation_id {operation_id!r}.")
    return operation_id


def _validate_command(command: tuple[str, ...]) -> tuple[str, ...]:
    if not command or any(not isinstance(part, str) or not part for part in command):
        raise ContractError("Job command must be a non-empty tuple of non-empty strings.")
    return command


def _validate_positive_float(raw_value: float, field_name: str) -> float:
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        raise ContractError(f"{field_name} must be a finite positive number, got {raw_value!r}.")
    numeric = float(raw_value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ContractError(f"{field_name} must be a finite positive number, got {raw_value!r}.")
    return numeric


def _validate_lease_generation(generation: int) -> int:
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
        raise ContractError(f"lease_generation must be a positive integer, got {generation!r}.")
    return generation


def _validate_job_spec(spec: JobSpec) -> None:
    _validate_operation_id(spec.operation_id)
    _validate_command(spec.command)
    _validate_positive_float(spec.timeout_seconds, "timeout_seconds")
    _validate_lease_generation(spec.lease_generation)
    if not spec.cwd.is_dir():
        raise ContractError(f"Job working directory does not exist: {spec.cwd}")


def _assert_no_host_state_access(path: Path, label: str) -> Path:
    if _HOST_STATE_DIR_NAME in path.parts:
        raise IsolationViolationError(f"{label} must not reference {_HOST_STATE_DIR_NAME}: {path}")
    resolved = path.resolve()
    if _HOST_STATE_DIR_NAME in resolved.parts:
        raise IsolationViolationError(f"{label} must not resolve inside {_HOST_STATE_DIR_NAME}: {resolved}")
    return resolved


def _assert_outside_dir(candidate: Path, workspace_dir: Path, label: str) -> Path:
    resolved_candidate = candidate.resolve()
    resolved_workspace = workspace_dir.resolve()
    if resolved_candidate == resolved_workspace or resolved_candidate.is_relative_to(resolved_workspace):
        raise IsolationViolationError(
            f"{label} ({resolved_candidate}) must be outside workspace ({resolved_workspace})."
        )
    return resolved_candidate


def _validate_ssh_target(target: SshTargetConfig) -> None:
    if not _SAFE_HOST_RE.match(target.host):
        raise ContractError(f"Invalid SSH host {target.host!r}.")
    base = target.remote_base_dir
    if not base.startswith("/") or ".." in base.split("/") or "\x00" in base:
        raise ContractError(f"remote_base_dir must be a clean absolute POSIX path, got {base!r}.")


def _ensure_external_cache_dirs(external_tmp_dir: Path) -> None:
    for subdir in (external_tmp_dir, external_tmp_dir / "pycache", external_tmp_dir / "xdg_cache"):
        subdir.mkdir(parents=True, exist_ok=True)


def _apply_external_cache_env(env: dict[str, str], external_tmp_dir: Path) -> None:
    env["TMPDIR"] = str(external_tmp_dir)
    env["PYTHONPYCACHEPREFIX"] = str(external_tmp_dir / "pycache")
    env["XDG_CACHE_HOME"] = str(external_tmp_dir / "xdg_cache")


def _drain_terminated_process(proc: subprocess.Popen[str]) -> tuple[str, str]:
    try:
        return proc.communicate(timeout=_DRAIN_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        proc.kill()
        return proc.communicate(timeout=_DRAIN_TIMEOUT_SECONDS)


def _parse_probe_kv(stdout: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in stdout.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        parsed[key.strip()] = value.strip()
    return parsed


def _parse_dev_outcome_json(stdout: str) -> dict[str, Any]:
    stripped = stdout.strip()
    if not stripped:
        return {}
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    for line in reversed(stripped.splitlines()):
        candidate = line.strip()
        if not candidate.startswith("{"):
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return {}


def _optional_outcome_float(raw_val: Any) -> float | None:
    if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
        return None
    numeric = float(raw_val)
    return numeric if math.isfinite(numeric) else None


def _optional_outcome_int(raw_val: Any) -> int | None:
    if isinstance(raw_val, bool) or not isinstance(raw_val, int):
        return None
    return raw_val


def _collect_bridge_env(extra_env: Mapping[str, str] | None) -> dict[str, str]:
    merged: dict[str, str] = {}
    for key in _ALLOWED_BRIDGE_ENV_KEYS:
        if key in os.environ:
            merged[key] = os.environ[key]
    if extra_env is not None:
        for key in _ALLOWED_BRIDGE_ENV_KEYS:
            if key in extra_env:
                merged[key] = extra_env[key]
    return merged


def _build_remote_submit_script(op_dir: str, generation: int, command: tuple[str, ...]) -> str:
    quoted_op = shlex.quote(op_dir)
    quoted_out = shlex.quote(posixpath.join(op_dir, "out"))
    quoted_tmp = shlex.quote(posixpath.join(op_dir, "tmp"))
    quoted_gen_file = shlex.quote(posixpath.join(op_dir, "lease.gen"))
    quoted_exit_file = shlex.quote(posixpath.join(op_dir, "exit_code"))
    quoted_cmd = " ".join(shlex.quote(part) for part in command)
    gen_str = shlex.quote(str(generation))
    return (
        f"set -eu; mkdir -p {quoted_out} {quoted_tmp}; "
        f'if [ -f {quoted_gen_file} ] && [ "$(cat {quoted_gen_file})" != {gen_str} ]; then '
        'echo "lease_generation_mismatch" >&2; exit 75; fi; '
        f"printf '%s\\n' {gen_str} > {quoted_gen_file}; "
        f"cd {quoted_out}; "
        f"export PYTHONDONTWRITEBYTECODE=1 TMPDIR={quoted_tmp} "
        f"PYTHONPYCACHEPREFIX={quoted_tmp}/pycache XDG_CACHE_HOME={quoted_tmp}/xdg_cache; "
        f"set +e; {quoted_cmd}; rc=$?; set -e; "
        f"printf '%s\\n' \"$rc\" > {quoted_exit_file}; exit \"$rc\""
    )


def _build_remote_lookup_script(op_dir: str) -> str:
    quoted_op = shlex.quote(op_dir)
    quoted_gen = shlex.quote(posixpath.join(op_dir, "lease.gen"))
    quoted_exit = shlex.quote(posixpath.join(op_dir, "exit_code"))
    return (
        f"if [ ! -d {quoted_op} ]; then printf 'exists=0\\n'; exit 0; fi; "
        "printf 'exists=1\\n'; "
        f"if [ -f {quoted_gen} ]; then printf 'lease_gen=%s\\n' \"$(cat {quoted_gen})\"; fi; "
        f"if [ -f {quoted_exit} ]; then printf 'exit_code=%s\\n' \"$(cat {quoted_exit})\"; fi"
    )


def _is_group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        # macOS raises EPERM on killpg(0) when only an unreaped zombie remains after SIGTERM.
        return False


class PosixSubprocessBase:
    """Shared POSIX process-group execution, timeout, and clean-environment helper."""

    def __init__(self, grace_seconds: float = 5.0) -> None:
        self.grace_seconds = _validate_positive_float(grace_seconds, "grace_seconds")

    def build_clean_env(self, spec: JobSpec) -> dict[str, str]:
        """Build a minimal environment isolating Python bytecode and caches outside cwd."""
        env: dict[str, str] = {}
        for key in _SAFE_INHERITED_ENV_KEYS:
            if key in os.environ:
                env[key] = os.environ[key]
        env.setdefault("PATH", _DEFAULT_SAFE_PATH)
        env.update(spec.env_overrides)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if spec.external_tmp_dir is not None:
            resolved_tmp = _assert_outside_dir(spec.external_tmp_dir, spec.cwd, "external_tmp_dir")
            _apply_external_cache_env(env, resolved_tmp)
        return env

    def terminate_process_group(self, pgid: int, grace_seconds: float | None = None) -> None:
        """Send SIGTERM to -pgid, wait up to grace_seconds, then escalate to SIGKILL."""
        if isinstance(pgid, bool) or pgid <= 0:
            raise ContractError(f"Invalid process group id: {pgid!r}.")
        wait_limit = self.grace_seconds if grace_seconds is None else _validate_positive_float(grace_seconds, "grace_seconds")
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return
        deadline = time.monotonic() + wait_limit
        while time.monotonic() < deadline:
            if not _is_group_alive(pgid):
                return
            time.sleep(_POLL_INTERVAL_SECONDS)
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            return

    def _wait_with_controls(
        self,
        proc: subprocess.Popen[str],
        timeout_seconds: float,
        cancel_check: Callable[[], bool] | None,
    ) -> tuple[str, str, bool]:
        deadline = time.monotonic() + timeout_seconds
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                self.terminate_process_group(proc.pid)
                stdout, stderr = _drain_terminated_process(proc)
                return stdout, stderr, True
            if cancel_check is not None and cancel_check():
                self.terminate_process_group(proc.pid)
                stdout, stderr = _drain_terminated_process(proc)
                return stdout, stderr, False
            try:
                stdout, stderr = proc.communicate(timeout=min(_POLL_INTERVAL_SECONDS, remaining))
                return stdout, stderr, False
            except subprocess.TimeoutExpired:
                continue

    def run_subprocess(
        self,
        spec: JobSpec,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> JobExecutionResult:
        """Execute spec in a new POSIX session with shell=False and group cleanup."""
        _validate_job_spec(spec)
        env = self.build_clean_env(spec)
        if spec.external_tmp_dir is not None:
            _ensure_external_cache_dirs(spec.external_tmp_dir.resolve())
        started = time.monotonic()
        proc = subprocess.Popen(
            list(spec.command),
            cwd=str(spec.cwd),
            env=env,
            shell=False,
            start_new_session=True,
            close_fds=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        stdout, stderr, timed_out = self._wait_with_controls(proc, spec.timeout_seconds, cancel_check)
        elapsed = time.monotonic() - started
        return JobExecutionResult(
            operation_id=spec.operation_id,
            returncode=int(proc.returncode if proc.returncode is not None else -1),
            stdout=stdout,
            stderr=stderr,
            elapsed_seconds=elapsed,
            timed_out=timed_out,
        )


class LocalSandboxExecutor(PosixSubprocessBase):
    """Explicit trusted local subprocess executor for hosts without Docker/Podman."""

    def __init__(self, venv_bin_dir: Path | None = None, grace_seconds: float = 5.0) -> None:
        super().__init__(grace_seconds=grace_seconds)
        self.venv_bin_dir = venv_bin_dir

    def _inject_venv_path(self, spec: JobSpec) -> JobSpec:
        if self.venv_bin_dir is None:
            return spec
        base_path = spec.env_overrides.get("PATH", os.environ.get("PATH", _DEFAULT_SAFE_PATH))
        merged = dict(spec.env_overrides)
        merged["PATH"] = f"{self.venv_bin_dir}{os.pathsep}{base_path}"
        return replace(spec, env_overrides=merged)

    def execute(
        self,
        spec: JobSpec,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> JobExecutionResult:
        """Run a job locally with optional venv bin injection and group cleanup."""
        _validate_job_spec(spec)
        return self.run_subprocess(self._inject_venv_path(spec), cancel_check=cancel_check)


class OCIExecutor(PosixSubprocessBase):
    """Network-isolated Docker/Podman container executor; never mounts host $HOME."""

    def __init__(self, config: OciConfig, grace_seconds: float = 5.0) -> None:
        super().__init__(grace_seconds=grace_seconds)
        if not config.image.strip():
            raise ContractError("OciConfig.image must be non-empty.")
        self.config = config

    def detect_runtime(self) -> str:
        """Return resolved docker/podman executable, failing loudly if absent."""
        candidates = (self.config.runtime_binary,) if self.config.runtime_binary else ("docker", "podman")
        for candidate in candidates:
            resolved = shutil.which(candidate)
            if resolved:
                return resolved
        raise UnverifiedExternalError(
            "Neither docker nor podman is available on PATH; select LocalSandboxExecutor explicitly."
        )

    def _append_mount_flags(self, args: list[str], spec: JobSpec) -> None:
        home_dir = Path.home().resolve()
        cwd_resolved = spec.cwd.resolve()
        if home_dir.is_relative_to(cwd_resolved):
            raise IsolationViolationError(f"OCIExecutor refuses to mount host $HOME ({home_dir}).")
        args.extend(["-v", f"{cwd_resolved}:/work:rw"])
        if spec.external_tmp_dir is not None:
            tmp_resolved = _assert_outside_dir(spec.external_tmp_dir, cwd_resolved, "external_tmp_dir")
            if home_dir.is_relative_to(tmp_resolved):
                raise IsolationViolationError(f"OCIExecutor refuses to mount host $HOME ({home_dir}).")
            args.extend(["-v", f"{tmp_resolved}:/ext_tmp:rw"])
        else:
            args.extend(["--tmpfs", "/tmp:rw,noexec,nosuid"])

    def _append_resource_flags(self, args: list[str], spec: JobSpec) -> None:
        if self.config.cpus is not None:
            args.extend(["--cpus", str(_validate_positive_float(self.config.cpus, "cpus"))])
        if self.config.memory is not None:
            args.extend(["--memory", self.config.memory])
        for key, val in sorted(spec.env_overrides.items()):
            if key in _OCI_FORCED_ENV_KEYS:
                continue
            args.extend(["-e", f"{key}={val}"])
        args.extend(["-e", "PYTHONDONTWRITEBYTECODE=1"])
        if spec.external_tmp_dir is not None:
            args.extend(["-e", "TMPDIR=/ext_tmp", "-e", "PYTHONPYCACHEPREFIX=/ext_tmp/pycache", "-e", "XDG_CACHE_HOME=/ext_tmp/xdg_cache"])

    def build_oci_command(self, spec: JobSpec) -> list[str]:
        """Build a hardened docker/podman run argv for spec."""
        _validate_job_spec(spec)
        runtime = self.detect_runtime()
        args = [runtime, "run", "--rm", "--network=none", "--read-only"]
        self._append_mount_flags(args, spec)
        self._append_resource_flags(args, spec)
        args.extend(["-w", "/work", self.config.image, *spec.command])
        return args

    def execute(
        self,
        spec: JobSpec,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> JobExecutionResult:
        """Execute spec inside an isolated OCI container without silent local fallback."""
        oci_cmd = tuple(self.build_oci_command(spec))
        return self.run_subprocess(replace(spec, command=oci_cmd), cancel_check=cancel_check)


class SSHExecutor(PosixSubprocessBase):
    """Lease-fenced SSH executor isolating each operation under <base>/<operation_id>/."""

    def __init__(self, target: SshTargetConfig, grace_seconds: float = 5.0) -> None:
        super().__init__(grace_seconds=grace_seconds)
        _validate_ssh_target(target)
        self.target = target

    def remote_operation_dir(self, operation_id: str) -> str:
        """Return canonical remote operation directory path for operation_id."""
        safe_op = _validate_operation_id(operation_id)
        return posixpath.join(self.target.remote_base_dir.rstrip("/"), safe_op)

    def build_ssh_submit_command(self, spec: JobSpec) -> list[str]:
        """Build an idempotent, lease-fenced SSH submission argv."""
        _validate_operation_id(spec.operation_id)
        _validate_command(spec.command)
        _validate_positive_float(spec.timeout_seconds, "timeout_seconds")
        _validate_lease_generation(spec.lease_generation)
        op_dir = self.remote_operation_dir(spec.operation_id)
        remote_script = _build_remote_submit_script(op_dir, spec.lease_generation, spec.command)
        return [self.target.ssh_binary, "-o", "BatchMode=yes", "--", self.target.host, remote_script]

    def lookup_remote_operation(self, operation_id: str, expected_generation: int) -> dict[str, Any]:
        """Inspect remote status and verify lease.gen matches expected_generation before retry/pull."""
        safe_op = _validate_operation_id(operation_id)
        _validate_lease_generation(expected_generation)
        op_dir = self.remote_operation_dir(safe_op)
        cmd = (
            self.target.ssh_binary,
            "-o",
            "BatchMode=yes",
            "--",
            self.target.host,
            _build_remote_lookup_script(op_dir),
        )
        probe_spec = JobSpec(
            operation_id=f"lookup-{safe_op}",
            command=cmd,
            cwd=Path.cwd(),
            purpose=ExecutionPurpose.DEBUG,
            timeout_seconds=30.0,
            lease_generation=expected_generation,
        )
        probe_result = self.run_subprocess(probe_spec)
        if probe_result.timed_out or probe_result.returncode != 0:
            raise ReconcileRequiredError(
                f"Remote status lookup failed for {safe_op} (rc={probe_result.returncode}, timed_out={probe_result.timed_out})."
            )
        return self._interpret_lookup_output(safe_op, expected_generation, op_dir, probe_result.stdout)

    def _parse_remote_exit_code(self, operation_id: str, raw_exit: str) -> int:
        try:
            return int(raw_exit)
        except ValueError as exc:
            raise ReconcileRequiredError(
                f"Corrupt remote exit_code for {operation_id}: {raw_exit!r}."
            ) from exc

    def _interpret_lookup_output(self, operation_id: str, expected_generation: int, op_dir: str, stdout: str) -> dict[str, Any]:
        fields = _parse_probe_kv(stdout)
        out_dir = posixpath.join(op_dir, "out")
        base: dict[str, Any] = {"operation_id": operation_id, "expected_generation": expected_generation, "out_dir": out_dir}
        if fields.get("exists") != "1":
            return {**base, "exists": False, "status": "absent", "lease_generation": None}
        raw_gen = fields.get("lease_gen", "")
        if raw_gen != str(expected_generation):
            raise ReconcileRequiredError(
                f"Remote lease.gen mismatch for {operation_id}: remote={raw_gen!r} != expected={expected_generation}."
            )
        raw_exit = fields.get("exit_code")
        if raw_exit is None or raw_exit == "":
            return {**base, "exists": True, "status": "running", "lease_generation": expected_generation}
        return {**base, "exists": True, "status": "completed", "lease_generation": expected_generation, "returncode": self._parse_remote_exit_code(operation_id, raw_exit)}

    def execute(
        self,
        spec: JobSpec,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> JobExecutionResult:
        """Submit spec over SSH into an isolated remote operation directory."""
        ssh_cmd = tuple(self.build_ssh_submit_command(spec))
        return self.run_subprocess(replace(spec, command=ssh_cmd), cancel_check=cancel_check)


class PosixWorkspaceExecutor(PosixSubprocessBase):
    """Isolated POSIX workspace executor enforcing tree-diff and host-state isolation."""

    def __init__(
        self,
        run_dir: Path,
        external_tmp_dir: Path | None = None,
        grace_seconds: float = 5.0,
    ) -> None:
        super().__init__(grace_seconds=grace_seconds)
        self.run_dir = _assert_no_host_state_access(run_dir, "run_dir")
        raw_tmp = self.run_dir / "tmp" if external_tmp_dir is None else external_tmp_dir
        self.external_tmp_dir = _assert_no_host_state_access(raw_tmp, "external_tmp_dir")
        self.world_presets_dir = self.run_dir / "world_presets"

    def _validate_workspace_boundaries(self, workspace_dir: Path) -> Path:
        resolved_ws = _assert_no_host_state_access(workspace_dir, "workspace_dir")
        if not resolved_ws.is_dir():
            raise ContractError(f"Workspace directory does not exist: {resolved_ws}")
        _assert_outside_dir(self.run_dir, resolved_ws, "run_dir")
        _assert_outside_dir(self.external_tmp_dir, resolved_ws, "external_tmp_dir")
        return resolved_ws

    # clean-code-guard exception: caller contract requires this exact keyword signature;
    # revisit trigger: replace flags with a frozen DevRunRequest DTO if options grow.
    def run_dev(
        self,
        workspace_dir: Path,
        operation_id: str,
        *,
        promote: bool = False,
        strict_promotion: bool = False,
        final: bool = False,
        timeout_seconds: float = 300.0,
        extra_env: Mapping[str, str] | None = None,
    ) -> WorkspaceRunResult:
        """Run ./run_dev.sh with isolated per-world presets, bridge allowlist, and exit-3 handling."""
        resolved_ws = self._validate_workspace_boundaries(workspace_dir)
        run_dev_script = resolved_ws / "run_dev.sh"
        if not run_dev_script.is_file():
            raise ContractError(f"Missing run_dev.sh in workspace: {resolved_ws}")
        self.world_presets_dir.mkdir(parents=True, exist_ok=True)
        cmd = ["./run_dev.sh"]
        if promote:
            cmd.append("--promote")
        if strict_promotion:
            cmd.append("--strict-promotion")
        if final:
            cmd.append("--final")
        env_overrides = _collect_bridge_env(extra_env)
        env_overrides["P_ACCEPT_PRESETS_DIR"] = str(self.world_presets_dir)
        spec = JobSpec(
            operation_id=operation_id,
            command=tuple(cmd),
            cwd=resolved_ws,
            purpose=ExecutionPurpose.PRIMARY,
            timeout_seconds=timeout_seconds,
            env_overrides=env_overrides,
            external_tmp_dir=self.external_tmp_dir,
        )
        job = self.run_subprocess(spec)
        return self._build_workspace_run_result(job, strict_promotion=strict_promotion)

    def _build_workspace_run_result(
        self,
        job: JobExecutionResult,
        *,
        strict_promotion: bool,
    ) -> WorkspaceRunResult:
        outcome = _parse_dev_outcome_json(job.stdout)
        promoted = bool(outcome.get("promoted", False))
        raw_reason = outcome.get("reason")
        reason_str = str(raw_reason) if raw_reason is not None else None
        strict_rejected = strict_promotion and job.returncode == _STRICT_PROMOTION_REJECT_EXIT
        decisions_synced = promoted and (reason_str or "") in _SYNCED_PROMOTION_REASONS
        updated_job = replace(job, promotion_rejected=strict_rejected)
        return WorkspaceRunResult(
            job=updated_job,
            promoted=promoted,
            strict_promotion_rejected=strict_rejected,
            decisions_synced=decisions_synced,
            dev_loss=_optional_outcome_float(outcome.get("dev_loss")),
            incumbent_dev_loss=_optional_outcome_float(outcome.get("incumbent_dev_loss")),
            budget_fraction=_optional_outcome_float(outcome.get("budget_fraction")),
            promotion_count=_optional_outcome_int(outcome.get("promotion_count")),
            reason=reason_str,
            raw_outcome=outcome if outcome else None,
        )

    def validate_predict_regime_quantiles(self, values: Sequence[float]) -> None:
        """Strictly validate 99 finite, monotonically non-decreasing quantiles without clamping."""
        if isinstance(values, (str, bytes)):
            raise ContractError("predict_regime quantiles must be a sequence of numbers, not text/bytes.")
        if len(values) != _QUANTILE_COUNT:
            raise ContractError(f"Expected exactly {_QUANTILE_COUNT} quantiles, got {len(values)}.")
        prev: float | None = None
        for idx, raw_pt in enumerate(values):
            if isinstance(raw_pt, bool) or not isinstance(raw_pt, (int, float)):
                raise ContractError(f"Quantile[{idx}] must be a real number, got {raw_pt!r}.")
            numeric = float(raw_pt)
            if not math.isfinite(numeric):
                raise ContractError(f"Quantile[{idx}] must be finite, got {raw_pt!r}.")
            if prev is not None and numeric < prev:
                raise ContractError(f"Quantiles must be monotonically non-decreasing at index {idx}: {numeric} < {prev}.")
            prev = numeric

    # clean-code-guard exception: caller contract requires this exact keyword signature;
    # revisit trigger: wrap receipt metadata in a frozen DeliveryReceiptRequest DTO.
    def write_workspace_delivery_receipt(
        self,
        run_dir: Path,
        workspace_dir: Path,
        *,
        profile: str,
        promoted: bool,
        budget_summary: Mapping[str, Any],
    ) -> Path:
        """Persist an honest non-sealed workspace_delivery_receipt.json outside workspace_dir."""
        if profile not in _ALLOWED_DELIVERY_PROFILES:
            raise ContractError(f"Unsupported workspace delivery profile {profile!r}.")
        safe_run_dir = _assert_no_host_state_access(run_dir, "run_dir")
        safe_ws_dir = _assert_no_host_state_access(workspace_dir, "workspace_dir")
        _assert_outside_dir(safe_run_dir, safe_ws_dir, "run_dir")
        receipt_path = safe_run_dir / "workspace_delivery_receipt.json"
        payload = {
            "schema_version": "cbe.workspace_delivery_receipt.v1",
            "profile": profile,
            "terminal_state": "WORKSPACE_DELIVERED",
            "sealed_eval_completed": False,
            "workspace_dir": str(safe_ws_dir),
            "promoted": promoted,
            "budget_summary": dict(budget_summary),
            "written_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write_json(receipt_path, payload)
        return receipt_path
