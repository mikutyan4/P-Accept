"""Tests for PosixSubprocessBase, LocalSandbox, OCI, SSH, and PosixWorkspace executors."""

from __future__ import annotations

import json
import math
import os
import stat
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from cbe.contracts import (
    ContractError,
    IsolationViolationError,
    ReconcileRequiredError,
    UnverifiedExternalError,
)
from cbe.enums import ExecutionPurpose
from cbe.runtime.executors import (
    JobExecutionResult,
    JobSpec,
    LocalSandboxExecutor,
    OCIExecutor,
    OciConfig,
    PosixSubprocessBase,
    PosixWorkspaceExecutor,
    SSHExecutor,
    SshTargetConfig,
)


def _write_executable(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
    return path


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def test_clean_env_isolates_bytecode_and_caches_outside_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    ext_tmp = tmp_path / "ext_tmp"
    workspace.mkdir()
    executor = PosixSubprocessBase()
    spec = JobSpec(
        operation_id="op-env-1",
        command=(sys.executable, "-c", "print('ok')"),
        cwd=workspace,
        purpose=ExecutionPurpose.PRIMARY,
        external_tmp_dir=ext_tmp,
        env_overrides={"CUSTOM_FLAG": "1", "PYTHONDONTWRITEBYTECODE": "0"},
    )
    with patch.dict(os.environ, {"SECRET_TOKEN": "should-not-leak"}, clear=False):
        env = executor.build_clean_env(spec)
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["TMPDIR"] == str(ext_tmp.resolve())
    assert env["PYTHONPYCACHEPREFIX"] == str(ext_tmp.resolve() / "pycache")
    assert env["XDG_CACHE_HOME"] == str(ext_tmp.resolve() / "xdg_cache")
    assert env["CUSTOM_FLAG"] == "1"
    assert "SECRET_TOKEN" not in env
    assert "HOME" not in env


def test_clean_env_rejects_external_tmp_inside_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    bad_tmp = workspace / "nested_tmp"
    bad_tmp.mkdir(parents=True)
    executor = PosixSubprocessBase()
    spec = JobSpec(
        operation_id="op-env-bad",
        command=("true",),
        cwd=workspace,
        purpose=ExecutionPurpose.DEBUG,
        external_tmp_dir=bad_tmp,
    )
    with pytest.raises(IsolationViolationError, match="outside workspace"):
        executor.build_clean_env(spec)


def test_subprocess_timeout_terminates_entire_process_group(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    ext_tmp = tmp_path / "ext_tmp"
    workspace.mkdir()
    pid_file = tmp_path / "child.pid"
    executor = PosixSubprocessBase(grace_seconds=0.3)
    script = (
        f"sleep 30 & echo $! > {pid_file}; "
        "wait"
    )
    spec = JobSpec(
        operation_id="op-timeout-pg",
        command=("bash", "-c", script),
        cwd=workspace,
        purpose=ExecutionPurpose.PRIMARY,
        timeout_seconds=0.4,
        external_tmp_dir=ext_tmp,
    )
    result = executor.run_subprocess(spec)
    assert result.timed_out is True
    assert result.returncode != 0
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline and _pid_exists(child_pid):
        time.sleep(0.05)
    assert not _pid_exists(child_pid)


def test_local_sandbox_executor_runs_command_and_supports_cancel(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    ext_tmp = tmp_path / "ext_tmp"
    workspace.mkdir()
    executor = LocalSandboxExecutor(grace_seconds=0.3)
    spec = JobSpec(
        operation_id="op-local-ok",
        command=(sys.executable, "-c", "import os; print(os.environ['PYTHONDONTWRITEBYTECODE'])"),
        cwd=workspace,
        purpose=ExecutionPurpose.PRIMARY,
        external_tmp_dir=ext_tmp,
    )
    ok_res = executor.execute(spec)
    assert ok_res.returncode == 0
    assert ok_res.timed_out is False
    assert ok_res.stdout.strip() == "1"

    started = time.monotonic()
    cancel_spec = JobSpec(
        operation_id="op-local-cancel",
        command=("sleep", "20"),
        cwd=workspace,
        purpose=ExecutionPurpose.DEBUG,
        timeout_seconds=10.0,
    )
    cancelled = executor.execute(cancel_spec, cancel_check=lambda: time.monotonic() - started > 0.15)
    assert cancelled.timed_out is False
    assert cancelled.returncode != 0
    assert cancelled.elapsed_seconds < 5.0


def test_oci_executor_builds_hardened_command_and_fails_without_runtime(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    ext_tmp = tmp_path / "ext_tmp"
    workspace.mkdir()
    ext_tmp.mkdir()
    executor = OCIExecutor(OciConfig(image="python:3.12-slim", cpus=2.0, memory="4g"))
    spec = JobSpec(
        operation_id="op-oci-1",
        command=("python3", "-m", "pytest"),
        cwd=workspace,
        purpose=ExecutionPurpose.SCALE_UP,
        external_tmp_dir=ext_tmp,
        env_overrides={"HOME": "/should/skip", "MODE": "eval"},
    )
    with patch("cbe.runtime.executors.shutil.which", return_value="/usr/local/bin/docker"):
        cmd = executor.build_oci_command(spec)
    assert cmd[:5] == ["/usr/local/bin/docker", "run", "--rm", "--network=none", "--read-only"]
    assert f"{workspace.resolve()}:/work:rw" in cmd
    assert f"{ext_tmp.resolve()}:/ext_tmp:rw" in cmd
    assert "--cpus" in cmd and "2.0" in cmd
    assert "--memory" in cmd and "4g" in cmd
    assert "HOME=/should/skip" not in cmd
    assert "MODE=eval" in cmd
    assert str(Path.home().resolve()) not in " ".join(cmd)

    with patch("cbe.runtime.executors.shutil.which", return_value=None):
        with pytest.raises(UnverifiedExternalError, match="LocalSandboxExecutor"):
            executor.build_oci_command(spec)


def test_oci_executor_refuses_to_mount_host_home(tmp_path: Path) -> None:
    executor = OCIExecutor(OciConfig(image="python:3.12-slim"))
    home_dir = Path.home().resolve()
    parent_of_home = home_dir.parent
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with patch("cbe.runtime.executors.shutil.which", return_value="/usr/local/bin/podman"):
        for bad_cwd in (home_dir, parent_of_home):
            spec = JobSpec(operation_id="op-oci-home", command=("true",), cwd=bad_cwd, purpose=ExecutionPurpose.DEBUG)
            with pytest.raises(IsolationViolationError, match="HOME"):
                executor.build_oci_command(spec)
        bad_tmp_spec = JobSpec(
            operation_id="op-oci-home-tmp", command=("true",), cwd=workspace,
            purpose=ExecutionPurpose.DEBUG, external_tmp_dir=parent_of_home,
        )
        with pytest.raises(IsolationViolationError, match="HOME"):
            executor.build_oci_command(bad_tmp_spec)


def test_oci_executor_blocks_env_override_of_isolation_keys(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    ext_tmp = tmp_path / "ext_tmp"
    workspace.mkdir()
    ext_tmp.mkdir()
    executor = OCIExecutor(OciConfig(image="python:3.12-slim"))
    overrides = {
        "PYTHONDONTWRITEBYTECODE": "0",
        "TMPDIR": "/evil/tmp",
        "PYTHONPYCACHEPREFIX": "/evil/pycache",
        "XDG_CACHE_HOME": "/evil/cache",
        "HOME": "/evil/home",
        "SAFE_KEY": "ok",
    }
    spec = JobSpec(
        operation_id="op-oci-env", command=("true",), cwd=workspace,
        purpose=ExecutionPurpose.DEBUG, external_tmp_dir=ext_tmp, env_overrides=overrides,
    )
    with patch("cbe.runtime.executors.shutil.which", return_value="/usr/local/bin/docker"):
        cmd = executor.build_oci_command(spec)
    env_entries = [cmd[idx + 1] for idx, tok in enumerate(cmd) if tok == "-e"]
    assert "SAFE_KEY=ok" in env_entries
    assert "PYTHONDONTWRITEBYTECODE=0" not in env_entries
    assert "TMPDIR=/evil/tmp" not in env_entries
    assert "PYTHONPYCACHEPREFIX=/evil/pycache" not in env_entries
    assert "XDG_CACHE_HOME=/evil/cache" not in env_entries
    assert "HOME=/evil/home" not in env_entries
    assert env_entries[-4:] == [
        "PYTHONDONTWRITEBYTECODE=1",
        "TMPDIR=/ext_tmp",
        "PYTHONPYCACHEPREFIX=/ext_tmp/pycache",
        "XDG_CACHE_HOME=/ext_tmp/xdg_cache",
    ]


def test_ssh_executor_submit_fencing_and_lookup_generation_check(tmp_path: Path) -> None:
    target = SshTargetConfig(host="worker@lab.internal", remote_base_dir="/scratch/cbe_jobs")
    executor = SSHExecutor(target)
    spec = JobSpec(
        operation_id="op-remote-7",
        command=("python3", "train.py", "--seed", "42"),
        cwd=tmp_path,
        purpose=ExecutionPurpose.SCALE_UP,
        lease_generation=3,
    )
    cmd = executor.build_ssh_submit_command(spec)
    assert cmd[:4] == ["ssh", "-o", "BatchMode=yes", "--"]
    assert cmd[4] == "worker@lab.internal"
    remote_script = cmd[5]
    assert "/scratch/cbe_jobs/op-remote-7/out" in remote_script
    assert "/scratch/cbe_jobs/op-remote-7/lease.gen" in remote_script
    assert "lease_generation_mismatch" in remote_script
    assert "3" in remote_script

    ok_probe = JobExecutionResult(
        operation_id="lookup-op-remote-7",
        returncode=0,
        stdout="exists=1\nlease_gen=3\nexit_code=0\n",
        stderr="",
        elapsed_seconds=0.02,
        timed_out=False,
    )
    with patch.object(executor, "run_subprocess", return_value=ok_probe):
        status = executor.lookup_remote_operation("op-remote-7", expected_generation=3)
    assert status["status"] == "completed"
    assert status["returncode"] == 0
    assert status["out_dir"] == "/scratch/cbe_jobs/op-remote-7/out"

    stale_probe = JobExecutionResult(
        operation_id="lookup-op-remote-7",
        returncode=0,
        stdout="exists=1\nlease_gen=2\nexit_code=0\n",
        stderr="",
        elapsed_seconds=0.02,
        timed_out=False,
    )
    with patch.object(executor, "run_subprocess", return_value=stale_probe):
        with pytest.raises(ReconcileRequiredError, match="lease.gen mismatch"):
            executor.lookup_remote_operation("op-remote-7", expected_generation=3)

    corrupt_exit_probe = JobExecutionResult(
        operation_id="lookup-op-remote-7",
        returncode=0,
        stdout="exists=1\nlease_gen=3\nexit_code=not_an_int\n",
        stderr="",
        elapsed_seconds=0.02,
        timed_out=False,
    )
    with patch.object(executor, "run_subprocess", return_value=corrupt_exit_probe):
        with pytest.raises(ReconcileRequiredError, match="Corrupt remote exit_code"):
            executor.lookup_remote_operation("op-remote-7", expected_generation=3)


def test_workspace_executor_rejects_run_dir_inside_workspace_and_host_state(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    _write_executable(workspace / "run_dev.sh", "#!/usr/bin/env bash\necho '{\"promoted\": true, \"reason\": \"promoted\"}'\n")

    nested_exec = PosixWorkspaceExecutor(run_dir=workspace / "nested_run")
    with pytest.raises(IsolationViolationError, match="outside workspace"):
        nested_exec.run_dev(workspace, "op-bad-nested")

    with pytest.raises(IsolationViolationError, match=".frontiersci_host_state"):
        PosixWorkspaceExecutor(run_dir=tmp_path / ".frontiersci_host_state" / "leak")

    ok_exec = PosixWorkspaceExecutor(run_dir=tmp_path / "ext_run")
    with pytest.raises(IsolationViolationError, match=".frontiersci_host_state"):
        ok_exec.run_dev(tmp_path / ".frontiersci_host_state" / "ws", "op-bad-host")


def test_workspace_executor_run_dev_modes_and_presets_isolation(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    ext_run = tmp_path / "ext_run"
    workspace.mkdir()
    _write_executable(
        workspace / "run_dev.sh",
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "printf '%s\\n' \"$P_ACCEPT_PRESETS_DIR\" > presets_seen.txt\n"
        "if [[ \"$*\" == *\"--promote\"* ]]; then\n"
        "  echo '{\"promoted\": true, \"reason\": \"promoted_forced\"}'\n"
        "  exit 0\n"
        "fi\n"
        "if [[ \"$*\" == *\"--strict-promotion\"* ]]; then\n"
        "  echo '{\"promoted\": false, \"reason\": \"retained_incumbent_worse_dev_loss\"}'\n"
        "  exit 3\n"
        "fi\n"
        "echo '{\"promoted\": true, \"reason\": \"decisions_updated_only\"}'\n",
    )
    executor = PosixWorkspaceExecutor(run_dir=ext_run)

    strict_res = executor.run_dev(workspace, "op-strict-reject", strict_promotion=True)
    assert strict_res.job.returncode == 3
    assert strict_res.job.promotion_rejected is True
    assert strict_res.strict_promotion_rejected is True
    assert strict_res.promoted is False
    assert strict_res.decisions_synced is False
    assert (workspace / "presets_seen.txt").read_text(encoding="utf-8").strip() == str(ext_run.resolve() / "world_presets")

    promote_res = executor.run_dev(workspace, "op-causal-shift", promote=True)
    assert promote_res.job.returncode == 0
    assert promote_res.promoted is True
    assert promote_res.strict_promotion_rejected is False
    assert promote_res.decisions_synced is True


def test_workspace_executor_validates_99_quantiles_without_clamping(tmp_path: Path) -> None:
    executor = PosixWorkspaceExecutor(run_dir=tmp_path / "ext_run")
    valid = [idx * 0.1 for idx in range(99)]
    executor.validate_predict_regime_quantiles(valid)

    with pytest.raises(ContractError, match="exactly 99"):
        executor.validate_predict_regime_quantiles(valid[:98])

    non_monotonic = list(valid)
    non_monotonic[10] = 0.0
    with pytest.raises(ContractError, match="monotonically"):
        executor.validate_predict_regime_quantiles(non_monotonic)
    assert non_monotonic[10] == 0.0

    with_nan = list(valid)
    with_nan[50] = math.nan
    with pytest.raises(ContractError, match="finite"):
        executor.validate_predict_regime_quantiles(with_nan)


def test_workspace_delivery_receipt_is_honest_and_outside_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    ext_run = tmp_path / "ext_run"
    workspace.mkdir()
    executor = PosixWorkspaceExecutor(run_dir=ext_run)

    with pytest.raises(ContractError, match="profile"):
        executor.write_workspace_delivery_receipt(
            ext_run, workspace, profile="sealed-fake", promoted=True, budget_summary={}
        )
    for legacy_profile in ("workspace-discovery", "workspace-full"):
        with pytest.raises(ContractError, match="profile"):
            executor.write_workspace_delivery_receipt(
                ext_run, workspace, profile=legacy_profile, promoted=True, budget_summary={}
            )

    receipt_path = executor.write_workspace_delivery_receipt(
        ext_run,
        workspace,
        profile="workspace-falsify",
        promoted=True,
        budget_summary={"usd": 1.25},
    )
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt_path == ext_run.resolve() / "workspace_delivery_receipt.json"
    assert payload["profile"] == "workspace-falsify"
    assert payload["terminal_state"] == "WORKSPACE_DELIVERED"
    assert payload["terminal_state"] != "T_COMPLETED_SEALED"
    assert payload["sealed_eval_completed"] is False
    assert payload["promoted"] is True
    assert payload["budget_summary"] == {"usd": 1.25}
