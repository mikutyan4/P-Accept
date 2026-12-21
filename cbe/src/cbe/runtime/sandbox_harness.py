"""Hardened sandbox harness and Supervisor-owned deterministic verification runners."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from p_accept.proposal_gate import canonical_json_sha256

from cbe.adapters.aris_wrapper import VerifiedArisCheckout
from cbe.contracts import ContractError, IsolationViolationError
from cbe.enums import ExecutionPurpose
from cbe.primitives.probe_engine import (
    _OPERATOR_LEAK_RE,
    GateAReport,
    MdlModelSpec,
    ObservationOutcome,
    S0FlightCheckInput,
    YNewEvaluation,
    classify_gate_b,
    commit_y_new_spec,
    compare_mdl_models,
    evaluate_s0_flight_check,
    evaluate_y_new_interval,
    score_bps_mdl,
)
from cbe.runtime.executors import (
    JobExecutionResult,
    JobSpec,
    LocalSandboxExecutor,
    OCIExecutor,
    SSHExecutor,
)
from cbe.state.store import atomic_write_json

_BANNED_MODULES = frozenset(
    {
        "socket",
        "urllib",
        "http",
        "requests",
        "httpx",
        "aiohttp",
        "subprocess",
        "ctypes",
        "cffi",
        "multiprocessing",
        "pty",
        "fcntl",
        "signal",
        "webbrowser",
        "ftplib",
        "smtplib",
        "telnetlib",
        "xmlrpc",
        "importlib",
        "sqlite3",
        "runpy",
        "shutil",
        "gc",
    }
)
_BANNED_BUILTIN_CALLS = frozenset({"eval", "exec", "compile", "__import__"})
_BANNED_DUNDER_ATTRS = frozenset({"__subclasses__", "__builtins__"})
_BANNED_OS_CALLS = frozenset(
    {
        "system",
        "popen",
        "fork",
        "forkpty",
        "_exit",
        "posix_spawn",
        "posix_spawnp",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "execl",
        "execle",
        "execlp",
        "execlpe",
        "execv",
        "execve",
        "execvp",
        "execvpe",
    }
)
_SENSITIVE_ENV_TOKENS = (
    "KEY",
    "TOKEN",
    "SECRET",
    "AUTH",
    "CREDENTIAL",
    "PASS",
    "COOKIE",
    "SESSION",
)
_PRESERVED_ENV_KEYS = frozenset(
    {
        "PATH",
        "LANG",
        "LC_ALL",
        "PYTHONDONTWRITEBYTECODE",
        "TMPDIR",
        "PYTHONPYCACHEPREFIX",
        "XDG_CACHE_HOME",
    }
)
_ENTRY_SCRIPT_NAME = "_cbe_harness_entry.py"
_RUNNER_SCRIPT_NAME = "_cbe_harness_runner.py"
_RESULT_JSON_NAME = "_cbe_harness_result.json"
_REQUIRED_MDL_MODELS = ("M0", "M1", "M2")
_REPLICATION_DELTA_FRACTION = 0.85
_Z_95 = 1.96

_HARNESS_ENTRY_TEMPLATE = """import json
import os
import pathlib
import sys

_WORK_DIR = os.path.realpath({work_dir_repr})
_WRITE_ROOTS = tuple(os.path.realpath(p) for p in {write_roots_repr})
_READ_ROOTS = tuple(os.path.realpath(p) for p in {read_roots_repr})
_FORBIDDEN_ROOTS = tuple(os.path.realpath(p) for p in {forbidden_roots_repr})
_RESULT_PATH = os.path.join(_WORK_DIR, {result_name_repr})
_RUNNER_PATH = os.path.join(_WORK_DIR, {runner_name_repr})
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_NET_EVENTS = frozenset({{
    "socket.connect",
    "socket.bind",
    "socket.sendto",
    "socket.getaddrinfo",
    "socket.gethostbyname",
    "socket.getnameinfo",
    "socket.sendmsg",
    "urllib.Request",
    "http.client.connect",
}})
_PROC_EVENTS = frozenset({{
    "subprocess.Popen",
    "os.system",
    "os.posix_spawn",
    "os.exec",
    "os.fork",
    "os.forkpty",
    "os.spawn",
}})
_HARD_BLOCKED_EVENTS = frozenset({{
    "ctypes.dlopen",
    "ctypes.dlsym",
    "ctypes.call_function",
    "sqlite3.connect",
    "sqlite3.enable_load_extension",
    "os.kill",
    "os.chdir",
    "os.fchdir",
    "os._exit",
    "os.fork",
    "os.forkpty",
}})
_BLOCKED_IMPORTS = frozenset({{
    "ctypes",
    "_ctypes",
    "sqlite3",
    "_sqlite3",
    "cffi",
    "_cffi_backend",
}})
_NATIVE_EXT_SUFFIXES = (".so", ".dylib", ".pyd")
_WRITE_PATH_EVENTS = frozenset({{
    "os.remove",
    "os.unlink",
    "os.rmdir",
    "os.mkdir",
    "os.rename",
    "os.chmod",
    "os.chown",
    "os.utime",
    "os.truncate",
}})
_LINK_EVENTS = frozenset({{"os.symlink", "os.link"}})
_LIST_EVENTS = frozenset({{"os.listdir", "os.scandir"}})


def _is_under(candidate: str, roots: tuple[str, ...]) -> bool:
    for root in roots:
        if candidate == root or candidate.startswith(root + os.sep):
            return True
    return False


def _resolve_audit_path(raw_path: object) -> str | None:
    if raw_path is None:
        return os.path.realpath(os.getcwd())
    if isinstance(raw_path, int):
        return None
    return os.path.realpath(os.fsdecode(raw_path))


def _check_path_access(raw_path: object, is_write: bool) -> None:
    resolved = _resolve_audit_path(raw_path)
    if resolved is None:
        return
    if _is_under(resolved, _WRITE_ROOTS):
        return
    if is_write:
        raise PermissionError(f"CBE sandbox blocked write outside work_dir: {{resolved}}")
    if _is_under(resolved, _FORBIDDEN_ROOTS):
        raise PermissionError(f"CBE sandbox blocked sensitive path access: {{resolved}}")
    if not _is_under(resolved, _READ_ROOTS):
        raise PermissionError(f"CBE sandbox blocked read outside allowed roots: {{resolved}}")


def _is_native_ext_in_write_root(raw_path: object) -> bool:
    resolved = _resolve_audit_path(raw_path)
    if resolved is None or not _is_under(resolved, _WRITE_ROOTS):
        return False
    lowered = resolved.lower()
    return lowered.endswith(_NATIVE_EXT_SUFFIXES) or ".so." in lowered


def _cbe_audit_hook(event: str, args: tuple[object, ...]) -> None:
    if event in _NET_EVENTS:
        raise PermissionError(f"CBE sandbox blocked network access: {{event}}")
    if event in _PROC_EVENTS:
        raise PermissionError(f"CBE sandbox blocked subprocess execution: {{event}}")
    if event in _HARD_BLOCKED_EVENTS:
        raise PermissionError(f"CBE sandbox blocked forbidden event: {{event}}")
    if event in _LINK_EVENTS:
        raise PermissionError(f"CBE sandbox blocked link creation: {{event}}")
    if event == "import":
        mod_name = str(args[0]) if args and args[0] is not None else ""
        if mod_name.split(".")[0] in _BLOCKED_IMPORTS:
            raise PermissionError(f"CBE sandbox blocked forbidden import: {{mod_name}}")
        if len(args) > 1 and args[1] is not None and _is_native_ext_in_write_root(args[1]):
            raise PermissionError(f"CBE sandbox blocked native extension import from write root: {{args[1]}}")
    if event in ("open", "os.open"):
        if len(args) > 3 and args[3] is not None:
            raise PermissionError(f"CBE sandbox blocked {{event}} with dir_fd")
        if _is_native_ext_in_write_root(args[0]):
            raise PermissionError(f"CBE sandbox blocked native extension access in write root: {{args[0]}}")
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        is_write = bool(
            (isinstance(mode, str) and any(ch in mode for ch in ("w", "a", "x", "+")))
            or (isinstance(flags, int) and (flags & _WRITE_FLAGS))
        )
        _check_path_access(args[0], is_write)
    elif event in _LIST_EVENTS:
        target = args[0] if args else None
        _check_path_access(target, False)
    elif event in _WRITE_PATH_EVENTS:
        if args:
            _check_path_access(args[0], True)
        if event == "os.rename" and len(args) > 1:
            _check_path_access(args[1], True)


def _main() -> None:
    sys.path.insert(0, _WORK_DIR)
    with open(_RUNNER_PATH, "r", encoding="utf-8") as handle:
        runner_code = handle.read()
    sys.addaudithook(_cbe_audit_hook)
    namespace = {{
        "__name__": "__main__",
        "__file__": _RUNNER_PATH,
        "_CBE_WORK_DIR": _WORK_DIR,
        "_CBE_RESULT_PATH": _RESULT_PATH,
    }}
    exec(compile(runner_code, _RUNNER_PATH, "exec"), namespace)


_main()
"""


_S8_RUNNER_SCRIPT = (
    "import json\n"
    "import data_module\n"
    "import predictor_M0\n"
    "import predictor_M1\n"
    "import predictor_M2\n"
    "split = data_module.load_split()\n"
    "holdout = split['holdout']\n"
    "modules = {'M0': predictor_M0, 'M1': predictor_M1, 'M2': predictor_M2}\n"
    "preds = {mid: [mod.predict(sample) for sample in holdout] for mid, mod in modules.items()}\n"
    "k_params = {mid: getattr(mod, 'K_PARAMS', 0) for mid, mod in modules.items()}\n"
    "payload = {\n"
    "    'train': split['train'],\n"
    "    'holdout': holdout,\n"
    "    'sample_ids': split['sample_ids'],\n"
    "    'split_digest': split.get('split_digest', ''),\n"
    "    'predictions': preds,\n"
    "    'k_params': k_params,\n"
    "}\n"
    "with open(_CBE_RESULT_PATH, 'w', encoding='utf-8') as handle:\n"
    "    json.dump(payload, handle, sort_keys=True)\n"
)
_S9_RUNNER_SCRIPT = (
    "import json\n"
    "import y_new_module\n"
    "measured = y_new_module.run_y_new(seed=303)\n"
    "with open(_CBE_RESULT_PATH, 'w', encoding='utf-8') as handle:\n"
    "    json.dump({'measured': measured}, handle, sort_keys=True)\n"
)


def _collect_module_aliases(tree: ast.AST, module_name: str) -> frozenset[str]:
    aliases: set[str] = {module_name}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == module_name:
                    aliases.add(alias.asname or module_name)
    return frozenset(aliases)


def _check_import_node(node: ast.AST) -> None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            root_mod = alias.name.split(".")[0]
            if root_mod in _BANNED_MODULES:
                raise IsolationViolationError(f"Banned module import in untrusted source: {alias.name!r}")
    elif isinstance(node, ast.ImportFrom) and node.module is not None:
        root_mod = node.module.split(".")[0]
        if root_mod in _BANNED_MODULES:
            raise IsolationViolationError(f"Banned module import in untrusted source: {node.module!r}")
        if root_mod == "os" and any(alias.name in _BANNED_OS_CALLS or alias.name == "*" for alias in node.names):
            raise IsolationViolationError("Banned os import in untrusted source.")
        if root_mod == "builtins" and any(alias.name in _BANNED_BUILTIN_CALLS or alias.name == "*" for alias in node.names):
            raise IsolationViolationError("Banned builtin import in untrusted source.")


def _check_call_node(node: ast.Call, os_aliases: frozenset[str], builtin_aliases: frozenset[str]) -> None:
    if isinstance(node.func, ast.Name):
        if node.func.id in _BANNED_BUILTIN_CALLS:
            raise IsolationViolationError(f"Banned builtin call in untrusted source: {node.func.id!r}")
        if node.func.id == "getattr" and len(node.args) >= 2:
            attr_arg = node.args[1]
            if isinstance(attr_arg, ast.Constant) and attr_arg.value in _BANNED_DUNDER_ATTRS:
                raise IsolationViolationError(f"Banned getattr target in untrusted source: {attr_arg.value!r}")
    elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
        if node.func.value.id in os_aliases and node.func.attr in _BANNED_OS_CALLS:
            raise IsolationViolationError(f"Banned os call in untrusted source: os.{node.func.attr}")
        if node.func.value.id in builtin_aliases and node.func.attr in _BANNED_BUILTIN_CALLS:
            raise IsolationViolationError(f"Banned builtin call in untrusted source: builtins.{node.func.attr}")


def validate_untrusted_python_source(source: str, *, forbid_operator_leaks: bool = False) -> None:
    """Parse untrusted Python source and reject banned imports, calls, and operator leaks.

    AST validation and Python audit hooks provide defense-in-depth only; use OCIExecutor
    when running untrusted code requiring OS-level isolation.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ContractError(f"Invalid Python syntax in untrusted source: {exc}") from exc
    os_aliases = _collect_module_aliases(tree, "os")
    builtin_aliases = _collect_module_aliases(tree, "builtins")
    for node in ast.walk(tree):
        _check_import_node(node)
        if isinstance(node, ast.Attribute) and node.attr in _BANNED_DUNDER_ATTRS:
            raise IsolationViolationError(f"Banned attribute access in untrusted source: {node.attr!r}")
        if isinstance(node, ast.Call):
            _check_call_node(node, os_aliases, builtin_aliases)
    if forbid_operator_leaks and _OPERATOR_LEAK_RE.search(source):
        raise IsolationViolationError("Untrusted source contains forbidden method/operator leak token.")


def scrub_sensitive_env(env: Mapping[str, str]) -> dict[str, str]:
    """Remove sensitive credential environment variables while preserving runtime essentials."""
    cleaned: dict[str, str] = {}
    for key, raw_val in env.items():
        if key in _PRESERVED_ENV_KEYS:
            cleaned[key] = raw_val
            continue
        upper_key = key.upper()
        if any(token in upper_key for token in _SENSITIVE_ENV_TOKENS):
            continue
        cleaned[key] = raw_val
    return cleaned


def _is_under_any_root(candidate: Path, roots: tuple[Path, ...]) -> bool:
    return any(candidate == root or root in candidate.parents for root in roots)


def _compute_sandbox_roots(resolved_work_dir: Path, external_tmp_dir: Path | None) -> tuple[list[str], list[str], list[str]]:
    write_roots = [str(resolved_work_dir)]
    if external_tmp_dir is not None:
        write_roots.append(str(external_tmp_dir.resolve()))
    prefix_roots = tuple(
        Path(prefix).resolve()
        for prefix in (sys.prefix, sys.base_prefix)
        if prefix and Path(prefix).exists()
    )
    read_set: set[str] = set(write_roots) | {str(root) for root in prefix_roots}
    for sys_entry in sys.path:
        if not sys_entry:
            continue
        candidate = Path(sys_entry)
        if candidate.exists():
            resolved_entry = candidate.resolve()
            if _is_under_any_root(resolved_entry, prefix_roots):
                read_set.add(str(resolved_entry))
    forbidden: set[str] = set()
    parent_dir = resolved_work_dir.parent
    if parent_dir != parent_dir.parent:
        forbidden.add(str(parent_dir))
    for ancestor in resolved_work_dir.parents:
        if (ancestor / "run_state.json").exists():
            forbidden.add(str(ancestor))
    repo_root = Path(__file__).resolve().parents[4]
    bench_dir = repo_root / "bench_v1"
    if bench_dir.exists():
        forbidden.add(str(bench_dir.resolve()))
    home_dir = Path.home().resolve()
    for sensitive_name in (".ssh", ".codex", ".aws", ".config"):
        forbidden.add(str(home_dir / sensitive_name))
    return write_roots, sorted(read_set), sorted(forbidden)


def _write_harness_scripts(
    resolved_work_dir: Path,
    runner_script: str,
    external_tmp_dir: Path | None,
) -> Path:
    write_roots, read_roots, forbidden_roots = _compute_sandbox_roots(resolved_work_dir, external_tmp_dir)
    entry_source = _HARNESS_ENTRY_TEMPLATE.format(
        work_dir_repr=repr(str(resolved_work_dir)),
        write_roots_repr=repr(write_roots),
        read_roots_repr=repr(read_roots),
        forbidden_roots_repr=repr(forbidden_roots),
        result_name_repr=repr(_RESULT_JSON_NAME),
        runner_name_repr=repr(_RUNNER_SCRIPT_NAME),
    )
    entry_path = resolved_work_dir / _ENTRY_SCRIPT_NAME
    runner_path = resolved_work_dir / _RUNNER_SCRIPT_NAME
    runner_path.write_text(runner_script, encoding="utf-8")
    entry_path.write_text(entry_source, encoding="utf-8")
    return entry_path


def _parse_harness_output(job: JobExecutionResult, result_path: Path) -> dict[str, Any]:
    if job.timed_out:
        raise ContractError(f"Sandbox harness {job.operation_id} timed out after {job.elapsed_seconds:.2f}s.")
    if job.returncode != 0:
        combined = f"{job.stderr}\n{job.stdout}"
        if "CBE sandbox blocked" in combined:
            raise IsolationViolationError(job.stderr.strip() or job.stdout.strip())
        raise ContractError(f"Sandbox harness {job.operation_id} failed (rc={job.returncode}): {combined.strip()}")
    if not result_path.is_file():
        raise ContractError(f"Sandbox harness {job.operation_id} exited 0 without writing {result_path.name}.")
    raw_bytes = result_path.read_bytes()
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"Malformed harness result JSON from {job.operation_id}: {exc}") from exc
    if not isinstance(parsed, Mapping):
        raise ContractError(f"Harness result from {job.operation_id} must be a JSON object.")
    return {
        **dict(parsed),
        "elapsed_seconds": job.elapsed_seconds,
        "returncode": job.returncode,
        "stdout": job.stdout,
        "stderr": job.stderr,
        "artifact_path": str(result_path),
        "artifact_sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }


def _build_minimal_env_overrides() -> dict[str, str]:
    scrubbed = scrub_sensitive_env(dict(os.environ))
    return {key: val for key, val in scrubbed.items() if key in _PRESERVED_ENV_KEYS}


# clean-code-guard exception: caller specification defines this exact keyword signature;
# revisit trigger: bundle execution options into a HarnessExecutionConfig DTO if options grow.
def run_isolated_python_harness(
    work_dir: Path,
    operation_id: str,
    runner_script: str,
    *,
    executor: LocalSandboxExecutor | OCIExecutor | SSHExecutor | None = None,
    external_tmp_dir: Path | None = None,
    timeout_seconds: float = 120.0,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run runner_script under python -I with audit-hook containment and scrubbed env."""
    work_dir.mkdir(parents=True, exist_ok=True)
    resolved_work_dir = work_dir.resolve()
    result_path = resolved_work_dir / _RESULT_JSON_NAME
    result_path.unlink(missing_ok=True)
    entry_path = _write_harness_scripts(resolved_work_dir, runner_script, external_tmp_dir)
    spec = JobSpec(
        operation_id=operation_id,
        command=(sys.executable, "-I", "-B", str(entry_path)),
        cwd=resolved_work_dir,
        purpose=ExecutionPurpose.PRIMARY,
        timeout_seconds=timeout_seconds,
        env_overrides=_build_minimal_env_overrides(),
        external_tmp_dir=external_tmp_dir,
    )
    active_executor = executor if executor is not None else LocalSandboxExecutor()
    job = active_executor.execute(spec, cancel_check=cancel_check)
    return _parse_harness_output(job, result_path)


def _require_finite_float(raw_value: Any, label: str) -> float:
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        raise ContractError(f"{label} must be a finite real number, got {raw_value!r}.")
    numeric = float(raw_value)
    if not math.isfinite(numeric):
        raise ContractError(f"{label} must be finite, got {raw_value!r}.")
    return numeric


def _require_bool_mapping(raw_mapping: Any, label: str) -> dict[str, bool]:
    if not isinstance(raw_mapping, Mapping):
        raise ContractError(f"{label} must be a mapping of check name -> bool.")
    validated: dict[str, bool] = {}
    for key, raw_flag in raw_mapping.items():
        if not isinstance(raw_flag, bool):
            raise ContractError(f"{label}[{key!r}] must be a bool, got {raw_flag!r}.")
        validated[str(key)] = raw_flag
    return validated


def _require_sample_ids(raw_ids: Any, label: str) -> list[str]:
    if not isinstance(raw_ids, list) or not raw_ids:
        raise ContractError(f"{label} must be a non-empty list of sample IDs.")
    return [str(entry) for entry in raw_ids]


def _require_interval_tuple(raw_interval: Any, label: str) -> tuple[float, float]:
    if not isinstance(raw_interval, (list, tuple)) or len(raw_interval) != 2:
        raise ContractError(f"{label} must be a 2-element interval, got {raw_interval!r}.")
    low = _require_finite_float(raw_interval[0], f"{label}[0]")
    high = _require_finite_float(raw_interval[1], f"{label}[1]")
    if low > high:
        raise ContractError(f"{label} must satisfy low <= high, got ({low}, {high}).")
    return (low, high)


def _write_and_hash_artifact(artifact_path: Path, payload: Mapping[str, Any]) -> str:
    atomic_write_json(artifact_path, payload)
    return hashlib.sha256(artifact_path.read_bytes()).hexdigest()


def _parse_s0_flight_payload(measured: Mapping[str, Any], probe_spec: Mapping[str, Any], elapsed_minutes: float) -> S0FlightCheckInput:
    return S0FlightCheckInput(
        changed_paths=tuple(str(path) for path in measured.get("changed_paths", ())),
        baseline_target=_require_finite_float(probe_spec["baseline_target"], "baseline_target"),
        observed_baseline=_require_finite_float(measured["observed_baseline"], "observed_baseline"),
        repro_tolerance=_require_finite_float(probe_spec["repro_tolerance"], "repro_tolerance"),
        elapsed_minutes=elapsed_minutes,
        wall_clock_cap_minutes=_require_finite_float(probe_spec["wall_clock_cap_minutes"], "wall_clock_cap_minutes"),
        changed_config_keys=tuple(str(key) for key in measured.get("changed_config_keys", ())),
    )


# clean-code-guard exception: caller specification defines this exact keyword signature;
# revisit trigger: wrap harness execution kwargs into a HarnessExecutionConfig DTO.
def run_s0_flight_harness(
    work_dir: Path,
    probe_module_source: str,
    probe_spec: Mapping[str, Any],
    *,
    operation_id: str,
    executor: LocalSandboxExecutor | OCIExecutor | SSHExecutor | None = None,
    external_tmp_dir: Path | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Execute S6 zero-science-diff baseline check and evaluate via Supervisor clock."""
    validate_untrusted_python_source(probe_module_source, forbid_operator_leaks=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "probe_module.py").write_text(probe_module_source, encoding="utf-8")
    seed = int(probe_spec.get("seed", 0))
    runner = (
        "import json\n"
        "import probe_module\n"
        f"measured = probe_module.run_baseline(seed={seed})\n"
        "with open(_CBE_RESULT_PATH, 'w', encoding='utf-8') as handle:\n"
        "    json.dump({'measured': measured}, handle, sort_keys=True)\n"
    )
    harness_out = run_isolated_python_harness(
        work_dir,
        operation_id,
        runner,
        executor=executor,
        external_tmp_dir=external_tmp_dir,
        cancel_check=cancel_check,
    )
    measured = harness_out.get("measured")
    if not isinstance(measured, Mapping):
        raise ContractError("run_baseline must return a dict.")
    elapsed_minutes = float(harness_out["elapsed_seconds"]) / 60.0
    check_input = _parse_s0_flight_payload(measured, probe_spec, elapsed_minutes)
    passed, reason = evaluate_s0_flight_check(check_input)
    artifact_path = work_dir.resolve() / "s0_flight_artifact.json"
    artifact_sha = _write_and_hash_artifact(
        artifact_path,
        {
            "measured": dict(measured),
            "elapsed_minutes": elapsed_minutes,
            "passed": passed,
            "reason": reason,
        },
    )
    return {
        "passed": passed,
        "reason": reason,
        "observed_baseline": check_input.observed_baseline,
        "elapsed_minutes": elapsed_minutes,
        "artifact_sha256": artifact_sha,
        "artifact_path": str(artifact_path),
    }


def _evaluate_s7_payload(
    primary: Mapping[str, Any],
    replication: Mapping[str, Any],
    contract_delta: float,
) -> dict[str, Any]:
    primary_ids = _require_sample_ids(primary.get("sample_ids"), "primary.sample_ids")
    replication_ids = _require_sample_ids(replication.get("sample_ids"), "replication.sample_ids")
    primary_set = set(primary_ids)
    replication_set = set(replication_ids)
    replication_independent = bool(primary_set) and bool(replication_set) and primary_set.isdisjoint(replication_set)
    measured_effect = _require_finite_float(primary["measured_effect"], "primary.measured_effect")
    replication_effect = _require_finite_float(replication["measured_effect"], "replication.measured_effect")
    replication_passed = replication_effect >= contract_delta * _REPLICATION_DELTA_FRACTION
    validity = GateAReport(
        hard_checks=_require_bool_mapping(primary.get("hard_checks"), "primary.hard_checks"),
        precision_checks=_require_bool_mapping(primary.get("precision_checks"), "primary.precision_checks"),
    )
    outcome = ObservationOutcome(
        compatible_hypotheses=frozenset(str(hyp) for hyp in primary.get("compatible_hypotheses", ())),
        measured_effect=measured_effect,
        contract_delta=contract_delta,
        confounder_resolved=bool(primary.get("confounder_resolved", False)),
        clean_disconfirmation=bool(primary.get("clean_disconfirmation", False)),
        confounders_excluded=bool(primary.get("confounders_excluded", False)),
        replication_passed=replication_passed,
        replication_independent=replication_independent,
    )
    gate_b, sub_delta_positive = classify_gate_b(validity, outcome)
    return {
        "gate_b_state": gate_b.value,
        "sub_delta_positive": sub_delta_positive,
        "measured_effect": measured_effect,
        "replication_effect": replication_effect,
        "replication_passed": replication_passed,
        "replication_independent": replication_independent,
        "observe_sample_ids": sorted(primary_set | replication_set),
        "h0_class": str(primary.get("h0_class", "")),
    }


# clean-code-guard exception: caller specification defines this exact keyword signature;
# revisit trigger: wrap harness execution kwargs into a HarnessExecutionConfig DTO.
def run_s7_observe_harness(
    work_dir: Path,
    probe_module_source: str,
    probe_spec: Mapping[str, Any],
    *,
    operation_id: str,
    executor: LocalSandboxExecutor | OCIExecutor | SSHExecutor | None = None,
    external_tmp_dir: Path | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Execute S7 primary + independent replication probe and classify Gate B deterministically."""
    validate_untrusted_python_source(probe_module_source, forbid_operator_leaks=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "probe_module.py").write_text(probe_module_source, encoding="utf-8")
    runner = (
        "import json\n"
        "import probe_module\n"
        "primary = probe_module.run_probe(seed=101, split='primary')\n"
        "replication = probe_module.run_probe(seed=202, split='replication')\n"
        "with open(_CBE_RESULT_PATH, 'w', encoding='utf-8') as handle:\n"
        "    json.dump({'primary': primary, 'replication': replication}, handle, sort_keys=True)\n"
    )
    harness_out = run_isolated_python_harness(
        work_dir,
        operation_id,
        runner,
        executor=executor,
        external_tmp_dir=external_tmp_dir,
        cancel_check=cancel_check,
    )
    primary = harness_out.get("primary")
    replication = harness_out.get("replication")
    if not isinstance(primary, Mapping) or not isinstance(replication, Mapping):
        raise ContractError("run_probe must return dicts for both primary and replication splits.")
    contract_delta = _require_finite_float(probe_spec["contract_delta"], "contract_delta")
    verdict = _evaluate_s7_payload(primary, replication, contract_delta)
    artifact_path = work_dir.resolve() / "observation_artifact.json"
    artifact_sha = _write_and_hash_artifact(
        artifact_path,
        {"primary": dict(primary), "replication": dict(replication), "verdict": verdict},
    )
    return {**verdict, "artifact_sha256": artifact_sha, "artifact_path": str(artifact_path)}


def _compute_gaussian_nll_nats(holdout: list[Mapping[str, Any]], predictions: list[Any], model_id: str) -> float:
    if len(predictions) != len(holdout):
        raise ContractError(f"Predictor {model_id} returned {len(predictions)} predictions for {len(holdout)} samples.")
    total_nll = 0.0
    for idx, (sample, raw_pred) in enumerate(zip(holdout, predictions, strict=True)):
        y_true = _require_finite_float(sample["y"], f"holdout[{idx}].y")
        y_hat = _require_finite_float(raw_pred, f"{model_id}.pred[{idx}]")
        sigma = _require_finite_float(sample.get("sigma", 1.0), f"holdout[{idx}].sigma")
        if sigma <= 0.0:
            raise ContractError(f"holdout[{idx}].sigma must be positive, got {sigma}.")
        variance = sigma * sigma
        total_nll += 0.5 * math.log(2.0 * math.pi * variance) + ((y_true - y_hat) ** 2) / (2.0 * variance)
    return total_nll


def _score_single_mdl_model(
    model_id: str,
    harness_out: Mapping[str, Any],
    predictor_sources: Mapping[str, str],
    split_digest: str,
) -> Any:
    k_val = harness_out["k_params"].get(model_id, 0)
    if isinstance(k_val, bool) or not isinstance(k_val, int) or k_val < 0:
        raise ContractError(f"Predictor {model_id} K_PARAMS must be a non-negative integer, got {k_val!r}.")
    nll_nats = _compute_gaussian_nll_nats(harness_out["holdout"], list(harness_out["predictions"][model_id]), model_id)
    return score_bps_mdl(
        MdlModelSpec(
            model_id=model_id,
            predictor_source=predictor_sources[model_id],
            k_params=k_val,
            holdout_sum_nll_nats=nll_nats,
            n_train_samples=len(harness_out["train"]),
            n_holdout_samples=len(harness_out["holdout"]),
            split_digest=split_digest,
        )
    )


def _format_mdl_score(score: Any) -> dict[str, Any]:
    return {
        "model_id": score.model_id,
        "ast_nodes": score.ast_nodes,
        "complexity_bits": score.complexity_bits,
        "data_codelength_bits": score.data_codelength_bits,
        "total_mdl_bits_per_sample": score.total_mdl_bits_per_sample,
    }


def _score_mdl_harness_outputs(
    harness_out: Mapping[str, Any],
    predictor_sources: Mapping[str, str],
    min_required_gain_bps: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], str, list[str]]:
    train = harness_out.get("train")
    holdout = harness_out.get("holdout")
    if not isinstance(train, list) or len(train) < 2:
        raise ContractError("MDL data split must provide a train list with at least 2 samples.")
    if not isinstance(holdout, list) or not holdout:
        raise ContractError("MDL data split must provide a non-empty holdout list.")
    if not isinstance(harness_out.get("predictions"), Mapping) or not isinstance(harness_out.get("k_params"), Mapping):
        raise ContractError("MDL harness output missing predictions or k_params mappings.")
    sample_ids = sorted(set(_require_sample_ids(harness_out.get("sample_ids"), "sample_ids")))
    split_digest = canonical_json_sha256({"holdout": holdout, "sample_ids": sample_ids})
    scores = [_score_single_mdl_model(mid, harness_out, predictor_sources, split_digest) for mid in _REQUIRED_MDL_MODELS]
    comparison = compare_mdl_models(scores, min_required_gain_bps)
    return comparison, [_format_mdl_score(score) for score in scores], split_digest, sample_ids


def _write_s8_sources(work_dir: Path, data_source: str, predictor_sources: Mapping[str, str]) -> None:
    missing = [key for key in _REQUIRED_MDL_MODELS if key not in predictor_sources]
    if missing:
        raise ContractError(f"MDL harness requires predictor_sources for {missing}.")
    validate_untrusted_python_source(data_source, forbid_operator_leaks=True)
    for model_id in _REQUIRED_MDL_MODELS:
        validate_untrusted_python_source(predictor_sources[model_id], forbid_operator_leaks=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "data_module.py").write_text(data_source, encoding="utf-8")
    for model_id in _REQUIRED_MDL_MODELS:
        (work_dir / f"predictor_{model_id}.py").write_text(predictor_sources[model_id], encoding="utf-8")


# clean-code-guard exception: caller specification defines this exact keyword signature;
# revisit trigger: wrap harness execution kwargs into a HarnessExecutionConfig DTO.
def run_s8_mdl_harness(
    work_dir: Path,
    data_source: str,
    predictor_sources: Mapping[str, str],
    *,
    min_required_gain_bps: float,
    operation_id: str,
    executor: LocalSandboxExecutor | OCIExecutor | SSHExecutor | None = None,
    external_tmp_dir: Path | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run M0/M1/M2 pure Python predictors on shared holdout split and compute BPS MDL."""
    _write_s8_sources(work_dir, data_source, predictor_sources)
    harness_out = run_isolated_python_harness(
        work_dir,
        operation_id,
        _S8_RUNNER_SCRIPT,
        executor=executor,
        external_tmp_dir=external_tmp_dir,
        cancel_check=cancel_check,
    )
    comparison, score_dicts, split_digest, sample_ids = _score_mdl_harness_outputs(
        harness_out,
        predictor_sources,
        _require_finite_float(min_required_gain_bps, "min_required_gain_bps"),
    )
    artifact_path = work_dir.resolve() / "mdl_artifact.json"
    artifact_sha = _write_and_hash_artifact(
        artifact_path,
        {"split_digest": split_digest, "mdl_sample_ids": sample_ids, "scores": score_dicts, "comparison": comparison},
    )
    return {
        **comparison,
        "scores": score_dicts,
        "split_digest": split_digest,
        "mdl_sample_ids": sample_ids,
        "artifact_sha256": artifact_sha,
        "artifact_path": str(artifact_path),
    }


def _persist_y_new_commitment(
    work_dir: Path,
    y_new_spec: Mapping[str, Any],
    gate15_h2_region: tuple[float, float] | None,
) -> tuple[str, tuple[float, float], tuple[float, float], float]:
    m_star_region = _require_interval_tuple(y_new_spec["m_star_region"], "m_star_region")
    h1_region = _require_interval_tuple(y_new_spec["h1_region"], "h1_region")
    delta_new = _require_finite_float(y_new_spec["delta_new"], "delta_new")
    if delta_new <= 0.0:
        raise ContractError(f"delta_new must be positive, got {delta_new}.")
    if gate15_h2_region is not None:
        gate15_h2_region = _require_interval_tuple(gate15_h2_region, "gate15_h2_region")
    commit_payload: dict[str, Any] = {
        "m_star_region": list(m_star_region),
        "h1_region": list(h1_region),
        "delta_new": delta_new,
        "gate15_h2_region": list(gate15_h2_region) if gate15_h2_region is not None else None,
    }
    commit_sha = commit_y_new_spec(commit_payload)
    atomic_write_json(work_dir / "y_new_commit.json", {**commit_payload, "commit_sha256": commit_sha})
    return commit_sha, m_star_region, h1_region, delta_new


def _compute_ci95_from_observations(raw_observations: Any) -> tuple[float, float, float, float, list[float]]:
    if not isinstance(raw_observations, list) or len(raw_observations) < 2:
        raise ContractError("Y_new observations must be a list of at least 2 finite numbers.")
    observations = [_require_finite_float(val, f"observations[{idx}]") for idx, val in enumerate(raw_observations)]
    mean_val = statistics.fmean(observations)
    std_val = statistics.stdev(observations)
    half_width = _Z_95 * std_val / math.sqrt(len(observations))
    return mean_val - half_width, mean_val + half_width, mean_val, std_val, observations


def _validate_y_new_measured(measured: Any, prior_sample_ids: frozenset[str]) -> tuple[list[str], float, float, float, float, list[float]]:
    if not isinstance(measured, Mapping):
        raise ContractError("run_y_new must return a dict.")
    sample_id_set = set(_require_sample_ids(measured.get("sample_ids"), "sample_ids"))
    overlap = sorted(sample_id_set & prior_sample_ids)
    if overlap:
        raise IsolationViolationError(f"Y_new sample_ids overlap with prior stages: {overlap}")
    ci_low, ci_high, mean_val, std_val, observations = _compute_ci95_from_observations(measured.get("observations"))
    return sorted(sample_id_set), ci_low, ci_high, mean_val, std_val, observations


# clean-code-guard exception: caller specification defines this exact keyword signature;
# revisit trigger: wrap Y_new execution parameters into a YNewHarnessRequest DTO.
def run_s9_y_new_harness(
    work_dir: Path,
    y_new_module_source: str,
    y_new_spec: Mapping[str, Any],
    *,
    gate15_h2_region: tuple[float, float] | None,
    prior_sample_ids: frozenset[str],
    operation_id: str,
    executor: LocalSandboxExecutor | OCIExecutor | SSHExecutor | None = None,
    external_tmp_dir: Path | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Commit Y_new predictions before running isolated probe, enforce sample disjointness, and score 95% CI."""
    validate_untrusted_python_source(y_new_module_source, forbid_operator_leaks=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    commit_sha, m_star_region, h1_region, delta_new = _persist_y_new_commitment(work_dir, y_new_spec, gate15_h2_region)
    (work_dir / "y_new_module.py").write_text(y_new_module_source, encoding="utf-8")
    harness_out = run_isolated_python_harness(
        work_dir, operation_id, _S9_RUNNER_SCRIPT,
        executor=executor, external_tmp_dir=external_tmp_dir, cancel_check=cancel_check,
    )
    sample_ids, ci_low, ci_high, mean_val, std_val, observations = _validate_y_new_measured(
        harness_out.get("measured"), prior_sample_ids
    )
    evaluation = evaluate_y_new_interval(
        YNewEvaluation(ci_low, ci_high, m_star_region, h1_region, delta_new, gate15_h2_region)
    )
    artifact_path = work_dir.resolve() / "y_new_artifact.json"
    artifact_sha = _write_and_hash_artifact(
        artifact_path,
        {
            "commit_sha256": commit_sha, "observations": observations, "y_new_sample_ids": sample_ids,
            "mean": mean_val, "std": std_val, "ci95_low": ci_low, "ci95_high": ci_high, "evaluation": evaluation,
        },
    )
    return {
        **evaluation, "ci95_low": ci_low, "ci95_high": ci_high, "commit_sha256": commit_sha,
        "y_new_sample_ids": sample_ids, "artifact_sha256": artifact_sha, "artifact_path": str(artifact_path),
    }


def _normalize_forensics_output(
    proc: subprocess.CompletedProcess[str],
    verified_aris: VerifiedArisCheckout,
    script_path: Path,
) -> dict[str, Any]:
    base = {
        "anti_autoresearch_commit": verified_aris.anti_autoresearch_commit,
        "script": str(script_path),
        "returncode": proc.returncode,
    }
    stripped = proc.stdout.strip()
    if stripped:
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, Mapping):
            verdict = str(parsed.get("verdict") or ("PASS" if proc.returncode == 0 else "FAIL"))
            raw_findings = parsed.get("findings")
            findings = list(raw_findings) if isinstance(raw_findings, list) else []
            return {**dict(parsed), **base, "verdict": verdict, "findings": findings}
    if proc.returncode == 0:
        return {**base, "verdict": "PASS", "findings": []}
    detail = proc.stderr.strip() or stripped or f"exit_code={proc.returncode}"
    return {**base, "verdict": "FAIL", "findings": [detail]}


def run_pinned_anti_autoresearch_forensics(
    verified_aris: VerifiedArisCheckout,
    manuscript_dir: Path,
    pdf_path: Path,
    *,
    timeout_seconds: float = 120.0,
) -> dict[str, Any]:
    """Execute the pinned Anti-Autoresearch script read-only with scrubbed environment."""
    aa_root = verified_aris.anti_autoresearch_root
    aa_script = verified_aris.anti_autoresearch_script
    if aa_root is None or not aa_root.is_dir():
        raise ContractError("VerifiedArisCheckout is missing a valid anti_autoresearch_root directory.")
    if aa_script is None or not aa_script.is_file():
        raise ContractError("VerifiedArisCheckout is missing a valid anti_autoresearch_script file.")
    if not manuscript_dir.is_dir():
        raise ContractError(f"Manuscript directory does not exist: {manuscript_dir}")
    if not pdf_path.is_file():
        raise ContractError(f"Manuscript PDF does not exist: {pdf_path}")
    resolved_script = aa_script.resolve()
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(resolved_script), str(manuscript_dir.resolve())],
            cwd=str(manuscript_dir.resolve()),
            env=scrub_sensitive_env(dict(os.environ)),
            capture_output=True,
            text=True,
            check=False,
            shell=False,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        return {
            "verdict": "FAIL",
            "findings": [f"Anti-Autoresearch forensics timed out after {timeout_seconds}s"],
            "anti_autoresearch_commit": verified_aris.anti_autoresearch_commit,
            "script": str(resolved_script),
            "returncode": -1,
        }
    return _normalize_forensics_output(proc, verified_aris, resolved_script)
