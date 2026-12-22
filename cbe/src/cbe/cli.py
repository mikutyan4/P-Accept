"""Command-line interface and deterministic reducer driver for the CBE outer loop."""

from __future__ import annotations

import argparse
import importlib.resources
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

from cbe.adapters.aris_wrapper import load_aris_policy
from cbe.contracts import (
    ContractDriftError,
    ContractError,
    IsolationViolationError,
    ReconcileRequiredError,
    UnverifiedExternalError,
    load_strict_gate_policy,
    verify_contract_lock,
    verify_p_accept_prompt_bundle,
)
from cbe.enums import ExitCode, FsmState, GateB, OperatingMode
from cbe.primitives.extract import ExtractQuery, build_tier_a1_contrast_pairs, is_engineering_noise
from cbe.primitives.probe_engine import render_diagnostic_note_markdown
from cbe.state.budgets import OuterPolicy, load_outer_policy
from cbe.state.fsm import CHECKPOINT_LEGAL_VERBS, apply_event_dict
from cbe.state.memory import EpistemicMemory
from cbe.state.store import RunState, RunStore, atomic_write_json

_DEFAULT_CONFIG_FILES = (
    "cbe_outer_policy.yaml",
    "cbe_gate_policy.yaml",
    "aris_allowlist.yaml",
    "cbe_runtime.yaml",
    "aris.lock.json",
)
_LOCKED_ACTIVE_STATES: frozenset[FsmState] = frozenset(
    {
        FsmState.S12_CONTRACT_LOCK,
        FsmState.S13_ARIS_SCALE,
        FsmState.S14_DRAFT_AND_AUDIT,
        FsmState.S15_GAP_ROUTER,
        FsmState.S16_SCIENCE_FREEZE,
        FsmState.S17_SEALED_EVAL,
    }
)
_TERMINAL_STATES: frozenset[FsmState] = frozenset(
    {FsmState.T_COMPLETED_SEALED, FsmState.T_EXHAUSTED, FsmState.T_DIAGNOSTIC_NOTE}
)


def _resolve_default_config_dir() -> Path:
    try:
        pkg_dir = Path(str(importlib.resources.files("cbe.configs")))
        if pkg_dir.is_dir():
            return pkg_dir
    except (ModuleNotFoundError, TypeError, ValueError):
        pass
    return Path(__file__).resolve().parents[2] / "configs"


def _load_run_policy(run_dir: Path) -> OuterPolicy:
    policy_path = run_dir / "configs" / "cbe_outer_policy.yaml"
    if policy_path.is_file():
        return load_outer_policy(policy_path)
    default_path = _resolve_default_config_dir() / "cbe_outer_policy.yaml"
    if default_path.is_file():
        return load_outer_policy(default_path)
    return OuterPolicy()


def _resolve_gate_policy_path(run_dir: Path) -> Path:
    local = run_dir / "configs" / "cbe_gate_policy.yaml"
    return local if local.is_file() else _resolve_default_config_dir() / "cbe_gate_policy.yaml"


def _resolve_runtime_config(run_dir: Path, explicit_path: str | None) -> Any:
    from cbe.runtime.config import load_default_runtime_config, load_runtime_config

    if explicit_path:
        return load_runtime_config(Path(explicit_path))
    local = run_dir / "configs" / "cbe_runtime.yaml"
    return load_runtime_config(local) if local.is_file() else load_default_runtime_config()


def _reject_if_runner_active(run_dir: Path) -> None:
    from cbe.runtime.journal import inspect_active_runner_lease

    lease = inspect_active_runner_lease(run_dir)
    if lease is not None:
        raise ContractError(
            f"Managed runner holds active lease on {run_dir} (pid={lease.get('pid', 'unknown')}); "
            "wait or run `cbe pause` first."
        )


def _read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    parsed = json.loads(path.read_text(encoding="utf-8"))
    return parsed if isinstance(parsed, dict) else None


def _collect_runtime_metadata(run_dir: Path) -> dict[str, Any]:
    from cbe.runtime.journal import inspect_active_runner_lease

    meta: dict[str, Any] = {}
    lease = inspect_active_runner_lease(run_dir)
    if lease is not None:
        meta["active_lease"] = lease
    parked = _read_optional_json(run_dir / "runtime" / "parked.json")
    if parked is not None:
        meta["parked"] = parked
    exit_status = _read_optional_json(run_dir / "runtime" / "exit_status.json")
    if exit_status is not None:
        meta["exit_status"] = exit_status
    return meta


def _exit_code_for_state(state: RunState) -> int:
    if state.fsm_state is FsmState.CONTRACT_DRIFT_HALT:
        return int(ExitCode.CONTRACT_DRIFT)
    if state.fsm_state is FsmState.RECONCILE:
        return int(ExitCode.RECONCILE_REQUIRED)
    if state.fsm_state is FsmState.WAIT_WORKER:
        return int(ExitCode.AWAITING_WORKER)
    if state.fsm_state is FsmState.WAIT_HUMAN:
        if any(str(d).startswith("budget_exhausted:") for d in state.last_directives):
            return int(ExitCode.BUDGET_OR_INFRA_PAUSED)
        return int(ExitCode.AWAITING_HUMAN)
    return int(ExitCode.OK)


def _exit_reason_for_state(state: RunState) -> str:
    if state.fsm_state is FsmState.CONTRACT_DRIFT_HALT:
        return "CONTRACT_DRIFT_HALT"
    if state.fsm_state is FsmState.RECONCILE:
        return "RECONCILE_REQUIRED"
    if state.fsm_state is FsmState.WAIT_WORKER:
        return "AWAITING_WORKER"
    if state.fsm_state is FsmState.WAIT_HUMAN:
        if any(str(d).startswith("budget_exhausted:") for d in state.last_directives):
            return "BUDGET_EXHAUSTED"
        return "AWAITING_HUMAN"
    return "OK"


def _sync_exit_status(run_dir: Path, state: RunState) -> int:
    from cbe.runtime.config import write_exit_status

    code = _exit_code_for_state(state)
    write_exit_status(run_dir, code, _exit_reason_for_state(state), event_seq=state.last_seq)
    return code


def _is_benchmark_mode(flag: bool) -> bool:
    return bool(flag) or os.environ.get("CBE_BENCHMARK_MODE") == "1"


def _copy_default_configs(run_dir: Path) -> None:
    from cbe.runtime.config import load_runtime_config

    src_dir = _resolve_default_config_dir()
    if not src_dir.is_dir():
        return
    load_outer_policy(src_dir / "cbe_outer_policy.yaml")
    load_strict_gate_policy(src_dir / "cbe_gate_policy.yaml")
    load_aris_policy(src_dir / "aris_allowlist.yaml")
    load_runtime_config(src_dir / "cbe_runtime.yaml")
    lock_src = src_dir / "aris.lock.json"
    if lock_src.is_file() and not isinstance(json.loads(lock_src.read_text(encoding="utf-8")), dict):
        raise ContractError(f"Bundled {lock_src.name} must be a JSON object.")
    dest_dir = run_dir / "configs"
    dest_dir.mkdir(parents=True, exist_ok=True)
    for name in _DEFAULT_CONFIG_FILES:
        src = src_dir / name
        if src.is_file():
            (dest_dir / name).write_bytes(src.read_bytes())


def _resolve_init_mode(raw_mode: str | None, benchmark_mode: bool) -> OperatingMode:
    if benchmark_mode:
        if raw_mode is not None and raw_mode != OperatingMode.BOUNDED_AUTONOMOUS.value:
            raise IsolationViolationError(
                f"--benchmark-mode requires mode=bounded_autonomous, got {raw_mode!r}."
            )
        return OperatingMode.BOUNDED_AUTONOMOUS
    return OperatingMode(raw_mode or OperatingMode.INTERACTIVE_SCIENTIST.value)


def _cmd_check_compat(_args: argparse.Namespace) -> int:
    digests = verify_p_accept_prompt_bundle()
    print(json.dumps({"compatible": True, **digests}, indent=2))
    return int(ExitCode.OK)


def _cmd_init(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    store = RunStore(run_dir)
    if store.state_path.exists() or store.events_path.exists():
        raise ContractError(f"Run directory {run_dir} is already initialized; refusing to reset.")
    benchmark_mode = _is_benchmark_mode(bool(args.benchmark_mode))
    if args.allow_human_inbox and benchmark_mode:
        raise IsolationViolationError("--allow-human-inbox is forbidden with --benchmark-mode.")
    mode = _resolve_init_mode(args.mode, benchmark_mode)
    verify_p_accept_prompt_bundle()
    store.ensure_layout()
    _copy_default_configs(run_dir)
    initial = RunState(args.run_id, args.lineage_id or f"lin-{args.run_id}", mode, FsmState.S0_INIT,
                       venue=args.venue, year=args.year, topic=args.topic, aris_lock_path=args.aris_lock)
    init_payload = initial.to_dict()
    if benchmark_mode:
        init_payload["benchmark_sealed"] = True
        atomic_write_json(run_dir / "runtime" / "benchmark_sealed.flag", {"benchmark_sealed": True})
    if args.allow_human_inbox:
        atomic_write_json(run_dir / "runtime" / "human_inbox_opt_in.flag", {"human_inbox_opt_in": True})
    policy = _load_run_policy(run_dir)
    with store.acquire_lock():
        store.append_event("RUN_INITIALIZED", init_payload, seq=1)
        initial.last_seq = 1
        store.save_state(initial)
        state, _ = store.recover_locked(lambda cur, ev: apply_event_dict(cur, ev, policy))
    print(f"Initialized CBE run {state.run_id} (lineage={state.lineage_id}) -> {run_dir}")
    return int(ExitCode.OK)


def _cmd_status(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    state = RunStore(run_dir).load_state()
    if args.json:
        payload = state.to_dict()
        runtime_meta = _collect_runtime_metadata(run_dir)
        if runtime_meta:
            payload["runtime"] = runtime_meta
        print(json.dumps(payload, indent=2))
    else:
        print(f"Run: {state.run_id} | State: {state.fsm_state.value} | Active: {state.active_cluster_id or 'none'}")
    return int(ExitCode.OK)


def _contract_status_line(run_dir: Path, state: RunState) -> str:
    if not state.active_cluster_id:
        return "none (no active cluster)"
    expected_sha = (state.clusters.get(state.active_cluster_id) or {}).get("contract_lock_sha256")
    if not expected_sha:
        return "unsealed"
    try:
        verify_contract_lock(run_dir / "clusters" / state.active_cluster_id, str(expected_sha))
        return f"VERIFIED ({str(expected_sha)[:12]})"
    except ContractDriftError as exc:
        return f"DRIFT_DETECTED ({exc})"


def _format_runtime_brief_section(runtime_meta: dict[str, Any], current_seq: int) -> str:
    if not runtime_meta:
        return ""
    lines = ["", "## 5. Runtime Control"]
    if "active_lease" in runtime_meta:
        lease = runtime_meta["active_lease"]
        lines.append(f"- Active lease: pid={lease.get('pid', 'unknown')} state={lease.get('state', 'RUNNING')}")
    if "parked" in runtime_meta:
        parked = runtime_meta["parked"]
        lines.append(f"- Parked: {parked.get('reason')} @ {parked.get('effective_stage')}")
    if "exit_status" in runtime_meta:
        ex = runtime_meta["exit_status"]
        suffix = ""
        if ex.get("event_seq") is not None and int(ex["event_seq"]) < current_seq:
            suffix = f" (superseded; current seq={current_seq})"
        lines.append(f"- Last exit: code={ex.get('exit_code')} reason={ex.get('reason')}{suffix}")
    return "\n".join(lines)


def _count_jsonl_lines(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines()) if path.is_file() else 0


def _cmd_brief(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    state = RunStore(run_dir).load_state()
    policy = _load_run_policy(run_dir)
    usd_pct = round(100.0 * state.budget_usd_spent / max(policy.llm_cost_usd_full, 1e-6), 1)
    gpu_pct = round(100.0 * state.budget_gpu_hours_spent / max(policy.full_scale_gpu_hours_cap, 1e-6), 1)
    runtime_section = _format_runtime_brief_section(_collect_runtime_metadata(run_dir), state.last_seq)
    print(
        f"# Morning Lab Brief: {state.run_id}\n"
        f"## 1. Active Checkpoint\n"
        f"- State: {state.fsm_state.value} | Pending: {state.pending_checkpoint or 'none'} | Active: {state.active_cluster_id or 'none'}\n"
        f"## 2. Portfolio Progress & Memory\n"
        f"- Clusters tried: {state.clusters_tried}/{policy.max_clusters_tried} | Sealed evals: {state.sealed_eval_invocations}/1 ({state.sealed_eval_status})\n"
        f"- Memory cards: ECL={_count_jsonl_lines(run_dir / 'ecl_confounders.jsonl')}, ERL={_count_jsonl_lines(run_dir / 'erl_refutations.jsonl')}\n"
        f"## 3. Budget Utilization\n"
        f"- USD: ${state.budget_usd_spent:.2f} / ${policy.llm_cost_usd_full:.2f} ({usd_pct}%) | GPU-hr: {state.budget_gpu_hours_spent:.2f} / {policy.full_scale_gpu_hours_cap:.2f} ({gpu_pct}%)\n"
        f"## 4. Contract Integrity\n"
        f"- research_contract.sha256: {_contract_status_line(run_dir, state)}{runtime_section}"
    )
    return int(ExitCode.OK)


def _cmd_inspect(args: argparse.Namespace) -> int:
    state = RunStore(Path(args.run_dir)).load_state()
    entry = state.clusters.get(args.cluster)
    if entry is None:
        raise ContractError(f"Cluster {args.cluster!r} not found in run {state.run_id}.")
    print(json.dumps(entry, indent=2))
    return int(ExitCode.OK)


def _parse_event_payload(args: argparse.Namespace) -> dict[str, Any]:
    if args.payload_file:
        parsed = json.loads(Path(args.payload_file).read_text(encoding="utf-8"))
    elif args.payload_json:
        parsed = json.loads(args.payload_json)
    else:
        parsed = {}
    if not isinstance(parsed, dict):
        raise ContractError("Event payload must be a JSON object.")
    return parsed


def _cmd_step(args: argparse.Namespace) -> int:
    from cbe.runtime.hitl import is_benchmark_sealed

    run_dir = Path(args.run_dir)
    _reject_if_runner_active(run_dir)
    store = RunStore(run_dir)
    if is_benchmark_sealed(run_dir, store.load_state()):
        raise IsolationViolationError("Manual cbe step is forbidden on benchmark_sealed runs.")
    policy = _load_run_policy(run_dir)
    state, event = store.commit_event(
        "FSM_EVENT",
        {"kind": args.event, "payload": _parse_event_payload(args)},
        lambda cur, ev: apply_event_dict(cur, ev, policy),
    )
    print(json.dumps({"seq": event["seq"], "state": state.fsm_state.value, "directives": state.last_directives}, indent=2))
    return _sync_exit_status(run_dir, state)


def _cmd_override(args: argparse.Namespace) -> int:
    from cbe.runtime.hitl import assert_human_controls_allowed

    run_dir = Path(args.run_dir)
    _reject_if_runner_active(run_dir)
    store = RunStore(run_dir)
    assert_human_controls_allowed(run_dir, store.load_state())
    legal = CHECKPOINT_LEGAL_VERBS.get(args.checkpoint, frozenset())
    if args.action not in legal:
        raise ContractError(f"Illegal action {args.action!r} for checkpoint {args.checkpoint}; allowed={sorted(legal)}")
    policy = _load_run_policy(run_dir)
    state, event = store.commit_event(
        "HUMAN_OVERRIDE",
        {"checkpoint": args.checkpoint, "action": args.action, "reason": args.reason, "signed_by": args.signed_by},
        lambda cur, ev: apply_event_dict(cur, ev, policy),
    )
    print(f"Recorded signed override ({args.checkpoint}: {args.action}) at seq={event['seq']} -> state={state.fsm_state.value}")
    return _sync_exit_status(run_dir, state)


def _cmd_check_drift(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    store = RunStore(run_dir)
    policy = _load_run_policy(run_dir)
    state = store.load_state()
    effective_state = state.return_state if state.fsm_state in {FsmState.WAIT_HUMAN, FsmState.WAIT_WORKER, FsmState.RECONCILE} and state.return_state else state.fsm_state
    contract_dir = run_dir / "clusters" / args.cluster
    if effective_state in _TERMINAL_STATES:
        verify_contract_lock(contract_dir, args.expected_sha, require_all_three=True)
        print(json.dumps({"cluster": args.cluster, "contract_verified": True, "sha256": args.expected_sha, "terminal_readonly": True}))
        return int(ExitCode.OK)
    if effective_state not in _LOCKED_ACTIVE_STATES and state.fsm_state is not FsmState.CONTRACT_DRIFT_HALT:
        raise ContractError(f"Contract not sealed for ARIS yet at state {state.fsm_state.value}.")
    try:
        verify_contract_lock(contract_dir, args.expected_sha, require_all_three=True)
    except ContractDriftError:
        if state.fsm_state is not FsmState.CONTRACT_DRIFT_HALT:
            _reject_if_runner_active(run_dir)
            store.commit_event(
                "FSM_EVENT",
                {"kind": "CONTRACT_DRIFT_DETECTED", "payload": {"cluster_id": args.cluster}},
                lambda cur, ev: apply_event_dict(cur, ev, policy),
            )
        raise
    print(json.dumps({"cluster": args.cluster, "contract_verified": True, "sha256": args.expected_sha}))
    return int(ExitCode.OK)


def _commit_extract_results(run_dir: Path, summary: list[dict[str, Any]]) -> None:
    ecl_sigs = EpistemicMemory(run_dir).ecl_signatures()
    filtered = [row for row in summary if str(row["featured"] or "").strip().lower() not in ecl_sigs]
    atomic_write_json(run_dir / "workspace" / "extract_candidates.json", {"candidates": filtered})
    store = RunStore(run_dir)
    policy = _load_run_policy(run_dir)
    if store.load_state().fsm_state is FsmState.S0_INIT:
        store.commit_event("FSM_EVENT", {"kind": "COMPAT_VERIFIED", "payload": {}}, lambda c, e: apply_event_dict(c, e, policy))
    if store.load_state().fsm_state is FsmState.S1_EXTRACT:
        store.commit_event("FSM_EVENT", {"kind": "EXTRACT_DONE", "payload": {"candidate_count": len(filtered)}}, lambda c, e: apply_event_dict(c, e, policy))
    summary[:] = filtered


def _cmd_extract(args: argparse.Namespace) -> int:
    if args.run_dir:
        run_dir = Path(args.run_dir)
        _reject_if_runner_active(run_dir)
        cur_state = RunStore(run_dir).load_state()
        if cur_state.fsm_state not in {FsmState.S0_INIT, FsmState.S1_EXTRACT}:
            raise ContractError(
                f"cbe extract --run-dir requires S0_INIT or S1_EXTRACT, got {cur_state.fsm_state.value}; "
                "emit `cbe step --event QUEUE_EMPTY` from S2_PORTFOLIO_SELECT first."
            )
    pairs = build_tier_a1_contrast_pairs(ExtractQuery(args.topic, args.venue, args.cutoff_year, top_k_per_tier=args.top))
    summary = [
        {"venue": p.shared_venue, "year": p.shared_year, "featured": p.featured_paper.get("title"),
         "featured_tier": p.featured_paper.get("tier"), "regular": p.regular_peer.get("title")}
        for p in pairs if not is_engineering_noise(str(p.featured_paper.get("title") or ""))
    ]
    if args.run_dir:
        _commit_extract_results(Path(args.run_dir), summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return int(ExitCode.OK)


def _verify_export_note_run_consistency(run_dir: Path, cluster_id: str, gate_b: GateB) -> None:
    state = RunStore(run_dir).load_state()
    if state.fsm_state is not FsmState.S11A_DIAG_NOTE:
        raise ContractError(f"export-note requires S11A_DIAG_NOTE when --run-dir is passed, got {state.fsm_state.value}.")
    recorded_gb = (state.clusters.get(cluster_id) or {}).get("last_gate_b_state")
    if recorded_gb and recorded_gb != gate_b.value:
        raise ContractError(f"export-note --gate-b {gate_b.value!r} mismatches recorded last_gate_b_state {recorded_gb!r}.")
    if gate_b is GateB.DISCONFIRMED:
        ecl_path = EpistemicMemory(run_dir).ecl_path
        if ecl_path.is_file():
            for line in ecl_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                parsed = json.loads(line)
                if str(parsed.get("cluster_id") or "") == cluster_id or cluster_id in (parsed.get("source_papers") or ()):
                    raise ContractError(f"OT2 violation: DISCONFIRMED cluster {cluster_id!r} appears in ECL.")


def _cmd_export_note(args: argparse.Namespace) -> int:
    gate_b = GateB(args.gate_b)
    if args.run_dir:
        _verify_export_note_run_consistency(Path(args.run_dir), args.cluster, gate_b)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_diagnostic_note_markdown(args.cluster, gate_b, args.summary, args.artifact or ()), encoding="utf-8")
    print(f"Exported zero-GPU diagnostic note -> {out_path}")
    return int(ExitCode.OK)


def _prompt_tty_consent(prompt: str) -> bool:
    try:
        return input(prompt).strip().lower() in {"y", "yes"}
    except EOFError:
        return False


def _resolve_auto_install_flag(auto_flag: bool, no_auto_flag: bool, offline_flag: bool) -> None:
    if auto_flag and no_auto_flag:
        raise ContractError("Cannot pass both --auto-install-aris and --no-auto-install.")
    if auto_flag and offline_flag:
        raise ContractError("Cannot pass both --auto-install-aris and --offline.")


def _opt_path(raw: str | None, fallback: str | None = None) -> Path | None:
    chosen = raw or fallback
    return Path(chosen) if chosen else None


def _resolve_aris_mode(args: argparse.Namespace, aris_cfg: Any | None) -> tuple[bool, bool, bool]:
    auto_flag = bool(getattr(args, "auto_install_aris", False))
    no_auto = bool(getattr(args, "no_auto_install", False))
    offline_flag = bool(getattr(args, "offline", False))
    _resolve_auto_install_flag(auto_flag, no_auto, offline_flag)
    explicit_auto = auto_flag or no_auto
    cfg_auto = aris_cfg.auto_install if aris_cfg else False
    cfg_offline = aris_cfg.offline if aris_cfg else False
    auto_install = auto_flag if explicit_auto else cfg_auto
    offline = offline_flag or cfg_offline or (no_auto and aris_cfg is None)
    return auto_install, offline, explicit_auto


def _build_aris_options(
    args: argparse.Namespace, *, interactive_tty: bool = False, aris_cfg: Any | None = None
) -> Any:
    from cbe.runtime.aris_bootstrap import ArisBootstrapOptions

    auto_install, offline, explicit_auto = _resolve_aris_mode(args, aris_cfg)
    use_prompt = interactive_tty and not explicit_auto and sys.stdin.isatty()
    lock_raw = getattr(args, "lock", None) or getattr(args, "aris_lock", None)
    return ArisBootstrapOptions(
        aris_root=_opt_path(getattr(args, "aris_root", None)),
        anti_autoresearch_root=_opt_path(getattr(args, "anti_autoresearch_root", None)),
        lock_path=_opt_path(lock_raw, aris_cfg.aris_lock_path if aris_cfg else None),
        cache_root=_opt_path(getattr(args, "cache_dir", None), aris_cfg.cache_dir if aris_cfg else None),
        workspace_dir=_opt_path(getattr(args, "workspace", None)),
        auto_install=auto_install,
        offline=offline,
        benchmark_sealed=_is_benchmark_mode(bool(getattr(args, "benchmark_mode", False))),
        interactive_confirm=_prompt_tty_consent if use_prompt else None,
    )


def _format_aris_report(report: Any) -> dict[str, Any]:
    return {
        "ready": report.ready,
        "source": report.source,
        "aris_root": str(report.aris_root) if report.aris_root else None,
        "anti_autoresearch_root": str(report.anti_autoresearch_root) if report.anti_autoresearch_root else None,
        "lock_path": str(report.lock_path),
        "aris_commit": report.aris_commit,
        "anti_autoresearch_commit": report.anti_autoresearch_commit,
        "custom_local_pin": report.custom_local_pin,
        "issues": list(report.issues),
    }


def _cmd_aris_check(args: argparse.Namespace) -> int:
    from cbe.runtime.aris_bootstrap import check_aris_installation

    report = check_aris_installation(_build_aris_options(args))
    print(json.dumps(_format_aris_report(report), indent=2))
    return int(ExitCode.OK) if report.ready else int(ExitCode.CONFIG_OR_CONTRACT_ERROR)


def _cmd_aris_install(args: argparse.Namespace) -> int:
    from cbe.runtime.aris_bootstrap import resolve_or_bootstrap_aris

    verified, report = resolve_or_bootstrap_aris(_build_aris_options(args, interactive_tty=True))
    print(json.dumps({"verified_commit": verified.commit, **_format_aris_report(report)}, indent=2))
    return int(ExitCode.OK)


def _cmd_aris_pin_local(args: argparse.Namespace) -> int:
    from cbe.runtime.aris_bootstrap import pin_local_aris_checkout

    out_lock = pin_local_aris_checkout(
        Path(args.aris_root),
        Path(args.anti_autoresearch_root),
        Path(args.out),
        benchmark_sealed=_is_benchmark_mode(bool(args.benchmark_mode)),
    )
    print(json.dumps({"lock_path": str(out_lock), "custom_local_pin": True}, indent=2))
    return int(ExitCode.OK)


def _validate_run_target_p_accept(run_dir: Path, target_p_accept: float | None, benchmark_mode: bool) -> None:
    if target_p_accept is None:
        return
    from cbe.runtime.hitl import is_benchmark_sealed

    if benchmark_mode or is_benchmark_sealed(run_dir, RunStore(run_dir).load_state()):
        raise IsolationViolationError("target_p_accept is forbidden in benchmark_sealed mode.")


def _autonomous_spec_kwargs(args: argparse.Namespace | None) -> dict[str, Any]:
    if args is None:
        return {}
    return {
        "research_model": getattr(args, "research_model", None),
        "sealed_model": getattr(args, "sealed_model", None),
        "custom_codex_config": _opt_path(getattr(args, "codex_config", None)),
        "refs_dir": _opt_path(getattr(args, "refs_dir", None)),
        "sealed_refs_dir": _opt_path(getattr(args, "sealed_refs_dir", None)),
        "executor_kind": str(getattr(args, "executor", "local") or "local"),
        "oci_image": getattr(args, "oci_image", None),
        "ssh_host": getattr(args, "ssh_host", None),
        "ssh_remote_dir": getattr(args, "ssh_remote_dir", None),
    }


def _build_falsification_config(args: argparse.Namespace, benchmark_mode: bool) -> Any:
    from cbe.runtime.config import FalsificationConfig, validate_falsification_config

    raw = FalsificationConfig(
        engine=str(getattr(args, "engine", "auto") or "auto"),
        falsifier_mode=str(getattr(args, "falsifier_mode", "same-model") or "same-model"),
        critic_model=getattr(args, "critic_model", None),
        max_falsifier_rounds=int(getattr(args, "max_falsifier_rounds", 1)),
        wave_budget=int(getattr(args, "wave_budget", 2)),
        wave_max_explore_frac=float(getattr(args, "wave_max_explore_frac", 0.75)),
        holdout_fraction=float(getattr(args, "holdout_fraction", 0.20)),
        alpha=float(getattr(args, "alpha", 0.05)),
        rollback_on_fail=bool(getattr(args, "rollback_on_fail", True)),
        workspace_final=bool(getattr(args, "workspace_final", False)),
    )
    solver_model = getattr(args, "research_model", None) or getattr(args, "model", None)
    return validate_falsification_config(raw, solver_model=solver_model, benchmark_sealed=benchmark_mode)


def _cmd_run(args: argparse.Namespace) -> int:
    from cbe.runtime.controller import ControllerRunSpec, ResearchController

    run_dir = Path(args.run_dir)
    benchmark_mode = _is_benchmark_mode(bool(args.benchmark_mode))
    _validate_run_target_p_accept(run_dir, args.target_p_accept, benchmark_mode)
    f_cfg = _build_falsification_config(args, benchmark_mode)
    runtime_cfg = _resolve_runtime_config(run_dir, args.runtime_config)
    spec = ControllerRunSpec(
        run_dir=run_dir, runtime_config=runtime_cfg, outer_policy=_load_run_policy(run_dir),
        aris_options=_build_aris_options(args, aris_cfg=runtime_cfg.aris),
        require_aris=bool(args.require_aris), workspace_dir=_opt_path(args.workspace),
        deliverable=args.deliverable, workspace_profile=args.workspace_profile,
        auto_seal=bool(args.auto_seal), unattended_enabled=True if args.unattended else None,
        no_dwell=bool(args.no_dwell), max_ticks=args.max_ticks,
        benchmark_sealed=benchmark_mode, continue_run=bool(args.continue_run),
        target_p_accept=args.target_p_accept,
        evaluator_model=args.model, evaluator_base_url=args.base_url,
        evaluator_api_key=args.api_key, evaluator_reasoning_effort=args.reasoning_effort,
        falsification_config=f_cfg,
        claim_expansion=bool(getattr(args, "claim_expansion", False)),
        **_autonomous_spec_kwargs(args),
    )
    res = ResearchController(spec).run()
    print(json.dumps({
        "exit_code": res.exit_code, "reason": res.reason, "final_state": res.final_state.value,
        "ticks_executed": res.ticks_executed, "p_accept": res.p_accept, "target_met": res.target_met,
        "receipt_path": str(res.receipt_path) if res.receipt_path else None,
    }))
    return int(res.exit_code)


def _resolve_gate_stage(state: RunState, requested: str | None) -> str:
    expected_by_state = {
        FsmState.S4_GATE_1_5_EVAL: "Gate_1_5_Pre_Probe",
        FsmState.S10_GATE_4_5_EVAL: "Gate_4_5_Post_Probe_ScaleUp",
    }
    expected = expected_by_state.get(state.fsm_state)
    if expected is None:
        raise ContractError(f"cbe gate requires S4_GATE_1_5_EVAL or S10_GATE_4_5_EVAL, got {state.fsm_state.value}.")
    if requested is not None and requested != expected:
        raise ContractError(f"Gate stage {requested!r} mismatches state {state.fsm_state.value} (expected {expected!r}).")
    return expected


def _build_gate_request(args: argparse.Namespace, state: RunState, gate_stage: str, evaluator: Any) -> Any:
    from cbe.runtime.stages import (
        GateExecutionRequest,
        build_gate_execution_context,
        load_ledger_from_file,
        load_operator_lock_file,
        load_peers_from_file,
    )

    run_dir = Path(args.run_dir)
    peers_path = Path(args.peers_file)
    policy_path = _resolve_gate_policy_path(run_dir)
    prev_record = json.loads(Path(args.previous_record).read_text(encoding="utf-8")) if args.previous_record else None
    lock_path = Path(args.operator_lock_file) if args.operator_lock_file else None
    return GateExecutionRequest(
        run_dir=run_dir, cluster_id=state.active_cluster_id or "CL-000", gate_stage=gate_stage,
        ledger=load_ledger_from_file(
            Path(args.ledger_file), venue=state.venue or "ICLR", year=state.year or 2026, cluster_id=state.active_cluster_id
        ),
        peers=load_peers_from_file(peers_path), evaluator=evaluator,
        gate_policy_path=policy_path,
        context=build_gate_execution_context(policy_path, peers_path, args.model, seed=args.seed, profile=args.profile),
        previous_record=prev_record, operator_lock=load_operator_lock_file(lock_path),
    )


def _handle_subagent_pending(
    run_dir: Path,
    exc: Any,
    *,
    domain: int,
    model_spec: str,
    event_seq: int,
) -> int:
    from cbe.runtime.config import write_exit_status
    from cbe.runtime.stages import export_pending_subagent_tasks

    details = export_pending_subagent_tasks(exc, run_dir, domain=domain, model_spec=model_spec)
    code = int(ExitCode.AWAITING_WORKER)
    write_exit_status(run_dir, code, "AWAITING_WORKER", details=details, event_seq=event_seq)
    print(json.dumps({"exit_code": code, "reason": "AWAITING_WORKER", **details}, indent=2))
    return code


def _cmd_gate(args: argparse.Namespace) -> int:
    from p_accept.evaluators.subagent import SubagentTasksPending

    from cbe.runtime.evaluators import build_runtime_evaluator
    from cbe.runtime.journal import OperationJournal
    from cbe.runtime.stages import GateService

    run_dir = Path(args.run_dir)
    _reject_if_runner_active(run_dir)
    store = RunStore(run_dir)
    state = store.load_state()
    gate_stage = _resolve_gate_stage(state, args.gate_stage)
    active_cluster = state.clusters.get(state.active_cluster_id) if state.active_cluster_id else None
    if gate_stage == "Gate_4_5_Post_Probe_ScaleUp" and active_cluster and active_cluster.get("claim_expansion_enabled", False):
        raise ContractError(
            "Standalone `cbe gate` cannot advance Gate 4.5 while claim_expansion_enabled=True; use `cbe run --continue`."
        )
    policy = _load_run_policy(run_dir)
    with OperationJournal(run_dir) as journal:
        ev_runner = build_runtime_evaluator(args.model, journal=journal, domain=1, base_url=args.base_url, api_key=args.api_key, reasoning_effort=args.reasoning_effort, stage=gate_stage)
        try:
            vetted, ev = GateService.run_gate(_build_gate_request(args, state, gate_stage, ev_runner), journal)
        except SubagentTasksPending as exc:
            return _handle_subagent_pending(run_dir, exc, domain=1, model_spec=args.model, event_seq=state.last_seq)
    reducer = lambda cur, raw: apply_event_dict(cur, raw, policy)
    store.commit_event("GATE_RECORDED", {"gate_stage": gate_stage, "routing_decision": vetted.get("routing_decision")}, reducer)
    next_state, event = store.commit_event("FSM_EVENT", {"kind": ev.kind, "payload": dict(ev.payload)}, reducer)
    print(json.dumps({
        "gate_stage": gate_stage, "routing_decision": vetted.get("routing_decision"),
        "cache_hit": bool(vetted.get("cache_hit")), "failed_conditions": list(vetted.get("failed_conditions") or ()),
        "seq": event["seq"], "state": next_state.fsm_state.value,
    }, indent=2))
    return _sync_exit_status(run_dir, next_state)


def _load_router_projection_and_context(projection_path: Path) -> tuple[Any, Any]:
    from cbe.adapters.evidence_gap_router import (
        EvidenceGraph,
        ManuscriptProjection,
        RouterContext,
        build_normalized_evidence_graph,
    )

    raw = json.loads(projection_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ContractError(f"Projection JSON must be an object: {projection_path}")
    projection = ManuscriptProjection(
        paper_key=str(raw["paper_key"]),
        blind_text=str(raw["blind_text"]),
        visibility=dict(raw.get("visibility") or {}),
        image_paths=tuple(str(p) for p in (raw.get("image_paths") or ())),
    )
    raw_edges = [tuple(str(x) for x in pair) for pair in (raw.get("extra_edges") or ())]
    claims = raw.get("claims") or ()
    graph = build_normalized_evidence_graph(claims, extra_edges=raw_edges) if claims or raw_edges else EvidenceGraph(frozenset(), {})
    context = RouterContext(
        graph=graph,
        expected_contract_claim_ids=frozenset(str(c) for c in (raw.get("expected_contract_claim_ids") or ())),
        trusted_span_registry={str(k): str(v) for k, v in (raw.get("trusted_span_registry") or {}).items()},
        gpu_hours_cap=float(raw.get("gpu_hours_cap", 4.0)),
    )
    return projection, context


def _cmd_router(args: argparse.Namespace) -> int:
    from p_accept.evaluators.subagent import SubagentTasksPending

    from cbe.runtime.evaluators import build_runtime_evaluator
    from cbe.runtime.journal import OperationJournal
    from cbe.runtime.stages import RouterExecutionRequest, RouterScheduler

    run_dir = Path(args.run_dir)
    _reject_if_runner_active(run_dir)
    store = RunStore(run_dir)
    state = store.load_state()
    policy = _load_run_policy(run_dir)
    projection, router_ctx = _load_router_projection_and_context(Path(args.projection_file))
    excerpt = Path(args.manuscript_excerpt_file).read_text(encoding="utf-8")
    with OperationJournal(run_dir) as journal:
        ev_runner = build_runtime_evaluator(
            args.model, journal=journal, domain=2, base_url=args.base_url,
            api_key=args.api_key, reasoning_effort=args.reasoning_effort, stage="evidence_gap_router",
        )
        req = RouterExecutionRequest(
            run_dir=run_dir, projection=projection, manuscript_excerpt=excerpt,
            evaluator=ev_runner, router_context=router_ctx, manuscript_pdf_sha256=args.pdf_sha256,
        )
        try:
            _bundle, outcome = RouterScheduler.run_router(req, journal)
        except SubagentTasksPending as exc:
            return _handle_subagent_pending(run_dir, exc, domain=2, model_spec=args.model, event_seq=state.last_seq)
    next_state, event = store.commit_event(
        "FSM_EVENT",
        {"kind": outcome.event_kind, "payload": dict(outcome.payload)},
        lambda cur, raw: apply_event_dict(cur, raw, policy),
    )
    print(json.dumps({
        "route": outcome.payload.get("route"),
        "seq": event["seq"],
        "state": next_state.fsm_state.value,
        "artifacts": dict(outcome.artifacts),
    }, indent=2))
    return _sync_exit_status(run_dir, next_state)


def _cmd_pause(args: argparse.Namespace) -> int:
    from cbe.runtime.hitl import InterruptController

    target = InterruptController.request_pause_file(Path(args.run_dir), reason=args.reason, force_now=bool(args.now))
    print(json.dumps({"paused_requested": True, "path": str(target), "reason": args.reason, "force_now": bool(args.now)}))
    return int(ExitCode.OK)


def _build_inject_envelope(args: argparse.Namespace) -> dict[str, Any]:
    if args.file:
        envelope = json.loads(Path(args.file).read_text(encoding="utf-8"))
        if not isinstance(envelope, dict):
            raise ContractError("Inject envelope file must contain a JSON object.")
        return envelope
    if not args.kind:
        raise ContractError("cbe inject requires either --file or --kind.")
    payload = json.loads(args.payload_json) if args.payload_json else {}
    if not isinstance(payload, dict):
        raise ContractError("--payload-json must decode to a JSON object.")
    return {
        "input_id": args.input_id or f"inp-{uuid.uuid4().hex[:16]}",
        "kind": args.kind,
        "payload": payload,
        "submitted_by": args.author,
    }


def _cmd_inject(args: argparse.Namespace) -> int:
    from cbe.runtime.hitl import HumanInbox

    run_dir = Path(args.run_dir)
    state = RunStore(run_dir).load_state()
    if args.cluster_id and state.active_cluster_id and args.cluster_id != state.active_cluster_id:
        raise ContractError(f"--cluster-id {args.cluster_id!r} mismatches active cluster {state.active_cluster_id!r}.")
    envelope = _build_inject_envelope(args)
    target = HumanInbox.enqueue_human_input(run_dir, envelope, state=state)
    print(json.dumps({"enqueued": True, "input_id": envelope["input_id"], "kind": envelope["kind"], "path": str(target)}))
    return int(ExitCode.OK)


def _parse_campaign_spec(campaign_dir: Path, spec_path: Path, benchmark_mode: bool) -> Any:
    from cbe.runtime.controller import CampaignClusterSpec, CampaignSpec

    raw = json.loads(spec_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ContractError("Campaign spec JSON must be an object.")
    candidates = tuple(
        CampaignClusterSpec(
            str(it["cluster_id"]), str(it["lineage_id"]), str(it["assumption_hash"]),
            tuple(str(c) for c in it["primary_claim_ids"]), str(it["topic"]), str(it["venue"]), int(it["year"]),
        )
        for it in raw.get("candidates") or ()
    )
    return CampaignSpec(
        campaign_dir=campaign_dir, candidates=candidates,
        target_p_accept=float(raw.get("target_p_accept", 0.75)),
        max_sealed_lineages=int(raw.get("max_sealed_lineages", 1)),
        max_lineages_started=int(raw.get("max_lineages_started", 5)),
        allow_extended_lineages=bool(raw.get("allow_extended_lineages", False)),
        global_budget_usd=float(raw.get("global_budget_usd", 300.0)),
        global_budget_gpu_hours=float(raw.get("global_budget_gpu_hours", 80.0)),
        switch_on_h4_park=bool(raw.get("switch_on_h4_park", True)),
        benchmark_sealed=benchmark_mode or bool(raw.get("benchmark_sealed", False)),
        isolate_per_task=bool(raw.get("isolate_per_task", True)),
    )


def _init_lineage_dir(lineage_dir: Path, cand: Any) -> None:
    store = RunStore(lineage_dir)
    if store.state_path.exists():
        return
    store.ensure_layout()
    _copy_default_configs(lineage_dir)
    initial = RunState(cand.lineage_id, cand.lineage_id, OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S0_INIT, venue=cand.venue, year=cand.year, topic=cand.topic)
    store.append_event("RUN_INITIALIZED", initial.to_dict(), seq=1)
    initial.last_seq = 1
    store.save_state(initial)


def _build_isolated_run_cmd(lineage_dir: Path, args: argparse.Namespace | None) -> list[str]:
    cmd = [sys.executable, "-m", "cbe.cli", "run", "--run-dir", str(lineage_dir)]
    if args is None:
        return cmd
    str_flags = (
        ("runtime_config", "--runtime-config"), ("model", "--model"), ("base_url", "--base-url"),
        ("api_key", "--api-key"), ("reasoning_effort", "--reasoning-effort"), ("research_model", "--research-model"),
        ("sealed_model", "--sealed-model"), ("refs_dir", "--refs-dir"), ("sealed_refs_dir", "--sealed-refs-dir"),
        ("codex_config", "--codex-config"), ("oci_image", "--oci-image"), ("ssh_host", "--ssh-host"),
        ("ssh_remote_dir", "--ssh-remote-dir"), ("executor", "--executor"), ("deliverable", "--deliverable"),
        ("workspace", "--workspace"), ("workspace_profile", "--workspace-profile"), ("engine", "--engine"),
        ("falsifier_mode", "--falsifier-mode"), ("critic_model", "--critic-model"),
    )
    for attr, flag in str_flags:
        val = getattr(args, attr, None)
        if val:
            cmd.extend([flag, str(val)])
    bool_flags = (
        ("require_aris", "--require-aris"), ("auto_seal", "--auto-seal"), ("no_dwell", "--no-dwell"),
        ("unattended", "--unattended"), ("benchmark_mode", "--benchmark-mode"), ("workspace_final", "--workspace-final"),
        ("claim_expansion", "--claim-expansion"),
    )
    for attr, flag in bool_flags:
        if getattr(args, attr, False):
            cmd.append(flag)
    if getattr(args, "rollback_on_fail", True) is False:
        cmd.append("--no-rollback-on-fail")
    for attr, flag in (("max_ticks", "--max-ticks"), ("max_falsifier_rounds", "--max-falsifier-rounds"), ("wave_budget", "--wave-budget"), ("wave_max_explore_frac", "--wave-max-explore-frac"), ("holdout_fraction", "--holdout-fraction"), ("alpha", "--alpha")):
        val = getattr(args, attr, None)
        if val is not None:
            cmd.extend([flag, str(val)])
    return cmd


def _run_lineage_subprocess(lineage_dir: Path, args: argparse.Namespace | None) -> Any:
    from cbe.runtime.controller import ControllerResult

    cmd = _build_isolated_run_cmd(lineage_dir, args)
    proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", check=False, shell=False)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    payload = json.loads(lines[-1]) if lines and lines[-1].startswith("{") else {}
    raw_receipt = payload.get("receipt_path")
    return ControllerResult(
        exit_code=int(payload.get("exit_code", proc.returncode)),
        reason=str(payload.get("reason") or (proc.stderr.strip() or f"SUBPROCESS_RC_{proc.returncode}")),
        final_state=FsmState(str(payload.get("final_state", FsmState.S0_INIT.value))),
        ticks_executed=int(payload.get("ticks_executed", 0)),
        p_accept=float(payload["p_accept"]) if payload.get("p_accept") is not None else None,
        target_met=payload.get("target_met"),
        receipt_path=Path(raw_receipt) if raw_receipt else None,
    )


def _run_campaign_lineage(lineage_dir: Path, cand: Any, args: argparse.Namespace | None = None, *, isolate_per_task: bool = False) -> Any:
    from cbe.runtime.controller import ControllerRunSpec, ResearchController

    _init_lineage_dir(lineage_dir, cand)
    if isolate_per_task:
        return _run_lineage_subprocess(lineage_dir, args)
    runtime_cfg = _resolve_runtime_config(lineage_dir, getattr(args, "runtime_config", None) if args is not None else None)
    aris_opts = _build_aris_options(args, aris_cfg=runtime_cfg.aris) if args is not None else None
    unattended_enabled = True if (args is not None and getattr(args, "unattended", False)) else None
    spec = ControllerRunSpec(
        lineage_dir,
        runtime_cfg,
        _load_run_policy(lineage_dir),
        aris_options=aris_opts,
        require_aris=bool(getattr(args, "require_aris", False)) if args is not None else False,
        auto_seal=bool(getattr(args, "auto_seal", False)) if args is not None else False,
        no_dwell=bool(getattr(args, "no_dwell", False)) if args is not None else False,
        max_ticks=getattr(args, "max_ticks", None) if args is not None else None,
        unattended_enabled=unattended_enabled,
        evaluator_model=getattr(args, "model", None) if args is not None else None,
        evaluator_base_url=getattr(args, "base_url", None) if args is not None else None,
        evaluator_api_key=getattr(args, "api_key", None) if args is not None else None,
        evaluator_reasoning_effort=getattr(args, "reasoning_effort", None) if args is not None else None,
        claim_expansion=bool(getattr(args, "claim_expansion", False)) if args is not None else False,
        **_autonomous_spec_kwargs(args),
    )
    return ResearchController(spec).run()


def _cmd_campaign(args: argparse.Namespace) -> int:
    from cbe.runtime.controller import CampaignController, _validate_campaign_spec, _write_or_verify_manifest

    campaign_dir = Path(args.campaign_dir)
    spec = _parse_campaign_spec(campaign_dir, Path(args.spec_file), _is_benchmark_mode(bool(args.benchmark_mode)))
    _validate_campaign_spec(spec)
    campaign_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = _write_or_verify_manifest(spec)
    if args.dry_run:
        print(json.dumps({"manifest_path": str(manifest_path), "candidates": len(spec.candidates), "dry_run": True}))
        return int(ExitCode.OK)
    isolate = bool(args.isolate_per_task) if getattr(args, "isolate_per_task", None) is not None else spec.isolate_per_task
    outcome = CampaignController(spec).run(
        lambda lineage_dir, cand: _run_campaign_lineage(lineage_dir, cand, args, isolate_per_task=isolate)
    )
    print(json.dumps({"exit_code": outcome.exit_code, "reason": outcome.termination_reason, "disclosure_path": str(outcome.disclosure_path)}))
    return int(outcome.exit_code)


def _cmd_resume(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    _reject_if_runner_active(run_dir)
    store = RunStore(run_dir)
    policy = _load_run_policy(run_dir)
    with store.acquire_lock():
        state, replayed = store.recover_locked(lambda cur, ev: apply_event_dict(cur, ev, policy))
    print(f"Recovered {state.run_id} at {state.fsm_state.value} (replayed={replayed} event(s), last_seq={state.last_seq})")
    return _sync_exit_status(run_dir, state)


def _register_run_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    sub.add_parser("check-compat", help="Verify frozen P-Accept v4_1/v4_1p prompt bundle SHA-256").set_defaults(func=_cmd_check_compat)
    p_init = sub.add_parser("init", help="Initialize a crash-safe CBE run directory")
    p_init.add_argument("--run-dir", required=True)
    p_init.add_argument("--run-id", required=True)
    p_init.add_argument("--lineage-id", default=None)
    p_init.add_argument("--mode", choices=[m.value for m in OperatingMode], default=None)
    p_init.add_argument("--venue", default=None)
    p_init.add_argument("--year", type=int, default=None)
    p_init.add_argument("--topic", default=None)
    p_init.add_argument("--aris-lock", default=None)
    p_init.add_argument("--benchmark-mode", action="store_true")
    p_init.add_argument("--allow-human-inbox", action="store_true")
    p_init.set_defaults(func=_cmd_init)
    p_status = sub.add_parser("status", help="Show current FSM state")
    p_status.add_argument("--run-dir", required=True)
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=_cmd_status)
    p_brief = sub.add_parser("brief", help="Render Morning Lab Brief")
    p_brief.add_argument("--run-dir", required=True)
    p_brief.set_defaults(func=_cmd_brief)
    p_inspect = sub.add_parser("inspect", help="Inspect runtime counters for one cluster")
    p_inspect.add_argument("--run-dir", required=True)
    p_inspect.add_argument("--cluster", required=True)
    p_inspect.set_defaults(func=_cmd_inspect)


def _register_action_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_step = sub.add_parser("step", help="Apply one deterministic FSM event atomically")
    p_step.add_argument("--run-dir", required=True)
    p_step.add_argument("--event", required=True)
    p_step.add_argument("--payload-json", default=None)
    p_step.add_argument("--payload-file", default=None)
    p_step.set_defaults(func=_cmd_step)
    p_ovr = sub.add_parser("override", help="Record a signed PI checkpoint override and advance WAIT_HUMAN")
    p_ovr.add_argument("--run-dir", required=True)
    p_ovr.add_argument("--checkpoint", choices=["H1", "H2", "H3", "H4"], required=True)
    p_ovr.add_argument("--action", required=True)
    p_ovr.add_argument("--reason", required=True)
    p_ovr.add_argument("--signed-by", required=True)
    p_ovr.set_defaults(func=_cmd_override)
    p_drift = sub.add_parser("check-drift", help="Verify 3-epoch Merkle contract lock and halt on drift")
    p_drift.add_argument("--run-dir", required=True)
    p_drift.add_argument("--cluster", required=True)
    p_drift.add_argument("--expected-sha", required=True)
    p_drift.set_defaults(func=_cmd_check_drift)


def _register_artifact_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_ext = sub.add_parser("extract", help="Run L1 contrastive preset retrieval with cutoff guard")
    p_ext.add_argument("--topic", required=True)
    p_ext.add_argument("--venue", required=True)
    p_ext.add_argument("--cutoff-year", type=int, required=True)
    p_ext.add_argument("--top", type=int, default=5)
    p_ext.add_argument("--run-dir", default=None)
    p_ext.set_defaults(func=_cmd_extract)
    p_note = sub.add_parser("export-note", help="Export zero-GPU S11A diagnostic note Markdown")
    p_note.add_argument("--cluster", required=True)
    p_note.add_argument("--gate-b", choices=[s.value for s in GateB], required=True)
    p_note.add_argument("--summary", required=True)
    p_note.add_argument("--artifact", action="append", default=[])
    p_note.add_argument("--run-dir", default=None)
    p_note.add_argument("--out", required=True)
    p_note.set_defaults(func=_cmd_export_note)
    p_res = sub.add_parser("resume", help="Replay durable events.jsonl into run_state.json")
    p_res.add_argument("--run-dir", required=True)
    p_res.set_defaults(func=_cmd_resume)


def _add_aris_discovery_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--aris-root", default=None)
    parser.add_argument("--anti-autoresearch-root", default=None)
    parser.add_argument("--lock", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--workspace", default=None)
    parser.add_argument("--offline", action="store_true")


def _register_aris_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_aris = sub.add_parser("aris", help="Check, install, or pin external MIT ARIS checkouts")
    aris_sub = p_aris.add_subparsers(dest="aris_command", required=True)
    p_check = aris_sub.add_parser("check", help="Read-only ARIS installation verification")
    _add_aris_discovery_args(p_check)
    p_check.add_argument("--json", action="store_true")
    p_check.set_defaults(func=_cmd_aris_check)
    p_inst = aris_sub.add_parser("install", help="Resolve or atomically install pinned ARIS checkouts")
    _add_aris_discovery_args(p_inst)
    p_inst.add_argument("--auto-install-aris", action="store_true")
    p_inst.add_argument("--no-auto-install", action="store_true")
    p_inst.add_argument("--benchmark-mode", action="store_true")
    p_inst.set_defaults(func=_cmd_aris_install)
    p_pin = aris_sub.add_parser("pin-local", help="Write custom_local_pin lock from clean local repos")
    p_pin.add_argument("--aris-root", required=True)
    p_pin.add_argument("--anti-autoresearch-root", required=True)
    p_pin.add_argument("--out", required=True)
    p_pin.add_argument("--benchmark-mode", action="store_true")
    p_pin.set_defaults(func=_cmd_aris_pin_local)


def _add_autonomous_runtime_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--research-model", default=None)
    parser.add_argument("--sealed-model", default=None)
    parser.add_argument("--refs-dir", default=None)
    parser.add_argument("--sealed-refs-dir", default=None)
    parser.add_argument("--executor", choices=["local", "oci", "ssh"], default="local")
    parser.add_argument("--oci-image", default=None)
    parser.add_argument("--ssh-host", default=None)
    parser.add_argument("--ssh-remote-dir", default=None)
    parser.add_argument("--codex-config", default=None)


def _register_run_subcommand(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_run = sub.add_parser("run", help="Run the resumable CBE ResearchController loop")
    p_run.add_argument("--run-dir", required=True)
    p_run.add_argument("--continue", dest="continue_run", action="store_true")
    p_run.add_argument("--workspace", default=None)
    p_run.add_argument("--deliverable", choices=["paper", "workspace"], default="paper")
    p_run.add_argument("--workspace-profile", choices=["workspace-falsify"], default="workspace-falsify")
    p_run.add_argument("--engine", choices=["auto", "falsify"], default="auto")
    p_run.add_argument("--falsifier-mode", choices=["same-model", "cross-model", "off"], default="same-model")
    p_run.add_argument("--critic-model", default=None)
    p_run.add_argument("--max-falsifier-rounds", type=int, default=1)
    p_run.add_argument("--wave-budget", type=int, default=2)
    p_run.add_argument("--wave-max-explore-frac", type=float, default=0.75)
    p_run.add_argument("--holdout-fraction", type=float, default=0.20)
    p_run.add_argument("--alpha", type=float, default=0.05)
    p_run.add_argument("--no-rollback-on-fail", dest="rollback_on_fail", action="store_false", default=True)
    p_run.add_argument("--workspace-final", action="store_true", default=False)
    p_run.add_argument("--claim-expansion", action="store_true", default=False)
    p_run.add_argument("--runtime-config", default=None)
    p_run.add_argument("--unattended", action="store_true")
    p_run.add_argument("--no-dwell", action="store_true")
    p_run.add_argument("--auto-seal", action="store_true")
    p_run.add_argument("--require-aris", action="store_true")
    p_run.add_argument("--aris-root", default=None)
    p_run.add_argument("--anti-autoresearch-root", default=None)
    p_run.add_argument("--aris-lock", default=None)
    p_run.add_argument("--cache-dir", default=None)
    p_run.add_argument("--auto-install-aris", action="store_true")
    p_run.add_argument("--no-auto-install", action="store_true")
    p_run.add_argument("--offline", action="store_true")
    p_run.add_argument("--benchmark-mode", action="store_true")
    p_run.add_argument("--target-p-accept", type=float, default=None)
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--base-url", default=None)
    p_run.add_argument("--api-key", default=None)
    p_run.add_argument("--reasoning-effort", default=None)
    _add_autonomous_runtime_args(p_run)
    p_run.add_argument("--max-ticks", type=int, default=None)
    p_run.set_defaults(func=_cmd_run)


def _register_gate_subcommand(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_gate = sub.add_parser("gate", help="Run Domain 1 Gate 1.5 or Gate 4.5 evaluation")
    p_gate.add_argument("--run-dir", required=True)
    p_gate.add_argument("--ledger-file", required=True)
    p_gate.add_argument("--peers-file", required=True)
    p_gate.add_argument("--gate-stage", choices=["Gate_1_5_Pre_Probe", "Gate_4_5_Post_Probe_ScaleUp"], default=None)
    p_gate.add_argument("--previous-record", default=None)
    p_gate.add_argument("--operator-lock-file", default=None)
    p_gate.add_argument("--model", required=True)
    p_gate.add_argument("--base-url", default=None)
    p_gate.add_argument("--api-key", default=None)
    p_gate.add_argument("--reasoning-effort", default=None)
    p_gate.add_argument("--seed", type=int, default=42)
    p_gate.add_argument("--profile", default="standard")
    p_gate.set_defaults(func=_cmd_gate)
    p_rtr = sub.add_parser("router", help="Run Domain 2 Evidence-Gap Router and commit ROUTER_TICKETS")
    p_rtr.add_argument("--run-dir", required=True)
    p_rtr.add_argument("--projection-file", required=True)
    p_rtr.add_argument("--manuscript-excerpt-file", required=True)
    p_rtr.add_argument("--pdf-sha256", required=True)
    p_rtr.add_argument("--model", required=True)
    p_rtr.add_argument("--base-url", default=None)
    p_rtr.add_argument("--api-key", default=None)
    p_rtr.add_argument("--reasoning-effort", default=None)
    p_rtr.add_argument("--seed", type=int, default=42)
    p_rtr.set_defaults(func=_cmd_router)


def _register_hitl_and_campaign_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_pause = sub.add_parser("pause", help="Request cooperative safe-point pause for a running loop")
    p_pause.add_argument("--run-dir", required=True)
    p_pause.add_argument("--reason", default="user_requested_pause")
    p_pause.add_argument("--now", action="store_true")
    p_pause.set_defaults(func=_cmd_pause)
    p_inj = sub.add_parser("inject", help="Enqueue a closed-schema human input envelope into inbox/incoming")
    p_inj.add_argument("--run-dir", required=True)
    p_inj.add_argument("--file", default=None)
    p_inj.add_argument(
        "--kind",
        default=None,
        help=(
            "One of: control_command, environment_fix, domain_prior, literature_hint, "
            "search_focus, hypothesis_hint, diagnostic_hint, operator_proposal, "
            "scope_change_request, checkpoint_decision, editorial_hint"
        ),
    )
    p_inj.add_argument("--payload-json", default=None)
    p_inj.add_argument("--author", default="pi")
    p_inj.add_argument("--cluster-id", default=None)
    p_inj.add_argument("--input-id", default=None)
    p_inj.set_defaults(func=_cmd_inject)
    p_camp = sub.add_parser("campaign", help="Validate, freeze, or run an opt-in multi-lineage campaign")
    p_camp.add_argument("--campaign-dir", required=True)
    p_camp.add_argument("--spec-file", required=True)
    p_camp.add_argument("--benchmark-mode", action="store_true")
    p_camp.add_argument("--model", default=None)
    p_camp.add_argument("--base-url", default=None)
    p_camp.add_argument("--api-key", default=None)
    p_camp.add_argument("--reasoning-effort", default=None)
    p_camp.add_argument("--require-aris", action="store_true")
    p_camp.add_argument("--auto-seal", action="store_true")
    p_camp.add_argument("--no-dwell", action="store_true")
    p_camp.add_argument("--max-ticks", type=int, default=None)
    p_camp.add_argument("--runtime-config", default=None)
    p_camp.add_argument("--unattended", action="store_true")
    p_camp.add_argument("--claim-expansion", action="store_true", default=False)
    _add_autonomous_runtime_args(p_camp)
    p_camp.add_argument("--isolate-per-task", action=argparse.BooleanOptionalAction, default=None)
    p_camp.add_argument("--dry-run", action="store_true")
    p_camp.set_defaults(func=_cmd_campaign)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cbe", description="CBE outer-loop orchestrator CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    _register_run_commands(sub)
    _register_action_commands(sub)
    _register_artifact_commands(sub)
    _register_aris_commands(sub)
    _register_run_subcommand(sub)
    _register_gate_subcommand(sub)
    _register_hitl_and_campaign_commands(sub)
    return parser


def _maybe_subagent_pending_type() -> tuple[type[BaseException], ...]:
    mod = sys.modules.get("p_accept.evaluators.subagent")
    cls = getattr(mod, "SubagentTasksPending", None)
    return (cls,) if isinstance(cls, type) else ()


def _is_auth_expired_error(exc: BaseException) -> bool:
    mod = sys.modules.get("cbe.runtime.evaluators")
    cls = getattr(mod, "AuthExpiredError", None)
    return isinstance(cls, type) and isinstance(exc, cls)


def _handle_contract_like_error(exc: BaseException) -> int:
    if _is_auth_expired_error(exc):
        print(f"AUTH_EXPIRED: {exc}", file=sys.stderr)
        return int(ExitCode.BUDGET_OR_INFRA_PAUSED)
    print(f"ERROR: {exc}", file=sys.stderr)
    return int(ExitCode.CONFIG_OR_CONTRACT_ERROR)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ContractDriftError as exc:
        print(f"CONTRACT_DRIFT: {exc}", file=sys.stderr)
        return int(ExitCode.CONTRACT_DRIFT)
    except ReconcileRequiredError as exc:
        print(f"RECONCILE_REQUIRED: {exc}", file=sys.stderr)
        return int(ExitCode.RECONCILE_REQUIRED)
    except IsolationViolationError as exc:
        print(f"ISOLATION_VIOLATION: {exc}", file=sys.stderr)
        return int(ExitCode.ISOLATION_OR_FIREWALL_VIOLATION)
    except _maybe_subagent_pending_type() as exc:
        print(f"AWAITING_WORKER: {exc}", file=sys.stderr)
        return int(ExitCode.AWAITING_WORKER)
    except (ContractError, UnverifiedExternalError, FileNotFoundError, json.JSONDecodeError, OSError, ValueError) as exc:
        return _handle_contract_like_error(exc)


if __name__ == "__main__":
    raise SystemExit(main())
