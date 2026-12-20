"""Command-line interface and deterministic reducer driver for the CBE outer loop."""

from __future__ import annotations

import argparse
import json
import sys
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

_DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def _load_run_policy(run_dir: Path) -> OuterPolicy:
    policy_path = run_dir / "configs" / "cbe_outer_policy.yaml"
    if policy_path.is_file():
        return load_outer_policy(policy_path)
    default_path = _DEFAULT_CONFIG_DIR / "cbe_outer_policy.yaml"
    if default_path.is_file():
        return load_outer_policy(default_path)
    return OuterPolicy()


def _exit_code_for_state(state: RunState) -> int:
    if state.fsm_state is FsmState.CONTRACT_DRIFT_HALT:
        return int(ExitCode.CONTRACT_DRIFT)
    if state.fsm_state is FsmState.RECONCILE:
        return int(ExitCode.RECONCILE_REQUIRED)
    if state.fsm_state is FsmState.WAIT_WORKER:
        return int(ExitCode.AWAITING_WORKER)
    if state.fsm_state is FsmState.WAIT_HUMAN:
        if any(str(directive).startswith("budget_exhausted:") for directive in state.last_directives):
            return int(ExitCode.BUDGET_OR_INFRA_PAUSED)
        return int(ExitCode.AWAITING_HUMAN)
    return int(ExitCode.OK)


def _cmd_check_compat(_args: argparse.Namespace) -> int:
    digests = verify_p_accept_prompt_bundle()
    print(json.dumps({"compatible": True, **digests}, indent=2))
    return int(ExitCode.OK)


def _copy_default_configs(run_dir: Path) -> None:
    if not _DEFAULT_CONFIG_DIR.is_dir():
        return
    load_outer_policy(_DEFAULT_CONFIG_DIR / "cbe_outer_policy.yaml")
    load_strict_gate_policy(_DEFAULT_CONFIG_DIR / "cbe_gate_policy.yaml")
    load_aris_policy(_DEFAULT_CONFIG_DIR / "aris_allowlist.yaml")
    dest_dir = run_dir / "configs"
    dest_dir.mkdir(parents=True, exist_ok=True)
    for name in ("cbe_outer_policy.yaml", "cbe_gate_policy.yaml", "aris_allowlist.yaml"):
        src = _DEFAULT_CONFIG_DIR / name
        if src.is_file():
            (dest_dir / name).write_bytes(src.read_bytes())


def _cmd_init(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    store = RunStore(run_dir)
    if store.state_path.exists() or store.events_path.exists():
        raise ContractError(f"Run directory {run_dir} is already initialized; refusing to reset.")
    verify_p_accept_prompt_bundle()
    store.ensure_layout()
    _copy_default_configs(run_dir)
    initial = RunState(
        run_id=args.run_id,
        lineage_id=args.lineage_id or f"lin-{args.run_id}",
        mode=OperatingMode(args.mode),
        fsm_state=FsmState.S0_INIT,
        venue=args.venue,
        year=args.year,
        topic=args.topic,
        aris_lock_path=args.aris_lock,
    )
    policy = _load_run_policy(run_dir)
    with store.acquire_lock():
        store.append_event("RUN_INITIALIZED", initial.to_dict(), seq=1)
        initial.last_seq = 1
        store.save_state(initial)
        state, _ = store.recover_locked(lambda cur, ev: apply_event_dict(cur, ev, policy))
    print(f"Initialized CBE run {state.run_id} (lineage={state.lineage_id}) -> {run_dir}")
    return int(ExitCode.OK)


def _cmd_status(args: argparse.Namespace) -> int:
    state = RunStore(Path(args.run_dir)).load_state()
    if args.json:
        print(json.dumps(state.to_dict(), indent=2))
    else:
        print(f"Run: {state.run_id} | State: {state.fsm_state.value} | Active: {state.active_cluster_id or 'none'}")
    return int(ExitCode.OK)


def _contract_status_line(run_dir: Path, state: RunState) -> str:
    if not state.active_cluster_id:
        return "none (no active cluster)"
    entry = state.clusters.get(state.active_cluster_id) or {}
    expected_sha = entry.get("contract_lock_sha256")
    contract_dir = run_dir / "clusters" / state.active_cluster_id
    if not expected_sha:
        return "unsealed"
    try:
        verify_contract_lock(contract_dir, str(expected_sha))
        return f"VERIFIED ({str(expected_sha)[:12]})"
    except ContractDriftError as exc:
        return f"DRIFT_DETECTED ({exc})"


def _cmd_brief(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    state = RunStore(run_dir).load_state()
    policy = _load_run_policy(run_dir)
    ecl_lines = len((run_dir / "ecl_confounders.jsonl").read_text(encoding="utf-8").splitlines()) if (run_dir / "ecl_confounders.jsonl").is_file() else 0
    erl_lines = len((run_dir / "erl_refutations.jsonl").read_text(encoding="utf-8").splitlines()) if (run_dir / "erl_refutations.jsonl").is_file() else 0
    usd_pct = round(100.0 * state.budget_usd_spent / max(policy.llm_cost_usd_full, 1e-6), 1)
    gpu_pct = round(100.0 * state.budget_gpu_hours_spent / max(policy.full_scale_gpu_hours_cap, 1e-6), 1)
    contract_status = _contract_status_line(run_dir, state)
    print(
        f"# Morning Lab Brief: {state.run_id}\n"
        f"## 1. Active Checkpoint\n"
        f"- State: {state.fsm_state.value} | Pending: {state.pending_checkpoint or 'none'} | Active: {state.active_cluster_id or 'none'}\n"
        f"## 2. Portfolio Progress & Memory\n"
        f"- Clusters tried: {state.clusters_tried}/{policy.max_clusters_tried} | Sealed evals: {state.sealed_eval_invocations}/1 ({state.sealed_eval_status})\n"
        f"- Memory cards: ECL={ecl_lines}, ERL={erl_lines}\n"
        f"## 3. Budget Utilization\n"
        f"- USD: ${state.budget_usd_spent:.2f} / ${policy.llm_cost_usd_full:.2f} ({usd_pct}%) | GPU-hr: {state.budget_gpu_hours_spent:.2f} / {policy.full_scale_gpu_hours_cap:.2f} ({gpu_pct}%)\n"
        f"## 4. Contract Integrity\n"
        f"- research_contract.sha256: {contract_status}"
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
    run_dir = Path(args.run_dir)
    store = RunStore(run_dir)
    policy = _load_run_policy(run_dir)
    payload = _parse_event_payload(args)
    state, event = store.commit_event(
        "FSM_EVENT",
        {"kind": args.event, "payload": payload},
        lambda cur, ev: apply_event_dict(cur, ev, policy),
    )
    print(json.dumps({"seq": event["seq"], "state": state.fsm_state.value, "directives": state.last_directives}, indent=2))
    return _exit_code_for_state(state)


def _cmd_override(args: argparse.Namespace) -> int:
    legal = CHECKPOINT_LEGAL_VERBS.get(args.checkpoint, frozenset())
    if args.action not in legal:
        raise ContractError(f"Illegal action {args.action!r} for checkpoint {args.checkpoint}; allowed={sorted(legal)}")
    run_dir = Path(args.run_dir)
    store = RunStore(run_dir)
    policy = _load_run_policy(run_dir)
    state, event = store.commit_event(
        "HUMAN_OVERRIDE",
        {"checkpoint": args.checkpoint, "action": args.action, "reason": args.reason, "signed_by": args.signed_by},
        lambda cur, ev: apply_event_dict(cur, ev, policy),
    )
    print(f"Recorded signed override ({args.checkpoint}: {args.action}) at seq={event['seq']} -> state={state.fsm_state.value}")
    return _exit_code_for_state(state)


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
            store.commit_event(
                "FSM_EVENT",
                {"kind": "CONTRACT_DRIFT_DETECTED", "payload": {"cluster_id": args.cluster}},
                lambda cur, ev: apply_event_dict(cur, ev, policy),
            )
        raise
    print(json.dumps({"cluster": args.cluster, "contract_verified": True, "sha256": args.expected_sha}))
    return int(ExitCode.OK)


def _cmd_extract(args: argparse.Namespace) -> int:
    if args.run_dir:
        run_dir = Path(args.run_dir)
        cur_state = RunStore(run_dir).load_state()
        if cur_state.fsm_state not in {FsmState.S0_INIT, FsmState.S1_EXTRACT}:
            raise ContractError(
                f"cbe extract --run-dir requires S0_INIT or S1_EXTRACT, got {cur_state.fsm_state.value}; "
                "emit `cbe step --event QUEUE_EMPTY` from S2_PORTFOLIO_SELECT first."
            )
    pairs = build_tier_a1_contrast_pairs(
        ExtractQuery(topic_text=args.topic, venue=args.venue, cutoff_year=args.cutoff_year, top_k_per_tier=args.top)
    )
    summary = [
        {
            "venue": pair.shared_venue, "year": pair.shared_year,
            "featured": pair.featured_paper.get("title"), "featured_tier": pair.featured_paper.get("tier"),
            "regular": pair.regular_peer.get("title"),
        }
        for pair in pairs
        if not is_engineering_noise(str(pair.featured_paper.get("title") or ""))
    ]
    if args.run_dir:
        run_dir = Path(args.run_dir)
        memory = EpistemicMemory(run_dir)
        ecl_sigs = memory.ecl_signatures()
        summary = [row for row in summary if str(row["featured"] or "").strip().lower() not in ecl_sigs]
        atomic_write_json(run_dir / "workspace" / "extract_candidates.json", {"candidates": summary})
        store = RunStore(run_dir)
        policy = _load_run_policy(run_dir)
        if store.load_state().fsm_state is FsmState.S0_INIT:
            store.commit_event("FSM_EVENT", {"kind": "COMPAT_VERIFIED", "payload": {}}, lambda c, e: apply_event_dict(c, e, policy))
        if store.load_state().fsm_state is FsmState.S1_EXTRACT:
            store.commit_event("FSM_EVENT", {"kind": "EXTRACT_DONE", "payload": {"candidate_count": len(summary)}}, lambda c, e: apply_event_dict(c, e, policy))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return int(ExitCode.OK)


def _verify_export_note_run_consistency(run_dir: Path, cluster_id: str, gate_b: GateB) -> None:
    state = RunStore(run_dir).load_state()
    if state.fsm_state is not FsmState.S11A_DIAG_NOTE:
        raise ContractError(f"export-note requires S11A_DIAG_NOTE when --run-dir is passed, got {state.fsm_state.value}.")
    cluster_entry = state.clusters.get(cluster_id) or {}
    recorded_gb = cluster_entry.get("last_gate_b_state")
    if recorded_gb and recorded_gb != gate_b.value:
        raise ContractError(f"export-note --gate-b {gate_b.value!r} mismatches recorded last_gate_b_state {recorded_gb!r}.")
    if gate_b is GateB.DISCONFIRMED:
        memory = EpistemicMemory(run_dir)
        if memory.ecl_path.is_file():
            for line in memory.ecl_path.read_text(encoding="utf-8").splitlines():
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
    markdown = render_diagnostic_note_markdown(args.cluster, gate_b, args.summary, args.artifact or ())
    out_path.write_text(markdown, encoding="utf-8")
    print(f"Exported zero-GPU diagnostic note -> {out_path}")
    return int(ExitCode.OK)


def _cmd_gate(_args: argparse.Namespace) -> int:
    raise UnverifiedExternalError(
        "Live gate calls require an evaluator and peer manifest via cbe.adapters.paccept_gate.evaluate_gate()."
    )


def _cmd_run(_args: argparse.Namespace) -> int:
    raise UnverifiedExternalError(
        "Unattended live runner requires configured GPU sandbox and pinned external ARIS checkout; use `cbe step` for deterministic FSM execution."
    )


def _cmd_resume(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    store = RunStore(run_dir)
    policy = _load_run_policy(run_dir)
    with store.acquire_lock():
        state, replayed = store.recover_locked(lambda cur, ev: apply_event_dict(cur, ev, policy))
    print(f"Recovered {state.run_id} at {state.fsm_state.value} (replayed={replayed} event(s), last_seq={state.last_seq})")
    return _exit_code_for_state(state)


def _register_run_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    sub.add_parser("check-compat", help="Verify frozen P-Accept v4_1/v4_1p prompt bundle SHA-256").set_defaults(func=_cmd_check_compat)
    p_init = sub.add_parser("init", help="Initialize a crash-safe CBE run directory")
    p_init.add_argument("--run-dir", required=True)
    p_init.add_argument("--run-id", required=True)
    p_init.add_argument("--lineage-id", default=None)
    p_init.add_argument("--mode", choices=[m.value for m in OperatingMode], default="interactive_scientist")
    p_init.add_argument("--venue", default=None)
    p_init.add_argument("--year", type=int, default=None)
    p_init.add_argument("--topic", default=None)
    p_init.add_argument("--aris-lock", default=None)
    p_init.set_defaults(func=_cmd_init)
    p_status = sub.add_parser("status", help="Show current FSM state")
    p_status.add_argument("--run-dir", required=True)
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=_cmd_status)
    p_brief = sub.add_parser("brief", help="Render 4-module Morning Lab Brief")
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
    sub.add_parser("gate", help="Python-API entrypoint notice for live Gate 1.5/4.5").set_defaults(func=_cmd_gate)
    sub.add_parser("run", help="External-runner notice for unattended live loops").set_defaults(func=_cmd_run)
    p_res = sub.add_parser("resume", help="Replay durable events.jsonl into run_state.json")
    p_res.add_argument("--run-dir", required=True)
    p_res.set_defaults(func=_cmd_resume)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cbe", description="CBE outer-loop orchestrator CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    _register_run_commands(sub)
    _register_action_commands(sub)
    return parser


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
    except (ContractError, UnverifiedExternalError, FileNotFoundError, json.JSONDecodeError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return int(ExitCode.CONFIG_OR_CONTRACT_ERROR)


if __name__ == "__main__":
    raise SystemExit(main())
