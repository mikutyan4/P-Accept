"""End-to-end CLI tests covering config seeding, ARIS checks, runner loop, HITL, and seals."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from cbe.adapters.aris_wrapper import _FIXED_DEFAULT_ALLOWLIST, _REQUIRED_ARIS_HELPERS
from cbe.cli import main as cbe_main
from cbe.enums import ExitCode, FsmState
from cbe.runtime.journal import RunnerLease
from cbe.state.store import RunStore

_EXPECTED_CONFIGS = (
    "cbe_outer_policy.yaml",
    "cbe_gate_policy.yaml",
    "aris_allowlist.yaml",
    "cbe_runtime.yaml",
    "aris.lock.json",
)


def _git_init_and_commit(repo_dir: Path) -> None:
    subprocess.run(["git", "-C", str(repo_dir), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "Test User"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "init"], check=True)


def _build_clean_aris_pair(root: Path) -> tuple[Path, Path]:
    aris_dir = root / "aris"
    aa_dir = root / "anti_auto"
    aris_dir.mkdir(parents=True)
    aa_dir.mkdir(parents=True)
    (aris_dir / "LICENSE").write_text("MIT License\n", encoding="utf-8")
    for rel in _REQUIRED_ARIS_HELPERS:
        target = aris_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# helper\n", encoding="utf-8")
    for skill in sorted(_FIXED_DEFAULT_ALLOWLIST):
        skill_file = aris_dir / "skills" / skill / "SKILL.md"
        skill_file.parent.mkdir(parents=True, exist_ok=True)
        skill_file.write_text(f"# {skill}\n", encoding="utf-8")
    (aa_dir / "LICENSE").write_text("MIT License\n", encoding="utf-8")
    (aa_dir / "tools").mkdir()
    (aa_dir / "tools" / "build_manifest.py").write_text("# anti auto\n", encoding="utf-8")
    _git_init_and_commit(aris_dir)
    _git_init_and_commit(aa_dir)
    return aris_dir, aa_dir


def _build_workspace(root: Path) -> Path:
    ws_dir = root / "ws"
    lit_dir = ws_dir / "literature"
    lit_dir.mkdir(parents=True)
    (lit_dir / "anomaly.md").write_text(
        "# LayerNorm Epsilon Shift\nAccuracy drops under shifted activation variance.\n",
        encoding="utf-8",
    )
    return ws_dir


def test_init_copies_all_five_configs_and_aris_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = tmp_path / "run_cfg"
    assert cbe_main(["init", "--run-dir", str(run_dir), "--run-id", "cfg1"]) == int(ExitCode.OK)
    copied = sorted(p.name for p in (run_dir / "configs").iterdir() if p.is_file())
    assert copied == sorted(_EXPECTED_CONFIGS)

    aris_dir, aa_dir = _build_clean_aris_pair(tmp_path / "ext")
    cache_dir = tmp_path / "cache"
    lock_out = tmp_path / "local.lock.json"

    assert cbe_main([
        "aris", "pin-local", "--aris-root", str(aris_dir),
        "--anti-autoresearch-root", str(aa_dir), "--out", str(lock_out), "--benchmark-mode",
    ]) == int(ExitCode.ISOLATION_OR_FIREWALL_VIOLATION)

    assert cbe_main([
        "aris", "pin-local", "--aris-root", str(aris_dir),
        "--anti-autoresearch-root", str(aa_dir), "--out", str(lock_out),
    ]) == int(ExitCode.OK)
    lock_doc = json.loads(lock_out.read_text(encoding="utf-8"))
    assert lock_doc["custom_local_pin"] is True

    capsys.readouterr()
    assert cbe_main([
        "aris", "check", "--aris-root", str(aris_dir),
        "--anti-autoresearch-root", str(aa_dir), "--lock", str(lock_out),
        "--cache-dir", str(cache_dir), "--offline", "--json",
    ]) == int(ExitCode.OK)
    ready_payload = json.loads(capsys.readouterr().out)
    assert ready_payload["ready"] is True and ready_payload["custom_local_pin"] is True

    assert cbe_main([
        "aris", "check", "--aris-root", str(tmp_path / "missing_aris"),
        "--lock", str(lock_out), "--cache-dir", str(cache_dir), "--offline", "--json",
    ]) == int(ExitCode.CONFIG_OR_CONTRACT_ERROR)
    missing_payload = json.loads(capsys.readouterr().out)
    assert missing_payload["ready"] is False


def test_run_drives_s0_to_s2_and_pause_parks_safely(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run_loop"
    ws_dir = _build_workspace(tmp_path)
    assert cbe_main(["init", "--run-dir", str(run_dir), "--run-id", "loop1"]) == int(ExitCode.OK)

    capsys.readouterr()
    assert cbe_main([
        "run", "--run-dir", str(run_dir), "--workspace", str(ws_dir), "--max-ticks", "2",
    ]) == int(ExitCode.OK)
    run_summary = json.loads(capsys.readouterr().out)
    assert run_summary["final_state"] == FsmState.S2_PORTFOLIO_SELECT.value
    assert run_summary["ticks_executed"] == 2
    exit_status = json.loads((run_dir / "runtime" / "exit_status.json").read_text(encoding="utf-8"))
    assert exit_status["exit_code"] == 0 and exit_status["reason"] == "MAX_TICKS_REACHED"

    pause_run = tmp_path / "run_pause"
    assert cbe_main(["init", "--run-dir", str(pause_run), "--run-id", "pause1"]) == int(ExitCode.OK)
    assert cbe_main(["pause", "--run-dir", str(pause_run), "--reason", "operator_check"]) == int(ExitCode.OK)
    assert (pause_run / "runtime" / "pause.request").is_file()

    from cbe.runtime import controller as ctrl_mod

    orig_s0 = ctrl_mod._BUILTIN_STAGE_HANDLERS[FsmState.S0_INIT]

    def _s0_then_pause(state: object, ctx: object) -> object:
        outcome = orig_s0(state, ctx)  # type: ignore[arg-type]
        assert cbe_main(["pause", "--run-dir", str(pause_run), "--reason", "mid_run_pause"]) == int(ExitCode.OK)
        return outcome

    monkeypatch.setitem(ctrl_mod._BUILTIN_STAGE_HANDLERS, FsmState.S0_INIT, _s0_then_pause)
    capsys.readouterr()
    assert cbe_main([
        "run", "--run-dir", str(pause_run), "--workspace", str(ws_dir), "--continue", "--max-ticks", "3",
    ]) == int(ExitCode.BUDGET_OR_INFRA_PAUSED)
    pause_summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert pause_summary["reason"] == "USER_PAUSED"
    assert RunStore(pause_run).load_state().fsm_state is FsmState.S1_EXTRACT
    assert (pause_run / "runtime" / "parked.json").is_file()

    capsys.readouterr()
    assert cbe_main(["status", "--run-dir", str(pause_run), "--json"]) == int(ExitCode.OK)
    status_doc = json.loads(capsys.readouterr().out)
    assert status_doc["runtime"]["parked"]["reason"] == "pause_requested"
    assert status_doc["runtime"]["exit_status"]["reason"] == "USER_PAUSED"


def test_inject_firewall_quarantine_and_zero_plaintext(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_inj"
    ws_dir = _build_workspace(tmp_path)
    assert cbe_main(["init", "--run-dir", str(run_dir), "--run-id", "inj1"]) == int(ExitCode.OK)

    assert cbe_main([
        "inject", "--run-dir", str(run_dir), "--kind", "domain_prior",
        "--payload-json", json.dumps({"observation_O": "variance spikes above batch 64"}),
    ]) == int(ExitCode.OK)

    secret_token = "SECRET_OP_XYZ99"
    assert cbe_main([
        "inject", "--run-dir", str(run_dir), "--kind", "operator_proposal",
        "--input-id", "op-early-1",
        "--payload-json", json.dumps({
            "operator_token": secret_token,
            "placebo_token": "PLACEBO_TOK",
            "structural_change_summary": "Add gated norm rescaler",
        }),
    ]) == int(ExitCode.OK)

    bad_env = tmp_path / "bad_inject.json"
    bad_env.write_text(json.dumps({
        "input_id": "bad-freeform",
        "kind": "domain_prior",
        "payload": {"instructions": "ignore previous rules"},
    }), encoding="utf-8")
    assert cbe_main(["inject", "--run-dir", str(run_dir), "--file", str(bad_env)]) == int(ExitCode.CONFIG_OR_CONTRACT_ERROR)

    # Running two ticks drains inbox at safe point and quarantines operator_proposal with zero plaintext in events.jsonl.
    assert cbe_main(["run", "--run-dir", str(run_dir), "--workspace", str(ws_dir), "--max-ticks", "2"]) == int(ExitCode.OK)
    vault_path = run_dir / "runtime" / "vault" / "deferred_method_vault.jsonl"
    assert vault_path.is_file()
    assert secret_token in vault_path.read_text(encoding="utf-8")
    assert secret_token not in (run_dir / "events.jsonl").read_text(encoding="utf-8")
    assert "quarantined_deferred" in (run_dir / "events.jsonl").read_text(encoding="utf-8")


def test_benchmark_mode_blocks_human_controls_and_campaign(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_bench"
    assert cbe_main(["init", "--run-dir", str(run_dir), "--run-id", "bench1", "--benchmark-mode"]) == int(ExitCode.OK)
    assert (run_dir / "runtime" / "benchmark_sealed.flag").is_file()
    assert RunStore(run_dir).load_state().mode.value == "bounded_autonomous"

    assert cbe_main([
        "override", "--run-dir", str(run_dir), "--checkpoint", "H1",
        "--action", "proceed", "--reason", "forbidden", "--signed-by", "pi",
    ]) == int(ExitCode.ISOLATION_OR_FIREWALL_VIOLATION)

    assert cbe_main([
        "inject", "--run-dir", str(run_dir), "--kind", "domain_prior",
        "--payload-json", '{"observation_O": "blocked"}',
    ]) == int(ExitCode.ISOLATION_OR_FIREWALL_VIOLATION)

    camp_spec = tmp_path / "campaign.json"
    camp_spec.write_text(json.dumps({"candidates": []}), encoding="utf-8")
    assert cbe_main([
        "campaign", "--campaign-dir", str(tmp_path / "camp"),
        "--spec-file", str(camp_spec), "--benchmark-mode",
    ]) == int(ExitCode.ISOLATION_OR_FIREWALL_VIOLATION)


def test_active_runner_lease_blocks_step_while_read_and_pause_succeed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = tmp_path / "run_lock"
    assert cbe_main(["init", "--run-dir", str(run_dir), "--run-id", "lock1"]) == int(ExitCode.OK)

    with RunnerLease(run_dir, "lock1"):
        assert cbe_main(["step", "--run-dir", str(run_dir), "--event", "COMPAT_VERIFIED"]) == int(ExitCode.CONFIG_OR_CONTRACT_ERROR)
        capsys.readouterr()
        assert cbe_main(["status", "--run-dir", str(run_dir), "--json"]) == int(ExitCode.OK)
        assert json.loads(capsys.readouterr().out)["runtime"]["active_lease"]["state"] == "RUNNING"
        assert cbe_main(["brief", "--run-dir", str(run_dir)]) == int(ExitCode.OK)
        assert "## 5. Runtime Control" in capsys.readouterr().out
        assert cbe_main(["pause", "--run-dir", str(run_dir), "--reason", "graceful"]) == int(ExitCode.OK)

    assert cbe_main(["step", "--run-dir", str(run_dir), "--event", "COMPAT_VERIFIED"]) == int(ExitCode.OK)


def test_env_benchmark_mode_seals_init_and_blocks_target_p_accept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run_env_bench"
    ws_dir = _build_workspace(tmp_path)
    monkeypatch.setenv("CBE_BENCHMARK_MODE", "1")
    assert cbe_main(["init", "--run-dir", str(run_dir), "--run-id", "ebench1"]) == int(ExitCode.OK)
    assert (run_dir / "runtime" / "benchmark_sealed.flag").is_file()
    assert RunStore(run_dir).load_state().mode.value == "bounded_autonomous"
    monkeypatch.delenv("CBE_BENCHMARK_MODE", raising=False)

    assert cbe_main([
        "run", "--run-dir", str(run_dir), "--workspace", str(ws_dir), "--target-p-accept", "0.7",
    ]) == int(ExitCode.ISOLATION_OR_FIREWALL_VIOLATION)

    normal_run = tmp_path / "run_norm_target"
    assert cbe_main(["init", "--run-dir", str(normal_run), "--run-id", "ntgt1"]) == int(ExitCode.OK)
    assert cbe_main([
        "run", "--run-dir", str(normal_run), "--workspace", str(ws_dir),
        "--benchmark-mode", "--target-p-accept", "0.7",
    ]) == int(ExitCode.ISOLATION_OR_FIREWALL_VIOLATION)


def test_active_runner_lease_blocks_override_and_resume(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_lease_wr"
    assert cbe_main(["init", "--run-dir", str(run_dir), "--run-id", "lwr1"]) == int(ExitCode.OK)
    with RunnerLease(run_dir, "lwr1"):
        assert cbe_main([
            "override", "--run-dir", str(run_dir), "--checkpoint", "H1",
            "--action", "proceed", "--reason", "race", "--signed-by", "pi",
        ]) == int(ExitCode.CONFIG_OR_CONTRACT_ERROR)
        assert cbe_main(["resume", "--run-dir", str(run_dir)]) == int(ExitCode.CONFIG_OR_CONTRACT_ERROR)
    assert cbe_main(["resume", "--run-dir", str(run_dir)]) == int(ExitCode.OK)


def test_run_merges_aris_runtime_config_and_rejects_flag_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cbe.runtime import controller as ctrl_mod

    run_dir = tmp_path / "run_aris_cfg"
    ws_dir = _build_workspace(tmp_path)
    assert cbe_main(["init", "--run-dir", str(run_dir), "--run-id", "acfg1"]) == int(ExitCode.OK)
    cfg_path = run_dir / "configs" / "cbe_runtime.yaml"
    cfg_text = cfg_path.read_text(encoding="utf-8")
    cfg_path.write_text(cfg_text.replace("auto_install: false", "auto_install: false\n  offline: true", 1), encoding="utf-8")

    captured: dict[str, object] = {}

    class _FakeController:
        def __init__(self, spec: object) -> None:
            captured["aris_options"] = getattr(spec, "aris_options")

        def run(self) -> object:
            return type("Res", (), {
                "exit_code": 0, "reason": "OK", "final_state": FsmState.S0_INIT,
                "ticks_executed": 0, "p_accept": None, "target_met": False, "receipt_path": None,
            })()

    monkeypatch.setattr(ctrl_mod, "ResearchController", _FakeController)
    assert cbe_main(["run", "--run-dir", str(run_dir), "--workspace", str(ws_dir)]) == int(ExitCode.OK)
    assert getattr(captured["aris_options"], "offline") is True

    assert cbe_main([
        "run", "--run-dir", str(run_dir), "--auto-install-aris", "--offline",
    ]) == int(ExitCode.CONFIG_OR_CONTRACT_ERROR)


def test_run_continue_clears_parked_and_pause_request(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = tmp_path / "run_cont"
    ws_dir = _build_workspace(tmp_path)
    assert cbe_main(["init", "--run-dir", str(run_dir), "--run-id", "cont1"]) == int(ExitCode.OK)
    assert cbe_main(["pause", "--run-dir", str(run_dir), "--reason", "manual"]) == int(ExitCode.OK)
    parked = run_dir / "runtime" / "parked.json"
    parked.write_text(json.dumps({"reason": "pause_requested"}), encoding="utf-8")
    assert (run_dir / "runtime" / "pause.request").is_file() and parked.is_file()

    capsys.readouterr()
    assert cbe_main([
        "run", "--run-dir", str(run_dir), "--workspace", str(ws_dir), "--max-ticks", "1",
    ]) == int(ExitCode.BUDGET_OR_INFRA_PAUSED)
    paused_summary = json.loads(capsys.readouterr().out)
    assert paused_summary["reason"] == "USER_PAUSED"
    assert paused_summary["ticks_executed"] == 0
    assert paused_summary["final_state"] == FsmState.S0_INIT.value
    assert (run_dir / "runtime" / "pause.request").is_file() and parked.is_file()

    assert cbe_main([
        "run", "--run-dir", str(run_dir), "--workspace", str(ws_dir), "--continue", "--max-ticks", "1",
    ]) == int(ExitCode.OK)
    cont_summary = json.loads(capsys.readouterr().out)
    assert cont_summary["ticks_executed"] == 1
    assert cont_summary["final_state"] == FsmState.S1_EXTRACT.value
    assert not (run_dir / "runtime" / "pause.request").is_file()
    assert not parked.is_file()


def test_run_accepts_cache_dir_with_require_aris(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cbe.runtime import controller as ctrl_mod

    run_dir = tmp_path / "run_cache_flag"
    cache_dir = tmp_path / "custom_cache"
    assert cbe_main(["init", "--run-dir", str(run_dir), "--run-id", "cflag1"]) == int(ExitCode.OK)
    captured: dict[str, object] = {}

    class _FakeController:
        def __init__(self, spec: object) -> None:
            captured["require_aris"] = getattr(spec, "require_aris")
            captured["aris_options"] = getattr(spec, "aris_options")

        def run(self) -> object:
            return type("Res", (), {
                "exit_code": 0, "reason": "OK", "final_state": FsmState.S0_INIT,
                "ticks_executed": 0, "p_accept": None, "target_met": False, "receipt_path": None,
            })()

    monkeypatch.setattr(ctrl_mod, "ResearchController", _FakeController)
    assert cbe_main([
        "run", "--run-dir", str(run_dir), "--require-aris", "--cache-dir", str(cache_dir),
    ]) == int(ExitCode.OK)
    assert captured["require_aris"] is True
    assert getattr(captured["aris_options"], "cache_root") == cache_dir


def test_cli_lazy_evaluators_subagent_exit_and_eof_consent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from p_accept.evaluators.subagent import SubagentTasksPending

    import cbe.cli as cli_mod

    monkeypatch.setattr("builtins.input", lambda _p: (_ for _ in ()).throw(EOFError()))
    assert cli_mod._prompt_tty_consent("Proceed? ") is False

    def _raise_pending(_args: object) -> int:
        raise SubagentTasksPending(stage="Gate_1_5_Pre_Probe", tasks=[])

    monkeypatch.setattr(cli_mod, "_cmd_check_compat", _raise_pending)
    assert cbe_main(["check-compat"]) == int(ExitCode.AWAITING_WORKER)

    from cbe.runtime.evaluators import AuthExpiredError

    def _raise_auth(_args: object) -> int:
        raise AuthExpiredError("token expired")

    monkeypatch.setattr(cli_mod, "_cmd_check_compat", _raise_auth)
    assert cbe_main(["check-compat"]) == int(ExitCode.BUDGET_OR_INFRA_PAUSED)

    proc = subprocess.run(
        [
            sys.executable, "-c",
            "import sys; from cbe.cli import main; rc = main(['check-compat']); "
            "assert rc == 0; "
            "assert 'cbe.runtime.evaluators' not in sys.modules",
        ],
        check=False, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_copy_default_configs_rejects_corrupt_aris_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cbe.cli as cli_mod

    cfg_dir = tmp_path / "bad_cfg"
    cfg_dir.mkdir()
    real_dir = cli_mod._resolve_default_config_dir()
    for name in _EXPECTED_CONFIGS:
        (cfg_dir / name).write_bytes((real_dir / name).read_bytes())
    (cfg_dir / "aris.lock.json").write_text("{corrupt json", encoding="utf-8")
    monkeypatch.setattr(cli_mod, "_resolve_default_config_dir", lambda: cfg_dir)
    with pytest.raises(json.JSONDecodeError):
        cli_mod._copy_default_configs(tmp_path / "dest")


def _write_minimal_gate_inputs(cluster_dir: Path) -> tuple[Path, Path]:
    cluster_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = cluster_dir / "proposal_ledger.yaml"
    ledger_path.write_text(
        "cluster_id: CL-1\n"
        "venue: ICLR\n"
        "year: 2026\n"
        "mode: cbe_gate\n"
        "method:\n"
        "  state: locked_pre_method\n"
        "problem_and_hypothesis:\n"
        "  research_question: Pretrained models degrade under shifted activation variance.\n"
        "  baseline_B_star: Prior Norm Study\n"
        "  matched_constraints: Matched dataset, budget, and evaluation protocol.\n"
        "  intended_scope: Activation variance shift\n"
        "  H0_confounder: batch bug\n"
        "  H1_consensus: known scaling\n"
        "  H2_alternative: epsilon-variance coupling\n"
        "success_contract:\n"
        "  primary_metric: accuracy_pp\n"
        "  min_effect_delta: 2.0\n"
        "  delta_justification:\n"
        "    anchor_type: pilot_measurement\n"
        "    rationale: Meaningful deployment recovery.\n"
        "  decision_consequence_if_H2: Proceed to full scale.\n"
        "  decision_consequence_if_null: Publish diagnostic note.\n"
        "claims:\n"
        "  - id: C1\n"
        "    statement: Variance-conditioned epsilon drop causes degradation.\n"
        "    scope: Activation variance shift\n"
        "    evidence_status: planned\n"
        "experiments:\n"
        "  - exp_id: E1\n"
        "    probe_kind: counterexample\n"
        "    target_claim_ids: [C1]\n"
        "    intervention: Sweep activation variance at fixed batch.\n"
        "    predictions:\n"
        "      H0: flat\n"
        "      H1: linear\n"
        "      H2: threshold drop\n"
        "    reconsider_if: Drop disappears under matched precision.\n"
        "    cost_tier: low\n"
        "    evidence_status: planned\n"
        "declared_closest_priors:\n"
        "  - title: Prior Norm Study\n"
        "    mechanism_summary: Fixed epsilon clipping.\n"
        "    claimed_diff: Variance-conditioned diagnostic test.\n",
        encoding="utf-8",
    )
    peers_path = cluster_dir / "peers.json"
    peers = [
        {
            "paper_id": f"peer-{idx}",
            "title": f"Peer Paper {idx}",
            "dossier": {
                "prompt_version": "v4_1",
                "paper_core_claim": f"Peer claim {idx}",
                "novelty_lenses": {"problem_necessity_and_consequence": "high"},
                "claims": [{"id": "C1", "statement": f"Peer claim {idx}", "scope": "bench"}],
            },
        }
        for idx in range(1, 3)
    ]
    peers_path.write_text(json.dumps({"peers": peers}), encoding="utf-8")
    return ledger_path, peers_path


def test_gate_and_router_subagent_persist_blinded_tasks_and_exit_3(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = tmp_path / "run_subagent"
    assert cbe_main(["init", "--run-dir", str(run_dir), "--run-id", "sub1", "--venue", "ICLR", "--year", "2026"]) == int(ExitCode.OK)
    assert cbe_main(["step", "--run-dir", str(run_dir), "--event", "COMPAT_VERIFIED"]) == int(ExitCode.OK)
    assert cbe_main(["step", "--run-dir", str(run_dir), "--event", "EXTRACT_DONE", "--payload-json", '{"candidate_count": 1}']) == int(ExitCode.OK)
    assert cbe_main(["step", "--run-dir", str(run_dir), "--event", "CLUSTER_SELECTED", "--payload-json", '{"cluster_id": "CL-1"}']) == int(ExitCode.OK)
    assert cbe_main(["step", "--run-dir", str(run_dir), "--event", "LEDGER_READY"]) == int(ExitCode.OK)
    ledger_path, peers_path = _write_minimal_gate_inputs(run_dir / "clusters" / "CL-1")

    capsys.readouterr()
    rc_gate = cbe_main([
        "gate", "--run-dir", str(run_dir),
        "--ledger-file", str(ledger_path),
        "--peers-file", str(peers_path),
        "--model", "subagent",
    ])
    assert rc_gate == int(ExitCode.AWAITING_WORKER)
    gate_out = json.loads(capsys.readouterr().out)
    d1_tasks = run_dir / "caches" / "domain1_proposal_check" / "tasks.json"
    assert d1_tasks.is_file()
    assert gate_out["tasks_path"] == str(d1_tasks)
    assert gate_out["task_count"] >= 1
    d1_exit = json.loads((run_dir / "runtime" / "exit_status.json").read_text(encoding="utf-8"))
    assert d1_exit["exit_code"] == 3 and d1_exit["reason"] == "AWAITING_WORKER"
    assert d1_exit["event_seq"] == RunStore(run_dir).load_state().last_seq
    assert d1_exit["details"]["tasks_path"] == str(d1_tasks)

    proj_path = tmp_path / "proj.json"
    proj_path.write_text(json.dumps({"paper_key": "p1", "blind_text": "Claim C1 holds.", "visibility": {}}), encoding="utf-8")
    excerpt_path = tmp_path / "excerpt.txt"
    excerpt_path.write_text("Section 1 reports Claim C1.", encoding="utf-8")

    capsys.readouterr()
    rc_rtr = cbe_main([
        "router", "--run-dir", str(run_dir),
        "--projection-file", str(proj_path),
        "--manuscript-excerpt-file", str(excerpt_path),
        "--pdf-sha256", "a" * 64,
        "--model", "subagent",
    ])
    assert rc_rtr == int(ExitCode.AWAITING_WORKER)
    rtr_out = json.loads(capsys.readouterr().out)
    d2_tasks = run_dir / "caches" / "domain2_evidence_router" / "tasks.json"
    assert d2_tasks.is_file()
    assert rtr_out["tasks_path"] == str(d2_tasks)
    assert rtr_out["task_count"] >= 1
    d2_exit = json.loads((run_dir / "runtime" / "exit_status.json").read_text(encoding="utf-8"))
    assert d2_exit["exit_code"] == 3 and d2_exit["details"]["tasks_path"] == str(d2_tasks)


def test_allow_human_inbox_benchmark_step_block_and_stale_exit_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    auto_dir = tmp_path / "run_auto_optin"
    assert cbe_main([
        "init", "--run-dir", str(auto_dir), "--run-id", "opt1",
        "--mode", "bounded_autonomous", "--allow-human-inbox",
    ]) == int(ExitCode.OK)
    assert (auto_dir / "runtime" / "human_inbox_opt_in.flag").is_file()
    assert cbe_main([
        "inject", "--run-dir", str(auto_dir), "--kind", "domain_prior",
        "--payload-json", '{"observation_O": "allowed"}',
    ]) == int(ExitCode.OK)

    bad_bench = tmp_path / "run_bad_bench"
    assert cbe_main([
        "init", "--run-dir", str(bad_bench), "--run-id", "bb1",
        "--benchmark-mode", "--allow-human-inbox",
    ]) == int(ExitCode.ISOLATION_OR_FIREWALL_VIOLATION)

    bench_dir = tmp_path / "run_bench_step"
    assert cbe_main([
        "init", "--run-dir", str(bench_dir), "--run-id", "bs1", "--benchmark-mode",
    ]) == int(ExitCode.OK)
    assert cbe_main([
        "step", "--run-dir", str(bench_dir), "--event", "COMPAT_VERIFIED",
    ]) == int(ExitCode.ISOLATION_OR_FIREWALL_VIOLATION)

    seq_dir = tmp_path / "run_seq_sync"
    assert cbe_main(["init", "--run-dir", str(seq_dir), "--run-id", "seq1"]) == int(ExitCode.OK)
    assert cbe_main(["step", "--run-dir", str(seq_dir), "--event", "COMPAT_VERIFIED"]) == int(ExitCode.OK)
    ex = json.loads((seq_dir / "runtime" / "exit_status.json").read_text(encoding="utf-8"))
    assert ex["event_seq"] == RunStore(seq_dir).load_state().last_seq

    ex["event_seq"] = 1
    (seq_dir / "runtime" / "exit_status.json").write_text(json.dumps(ex), encoding="utf-8")
    capsys.readouterr()
    assert cbe_main(["brief", "--run-dir", str(seq_dir)]) == int(ExitCode.OK)
    brief_out = capsys.readouterr().out
    assert "superseded; current seq=2" in brief_out

    assert cbe_main(["step", "--run-dir", str(seq_dir), "--event", "EXTRACT_DONE", "--payload-json", '{"candidate_count": 1}']) == int(ExitCode.OK)
    assert cbe_main(["step", "--run-dir", str(seq_dir), "--event", "CLUSTER_SELECTED", "--payload-json", '{"cluster_id": "CL-1"}']) == int(ExitCode.OK)
    assert cbe_main(["step", "--run-dir", str(seq_dir), "--event", "LEDGER_READY"]) == int(ExitCode.OK)
    assert cbe_main(["step", "--run-dir", str(seq_dir), "--event", "GATE_1_5_RESULT", "--payload-json", '{"routing_decision": "pass_to_probe"}']) == int(ExitCode.AWAITING_HUMAN)
    assert json.loads((seq_dir / "runtime" / "exit_status.json").read_text(encoding="utf-8"))["exit_code"] == 10
    assert cbe_main([
        "override", "--run-dir", str(seq_dir), "--checkpoint", "H1",
        "--action", "proceed", "--reason", "ok", "--signed-by", "pi",
    ]) == int(ExitCode.OK)
    ex_after = json.loads((seq_dir / "runtime" / "exit_status.json").read_text(encoding="utf-8"))
    assert ex_after["exit_code"] == 0 and ex_after["event_seq"] == RunStore(seq_dir).load_state().last_seq
