"""Offline synthetic unit tests for CBE v1 runtime config, executors, and workspace_env."""

from __future__ import annotations

import json
import math
import os
import stat
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from cbe.contracts import ContractError, IsolationViolationError, ReconcileRequiredError
from cbe.runtime.config import (
    FalsificationConfig,
    load_workspace_budget,
    validate_falsification_config,
)
from cbe.runtime.executors import (
    JobExecutionResult,
    PosixWorkspaceExecutor,
    WorkspaceRunResult,
)
from cbe.runtime.falsification_gate import EvidenceScope as CanonicalEvidenceScope
from cbe.runtime.workspace_env import (
    EvidenceScope,
    LabBroker,
    LabBrokerConfig,
    LabQueryRequest,
    ReplayOracleCheckRequest,
    Wave3ScoreRequest,
    audit_workspace_source,
    compute_workspace_tree_sha256,
    create_snapshot,
    estimate_effective_param_delta,
    evaluate_staged,
    inspect_workspace,
    publish_baseline_abstain,
    publish_verified,
    resolve_workspace_route,
    restore_snapshot,
    restore_unsplit_dev_bundle,
    run_replay_oracle_check,
    score_wave3_confirm,
    seal_unsplit_holdout,
)


def _write_exec(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
    return path


def _make_synthetic_workspace(root: Path, *, method_code: str | None = None, control: bool = False) -> Path:
    ws = root / "ws"
    for sub in ("src", "data", "literature"):
        (ws / sub).mkdir(parents=True, exist_ok=True)
    (ws / "program.md").write_text("# Synthetic Discovery Task\nFit x -> y.\n", encoding="utf-8")
    (ws / "literature" / "notes.md").write_text("# Background\nLinear trend.\n", encoding="utf-8")
    task_doc = {
        "title": "Synthetic Task",
        "evaluation_mode": "control_batch" if control else "predict",
        "ood_query_examples": [{"x": 2.0}],
    }
    (ws / "task.json").write_text(json.dumps(task_doc), encoding="utf-8")
    (ws / "budget.json").write_text(
        json.dumps({"llm_tokens": 10000, "c_lab_cap": 5.0, "max_promotions": 4, "promotion_cooldown": 0.05}),
        encoding="utf-8",
    )
    rng = np.random.default_rng(7)
    x = rng.normal(size=(20, 2))
    y = 2.0 * x[:, 0] - 0.5 * x[:, 1]
    np.savez(ws / "data" / "dev_bundle.npz", X=x, y=y, obs_batch=x[:4])
    code = method_code or (
        "import numpy as np\n"
        "def fit_and_evaluate(train_bundle, eval_inputs, seed, oracle=None):\n"
        "    X = eval_inputs['X']\n"
        "    return {'predictions': (X[:, 0] * 1.5).tolist()}\n"
        "def predict_regime(query):\n"
        "    base = float(query.get('x', 0.0))\n"
        "    return [base + i * 0.01 for i in range(99)]\n"
        "def act_batch(obs):\n"
        "    return [[float(v) * 0.5 for v in row] for row in obs]\n"
    )
    (ws / "src" / "method.py").write_text(code, encoding="utf-8")
    return ws


def test_budget_extended_keys_validation_and_unknown_rejection(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "budget.json").write_text(
        json.dumps(
            {
                "llm_tokens": 50000,
                "cgroup_compute_cap": 10.0,
                "wall_sec_cap": 300.0,
                "usd_cap": 2.5,
                "c_lab_cap": 99.0,
                "max_promotions": 6,
                "promotion_cooldown": 0.025,
            }
        ),
        encoding="utf-8",
    )
    budget = load_workspace_budget(ws)
    assert budget is not None
    assert budget.c_lab_cap == 99.0
    assert budget.cgroup_compute_cap == 10.0
    assert budget.max_promotions == 6
    assert budget.promotion_cooldown == 0.025

    bad_payloads = [
        {"max_promotions": True},
        {"max_promotions": 0},
        {"promotion_cooldown": 1.1},
        {"promotion_cooldown": -0.01},
        {"c_lab_cap": -1.0},
        {"c_lab_cap": math.nan},
        {"c_lab_cap": math.inf},
        {"extra_unknown_key": 1},
    ]
    for bad in bad_payloads:
        (ws / "budget.json").write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ContractError):
            load_workspace_budget(ws)


def test_falsification_config_attribution_and_sealed_rollback() -> None:
    ok_same = validate_falsification_config(
        FalsificationConfig(falsifier_mode="same-model", critic_model="model-a"),
        solver_model="model-a",
    )
    assert ok_same.critic_model == "model-a"

    ok_cross = validate_falsification_config(
        FalsificationConfig(falsifier_mode="cross-model", critic_model="model-b"),
        solver_model="model-a",
    )
    assert ok_cross.falsifier_mode == "cross-model"

    with pytest.raises(ContractError, match="CONFIG_ATTRIBUTION_CONFLICT"):
        validate_falsification_config(
            FalsificationConfig(falsifier_mode="same-model", critic_model="model-b"),
            solver_model="model-a",
        )

    with pytest.raises(ContractError, match="CONFIG_ATTRIBUTION_CONFLICT"):
        validate_falsification_config(
            FalsificationConfig(falsifier_mode="same-model", critic_model="model-b"),
            solver_model=None,
        )

    with pytest.raises(ContractError, match="requires --critic-model"):
        validate_falsification_config(FalsificationConfig(falsifier_mode="cross-model"))

    with pytest.raises(IsolationViolationError, match="rollback_on_fail"):
        validate_falsification_config(
            FalsificationConfig(rollback_on_fail=False),
            benchmark_sealed=True,
        )

    for bad_cfg in (
        FalsificationConfig(engine="v3"),
        FalsificationConfig(falsifier_mode="invalid"),
        FalsificationConfig(max_falsifier_rounds=3),
        FalsificationConfig(max_falsifier_rounds=True),  # type: ignore[arg-type]
        FalsificationConfig(wave_budget=0),
        FalsificationConfig(wave_max_explore_frac=1.0),
        FalsificationConfig(holdout_fraction=0.6),
        FalsificationConfig(alpha=0.5),
    ):
        with pytest.raises(ContractError):
            validate_falsification_config(bad_cfg)


def test_resolve_workspace_route_precedence_and_fail_closed(tmp_path: Path) -> None:
    assert resolve_workspace_route(None, deliverable="paper", workspace_profile="workspace-falsify") == "paper"
    legacy_ws = tmp_path / "legacy"
    legacy_ws.mkdir()
    with pytest.raises(ContractError, match="Missing task.json"):
        resolve_workspace_route(legacy_ws, deliverable="workspace", workspace_profile="workspace-falsify")
    with pytest.raises(ContractError, match="workspace_dir"):
        resolve_workspace_route(None, deliverable="workspace", workspace_profile="workspace-falsify")

    falsify_ws = _make_synthetic_workspace(tmp_path)
    assert resolve_workspace_route(falsify_ws, deliverable="workspace", workspace_profile="workspace-falsify") == "workspace-falsify"
    assert resolve_workspace_route(falsify_ws, deliverable="workspace", workspace_profile="workspace-falsify", engine="falsify") == "workspace-falsify"

    with pytest.raises(ContractError, match="Unsupported workspace_profile"):
        resolve_workspace_route(falsify_ws, deliverable="workspace", workspace_profile="workspace-discovery")
    with pytest.raises(ContractError, match="Unsupported workspace_profile"):
        resolve_workspace_route(falsify_ws, deliverable="workspace", workspace_profile="workspace-full")
    with pytest.raises(ContractError, match="Unsupported workspace engine"):
        resolve_workspace_route(falsify_ws, deliverable="workspace", workspace_profile="workspace-falsify", engine="fsm")

    bad_ws = tmp_path / "bad_ws"
    bad_ws.mkdir()
    (bad_ws / "task.json").write_text("{not-json", encoding="utf-8")
    with pytest.raises(ContractError, match="Malformed JSON"):
        resolve_workspace_route(bad_ws, deliverable="workspace", workspace_profile="workspace-falsify")

    (bad_ws / "task.json").write_text('["not-object"]', encoding="utf-8")
    with pytest.raises(ContractError, match="JSON object"):
        resolve_workspace_route(bad_ws, deliverable="workspace", workspace_profile="workspace-falsify")

    outside = tmp_path / "outside.json"
    outside.write_text('{"title": "escape"}', encoding="utf-8")
    sym_ws = tmp_path / "sym_ws"
    sym_ws.mkdir()
    (sym_ws / "task.json").symlink_to(outside)
    with pytest.raises(IsolationViolationError, match="symlink"):
        resolve_workspace_route(sym_ws, deliverable="workspace", workspace_profile="workspace-falsify")


def test_executor_run_dev_final_bridge_env_and_json_parsing(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    run_dir = tmp_path / "run"
    ws.mkdir()
    _write_exec(
        ws / "run_dev.sh",
        "#!/usr/bin/env bash\n"
        "echo 'log line before json'\n"
        "echo \"args=$*\" > args.txt\n"
        "echo \"bin=${FRONTIERSCI_BIN:-missing}\" > env.txt\n"
        "echo \"sock=${FRONTIERSCI_LAB_SOCK:-missing}\" >> env.txt\n"
        "echo \"secret=${API_SECRET:-scrubbed}\" >> env.txt\n"
        'echo \'{"promoted": true, "reason": "promoted", "dev_loss": 0.12, "incumbent_dev_loss": 0.25, "budget_fraction": 0.3, "promotion_count": 2}\'\n',
    )
    executor = PosixWorkspaceExecutor(run_dir=run_dir)
    with patch.dict(os.environ, {"FRONTIERSCI_BIN": "/opt/fs", "API_SECRET": "top-secret"}, clear=False):
        res = executor.run_dev(
            ws,
            "op-final-1",
            final=True,
            extra_env={"FRONTIERSCI_LAB_SOCK": "/tmp/lab.sock", "ROGUE_KEY": "nope"},
        )
    assert res.promoted is True
    assert res.dev_loss == 0.12
    assert res.incumbent_dev_loss == 0.25
    assert res.budget_fraction == 0.3
    assert res.promotion_count == 2
    assert res.reason == "promoted"
    assert res.raw_outcome is not None and res.raw_outcome["promotion_count"] == 2
    assert "--final" in (ws / "args.txt").read_text(encoding="utf-8")
    env_text = (ws / "env.txt").read_text(encoding="utf-8")
    assert "bin=/opt/fs" in env_text
    assert "sock=/tmp/lab.sock" in env_text
    assert "secret=scrubbed" in env_text

    receipt = executor.write_workspace_delivery_receipt(
        run_dir, ws, profile="workspace-falsify", promoted=True, budget_summary={"c_lab": 1.0}
    )
    assert json.loads(receipt.read_text(encoding="utf-8"))["profile"] == "workspace-falsify"


def test_inspect_snapshot_restore_and_source_audit(tmp_path: Path) -> None:
    ws = _make_synthetic_workspace(tmp_path)
    run_dir = tmp_path / "run"
    ctx = inspect_workspace(ws)
    assert ctx.task_spec["title"] == "Synthetic Task"
    assert "notes.md" in ctx.literature
    assert "method.py" in ctx.src_files
    assert "X" in ctx.dev_bundle_summary
    assert ctx.dev_bundle_summary["X"].shape == (20, 2)
    assert ctx.dev_bundle_summary["X"].finite_count == 40
    assert ctx.has_run_dev is False

    base_snap = create_snapshot(ws, run_dir / "falsification" / "snapshots")
    audit_ok = audit_workspace_source(ws, base_snap, diff_cap_bytes=500)
    assert audit_ok.passed is True
    assert audit_ok.diff_bytes == 0

    (ws / "src" / "method.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
    (ws / "src" / "stray.txt").write_text("bad", encoding="utf-8")
    audit_bad = audit_workspace_source(ws, base_snap, diff_cap_bytes=500)
    assert audit_bad.passed is False
    assert any(v.startswith("invalid_python:") for v in audit_bad.violations)
    assert "non_py_entry:stray.txt" in audit_bad.violations

    restored_sha = restore_snapshot(ws, base_snap)
    assert restored_sha == base_snap.tree_sha256
    assert compute_workspace_tree_sha256(ws) == base_snap.tree_sha256
    assert not (ws / "src" / "stray.txt").exists()


def test_evaluate_staged_never_invokes_run_dev_and_scrubs_bridge_env(tmp_path: Path) -> None:
    ws = _make_synthetic_workspace(tmp_path, control=True)
    sentinel = tmp_path / "run_dev_was_called"
    _write_exec(
        ws / "run_dev.sh",
        f"#!/usr/bin/env bash\ntouch {sentinel}\necho '{{\"promoted\": true}}'\n",
    )
    cand_code = (
        "import os\n"
        "def fit_and_evaluate(train_bundle, eval_inputs, seed, oracle=None):\n"
        "    assert 'FRONTIERSCI_BIN' not in os.environ\n"
        "    assert 'FRONTIERSCI_LAB_SOCK' not in os.environ\n"
        "    assert 'y' not in eval_inputs\n"
        "    return {'policy_ready': True, 'predictions': [float(r[0]) for r in eval_inputs['X']]}\n"
        "def predict_regime(query):\n"
        "    return [float(i) for i in range(99)]\n"
        "def act_batch(obs):\n"
        "    return [[1.0, 2.0] for _ in obs]\n"
    )
    with patch.dict(os.environ, {"FRONTIERSCI_BIN": "/secret/bin", "FRONTIERSCI_LAB_SOCK": "/secret/sock"}, clear=False):
        res = evaluate_staged(ws, {"method.py": cand_code}, tmp_path / "stage")
    assert res.ok is True, res.error
    assert not sentinel.exists()
    assert res.predictions is not None and len(res.predictions["predictions"]) == 20
    assert len(res.quantiles["q_0"]) == 99
    assert res.control_actions is not None and len(res.control_actions) == 4


def test_publish_verified_success_exit3_rollback_and_final_timeout(tmp_path: Path) -> None:
    ws = _make_synthetic_workspace(tmp_path)
    run_dir = tmp_path / "run"
    snaps = run_dir / "falsification" / "snapshots"
    fallback = create_snapshot(ws, snaps)

    (ws / "src" / "method.py").write_text("# candidate b\ndef fit_and_evaluate(t, e, s, oracle=None): return {'predictions': []}\n", encoding="utf-8")
    candidate = create_snapshot(ws, snaps)
    restore_snapshot(ws, fallback)

    # 1. Exit-3 rejection -> automatic rollback to fallback with dirty_count == 0
    _write_exec(
        ws / "run_dev.sh",
        "#!/usr/bin/env bash\necho '{\"promoted\": false, \"reason\": \"retained_incumbent\"}'\nexit 3\n",
    )
    rejected = publish_verified(ws, run_dir, candidate, fallback, force_promote=True)
    assert rejected.status == "ROLLED_BACK"
    assert rejected.strict_promotion_rejected is True
    assert rejected.dirty_count == 0
    assert compute_workspace_tree_sha256(ws) == fallback.tree_sha256

    # 2. Clean promotion -> PUBLISHED with dirty_count == 0
    _write_exec(
        ws / "run_dev.sh",
        "#!/usr/bin/env bash\necho '{\"promoted\": true, \"reason\": \"promoted_forced\"}'\nexit 0\n",
    )
    published = publish_verified(ws, run_dir, candidate, fallback, decisions={"d00": 0.75}, force_promote=True)
    assert published.status == "PUBLISHED"
    assert published.promoted is True
    assert published.dirty_count == 0
    assert (ws / "decisions.json").is_file()

    # 3. Ambiguous timeout on --final -> RECONCILE_REQUIRED receipt and exception (never retried)
    executor = PosixWorkspaceExecutor(run_dir=run_dir)
    timed_out_res = WorkspaceRunResult(
        job=JobExecutionResult("op", -9, "", "timeout", 5.0, True),
        promoted=False,
        strict_promotion_rejected=False,
        decisions_synced=False,
        reason=None,
    )
    with patch.object(executor, "run_dev", return_value=timed_out_res) as mock_run:
        with pytest.raises(ReconcileRequiredError):
            publish_verified(ws, run_dir, candidate, fallback, final=True, executor=executor)
        assert mock_run.call_count == 1
    receipt_doc = json.loads((run_dir / "falsification" / "publication_receipt.json").read_text(encoding="utf-8"))
    assert receipt_doc["status"] == "RECONCILE_REQUIRED"


def test_lab_broker_explore_cap_and_confirm_visibility_filter(tmp_path: Path) -> None:
    ws = _make_synthetic_workspace(tmp_path)
    run_dir = tmp_path / "run"
    _write_exec(
        ws / "data" / "lab.py",
        "import argparse, json\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--summary', action='store_true')\n"
        "p.add_argument('--dry-run', action='store_true')\n"
        "p.add_argument('--design', default=None)\n"
        "p.add_argument('--replicate', type=int, default=0)\n"
        "a = p.parse_args()\n"
        "if a.summary:\n"
        "    print(json.dumps({'remaining': 4}))\n"
        "elif a.dry_run:\n"
        "    print(json.dumps({'valid': True}))\n"
        "else:\n"
        "    d = json.loads(a.design)\n"
        "    print(json.dumps({'ok': True, 'y': d['u'] * 2.0}))\n",
    )
    broker = LabBroker(LabBrokerConfig(workspace_dir=ws, run_dir=run_dir, dev_budget=4.0, wave_max_explore_frac=0.5))
    assert broker.max_explore_queries == 2
    assert broker.summary() == {"remaining": 4}
    assert broker.dry_run({"u": 1.0}) == {"valid": True}

    broker.query(LabQueryRequest(design={"u": 1.0}, wave="wave1", scope=EvidenceScope.EXPLORE))
    broker.query(LabQueryRequest(design={"u": 2.0}, wave="wave1", scope=EvidenceScope.EXPLORE))
    with pytest.raises(ContractError, match="explore cap"):
        broker.query(LabQueryRequest(design={"u": 3.0}, wave="wave2", scope=EvidenceScope.EXPLORE))

    broker.query(LabQueryRequest(design={"u": 4.0}, wave="wave2", scope=EvidenceScope.CHALLENGE))
    broker.query(LabQueryRequest(design={"u": 5.0}, wave="wave3", scope=EvidenceScope.CONFIRM))
    assert broker.wave_counts == {"wave1": 2, "wave2": 1, "wave3": 1}
    assert len(broker.all_history()) == 4
    visible = broker.solver_visible_history()
    assert len(visible) == 3
    assert all(row["scope"] != "CONFIRM" for row in visible)


def test_replay_oracle_check_catches_ignoring_vs_sensitive_candidate(tmp_path: Path) -> None:
    ws = _make_synthetic_workspace(tmp_path)
    req = ReplayOracleCheckRequest(
        replay_a=({"y": 1.0},),
        replay_b=({"y": 9.0},),
    )
    ignoring_code = (
        "def fit_and_evaluate(train_bundle, eval_inputs, seed, oracle=None):\n"
        "    return {'predictions': [0.5]}\n"
    )
    sensitive_code = (
        "def fit_and_evaluate(train_bundle, eval_inputs, seed, oracle=None):\n"
        "    if oracle is None or oracle.remaining_budget() <= 0:\n"
        "        return {'predictions': [0.0]}\n"
        "    obs = oracle.query({'u': 1.0})\n"
        "    return {'predictions': [float(obs['y'])]}\n"
    )
    stage_root = tmp_path / "replay_stage"
    res_ignore = run_replay_oracle_check(ws, {"method.py": ignoring_code}, stage_root, req)
    assert res_ignore.ok is True
    assert res_ignore.oracle_sensitive is False
    assert res_ignore.mock_non_evidence is True
    assert res_ignore.exhausted_fallback_ok is True

    res_sens = run_replay_oracle_check(ws, {"method.py": sensitive_code}, stage_root, req)
    assert res_sens.ok is True
    assert res_sens.oracle_sensitive is True
    assert res_sens.max_abs_diff == pytest.approx(8.0)
    assert res_sens.mock_non_evidence is True
    assert res_sens.exhausted_fallback_ok is True


def test_evidence_scope_is_unified_canonical_enum() -> None:
    assert EvidenceScope is CanonicalEvidenceScope
    assert [m.value for m in EvidenceScope] == ["EXPLORE", "CHALLENGE", "CONFIRM"]


def test_evaluate_staged_prefixed_archive_decision_items_and_padding(tmp_path: Path) -> None:
    ws = tmp_path / "ws_prefixed"
    for sub in ("src", "data", "literature"):
        (ws / sub).mkdir(parents=True, exist_ok=True)
    task_doc = {
        "title": "Prefixed Archive Task",
        "evaluation_mode": "predict",
        "ood_query_examples": [{"x": 10.0}],
        "decision_items": [
            {"item_id": "d00", "query_payload": {"x": 1.0}},
            {"item_id": "d01", "query_payload": {"x": 3.5}},
        ],
    }
    (ws / "task.json").write_text(json.dumps(task_doc), encoding="utf-8")
    rng = np.random.default_rng(12)
    tr_x = rng.normal(size=(16, 2))
    tr_y = 2.0 * tr_x[:, 0] + 0.3
    ev_x = rng.normal(size=(8, 2))
    ev_y = 2.0 * ev_x[:, 0] + 0.3
    np.savez(
        ws / "data" / "dev_bundle.npz",
        train_eval_configs=tr_x,
        train_y=tr_y,
        train_sub_trajs_dt=np.full(3, 0.1),
        train_sub_trajs_state=rng.normal(size=(3, 4)),
        eval_eval_configs=ev_x,
        eval_y=ev_y,
    )
    cand_code = (
        "import numpy as np\n"
        "_MEAN_Y = 0.0\n"
        "def fit_and_evaluate(train_bundle, eval_inputs, seed, oracle=None):\n"
        "    global _MEAN_Y\n"
        "    assert 'y' not in eval_inputs\n"
        "    assert 'eval_configs' in eval_inputs\n"
        "    assert len(train_bundle['sub_trajs']) == 3\n"
        "    assert 'dt' in train_bundle['sub_trajs'][0]\n"
        "    _MEAN_Y = float(np.mean(train_bundle['y']))\n"
        "    preds = eval_inputs['eval_configs'][:, 0] * 2.0 + _MEAN_Y\n"
        "    return {'predictions': preds.tolist()}\n"
        "def predict_regime(query):\n"
        "    center = float(query['x']) + _MEAN_Y\n"
        "    return [center + i * 0.01 for i in range(99)]\n"
    )
    res = evaluate_staged(ws, {"method.py": cand_code}, tmp_path / "stage_pref")
    assert res.ok is True, res.error
    assert res.eval_targets is not None and len(res.eval_targets) == 8
    assert res.predictions is not None and len(res.predictions["predictions"]) == 8
    assert res.padding_check_passed is True
    assert set(res.quantiles.keys()) == {"q_0"}
    assert set(res.decision_quantiles.keys()) == {"d00", "d01"}
    assert res.decision_quantiles["d01"][0] - res.decision_quantiles["d00"][0] == pytest.approx(2.5)

    # Target perturbation shifts coupled outputs, rejects invalid deltas.
    pert = evaluate_staged(ws, {"method.py": cand_code}, tmp_path / "stage_pref", target_noise_delta=0.5)
    assert pert.ok is True, pert.error
    assert pert.decision_quantiles["d00"] != res.decision_quantiles["d00"]
    assert pert.padding_check_passed is None
    with pytest.raises(ContractError, match="target_noise_delta"):
        evaluate_staged(ws, {"method.py": cand_code}, tmp_path / "stage_pref", target_noise_delta=-0.1)

    # Batch-length-leaking candidate fails the padding invariance check.
    leaky_code = cand_code.replace(
        "preds = eval_inputs['eval_configs'][:, 0] * 2.0 + _MEAN_Y",
        "preds = eval_inputs['eval_configs'][:, 0] * 2.0 + float(len(eval_inputs['eval_configs']))",
    )
    leaky = evaluate_staged(ws, {"method.py": leaky_code}, tmp_path / "stage_pref")
    assert leaky.ok is True, leaky.error
    assert leaky.padding_check_passed is False


def test_evaluate_staged_control_batch_inferred_obs_and_policy_ready_check(tmp_path: Path) -> None:
    ws = tmp_path / "ws_ctrl"
    for sub in ("src", "data"):
        (ws / sub).mkdir(parents=True, exist_ok=True)
    (ws / "task.json").write_text(json.dumps({"title": "Ctrl", "evaluation_mode": "control_batch"}), encoding="utf-8")
    rng = np.random.default_rng(3)
    np.savez(
        ws / "data" / "dev_bundle.npz",
        train_obs_hist=rng.normal(size=(6, 8, 5)),
        train_act_hist=rng.normal(size=(6, 8, 2)),
        eval_horizon=np.array(8),
        eval_n_channels=np.array(2),
    )
    good_ctrl = (
        "import numpy as np\n"
        "def fit_and_evaluate(train_bundle, eval_inputs, seed, oracle=None):\n"
        "    return {'policy_ready': True}\n"
        "def act_batch(obs):\n"
        "    return np.zeros((obs.shape[0], 2), dtype=np.float64)\n"
    )
    res_ok = evaluate_staged(ws, {"method.py": good_ctrl}, tmp_path / "stage_ctrl")
    assert res_ok.ok is True, res_ok.error
    assert res_ok.policy_ready is True
    assert res_ok.control_actions is not None and len(res_ok.control_actions) == 4
    assert len(res_ok.control_actions[0]) == 2

    bad_ctrl = (
        "def fit_and_evaluate(train_bundle, eval_inputs, seed, oracle=None):\n"
        "    return {'policy_ready': False}\n"
        "def act_batch(obs):\n"
        "    return [[0.0, 0.0] for _ in obs]\n"
    )
    res_bad = evaluate_staged(ws, {"method.py": bad_ctrl}, tmp_path / "stage_ctrl")
    assert res_bad.ok is False
    assert res_bad.policy_ready is False
    assert res_bad.error is not None and "policy_ready" in res_bad.error


def test_integer_target_bootstrap_perturbation_and_small_scale_float(tmp_path: Path) -> None:
    ws = tmp_path / "ws_cls"
    for sub in ("src", "data"):
        (ws / sub).mkdir(parents=True, exist_ok=True)
    (ws / "task.json").write_text(json.dumps({"title": "Cls"}), encoding="utf-8")
    rng = np.random.default_rng(17)
    x = rng.normal(size=(40, 2))
    y = (x[:, 0] > 0.0).astype(np.int64)
    np.savez(ws / "data" / "dev_bundle.npz", train_X=x, train_y=y, eval_X=x[:8], eval_y=y[:8])
    cls_code = (
        "import numpy as np\n"
        "def fit_and_evaluate(train_bundle, eval_inputs, seed, oracle=None):\n"
        "    ty = train_bundle['y']\n"
        "    assert np.issubdtype(ty.dtype, np.integer)\n"
        "    assert set(np.unique(ty).tolist()).issubset({0, 1})\n"
        "    prior = float(np.mean(ty))\n"
        "    return {'predictions': [prior] * len(eval_inputs['X']), 'dtype': str(ty.dtype)}\n"
    )
    base = evaluate_staged(ws, {"method.py": cls_code}, tmp_path / "stage_cls")
    pert = evaluate_staged(ws, {"method.py": cls_code}, tmp_path / "stage_cls", target_noise_delta=0.25)
    assert base.ok and pert.ok, (base.error, pert.error)
    assert pert.predictions is not None and pert.predictions["dtype"] == "int64"
    assert pert.predictions["predictions"][0] != base.predictions["predictions"][0]


def test_estimate_effective_param_delta_rk4_vs_poly() -> None:
    base = {"method.py": "def fit_and_evaluate(t, e, s): return {'predictions': [0.0]}\n"}
    rk4_lines = [
        "def rk4_step(y, dt, a, b):",
        "    k1 = a * y + b",
        "    k2 = a * (y + dt * k1 / 2) + b",
        "    k3 = a * (y + dt * k2 / 2) + b",
        "    k4 = a * (y + dt * k3) + b",
        "    return y + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)",
    ]
    rk4_lines += [f"def helper_{i}(x):\n    return x + 0" for i in range(25)]
    rk4_lines += [
        "def fit_and_evaluate(t, e, s):",
        "    alpha, beta = 0.37, 1.42",
        "    return {'predictions': [rk4_step(0, 1, alpha, beta)]}",
    ]
    cand_rk4 = {"method.py": "\n".join(rk4_lines) + "\n"}
    delta_rk4 = estimate_effective_param_delta(base, cand_rk4)
    assert delta_rk4 <= 5.0

    poly_vals = ", ".join(f"{0.11 * (i + 1):.4f}" for i in range(15))
    cand_poly = {"method.py": f"def fit_and_evaluate(t, e, s): return {{'predictions': [{poly_vals}]}}\n"}
    assert estimate_effective_param_delta(base, cand_poly) >= 15.0


def test_score_wave3_confirm_tier_a_catches_h_blind_and_tier_b(tmp_path: Path) -> None:
    ws = tmp_path / "ws_w3"
    for sub in ("src", "data"):
        (ws / sub).mkdir(parents=True, exist_ok=True)
    (ws / "task.json").write_text(json.dumps({"title": "Wave3"}), encoding="utf-8")
    rng = np.random.default_rng(5)
    u = rng.uniform(-1.0, 1.0, size=20)
    h = np.zeros(20)
    y = 2.0 * u + 5.0 * h
    np.savez(ws / "data" / "dev_bundle.npz", u=u, h=h, y=y)

    champ_code = (
        "def fit_and_evaluate(train_bundle, eval_inputs, seed, oracle=None):\n"
        "    return {'predictions': [2.0 * float(u) + 5.0 * float(h) for u, h in zip(eval_inputs['u'], eval_inputs['h'])]}\n"
    )
    h_blind_code = (
        "def fit_and_evaluate(train_bundle, eval_inputs, seed, oracle=None):\n"
        "    return {'predictions': [2.0 * float(u) for u in eval_inputs['u']]}\n"
    )
    confirm_a = (
        {"design": {"u": 0.2, "h": 1.0}, "response": {"y": 5.4}},
        {"design": {"u": -0.3, "h": 2.0}, "response": {"y": 9.4}},
        {"design": {"u": 0.5, "h": -1.5}, "response": {"y": -6.5}},
    )
    res_a = score_wave3_confirm(
        Wave3ScoreRequest(
            workspace_dir=ws,
            candidate_src={"method.py": h_blind_code},
            champion_src={"method.py": champ_code},
            staging_root=tmp_path / "stage_w3",
            confirm_records=confirm_a,
            holdout_median_loss=0.01,
        )
    )
    assert res_a.tier == "A"
    assert res_a.scored is True
    assert res_a.passed is False
    assert "WAVE3_CONFIRM_REGRESSION" in res_a.reason_codes

    confirm_b = (
        {"design": {"u": 0.2, "h": 1.0}, "response": {"spectrum": [1.0, 2.0], "energy": 3.0}},
    )
    res_b = score_wave3_confirm(
        Wave3ScoreRequest(
            workspace_dir=ws,
            candidate_src={"method.py": h_blind_code},
            champion_src={"method.py": champ_code},
            staging_root=tmp_path / "stage_w3",
            confirm_records=confirm_b,
        )
    )
    assert res_b.tier == "B"
    assert res_b.scored is False
    assert res_b.passed is True


def test_seal_and_restore_unsplit_holdout_sha256_roundtrip(tmp_path: Path) -> None:
    ws = tmp_path / "ws_vault"
    for sub in ("src", "data"):
        (ws / sub).mkdir(parents=True, exist_ok=True)
    (ws / "task.json").write_text(json.dumps({"title": "Unsplit"}), encoding="utf-8")
    rng = np.random.default_rng(9)
    x = rng.normal(size=(40, 2))
    y = 3.0 * x[:, 0] - x[:, 1]
    npz_path = ws / "data" / "dev_bundle.npz"
    np.savez(npz_path, X=x, y=y)
    before_bytes = npz_path.read_bytes()

    vault = seal_unsplit_holdout(ws, tmp_path / "vault", holdout_fraction=0.25, seed=7)
    assert vault.masked is True
    assert vault.n_total == 40
    assert vault.n_train == 30
    assert vault.n_holdout == 10
    assert len(vault.holdout_indices) == 10
    with np.load(npz_path, allow_pickle=False) as masked_arc:
        assert masked_arc["X"].shape[0] == 30
        assert masked_arc["y"].shape[0] == 30

    code = (
        "def fit_and_evaluate(train_bundle, eval_inputs, seed, oracle=None):\n"
        "    return {'predictions': [float(r[0]) * 3.0 - float(r[1]) for r in eval_inputs['X']]}\n"
    )
    ev = evaluate_staged(
        ws,
        {"method.py": code},
        tmp_path / "stage_vault",
        vault_bundle_path=vault.vault_dir / "dev_bundle.npz",
        holdout_indices=vault.holdout_indices,
    )
    assert ev.ok is True, ev.error
    assert ev.eval_targets is not None and len(ev.eval_targets) == 10

    restore_unsplit_dev_bundle(ws, vault)
    assert npz_path.read_bytes() == before_bytes


def test_publish_baseline_abstain_zero_strict_promotion(tmp_path: Path) -> None:
    ws = _make_synthetic_workspace(tmp_path)
    run_dir = tmp_path / "run_abstain"
    base_snap = create_snapshot(ws, run_dir / "falsification" / "snapshots")
    (ws / "src" / "method.py").write_text("# dirty candidate\n", encoding="utf-8")

    executor = PosixWorkspaceExecutor(run_dir=run_dir)
    ok_res = WorkspaceRunResult(
        job=JobExecutionResult("op", 0, "{}", "", 0.1, False),
        promoted=False,
        strict_promotion_rejected=False,
        decisions_synced=False,
        reason="final_abstain_ok",
    )
    with patch.object(executor, "run_dev", return_value=ok_res) as mock_run:
        rec = publish_baseline_abstain(ws, run_dir, base_snap, final=False, executor=executor)
        assert mock_run.call_count == 0
        assert rec.status == "RETAIN_BASELINE_ABSTAIN"
        assert rec.promoted is False
        assert rec.dirty_count == 0
        assert rec.decisions_synced is False
        assert not (ws / "decisions.json").exists()
        assert compute_workspace_tree_sha256(ws) == base_snap.tree_sha256

        rec_final = publish_baseline_abstain(ws, run_dir, base_snap, final=True, executor=executor)
        assert mock_run.call_count == 1
        _, kwargs = mock_run.call_args
        assert kwargs["promote"] is False
        assert kwargs["strict_promotion"] is False
        assert kwargs["final"] is True
        assert rec_final.status == "RETAIN_BASELINE_ABSTAIN"
        assert rec_final.promoted is False
        assert rec_final.dirty_count == 0
