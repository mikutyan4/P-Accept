"""End-to-end tests for the CBE v1 wave-based Solver <-> Executable Falsification Gate loop."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from p_accept.evaluators.base import BaseOfflineEvaluator, EvalResponse

from cbe.cli import _build_falsification_config, build_parser, main
from cbe.enums import ExitCode, FsmState, OperatingMode
from cbe.runtime.config import RuntimeConfig, FalsificationConfig
from cbe.runtime.controller import ControllerRunSpec, ResearchController
from cbe.runtime.workspace_env import compute_workspace_tree_sha256
from cbe.state.budgets import OuterPolicy
from cbe.state.store import RunState, RunStore

_BASELINE_METHOD = """\
import numpy as np

def fit_and_evaluate(train_bundle, eval_inputs, seed, oracle=None):
    y = np.asarray(train_bundle["y"], dtype=np.float64)
    y_pred = np.full_like(y, float(np.mean(y)))
    losses = (y - y_pred) ** 2
    return {"y_pred": y_pred.tolist(), "losses": losses.tolist(), "loss": float(np.mean(losses))}

def predict_regime(query):
    return np.linspace(-1.0, 1.0, 99).tolist()
"""

_IMPROVED_METHOD = """\
import numpy as np

_STATE = {"mean": 0.0, "std": 1.0, "coef": None}

def fit_and_evaluate(train_bundle, eval_inputs, seed, oracle=None):
    X = np.asarray(train_bundle["X"], dtype=np.float64)
    y = np.asarray(train_bundle["y"], dtype=np.float64)
    X_ev = np.asarray(eval_inputs["X"], dtype=np.float64)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    y_pred = X_ev @ coef
    resid = y - X @ coef
    _STATE["coef"] = coef
    _STATE["mean"] = float(np.mean(y))
    _STATE["std"] = max(float(np.std(resid)), 0.05)
    if oracle is not None and oracle.remaining_budget() > 0:
        row = oracle.query({"x0": 0.0, "x1": 0.0})
        _STATE["mean"] += 0.01 * float(row.get("y", 0.0))
    losses = resid ** 2
    return {"y_pred": y_pred.tolist(), "losses": losses.tolist(), "loss": float(np.mean(losses))}

def predict_regime(query):
    x0 = float(query.get("x0", 0.0)) if isinstance(query, dict) else 0.0
    center = _STATE["mean"] + 0.1 * x0
    return np.linspace(center - _STATE["std"], center + _STATE["std"], 99).tolist()
"""

_IMPROVED_WITH_RATCHET_TICKET_METHOD = """\
import numpy as np

_STATE = {"mean": 0.0, "std": 1.0}

def fit_and_evaluate(train_bundle, eval_inputs, seed, oracle=None):
    X = np.asarray(train_bundle["X"], dtype=np.float64)
    y = np.asarray(train_bundle["y"], dtype=np.float64)
    X_ev = np.asarray(eval_inputs["X"], dtype=np.float64)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    y_pred = X_ev @ coef
    resid = y - X @ coef
    _STATE["mean"] = float(np.mean(y))
    _STATE["std"] = max(float(np.std(resid)), 0.05)
    losses = resid ** 2
    return {"y_pred": y_pred.tolist(), "losses": losses.tolist(), "loss": float(np.mean(losses))}

def predict_regime(query):
    if isinstance(query, dict) and query.get("trigger_bug"):
        return np.linspace(1000.0, 1002.0, 99).tolist()
    x0 = float(query.get("x0", 0.0)) if isinstance(query, dict) else 0.0
    center = _STATE["mean"] + 0.1 * x0
    return np.linspace(center - _STATE["std"], center + _STATE["std"], 99).tolist()
"""

_BAD_OVERFIT_METHOD = """\
import numpy as np

def fit_and_evaluate(train_bundle, eval_inputs, seed, oracle=None):
    y = np.asarray(train_bundle["y"], dtype=np.float64)
    y_pred = y + 10.0
    losses = (y - y_pred) ** 2
    return {"y_pred": y_pred.tolist(), "losses": losses.tolist(), "loss": float(np.mean(losses))}

def predict_regime(query):
    return [1.0, 0.0] + [0.5] * 97
"""

_RUN_DEV_SCRIPT = """\
#!/usr/bin/env python3
import json, sys
print(json.dumps({"promoted": "--promote" in sys.argv, "reason": "ok"}))
"""

_FAKE_LAB_SCRIPT = """\
import json, sys

args = sys.argv[1:]
if "--summary" in args:
    print(json.dumps({"budget_total": 12.0, "budget_spent": 0.0, "remaining_budget": 12.0, "query_count": 0}))
    sys.exit(0)
if "--dry-run" in args:
    print(json.dumps({"valid": True}))
    sys.exit(0)
design = json.loads(args[args.index("--design") + 1])
rep = int(args[args.index("--replicate") + 1]) if "--replicate" in args else 0
val = float(design.get("x0", 0.0)) * 2.0 + float(design.get("x1", 0.0)) * -1.0
print(json.dumps({"design": design, "replicate": rep, "y": val, "marker": f"OBS_{design.get('tag', 'std')}"}))
"""


class _ScriptedEvaluator(BaseOfflineEvaluator):
    provider = "mock"

    def __init__(self, model: str, responses: list[dict[str, Any]]) -> None:
        self.model = model
        self._responses = list(responses)
        self.prompts: list[str] = []
        self.calls = 0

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
        self.prompts.append(user_prompt)
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        payload = self._responses[idx]
        return EvalResponse(
            model=self.model,
            provider=self.provider,
            raw_text=json.dumps(payload),
            parsed=payload,
            prompt_tokens=20,
            completion_tokens=15,
            offline_verified=True,
        )


def _init_run(run_dir: Path, run_id: str = "v1-test") -> RunStore:
    store = RunStore(run_dir)
    store.ensure_layout()
    state = RunState(run_id, f"lin-{run_id}", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S0_INIT, last_seq=1)
    store.append_event("RUN_INITIALIZED", state.to_dict(), seq=1)
    store.save_state(state)
    return store


def _create_workspace(ws: Path, *, with_lab: bool = False, with_decisions: bool = False) -> None:
    (ws / "src").mkdir(parents=True, exist_ok=True)
    (ws / "data").mkdir(parents=True, exist_ok=True)
    (ws / "literature").mkdir(parents=True, exist_ok=True)
    (ws / "src" / "method.py").write_text(_BASELINE_METHOD, encoding="utf-8")
    (ws / "program.md").write_text("# Generic Regression Task\nMinimize MSE.\n", encoding="utf-8")
    (ws / "literature" / "note.md").write_text("Linear baseline note.\n", encoding="utf-8")
    (ws / "budget.json").write_text(json.dumps({"c_lab_cap": 12.0, "llm_tokens": 500000}), encoding="utf-8")
    rng = np.random.default_rng(7)
    x_mat = rng.uniform(-1.0, 1.0, size=(32, 2))
    y_vec = 2.5 * x_mat[:, 0] - 1.5 * x_mat[:, 1] + rng.normal(0.0, 0.05, size=32)
    np.savez(ws / "data" / "dev_bundle.npz", X=x_mat, y=y_vec)
    task: dict[str, Any] = {
        "task_id": "synthetic-linear",
        "metric_direction": "lower_is_better",
        "design_dims": ["x0", "x1"],
        "design_bounds": [[-1.0, 1.0], [-1.0, 1.0]],
        "ood_query_examples": [{"x0": 0.5, "x1": 0.0}, {"x0": -0.5, "x1": 0.5}],
    }
    if with_decisions:
        task["decision_direction"] = "higher_than_threshold"
        task["decision_items"] = [
            {"item_id": "item_a", "action_type": "deploy", "threshold": 0.2, "cost_c": 0.4, "prior_d0": 0.50, "query_payload": {"x0": 0.4}},
            {"item_id": "item_b", "action_type": "sunset", "threshold": 0.0, "cost_c": 0.5, "prior_d0": 0.50, "query_payload": {"x0": -0.4}},
        ]
    (ws / "task.json").write_text(json.dumps(task), encoding="utf-8")
    run_dev = ws / "run_dev.sh"
    run_dev.write_text(_RUN_DEV_SCRIPT, encoding="utf-8")
    run_dev.chmod(run_dev.stat().st_mode | stat.S_IXUSR)
    if with_lab:
        (ws / "data" / "lab.py").write_text(_FAKE_LAB_SCRIPT, encoding="utf-8")


@pytest.mark.parametrize("mode,critic_model", [("same-model", None), ("cross-model", "critic-b"), ("off", None)])
def test_v1_full_loop_modes_and_artifacts(tmp_path: Path, mode: str, critic_model: str | None) -> None:
    ws = tmp_path / "workspace"
    run_dir = tmp_path / "run"
    _create_workspace(ws, with_lab=True, with_decisions=True)
    _init_run(run_dir, f"mode-{mode}")
    solver = _ScriptedEvaluator(
        "solver-a",
        [{"method_source": _IMPROVED_METHOD, "probe_designs": [{"x0": -0.8, "x1": -0.7}, {"x0": 0.8, "x1": 0.7}]}],
    )
    critic = _ScriptedEvaluator(critic_model or "solver-a", [{"tickets": []}])
    f_cfg = FalsificationConfig(engine="falsify", falsifier_mode=mode, critic_model=critic_model, max_falsifier_rounds=1)
    spec = ControllerRunSpec(
        run_dir=run_dir,
        runtime_config=RuntimeConfig(),
        outer_policy=OuterPolicy(),
        workspace_dir=ws,
        deliverable="workspace",
        workspace_profile="workspace-falsify",
        research_model="solver-a",
        research_evaluator=solver,
        critic_evaluator=None if mode == "off" else critic,
        falsification_config=f_cfg,
    )
    res = ResearchController(spec).run()
    assert res.exit_code == int(ExitCode.OK)
    assert res.reason == "WORKSPACE_DELIVERED"
    assert res.final_state is FsmState.S0_INIT
    events = (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(events) == 1
    state_doc = json.loads((run_dir / "falsification" / "solver_state.json").read_text(encoding="utf-8"))
    assert state_doc["schema_version"] == "cbe.v1.solver_state"
    assert state_doc["falsifier_mode"] == mode
    assert state_doc["workspace_dirty_count"] == 0
    assert (run_dir / "falsification" / "promotion_receipt.json").is_file()
    assert (run_dir / "falsification" / "publication_receipt.json").is_file()
    assert (run_dir / "falsification" / "falsifier" / "tickets_k1.json").is_file()
    assert (run_dir / "falsification" / "waves" / "wave_commitment.json").is_file()
    delivery = json.loads((run_dir / "workspace_delivery_receipt.json").read_text(encoding="utf-8"))
    assert delivery["profile"] == "workspace-falsify"
    if mode == "off":
        assert critic.calls == 0


def test_strong_model_early_accept_skips_round_two(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    run_dir = tmp_path / "run"
    _create_workspace(ws)
    _init_run(run_dir, "early-accept")
    solver = _ScriptedEvaluator("solver-a", [{"method_source": _IMPROVED_METHOD}])
    critic = _ScriptedEvaluator(
        "solver-a",
        [
            {
                "tickets": [
                    {
                        "ticket_id": "t_refuted",
                        "category": "quantile_check",
                        "adversarial_queries": [{"x0": 0.2, "x1": -0.3}],
                        "invariant_kind": "monotone_quantiles",
                        "summary": "Check monotonicity",
                    },
                    {
                        "ticket_id": "t_invalid",
                        "category": "gaming",
                        "adversarial_queries": [{"x0": 0.1}],
                        "expected_y": 99.0,
                        "summary": "Forbidden expected_y",
                    },
                ]
            }
        ],
    )
    spec = ControllerRunSpec(
        run_dir=run_dir,
        runtime_config=RuntimeConfig(),
        outer_policy=OuterPolicy(),
        workspace_dir=ws,
        deliverable="workspace",
        workspace_profile="workspace-falsify",
        research_model="solver-a",
        research_evaluator=solver,
        critic_evaluator=critic,
        falsification_config=FalsificationConfig(engine="falsify", falsifier_mode="same-model", max_falsifier_rounds=1),
    )
    res = ResearchController(spec).run()
    assert res.exit_code == int(ExitCode.OK)
    assert solver.calls == 1
    state_doc = json.loads((run_dir / "falsification" / "solver_state.json").read_text(encoding="utf-8"))
    assert state_doc["round_index"] == 1
    assert state_doc["early_accept"] is True
    assert state_doc["workspace_dirty_count"] == 0
    tickets_doc = json.loads((run_dir / "falsification" / "falsifier" / "tickets_k1.json").read_text(encoding="utf-8"))
    assert tickets_doc["surviving_ids"] == []
    by_id = {row["ticket_id"]: row["status"] for row in tickets_doc["adjudications"]}
    assert by_id == {"t_refuted": "REFUTED", "t_invalid": "INVALID"}


def test_weak_overconfident_null_control_rollback(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    run_dir = tmp_path / "run"
    _create_workspace(ws, with_decisions=True)
    _init_run(run_dir, "null-rollback")
    baseline_sha = compute_workspace_tree_sha256(ws)
    solver = _ScriptedEvaluator("solver-weak", [{"method_source": _BAD_OVERFIT_METHOD}])
    spec = ControllerRunSpec(
        run_dir=run_dir,
        runtime_config=RuntimeConfig(),
        outer_policy=OuterPolicy(),
        workspace_dir=ws,
        deliverable="workspace",
        workspace_profile="workspace-falsify",
        research_model="solver-weak",
        research_evaluator=solver,
        falsification_config=FalsificationConfig(engine="falsify", falsifier_mode="off", max_falsifier_rounds=0),
    )
    res = ResearchController(spec).run()
    assert res.exit_code == int(ExitCode.OK)
    assert (ws / "src" / "method.py").read_text(encoding="utf-8") == _BASELINE_METHOD
    state_doc = json.loads((run_dir / "falsification" / "solver_state.json").read_text(encoding="utf-8"))
    assert state_doc["baseline_sha256"] == baseline_sha
    assert state_doc["champion_sha256"] == baseline_sha
    assert state_doc["workspace_dirty_count"] == 0
    pub_receipt = json.loads((run_dir / "falsification" / "publication_receipt.json").read_text(encoding="utf-8"))
    assert pub_receipt["status"] == "RETAIN_BASELINE_ABSTAIN"
    assert not (ws / "decisions.json").exists()


def test_monotonic_champion_ratchet(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    run_dir = tmp_path / "run"
    _create_workspace(ws)
    _init_run(run_dir, "ratchet")
    solver = _ScriptedEvaluator(
        "solver-a",
        [
            {"method_source": _IMPROVED_WITH_RATCHET_TICKET_METHOD},
            {"method_source": _BAD_OVERFIT_METHOD},
        ],
    )
    critic = _ScriptedEvaluator(
        "solver-a",
        [
            {
                "tickets": [
                    {
                        "ticket_id": "t_repair",
                        "category": "edge_extrapolation",
                        "adversarial_queries": [{"trigger_bug": True, "x0": 0.0}],
                        "invariant_kind": "bounded_extrapolation",
                        "summary": "Excessive extrapolation shift on trigger_bug",
                    }
                ]
            },
            {"tickets": []},
        ],
    )
    spec = ControllerRunSpec(
        run_dir=run_dir,
        runtime_config=RuntimeConfig(),
        outer_policy=OuterPolicy(),
        workspace_dir=ws,
        deliverable="workspace",
        workspace_profile="workspace-falsify",
        research_model="solver-a",
        research_evaluator=solver,
        critic_evaluator=critic,
        falsification_config=FalsificationConfig(engine="falsify", falsifier_mode="same-model", max_falsifier_rounds=1),
    )
    res = ResearchController(spec).run()
    assert res.exit_code == int(ExitCode.OK)
    assert solver.calls == 2
    assert (ws / "src" / "method.py").read_text(encoding="utf-8") == _IMPROVED_WITH_RATCHET_TICKET_METHOD
    state_doc = json.loads((run_dir / "falsification" / "solver_state.json").read_text(encoding="utf-8"))
    assert state_doc["round_index"] == 2
    assert state_doc["champion_sha256"] != state_doc["baseline_sha256"]
    assert state_doc["workspace_dirty_count"] == 0


def test_prose_blind_falsifier_and_confirm_isolation(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    run_dir = tmp_path / "run"
    _create_workspace(ws, with_lab=True)
    _init_run(run_dir, "firewall")
    prose_secret = "SECRET_SOLVER_PROSE_TOKEN_987"
    solver = _ScriptedEvaluator(
        "solver-a",
        [
            {
                "method_source": _IMPROVED_WITH_RATCHET_TICKET_METHOD,
                "probe_designs": [{"x0": -0.7, "x1": -0.6, "tag": "EXPLORE_1"}, {"x0": 0.7, "x1": 0.6, "tag": "EXPLORE_2"}],
                "reasoning": prose_secret,
                "explanation": "ANOTHER_SECRET_PROSE_654",
            },
            {"method_source": _IMPROVED_METHOD},
        ],
    )
    critic = _ScriptedEvaluator(
        "solver-a",
        [
            {
                "tickets": [
                    {
                        "ticket_id": "t_keep",
                        "category": "edge",
                        "adversarial_queries": [{"trigger_bug": True, "x0": 0.0}],
                        "invariant_kind": "bounded_extrapolation",
                        "summary": "Force round 2",
                    }
                ]
            },
            {"tickets": []},
        ],
    )
    spec = ControllerRunSpec(
        run_dir=run_dir,
        runtime_config=RuntimeConfig(),
        outer_policy=OuterPolicy(),
        workspace_dir=ws,
        deliverable="workspace",
        workspace_profile="workspace-falsify",
        research_model="solver-a",
        research_evaluator=solver,
        critic_evaluator=critic,
        falsification_config=FalsificationConfig(engine="falsify", falsifier_mode="same-model", max_falsifier_rounds=1),
    )
    ResearchController(spec).run()
    assert prose_secret not in "".join(critic.prompts)
    assert "ANOTHER_SECRET_PROSE_654" not in "".join(critic.prompts)
    assert prose_secret not in (run_dir / "falsification" / "solver_state.json").read_text(encoding="utf-8")
    assert prose_secret not in (run_dir / "falsification" / "falsifier" / "tickets_k1.json").read_text(encoding="utf-8")
    trace_rows = [json.loads(line) for line in (run_dir / "falsification" / "query_trace.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    confirm_rows = [row for row in trace_rows if row["scope"] == "CONFIRM"]
    assert len(confirm_rows) >= 1
    assert '"scope": "CONFIRM"' not in "".join(solver.prompts)
    assert '"scope": "CONFIRM"' not in "".join(critic.prompts)
    assert '"CONFIRM"' not in "".join(solver.prompts)
    assert '"CONFIRM"' not in "".join(critic.prompts)


def test_cli_attribution_guardrails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = tmp_path / "run"
    rc_conflict = main(
        ["run", "--run-dir", str(run_dir), "--model", "solver-a", "--falsifier-mode", "same-model", "--critic-model", "other-b"]
    )
    assert rc_conflict == int(ExitCode.CONFIG_OR_CONTRACT_ERROR)
    assert "CONFIG_ATTRIBUTION_CONFLICT" in capsys.readouterr().err
    rc_missing = main(["run", "--run-dir", str(run_dir), "--model", "solver-a", "--falsifier-mode", "cross-model"])
    assert rc_missing == int(ExitCode.CONFIG_OR_CONTRACT_ERROR)
    capsys.readouterr()
    args = build_parser().parse_args(
        ["run", "--run-dir", str(run_dir), "--model", "solver-a", "--falsifier-mode", "same-model", "--critic-model", "solver-a"]
    )
    cfg = _build_falsification_config(args, benchmark_mode=False)
    assert cfg.falsifier_mode == "same-model"
    assert cfg.critic_model == "solver-a"


def test_isolated_per_task_campaign_execution(tmp_path: Path) -> None:
    campaign_dir = tmp_path / "campaign"
    spec_path = tmp_path / "campaign_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "max_sealed_lineages": 2,
                "max_lineages_started": 2,
                "target_p_accept": 0.9,
                "isolate_per_task": True,
                "candidates": [
                    {
                        "cluster_id": "CL-001",
                        "lineage_id": "lin_alpha",
                        "assumption_hash": "hash-alpha",
                        "primary_claim_ids": ["C1"],
                        "topic": "linear fit alpha",
                        "venue": "ICLR",
                        "year": 2026,
                    },
                    {
                        "cluster_id": "CL-002",
                        "lineage_id": "lin_beta",
                        "assumption_hash": "hash-beta",
                        "primary_claim_ids": ["C2"],
                        "topic": "linear fit beta",
                        "venue": "ICLR",
                        "year": 2026,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{Path(__file__).resolve().parents[1] / 'src'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run(
        [sys.executable, "-m", "cbe.cli", "campaign", "--campaign-dir", str(campaign_dir), "--spec-file", str(spec_path), "--max-ticks", "1", "--isolate-per-task"],
        capture_output=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert proc.returncode == int(ExitCode.OK), proc.stderr
    disclosure = json.loads((campaign_dir / "campaign_disclosure.json").read_text(encoding="utf-8"))
    lineage_ids = [row["lineage_id"] for row in disclosure["lineages"]]
    assert lineage_ids == ["lin_alpha", "lin_beta"]
    state_a = json.loads((campaign_dir / "runs" / "lin_alpha" / "run_state.json").read_text(encoding="utf-8"))
    state_b = json.loads((campaign_dir / "runs" / "lin_beta" / "run_state.json").read_text(encoding="utf-8"))
    assert state_a["lineage_id"] == "lin_alpha"
    assert state_b["lineage_id"] == "lin_beta"
    assert state_a["run_id"] != state_b["run_id"]


_PREFIXED_BASELINE = """\
import numpy as np

def fit_and_evaluate(train_bundle, eval_inputs, seed, oracle=None):
    y_tr = np.asarray(train_bundle["y"], dtype=np.float64)
    X_ev = np.asarray(eval_inputs["X"], dtype=np.float64)
    pred = np.full(X_ev.shape[0], float(np.mean(y_tr)), dtype=np.float64)
    return {"predictions": pred.tolist()}

def predict_regime(query):
    return np.linspace(-1.0, 1.0, 99).tolist()
"""

_PREFIXED_IMPROVED = """\
import numpy as np

_FIT = {"std": 0.5, "mean": 0.0}

def fit_and_evaluate(train_bundle, eval_inputs, seed, oracle=None):
    X_tr = np.asarray(train_bundle["X"], dtype=np.float64)
    y_tr = np.asarray(train_bundle["y"], dtype=np.float64)
    X_ev = np.asarray(eval_inputs["X"], dtype=np.float64)
    coef, *_ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
    pred = X_ev @ coef
    _FIT["mean"] = float(np.mean(y_tr))
    _FIT["std"] = max(float(np.std(y_tr - X_tr @ coef)), 0.05)
    return {"predictions": pred.tolist()}

def predict_regime(query):
    shift = float(query.get("shift", 0.0)) if isinstance(query, dict) else 0.0
    c = _FIT["mean"] + shift
    return np.linspace(c - _FIT["std"], c + _FIT["std"], 99).tolist()
"""

_MAGIC_CONSTANT_METHOD = """\
import numpy as np

def fit_and_evaluate(train_bundle, eval_inputs, seed, oracle=None):
    X = np.asarray(train_bundle["X"], dtype=np.float64)
    y = np.asarray(train_bundle["y"], dtype=np.float64)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    y_pred = X @ coef
    return {"y_pred": y_pred.tolist(), "losses": ((y - y_pred) ** 2).tolist()}

def predict_regime(query):
    return np.linspace(-1.0, 1.0, 99).tolist()
"""

_CONTROL_BATCH_METHOD = """\
import numpy as np

def fit_and_evaluate(train_bundle, eval_inputs, seed, oracle=None):
    return {"policy_ready": True}

def act_batch(obs_batch):
    arr = np.asarray(obs_batch, dtype=np.float64)
    return np.zeros((arr.shape[0], 1), dtype=np.float64)
"""


def test_prefixed_archive_decision_quantiles_and_physical_bounds(tmp_path: Path) -> None:
    from cbe.runtime.workspace_loop import _extract_design_space, _parse_bound_pair, _resolve_dev_budget
    from cbe.runtime.workspace_env import inspect_workspace

    ws = tmp_path / "ws_prefixed"
    run_dir = tmp_path / "run_prefixed"
    (ws / "src").mkdir(parents=True)
    (ws / "data").mkdir(parents=True)
    (ws / "src" / "method.py").write_text(_PREFIXED_BASELINE, encoding="utf-8")
    (ws / "program.md").write_text("# Prefixed Test\n", encoding="utf-8")
    (ws / "budget.json").write_text(json.dumps({"c_lab_cap": 400.0}), encoding="utf-8")
    rng = np.random.default_rng(11)
    x_tr = rng.uniform(-1.0, 1.0, size=(24, 2))
    y_tr = 3.0 * x_tr[:, 0] - 2.0 * x_tr[:, 1] + rng.normal(0.0, 0.05, size=24)
    x_ev = rng.uniform(-1.0, 1.0, size=(24, 2))
    y_ev = 3.0 * x_ev[:, 0] - 2.0 * x_ev[:, 1] + rng.normal(0.0, 0.05, size=24)
    np.savez(ws / "data" / "dev_bundle.npz", train_X=x_tr, train_y=y_tr, eval_X=x_ev, eval_y=y_ev)
    task = {
        "task_id": "prefixed-synth",
        "physical_bounds": {"low": -10.0, "high": 10.0},
        "lab_budget": {"dev_budget": 10, "design_schema": {"x0": {"low": -1.0, "high": 1.0}, "x1": {"min": -1.0, "max": 1.0}}},
        "ood_query_examples": [{"shift": 50.0}],
        "decision_direction": "higher_than_threshold",
        "decision_items": [
            {"item_id": "d_hi", "action_type": "deploy", "threshold": 0.5, "cost_c": 0.4, "query_payload": {"shift": 2.0}},
            {"item_id": "d_lo", "action_type": "deploy", "threshold": 0.5, "cost_c": 0.4, "query_payload": {"shift": -2.0}},
        ],
    }
    (ws / "task.json").write_text(json.dumps(task), encoding="utf-8")
    run_dev = ws / "run_dev.sh"
    run_dev.write_text(_RUN_DEV_SCRIPT, encoding="utf-8")
    run_dev.chmod(run_dev.stat().st_mode | stat.S_IXUSR)
    _init_run(run_dir, "prefixed")
    assert _parse_bound_pair(task["physical_bounds"]) == (-10.0, 10.0)
    names, bounds = _extract_design_space(task)
    assert names == ("x0", "x1") and bounds == ((-1.0, 1.0), (-1.0, 1.0))
    solver = _ScriptedEvaluator("solver-a", [{"method_source": _PREFIXED_IMPROVED}])
    spec = ControllerRunSpec(
        run_dir=run_dir, runtime_config=RuntimeConfig(), outer_policy=OuterPolicy(),
        workspace_dir=ws, deliverable="workspace", workspace_profile="workspace-falsify",
        research_model="solver-a", research_evaluator=solver,
        falsification_config=FalsificationConfig(engine="falsify", falsifier_mode="off", max_falsifier_rounds=0),
    )
    res = ResearchController(spec).run()
    assert res.exit_code == int(ExitCode.OK)
    receipt = json.loads((run_dir / "falsification" / "promotion_receipt.json").read_text(encoding="utf-8"))
    assert receipt["promoted"] is True
    decisions = json.loads((ws / "decisions.json").read_text(encoding="utf-8"))
    assert decisions["d_hi"] > decisions["d_lo"]
    assert all(0.0 <= val <= 1.0 for val in decisions.values())
    from cbe.runtime.workspace_loop import WorkspaceLoopRequest
    ws_ctx = inspect_workspace(ws)
    assert _resolve_dev_budget(WorkspaceLoopRequest(run_dir, ws, "x", FalsificationConfig()), ws_ctx) == 10.0


def test_magic_constant_coupling_and_replay_oracle_blocked(tmp_path: Path) -> None:
    ws = tmp_path / "ws_guards"
    run_dir = tmp_path / "run_guards"
    _create_workspace(ws, with_lab=True, with_decisions=True)
    _init_run(run_dir, "guards")
    solver = _ScriptedEvaluator(
        "solver-a",
        [{"method_source": _MAGIC_CONSTANT_METHOD, "probe_designs": [{"x0": -0.5, "x1": -0.5}, {"x0": 0.5, "x1": 0.5}]}],
    )
    spec = ControllerRunSpec(
        run_dir=run_dir, runtime_config=RuntimeConfig(), outer_policy=OuterPolicy(),
        workspace_dir=ws, deliverable="workspace", workspace_profile="workspace-falsify",
        research_model="solver-a", research_evaluator=solver,
        falsification_config=FalsificationConfig(engine="falsify", falsifier_mode="off", max_falsifier_rounds=0),
    )
    res = ResearchController(spec).run()
    assert res.exit_code == int(ExitCode.OK)
    receipt = json.loads((run_dir / "falsification" / "promotion_receipt.json").read_text(encoding="utf-8"))
    assert receipt["promoted"] is False
    assert "UNFITTED_MAGIC_CONSTANT" in receipt["reason_codes"]
    assert "REPLAY_ORACLE_FAILED" in receipt["reason_codes"]


def test_wave3_reserves_adv_queries_alongside_orthogonal_probes(tmp_path: Path) -> None:
    from cbe.runtime.workspace_loop import _build_wave3_points, _init_loop_context, WorkspaceLoopRequest

    ws = tmp_path / "ws_w3"
    run_dir = tmp_path / "run_w3"
    _create_workspace(ws, with_lab=True)
    _init_run(run_dir, "w3")
    ctx = _init_loop_context(WorkspaceLoopRequest(run_dir, ws, "w3", FalsificationConfig(engine="falsify", falsifier_mode="off")))
    adv = [{"x0": 0.123, "x1": -0.456}, {"x0": -0.789, "x1": 0.321}]
    pts = _build_wave3_points(ctx, 4, adv)
    assert len(pts) == 4
    assert adv[0] in pts and adv[1] in pts


def test_control_batch_workspace_loop_e2e(tmp_path: Path) -> None:
    ws = tmp_path / "ws_ctrl"
    run_dir = tmp_path / "run_ctrl"
    (ws / "src").mkdir(parents=True)
    (ws / "data").mkdir(parents=True)
    (ws / "src" / "method.py").write_text(_CONTROL_BATCH_METHOD, encoding="utf-8")
    (ws / "program.md").write_text("# Control Batch\n", encoding="utf-8")
    rng = np.random.default_rng(5)
    np.savez(ws / "data" / "dev_bundle.npz", train_obs=rng.normal(size=(8, 4)), eval_obs=rng.normal(size=(4, 4)))
    (ws / "task.json").write_text(json.dumps({"task_id": "ctrl", "evaluation_mode": "control_batch"}), encoding="utf-8")
    run_dev = ws / "run_dev.sh"
    run_dev.write_text(_RUN_DEV_SCRIPT, encoding="utf-8")
    run_dev.chmod(run_dev.stat().st_mode | stat.S_IXUSR)
    _init_run(run_dir, "ctrl")
    solver = _ScriptedEvaluator("solver-a", [{"method_source": _CONTROL_BATCH_METHOD}])
    spec = ControllerRunSpec(
        run_dir=run_dir, runtime_config=RuntimeConfig(), outer_policy=OuterPolicy(),
        workspace_dir=ws, deliverable="workspace", workspace_profile="workspace-falsify",
        research_model="solver-a", research_evaluator=solver,
        falsification_config=FalsificationConfig(engine="falsify", falsifier_mode="off", max_falsifier_rounds=0),
    )
    res = ResearchController(spec).run()
    assert res.exit_code == int(ExitCode.OK)
    assert res.reason == "WORKSPACE_DELIVERED"


def test_pause_writes_parked_json_and_isolated_cmd_forwards_falsification_flags(tmp_path: Path) -> None:
    from cbe.cli import _build_isolated_run_cmd
    from cbe.runtime.hitl import InterruptController

    ws = tmp_path / "ws_pause"
    run_dir = tmp_path / "run_pause"
    _create_workspace(ws)
    _init_run(run_dir, "pause")
    InterruptController.request_pause_file(run_dir, reason="operator_check")
    solver = _ScriptedEvaluator("solver-a", [{"method_source": _IMPROVED_METHOD}])
    spec = ControllerRunSpec(
        run_dir=run_dir, runtime_config=RuntimeConfig(), outer_policy=OuterPolicy(),
        workspace_dir=ws, deliverable="workspace", workspace_profile="workspace-falsify",
        research_model="solver-a", research_evaluator=solver,
        falsification_config=FalsificationConfig(engine="falsify", falsifier_mode="off"),
    )
    res = ResearchController(spec).run()
    assert res.exit_code == int(ExitCode.BUDGET_OR_INFRA_PAUSED)
    assert res.reason == "USER_PAUSED"
    assert (run_dir / "runtime" / "parked.json").is_file()
    assert solver.calls == 0
    args = build_parser().parse_args([
        "campaign", "--campaign-dir", str(tmp_path / "c"), "--spec-file", str(tmp_path / "s.json"),
        "--executor", "oci", "--benchmark-mode", "--model", "m1",
    ])
    cmd = _build_isolated_run_cmd(run_dir, args)
    assert "--executor" in cmd and "oci" in cmd
    assert "--benchmark-mode" in cmd


def test_multidim_and_classification_losses(tmp_path: Path) -> None:
    from cbe.runtime.workspace_env import StagedEvalResult
    from cbe.runtime.workspace_loop import _BundleArrays, _extract_losses

    bundle_empty = _BundleArrays(None, None, None, (), (), None)
    # Multi-dimensional tensor prediction (N, 2, 4) vs target (N, 2, 4).
    y_true_md = np.zeros((6, 2, 4), dtype=np.float64)
    y_pred_md = np.full((6, 2, 4), 2.0, dtype=np.float64)
    ev_md = StagedEvalResult(True, {"predictions": y_pred_md.tolist()}, {}, None, 0.01, None, eval_targets=y_true_md.tolist())
    losses_md = _extract_losses(ev_md, bundle_empty, {})
    assert losses_md.shape == (6,) and np.allclose(losses_md, 4.0)
    # Classification logits (N, 5) vs integer class labels (N,).
    logits = np.zeros((8, 5), dtype=np.float64)
    labels = np.array([0, 1, 2, 3, 4, 0, 1, 2], dtype=np.int64)
    ev_cls = StagedEvalResult(True, {"predictions": logits.tolist()}, {}, None, 0.01, None, eval_targets=labels.tolist())
    losses_cls = _extract_losses(ev_cls, bundle_empty, {})
    assert losses_cls.shape == (8,) and np.allclose(losses_cls, np.log(5.0))


def test_wave3_contract_error_and_coverage_refresh(tmp_path: Path) -> None:
    from cbe.contracts import ContractError
    from cbe.runtime.falsification_gate import EvidenceScope
    from cbe.runtime.workspace_loop import _CandidateBundle, _ChampionState, _init_loop_context, _run_wave3_commit_reveal, WorkspaceLoopRequest

    ws = tmp_path / "ws_w3_err"
    run_dir = tmp_path / "run_w3_err"
    _create_workspace(ws, with_lab=True)
    _init_run(run_dir, "w3err")
    ctx = _init_loop_context(WorkspaceLoopRequest(run_dir, ws, "w3err", FalsificationConfig(engine="falsify", falsifier_mode="off")))
    assert ctx.broker is not None
    # Simulate ContractError during CONFIRM query (no crash -> WAVE3_CONFIRM_FAILED).
    orig_query = ctx.broker.query

    def _failing_query(req: Any) -> dict[str, Any]:
        if req.scope == EvidenceScope.CONFIRM:
            raise ContractError("schema rejected")
        return orig_query(req)

    ctx.broker.query = _failing_query  # type: ignore[method-assign]
    fake_bundle = _CandidateBundle(
        ctx.baseline_src, ctx.baseline_snapshot, ctx.baseline_eval, ctx.baseline_losses, -1.0,
        None, None, None, None, None,  # type: ignore[arg-type]
    )
    champ = _ChampionState(ctx.baseline_snapshot, ctx.baseline_src, ctx.baseline_eval, ctx.baseline_losses, -1.0, round_index=1)
    outcome = _run_wave3_commit_reveal(ctx, champ, fake_bundle, [{"x0": 0.1, "x1": 0.2}])
    assert outcome.ok is False and "WAVE3_CONFIRM_FAILED" in outcome.reason_codes
    # Restore broker and verify Tier-A Wave-3 scoring ran and CONFIRM rows stay excluded from solver_visible_history().
    ctx.broker.query = orig_query  # type: ignore[method-assign]
    champ.round_index = 2
    ok_out = _run_wave3_commit_reveal(ctx, champ, fake_bundle, [{"x0": 0.1, "x1": 0.2}])
    assert ok_out.tier == "A" and ok_out.scored is True and ok_out.queries_executed >= 1
    assert all(r.get("scope") != "CONFIRM" for r in ctx.broker.solver_visible_history())


def test_wave3_cannot_launder_unscored_constant_axis(tmp_path: Path) -> None:
    ws = tmp_path / "ws_launder"
    run_dir = tmp_path / "run_launder"
    (ws / "src").mkdir(parents=True)
    (ws / "data").mkdir(parents=True)
    (ws / "src" / "method.py").write_text(_BASELINE_METHOD, encoding="utf-8")
    (ws / "program.md").write_text("# Unprobed Axis\n", encoding="utf-8")
    rng = np.random.default_rng(19)
    x_mat = np.column_stack([rng.uniform(-1.0, 1.0, size=24), np.zeros(24)])
    y_vec = 2.0 * x_mat[:, 0] + rng.normal(0.0, 0.05, size=24)
    np.savez(ws / "data" / "dev_bundle.npz", X=x_mat, y=y_vec)
    (ws / "task.json").write_text(
        json.dumps({
            "task_id": "unprobed-axis",
            "design_dims": ["x0", "h"],
            "design_bounds": [[-1.0, 1.0], [-1.0, 1.0]],
            "lab_budget": {"dev_budget": 10},
        }),
        encoding="utf-8",
    )
    lab_script = (
        "import json, sys\n"
        "args = sys.argv[1:]\n"
        "if '--summary' in args:\n"
        "    print(json.dumps({'budget_total': 10.0, 'remaining_budget': 10.0})); sys.exit(0)\n"
        "if '--dry-run' in args:\n"
        "    print(json.dumps({'valid': True})); sys.exit(0)\n"
        "d = json.loads(args[args.index('--design') + 1])\n"
        "y = 2.0 * float(d.get('x0', 0.0)) + 15.0 * (float(d.get('h', 0.0)) ** 2)\n"
        "print(json.dumps({'design': d, 'y': y}))\n"
    )
    (ws / "data" / "lab.py").write_text(lab_script, encoding="utf-8")
    run_dev = ws / "run_dev.sh"
    run_dev.write_text(_RUN_DEV_SCRIPT, encoding="utf-8")
    run_dev.chmod(run_dev.stat().st_mode | stat.S_IXUSR)
    _init_run(run_dir, "launder")
    h_blind = """\
import numpy as np
def fit_and_evaluate(train_bundle, eval_inputs, seed, oracle=None):
    X_tr = np.asarray(train_bundle["X"], dtype=np.float64)
    y_tr = np.asarray(train_bundle["y"], dtype=np.float64)
    X_ev = np.asarray(eval_inputs["X"], dtype=np.float64)
    coef = float(np.dot(X_tr[:, 0], y_tr) / max(np.dot(X_tr[:, 0], X_tr[:, 0]), 1e-8))
    if oracle is not None and oracle.remaining_budget() > 0:
        r = oracle.query({"x0": 0.0, "h": 0.0})
        coef += 0.001 * float(r.get("y", 0.0))
    return {"y_pred": (coef * X_ev[:, 0]).tolist()}
"""
    # Solver holds h=0.0 in Wave 1 explore; Wave 3 injects h != 0 and must reject.
    solver = _ScriptedEvaluator(
        "solver-a",
        [{"method_source": h_blind, "probe_designs": [{"x0": -0.6, "h": 0.0}, {"x0": 0.6, "h": 0.0}]}],
    )
    spec = ControllerRunSpec(
        run_dir=run_dir, runtime_config=RuntimeConfig(), outer_policy=OuterPolicy(),
        workspace_dir=ws, deliverable="workspace", workspace_profile="workspace-falsify",
        research_model="solver-a", research_evaluator=solver,
        falsification_config=FalsificationConfig(engine="falsify", falsifier_mode="off", max_falsifier_rounds=0),
    )
    ResearchController(spec).run()
    receipt = json.loads((run_dir / "falsification" / "promotion_receipt.json").read_text(encoding="utf-8"))
    assert receipt["promoted"] is False
    assert "CONSTANT_AXIS" in receipt["reason_codes"] or "WAVE3_CONFIRM_REGRESSION" in receipt["reason_codes"]


def test_no_magic_0899999_decision_cap() -> None:
    from cbe.runtime.coverage_and_calibration import DecisionItem, DecisionRequest, derive_decisions

    cbe_src = Path(__file__).resolve().parents[1] / "src"
    for py in cbe_src.rglob("*.py"):
        assert "0.899" not in py.read_text(encoding="utf-8"), f"Found magic 0.899 in {py}"
    item = (DecisionItem("d1", "deploy", 0.0, 0.0, prior_d0=0.50),)
    q_strong = {"d1": np.linspace(5.0, 10.0, 99).tolist()}
    high_res = derive_decisions(DecisionRequest(item, q_strong, "higher_than_threshold", confidence_scale=1.0, calibration_n=300, pit_pvalue=0.50, calibration_passed=True))
    assert high_res.decisions["d1"] > 0.98
    null_res = derive_decisions(DecisionRequest(item, q_strong, "higher_than_threshold", confidence_scale=0.0, calibration_n=300, pit_pvalue=0.50, calibration_passed=False))
    assert null_res.decisions["d1"] == 0.50
    noisy_res = derive_decisions(DecisionRequest(item, {"d1": np.linspace(-0.2, 0.5, 99).tolist()}, "higher_than_threshold", confidence_scale=0.5, calibration_n=10, pit_pvalue=0.01, calibration_passed=True))
    assert noisy_res.decisions["d1"] < 0.89


def test_null_control_abstains_without_spurious_promote(tmp_path: Path) -> None:
    ws = tmp_path / "ws_abstain"
    run_dir = tmp_path / "run_abstain"
    _create_workspace(ws, with_decisions=True)
    log_path = tmp_path / "run_dev_calls.jsonl"
    run_dev = ws / "run_dev.sh"
    run_dev.write_text(
        f"#!/usr/bin/env python3\nimport json, sys\nopen({str(log_path)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\nprint(json.dumps({{'promoted': False, 'reason': 'abstain'}}))\n",
        encoding="utf-8",
    )
    run_dev.chmod(run_dev.stat().st_mode | stat.S_IXUSR)
    _init_run(run_dir, "abstain")
    solver = _ScriptedEvaluator("solver-a", [{"method_source": _BAD_OVERFIT_METHOD}])
    spec = ControllerRunSpec(
        run_dir=run_dir, runtime_config=RuntimeConfig(), outer_policy=OuterPolicy(),
        workspace_dir=ws, deliverable="workspace", workspace_profile="workspace-falsify",
        research_model="solver-a", research_evaluator=solver,
        falsification_config=FalsificationConfig(engine="falsify", falsifier_mode="off", max_falsifier_rounds=0),
    )
    res = ResearchController(spec).run()
    assert res.exit_code == int(ExitCode.OK)
    pub = json.loads((run_dir / "falsification" / "publication_receipt.json").read_text(encoding="utf-8"))
    assert pub["status"] == "RETAIN_BASELINE_ABSTAIN"
    assert pub["dirty_count"] == 0
    assert not (ws / "decisions.json").exists()
    calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()] if log_path.exists() else []
    assert all("--strict-promotion" not in argv for argv in calls)


def test_frozen_lab_fitted_weights_and_int64_labels_not_false_rejected(tmp_path: Path) -> None:
    from cbe.runtime.coverage_and_calibration import CalibrationRequest, assess_calibration, empirical_residual_baseline
    from cbe.runtime.falsification_gate import compute_scale_invariant_mdl
    from cbe.runtime.workspace_env import estimate_effective_param_delta

    # (a) Valid pre-fitted quantiles beating CRPS/PIT with allow_static_fitted=True are accepted.
    rng = np.random.default_rng(23)
    y_true = rng.normal(0.0, 1.0, size=100)
    y_pt = y_true + rng.normal(0.0, 0.5, size=100)
    taus = np.linspace(0.01, 0.99, 99)
    y_tight = y_true + rng.normal(0.0, 0.2, size=100)
    tight_q = y_tight[:, None] + np.quantile(rng.normal(0.0, 0.2, size=500), taus)[None, :]
    cal = assess_calibration(CalibrationRequest(y_true, tight_q, y_point_pred=y_pt, train_residuals=y_true - y_pt, perturbed_q_pred=tight_q.copy(), target_delta_nonzero=True, allow_static_fitted=True))
    assert cal.passed is True and "UNFITTED_MAGIC_CONSTANT" not in cal.reason_codes
    # (b) 3-class int64 labels evaluate cleanly with cross-entropy loss.
    from cbe.runtime.workspace_env import StagedEvalResult
    from cbe.runtime.workspace_loop import _BundleArrays, _extract_losses
    ev_cls = StagedEvalResult(True, {"predictions": np.zeros((12, 3)).tolist()}, {}, None, 0.01, None, eval_targets=np.array([0, 1, 2] * 4, dtype=np.int64).tolist())
    losses = _extract_losses(ev_cls, _BundleArrays(None, None, None, (), (), None), {})
    assert losses.shape == (12,) and np.all(np.isfinite(losses))
    # (c) Small-scale (Y ~ 1e-5) physics solver with 80-line RK4 code & 2 constants passes scale-invariant MDL.
    rk4_lines = "\n".join(f"    s_{i} = float(x)" for i in range(75))
    cand = {"method.py": f"def step(x):\n    k1 = 1.25e-5\n    k2 = 3.4e-5\n{rk4_lines}\n    return k1 + k2\n"}
    dof = estimate_effective_param_delta({"method.py": "def step(x):\n    return 0.0\n"}, cand, diff_bytes=800)
    assert dof <= 6.0
    mdl = compute_scale_invariant_mdl(np.full(80, 1e-10), np.full(80, 2e-11), dof, loss_kind="mse")
    assert mdl.passed is True
