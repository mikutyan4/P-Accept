"""Codex CLI adapter disables tools and isolates user config for every model."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from p_accept.evaluators import cli_adapters, create_evaluator
from p_accept.evaluators.cli_adapters import CodexCLIOfflineEvaluator


@pytest.mark.parametrize("model", ["gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.3-astra"])
def test_codex_adapter_disables_tools_and_ignores_user_config_for_every_model(monkeypatch, model):
    monkeypatch.delenv("P_ACCEPT_CODEX_REASONING_EFFORT", raising=False)
    seen = []

    def fake_run(cmd, **kw):
        seen.append(list(cmd))
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    CodexCLIOfflineEvaluator(model=model).complete_json("s", "u")

    cmd = seen[0]
    disabled = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--disable"]
    assert disabled == ["apps", "plugins", "shell_tool", "unified_exec", "multi_agent"]
    assert "--ignore-user-config" in cmd
    cfg_vals = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "-c"]
    assert 'web_search="disabled"' in cfg_vals
    assert 'model_reasoning_effort="medium"' in cfg_vals
    assert cmd[-1] == "-"


def test_codex_adapter_reasoning_effort_overrides(monkeypatch):
    seen = []

    def fake_run(cmd, **kw):
        seen.append(list(cmd))
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)

    # 1. Environment variable override
    monkeypatch.setenv("P_ACCEPT_CODEX_REASONING_EFFORT", "low")
    CodexCLIOfflineEvaluator(model="gpt-6.2-sol").complete_json("s", "u")
    assert 'model_reasoning_effort="low"' in seen[-1]

    # 2. Explicit argument via create_evaluator beats environment variable
    ev = create_evaluator("codex:gpt-6.2-sol", reasoning_effort="high")
    assert isinstance(ev, CodexCLIOfflineEvaluator)
    ev.complete_json("s", "u")
    assert "--ignore-user-config" in seen[-1]
    assert 'model_reasoning_effort="high"' in seen[-1]
