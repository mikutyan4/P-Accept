"""P_ACCEPT_CODEX_TIMEOUT overrides the codex exec timeout without touching upstream defaults."""

import importlib

import pytest

from p_accept.evaluators import cli_adapters
from p_accept.evaluators.cli_adapters import CodexCLIOfflineEvaluator


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("P_ACCEPT_CODEX_TIMEOUT", raising=False)


def test_default_timeout_unchanged():
    assert CodexCLIOfflineEvaluator(model="m").timeout == 240.0


def test_env_var_overrides_timeout(monkeypatch):
    monkeypatch.setenv("P_ACCEPT_CODEX_TIMEOUT", "900")
    assert CodexCLIOfflineEvaluator(model="m").timeout == 900.0


def test_explicit_timeout_wins_over_env(monkeypatch):
    monkeypatch.setenv("P_ACCEPT_CODEX_TIMEOUT", "900")
    assert CodexCLIOfflineEvaluator(model="m", timeout=10).timeout == 10.0


def test_invalid_env_var_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("P_ACCEPT_CODEX_TIMEOUT", "not-a-number")
    with pytest.raises(ValueError):
        CodexCLIOfflineEvaluator(model="m")


def test_module_reloads_with_env(monkeypatch):
    monkeypatch.setenv("P_ACCEPT_CODEX_TIMEOUT", "600")
    importlib.reload(cli_adapters)
    try:
        assert cli_adapters.CodexCLIOfflineEvaluator(model="m").timeout == 600.0
    finally:
        importlib.reload(cli_adapters)
