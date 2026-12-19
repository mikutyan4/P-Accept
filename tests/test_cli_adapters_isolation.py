"""CLI adapters isolate user-level instructions, settings, skills, and memory."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

from p_accept.evaluators import cli_adapters
from p_accept.evaluators.cli_adapters import ClaudeCLIOfflineEvaluator, CodexCLIOfflineEvaluator


def test_codex_adapter_isolates_codex_home_copying_only_auth_json(monkeypatch, tmp_path):
    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    (user_home / "auth.json").write_text('{"token": "demo-secret"}', encoding="utf-8")
    (user_home / "AGENTS.md").write_text("Personal instructions that must not leak.", encoding="utf-8")
    (user_home / "AGENTS.override.md").write_text("Override instructions that must not leak.", encoding="utf-8")
    (user_home / "config.toml").write_text('model = "other"\n', encoding="utf-8")
    (user_home / "hooks.json").write_text('{"hooks": []}', encoding="utf-8")
    (user_home / "memories").mkdir()
    (user_home / "memories" / "note.md").write_text("Private memory.", encoding="utf-8")
    (user_home / "skills").mkdir()
    (user_home / "skills" / "custom.md").write_text("Private skill.", encoding="utf-8")

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    observed: dict[str, object] = {}

    def fake_run(cmd, **kw):
        isolated = Path(kw["env"]["CODEX_HOME"])
        cwd = Path(kw["cwd"])
        observed["isolated"] = isolated
        observed["cwd"] = cwd
        observed["cwd_entries"] = list(cwd.iterdir())
        observed["entries"] = sorted(p.name for p in isolated.iterdir())
        observed["auth_content"] = (isolated / "auth.json").read_text(encoding="utf-8")
        observed["auth_mode"] = stat.S_IMODE((isolated / "auth.json").stat().st_mode)
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    resp = CodexCLIOfflineEvaluator(model="gpt-6.2-sol").complete_json("s", "u")

    assert resp.parsed == {"ok": 1}
    isolated = observed["isolated"]
    cwd = observed["cwd"]
    assert isinstance(isolated, Path)
    assert isinstance(cwd, Path)
    assert isolated != user_home
    assert isolated != cwd and cwd not in isolated.parents and isolated not in cwd.parents
    assert observed["cwd_entries"] == []
    assert observed["entries"] == ["auth.json"]
    assert observed["auth_content"] == '{"token": "demo-secret"}'
    if os.name != "nt":
        assert observed["auth_mode"] == 0o600
    assert not isolated.exists(), "temporary CODEX_HOME and copied auth.json must be cleaned up"


def test_codex_adapter_isolates_default_home_when_codex_home_unset(monkeypatch, tmp_path):
    default_codex = tmp_path / ".codex"
    default_codex.mkdir()
    (default_codex / "auth.json").write_text('{"token": "default-home"}', encoding="utf-8")
    (default_codex / "AGENTS.md").write_text("Personal global instructions.", encoding="utf-8")

    monkeypatch.delenv("CODEX_HOME", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.setattr(cli_adapters.Path, "home", classmethod(lambda cls: tmp_path))

    observed: dict[str, object] = {}

    def fake_run(cmd, **kw):
        isolated = Path(kw["env"]["CODEX_HOME"])
        observed["isolated"] = isolated
        observed["entries"] = sorted(p.name for p in isolated.iterdir())
        observed["auth_content"] = (isolated / "auth.json").read_text(encoding="utf-8")
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    resp = CodexCLIOfflineEvaluator(model="gpt-6.2-sol").complete_json("s", "u")

    assert resp.parsed == {"ok": 1}
    assert observed["isolated"] != default_codex
    assert observed["entries"] == ["auth.json"]
    assert observed["auth_content"] == '{"token": "default-home"}'


def test_codex_adapter_uses_empty_codex_home_with_api_key(monkeypatch, tmp_path):
    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    (user_home / "AGENTS.md").write_text("Personal instructions that must not leak.", encoding="utf-8")

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-offline")
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    observed: dict[str, object] = {}

    def fake_run(cmd, **kw):
        isolated = Path(kw["env"]["CODEX_HOME"])
        observed["isolated"] = isolated
        observed["entries"] = list(isolated.iterdir())
        observed["api_key"] = kw["env"].get("OPENAI_API_KEY")
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    resp = CodexCLIOfflineEvaluator(model="gpt-6.2-sol").complete_json("s", "u")

    assert resp.parsed == {"ok": 1}
    isolated = observed["isolated"]
    assert isinstance(isolated, Path)
    assert isolated != user_home
    assert observed["entries"] == []
    assert observed["api_key"] == "sk-test-offline"
    assert not isolated.exists()


def test_codex_adapter_uses_empty_codex_home_when_source_missing(monkeypatch, tmp_path):
    missing_home = tmp_path / "does_not_exist"
    monkeypatch.setenv("CODEX_HOME", str(missing_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    observed: dict[str, object] = {}

    def fake_run(cmd, **kw):
        isolated = Path(kw["env"]["CODEX_HOME"])
        observed["isolated"] = isolated
        observed["is_dir"] = isolated.is_dir()
        observed["entries"] = list(isolated.iterdir())
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    resp = CodexCLIOfflineEvaluator(model="gpt-6.2-sol").complete_json("s", "u")

    assert resp.parsed == {"ok": 1}
    assert observed["isolated"] != missing_home
    assert observed["is_dir"] is True
    assert observed["entries"] == []


def test_codex_adapter_preserves_codex_home_for_keyring_only_auth(monkeypatch, tmp_path):
    keyring_home = tmp_path / "keyring_codex"
    keyring_home.mkdir()
    (keyring_home / "config.toml").write_text('cli_auth_credentials_store = "keyring"\n', encoding="utf-8")

    monkeypatch.setenv("CODEX_HOME", str(keyring_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    seen_home: list[Path] = []

    def fake_run(cmd, **kw):
        seen_home.append(Path(kw["env"]["CODEX_HOME"]))
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    resp = CodexCLIOfflineEvaluator(model="gpt-6.2-sol").complete_json("s", "u")

    assert resp.parsed == {"ok": 1}
    assert seen_home == [keyring_home]


def test_claude_adapter_blocks_user_settings_slash_commands_and_auto_memory(monkeypatch):
    observed: dict[str, object] = {}

    def fake_run(cmd, **kw):
        observed["cmd"] = list(cmd)
        observed["env"] = dict(kw["env"])
        cwd = Path(kw["cwd"])
        observed["cwd"] = cwd
        observed["cwd_entries"] = list(cwd.iterdir())
        return SimpleNamespace(returncode=0, stdout=json.dumps({"result": '{"ok": 1}'}), stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    resp = ClaudeCLIOfflineEvaluator(model="opus").complete_json("sys", "usr")

    assert resp.parsed == {"ok": 1}
    cmd = observed["cmd"]
    assert isinstance(cmd, list)
    assert "--setting-sources" in cmd
    assert cmd[cmd.index("--setting-sources") + 1] == "local"
    assert "--disable-slash-commands" in cmd
    assert "--strict-mcp-config" in cmd
    assert "--no-session-persistence" in cmd
    assert cmd[cmd.index("--tools") + 1] == ""
    assert observed["env"]["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"
    assert observed["cwd_entries"] == []
    assert not Path(observed["cwd"]).exists()
