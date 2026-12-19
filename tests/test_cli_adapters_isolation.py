"""CLI adapters isolate user-level instructions, settings, skills, and memory."""

from __future__ import annotations

import base64
import errno
import json
import os
import stat
import subprocess
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from p_accept.evaluators import cli_adapters
from p_accept.evaluators.cli_adapters import ClaudeCLIOfflineEvaluator, CodexCLIOfflineEvaluator


def _make_jwt(payload: dict[str, object]) -> str:
    hdr = base64.urlsafe_b64encode(b'{"alg":"none"}').decode("ascii").rstrip("=")
    body = base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).decode("ascii").rstrip("=")
    return f"{hdr}.{body}.sig"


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


def test_codex_adapter_persists_oauth_refresh_across_calls(monkeypatch, tmp_path):
    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    auth_path.write_text(
        json.dumps({"tokens": {"refresh_token": "rt_v1"}, "last_refresh": "2026-12-19T10:00:00Z"}),
        encoding="utf-8",
    )

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    consumed: set[str] = set()
    seen_tokens: list[str] = []

    def fake_run(cmd, **kw):
        isolated_home = Path(kw["env"]["CODEX_HOME"])
        isolated_auth = isolated_home / "auth.json"
        data = json.loads(isolated_auth.read_text(encoding="utf-8"))
        token = data["tokens"]["refresh_token"]
        seen_tokens.append(token)
        assert token not in consumed, "refresh token was already used"
        if token == "rt_v1":
            consumed.add("rt_v1")
            isolated_auth.write_text(
                json.dumps({"tokens": {"refresh_token": "rt_v2"}, "last_refresh": "2026-12-19T12:00:00.123456Z"}),
                encoding="utf-8",
            )
            # Stray files created by Codex inside the isolated home must not leak back.
            (isolated_home / "history.jsonl").write_text('{"prompt": "ephemeral"}\n', encoding="utf-8")
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    ev = CodexCLIOfflineEvaluator(model="gpt-6.2-sol")
    assert ev.complete_json("s", "u1").parsed == {"ok": 1}
    assert ev.complete_json("s", "u2").parsed == {"ok": 1}

    assert seen_tokens == ["rt_v1", "rt_v2"]
    persisted = json.loads(auth_path.read_text(encoding="utf-8"))
    assert persisted["tokens"]["refresh_token"] == "rt_v2"
    if os.name != "nt":
        assert stat.S_IMODE(auth_path.stat().st_mode) == 0o600
    assert not (user_home / "history.jsonl").exists()


def test_codex_adapter_persists_oauth_refresh_even_when_attempt_fails(monkeypatch, tmp_path):
    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    auth_path.write_text(
        json.dumps({"tokens": {"refresh_token": "rt_old"}, "last_refresh": "2026-12-19T10:00:00Z"}),
        encoding="utf-8",
    )

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.setattr(cli_adapters.time, "sleep", lambda _: None)

    seen_tokens: list[str] = []

    def fake_run(cmd, **kw):
        isolated_auth = Path(kw["env"]["CODEX_HOME"]) / "auth.json"
        token = json.loads(isolated_auth.read_text(encoding="utf-8"))["tokens"]["refresh_token"]
        seen_tokens.append(token)
        if len(seen_tokens) == 1:
            # Codex refreshes credentials early, then the request times out.
            isolated_auth.write_text(
                json.dumps({"tokens": {"refresh_token": "rt_new"}, "last_refresh": "2026-12-19T12:00:00Z"}),
                encoding="utf-8",
            )
            raise cli_adapters.subprocess.TimeoutExpired(cmd, kw["timeout"])
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    resp = CodexCLIOfflineEvaluator(model="gpt-6.2-sol").complete_json("s", "u", retries=2)

    assert resp.parsed == {"ok": 1}
    assert seen_tokens == ["rt_old", "rt_new"]
    assert json.loads(auth_path.read_text(encoding="utf-8"))["tokens"]["refresh_token"] == "rt_new"


def test_codex_adapter_ignores_corrupted_isolated_auth_json(monkeypatch, tmp_path):
    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    original = json.dumps({"tokens": {"refresh_token": "rt_good"}})
    auth_path.write_text(original, encoding="utf-8")

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    def fake_run(cmd, **kw):
        (Path(kw["env"]["CODEX_HOME"]) / "auth.json").write_text("{truncated", encoding="utf-8")
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    assert CodexCLIOfflineEvaluator(model="gpt-6.2-sol").complete_json("s", "u").parsed == {"ok": 1}
    assert auth_path.read_text(encoding="utf-8") == original


def test_codex_adapter_does_not_clobber_newer_concurrent_auth_refresh(monkeypatch, tmp_path):
    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    auth_path.write_text(
        json.dumps({"tokens": {"refresh_token": "rt_v1"}, "last_refresh": "2026-12-19T10:00:00Z"}),
        encoding="utf-8",
    )

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    def fake_run_older(cmd, **kw):
        # Concurrent process finishes with a newer refresh before this worker exits.
        auth_path.write_text(
            json.dumps({"tokens": {"refresh_token": "rt_v3"}, "last_refresh": "2026-12-19T12:05:00.999999999Z"}),
            encoding="utf-8",
        )
        (Path(kw["env"]["CODEX_HOME"]) / "auth.json").write_text(
            json.dumps({"tokens": {"refresh_token": "rt_v2"}, "last_refresh": "2026-12-19T12:00:00Z"}),
            encoding="utf-8",
        )
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run_older)
    assert CodexCLIOfflineEvaluator(model="gpt-6.2-sol").complete_json("s", "u").parsed == {"ok": 1}
    assert json.loads(auth_path.read_text(encoding="utf-8"))["tokens"]["refresh_token"] == "rt_v3"

    # Conversely, a strictly newer refresh from this worker does advance auth.json.
    def fake_run_newer(cmd, **kw):
        auth_path.write_text(
            json.dumps({"tokens": {"refresh_token": "rt_v4"}, "last_refresh": "2026-12-19T12:06:00Z"}),
            encoding="utf-8",
        )
        (Path(kw["env"]["CODEX_HOME"]) / "auth.json").write_text(
            json.dumps({"tokens": {"refresh_token": "rt_v5"}, "last_refresh": "2026-12-19T12:10:00Z"}),
            encoding="utf-8",
        )
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run_newer)
    assert CodexCLIOfflineEvaluator(model="gpt-6.2-sol").complete_json("s", "u").parsed == {"ok": 1}
    assert json.loads(auth_path.read_text(encoding="utf-8"))["tokens"]["refresh_token"] == "rt_v5"


def test_codex_adapter_preserves_symlink_when_persisting_auth_refresh(monkeypatch, tmp_path):
    real_dir = tmp_path / "vault"
    real_dir.mkdir()
    real_auth = real_dir / "real_auth.json"
    real_auth.write_text(
        json.dumps({"tokens": {"refresh_token": "rt_sym_1"}, "last_refresh": "2026-12-19T10:00:00Z"}),
        encoding="utf-8",
    )
    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    link_auth = user_home / "auth.json"
    try:
        link_auth.symlink_to(real_auth)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    def fake_run(cmd, **kw):
        (Path(kw["env"]["CODEX_HOME"]) / "auth.json").write_text(
            json.dumps({"tokens": {"refresh_token": "rt_sym_2"}, "last_refresh": "2026-12-19T12:00:00Z"}),
            encoding="utf-8",
        )
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    assert CodexCLIOfflineEvaluator(model="gpt-6.2-sol").complete_json("s", "u").parsed == {"ok": 1}
    assert link_auth.is_symlink()
    assert json.loads(real_auth.read_text(encoding="utf-8"))["tokens"]["refresh_token"] == "rt_sym_2"


def test_codex_adapter_shares_mid_call_oauth_refresh_with_concurrent_workers(monkeypatch, tmp_path):
    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    auth_path.write_text(
        json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {"account_id": "acct_1", "refresh_token": "rt_v1"},
                "last_refresh": "2026-12-19T10:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.setattr(cli_adapters.time, "sleep", lambda _: None)

    a_refreshed = threading.Event()
    b_done = threading.Event()
    lock = threading.Lock()
    consumed: set[str] = set()
    tokens_by_prompt: dict[str, list[str]] = {"task_a": [], "task_b": []}

    def fake_run(cmd, **kw):
        prompt = kw["input"]
        label = "task_a" if "task_a" in prompt else "task_b"
        isolated_auth = Path(kw["env"]["CODEX_HOME"]) / "auth.json"
        token = json.loads(isolated_auth.read_text(encoding="utf-8"))["tokens"]["refresh_token"]
        with lock:
            tokens_by_prompt[label].append(token)
            if token in consumed:
                return SimpleNamespace(returncode=1, stdout="", stderr="refresh token was already used")
            if label == "task_a" and token == "rt_v1":
                consumed.add("rt_v1")
                isolated_auth.write_text(
                    json.dumps(
                        {
                            "auth_mode": "chatgpt",
                            "tokens": {"account_id": "acct_1", "refresh_token": "rt_v2"},
                            "last_refresh": "2026-12-19T12:00:00Z",
                        }
                    ),
                    encoding="utf-8",
                )
        if label == "task_a":
            a_refreshed.set()
            # Keep worker A busy generating its answer until worker B has finished.
            assert b_done.wait(timeout=10.0), "worker B did not complete while worker A was still running"
        Path(cmd[cmd.index("-o") + 1]).write_text(json.dumps({"task": label}), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    ev = CodexCLIOfflineEvaluator(model="gpt-6.2-sol")

    def run_a():
        return ev.complete_json("s", "task_a", retries=1)

    def run_b():
        assert a_refreshed.wait(timeout=10.0)
        resp = ev.complete_json("s", "task_b", retries=1)
        b_done.set()
        return resp

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(run_a)
        fut_b = pool.submit(run_b)
        assert fut_b.result(timeout=10.0).parsed == {"task": "task_b"}
        assert fut_a.result(timeout=10.0).parsed == {"task": "task_a"}

    assert tokens_by_prompt["task_a"] == ["rt_v1"]
    assert tokens_by_prompt["task_b"] == ["rt_v2"]
    assert json.loads(auth_path.read_text(encoding="utf-8"))["tokens"]["refresh_token"] == "rt_v2"


def test_codex_adapter_simultaneous_workers_recover_while_refresher_stays_busy(monkeypatch, tmp_path):
    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    auth_path.write_text(
        json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {"account_id": "acct_1", "refresh_token": "rt_v1"},
                "last_refresh": "2026-12-19T10:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.setattr(cli_adapters.time, "sleep", lambda _: None)

    both_started = threading.Barrier(2)
    b_failed_once = threading.Event()
    b_done = threading.Event()
    b_tokens: list[str] = []

    def fake_run(cmd, **kw):
        label = "task_a" if "task_a" in kw["input"] else "task_b"
        isolated_auth = Path(kw["env"]["CODEX_HOME"]) / "auth.json"
        token = json.loads(isolated_auth.read_text(encoding="utf-8"))["tokens"]["refresh_token"]
        if label == "task_a":
            both_started.wait(timeout=10.0)
            # Wait until worker B has hit the consumed-token error before A finishes writing rt_v2.
            assert b_failed_once.wait(timeout=10.0)
            isolated_auth.write_text(
                json.dumps(
                    {
                        "auth_mode": "chatgpt",
                        "tokens": {"account_id": "acct_1", "refresh_token": "rt_v2"},
                        "last_refresh": "2026-12-19T12:00:00Z",
                    }
                ),
                encoding="utf-8",
            )
            # Worker A stays busy generating until worker B succeeds on retry.
            assert b_done.wait(timeout=10.0), "worker B exhausted retries before seeing A's live refresh"
            Path(cmd[cmd.index("-o") + 1]).write_text('{"task": "task_a"}', encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        b_tokens.append(token)
        if token == "rt_v1":
            both_started.wait(timeout=10.0)
            b_failed_once.set()
            return SimpleNamespace(returncode=1, stdout="", stderr="refresh token was already used")
        Path(cmd[cmd.index("-o") + 1]).write_text('{"task": "task_b"}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    ev = CodexCLIOfflineEvaluator(model="gpt-6.2-sol")

    def run_b():
        resp = ev.complete_json("s", "task_b", retries=3)
        b_done.set()
        return resp

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(ev.complete_json, "s", "task_a", retries=1)
        fut_b = pool.submit(run_b)
        assert fut_b.result(timeout=10.0).parsed == {"task": "task_b"}
        assert fut_a.result(timeout=10.0).parsed == {"task": "task_a"}

    assert b_tokens == ["rt_v1", "rt_v2"]


def test_codex_adapter_proactively_waits_for_expired_jwt_refresh_even_without_retries(monkeypatch, tmp_path):
    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    expired_jwt = _make_jwt({"sub": "u1", "exp": 1000})
    fresh_jwt = _make_jwt({"sub": "u1", "exp": int(time.time()) + 3600})
    auth_path.write_text(
        json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {"account_id": "acct_1", "access_token": expired_jwt, "refresh_token": "rt_exp"},
                "last_refresh": "2026-12-19T10:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    a_entered = threading.Event()
    b_done = threading.Event()
    seen: dict[str, str] = {}

    def fake_run(cmd, **kw):
        label = "task_a" if "task_a" in kw["input"] else "task_b"
        isolated_auth = Path(kw["env"]["CODEX_HOME"]) / "auth.json"
        token = json.loads(isolated_auth.read_text(encoding="utf-8"))["tokens"]["refresh_token"]
        seen[label] = token
        if label == "task_a":
            a_entered.set()
            time.sleep(0.08)
            isolated_auth.write_text(
                json.dumps(
                    {
                        "auth_mode": "chatgpt",
                        "tokens": {"account_id": "acct_1", "access_token": fresh_jwt, "refresh_token": "rt_fresh"},
                        "last_refresh": "2026-12-19T12:00:00Z",
                    }
                ),
                encoding="utf-8",
            )
            assert b_done.wait(timeout=10.0)
        Path(cmd[cmd.index("-o") + 1]).write_text(json.dumps({"task": label}), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    ev = CodexCLIOfflineEvaluator(model="gpt-6.2-sol")

    def run_b():
        assert a_entered.wait(timeout=10.0)
        resp = ev.complete_json("s", "task_b", retries=1)
        b_done.set()
        return resp

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(ev.complete_json, "s", "task_a", retries=1)
        fut_b = pool.submit(run_b)
        assert fut_b.result(timeout=10.0).parsed == {"task": "task_b"}
        assert fut_a.result(timeout=10.0).parsed == {"task": "task_a"}

    assert seen == {"task_a": "rt_exp", "task_b": "rt_fresh"}


def test_codex_adapter_syncs_refresh_to_disk_before_call_exits(monkeypatch, tmp_path):
    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    auth_path.write_text(
        json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {"account_id": "acct_1", "refresh_token": "rt_v1"},
                "last_refresh": "2026-12-19T10:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    rotated = threading.Event()
    observed_on_disk = threading.Event()

    def fake_run(cmd, **kw):
        (Path(kw["env"]["CODEX_HOME"]) / "auth.json").write_text(
            json.dumps(
                {
                    "auth_mode": "chatgpt",
                    "tokens": {"account_id": "acct_1", "refresh_token": "rt_live"},
                    "last_refresh": "2026-12-19T12:00:00Z",
                }
            ),
            encoding="utf-8",
        )
        rotated.set()
        assert observed_on_disk.wait(timeout=5.0), "background watcher did not flush auth.json while call ran"
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    ev = CodexCLIOfflineEvaluator(model="gpt-6.2-sol")

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(ev.complete_json, "s", "u", retries=1)
        assert rotated.wait(timeout=5.0)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if json.loads(auth_path.read_text(encoding="utf-8"))["tokens"]["refresh_token"] == "rt_live":
                observed_on_disk.set()
                break
            time.sleep(0.02)
        assert observed_on_disk.is_set()
        assert fut.result(timeout=5.0).parsed == {"ok": 1}


def test_codex_adapter_does_not_overwrite_replacement_api_key_login(monkeypatch, tmp_path):
    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    auth_path.write_text(
        json.dumps(
            {
                "auth_mode": "chatgpt",
                "OPENAI_API_KEY": None,
                "tokens": {"account_id": "acct_1", "refresh_token": "rt_v1"},
                "last_refresh": "2026-12-19T10:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    replacement = json.dumps({"auth_mode": "apikey", "OPENAI_API_KEY": "sk-replacement"})

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    def fake_run(cmd, **kw):
        auth_path.write_text(replacement, encoding="utf-8")
        (Path(kw["env"]["CODEX_HOME"]) / "auth.json").write_text(
            json.dumps(
                {
                    "auth_mode": "chatgpt",
                    "OPENAI_API_KEY": None,
                    "tokens": {"account_id": "acct_1", "refresh_token": "rt_v2"},
                    "last_refresh": "2026-12-19T12:00:00Z",
                }
            ),
            encoding="utf-8",
        )
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    assert CodexCLIOfflineEvaluator(model="gpt-6.2-sol").complete_json("s", "u").parsed == {"ok": 1}
    assert auth_path.read_text(encoding="utf-8") == replacement


def test_codex_adapter_does_not_recreate_deleted_auth_after_logout(monkeypatch, tmp_path):
    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    auth_path.write_text(
        json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {"account_id": "acct_1", "refresh_token": "rt_v1"},
                "last_refresh": "2026-12-19T10:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    def fake_run(cmd, **kw):
        auth_path.unlink()
        (Path(kw["env"]["CODEX_HOME"]) / "auth.json").write_text(
            json.dumps(
                {
                    "auth_mode": "chatgpt",
                    "tokens": {"account_id": "acct_1", "refresh_token": "rt_v2"},
                    "last_refresh": "2026-12-19T12:00:00Z",
                }
            ),
            encoding="utf-8",
        )
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    assert CodexCLIOfflineEvaluator(model="gpt-6.2-sol").complete_json("s", "u").parsed == {"ok": 1}
    assert not auth_path.exists()


def test_codex_adapter_does_not_overwrite_different_chatgpt_account_login(monkeypatch, tmp_path):
    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    auth_path.write_text(
        json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {
                    "account_id": "acct_A",
                    "id_token": _make_jwt({"sub": "user_A", "email": "a@example.com"}),
                    "refresh_token": "rt_a1",
                },
                "last_refresh": "2026-12-19T10:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    account_b = json.dumps(
        {
            "auth_mode": "chatgpt",
            "tokens": {
                "account_id": "acct_B",
                "id_token": _make_jwt({"sub": "user_B", "email": "b@example.com"}),
                "refresh_token": "rt_b1",
            },
            # Intentionally older than the worker's refresh timestamp to test identity enforcement.
            "last_refresh": "2026-12-19T11:00:00Z",
        }
    )

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    def fake_run(cmd, **kw):
        auth_path.write_text(account_b, encoding="utf-8")
        (Path(kw["env"]["CODEX_HOME"]) / "auth.json").write_text(
            json.dumps(
                {
                    "auth_mode": "chatgpt",
                    "tokens": {
                        "account_id": "acct_A",
                        "id_token": _make_jwt({"sub": "user_A", "email": "a@example.com"}),
                        "refresh_token": "rt_a2",
                    },
                    "last_refresh": "2026-12-19T12:00:00Z",
                }
            ),
            encoding="utf-8",
        )
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    assert CodexCLIOfflineEvaluator(model="gpt-6.2-sol").complete_json("s", "u").parsed == {"ok": 1}
    assert auth_path.read_text(encoding="utf-8") == account_b


def test_codex_adapter_does_not_chase_retargeted_auth_symlink(monkeypatch, tmp_path):
    acct_a = tmp_path / "acct_a.json"
    acct_b = tmp_path / "acct_b.json"
    a_orig = json.dumps(
        {
            "auth_mode": "chatgpt",
            "tokens": {"account_id": "acct_A", "refresh_token": "rt_a1"},
            "last_refresh": "2026-12-19T10:00:00Z",
        }
    )
    b_orig = json.dumps(
        {
            "auth_mode": "chatgpt",
            "tokens": {"account_id": "acct_B", "refresh_token": "rt_b1"},
            "last_refresh": "2026-12-19T10:30:00Z",
        }
    )
    acct_a.write_text(a_orig, encoding="utf-8")
    acct_b.write_text(b_orig, encoding="utf-8")

    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    link_auth = user_home / "auth.json"
    try:
        link_auth.symlink_to(acct_a)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    def fake_run(cmd, **kw):
        link_auth.unlink()
        link_auth.symlink_to(acct_b)
        (Path(kw["env"]["CODEX_HOME"]) / "auth.json").write_text(
            json.dumps(
                {
                    "auth_mode": "chatgpt",
                    "tokens": {"account_id": "acct_A", "refresh_token": "rt_a2"},
                    "last_refresh": "2026-12-19T12:00:00Z",
                }
            ),
            encoding="utf-8",
        )
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    assert CodexCLIOfflineEvaluator(model="gpt-6.2-sol").complete_json("s", "u").parsed == {"ok": 1}
    assert link_auth.resolve() == acct_b.resolve()
    assert acct_b.read_text(encoding="utf-8") == b_orig
    assert acct_a.read_text(encoding="utf-8") == a_orig


def test_codex_adapter_does_not_overwrite_same_account_relogin(monkeypatch, tmp_path):
    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    auth_path.write_text(
        json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {
                    "account_id": "acct_1",
                    "id_token": _make_jwt({"sub": "user_1", "auth_time": 1000, "sid": "sess_old"}),
                    "refresh_token": "rt_old_1",
                },
                "last_refresh": "2026-12-19T10:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    fresh_relogin = json.dumps(
        {
            "auth_mode": "chatgpt",
            "tokens": {
                "account_id": "acct_1",
                "id_token": _make_jwt({"sub": "user_1", "auth_time": 2000, "sid": "sess_new"}),
                "refresh_token": "rt_relogin_fresh",
            },
            "last_refresh": "2026-12-19T11:00:00Z",
        }
    )

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    def fake_run(cmd, **kw):
        auth_path.write_text(fresh_relogin, encoding="utf-8")
        (Path(kw["env"]["CODEX_HOME"]) / "auth.json").write_text(
            json.dumps(
                {
                    "auth_mode": "chatgpt",
                    "tokens": {
                        "account_id": "acct_1",
                        "id_token": _make_jwt({"sub": "user_1", "auth_time": 1000, "sid": "sess_old"}),
                        "refresh_token": "rt_old_2",
                    },
                    "last_refresh": "2026-12-19T12:00:00Z",
                }
            ),
            encoding="utf-8",
        )
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    assert CodexCLIOfflineEvaluator(model="gpt-6.2-sol").complete_json("s", "u").parsed == {"ok": 1}
    assert auth_path.read_text(encoding="utf-8") == fresh_relogin


def test_codex_adapter_rejects_empty_or_credential_stripped_rotation(monkeypatch, tmp_path):
    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    original = json.dumps(
        {
            "auth_mode": "chatgpt",
            "tokens": {"account_id": "acct_1", "refresh_token": "rt_valid"},
            "last_refresh": "2026-12-19T10:00:00Z",
        }
    )
    auth_path.write_text(original, encoding="utf-8")

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    def fake_run(cmd, **kw):
        (Path(kw["env"]["CODEX_HOME"]) / "auth.json").write_text("{}", encoding="utf-8")
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    assert CodexCLIOfflineEvaluator(model="gpt-6.2-sol").complete_json("s", "u").parsed == {"ok": 1}
    assert auth_path.read_text(encoding="utf-8") == original


def test_codex_adapter_watcher_retries_after_transient_replace_error(monkeypatch, tmp_path):
    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    auth_path.write_text(
        json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {"account_id": "acct_1", "refresh_token": "rt_v1"},
                "last_refresh": "2026-12-19T10:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    real_replace = cli_adapters.os.replace
    replace_attempts = 0

    def flaky_replace(src, dst):
        nonlocal replace_attempts
        replace_attempts += 1
        if replace_attempts == 1:
            raise PermissionError(errno.EBUSY, "transient sharing violation")
        return real_replace(src, dst)

    monkeypatch.setattr(cli_adapters.os, "replace", flaky_replace)

    rotated = threading.Event()
    persisted_mid_call = threading.Event()

    def fake_run(cmd, **kw):
        (Path(kw["env"]["CODEX_HOME"]) / "auth.json").write_text(
            json.dumps(
                {
                    "auth_mode": "chatgpt",
                    "tokens": {"account_id": "acct_1", "refresh_token": "rt_v2"},
                    "last_refresh": "2026-12-19T12:00:00Z",
                }
            ),
            encoding="utf-8",
        )
        rotated.set()
        assert persisted_mid_call.wait(timeout=5.0), "watcher did not retry after transient PermissionError"
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    ev = CodexCLIOfflineEvaluator(model="gpt-6.2-sol")

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(ev.complete_json, "s", "u", retries=1)
        assert rotated.wait(timeout=5.0)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if json.loads(auth_path.read_text(encoding="utf-8"))["tokens"]["refresh_token"] == "rt_v2":
                persisted_mid_call.set()
                break
            time.sleep(0.02)
        assert persisted_mid_call.is_set()
        assert fut.result(timeout=5.0).parsed == {"ok": 1}

    assert replace_attempts >= 2


def test_codex_adapter_cleans_up_session_when_watcher_start_fails(monkeypatch, tmp_path):
    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    auth_path.write_text(
        json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {"account_id": "acct_1", "refresh_token": "rt_v1"},
                "last_refresh": "2026-12-19T10:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    def fail_start(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(cli_adapters.threading.Thread, "start", fail_start)

    run_tmp = tmp_path / "run_tmp"
    run_tmp.mkdir()
    with pytest.raises(RuntimeError, match="can't start new thread"):
        with cli_adapters._isolated_codex_env(run_tmp):
            pass  # pragma: no cover

    coord = cli_adapters._get_codex_auth_coordinator(auth_path.resolve())
    assert coord.sessions == []


def test_codex_adapter_preserves_stderr_when_nonzero_exit_prints_stdout_banner(monkeypatch, tmp_path):
    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    auth_path.write_text(
        json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {"account_id": "acct_1", "refresh_token": "rt_v1"},
                "last_refresh": "2026-12-19T10:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.setattr(cli_adapters.time, "sleep", lambda _: None)

    def fake_run(cmd, **kw):
        return SimpleNamespace(
            returncode=1,
            stdout="Codex CLI diagnostic banner (not JSON)\n",
            stderr="error: refresh token was already used",
        )

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="refresh token was already used"):
        CodexCLIOfflineEvaluator(model="gpt-6.2-sol").complete_json("s", "u", retries=1)


def test_codex_adapter_warns_and_retains_rotated_token_in_memory_on_readonly_mount(monkeypatch, tmp_path):
    if os.name == "nt":
        pytest.skip("POSIX EROFS simulation")

    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    auth_path.write_text(
        json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {"account_id": "acct_1", "refresh_token": "rt_ro_1"},
                "last_refresh": "2026-12-19T10:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    def fail_ro_lock(_dir):
        raise OSError(errno.EROFS, "Read-only file system")

    monkeypatch.setattr(cli_adapters, "_posix_auth_file_lock", fail_ro_lock)

    seen_tokens: list[str] = []

    def fake_run(cmd, **kw):
        isolated_auth = Path(kw["env"]["CODEX_HOME"]) / "auth.json"
        token = json.loads(isolated_auth.read_text(encoding="utf-8"))["tokens"]["refresh_token"]
        seen_tokens.append(token)
        if token == "rt_ro_1":
            isolated_auth.write_text(
                json.dumps(
                    {
                        "auth_mode": "chatgpt",
                        "tokens": {"account_id": "acct_1", "refresh_token": "rt_ro_2"},
                        "last_refresh": "2026-12-19T12:00:00Z",
                    }
                ),
                encoding="utf-8",
            )
        elif token == "rt_ro_2":
            isolated_auth.write_text(
                json.dumps(
                    {
                        "auth_mode": "chatgpt",
                        "tokens": {"account_id": "acct_1", "refresh_token": "rt_ro_3"},
                        "last_refresh": "2026-12-19T13:00:00Z",
                    }
                ),
                encoding="utf-8",
            )
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    ev = CodexCLIOfflineEvaluator(model="gpt-6.2-sol")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert ev.complete_json("s", "u1", retries=1).parsed == {"ok": 1}
        assert ev.complete_json("s", "u2", retries=1).parsed == {"ok": 1}
        assert ev.complete_json("s", "u3", retries=1).parsed == {"ok": 1}

    assert seen_tokens == ["rt_ro_1", "rt_ro_2", "rt_ro_3"]
    assert any("Read-only file system" in str(w.message) for w in caught)

    # _wait_for_sibling_codex_auth_refresh must not false-positive when unpersisted == initial_bytes.
    coord = cli_adapters._get_codex_auth_coordinator(auth_path.resolve())
    assert coord.unpersisted_bytes is not None
    dummy_session = cli_adapters._CodexAuthSession(
        source_auth=auth_path,
        target_auth=auth_path.resolve(),
        isolated_auth=tmp_path / "dummy.json",
        initial_bytes=coord.unpersisted_bytes,
        disk_bytes=auth_path.read_bytes(),
        base_bytes=coord.unpersisted_bytes,
        base_obj=cli_adapters._parse_auth_dict(coord.unpersisted_bytes),
        last_synced_bytes=coord.unpersisted_bytes,
    )
    assert cli_adapters._wait_for_sibling_codex_auth_refresh(dummy_session, timeout_s=0.05) is False


def test_codex_adapter_coordinates_expired_oauth_refresh_across_os_processes(tmp_path):
    if cli_adapters.fcntl is None:
        pytest.skip("cross-process refresh lease requires POSIX fcntl")

    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    expired_jwt = _make_jwt({"sub": "u1", "exp": 1000})
    fresh_jwt = _make_jwt({"sub": "u1", "exp": int(time.time()) + 3600})
    auth_path.write_text(
        json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {"account_id": "acct_1", "access_token": expired_jwt, "refresh_token": "rt_xproc_1"},
                "last_refresh": "2026-12-19T10:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    p1_entered = tmp_path / "p1_entered.flag"
    consumed_file = tmp_path / "consumed.flag"
    worker_code = (
        "import json, os, sys, time\n"
        "from pathlib import Path\n"
        "from types import SimpleNamespace\n"
        "from p_accept.evaluators import cli_adapters\n"
        "from p_accept.evaluators.cli_adapters import CodexCLIOfflineEvaluator\n"
        "role = sys.argv[1]\n"
        "user_home = Path(sys.argv[2])\n"
        "p1_entered = Path(sys.argv[3])\n"
        "consumed = Path(sys.argv[4])\n"
        "fresh_jwt = sys.argv[5]\n"
        "os.environ['CODEX_HOME'] = str(user_home)\n"
        "os.environ.pop('OPENAI_API_KEY', None)\n"
        "os.environ.pop('CODEX_API_KEY', None)\n"
        "def fake_run(cmd, **kw):\n"
        "    iso = Path(kw['env']['CODEX_HOME']) / 'auth.json'\n"
        "    tok = json.loads(iso.read_text(encoding='utf-8'))['tokens']['refresh_token']\n"
        "    if role == 'p1':\n"
        "        p1_entered.write_text('1', encoding='utf-8')\n"
        "        time.sleep(0.35)\n"
        "        consumed.write_text(tok, encoding='utf-8')\n"
        "        iso.write_text(json.dumps({\n"
        "            'auth_mode': 'chatgpt',\n"
        "            'tokens': {'account_id': 'acct_1', 'access_token': fresh_jwt, 'refresh_token': 'rt_xproc_2'},\n"
        "            'last_refresh': '2026-12-19T12:00:00Z',\n"
        "        }), encoding='utf-8')\n"
        "        time.sleep(0.35)\n"
        "    else:\n"
        "        if tok == 'rt_xproc_1':\n"
        "            return SimpleNamespace(returncode=1, stdout='', stderr='refresh token was already used')\n"
        "    Path(cmd[cmd.index('-o') + 1]).write_text(json.dumps({'role': role, 'tok': tok}), encoding='utf-8')\n"
        "    return SimpleNamespace(returncode=0, stdout='', stderr='')\n"
        "cli_adapters.subprocess.run = fake_run\n"
        "resp = CodexCLIOfflineEvaluator(model='gpt-6.2-sol').complete_json('s', role, retries=1)\n"
        "print(json.dumps(resp.parsed))\n"
    )

    p1 = subprocess.Popen(
        [sys.executable, "-c", worker_code, "p1", str(user_home), str(p1_entered), str(consumed_file), fresh_jwt],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p2: subprocess.Popen[str] | None = None
    try:
        deadline = time.monotonic() + 10.0
        while not p1_entered.exists():
            assert time.monotonic() < deadline, "p1 did not enter fake_run"
            assert p1.poll() is None, f"p1 exited early: {p1.stderr.read() if p1.stderr else ''}"
            time.sleep(0.01)

        p2 = subprocess.Popen(
            [sys.executable, "-c", worker_code, "p2", str(user_home), str(p1_entered), str(consumed_file), fresh_jwt],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        out2, err2 = p2.communicate(timeout=15)
        assert p2.returncode == 0, f"p2 failed: {out2}\n{err2}"
        out1, err1 = p1.communicate(timeout=15)
        assert p1.returncode == 0, f"p1 failed: {out1}\n{err1}"
        assert json.loads(out1.strip()) == {"role": "p1", "tok": "rt_xproc_1"}
        assert json.loads(out2.strip()) == {"role": "p2", "tok": "rt_xproc_2"}
    finally:
        for proc in (p1, p2):
            if proc is not None and proc.poll() is None:
                proc.kill()


def test_codex_adapter_readonly_fallback_does_not_clobber_newer_rotation(monkeypatch, tmp_path):
    if os.name == "nt":
        pytest.skip("POSIX EROFS simulation")

    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    orig = json.dumps(
        {
            "auth_mode": "chatgpt",
            "tokens": {"account_id": "acct_1", "refresh_token": "rt_1"},
            "last_refresh": "2026-12-19T10:00:00Z",
        }
    ).encode("utf-8")
    auth_path.write_bytes(orig)

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    def fail_ro_lock(_dir):
        raise OSError(errno.EROFS, "Read-only file system")

    monkeypatch.setattr(cli_adapters, "_posix_auth_file_lock", fail_ro_lock)

    run1 = tmp_path / "r1"
    run2 = tmp_path / "r2"
    run1.mkdir()
    run2.mkdir()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with cli_adapters._isolated_codex_env(run1) as (env1, _s1):
            with cli_adapters._isolated_codex_env(run2) as (env2, _s2):
                # Session 1 writes a newer rotation and flushes first; session 2 writes an older one.
                (Path(env1["CODEX_HOME"]) / "auth.json").write_text(
                    json.dumps(
                        {
                            "auth_mode": "chatgpt",
                            "tokens": {"account_id": "acct_1", "refresh_token": "rt_newer"},
                            "last_refresh": "2026-12-19T12:00:00Z",
                        }
                    ),
                    encoding="utf-8",
                )
                coord = cli_adapters._get_codex_auth_coordinator(auth_path.resolve())
                with coord.lock:
                    cli_adapters._flush_active_sessions_locked(coord)
                (Path(env2["CODEX_HOME"]) / "auth.json").write_text(
                    json.dumps(
                        {
                            "auth_mode": "chatgpt",
                            "tokens": {"account_id": "acct_1", "refresh_token": "rt_older"},
                            "last_refresh": "2026-12-19T11:00:00Z",
                        }
                    ),
                    encoding="utf-8",
                )

    coord = cli_adapters._get_codex_auth_coordinator(auth_path.resolve())
    assert coord.unpersisted_bytes is not None
    assert json.loads(coord.unpersisted_bytes.decode("utf-8"))["tokens"]["refresh_token"] == "rt_newer"


def test_codex_adapter_handles_repeated_symlink_retargets_without_crashing_watcher(monkeypatch, tmp_path):
    expired_jwt = _make_jwt({"sub": "u1", "exp": 1000})
    targets = []
    for i in range(3):
        p = tmp_path / f"acct_{i}.json"
        p.write_text(
            json.dumps(
                {
                    "auth_mode": "chatgpt",
                    "tokens": {"account_id": f"acct_{i}", "access_token": expired_jwt, "refresh_token": f"rt_{i}"},
                    "last_refresh": "2026-12-19T10:00:00Z",
                }
            ),
            encoding="utf-8",
        )
        targets.append(p)

    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    link_auth = user_home / "auth.json"
    try:
        link_auth.symlink_to(targets[0])
    except OSError:
        pytest.skip("symlinks unavailable on this platform")

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    retargets_done = 0
    real_flush = cli_adapters._flush_active_sessions_locked

    def retarget_on_wait(coord):
        nonlocal retargets_done
        res = real_flush(coord)
        if retargets_done < 2 and link_auth.resolve() == targets[retargets_done].resolve():
            # Trigger retargeting only while inside the expired-wait check.
            if targets[retargets_done].resolve() == coord.sessions[0].target_auth if coord.sessions else False:
                retargets_done += 1
                link_auth.unlink()
                link_auth.symlink_to(targets[retargets_done])
        return res

    # Seed an active sibling on targets[0] and targets[1] so the wait loop enters both times.
    s0 = cli_adapters._CodexAuthSession(
        source_auth=link_auth,
        target_auth=targets[0].resolve(),
        isolated_auth=tmp_path / "iso0.json",
        initial_bytes=targets[0].read_bytes(),
        disk_bytes=targets[0].read_bytes(),
        base_bytes=targets[0].read_bytes(),
        base_obj=cli_adapters._parse_auth_dict(targets[0].read_bytes()),
        last_synced_bytes=targets[0].read_bytes(),
    )
    s1 = cli_adapters._CodexAuthSession(
        source_auth=link_auth,
        target_auth=targets[1].resolve(),
        isolated_auth=tmp_path / "iso1.json",
        initial_bytes=targets[1].read_bytes(),
        disk_bytes=targets[1].read_bytes(),
        base_bytes=targets[1].read_bytes(),
        base_obj=cli_adapters._parse_auth_dict(targets[1].read_bytes()),
        last_synced_bytes=targets[1].read_bytes(),
    )
    c0 = cli_adapters._get_codex_auth_coordinator(targets[0].resolve())
    c1 = cli_adapters._get_codex_auth_coordinator(targets[1].resolve())
    c0.sessions.append(s0)
    c1.sessions.append(s1)
    monkeypatch.setattr(cli_adapters, "_flush_active_sessions_locked", retarget_on_wait)

    thread_errors: list[BaseException] = []
    orig_excepthook = threading.excepthook

    def capture_hook(args):
        thread_errors.append(args.exc_value)

    threading.excepthook = capture_hook
    run_tmp = tmp_path / "retarget_run"
    run_tmp.mkdir()
    try:
        with cli_adapters._isolated_codex_env(run_tmp) as (env, sess):
            assert sess is not None
            assert sess.target_auth == targets[2].resolve()
            iso = Path(env["CODEX_HOME"]) / "auth.json"
            assert iso.is_file()
            assert json.loads(iso.read_text(encoding="utf-8"))["tokens"]["refresh_token"] == "rt_2"
            time.sleep(0.1)
    finally:
        threading.excepthook = orig_excepthook
        c0.sessions.remove(s0)
        c1.sessions.remove(s1)

    assert thread_errors == []


def test_codex_adapter_rejects_partial_rotation_dropping_refresh_token(monkeypatch, tmp_path):
    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    id_tok = _make_jwt({"sub": "user_1", "auth_time": 1000})
    original = json.dumps(
        {
            "auth_mode": "chatgpt",
            "tokens": {"account_id": "acct_1", "id_token": id_tok, "refresh_token": "rt_keep"},
            "last_refresh": "2026-12-19T10:00:00Z",
        }
    )
    auth_path.write_text(original, encoding="utf-8")

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    def fake_run(cmd, **kw):
        # Keeps id_token (same identity) but drops refresh_token.
        (Path(kw["env"]["CODEX_HOME"]) / "auth.json").write_text(
            json.dumps(
                {
                    "auth_mode": "chatgpt",
                    "tokens": {"account_id": "acct_1", "id_token": id_tok},
                    "last_refresh": "2026-12-19T12:00:00Z",
                }
            ),
            encoding="utf-8",
        )
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    assert CodexCLIOfflineEvaluator(model="gpt-6.2-sol").complete_json("s", "u").parsed == {"ok": 1}
    assert auth_path.read_text(encoding="utf-8") == original


def test_codex_adapter_rejects_nonzero_exit_with_stdout_json_error_envelope(monkeypatch, tmp_path):
    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    (user_home / "auth.json").write_text(
        json.dumps({"auth_mode": "chatgpt", "tokens": {"refresh_token": "rt_1"}}),
        encoding="utf-8",
    )

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.setattr(cli_adapters.time, "sleep", lambda _: None)

    def fake_run(cmd, **kw):
        return SimpleNamespace(
            returncode=1,
            stdout='{"error": {"type": "auth_error", "message": "refresh token was already used"}}',
            stderr="",
        )

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="refresh token was already used"):
        CodexCLIOfflineEvaluator(model="gpt-6.2-sol").complete_json("s", "u", retries=1)


def test_codex_adapter_coordinates_opaque_401_refresh_across_os_processes(tmp_path):
    if cli_adapters.fcntl is None:
        pytest.skip("cross-process presence lock requires POSIX fcntl")

    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    fresh_jwt = _make_jwt({"sub": "u1", "exp": int(time.time()) + 3600})
    auth_path.write_text(
        json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {"account_id": "acct_1", "access_token": fresh_jwt, "refresh_token": "rt_opaque_1"},
                "last_refresh": "2026-12-19T10:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    p1_entered = tmp_path / "p1_opaque.flag"
    worker_code = (
        "import json, os, sys, time\n"
        "from pathlib import Path\n"
        "from types import SimpleNamespace\n"
        "from p_accept.evaluators import cli_adapters\n"
        "from p_accept.evaluators.cli_adapters import CodexCLIOfflineEvaluator\n"
        "role = sys.argv[1]\n"
        "user_home = Path(sys.argv[2])\n"
        "p1_entered = Path(sys.argv[3])\n"
        "fresh_jwt = sys.argv[4]\n"
        "os.environ['CODEX_HOME'] = str(user_home)\n"
        "os.environ.pop('OPENAI_API_KEY', None)\n"
        "os.environ.pop('CODEX_API_KEY', None)\n"
        "cli_adapters.time.sleep = lambda _: None\n"
        "def fake_run(cmd, **kw):\n"
        "    iso = Path(kw['env']['CODEX_HOME']) / 'auth.json'\n"
        "    tok = json.loads(iso.read_text(encoding='utf-8'))['tokens']['refresh_token']\n"
        "    if role == 'p1':\n"
        "        p1_entered.write_text('1', encoding='utf-8')\n"
        "        time.sleep(0.3)\n"
        "        iso.write_text(json.dumps({\n"
        "            'auth_mode': 'chatgpt',\n"
        "            'tokens': {'account_id': 'acct_1', 'access_token': fresh_jwt, 'refresh_token': 'rt_opaque_2'},\n"
        "            'last_refresh': '2026-12-19T12:00:00Z',\n"
        "        }), encoding='utf-8')\n"
        "        time.sleep(0.4)\n"
        "    else:\n"
        "        if tok == 'rt_opaque_1':\n"
        "            return SimpleNamespace(returncode=1, stdout='', stderr='401 refresh token was already used')\n"
        "    Path(cmd[cmd.index('-o') + 1]).write_text(json.dumps({'role': role, 'tok': tok}), encoding='utf-8')\n"
        "    return SimpleNamespace(returncode=0, stdout='', stderr='')\n"
        "cli_adapters.subprocess.run = fake_run\n"
        "resp = CodexCLIOfflineEvaluator(model='gpt-6.2-sol').complete_json('s', role, retries=2)\n"
        "print(json.dumps(resp.parsed))\n"
    )

    p1 = subprocess.Popen(
        [sys.executable, "-c", worker_code, "p1", str(user_home), str(p1_entered), fresh_jwt],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p2: subprocess.Popen[str] | None = None
    try:
        deadline = time.monotonic() + 10.0
        while not p1_entered.exists():
            assert time.monotonic() < deadline, "p1 did not enter fake_run"
            assert p1.poll() is None, f"p1 exited early: {p1.stderr.read() if p1.stderr else ''}"
            time.sleep(0.01)

        p2 = subprocess.Popen(
            [sys.executable, "-c", worker_code, "p2", str(user_home), str(p1_entered), fresh_jwt],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        out2, err2 = p2.communicate(timeout=15)
        assert p2.returncode == 0, f"p2 failed: {out2}\n{err2}"
        out1, err1 = p1.communicate(timeout=15)
        assert p1.returncode == 0, f"p1 failed: {out1}\n{err1}"
        assert json.loads(out1.strip()) == {"role": "p1", "tok": "rt_opaque_1"}
        assert json.loads(out2.strip()) == {"role": "p2", "tok": "rt_opaque_2"}
    finally:
        for proc in (p1, p2):
            if proc is not None and proc.poll() is None:
                proc.kill()


def test_claude_adapter_surfaces_stdout_error_when_stderr_empty(monkeypatch):
    monkeypatch.setattr(cli_adapters.time, "sleep", lambda _: None)

    def fake_run(cmd, **kw):
        return SimpleNamespace(
            returncode=1,
            stdout='{"type": "result", "is_error": true, "result": "Invalid API key"}',
            stderr="",
        )

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="Invalid API key"):
        ClaudeCLIOfflineEvaluator(model="opus").complete_json("sys", "usr", retries=1)


def test_codex_adapter_closes_refresh_lease_if_auth_deleted_after_acquisition(monkeypatch, tmp_path):
    if cli_adapters.fcntl is None:
        pytest.skip("POSIX refresh lease requires fcntl")

    user_home = tmp_path / "user_codex"
    user_home.mkdir()
    auth_path = user_home / "auth.json"
    expired_jwt = _make_jwt({"sub": "u1", "exp": 1000})
    auth_path.write_text(
        json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {"account_id": "acct_1", "access_token": expired_jwt, "refresh_token": "rt_exp"},
                "last_refresh": "2026-12-19T10:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    orig_acquire = cli_adapters._try_acquire_refresh_lease
    acquired_fds: list[int] = []

    def unlink_after_acquire(auth_dir: Path):
        fd, busy = orig_acquire(auth_dir)
        if fd is not None and not acquired_fds:
            acquired_fds.append(fd)
            auth_path.unlink()
        return fd, busy

    monkeypatch.setattr(cli_adapters, "_try_acquire_refresh_lease", unlink_after_acquire)

    run_tmp = tmp_path / "run_unlink"
    run_tmp.mkdir()
    with cli_adapters._isolated_codex_env(run_tmp) as (_env, sess):
        assert sess is None

    assert len(acquired_fds) == 1
    with pytest.raises(OSError):
        os.fstat(acquired_fds[0])
    probe_fd, busy = orig_acquire(user_home)
    assert probe_fd is not None and busy is False
    cli_adapters._close_flock_fd(probe_fd)
    assert cli_adapters._is_cross_process_worker_active(user_home) is False
