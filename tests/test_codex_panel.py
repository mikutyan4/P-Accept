"""Exercise the same app-only MCP operations as Codex, without a login or inference."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("panel", ROOT / "codex_plugin/server.py")
panel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(panel)


def test_independent_native_entrypoints():
    client = panel.Panel()
    tools = client.dispatch("tools/list", {})["tools"]
    entries = {}
    for tool in tools:
        meta = tool["_meta"]
        assert meta["ui"]["visibility"] == ["app"]
        if "openai/ui" not in meta:
            continue
        surface, = meta["openai/ui"]["entrypoints"]
        kind = surface["type"]
        uri = meta["ui"]["resourceUri"]
        entries[kind] = uri
        assert client.call(tool["name"], {}) == {}
        resource, = client.dispatch("resources/read", dict(uri=uri))["contents"]
        assert resource["mimeType"] == "text/html;profile=mcp-app"
        assert f'surface = "{kind}"' in resource["text"]
    assert set(entries) == {"thread", "global"}
    assert len(set(entries.values())) == 2


def test_installed_stdio_contract_and_example():
    req = [{"id": 1, "method": "initialize"},
           {"id": 2, "method": "tools/call", "params": {"name": "example"}}]
    proc = subprocess.run([sys.executable, "-B", "-X", "utf8", "server.py"], cwd=ROOT / "codex_plugin",
                          input="".join(json.dumps(r) + "\n" for r in req),
                          capture_output=True, encoding="utf8", check=True, timeout=20)
    init, example = map(json.loads, proc.stdout.splitlines())
    assert init["result"]["serverInfo"]["version"] == panel.VERSION
    result = example["result"]["structuredContent"]
    assert result["tier"] == "Strong Accept" and result["pdf"] and result["fitted"]
    assert round(result["adjusted"] * 100, 1) == 56.4
    assert round(result["first"] * 100, 1) == 68.1
    assert round(result["score"] * 100, 1) == 88.9
    assert round(result["percentile"] * 100) == 89
    assert "candidate" not in result and "reference_pool" not in result


def test_signed_in_checks_chatgpt_and_drops_keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("CODEX_API_KEY", "dummy")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("CODEX_HOME", "test")
    monkeypatch.setattr(panel.shutil, "which", lambda _: "codex")
    def login(cmd, **kw):
        assert cmd == ["codex", "login", "status"]
        assert kw["env"]["CODEX_HOME"] == "test"
        for key in ("OPENAI_API_KEY", "AZURE_OPENAI_API_KEY", "CODEX_API_KEY"):
            assert key not in kw["env"]
        return subprocess.CompletedProcess(cmd, 0, b"", b"Logged in using ChatGPT")
    monkeypatch.setattr(subprocess, "run", login)
    assert panel.signed_in()
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 0, b"API key", b""))
    assert not panel.signed_in()


def request(token):
    return dict(selection=token, venue="ICLR", year=2027, lang="zh", model="gpt-6.3-astra")


def test_reject_untrusted_arguments_and_missing_login(tmp_path, monkeypatch):
    client = panel.Panel()
    monkeypatch.setattr(panel, "signed_in", lambda: False)
    with pytest.raises(panel.PanelError):
        client.call("pick_pdf", {"path": str(panel.EXAMPLE)})
    with pytest.raises(panel.PanelError):
        client.call("open_pdf", {"job": str(panel.EXAMPLE)})
    path = tmp_path / "稿件.pdf"
    path.write_bytes(b"not a pdf")
    with pytest.raises(panel.PanelError):
        client.select(path)
    path.write_bytes(b"%PDF-1.7")
    a = request(client.select(path)["selection"])
    for bad in [dict(year=True), dict(year=0), dict(venue="--no-oral"), dict(lang="other"),
                dict(selection="missing"), dict(model="openai:fake"), dict(out="./report.pdf")]:
        with pytest.raises(panel.PanelError) as e:
            client.call("start_review", {**a, **bad})
        assert "ChatGPT" not in str(e)
    with pytest.raises(panel.PanelError, match="ChatGPT"):
        client.call("start_review", a)
    path.unlink()
    with pytest.raises(panel.PanelError, match="改变"):
        client.call("start_review", a)


def test_cli_uses_standard_protocol(tmp_path):
    from p_accept.cli import build_parser
    from p_accept.protocol import validate_protocol_args
    for model in panel.MODELS:
        cmd = panel.command(tmp_path / "稿件.pdf", dict(request("token"), model=model), tmp_path / "report.pdf")
        args = build_parser().parse_args(cmd[cmd.index("evaluate"):])
        assert args.model == "codex:" + model
        assert not args.no_oral and not args.no_pdf and not args.allow_nonstandard_protocol
        assert not validate_protocol_args(args)


def test_job_lifecycle_with_offline_report(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "OUTPUT", tmp_path)
    monkeypatch.setattr(panel, "signed_in", lambda: True)
    monkeypatch.setattr(panel, "pick", lambda: panel.EXAMPLE)
    opened = []
    monkeypatch.setattr(panel, "open_pdf", opened.append)
    def offline(path, args, pdf):
        # Simulate the CLI writing a report. Never call Codex.
        script = ("import shutil,sys;print('[Oral] sample');print('[PDF] rendering');"
                  "shutil.copyfile(sys.argv[1],'report.json');shutil.copyfile(sys.argv[2],'report.pdf')")
        return [sys.executable, "-c", script, str(panel.EXAMPLE.with_suffix(".json")), str(panel.EXAMPLE)]
    monkeypatch.setattr(panel, "command", offline)
    client = panel.Panel()
    args = request(client.call("pick_pdf", {})["selection"])
    job = client.call("start_review", args)["job"]
    client.review.thread.join(10)
    status = client.call("review_status", dict(job=job))
    assert status["status"] == "done" and status["stage"] == "pdf"
    assert status["result"] == client.call("example", {})
    with pytest.raises(panel.PanelError):
        client.call("start_review", args)
    client.call("open_pdf", dict(job=job))
    assert opened == [client.review.pdf]


def test_below_threshold_projection(tmp_path):
    data = json.loads(panel.EXAMPLE.with_suffix(".json").read_text(encoding="utf8"))
    data["oral_comparison"] = {"status": "below_threshold"}
    c = data["calibration"]
    c["p_accept_adjusted"] = c["p_first_committee"] = .18
    c["positioning"]["label"] = "Reject"
    (tmp_path / "report.json").write_text(json.dumps(data), encoding="utf8")
    result = panel.summary(tmp_path / "report.pdf")
    assert result["score"] is None and result["percentile"] is None
    assert result["first"] == result["adjusted"] and not result["pdf"]
