"""Loopback protocol tests. No external HTTP traffic or API calls."""
import http.client
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from p_accept.app import jobs, web
from p_accept.app.library import EXAMPLE, Library, PanelError, load


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "signed_in", lambda: False)
    monkeypatch.setenv("OPENAI_API_KEY", "api-secret-sentinel")
    monkeypatch.setenv("GEMINI_API_KEY", "different-secret")
    with web.LocalServer(tmp_path / "manuscript.pdf", library=Library(tmp_path / "runs"),
                         api_model="openai:vision-model") as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(5)


def send(server, body=None, *, path=None, **headers):
    conn = http.client.HTTPConnection(server.address, timeout=5)
    try:
        hdr = {"X-Panel": "1", "Origin": server.origin_url, "Content-Type": "application/json", **headers}
        if isinstance(body, dict):
            body = json.dumps(body)
        conn.request("GET" if body is None else "POST", path or server.path, body, hdr)
        r = conn.getresponse()
        payload = r.read()
        assert b"api-secret-sentinel" not in payload
        return r.status, payload, r.headers
    finally:
        conn.close()


def test_browser_boundary_and_report(local):
    status, page, headers = send(local)
    assert status == 200 and b'surface = "web"' in page
    assert headers["Cache-Control"] == "no-store" and "frame-ancestors 'none'" in headers["Content-Security-Policy"]
    assert send(local, path="/")[0] == 404
    assert send(local, Host="untrusted.invalid")[0] == 404
    assert send(local, dict(name="example"), Origin="http://untrusted.invalid")[0] == 403
    assert send(local, dict(name="settings"), **{"X-Panel": "0"})[0] == 403
    for body in (dict(name="open_pdf"), dict(name="pick_pdf"), dict(name="download", arguments=dict(job="../")),
                 b"[]", b"invalid"):
        assert send(local, body)[0] == 400
    settings = json.loads(send(local, dict(name="settings"))[1])["structuredContent"]
    assert not settings["login"] and settings["api"] == "openai:vision-model"
    status, data, headers = send(local, dict(name="download", arguments=dict(job="example")))
    assert status == 200 and headers["Content-Type"] == "application/pdf"
    assert data == EXAMPLE.read_bytes()


def test_upload_token_bindings_and_child_environment(local, monkeypatch):
    headers = {"Content-Type": "application/pdf", "X-Filename": "..%2Fpaper%20one.pdf"}
    assert send(local, b"bad", **headers)[0] == 400
    assert send(local, b"%PDF-1.7", **{**headers, "X-Filename": "test.exe"})[0] == 400
    monkeypatch.setattr(web, "MAX_UPLOAD", 80)
    assert send(local, b"%PDF-1.7" * 20, **headers)[0] == 413
    old = json.loads(send(local, b"%PDF-1.7 before", **headers)[1])
    new = json.loads(send(local, b"%PDF-1.7 after", **headers)[1])
    assert new["filename"] == "paper one.pdf" and old["selection"] != new["selection"]
    args = dict(selection=old["selection"], venue="ICLR", year=2027, lang="en", model="openai:vision-model")
    def start():
        return json.loads(send(local, dict(name="start_review", arguments=args))[1])
    assert start()["isError"]
    args.update(selection=new["selection"], model="openai:other")
    assert start()["isError"]
    calls = []
    def spawn(cmd, **kw):
        calls.append((cmd, kw))
        return SimpleNamespace(wait=lambda: 0)
    monkeypatch.setattr(jobs.subprocess, "Popen", spawn)
    args["model"] = "openai:vision-model"
    result = start()["structuredContent"]
    cmd, kw = calls[0]
    assert "api-secret-sentinel" not in str(cmd)
    assert kw["env"]["OPENAI_API_KEY"] == "api-secret-sentinel" and "GEMINI_API_KEY" not in kw["env"]
    assert result["title"] == new["filename"]
    assert Path(cmd[-1]).read_bytes() == b"%PDF-1.7 after" and not local.app.upload_path.exists()
    state = load(kw["cwd"] / "state.json")
    assert state["paper_key"] == "CAND_paper one" and "api-secret-sentinel" not in str(state)
    assert start()["isError"] and len(calls) == 1


def test_keys_only_given_to_explicit_provider(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert "OPENAI_API_KEY" not in jobs.clean_env("gpt-6.3-astra")
    for bad in ("openai:", "openai:foo:online", "openai:x?token=secret", "custom:foo", "https://example.com"):
        with pytest.raises(PanelError, match="invalidModel"):
            jobs.api_key_name(bad)
    with pytest.raises(PanelError, match="missingKey"):
        jobs.clean_env("gemini:test")
