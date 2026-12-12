"""Plug-in helper and vision parity tests. No subscription or credentials required."""
import base64
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from p_accept.app import jobs, panel, skill
from p_accept.app.library import EXAMPLE, Library, PanelError, save
from p_accept.evaluators import openai_compat as adapter

JOB = "20261201-223000-archived"


def test_api_passes_masked_image_bytes_without_filenames(tmp_path, monkeypatch):
    image = tmp_path / "private-name.jpg"
    image.write_bytes(b"\xff\xd8\xfftest")
    queries = []
    def respond(**kwargs):
        queries.append(kwargs)
        message = SimpleNamespace(content='{"ok":true}')
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)
    def client(**kwargs):
        assert kwargs["max_retries"] == 0
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=respond)))
    monkeypatch.setattr(adapter, "OpenAI", client)
    evaluator = adapter.OpenAICompatOfflineEvaluator("vision", provider="openai", api_key="unused")
    assert evaluator.complete_json("system", "read", image_paths=[image]).parsed["ok"]
    text, part = queries[0]["messages"][1]["content"]
    assert text == {"type": "text", "text": "read"}
    url = part["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,") and base64.b64decode(url.split(",")[1]) == image.read_bytes()
    assert image.name not in str(queries)
    assert "tools" not in queries[0] and "max_completion_tokens" in queries[0]
    evaluator.complete_json("system", "no images")
    assert queries[1]["messages"][1]["content"] == "no images"
    image.write_bytes(b"not a masked image")
    with pytest.raises(ValueError):
        evaluator.complete_json("system", "read", image_paths=[image])
    assert len(queries) == 2


def test_offline_regeneration_from_recovered_report(tmp_path, monkeypatch):
    from p_accept import pdf_report
    folder = tmp_path / JOB
    folder.mkdir()
    shutil.copyfile(EXAMPLE.with_suffix(".json"), folder / "report.json")
    save(folder / "state.json", dict(job=JOB, status="running", stage="pdf", started=1))
    os.utime(folder / "state.json", (1, 1))
    lib = Library(tmp_path)
    assert lib.status(JOB)["status"] == "done" and not lib.status(JOB)["pdf"]
    def render(data, path, lang):
        assert data["venue"] == "ICLR"
        path.write_bytes(b"%PDF-1.7\n" + lang.encode("ascii"))
    monkeypatch.setattr(pdf_report, "render_report_pdf", render)
    opened = []
    monkeypatch.setattr(panel, "open_pdf", opened.append)
    client = panel.Panel(library=lib)
    client.call("export_pdf", dict(job=JOB, lang="zh"))
    assert opened == [folder / "report.zh.pdf"] and opened[0].read_bytes().endswith(b"zh")
    assert not (folder / "report.pdf").exists()
    result = skill.run(skill.parser().parse_args(["export", JOB, "--lang", "en"]), lib)
    assert Path(result["report"]).read_bytes().endswith(b"en")
    with pytest.raises(PanelError):
        lib.pdf(JOB, "../bad")
    with pytest.raises(PanelError):
        lib.pdf("example", "zh")


def test_skill_requires_user_settings_and_inherits_baseline(tmp_path, monkeypatch):
    folder = tmp_path / JOB
    folder.mkdir()
    for ext in (".json", ".pdf"):
        shutil.copyfile(EXAMPLE.with_suffix(ext), folder / ("report" + ext))
    lib = Library(tmp_path)
    parse = skill.parser().parse_args
    with pytest.raises(PanelError, match="venueAndYearRequired"):
        skill.run(parse(["start", "--candidate", str(EXAMPLE)]), lib)
    monkeypatch.setattr(jobs, "launch", lambda lib, path, settings: settings)
    settings = skill.run(parse(["start", "--candidate", str(EXAMPLE), "--baseline", JOB, "--lang", "zh"]), lib)
    assert settings["venue"] == "ICLR" and settings["model"] == "gpt-6.3-astra" and settings["lang"] == "zh"
    assert settings["baseline"] == JOB
    assert skill.run(parse(["status", JOB]), lib)["report"] == str(folder / "report.pdf")
