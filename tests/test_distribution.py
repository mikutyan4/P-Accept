"""Protect the source, installed launcher, catalogs and browser assets against packaging drift."""
import json
from pathlib import Path
import re
import subprocess
import sys

from p_accept import __version__
from p_accept.app import jobs, panel
from p_accept.presets import load_preset_papers

ROOT = Path(__file__).resolve().parents[1]


def test_github_marketplace_pins_engine_instead_of_developer_paths():
    catalog = json.loads((ROOT / ".agents/plugins/marketplace.json").read_text(encoding="utf8"))
    entry, = catalog["plugins"]
    plugin = (ROOT / entry["source"]["path"]).resolve()
    assert plugin == ROOT / "codex_plugin" and entry["name"] == "p-accept"
    spec = json.loads((plugin / ".mcp.json").read_text(encoding="utf8"))["mcpServers"]["p-accept"]
    assert spec["command"] == "uv" and spec["cwd"] == "."
    args = spec["args"]
    pin = args[args.index("--with") + 1]
    assert re.fullmatch(r"p-accept @ git\+https://github\.com/mikutyan4/P-Accept\.git@[0-9a-f]{40}", pin)
    assert args[-1] == "server.py"


def test_versioned_stage_only_copies_plugin_files(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import install_codex_plugin as install
    assert install.version(ROOT) == __version__
    market = tmp_path / "review market"
    root = install.stage(ROOT, market, Path(sys.executable))
    entries = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    assert entries == {*install.PLUGIN_FILES, ".mcp.json"}
    config = json.loads((root / ".mcp.json").read_text(encoding="utf8"))["mcpServers"]["p-accept"]
    assert config["cwd"] == "." and config["args"][-1] == "server.py"
    assert (root / "skills/p-accept-review/SKILL.md").is_file()
    result = subprocess.run([config["command"], *config["args"][:-1], "review.py", "example"],
                            cwd=root, check=True, capture_output=True, encoding="utf8", timeout=30)
    assert json.loads(result.stdout)["result"]["pdf"] is True


def test_ui_contract_and_bilingual_labels():
    root = panel.HERE
    html = (root / "panel.html").read_text(encoding="utf8")
    js = (root / "panel.js").read_text(encoding="utf8")
    strings = (root / "strings.js").read_text(encoding="utf8")
    ids = re.findall(r'id="(\w+)"', html)
    assert len(ids) == len(set(ids))
    assert set(re.findall(r'\$\("(\w+)"', js)) <= set(ids)
    labels = re.findall(r'\b(\w+):\["[^"]+","[^"]+"\]', strings)
    assert len(labels) == len(set(labels))
    assert set(re.findall(r'(?:data-i=|\bt\()"(\w+)"', html + js)) <= set(labels)
    for surface in ("thread", "global", "preview", "web"):
        page = panel.html(surface)
        assert "__VERSION__" not in page and __version__ in page
        assert f'surface = "{surface}"' in page


def test_complete_catalog_is_readable():
    entries = [len(load_preset_papers(p)) for p in jobs.CATALOG]
    assert entries == [p["count"] for p in jobs.CATALOG]
    assert len(entries) == 33 and sum(entries) == 52739
    assert jobs.coverage()["ICLR-2026"]["oral"] >= 3
