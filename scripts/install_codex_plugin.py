"""Build a machine-local Codex marketplace. No manuscript or credential is packaged."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]
MARKET = ROOT / "build" / "codex-market"
NAME = "p-accept-reviews"


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-only", action="store_true", help="Skip Codex registration.")
    args = parser.parse_args()
    env = ROOT / ".venv"
    py = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not py.exists():
        venv.create(env, with_pip=True)
    check = ("import p_accept,sys,tkinter,yaml,pymupdf;from p_accept import cli;"
             "from pathlib import Path;assert Path(p_accept.__file__).resolve().parents[2]==Path(sys.argv[1])")
    if subprocess.run([py, "-I", "-c", check, str(ROOT)], stderr=subprocess.DEVNULL).returncode:
        subprocess.run([py, "-m", "pip", "install", "-e", str(ROOT)], check=True)
        subprocess.run([py, "-I", "-c", check, str(ROOT)], check=True)

    plugin = MARKET / "plugins/p-accept"
    for file in [".codex-plugin/plugin.json", "server.py", "panel.html", "preview.py", "logo.svg"]:
        (plugin / file).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "codex_plugin" / file, plugin / file)
    write(plugin / ".mcp.json", {"mcpServers": {"p-accept": {
        "command": str(py), "args": ["-I", "-B", "-X", "utf8", "server.py"],
        "cwd": ".", "tool_timeout_sec": 120,
    }}})
    write(MARKET / ".agents/plugins/marketplace.json", {
        "name": NAME, "interface": {"displayName": "P-Accept Reviews"},
        "plugins": [{"name": "p-accept", "source": {"source": "local", "path": "./plugins/p-accept"},
                     "policy": {"installation": "AVAILABLE", "authentication": "ON_INSTALL"},
                     "category": "Productivity"}],
    })
    print(MARKET)
    if not args.stage_only:
        subprocess.run(["codex", "plugin", "marketplace", "add", str(MARKET)], check=True)
        subprocess.run(["codex", "plugin", "add", "p-accept@" + NAME], check=True)


if __name__ == "__main__":
    main()
