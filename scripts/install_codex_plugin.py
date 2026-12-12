"""Prepare a P-Accept checkout or release directory. No credentials or reviews are copied."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]
MARKET = ROOT / "build" / "codex-market"
NAME = "p-accept-reviews"
PLUGIN_FILES = (
    ".codex-plugin/plugin.json", "server.py", "preview.py", "review.py", "logo.svg",
    "skills/p-accept-review/SKILL.md",
)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def version(root):
    manifest = root / "codex_plugin/.codex-plugin/plugin.json"
    return json.loads(manifest.read_text(encoding="utf8"))["version"]


def interpreter(env):
    return env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def check(py, root):
    probe = (
        "from p_accept import __version__ as ver; import sys; "
        "from p_accept.app.panel import html,summary,EXAMPLE; "
        "from p_accept.app.jobs import CATALOG; "
        "assert ver==sys.argv[1] and CATALOG and summary(EXAMPLE)['pdf']; "
        "assert 'P-Accept' in html('thread')"
    )
    return py.is_file() and subprocess.run(
        [py, "-I", "-B", "-X", "utf8", "-c", probe, version(root)],
        cwd=root, stderr=subprocess.DEVNULL,
    ).returncode == 0


def prepare(root):
    lock = root / "packages/requirements.txt"
    bundle = lock.is_file()
    env = root / (".runtime" if bundle else ".venv")
    py = interpreter(env)
    if bundle:
        # Release launchers use uv with Python 3.12, even without a system Python.
        uv = root / "runtime" / ("uv.exe" if os.name == "nt" else "uv")
        exe = str(uv) if uv.is_file() else shutil.which("uv")
        if not exe:
            raise SystemExit("Install uv or use the Windows bundle with the included runtime manager.")
        fingerprint = hashlib.sha256(lock.read_bytes()).hexdigest()
        stamp = env / ".package-hash"
        if stamp.exists() and stamp.read_text(encoding="ascii") == fingerprint and check(py, root):
            return py
        if not py.is_file():
            subprocess.run([exe, "venv", "--no-config", "--python", sys.executable, env], cwd=root, check=True)
        wheelhouse = lock.parent / "wheels"
        source = ["--no-index", "--find-links", str(wheelhouse)] if wheelhouse.is_dir() else []
        subprocess.run([exe, "pip", "install", "--no-config", "--only-binary", ":all:", "--require-hashes",
                        "--python", py, "--reinstall-package", "p-accept", *source, "-r", lock], cwd=root, check=True)
        stamp.write_text(fingerprint, encoding="ascii")
    else:
        if not py.is_file():
            venv.create(env, with_pip=True)
        if not check(py, root):
            subprocess.run([py, "-m", "pip", "install", "-e", root], cwd=root, check=True)
    if not check(py, root):
        raise SystemExit("P-Accept failed its local package check. Verify the environment and retry.")
    return py


def stage(root, market, py):
    # Use a versioned source so pre-0.3 standalone panel files cannot leak into upgrades.
    relative = "plugins/p-accept-" + version(root)
    plugin = market / relative
    for file in PLUGIN_FILES:
        target = plugin / file
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / "codex_plugin" / file, target)
    write(plugin / ".mcp.json", {"mcpServers": {"p-accept": {
        "command": str(py), "args": ["-I", "-B", "-X", "utf8", "server.py"],
        "cwd": ".", "tool_timeout_sec": 120,
    }}})
    write(market / ".agents/plugins/marketplace.json", {
        "name": NAME, "interface": {"displayName": "P-Accept Reviews"},
        "plugins": [{"name": "p-accept", "source": {"source": "local", "path": "./" + relative},
                     "policy": {"installation": "AVAILABLE", "authentication": "ON_INSTALL"},
                     "category": "Productivity"}],
    })
    return plugin


def register(market):
    codex = shutil.which("codex.exe") or shutil.which("codex")
    if not codex:
        raise SystemExit("Codex CLI is missing. Install Codex, then rerun this launcher.")
    cmd = [codex, "plugin"]
    result = subprocess.run([*cmd, "marketplace", "list", "--json"], capture_output=True, check=True)
    entries = json.loads(result.stdout)["marketplaces"]
    existing = next((entry for entry in entries if entry["name"] == NAME), None)
    if existing and Path(existing["root"]).resolve() != market.resolve():
        raise SystemExit(f"{NAME} is already registered at {existing['root']}. Update in that directory, "
                         "or remove that local marketplace before switching paths.")
    if not existing:
        subprocess.run([*cmd, "marketplace", "add", str(market)], check=True)
    subprocess.run([*cmd, "add", "p-accept@" + NAME], check=True)
    print("Installed. Open a new local conversation and select + then P-Accept. Restart Codex if needed.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stage-only", action="store_true", help="Prepare without registering with Codex")
    mode.add_argument("--web", action="store_true", help="Launch the standalone interface without registration")
    parser.add_argument("--no-open", action="store_true", help="Only print the private web URL")
    parser.add_argument("--api-model", help="Optional standalone provider:model, with a host environment key")
    args = parser.parse_args(argv)
    if not args.web and (args.api_model or args.no_open):
        parser.error("--api-model and --no-open require --web")
    py = prepare(ROOT)
    if args.web:
        command = [str(py), "-I", "-B", "-X", "utf8", "-m", "p_accept.app.web"]
        if args.no_open:
            command.append("--no-open")
        if args.api_model:
            command.extend(["--api-model", args.api_model])
        raise SystemExit(subprocess.call(command))
    stage(ROOT, MARKET, py)
    print(MARKET)
    if not args.stage_only:
        register(MARKET)


if __name__ == "__main__":
    main()
