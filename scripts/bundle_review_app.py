"""Bundle an existing wheel, a hash-locked dependency list and small launchers."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from install_codex_plugin import PLUGIN_FILES, ROOT, version

README = """P-Accept · Codex 插件和独立网页版

解压到本机可写、路径较短的固定文件夹。在 Windows 上双击下列文件。
  Start-P-Accept.cmd       启动独立网页版，关闭终端可结束网页服务。
  Install-P-Accept.cmd     用本机 Codex CLI 注册插件。安装后请保留此目录。
首次启动需联网获取 Python 3.12 和按哈希校验的依赖。Windows x64 包自带 uv。
安装后在 Codex 本地对话右侧点 ＋，选择 P-Accept 论文盲评。如未刷新，请重启 Codex。
使用 Codex 评审需先用 ChatGPT 登录 Codex CLI。示例和历史记录不调用模型。
检索可能发送主题词。盲化后的文字和图片会交给所选服务，评审会消耗相应额度。
报告保存在用户主目录的 P-Accept/reviews。请妥善保护评审目录和本机缓存。
调整后概率是实验性估计，不能保证录用。详细说明见 docs/codex-panel.md。

P-Accept · Codex plugin and standalone review app

Extract to a short, permanent path you can write to. The Windows x64 bundle includes uv.
For other platforms install uv first, then use ./Start-P-Accept.sh or ./Install-P-Accept.sh.
The initial setup downloads Python 3.12 if needed and verifies the dependency hashes.
The standalone app also supports --api-model provider:model using a host environment key.
Keep the folder after installation. Read docs/codex-panel.md for usage, privacy and limits.
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_wheel(path):
    with ZipFile(path) as archive:
        names = set(archive.namelist())
        if archive.testzip():
            raise ValueError("Damaged wheel")
        for name in names:
            if not name.startswith(("p_accept/", "p_accept-")) or any(
                part in name for part in ("../", "__pycache__", ".env", ".jsonl", "state.json", "manuscript.pdf")
            ):
                raise ValueError(f"Unexpected package file {name}")
        required = {"app/panel.js", "app/strings.js", "app/skill.py", "app/worker.py", "app/style.css",
                    "resources/configs/adjusted_codex_gpt-6.3-astra.json", "resources/data/presets/manifest.json",
                    "resources/examples/example_report_astra_Kinetix.pdf"}
        if not all("p_accept/" + p in names for p in required):
            raise ValueError("Missing app resources")
        if any(n.endswith(".pdf") and not n.endswith("/example_report_astra_Kinetix.pdf") for n in names):
            raise ValueError("Unexpected PDF in package")
        expected = {p.name for p in (ROOT / "data/presets").glob("*.json.gz")}
        if not expected or expected != {Path(n).name for n in names if n.endswith(".json.gz")}:
            raise ValueError("Missing accepted-paper catalogs")


def launchers(archive, prefix, windows):
    for label, mode in (("Start-P-Accept", "--web "), ("Install-P-Accept", "")):
        invocation = "run --no-config --no-project --python 3.12 python -I -B -X utf8 scripts/install_codex_plugin.py "
        if windows:
            cmd = ('@echo off\r\nsetlocal\r\ncd /d "%~dp0" || exit /b 1\r\n'
                   '"runtime\\uv.exe" ' + invocation + mode + '%*\r\n'
                   'set "rc=%errorlevel%"\r\nif not "%rc%"=="0" pause\r\n'
                   + ('if "%rc%"=="0" pause\r\n' if not mode else '') + 'exit /b %rc%\r\n')
            archive.writestr(prefix + label + ".cmd", cmd)
        else:
            info = ZipInfo(prefix + label + ".sh")
            info.create_system = 3
            info.external_attr = 0o100755 << 16
            archive.writestr(info, '#!/bin/sh\nset -eu\ncd "$(dirname "$0")"\nexec uv ' + invocation + mode + '"$@"\n')


def bundle(output, lock, uv_home=None):
    v = version(ROOT)
    wheel = ROOT / f"dist/p_accept-{v}-py3-none-any.whl"
    inspect_wheel(wheel)
    requirements = lock.read_text(encoding="utf8")
    if "--hash=sha256:" not in requirements or re.search(r"://|[a-zA-Z]:\\| @ ", requirements):
        raise ValueError("Expected a portable uv pip compile --generate-hashes output")
    requirements += f"\n./packages/{wheel.name} --hash=sha256:{digest(wheel)}\n"
    output.mkdir(exist_ok=True, parents=True)
    variant = "windows-x64" if uv_home else "portable"
    path = output / f"P-Accept-{v}-{variant}.zip"
    prefix = f"P-Accept-{v}/"
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for item in ("LICENSE", "scripts/install_codex_plugin.py", "scripts/check_codex_plugin.py",
                     "docs/codex-panel.md", "docs/astra-calibration.md", "docs/plugin-release.md"):
            archive.write(ROOT / item, prefix + item)
        for item in PLUGIN_FILES:
            archive.write(ROOT / "codex_plugin" / item, prefix + "codex_plugin/" + item)
        archive.writestr(prefix + "Readme.txt", README.encode("utf-8-sig"))
        archive.write(wheel, prefix + "packages/" + wheel.name)
        archive.writestr(prefix + "packages/requirements.txt", requirements)
        if uv_home:
            dist, = uv_home.glob("uv-*.dist-info")
            if "win_amd64" not in (dist / "WHEEL").read_text(encoding="utf8"):
                raise ValueError("Expected the official Windows x64 uv wheel")
            archive.write(uv_home / "bin/uv.exe", prefix + "runtime/uv.exe")
            for license_name in ("LICENSE-APACHE", "LICENSE-MIT"):
                archive.write(dist / "licenses" / license_name, prefix + "runtime/uv-" + license_name)
            archive.writestr(prefix + "runtime/version.txt", dist.name.split(".dist-info")[0])
        launchers(archive, prefix, bool(uv_home))
    path.with_suffix(".zip.sha256").write_text(f"{digest(path)}  {path.name}\n", encoding="ascii")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    parser.add_argument("--lock", type=Path, default=ROOT / "build/release-lock.txt")
    parser.add_argument("--windows-uv", type=Path, help="Isolated pip target with the official uv Windows x64 wheel")
    args = parser.parse_args()
    print(bundle(args.output, args.lock, args.windows_uv))


if __name__ == "__main__":
    main()
