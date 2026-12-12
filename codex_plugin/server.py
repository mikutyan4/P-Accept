"""Local P-Accept MCP App. Only an explicit start action runs the evaluator."""
from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

import p_accept
import yaml

HERE = Path(__file__).resolve().parent
ROOT = Path(p_accept.__file__).resolve().parents[2]
OUTPUT = Path.home() / "P-Accept" / "reviews"
EXAMPLE = ROOT / "examples/example_report_astra_Kinetix.pdf"
VENUES = list(yaml.safe_load((ROOT / "configs/venues.yaml").read_text(encoding="utf8"))["venues"])
MODELS = ["gpt-6.3-astra", "gpt-6.2-sol"]
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MANIFEST = json.loads((HERE / ".codex-plugin/plugin.json").read_text(encoding="utf8"))
VERSION = MANIFEST["version"]
TITLE = MANIFEST["interface"]["displayName"]
RESOURCES = {k: dict(uri=f"ui://p-accept/{k}-{VERSION}.html", name=TITLE,
                     mimeType="text/html;profile=mcp-app") for k in ("thread", "global")}
STAGES = {"[0/4]": "peers", "[1/4]": "dossiers", "[2/4]": "ranking",
          "[3/4]": "duels", "[4/4]": "calibration", "[Oral]": "oral", "[PDF]": "pdf"}


class PanelError(Exception):
    pass


def tool(name, title, fields=None, *, entry=None, read=False):
    fields = fields or {}
    meta = {"ui": {"visibility": ["app"]}, "openai/widgetAccessible": True}
    if entry:
        meta["ui"]["resourceUri"] = meta["openai/outputTemplate"] = RESOURCES[entry]["uri"]
        meta["openai/ui"] = {"entrypoints": [{"type": entry}]}
    return dict(name=name, title=title, description=title, _meta=meta,
                inputSchema=dict(type="object", properties=fields, required=list(fields),
                                 additionalProperties=False),
                annotations=dict(readOnlyHint=read, destructiveHint=False,
                                 openWorldHint=name == "start_review"))


STRING = {"type": "string"}
INT = {"type": "integer"}
TOOLS = [
    *(tool("open_" + surface, TITLE, entry=surface, read=True) for surface in RESOURCES),
    tool("panel_ready", "记录入口和显示尺寸", dict(surface=STRING, width=INT, height=INT, visible={"type": "boolean"})),
    tool("settings", "检查本地登录与会议列表", read=True),
    tool("pick_pdf", "在本机选择论文 PDF"),
    tool("start_review", "启动盲评，将评审材料发送给 Codex 并使用额度",
         dict(selection=STRING, model={"type": "string", "enum": MODELS}, year=INT,
              venue={"type": "string", "enum": VENUES}, lang={"type": "string", "enum": ["zh", "en"]})),
    tool("review_status", "查询当前评审进度", dict(job=STRING), read=True),
    tool("stop_review", "停止当前评审", dict(job=STRING)),
    tool("example", "查看已完成的 Kinetix 示例", read=True),
    tool("open_pdf", "使用系统阅读器打开报告", dict(job=STRING)),
]


def clean_env():
    return {k: v for k, v in os.environ.items() if k.upper() == "CODEX_HOME" or
            not k.upper().startswith(("OPENAI_", "AZURE_OPENAI_", "CODEX_", "P_ACCEPT_", "PYTHON"))}


def signed_in():
    exe = shutil.which("codex.exe") or shutil.which("codex")
    if not exe:
        return False
    try:
        result = subprocess.run([exe, "login", "status"], cwd=HERE, env=clean_env(), timeout=8,
                                capture_output=True, creationflags=HIDDEN)
        return result.returncode == 0 and b"Logged in using ChatGPT" in result.stdout + result.stderr
    except (OSError, subprocess.TimeoutExpired):
        return False


def pick():
    # Keep Tcl on its own main thread, isolated from the MCP transport.
    script = """
from tkinter import Tk, filedialog
root = Tk()
root.withdraw()
root.attributes("-topmost", True)
print(filedialog.askopenfilename(parent=root, title="P-Accept", filetypes=[("PDF", "*.pdf")]))
root.destroy()
"""
    try:
        p = subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", script],
                           timeout=90, capture_output=True, creationflags=HIDDEN)
    except subprocess.TimeoutExpired:
        raise PanelError("选择文件超时，请重新选择。")
    if p.returncode:
        raise PanelError("无法显示文件窗口，请检查 Python 的 Tk 支持和桌面权限。")
    name = p.stdout.decode("utf8").rstrip("\r\n")
    if not name:
        return None
    return Path(name).resolve()


def summary(pdf):
    # Project only fields displayed in the panel. Never return the manuscript or paths.
    data = json.loads(pdf.with_suffix(".json").read_text(encoding="utf8"))
    c, oral = data["calibration"], data["oral_comparison"]
    dossier = data["dossier"]
    return dict(title=data["candidate_title"], venue=data["venue"], year=data["year"],
                model=data["ranking"]["model"].split(":")[-1], tier=c["positioning"]["label"],
                merit=c["p_accept"], first=c["p_first_committee"], adjusted=c["p_accept_adjusted"],
                prior=c["venue_accept_rate"], fitted=bool(c["adjustment"]["model"]),
                oral=oral["status"], score=oral.get("raw_score"), percentile=oral.get("accepted_percentile"),
                dimensions=data["ranking"]["dim_percentiles"], strengths=dossier.get("key_strengths", []),
                weaknesses=dossier.get("key_weaknesses_and_gaps", []), pdf=pdf.is_file())


def open_pdf(pdf):
    if not pdf.is_file():
        raise PanelError("报告文件不存在。")
    if sys.platform == "win32":
        os.startfile(str(pdf))
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(pdf)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)


def command(path, args, pdf):
    return [sys.executable, "-I", "-X", "utf8", "-u", "-m", "p_accept.cli", "evaluate",
            "--candidate", str(path), "--venue", args["venue"], "--year", str(args["year"]),
            "--model", "codex:" + args["model"], "--lang", args["lang"], "--out", str(pdf)]


class Review:
    def __init__(self, path, args):
        self.job = secrets.token_urlsafe(16)
        self.started = time.monotonic()
        self.state = dict(job=self.job, status="running", stage="peers")
        OUTPUT.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=OUTPUT))
        self.pdf = directory / "report.pdf"
        self.proc = subprocess.Popen(command(path, args, self.pdf), cwd=directory,
                                     env=dict(clean_env(), P_ACCEPT_PLUGIN="1"), creationflags=HIDDEN,
                                     start_new_session=os.name != "nt", stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, encoding="utf8", errors="replace")
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def watch(self):
        error = "评审未完成，请检查 PDF、网络、模型权限与 Codex 额度。"
        try:
            with self.proc.stdout as lines:
                for line in lines:
                    for prefix, stage in STAGES.items():
                        if line.startswith(prefix):
                            self.state["stage"] = stage
                    if "Reference pool audit failed" in line or "valid same-field prior-year" in line:
                        error = "未找到足够的同领域论文。可改用命令行 --refs-dir 指定本地参考库。"
                    if "usage limit" in line.lower() or "rate limit" in line.lower():
                        error = "Codex 用量受限，请稍后重试。"
            code = self.proc.wait()
            if self.state["status"] == "stopped":
                return
            if self.pdf.with_suffix(".json").exists():
                result = summary(self.pdf)
                if code:
                    result["pdf"] = False
                self.state.update(result=result, status="done")
            else:
                self.state.update(status="failed", error=error if code else "缺少报告文件。")
        except (OSError, KeyError, ValueError, TypeError):
            self.state.update(status="failed", error="无法读取评审结果。")
        finally:
            self.state["elapsed"] = int(time.monotonic() - self.started)

    def stop(self):
        if self.proc.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], check=True,
                               capture_output=True, creationflags=HIDDEN)
            else:
                os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait(timeout=10)
            self.thread.join(timeout=3)
            self.state.update(status="stopped")

    def status(self):
        return {"elapsed": int(time.monotonic() - self.started), **self.state}


def validate(name, args):
    spec = next((t["inputSchema"]["properties"] for t in TOOLS if t["name"] == name), None)
    if spec is None or not isinstance(args, dict) or args.keys() != spec.keys():
        raise PanelError("无效操作。")
    for k, field in spec.items():
        if type(args[k]) is not {"string": str, "integer": int, "boolean": bool}[field["type"]]:
            raise PanelError("参数类型错误。")
        if "enum" in field and args[k] not in field["enum"]:
            raise PanelError("不支持的选项。")


class Panel:
    def __init__(self, client="unknown"):
        self.client, self.review, self.selection = client, None, None

    def select(self, path):
        if not path.is_file() or path.suffix.lower() != ".pdf":
            raise PanelError("请选择本机 PDF 文件。")
        with path.open("rb") as f:
            if b"%PDF-" not in f.read(1024):
                raise PanelError("文件缺少 PDF 标头。")
        self.selection = (secrets.token_urlsafe(16), path, path.stat().st_mtime_ns)
        return dict(selection=self.selection[0], filename=path.name)

    def call(self, name, args):
        validate(name, args)
        if name in ("open_thread", "open_global"):
            return {}
        if name == "panel_ready":
            surface = args["surface"]
            if surface not in (*RESOURCES, "preview"):
                raise PanelError("未知入口。")
            if self.client == "codex-mcp-client" and surface in RESOURCES and args["visible"]:
                folder = Path.home() / ".cache/p-accept"
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"last-{surface}.json").write_text(
                    json.dumps(dict(args, time=time.time())), encoding="utf8")
            return {}
        if name == "settings":
            return dict(venues=VENUES, models=MODELS, login=signed_in())
        if name == "example":
            return summary(EXAMPLE)
        if name == "open_pdf" and args["job"] == "example":
            open_pdf(EXAMPLE)
            return {}
        if name == "pick_pdf":
            path = pick()
            return self.select(path) if path else {}
        if name == "start_review":
            if self.review and self.review.state["status"] == "running":
                raise PanelError("已有评审正在运行。")
            if not 2000 <= args["year"] <= 2100:
                raise PanelError("请检查年份。")
            if not self.selection or self.selection[0] != args["selection"]:
                raise PanelError("请重新选择论文。")
            _, path, stamp = self.selection
            if not path.is_file() or path.stat().st_mtime_ns != stamp:
                raise PanelError("论文已改变，请重新选择。")
            if not signed_in():
                raise PanelError("请先通过 ChatGPT 登录本机 Codex CLI。")
            self.review = Review(path, args)
            self.selection = None
            return self.review.status()
        if not self.review or self.review.job != args["job"]:
            raise PanelError("当前会话找不到这次评审。")
        if name == "open_pdf":
            if self.review.state["status"] != "done" or not self.review.state["result"]["pdf"]:
                raise PanelError("报告尚未生成。")
            open_pdf(self.review.pdf)
            return {}
        if name == "stop_review":
            self.review.stop()
        return self.review.status()

    def dispatch(self, method, p):
        if method == "initialize":
            self.client = p.get("clientInfo", {}).get("name")
            return dict(protocolVersion=p.get("protocolVersion", "2025-06-18"),
                        capabilities=dict(tools={}, resources={}), serverInfo=dict(name="p-accept", version=VERSION))
        if method == "ping":
            return {}
        if method == "tools/list":
            return dict(tools=TOOLS)
        if method == "resources/list":
            return dict(resources=list(RESOURCES.values()))
        if method == "resources/templates/list":
            return dict(resourceTemplates=[])
        if method == "resources/read":
            for surface, resource in RESOURCES.items():
                if p.get("uri") == resource["uri"]:
                    return dict(contents=[dict(resource, text=html(surface))])
        if method == "tools/call":
            try:
                data = self.call(p["name"], p.get("arguments", {}))
            except PanelError as err:
                return dict(isError=True, content=[dict(type="text", text=str(err))])
            except (OSError, ValueError, subprocess.SubprocessError):
                return dict(isError=True, content=[dict(type="text", text="本机操作失败，请检查文件及权限。")])
            return dict(content=[dict(type="text", text=json.dumps(data))], structuredContent=data)
        raise ValueError()


def html(surface):
    return (HERE / "panel.html").read_text(encoding="utf8").replace("__SURFACE__", surface).replace("__VERSION__", VERSION)


def main():
    panel = Panel()
    try:
        for line in sys.stdin.buffer:
            msg = {}
            try:
                msg = json.loads(line)
                if "id" not in msg:
                    continue
                out = dict(result=panel.dispatch(msg["method"], msg.get("params") or {}))
            except Exception:
                out = dict(error=dict(code=-32602, message="Unsupported request or invalid arguments"))
            print(json.dumps(dict(jsonrpc="2.0", id=msg.get("id"), **out)), flush=True)
    finally:
        if panel.review:
            panel.review.stop()


if __name__ == "__main__":
    main()
