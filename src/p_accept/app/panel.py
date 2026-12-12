"""App-only MCP operations and UI shared with the standalone server."""
from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

from p_accept import __version__ as VERSION
from . import jobs
from .library import EXAMPLE, Library, PanelError, summary, valid_pdf

HERE = Path(__file__).resolve().parent
TITLE = "P-Accept 论文盲评"
RESOURCES = {k: dict(uri=f"ui://p-accept/{k}-{VERSION}.html", name=TITLE,
                     mimeType="text/html;profile=mcp-app") for k in ("thread", "global")}


def tool(name, title, fields=None, *, entry=None, read=False, optional=()):
    fields = fields or {}
    meta = {"ui": {"visibility": ["app"]}, "openai/widgetAccessible": True}
    if entry:
        meta["ui"]["resourceUri"] = meta["openai/outputTemplate"] = RESOURCES[entry]["uri"]
        meta["openai/ui"] = {"entrypoints": [{"type": entry}]}
    return dict(name=name, title=title, description=title, _meta=meta,
                inputSchema=dict(type="object", properties=fields,
                                 required=[k for k in fields if k not in optional],
                                 additionalProperties=False),
                annotations=dict(readOnlyHint=read, destructiveHint=False,
                                 openWorldHint=name == "start_review"))


STRING = {"type": "string"}
INT = {"type": "integer"}
TOOLS = [
    *(tool("open_" + surface, TITLE, entry=surface, read=True) for surface in RESOURCES),
    tool("panel_ready", "Record native surface", dict(surface=STRING, width=INT, height=INT, visible={"type": "boolean"})),
    tool("settings", "Check local sign-in and venue availability", read=True),
    tool("pick_pdf", "Select a local PDF"),
    tool("start_review", "Start a blind review using Codex quota",
         dict(selection=STRING, model={"type": "string", "enum": jobs.MODELS}, year=INT,
              venue={"type": "string", "enum": jobs.VENUES}, lang={"type": "string", "enum": ["zh", "en"]},
              baseline=STRING, retry=STRING), optional=("baseline", "retry")),
    tool("history", "List local reviews", dict(offset=INT), read=True, optional=("offset",)),
    tool("compare", "Compare local reviews", dict(jobs=dict(type="array", items=STRING, minItems=2, maxItems=4)),
         read=True),
    tool("review_status", "Read local review progress or result", dict(job=STRING), read=True),
    tool("stop_review", "Stop a local review", dict(job=STRING)),
    tool("example", "Read the completed Kinetix example", read=True),
    tool("open_pdf", "Open a report in the system reader", dict(job=STRING)),
    tool("export_pdf", "Render a report from saved scores", dict(job=STRING, lang=dict(type="string", enum=["zh", "en"]))),
]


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
                           timeout=90, capture_output=True, creationflags=jobs.HIDDEN)
    except subprocess.TimeoutExpired as exc:
        raise PanelError("pickerTimeout") from exc
    if p.returncode:
        raise PanelError("pickerFailed")
    name = p.stdout.decode("utf8").rstrip("\r\n")
    return Path(name).resolve() if name else None


def open_pdf(pdf):
    if not valid_pdf(pdf):
        raise PanelError("missingPdf")
    if sys.platform == "win32":
        os.startfile(str(pdf))
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(pdf)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)


def validate(name, args, api_model=None):
    spec = next((t["inputSchema"] for t in TOOLS if t["name"] == name), None)
    if (not spec or not isinstance(args, dict) or args.keys() - spec["properties"].keys()
            or not set(spec["required"]) <= args.keys()):
        raise PanelError("invalid")
    for k, value in args.items():
        field = spec["properties"][k]
        if type(value) is not {"string": str, "integer": int, "boolean": bool, "array": list}[field["type"]]:
            raise PanelError("invalid")
        if "enum" in field and value not in field["enum"] and not (k == "model" and value == api_model):
            raise PanelError("invalid")


class Panel:
    def __init__(self, *, library=None, upload_path=None, api_model=None):
        self.client = "unknown"
        self.upload_path = upload_path
        self.library = library or Library()
        self.selection = None
        self.api_model = api_model

    def select(self, path: Path, filename=""):
        if path.suffix.lower() != ".pdf" or not valid_pdf(path):
            raise PanelError("badPdf")
        title = filename or path.name
        self.selection = (secrets.token_urlsafe(16), path, path.stat().st_mtime_ns, title)
        return dict(selection=self.selection[0], filename=title)

    def call(self, name, args):
        validate(name, args, self.api_model)
        if name in ("open_thread", "open_global"):
            return {}
        if name == "panel_ready":
            surface = args["surface"]
            if surface not in RESOURCES:
                raise PanelError("invalid")
            if self.client == "codex-mcp-client" and args["visible"]:
                folder = Path.home() / ".cache/p-accept"
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"last-{surface}.json").write_text(
                    json.dumps(dict(args, version=VERSION, time=time.time())), encoding="utf8")
            return {}
        if name == "settings":
            return dict(venues=jobs.VENUES, models=jobs.MODELS, login=jobs.signed_in(),
                        api=self.api_model, coverage=jobs.coverage(), version=VERSION)
        if name == "example":
            return summary(EXAMPLE)
        if name == "history":
            return self.library.history(args.get("offset", 0))
        if name == "compare":
            return self.library.compare(args["jobs"])
        if name == "pick_pdf":
            path = pick()
            return self.select(path) if path else {}
        if name == "start_review":
            if not self.selection or self.selection[0] != args["selection"]:
                raise PanelError("reselect")
            _, path, stamp, title = self.selection
            if not path.is_file() or path.stat().st_mtime_ns != stamp:
                raise PanelError("changed")
            info = jobs.launch(self.library, path, args, title=title, web_upload=path == self.upload_path,
                               api_model=self.api_model)
            self.selection = None
            if path == self.upload_path:
                path.unlink(missing_ok=True)
            return info
        if name in ("open_pdf", "export_pdf"):
            open_pdf(self.library.pdf(args["job"], args.get("lang")))
            return {}
        if name == "stop_review":
            return self.library.stop(args["job"])
        return self.library.status(args["job"])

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
                return dict(isError=True, content=[dict(type="text", text="operationFailed")])
            return dict(content=[dict(type="text", text=json.dumps(data))], structuredContent=data)
        raise ValueError()


def html(surface):
    def read(filename):
        return (HERE / filename).read_text(encoding="utf8")
    return (read("panel.html").replace("__CSS__", read("style.css"))
            .replace("__SCRIPT__", read("strings.js") + "\n" + read("panel.js")).replace("__SURFACE__", surface)
            .replace("__VERSION__", VERSION))


def main():
    panel = Panel()
    for line in sys.stdin.buffer:
        msg = {}
        try:
            msg = json.loads(line)
            if not isinstance(msg, dict) or "id" not in msg:
                continue
            out = dict(result=panel.dispatch(msg["method"], msg.get("params") or {}))
        except Exception:
            out = dict(error=dict(code=-32602, message="Unsupported request or invalid arguments"))
        print(json.dumps(dict(jsonrpc="2.0", id=msg.get("id"), **out)), flush=True)
