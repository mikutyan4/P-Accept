"""Standalone, same-origin loopback host for the review panel."""
from __future__ import annotations

import argparse
from http.server import HTTPServer, BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import time
from urllib.parse import unquote
import webbrowser

from . import add_options, jobs
from .library import Library, PanelError
from .panel import Panel, html

MAX_UPLOAD = 64 * 1024 * 1024
ALLOWED = {"settings", "history", "review_status", "compare", "example", "start_review", "stop_review"}


class LocalServer(HTTPServer):
    def __init__(self, upload: Path, *, api_model=None, library=None, preview=False):
        super().__init__(("127.0.0.1", 0), Handler)
        self.address = "127.0.0.1:" + str(self.server_port)
        self.path = "/" + secrets.token_urlsafe(32)
        self.origin_url = "http://" + self.address
        self.url = self.origin_url + self.path
        self.timeout = 1
        self.page = html("preview" if preview else "web").encode("utf8")
        self.app = Panel(library=library or Library(), api_model=api_model, upload_path=upload)
        self.last_visit = time.monotonic()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def valid(self):
        return self.headers.get("Host") == self.server.address and self.path == self.server.path

    def reply(self, mime, data):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; "
                         "base-uri 'none'; form-action 'none'")
        if mime == "application/pdf":
            self.send_header("Content-Disposition", 'attachment; filename="P-Accept.pdf"')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.valid():
            return self.send_error(404)
        self.reply("text/html; charset=utf-8", self.server.page)

    def do_POST(self):
        if (not self.valid() or self.headers.get("Origin") != self.server.origin_url
                or self.headers.get("X-Panel") != "1"):
            return self.send_error(403)
        app = self.server.app
        self.server.last_visit = time.monotonic()
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.headers.get("Content-Type") == "application/pdf":
                if not 0 < size <= MAX_UPLOAD:
                    return self.send_error(413)
                payload = self.rfile.read(size)
                if len(payload) != size or b"%PDF-" not in payload[:1024]:
                    return self.send_error(400)
                title = unquote(self.headers.get("X-Filename", "manuscript.pdf"))
                title = title.replace("\\", "/").rsplit("/", 1)[-1][:255]
                if not title.lower().endswith(".pdf") or any(ord(c) < 32 for c in title):
                    return self.send_error(400)
                temp = app.upload_path.with_suffix(".part")
                temp.write_bytes(payload)
                temp.replace(app.upload_path)
                result = app.select(app.upload_path, title)
            else:
                if not 0 < size <= 4096 or self.headers.get_content_type() != "application/json":
                    return self.send_error(400)
                params = json.loads(self.rfile.read(size))
                if not isinstance(params, dict):
                    return self.send_error(400)
                name, args = params["name"], params.get("arguments", {})
                if name == "download":
                    pdf = app.library.pdf(args["job"], args.get("lang"))
                    return self.reply("application/pdf", pdf.read_bytes())
                if name not in ALLOWED:
                    return self.send_error(400)
                result = app.dispatch("tools/call", params)
            self.reply("application/json", json.dumps(result).encode("utf8"))
        except (ValueError, TypeError, KeyError, PanelError, OSError):
            self.send_error(400)


def serve(args, *, preview=False):
    if args.api_model:
        try:
            key = jobs.api_key_name(args.api_model)
        except PanelError:
            print("Use openai:MODEL, gemini:MODEL or openrouter:MODEL.", file=sys.stderr)
            return 2
        if not os.environ.get(key):
            print(f"Set {key} in the server environment first.", file=sys.stderr)
            return 2
    with tempfile.TemporaryDirectory(prefix="p-accept-") as folder:
        with LocalServer(Path(folder) / "manuscript.pdf", api_model=args.api_model, preview=preview) as http:
            print(http.url, flush=True)
            if not args.no_open:
                webbrowser.open(http.url)
            try:
                while not preview or time.monotonic() - http.last_visit < 1800:
                    http.handle_request()
            except KeyboardInterrupt:
                pass
    return 0


def main(argv=None, *, preview=False):
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    return serve(parser.parse_args(argv), preview=preview)


if __name__ == "__main__":
    sys.exit(main())
