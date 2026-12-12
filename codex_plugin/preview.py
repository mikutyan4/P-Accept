"""Temporary, token-protected loopback host for the same panel in a browser."""
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import json
import secrets
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from server import Panel, PanelError, html

TOKEN = secrets.token_urlsafe(32)
app = Panel("local-browser-panel")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(5)

    def valid(self):
        return self.headers.get("Host") == address and self.path == "/" + TOKEN

    def reply(self, mime, data):
        payload = data.encode("utf8")
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if not self.valid():
            return self.send_error(404)
        self.reply("text/html", html("preview"))

    def do_POST(self):
        if (not self.valid() or self.headers.get("Origin") != "http://" + address
                or self.headers.get("X-Panel") != "1"):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.headers.get("Content-Type") == "application/pdf":
                if not 0 < size <= 64 * 1024 * 1024 or (app.review and app.review.state["status"] == "running"):
                    return self.send_error(400)
                payload = self.rfile.read(size)
                if len(payload) != size or b"%PDF-" not in payload[:1024]:
                    return self.send_error(400)
                path = Path(temp) / "manuscript.pdf"
                path.write_bytes(payload)
                return self.reply("application/json", json.dumps(app.select(path)))
            if not 0 < size <= 2048:
                raise ValueError()
            params = json.loads(self.rfile.read(size))
            if not isinstance(params, dict) or params.get("name") in ("open_global", "open_thread", "pick_pdf"):
                raise ValueError()
            self.reply("application/json", json.dumps(app.dispatch("tools/call", params)))
        except (ValueError, TypeError, KeyError, PanelError):
            self.send_error(400)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="p-accept-") as temp, HTTPServer(("127.0.0.1", 0), Handler) as http:
        address = "127.0.0.1:" + str(http.server_port)
        print("http://" + address + "/" + TOKEN, flush=True)
        http.timeout = 2
        deadline = time.monotonic() + 1800
        while time.monotonic() < deadline:
            http.handle_request()
            if app.review and app.review.state["status"] == "running":
                deadline = time.monotonic() + 1800
