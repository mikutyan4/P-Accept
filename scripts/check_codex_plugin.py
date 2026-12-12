"""Confirm a new Codex session can open the installed panel. No turn or inference."""
from itertools import count
import json
from pathlib import Path
import subprocess
from threading import Timer


def check(proc):
    ids = count(1)

    def send(payload):
        print(json.dumps(dict(jsonrpc="2.0", **payload)), file=proc.stdin, flush=True)

    def rpc(method, **params):
        uid = next(ids)
        send(dict(id=uid, method=method, params=params))
        for line in proc.stdout:
            response = json.loads(line)
            if response.get("id") != uid or "method" in response:
                continue
            if "error" in response:
                raise RuntimeError(response["error"]["message"])
            return response["result"]
        raise RuntimeError("Codex app-server closed or timed out.")

    rpc("initialize", clientInfo=dict(name="p_accept_check", version="1"),
        capabilities=dict(experimentalApi=True))
    send(dict(method="initialized", params={}))
    session = rpc("thread/start", cwd=str(Path.cwd()), ephemeral=True,
                  approvalPolicy="never", sandbox="read-only")["thread"]["id"]
    config = dict(threadId=session, server="p-accept")
    status = rpc("mcpServerStatus/list", threadId=session, serverName="p-accept")
    app = next((s for s in status["data"] if s["name"] == "p-accept"), None)
    if not app:
        raise RuntimeError("P-Accept was not found. Run scripts/install_codex_plugin.py first.")
    for kind in ("thread", "global"):
        tool = "open_" + kind
        uri = app["tools"][tool]["_meta"]["ui"]["resourceUri"]
        result = rpc("mcpServer/tool/call", **config, tool=tool, arguments={})
        page = rpc("mcpServer/resource/read", **config, uri=uri)
        if result.get("isError") or f'surface = "{kind}"' not in page["contents"][0]["text"]:
            raise RuntimeError("Unable to load " + kind)
        print("Loaded", uri)
    data = rpc("mcpServer/tool/call", **config, tool="example", arguments={})
    example = json.loads(data["content"][0]["text"])
    print(f"Kinetix adjusted probability {example['adjusted']:.1%}")
    print("Transport OK. Verify the visible tab in the desktop app separately.")


def main():
    with subprocess.Popen(["codex", "app-server", "--listen", "stdio://"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, encoding="utf8") as proc:
        timer = Timer(60, proc.kill)
        timer.start()
        try:
            check(proc)
        finally:
            proc.stdin.close()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
            timer.cancel()


if __name__ == "__main__":
    main()
