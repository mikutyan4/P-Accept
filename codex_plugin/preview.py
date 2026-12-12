"""Temporary loopback preview for a browser in a Codex tab."""
from p_accept.app.web import main

if __name__ == "__main__":
    raise SystemExit(main(["--no-open"], preview=True))
