"""Optional worker progress stream. Never include titles, paths or model output."""
import os
import sys
import threading

_lock = threading.Lock()
PREFIX = "P_ACCEPT_EVENT "


def progress(event: str) -> None:
    if os.environ.get("P_ACCEPT_PROGRESS") == "1":
        with _lock:
            sys.stderr.write(PREFIX + event + "\n")
            sys.stderr.flush()
