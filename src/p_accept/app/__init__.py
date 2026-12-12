"""Shared review service for the Codex MCP app and the loopback web UI."""


def add_options(parser):
    parser.add_argument("--no-open", action="store_true", help="Print a private URL without opening a browser")
    parser.add_argument("--api-model", help="Optional provider:model, using an environment key on this host")


def serve_web(args):
    # The standalone evaluation CLI should work without loading any UI resources.
    from .web import serve
    return serve(args)
