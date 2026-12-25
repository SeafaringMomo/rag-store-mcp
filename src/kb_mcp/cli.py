"""`kb-mcp` command line.

Two verbs worth having: `serve` (the service) and `check` (the startup
preflight, without starting). `check` exists because the preflight's failure
modes — wrong label, wrong dimension, missing collection — are configuration
questions, and answering them should not require launching a server, finding a
port and pointing a client at it.
"""
from __future__ import annotations

import argparse
import logging
import sys

from kb_mcp import __version__
from kb_mcp.config import Settings, load_settings
from kb_mcp.container import build_container
from kb_mcp.services import preflight


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def _check(settings: Settings) -> int:
    """Run the preflight; print every problem and return an exit code."""
    container = build_container(settings)
    try:
        problems = preflight(container)
        # The label is printed even on success: "which label did it pick" is
        # the first question when a graph tool comes back empty.
        print(f"neo4j label: {container.neo4j.label_raw} "
              f"(source: {container.neo4j.label_source})")
        for kind, name in settings.collections.items():
            info = container.milvus.describe(kind)
            print(f"milvus {kind}: {name} dim={info['dimension']} "
                  f"metric={info['metric']} state={info['load_state']}")
    finally:
        container.close()
    if problems:
        print("\npreflight problems:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("\npreflight ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kb-mcp", description=__doc__)
    parser.add_argument("--version", action="version", version=f"kb-mcp {__version__}")
    sub = parser.add_subparsers(dest="command")

    serve = sub.add_parser("serve", help="start the MCP server (default)")
    serve.add_argument("--transport", choices=("streamable-http", "stdio"),
                       help="override KB_TRANSPORT")
    serve.add_argument("--host", help="override KB_HTTP_HOST")
    serve.add_argument("--port", type=int, help="override KB_HTTP_PORT")
    serve.add_argument("--skip-preflight", action="store_true",
                       help="start even if the preflight fails")

    sub.add_parser("check", help="run the startup preflight and exit")

    args = parser.parse_args(argv)
    settings = load_settings()
    # A CLI flag must win over the environment, so the overrides are applied
    # with `model_copy` — assigning to a pydantic model field would bypass
    # validation for the ones that have validators.
    updates = {}
    if getattr(args, "transport", None):
        updates["transport"] = args.transport
    if getattr(args, "host", None):
        updates["http_host"] = args.host
    if getattr(args, "port", None):
        updates["http_port"] = args.port
    if updates:
        settings = settings.model_copy(update=updates)

    _configure_logging(settings.log_level)

    if args.command == "check":
        return _check(settings)

    from kb_mcp.server import run

    container = build_container(settings)
    problems = preflight(container)
    for problem in problems:
        logging.getLogger("kb_mcp").error("preflight: %s", problem)
    if problems and settings.strict_startup and not getattr(args, "skip_preflight", False):
        # Refusing to start is the point of strict mode: a service that starts
        # with a 0-dimension collection answers every query with an empty list.
        container.close()
        logging.getLogger("kb_mcp").error(
            "refusing to start (KB_STRICT_STARTUP=true); "
            "fix the problems above or pass --skip-preflight")
        return 1
    try:
        run(container)
    finally:
        container.close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
