"""Server assembly: build the MCP server, run the preflight, pick a transport.

Nothing in this module is required to *understand* the contract; it is the
wiring that must be right once. The pieces that are easy to get wrong:

* **Stateless HTTP.** The spec's callers fan out many concurrent tool calls
  per question and never continue a conversation, so per-session state buys
  nothing and costs a horizontally-scaled deployment its ability to answer on
  any replica.
* **The DNS-rebinding allowlist is explicit.** The SDK auto-allows loopback;
  a LAN deployment or a reverse proxy must name its host or every request is
  answered 421, which looks like a broken client.
"""
from __future__ import annotations

import logging

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

from kb_mcp import __version__
from kb_mcp.config import SCHEMA_VERSION, Settings
from kb_mcp.container import Container, build_container
from kb_mcp.strict_args import StrictArgumentsMiddleware
from kb_mcp.tools import TOOL_ARGUMENTS, register

logger = logging.getLogger(__name__)

INSTRUCTIONS = """\
Read-only knowledge base. You generate the query embedding yourself
(bge-m3, 1024 dimensions, COSINE) and pass it as `vector`; this service never
embeds text.

Typical flow: fan out kb_search_chunks, kb_search_entities and
kb_search_relationships in parallel; for graph hits call kb_get_nodes and
kb_get_node_edges, then kb_get_edges for relation details; rank the union of
candidate chunk ids with kb_get_chunk_vectors, then fetch the chosen text with
kb_get_chunks. Call kb_describe once at startup to confirm the embedding
contract, and read kb_health's `status` before treating empty results as "no
match".

Every tool answers with the same envelope: {schema_version, request_id, ok,
data, error}. Check `ok` first; `error.code` is one of INVALID_ARGUMENT,
DIMENSION_MISMATCH, NOT_FOUND, TIMEOUT, UNAVAILABLE, INTERNAL, and only
TIMEOUT/UNAVAILABLE are worth retrying.
"""


def build_server(container: Container) -> MCPServer:
    settings = container.settings
    server = MCPServer(
        name="kb-mcp",
        title="External knowledge base (read-only)",
        description="Milvus chunk/entity/relationship vectors plus the Neo4j graph.",
        instructions=INSTRUCTIONS,
        version=__version__,
        # The SDK ignores undeclared arguments silently; this turns a typo
        # into a protocol error the caller can see. See strict_args.py.
        middleware=[StrictArgumentsMiddleware(TOOL_ARGUMENTS)],
    )
    register(server, container)
    logger.info("kb-mcp %s ready schema=%s dimension=%d transport=%s",
                __version__, SCHEMA_VERSION, settings.dimension, settings.transport)
    return server


def transport_security(settings: Settings) -> TransportSecuritySettings:
    """Allowed Host/Origin values for the streamable-HTTP endpoint.

    The SDK's defaults only allow loopback. Binding anywhere else without
    adding the host here makes every request fail with 421 Invalid Host
    header — a failure mode that looks like a network problem, so the
    configured value is logged at startup.
    """
    hosts = list(settings.allowed_hosts)
    # `host:port` entries are compared verbatim by the SDK; a deployment that
    # sets only a bare host would otherwise reject every real request.
    hosts.extend(f"{settings.http_host}:*" for _ in (0,) if settings.http_host)
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=list(dict.fromkeys(hosts)),
        allowed_origins=["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"],
    )


def run(container: Container) -> None:  # pragma: no cover - process entry point
    settings = container.settings
    server = build_server(container)
    if settings.transport == "stdio":
        server.run("stdio")
        return
    security = transport_security(settings)
    logger.info("allowed hosts: %s", security.allowed_hosts)
    server.run(
        "streamable-http",
        host=settings.http_host,
        port=settings.http_port,
        streamable_http_path=settings.http_path,
        # JSON responses instead of SSE: every contract tool is request/response
        # and a caller awaiting a stream for a 20 ms answer only adds latency.
        json_response=True,
        stateless_http=True,
        max_request_body_size=2 * 1024 * 1024,
        transport_security=security,
    )


def make_container(settings: Settings) -> Container:
    """Factory used by the CLI and by tests that want the real adapters."""
    return build_container(settings)
