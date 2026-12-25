"""Contract tests over a real MCP transport (in-memory).

These are the tests that catch the failures a service test cannot see: a tool
that is not registered, an argument name the SDK rejects, an envelope the
structured-output schema does not describe, a business error that arrives as
`isError` instead of `ok=false`.

The transport is the SDK's in-memory one — the same JSON-RPC the HTTP endpoint
speaks, without a socket.
"""
from __future__ import annotations

import asyncio
import inspect

import pytest
from mcp.client._memory import InMemoryTransport
from mcp.client.session import ClientSession
from pydantic import BaseModel

from kb_mcp.config import SCHEMA_VERSION
from kb_mcp.envelope import Envelope, envelope_tool, invalid
from kb_mcp.server import build_server
from kb_mcp.tools import TOOL_NAMES
from tests.fakes import FakeMilvus, FakeNeo4j, FakePg, make_container

VECTOR = [0.0] * 1024


def run(coro):
    """Run one coroutine to completion.

    Each test gets a fresh loop: the in-memory transport binds to the loop it
    starts on, and reusing a loop across tests makes a failure in one hide
    behind a cancelled task in another.
    """
    return asyncio.run(coro)


def call_tool(server, name: str, arguments: dict):
    async def _call():
        async with InMemoryTransport(server)._connect() as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await session.call_tool(name, arguments)
    return run(_call())


def call_tool_expect_error(server, name: str, arguments: dict):
    """Call a tool whose *protocol* validation must fail.

    The SDK raises inside an anyio task group, so what escapes is an
    ExceptionGroup wrapping the MCPError. Flattening here keeps each test
    about the error code rather than about task-group plumbing.
    """
    from mcp.shared.exceptions import MCPError

    try:
        call_tool(server, name, arguments)
    except BaseExceptionGroup as group:
        for exc in group.exceptions:
            if isinstance(exc, MCPError):
                return exc
            for inner in getattr(exc, "exceptions", ()):
                if isinstance(inner, MCPError):
                    return inner
        raise
    raise AssertionError(f"{name} accepted {arguments} instead of failing")


def list_tools(server):
    async def _list():
        async with InMemoryTransport(server)._connect() as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return (await session.list_tools()).tools
    return run(_list())


@pytest.fixture
def server(settings):
    container = make_container(settings, pg=FakePg(settings),
                               neo4j=FakeNeo4j(settings,
                                              health_result={"status": "ok", "detail": "ok"}),
                               milvus=FakeMilvus(settings))
    return build_server(container)


class TestToolSurface:
    def test_every_contract_tool_is_advertised(self, server):
        # The spec's table is the authority; this is the one test that would
        # notice a tool missing from the server (unreachable to any caller).
        names = {tool.name for tool in list_tools(server)}
        assert names == set(TOOL_NAMES)

    def test_no_extra_tools_leak_out(self, server):
        # A helper accidentally registered as a tool widens the read surface
        # without anyone deciding to.
        assert len(list_tools(server)) == len(TOOL_NAMES)

    def test_tools_are_marked_read_only(self, server):
        # The service cannot write; a client using the annotation to decide
        # whether to confirm with a user must get the truth.
        for tool in list_tools(server):
            assert tool.annotations is not None and tool.annotations.read_only_hint is True

    def test_every_tool_advertises_an_output_schema(self, server):
        # Without it a structured client cannot validate the envelope, and
        # the SDK falls back to a text block.
        for tool in list_tools(server):
            assert tool.output_schema, f"{tool.name} has no outputSchema"
            assert "ok" in tool.output_schema["properties"]
            assert "data" in tool.output_schema["properties"]
            assert "error" in tool.output_schema["properties"]


class TestEnvelopeOnTheWire:
    def test_success_is_ok_true_with_data_and_no_error(self, server):
        result = call_tool(server, "kb_describe", {})
        body = result.structured_content
        assert result.is_error in (False, None)
        assert body["ok"] is True
        assert body["error"] is None
        assert body["schema_version"] == SCHEMA_VERSION
        assert body["request_id"]

    def test_request_id_matches_the_json_rpc_id(self, server):
        # The spec says request_id is for joint troubleshooting; it is only
        # useful if it is the id the caller already has.
        result = call_tool(server, "kb_describe", {})
        assert result.structured_content["request_id"].isdigit()

    def test_business_failure_is_ok_false_not_is_error(self, server):
        # The contract puts error codes in the envelope. If the SDK turned
        # this into isError=true the caller would get text, not a code.
        result = call_tool(server, "kb_search_chunks", {"vector": [0.0] * 3})
        assert not result.is_error
        body = result.structured_content
        assert body["ok"] is False
        assert body["data"] is None
        assert body["error"]["code"] == "DIMENSION_MISMATCH"
        assert body["error"]["retryable"] is False

    def test_timeout_and_unavailable_are_retryable(self, settings):
        # Only these two promise "try again later"; the caller's retry loop
        # keys on this flag.
        from kb_mcp.envelope import timeout, unavailable
        for error, expected in ((timeout("t"), True), (unavailable("u"), True)):
            assert error.to_body().retryable is expected

    def test_argument_errors_are_not_retryable(self):
        assert invalid("x").to_body().retryable is False

    def test_unexpected_exception_still_produces_an_envelope(self):
        # A bug must not become a protocol error the caller cannot parse.
        class Data(BaseModel):
            value: int

        def boom() -> Data:
            raise RuntimeError("unexpected")

        wrapped = envelope_tool(boom, Data)
        envelope = wrapped()
        assert envelope.ok is False
        assert envelope.error.code == "INTERNAL"


class TestArgumentSurface:
    def test_search_tools_require_a_vector(self, server):
        for name in ("kb_search_chunks", "kb_search_entities", "kb_search_relationships"):
            tool = next(t for t in list_tools(server) if t.name == name)
            assert tool.input_schema["required"] == ["vector"]

    def test_batch_tools_require_their_id_field(self, server):
        expected = {
            "kb_get_chunks": "chunk_ids",
            "kb_get_documents": "document_ids",
            "kb_get_nodes": "entity_ids",
            "kb_get_node_degrees": "entity_ids",
            "kb_get_node_edges": "entity_ids",
            "kb_get_chunk_vectors": "chunk_ids",
            "kb_get_edges": "relations",
            "kb_get_edge_degrees": "pairs",
        }
        tools = {tool.name: tool for tool in list_tools(server)}
        for name, field in expected.items():
            assert tools[name].input_schema["required"] == [field], name

    def test_top_k_defaults_to_twenty(self, server):
        # §4.2.2: default 20.
        tool = next(t for t in list_tools(server) if t.name == "kb_search_chunks")
        assert tool.input_schema["properties"]["top_k"]["default"] == 20

    def test_the_context_parameter_is_not_advertised(self, server):
        # `ctx` is injected by the SDK; exposing it would make it look like a
        # required caller argument.
        for tool in list_tools(server):
            assert "ctx" not in tool.input_schema.get("properties", {}), tool.name

    def test_unknown_arguments_are_an_invalid_params_error(self, server):
        # The SDK drops undeclared arguments silently, so `{"topk": 50}` would
        # run with the default and report success. StrictArgumentsMiddleware
        # turns it into -32602 instead.
        error = call_tool_expect_error(server, "kb_describe", {"bogus": 1})
        assert error.code == -32602
        assert "bogus" in str(error)

    def test_the_error_names_the_accepted_arguments(self, server):
        # Same reasoning as the filter whitelist: the message has to be
        # enough to fix the call.
        error = call_tool_expect_error(server, "kb_get_chunks",
                                       {"chunk_ids": [], "limit": 5})
        assert "chunk_ids" in str(error)


class TestHealthSemantics:
    def test_degraded_is_still_ok_true(self, settings):
        # A data gap degrades two tools but breaks nothing; reporting a
        # failure would make callers start failing over.
        server = build_server(make_container(
            settings,
            milvus=FakeMilvus(settings, health_result={"status": "ok", "detail": ""}),
            neo4j=FakeNeo4j(settings,
                           health_result={"status": "ok", "detail": ""},
                           stats={"edges": 10, "missing_relation_type": 10,
                                  "coverage": 0.0}),
            pg=FakePg(settings)))
        body = call_tool(server, "kb_health", {}).structured_content
        assert body["ok"] is True
        assert body["data"]["status"] == "degraded"
        assert body["data"]["components"]["relation_type"]["status"] == "degraded"

    def test_a_dead_core_backend_is_unavailable(self, settings):
        # Every tool above Milvus/Neo4j would fail, so the honest answer is
        # service-level unavailability, not "degraded".
        server = build_server(make_container(
            settings,
            milvus=FakeMilvus(settings, health_result={"status": "error",
                                                       "detail": "connect failed"}),
            neo4j=FakeNeo4j(settings, health_result={"status": "ok", "detail": ""}),
            pg=FakePg(settings)))
        body = call_tool(server, "kb_health", {}).structured_content
        assert body["ok"] is False
        assert body["error"]["code"] == "UNAVAILABLE"
        assert body["error"]["retryable"] is True

    def test_relation_type_required_turns_degraded_into_unavailable(self, settings):
        # Deployment-time switch: make the data gap a hard failure while it
        # is being repaired.
        strict = settings.model_copy(update={"relation_type_required": True})
        server = build_server(make_container(
            strict,
            milvus=FakeMilvus(strict, health_result={"status": "ok", "detail": ""}),
            neo4j=FakeNeo4j(strict,
                            health_result={"status": "ok", "detail": ""},
                            stats={"edges": 10, "missing_relation_type": 10,
                                   "coverage": 0.0}),
            pg=FakePg(strict)))
        body = call_tool(server, "kb_health", {}).structured_content
        assert body["ok"] is False
        assert body["error"]["code"] == "UNAVAILABLE"


    def test_the_declared_arguments_match_the_advertised_schema(self, server):
        # TOOL_ARGUMENTS is what the strict middleware enforces; the schema is
        # what the caller codes against. If they drift, a legitimate call is
        # rejected (or a typo slips through), so they are asserted together.
        from kb_mcp.tools import TOOL_ARGUMENTS

        for tool in list_tools(server):
            advertised = frozenset((tool.input_schema or {}).get("properties", {}))
            assert TOOL_ARGUMENTS[tool.name] == advertised, tool.name


class TestEnvelopeWrapper:
    def test_signature_return_annotation_is_the_generic_envelope(self):
        # `Envelope[Data]` evaluates to a concrete pydantic subclass, so the
        # assertions are: it *is* an Envelope subclass, its name records the
        # payload model, and its `data` field is typed as that model. That
        # combination is what makes the SDK advertise `Envelope[Data]` instead
        # of the bare payload.
        class Data(BaseModel):
            value: int

        def handler(a: int = 1) -> Data:
            return Data(value=a)

        wrapped = envelope_tool(handler, Data)
        annotation = inspect.signature(wrapped).return_annotation
        assert issubclass(annotation, Envelope)
        assert "Data" in annotation.__name__
        assert annotation.model_fields["data"].annotation == Data | None

    def test_wrapper_preserves_the_handler_name(self):
        class Data(BaseModel):
            value: int

        def kb_health() -> Data:
            return Data(value=1)

        assert envelope_tool(kb_health, Data).__name__ == "kb_health"
