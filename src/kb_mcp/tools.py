"""Tool registration: the 13 contract tools and nowhere else.

Every tool is a thin function whose whole job is to accept the contract's
argument names, forward to a service, and be wrapped in the envelope. Keeping
the registration in one module makes the surface auditable at a glance and
lets the contract test assert the exact tool list.

Sync functions on purpose: the SDK runs them on a worker thread
(`anyio.to_thread`), which is what lets a slow Neo4j traversal and a Milvus
search proceed concurrently — the spec's callers fan these out per question.
"""
from __future__ import annotations

import logging
from typing import Any

from mcp.server.mcpserver import MCPServer, Context
from mcp_types import ToolAnnotations

from kb_mcp import services
from kb_mcp.container import Container
from kb_mcp.envelope import envelope_tool
from kb_mcp.models import (
    ChunkListData,
    ChunkSearchData,
    ChunkVectorsData,
    DescribeData,
    DocumentListData,
    EdgeDegreesData,
    EdgeListData,
    EntitySearchData,
    HealthData,
    NodeDegreesData,
    NodeEdgesData,
    NodeListData,
    RelationSearchData,
)

logger = logging.getLogger(__name__)

READ_ONLY = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)

#: Tool names in contract order. The contract test compares this list against
#: the server's advertised tools, so a typo or a forgotten registration is a
#: test failure rather than a runtime surprise for the caller.
TOOL_NAMES = (
    "kb_search_chunks",
    "kb_get_chunks",
    "kb_get_documents",
    "kb_health",
    "kb_search_entities",
    "kb_search_relationships",
    "kb_get_nodes",
    "kb_get_node_degrees",
    "kb_get_node_edges",
    "kb_get_edges",
    "kb_get_edge_degrees",
    "kb_describe",
    "kb_get_chunk_vectors",
)

#: Declared argument names per tool, used by the strict-arguments middleware.
#:
#: Written out rather than derived from the Python signatures because it is
#: also the reviewable list of "what a caller may send": the SDK would accept
#: an extra argument silently, and the contract is the only authority on the
#: accepted set.
TOOL_ARGUMENTS: dict[str, frozenset[str]] = {
    "kb_search_chunks": frozenset({"vector", "query", "top_k", "filters"}),
    "kb_get_chunks": frozenset({"chunk_ids"}),
    "kb_get_documents": frozenset({"document_ids"}),
    "kb_health": frozenset(),
    "kb_search_entities": frozenset({"vector", "query", "top_k", "filters"}),
    "kb_search_relationships": frozenset({"vector", "query", "top_k", "filters"}),
    "kb_get_nodes": frozenset({"entity_ids"}),
    "kb_get_node_degrees": frozenset({"entity_ids"}),
    "kb_get_node_edges": frozenset({"entity_ids"}),
    "kb_get_edges": frozenset({"relations"}),
    "kb_get_edge_degrees": frozenset({"pairs"}),
    "kb_describe": frozenset(),
    "kb_get_chunk_vectors": frozenset({"chunk_ids"}),
}


def register(server: MCPServer, container: Container) -> None:
    """Register every tool on `server`, bound to `container`.

    Each handler is defined inline so the container is closed over rather than
    looked up from a global — that is what lets a test build a server over
    fake adapters.
    """
    settings = container.settings

    # ------------------------------------------------------------ chunks
    def kb_search_chunks(ctx: Context, vector: list[float], top_k: int = 20,
                         filters: dict[str, Any] | None = None,
                         query: str = "") -> ChunkSearchData:
        """Search document chunks by query embedding.

        `vector` is the caller's bge-m3 (1024-dim, COSINE) embedding; this
        service never embeds. `query` is recorded for auditing only and is not
        re-embedded. Each hit carries `id` (a chunk_id usable with
        kb_get_chunks), `score` (higher is closer) and `metadata.content`.
        """
        return services.search_chunks(container, vector=vector, top_k=top_k,
                                      filters=filters, query=query)

    server.add_tool(envelope_tool(kb_search_chunks, ChunkSearchData),
                    name="kb_search_chunks", annotations=READ_ONLY)

    def kb_get_chunks(ctx: Context, chunk_ids: list[str]) -> ChunkListData:
        """Fetch chunk text and metadata by chunk_id.

        Missing ids are omitted, not an error. `chunk_order_index` comes from
        the document store when available and from the chunk id otherwise.
        """
        return services.get_chunks(container, chunk_ids=chunk_ids)

    server.add_tool(envelope_tool(kb_get_chunks, ChunkListData),
                    name="kb_get_chunks", annotations=READ_ONLY)

    def kb_get_documents(ctx: Context, document_ids: list[str]) -> DocumentListData:
        """Fetch document metadata (id and file_path) by document_id."""
        return services.get_documents(container, document_ids=document_ids)

    server.add_tool(envelope_tool(kb_get_documents, DocumentListData),
                    name="kb_get_documents", annotations=READ_ONLY)

    # ------------------------------------------------------------ health
    def kb_health(ctx: Context) -> HealthData:
        """Liveness and capability check for every backend.

        `status` is `ok` or `degraded`; a `data` gap (for example missing
        relation_type) degrades without failing, while an unreachable core
        backend returns `UNAVAILABLE`. `components` names the culprit.
        """
        return services.health(container)

    server.add_tool(envelope_tool(kb_health, HealthData),
                    name="kb_health", annotations=READ_ONLY)

    # ---------------------------------------------------------- entities
    def kb_search_entities(ctx: Context, vector: list[float], top_k: int = 20,
                           filters: dict[str, Any] | None = None,
                           query: str = "") -> EntitySearchData:
        """Search knowledge-graph entities by query embedding.

        `hits[].id` is the entity_id accepted by kb_get_nodes,
        kb_get_node_degrees and kb_get_node_edges.
        """
        return services.search_entities(container, vector=vector, top_k=top_k,
                                        filters=filters)

    server.add_tool(envelope_tool(kb_search_entities, EntitySearchData),
                    name="kb_search_entities", annotations=READ_ONLY)

    # --------------------------------------------------------- relations
    def kb_search_relationships(ctx: Context, vector: list[float], top_k: int = 20,
                                filters: dict[str, Any] | None = None,
                                query: str = "") -> RelationSearchData:
        """Search relationship embeddings.

        `hits[].metadata` carries `src_id`, `tgt_id` and `relation_type`; feed
        the first two plus the third to kb_get_edges for the full relation.
        """
        return services.search_relationships(container, vector=vector, top_k=top_k,
                                             filters=filters)

    server.add_tool(envelope_tool(kb_search_relationships, RelationSearchData),
                    name="kb_search_relationships", annotations=READ_ONLY)

    # -------------------------------------------------------------- graph
    def kb_get_nodes(ctx: Context, entity_ids: list[str]) -> NodeListData:
        """Fetch entity attributes (type, description, source chunks) by entity_id."""
        return services.get_nodes(container, entity_ids=entity_ids)

    server.add_tool(envelope_tool(kb_get_nodes, NodeListData),
                    name="kb_get_nodes", annotations=READ_ONLY)

    def kb_get_node_degrees(ctx: Context, entity_ids: list[str]) -> NodeDegreesData:
        """Incident-edge counts per entity, for ordering a graph expansion.

        Unknown entities read as 0, and every requested id is present.
        """
        return services.get_node_degrees(container, entity_ids=entity_ids)

    server.add_tool(envelope_tool(kb_get_node_degrees, NodeDegreesData),
                    name="kb_get_node_degrees", annotations=READ_ONLY)

    def kb_get_node_edges(ctx: Context, entity_ids: list[str]) -> NodeEdgesData:
        """Incident edge identities (in and out) per entity.

        Feed each `{src_id, tgt_id, relation_type}` to kb_get_edges. A node
        with no edges is present with an empty array.
        """
        return services.get_node_edges(container, entity_ids=entity_ids)

    server.add_tool(envelope_tool(kb_get_node_edges, NodeEdgesData),
                    name="kb_get_node_edges", annotations=READ_ONLY)

    def kb_get_edges(ctx: Context,
                     relations: list[dict[str, str]]) -> EdgeListData:
        """Fetch relationship attributes for `(src_id, tgt_id, relation_type)` keys.

        Missing keys are omitted. Several underlying edges for one key are
        merged: descriptions joined by newline, maximum weight, chunk ids
        unioned.
        """
        return services.get_edges(container, relations=relations)

    server.add_tool(envelope_tool(kb_get_edges, EdgeListData),
                    name="kb_get_edges", annotations=READ_ONLY)

    def kb_get_edge_degrees(ctx: Context, pairs: list[dict[str, str]]) -> EdgeDegreesData:
        """Edge weight ordering hint per `(src_id, tgt_id)` pair.

        `degree` is the sum of both endpoints' node degrees — not the number
        of edges between them.
        """
        return services.get_edge_degrees(container, pairs=pairs)

    server.add_tool(envelope_tool(kb_get_edge_degrees, EdgeDegreesData),
                    name="kb_get_edge_degrees", annotations=READ_ONLY)

    # ----------------------------------------------------------- describe
    def kb_describe(ctx: Context) -> DescribeData:
        """Report the embedding contract (model, dimension, metric) and filters.

        Callers compare `embedding_model`/`dimension`/`metric` against their
        own before trusting cross-source scores.
        """
        return services.describe(container)

    server.add_tool(envelope_tool(kb_describe, DescribeData),
                    name="kb_describe", annotations=READ_ONLY)

    # ------------------------------------------------------------ vectors
    def kb_get_chunk_vectors(ctx: Context, chunk_ids: list[str]) -> ChunkVectorsData:
        """Fetch stored chunk embeddings by chunk_id.

        Every existing id must be returned; a missing vector makes the caller
        fall back to frequency ranking. Vectors are rounded to
        `KB_VECTOR_PRECISION` significant digits, which does not change
        ranking.
        """
        return services.get_chunk_vectors(container, chunk_ids=chunk_ids)

    server.add_tool(envelope_tool(kb_get_chunk_vectors, ChunkVectorsData),
                    name="kb_get_chunk_vectors", annotations=READ_ONLY)

    logger.info("registered %d tools (max_ids=%d top_k_max=%d)",
                len(TOOL_NAMES), settings.max_ids, settings.top_k_max)
