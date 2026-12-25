"""Service facade.

The tools import `kb_mcp.services` and call one name; this module decides what
that name is. It exists so the tool layer never imports an adapter module
directly — that import is what would let a tool bypass validation.
"""
from __future__ import annotations

from kb_mcp.services.chunks import (
    get_chunk_vectors,
    get_chunks,
    get_documents,
    search_chunks,
    search_entities,
    search_relationships,
)
from kb_mcp.services.graph import (
    get_edge_degrees,
    get_edges,
    get_node_degrees,
    get_node_edges,
    get_nodes,
)
from kb_mcp.services.health import describe, health, preflight

__all__ = [
    "describe",
    "get_chunk_vectors",
    "get_chunks",
    "get_documents",
    "get_edge_degrees",
    "get_edges",
    "get_node_degrees",
    "get_node_edges",
    "get_nodes",
    "health",
    "preflight",
    "search_chunks",
    "search_entities",
    "search_relationships",
]
