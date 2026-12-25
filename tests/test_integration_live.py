"""Integration tests against the real backends.

Skipped unless `KB_IT=1`, because they need the deployed Milvus and Neo4j and
make no sense in CI. They assert the *contract* on real data rather than the
fixtures' shape — which is how a schema drift (a renamed column, a changed
label) gets caught before a caller sees it.

Run:

    KB_IT=1 .venv/bin/python -m pytest tests/test_integration_live.py -q
"""
from __future__ import annotations

import os

import pytest

from kb_mcp import services
from kb_mcp.container import build_container
from kb_mcp.envelope import KbError

pytestmark = pytest.mark.integration

if os.getenv("KB_IT") != "1":  # pragma: no cover - collection-time skip
    pytest.skip("set KB_IT=1 to run integration tests", allow_module_level=True)


@pytest.fixture(scope="module")
def container():
    # Real settings, read from `.env` / the environment exactly as the service
    # does — a test that builds its own would not notice a broken config.
    from kb_mcp.config import load_settings

    built = build_container(load_settings())
    yield built
    built.close()


@pytest.fixture(scope="module")
def sample_chunk(container) -> dict:
    rows = container.milvus.query("chunks", output_fields=("id", "vector", "full_doc_id"),
                                  limit=1)
    if not rows:
        pytest.skip("chunks collection is empty")
    return rows[0]


def test_health_reports_the_embedding_contract(container):
    health = services.health(container)
    assert health.status in {"ok", "degraded"}
    assert health.components["milvus"].status == "ok"


def test_describe_matches_the_spec(container):
    # §4.13: bge-m3 / 1024 / COSINE is what a caller checks before comparing
    # scores across sources.
    describe = services.describe(container)
    assert describe.embedding_model == "bge-m3"
    assert describe.dimension == 1024
    assert describe.metric.upper() == "COSINE"


def test_chunk_search_returns_usable_ids(container, sample_chunk):
    data = services.search_chunks(container, vector=sample_chunk["vector"], top_k=5)
    assert data.hits, "a self-similarity search must return at least its own chunk"
    # The self-match is the top hit with cosine similarity ~1.0; anything
    # else means score direction or metric is wrong.
    assert data.hits[0].id == sample_chunk["id"]
    assert data.hits[0].score > 0.99
    assert data.hits[0].metadata["content"]


def test_search_ids_resolve_through_get_chunks(container, sample_chunk):
    # §4.2: `hits[].id` must be a chunk_id kb_get_chunks accepts. A mismatch
    # here is invisible to a caller until it tries to fetch the text.
    data = services.search_chunks(container, vector=sample_chunk["vector"], top_k=3)
    ids = [hit.id for hit in data.hits]
    chunks = services.get_chunks(container, chunk_ids=ids)
    assert {chunk.chunk_id for chunk in chunks.chunks} == set(ids)
    assert all(chunk.document_id for chunk in chunks.chunks)


def test_entity_hits_resolve_through_get_nodes(container, sample_chunk):
    # §4.6: `hits[].id` is an entity_id (the name, not the vector hash).
    data = services.search_entities(container, vector=sample_chunk["vector"], top_k=3)
    if not data.hits:
        pytest.skip("entities collection is empty")
    nodes = services.get_nodes(container, entity_ids=[hit.id for hit in data.hits])
    assert {node.entity_id for node in nodes.nodes} == {hit.id for hit in data.hits}


def test_node_edges_feed_straight_into_get_edges(container, sample_chunk):
    # The chained path the caller actually walks: search → node → edges →
    # relation attributes. Each identity from kb_get_node_edges must be a key
    # kb_get_edges understands.
    entities = services.search_entities(container, vector=sample_chunk["vector"], top_k=1)
    if not entities.hits:
        pytest.skip("entities collection is empty")
    edges = services.get_node_edges(container, entity_ids=[entities.hits[0].id])
    identities = edges.edges[entities.hits[0].id]
    if not identities:
        pytest.skip("the entity has no edges")
    relations = services.get_edges(container, relations=identities)
    assert relations.edges, "incident edge identities must resolve through kb_get_edges"


def test_edge_degrees_are_endpoint_sums(container, sample_chunk):
    # §4.12: deg(src) + deg(tgt), not the edges between them. Cross-checked
    # against the node-degree tool rather than hard-coded.
    entities = services.search_entities(container, vector=sample_chunk["vector"], top_k=2)
    if len(entities.hits) < 2:
        pytest.skip("need two entities")
    src, tgt = entities.hits[0].id, entities.hits[1].id
    degrees = services.get_node_degrees(container, entity_ids=[src, tgt])
    edge_degrees = services.get_edge_degrees(container,
                                             pairs=[{"src_id": src, "tgt_id": tgt}])
    assert edge_degrees.degrees[0].degree == degrees.degrees[src] + degrees.degrees[tgt]


def test_chunk_vectors_come_back_complete(container, sample_chunk):
    # §4.14: a missing vector makes the caller fall back to frequency
    # ranking, silently diverging from our ordering.
    data = services.get_chunk_vectors(container, chunk_ids=[sample_chunk["id"]])
    vector = data.vectors.get(sample_chunk["id"])
    assert vector is not None, "an existing chunk must return its vector"
    assert len(vector) == 1024


def test_wrong_dimension_is_rejected_before_the_backend(container):
    with pytest.raises(KbError) as exc:
        services.search_chunks(container, vector=[0.0] * 10)
    assert exc.value.code == "DIMENSION_MISMATCH"


def test_unknown_filter_key_is_rejected(container, sample_chunk):
    with pytest.raises(KbError) as exc:
        services.search_chunks(container, vector=sample_chunk["vector"],
                               filters={"doc_type": "manual"})
    assert exc.value.code == "INVALID_ARGUMENT"


def test_document_lookup_finds_the_chunk_parent(container, sample_chunk):
    document_id = sample_chunk["full_doc_id"]
    documents = services.get_documents(container, document_ids=[document_id])
    assert documents.documents, "a chunk's parent document must be resolvable"
    assert documents.documents[0].document_id == document_id
