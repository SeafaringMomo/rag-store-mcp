"""Service-level contract tests over fake adapters.

These are where the spec's behavioural clauses are pinned: partial results,
merge rules, degree arithmetic, the sentinel. They run without any backend, so
a regression fails here in milliseconds instead of on a deployment.
"""
from __future__ import annotations

import pytest

from kb_mcp import services
from kb_mcp.envelope import KbError
from tests.fakes import FakeMilvus, FakeNeo4j, FakePg, make_container

VECTOR = [0.0] * 1024


# ------------------------------------------------------------------- chunks
class TestSearchChunks:
    def test_hits_carry_text_and_path_but_not_the_whole_chunk(self, settings):
        # §4.2: metadata needs content and file_path; document_id and
        # chunk_order_index belong to kb_get_chunks.
        milvus = FakeMilvus(settings, search_rows={"chunks": [{
            "id": "c1", "distance": 0.9,
            "entity": {"id": "c1", "content": "text", "file_path": "a.md",
                       "created_at": 1797923642, "full_doc_id": "d1"},
        }]})
        data = services.search_chunks(make_container(settings, milvus=milvus), vector=VECTOR)
        hit = data.hits[0]
        assert hit.id == "c1"
        assert hit.score == 0.9
        assert hit.metadata["content"] == "text"
        assert hit.metadata["file_path"] == "a.md"
        assert hit.metadata["created_at"] == "2026-12-22T15:14:02+08:00"
        assert "full_doc_id" not in hit.metadata

    def test_hits_are_sorted_by_score_descending(self, settings):
        # §3.1.4: hits are score-descending. The backend's order is not
        # trusted because a radius/filtered search can return ties.
        milvus = FakeMilvus(settings, search_rows={"chunks": [
            {"id": "low", "distance": 0.1, "entity": {"id": "low"}},
            {"id": "high", "distance": 0.9, "entity": {"id": "high"}},
            {"id": "mid", "distance": 0.5, "entity": {"id": "mid"}},
        ]})
        data = services.search_chunks(make_container(settings, milvus=milvus), vector=VECTOR)
        assert [hit.id for hit in data.hits] == ["high", "mid", "low"]

    def test_metric_and_dimension_are_reported(self, settings):
        # §4.2.2: the caller checks these before trusting cross-source scores.
        data = services.search_chunks(make_container(settings), vector=VECTOR)
        assert (data.metric, data.dimension) == ("COSINE", 1024)

    def test_wrong_dimension_is_dimension_mismatch(self, settings):
        # §2.4 names DIMENSION_MISMATCH for exactly this; INVALID_ARGUMENT
        # would send the caller to the wrong place.
        with pytest.raises(KbError) as exc:
            services.search_chunks(make_container(settings), vector=[0.0] * 10)
        assert exc.value.code == "DIMENSION_MISMATCH"
        assert exc.value.details == {"expected": 1024, "actual": 10}

    @pytest.mark.parametrize("value", [0, -1, 101])
    def test_top_k_out_of_range_is_rejected(self, settings, value):
        # §4.2.2: 1–100.
        with pytest.raises(KbError) as exc:
            services.search_chunks(make_container(settings), vector=VECTOR, top_k=value)
        assert exc.value.code == "INVALID_ARGUMENT"

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_non_finite_components_are_rejected(self, settings, bad):
        # §3.7: vectors must be finite. A NaN would compare false against
        # everything and quietly reorder the results.
        vector = [0.0] * 1024
        vector[3] = bad
        with pytest.raises(KbError) as exc:
            services.search_chunks(make_container(settings), vector=vector)
        assert exc.value.code == "INVALID_ARGUMENT"

    def test_filters_reach_the_backend_as_one_expression(self, settings):
        milvus = FakeMilvus(settings)
        services.search_chunks(make_container(settings, milvus=milvus), vector=VECTOR,
                               filters={"document_ids": ["d1"]})
        call = [c for c in milvus.calls if c[0] == "search"][0]
        assert call[1]["filter"] == 'full_doc_id in ["d1"]'


class TestGetChunks:
    def test_missing_ids_are_omitted_not_an_error(self, settings):
        # §4.3.2: a chunk_id that does not exist is left out, the call succeeds.
        milvus = FakeMilvus(settings, query_rows={"chunks": [
            {"id": "c1", "content": "t", "full_doc_id": "d1", "file_path": "a.md",
             "created_at": 1797923642}]})
        data = services.get_chunks(make_container(settings, milvus=milvus),
                                   chunk_ids=["c1", "missing"])
        assert [chunk.chunk_id for chunk in data.chunks] == ["c1"]

    def test_document_id_is_the_full_doc_id(self, settings):
        # §6.1: `full_doc_id` maps to `document_id`, and they must match the
        # ids kb_get_documents accepts.
        milvus = FakeMilvus(settings, query_rows={"chunks": [
            {"id": "c1", "full_doc_id": "d1", "content": "", "file_path": ""}]})
        data = services.get_chunks(make_container(settings, milvus=milvus), chunk_ids=["c1"])
        assert data.chunks[0].document_id == "d1"

    def test_order_index_prefers_the_document_store(self, settings):
        # §4.3: OpenGauss is the source of truth for the index.
        milvus = FakeMilvus(settings, query_rows={"chunks": [
            {"id": "d1-chunk-007", "full_doc_id": "d1"}]})
        pg = FakePg(settings, enabled=True, orders_map={"d1-chunk-007": 42})
        data = services.get_chunks(make_container(settings, milvus=milvus, pg=pg),
                                   chunk_ids=["d1-chunk-007"])
        assert data.chunks[0].chunk_order_index == 42

    def test_order_index_falls_back_to_the_id_suffix(self, settings):
        # Without OpenGauss the suffix is all there is; 7 is right, and
        # omitting it would lose information the caller can use.
        milvus = FakeMilvus(settings, query_rows={"chunks": [
            {"id": "d1-chunk-007", "full_doc_id": "d1"}]})
        data = services.get_chunks(make_container(settings, milvus=milvus),
                                   chunk_ids=["d1-chunk-007"])
        assert data.chunks[0].chunk_order_index == 7

    def test_an_unparseable_id_leaves_the_index_absent(self, settings):
        # Omitting is correct; 0 would claim "first chunk".
        milvus = FakeMilvus(settings, query_rows={"chunks": [
            {"id": "weird-id", "full_doc_id": "d1"}]})
        data = services.get_chunks(make_container(settings, milvus=milvus),
                                   chunk_ids=["weird-id"])
        assert data.chunks[0].chunk_order_index is None


class TestGetDocuments:
    def test_uses_the_document_store_when_configured(self, settings):
        pg = FakePg(settings, enabled=True,
                    documents_map={"d1": {"document_id": "d1", "file_path": "a.md"}})
        milvus = FakeMilvus(settings)
        data = services.get_documents(make_container(settings, milvus=milvus, pg=pg),
                                      document_ids=["d1"])
        assert data.documents[0].file_path == "a.md"
        assert not [c for c in milvus.calls if c[0] == "query"], \
            "milvus must not be consulted when the KV store answered"

    def test_derives_from_chunks_without_the_document_store(self, settings):
        # §5: with no OpenGauss the document set comes from Milvus chunks.
        milvus = FakeMilvus(settings, query_rows={"chunks": [
            {"id": "d1-chunk-000", "full_doc_id": "d1", "file_path": "a.md"}]})
        container = make_container(settings, milvus=milvus, pg=FakePg(settings))
        data = services.get_documents(container, document_ids=["d1"])
        assert [(d.document_id, d.file_path) for d in data.documents] == [("d1", "a.md")]

    def test_a_chunk_id_recovers_its_document(self, settings):
        # The two id spaces are both opaque strings; passing a chunk id is a
        # likely caller mistake, and recovering beats silently omitting.
        milvus = FakeMilvus(settings, query_rows={"chunks": [
            {"id": "d1-chunk-000", "full_doc_id": "d1", "file_path": "a.md"}]})
        container = make_container(settings, milvus=milvus, pg=FakePg(settings))
        data = services.get_documents(container, document_ids=["d1-chunk-000"])
        assert data.documents[0].document_id == "d1"

    def test_unknown_document_is_omitted(self, settings):
        data = services.get_documents(make_container(settings), document_ids=["nope"])
        assert data.documents == []


# ----------------------------------------------------------------- entities
class TestSearchEntities:
    def test_id_is_the_entity_name_not_the_vector_hash(self, settings):
        # §6: `entity_id` is `entity_name`; the `ent-…` hash would be
        # unqueryable by every graph tool.
        milvus = FakeMilvus(settings, search_rows={"entities": [
            {"id": "ent-abc", "distance": 0.8,
             "entity": {"id": "ent-abc", "entity_name": "油膜涡动"}}]})
        data = services.search_entities(make_container(settings, milvus=milvus), vector=VECTOR)
        assert data.hits[0].id == "油膜涡动"

    def test_duplicate_names_keep_the_best_score(self, settings):
        # A re-import can leave two rows for one name. Two hits with one id
        # would make the caller's dedupe arbitrary; the best score is not.
        milvus = FakeMilvus(settings, search_rows={"entities": [
            {"id": "ent-1", "distance": 0.4, "entity": {"entity_name": "A"}},
            {"id": "ent-2", "distance": 0.9, "entity": {"entity_name": "A"}},
        ]})
        data = services.search_entities(make_container(settings, milvus=milvus), vector=VECTOR)
        assert len(data.hits) == 1 and data.hits[0].score == 0.9

    def test_a_row_without_a_name_is_skipped(self, settings):
        # It would otherwise become a hit with an empty id, which no graph
        # tool can resolve.
        milvus = FakeMilvus(settings, search_rows={"entities": [
            {"id": "ent-1", "distance": 0.9, "entity": {"entity_name": ""}}]})
        data = services.search_entities(make_container(settings, milvus=milvus), vector=VECTOR)
        assert data.hits == []


# ---------------------------------------------------------------- relations
class TestSearchRelationships:
    def test_type_comes_from_the_graph_when_unambiguous(self, settings):
        milvus = FakeMilvus(settings, search_rows={"relationships": [
            {"id": "rel-1", "distance": 0.7,
             "entity": {"id": "rel-1", "src_id": "A", "tgt_id": "B"}}]})
        neo = FakeNeo4j(settings, types_by_pair={("A", "B"): ["导致"]})
        data = services.search_relationships(
            make_container(settings, milvus=milvus, neo4j=neo), vector=VECTOR)
        assert data.hits[0].metadata["relation_type"] == "导致"

    def test_two_types_for_one_pair_is_unknown_not_a_guess(self, settings):
        # Picking either would be inventing a fact the data contradicts.
        milvus = FakeMilvus(settings, search_rows={"relationships": [
            {"id": "rel-1", "distance": 0.7,
             "entity": {"src_id": "A", "tgt_id": "B"}}]})
        neo = FakeNeo4j(settings, types_by_pair={("A", "B"): ["导致", "属于"]})
        data = services.search_relationships(
            make_container(settings, milvus=milvus, neo4j=neo), vector=VECTOR)
        assert data.hits[0].metadata["relation_type"] == "UNKNOWN"

    def test_no_graph_type_is_unknown(self, settings):
        milvus = FakeMilvus(settings, search_rows={"relationships": [
            {"id": "rel-1", "distance": 0.7,
             "entity": {"src_id": "A", "tgt_id": "B"}}]})
        data = services.search_relationships(make_container(settings, milvus=milvus),
                                             vector=VECTOR)
        assert data.hits[0].metadata["relation_type"] == "UNKNOWN"

    def test_the_column_wins_when_the_data_has_it(self, settings):
        # After the loader re-run the vector row carries the type; asking the
        # graph would be a second round trip for an answer we already have.
        milvus = FakeMilvus(settings, fields={"relationships": ["id", "relation_type"]},
                            search_rows={"relationships": [
                                {"id": "rel-1", "distance": 0.7,
                                 "entity": {"src_id": "A", "tgt_id": "B",
                                            "relation_type": "导致"}}]})
        neo = FakeNeo4j(settings)
        data = services.search_relationships(
            make_container(settings, milvus=milvus, neo4j=neo), vector=VECTOR)
        assert data.hits[0].metadata["relation_type"] == "导致"
        assert not [c for c in neo.calls if c[0] == "relation_types_for_pairs"], \
            "the graph must not be consulted when the column supplied the type"

    def test_metadata_always_has_the_three_key_fields(self, settings):
        # §4.7.2: src_id, tgt_id and relation_type are required in metadata.
        milvus = FakeMilvus(settings, search_rows={"relationships": [
            {"id": "rel-1", "distance": 0.7, "entity": {"src_id": "A", "tgt_id": "B"}}]})
        data = services.search_relationships(make_container(settings, milvus=milvus),
                                             vector=VECTOR)
        assert set(data.hits[0].metadata) >= {"src_id", "tgt_id", "relation_type"}


# -------------------------------------------------------------------- graph
class TestGetNodes:
    def test_source_refs_are_split_into_an_array(self, settings):
        # §3.4: source_chunk_ids is an array of ids each resolvable by
        # kb_get_chunks.
        neo = FakeNeo4j(settings, nodes_by_id={"A": {
            "entity_id": "A", "entity_type": "机理", "description": "d",
            "source_id": "c1<SEP>c2", "file_path": "a.md", "created_at": 1797923642}})
        data = services.get_nodes(make_container(settings, neo4j=neo), entity_ids=["A"])
        assert data.nodes[0].source_chunk_ids == ["c1", "c2"]

    def test_missing_entity_is_omitted(self, settings):
        data = services.get_nodes(make_container(settings), entity_ids=["nope"])
        assert data.nodes == []

    def test_response_order_is_deterministic(self, settings):
        # The driver's row order is not stable; identical calls must answer
        # identically so a caller can diff two responses.
        neo = FakeNeo4j(settings, nodes_by_id={
            "A": {"entity_id": "A"}, "B": {"entity_id": "B"}})
        data = services.get_nodes(make_container(settings, neo4j=neo), entity_ids=["B", "A"])
        assert [node.entity_id for node in data.nodes] == ["B", "A"]


class TestDegrees:
    def test_unknown_node_reads_as_zero(self, settings):
        # §4.9: the key must be present for every requested id.
        data = services.get_node_degrees(make_container(settings),
                                         entity_ids=["known", "unknown"])
        assert data.degrees == {"known": 0, "unknown": 0}

    def test_edge_degree_is_the_sum_of_both_endpoints(self, settings):
        # §4.12: NOT the number of edges between them.
        neo = FakeNeo4j(settings, degrees_by_id={"A": 5, "B": 3})
        data = services.get_edge_degrees(make_container(settings, neo4j=neo),
                                         pairs=[{"src_id": "A", "tgt_id": "B"}])
        assert data.degrees[0].degree == 8

    def test_edge_degrees_keep_request_order(self, settings):
        neo = FakeNeo4j(settings, degrees_by_id={"A": 1, "B": 2, "C": 3})
        data = services.get_edge_degrees(
            make_container(settings, neo4j=neo),
            pairs=[{"src_id": "C", "tgt_id": "A"}, {"src_id": "A", "tgt_id": "B"}])
        assert [(p.src_id, p.tgt_id, p.degree) for p in data.degrees] == [
            ("C", "A", 4), ("A", "B", 3)]


class TestNodeEdges:
    def test_missing_type_becomes_the_sentinel(self, settings):
        # An empty string is a key kb_get_edges can never match; the sentinel
        # is one it knows how to resolve.
        neo = FakeNeo4j(settings, node_edges_by_id={
            "A": [{"src_id": "A", "tgt_id": "B", "relation_type": ""}]})
        data = services.get_node_edges(make_container(settings, neo4j=neo), entity_ids=["A"])
        assert data.edges["A"][0]["relation_type"] == "UNKNOWN"

    def test_a_node_with_no_edges_is_present_with_an_empty_array(self, settings):
        data = services.get_node_edges(make_container(settings), entity_ids=["A"])
        assert data.edges == {"A": []}


class TestGetEdges:
    def test_multiple_edges_for_one_key_are_merged(self, settings):
        # §4.11's merge rules: newline-joined description, max weight, unioned
        # chunk ids, first non-empty file_path.
        neo = FakeNeo4j(settings, edges_by_key={("A", "B", "导致"): [
            {"src_id": "A", "tgt_id": "B", "relation_type": "导致", "description": "one",
             "weight": 1.0, "source_id": "c1", "file_path": "", "created_at": 100},
            {"src_id": "A", "tgt_id": "B", "relation_type": "导致", "description": "two",
             "weight": 3.0, "source_id": "c2", "file_path": "a.md", "created_at": 200},
        ]})
        data = services.get_edges(make_container(settings, neo4j=neo),
                                  relations=[{"src_id": "A", "tgt_id": "B",
                                              "relation_type": "导致"}])
        edge = data.edges[0]
        assert edge.description == "one\ntwo"
        assert edge.weight == 3.0
        assert edge.source_chunk_ids == ["c1", "c2"]
        assert edge.file_path == "a.md"
        assert edge.created_at is not None

    def test_missing_key_is_omitted(self, settings):
        data = services.get_edges(make_container(settings),
                                  relations=[{"src_id": "A", "tgt_id": "B",
                                              "relation_type": "导致"}])
        assert data.edges == []

    @pytest.mark.parametrize("bad", [
        {"src": "A", "tgt": "B"},                      # the mistake the spec warns about
        {"src_id": "A", "tgt_id": "B"},                # missing relation_type
        {"src_id": "", "tgt_id": "B", "relation_type": "x"},
    ])
    def test_malformed_keys_are_argument_errors(self, settings, bad):
        with pytest.raises(KbError) as exc:
            services.get_edges(make_container(settings), relations=[bad])
        assert exc.value.code == "INVALID_ARGUMENT"

    def test_duplicate_keys_are_sent_once(self, settings):
        neo = FakeNeo4j(settings)
        services.get_edges(make_container(settings, neo4j=neo), relations=[
            {"src_id": "A", "tgt_id": "B", "relation_type": "x"},
            {"src_id": "A", "tgt_id": "B", "relation_type": "x"}])
        call = [c for c in neo.calls if c[0] == "edges"][0]
        assert call[1]["keys"] == [("A", "B", "x")]

    def test_unknown_key_resolves_from_the_pair_when_there_is_one_edge(self, settings):
        # The degraded state's escape hatch: the graph has no type, but the
        # pair is unambiguous, so the caller still gets its edge back.
        neo = FakeNeo4j(settings, edges_by_pair={("A", "B"): [
            {"description": "d", "weight": 1.0, "source_id": "c1"}]})
        data = services.get_edges(make_container(settings, neo4j=neo),
                                  relations=[{"src_id": "A", "tgt_id": "B",
                                              "relation_type": "UNKNOWN"}])
        assert len(data.edges) == 1 and data.edges[0].description == "d"

    def test_unknown_key_with_two_types_stays_unresolved(self, settings):
        # Guessing between two real types would be worse than omitting.
        neo = FakeNeo4j(settings, edges_by_pair={("A", "B"): [
            {"relation_type": "导致", "description": "x"},
            {"relation_type": "属于", "description": "y"}]})
        data = services.get_edges(make_container(settings, neo4j=neo),
                                  relations=[{"src_id": "A", "tgt_id": "B",
                                              "relation_type": "UNKNOWN"}])
        assert data.edges == []


# ------------------------------------------------------------------ vectors
class TestChunkVectors:
    def test_every_existing_id_is_returned(self, settings):
        # §4.14: a missing vector makes the caller fall back to frequency
        # ranking, which diverges from our ordering.
        milvus = FakeMilvus(settings, query_rows={"chunks": [
            {"id": "c1", "vector": [0.5] * 1024},
            {"id": "c2", "vector": [0.25] * 1024}]})
        data = services.get_chunk_vectors(make_container(settings, milvus=milvus),
                                          chunk_ids=["c1", "c2", "missing"])
        assert set(data.vectors) == {"c1", "c2"}
        assert len(data.vectors["c1"]) == 1024

    def test_batches_are_bounded(self, settings):
        # 1000 vectors in one expression is ~45 KB of filter; batching also
        # caps peak response memory, which is the real constraint.
        milvus = FakeMilvus(settings)
        services.get_chunk_vectors(make_container(settings, milvus=milvus),
                                   chunk_ids=[f"c{i}" for i in range(600)])
        call = [c for c in milvus.calls if c[0] == "query_by_ids"][0]
        assert call[1]["chunk_size"] == 256

    def test_a_stored_vector_of_the_wrong_length_fails_the_call(self, settings):
        # Returning it would let the caller compute a similarity from
        # mismatched data; failing is the only safe answer.
        milvus = FakeMilvus(settings, query_rows={"chunks": [
            {"id": "c1", "vector": [0.5] * 10}]})
        with pytest.raises(KbError) as exc:
            services.get_chunk_vectors(make_container(settings, milvus=milvus),
                                       chunk_ids=["c1"])
        assert exc.value.code == "DIMENSION_MISMATCH"

    def test_precision_reduces_payload_without_reordering(self, settings):
        # Rounding is significant-digit based, so a small component keeps its
        # meaning while the payload shrinks.
        milvus = FakeMilvus(settings, query_rows={"chunks": [
            {"id": "c1", "vector": [0.000123456789] * 1024}]})
        data = services.get_chunk_vectors(make_container(settings, milvus=milvus),
                                          chunk_ids=["c1"])
        assert data.vectors["c1"][0] == pytest.approx(0.000123457, rel=1e-3)
