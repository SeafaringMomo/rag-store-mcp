"""Search and batch-fetch services for chunks, entities and relationships.

These are the functions the tools call; they take a container and plain Python
values, so the contract tests can exercise them with fake adapters and no
transport. Every one of them returns a wire model, never a dict.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Sequence

from kb_mcp.container import Container
from kb_mcp.convert import (
    UNKNOWN_RELATION_TYPE,
    chunk_order_index,
    document_id_from_chunk,
    epoch_to_iso,
    require_ids,
)
from kb_mcp.envelope import dimension_mismatch, invalid
from kb_mcp.filters import compile_filters, quote_literal
from kb_mcp.models import (
    Chunk,
    ChunkListData,
    ChunkSearchData,
    ChunkVectorsData,
    Document,
    DocumentListData,
    EntitySearchData,
    RelationSearchData,
    SearchHit,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------- validation
def validate_vector(vector: Any, dimension: int) -> list[float]:
    """Check a query vector against the collection's contract.

    Both failures are the caller's, with distinct codes: a wrong length is
    `DIMENSION_MISMATCH` (the spec names that code for it), while a
    non-numeric or non-finite element is an argument error. Collapsing them
    would tell a caller with a broken embedding service to check its model
    dimension.
    """
    if not isinstance(vector, (list, tuple)):
        raise invalid("vector must be an array of numbers")
    if len(vector) != dimension:
        raise dimension_mismatch(
            f"vector has dimension {len(vector)}; this collection expects {dimension}",
            expected=dimension, actual=len(vector))
    out: list[float] = []
    for index, value in enumerate(vector):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise invalid(f"vector[{index}] is not a number", index=index)
        number = float(value)
        if not math.isfinite(number):
            raise invalid(f"vector[{index}] is not finite", index=index)
        out.append(number)
    return out


def validate_filters(filters: Any, *, timezone, kind: str = "chunks") -> str:
    return compile_filters(filters, kind=kind, timezone=timezone)


# -------------------------------------------------------------------- chunks
def search_chunks(container: Container, *, vector: Sequence[float], top_k: int = 20,
                  filters: Any = None, query: str = "") -> ChunkSearchData:
    settings = container.settings
    if top_k < 1 or top_k > settings.top_k_max:
        raise invalid(f"top_k must be between 1 and {settings.top_k_max}",
                      top_k=top_k, maximum=settings.top_k_max)
    checked = validate_vector(vector, settings.dimension)
    expression = validate_filters(filters, timezone=settings.timezone)

    raw = container.milvus.search("chunks", checked, top_k=top_k,
                                  filter_expr=expression,
                                  output_fields=("id", "content", "file_path", "created_at"))
    hits: list[SearchHit] = []
    for item in raw:
        entity = dict(item.get("entity") or {})
        # Milvus reports COSINE similarity as `distance`: larger is closer, which
        # is already the contract's `score` direction, so no inversion here.
        hits.append(SearchHit(
            id=str(entity.get("id") or ""),
            score=float(item.get("distance") or 0.0),
            metadata={
                "content": str(entity.get("content") or ""),
                "file_path": str(entity.get("file_path") or ""),
                **({"created_at": iso} if (iso := epoch_to_iso(
                    entity.get("created_at"), settings.timezone)) else {}),
            },
        ))
    # Sorted here rather than trusting the backend's order: with a radius or a
    # filter the order is upheld, but `hits` is contractually score-descending
    # and that must hold for an empty/among-equals case too.
    hits.sort(key=lambda hit: hit.score, reverse=True)
    return ChunkSearchData(metric=settings.metric, dimension=settings.dimension, hits=hits)


def get_chunks(container: Container, *, chunk_ids: Sequence[str]) -> ChunkListData:
    settings = container.settings
    ids = require_ids(chunk_ids, limit=settings.max_ids, field="chunk_ids")
    rows = container.milvus.query_by_ids(
        "chunks", ids,
        output_fields=("id", "full_doc_id", "content", "file_path", "created_at"))

    # Order index: PG is the source of truth, the id suffix is the fallback.
    # Asking PG only for ids it might not have is pointless — its absence is
    # already a supported state, so an empty answer simply falls through.
    orders = container.pg.chunk_orders([str(row.get("id")) for row in rows])

    chunks: list[Chunk] = []
    for row in rows:
        chunk_id = str(row.get("id") or "")
        order = orders.get(chunk_id)
        if order is None:
            order = chunk_order_index(chunk_id)
        chunks.append(Chunk(
            chunk_id=chunk_id,
            content=str(row.get("content") or ""),
            document_id=str(row.get("full_doc_id") or ""),
            file_path=str(row.get("file_path") or ""),
            chunk_order_index=order,
            created_at=epoch_to_iso(row.get("created_at"), settings.timezone),
        ))
    return ChunkListData(chunks=chunks)


def get_documents(container: Container, *, document_ids: Sequence[str]) -> DocumentListData:
    settings = container.settings
    ids = require_ids(document_ids, limit=settings.max_ids, field="document_ids")

    documents = container.pg.documents(ids)
    if documents:
        return DocumentListData(documents=[
            Document(document_id=doc_id, file_path=documents[doc_id]["file_path"])
            for doc_id in ids if doc_id in documents
        ])

    # No OpenGauss: derive the document set from chunks. This cannot supply
    # `chunk_order_index` (that is the documented consequence), but a document
    # id and a file path are recoverable from any chunk that belongs to it.
    # One representative chunk per document is enough — `full_doc_id` and
    # `file_path` are the same on every chunk of a document.
    documents = _documents_from_chunks(container, ids)
    # Iterate the found map rather than the request: a request entry that was
    # a *chunk* id recovers a document id that is not in `ids`, and iterating
    # the request would drop the very document this fallback just recovered.
    # Request order is preserved for the ids that match it; recovered ones
    # follow.
    ordered = [doc_id for doc_id in ids if doc_id in documents]
    ordered += [doc_id for doc_id in documents if doc_id not in ordered]
    return DocumentListData(documents=[
        Document(document_id=doc_id, file_path=documents[doc_id])
        for doc_id in ordered
    ])


def _documents_from_chunks(container: Container, ids: Sequence[str]) -> dict[str, str]:
    """`document_id → file_path`, recovered from the chunks collection.

    `full_doc_id` is a scalar field with an index on this deployment, so a
    filter query is cheap and returns only that document's chunks.
    """
    found: dict[str, str] = {}
    for document_id in ids:
        rows = container.milvus.query(
            "chunks",
            filter_expr=f"full_doc_id == {quote_literal(document_id)}",
            output_fields=("full_doc_id", "file_path"), limit=1)
        if rows:
            found[document_id] = str(rows[0].get("file_path") or "")
            continue
        # A caller may pass a *chunk* id here by mistake (the two id spaces are
        # both opaque strings). Recover the document from the chunk id suffix
        # before declaring it missing — silently omitting it would look like
        # the document was deleted.
        derived = document_id_from_chunk(document_id)
        if derived:
            rows = container.milvus.query(
                "chunks",
                filter_expr=f"full_doc_id == {quote_literal(derived)}",
                output_fields=("full_doc_id", "file_path"), limit=1)
            if rows:
                found[derived] = str(rows[0].get("file_path") or "")
    return found


# ------------------------------------------------------------------ entities
def search_entities(container: Container, *, vector: Sequence[float], top_k: int = 20,
                    filters: Any = None) -> EntitySearchData:
    settings = container.settings
    if top_k < 1 or top_k > settings.top_k_max:
        raise invalid(f"top_k must be between 1 and {settings.top_k_max}",
                      top_k=top_k, maximum=settings.top_k_max)
    checked = validate_vector(vector, settings.dimension)
    # Entities have no `full_doc_id`, so the filter vocabulary is narrower than
    # the chunks one — see FILTERS_BY_KIND.
    expression = validate_filters(filters, timezone=settings.timezone, kind="entities")

    raw = container.milvus.search("entities", checked, top_k=top_k,
                                  filter_expr=expression,
                                  output_fields=("id", "entity_name", "created_at"))
    hits: list[SearchHit] = []
    seen: dict[str, int] = {}
    for item in raw:
        entity = dict(item.get("entity") or {})
        entity_id = str(entity.get("entity_name") or "")
        if not entity_id:
            continue
        iso = epoch_to_iso(entity.get("created_at"), settings.timezone)
        metadata = {"created_at": iso} if iso else {}
        score = float(item.get("distance") or 0.0)
        # The entity id is the name, and a re-import can leave two rows for one
        # name. Two hits with the same id would make the caller's dedupe by id
        # arbitrary, so the best-scoring row wins here.
        if entity_id in seen:
            if score <= hits[seen[entity_id]].score:
                continue
            hits[seen[entity_id]] = SearchHit(id=entity_id, score=score, metadata=metadata)
            continue
        seen[entity_id] = len(hits)
        hits.append(SearchHit(id=entity_id, score=score, metadata=metadata))
    hits.sort(key=lambda hit: hit.score, reverse=True)
    return EntitySearchData(metric=settings.metric, dimension=settings.dimension, hits=hits)


# --------------------------------------------------------------- relations
def search_relationships(container: Container, *, vector: Sequence[float], top_k: int = 20,
                         filters: Any = None) -> RelationSearchData:
    """Search relationship vectors; fills `relation_type` from Neo4j.

    The vector row carries `src_id`/`tgt_id` but this deployment's collection
    has no `relation_type` column, so the type has to come from the graph,
    keyed by `(src, tgt)`. When a pair has more than one type the hit's own
    `relation_type` is genuinely ambiguous — `UNKNOWN` plus a health
    degradation is the honest answer, and `kb_get_edges` will resolve it once
    the data is repaired.
    """
    settings = container.settings
    if top_k < 1 or top_k > settings.top_k_max:
        raise invalid(f"top_k must be between 1 and {settings.top_k_max}",
                      top_k=top_k, maximum=settings.top_k_max)
    checked = validate_vector(vector, settings.dimension)
    expression = validate_filters(filters, timezone=settings.timezone, kind="relationships")

    # The column is absent on the current deployment (the writer never stored
    # it), and a dynamic-field collection returns blanks for a missing column
    # instead of failing — so its existence is checked once, up front.
    has_column = container.milvus.has_field("relationships", "relation_type")
    output = ["id", "src_id", "tgt_id", "content", "created_at"]
    if has_column:
        output.append("relation_type")

    raw = container.milvus.search("relationships", checked, top_k=top_k,
                                  filter_expr=expression, output_fields=output)

    parsed: list[tuple[dict[str, Any], float, str, str]] = []
    pairs: set[tuple[str, str]] = set()
    for item in raw:
        entity = dict(item.get("entity") or {})
        src_id = str(entity.get("src_id") or "")
        tgt_id = str(entity.get("tgt_id") or "")
        parsed.append((entity, float(item.get("distance") or 0.0), src_id, tgt_id))
        if not has_column:
            pairs.add((src_id, tgt_id))

    # One graph round trip for the whole page rather than one per hit: at 20
    # hits that is the difference between a fast call and a slow one.
    from_graph: dict[tuple[str, str], list[str]] = (
        container.neo4j.relation_types_for_pairs(pairs) if pairs else {})

    hits: list[SearchHit] = []
    for entity, score, src_id, tgt_id in parsed:
        relation_type = str(entity.get("relation_type") or "") if has_column else ""
        if not relation_type:
            candidates = from_graph.get((src_id, tgt_id), [])
            # One candidate is a fact; two is a question the data answers and
            # this hit cannot — the sentinel says so, and kb_get_edges resolves
            # it later if it ever becomes unique.
            relation_type = candidates[0] if len(candidates) == 1 else UNKNOWN_RELATION_TYPE
        iso = epoch_to_iso(entity.get("created_at"), settings.timezone)
        metadata = {"src_id": src_id, "tgt_id": tgt_id, "relation_type": relation_type}
        if iso:
            metadata["created_at"] = iso
        hits.append(SearchHit(id=str(entity.get("id") or ""), score=score, metadata=metadata))
    hits.sort(key=lambda hit: hit.score, reverse=True)
    return RelationSearchData(metric=settings.metric, dimension=settings.dimension, hits=hits)


# --------------------------------------------------------------- vectors
def get_chunk_vectors(container: Container, *, chunk_ids: Sequence[str]) -> ChunkVectorsData:
    """Stored vectors by id.

    Every existing id must come back: the caller uses these vectors to rank
    candidate chunks, and a missing vector makes it fall back to frequency
    ranking, which silently diverges from our ordering (spec §4.14). A wrong
    *length* is worse than a missing entry — it would be used as a real
    vector — so it fails the whole call.
    """
    settings = container.settings
    ids = require_ids(chunk_ids, limit=settings.max_ids, field="chunk_ids")
    rows = container.milvus.query_by_ids("chunks", ids, output_fields=("id", "vector"),
                                         chunk_size=settings.vector_batch)

    vectors: dict[str, list[float]] = {}
    for row in rows:
        chunk_id = str(row.get("id") or "")
        raw = row.get("vector")
        if raw is None:
            continue
        # Significant digits, not decimal places: a cosine-similarity component
        # is ~1e-2 and a full float32 repr is 8 digits, so fixed-point rounding
        # would either keep the payload large or destroy small components.
        vector = [float(f"{float(value):.{settings.vector_precision}g}") for value in raw]
        if len(vector) != settings.dimension:
            raise dimension_mismatch(
                f"stored vector for {chunk_id!r} has dimension {len(vector)}; "
                f"expected {settings.dimension}",
                chunk_id=chunk_id, expected=settings.dimension, actual=len(vector))
        vectors[chunk_id] = vector
    return ChunkVectorsData(vectors=vectors)
