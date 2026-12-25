"""Wire models, one class per object in spec §3.

These are the *only* shapes that cross the MCP boundary. Adapter dicts are
converted into them at the service layer, so a backend column being renamed or
added never leaks into the contract.

Field-level rules the spec makes explicit and that are easy to lose in a dict:

* a missing value is an omitted field or `null`, never `""`;
* multi-value fields are arrays, never separator-joined strings;
* times are ISO 8601 with an offset.
"""
from __future__ import annotations

from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


class WireModel(BaseModel):
    """Base for every contract object.

    `extra="ignore"` on input is intentional: the spec says a caller ignores
    fields it does not know, so the service must tolerate an adapter that
    returns one more column than the contract names. It is never used for
    request bodies (those are built by the SDK from the declared schema).
    """

    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class Chunk(WireModel):
    chunk_id: str
    content: str
    document_id: str
    file_path: str
    chunk_order_index: int | None = None
    created_at: str | None = None


class Document(WireModel):
    document_id: str
    file_path: str


class Entity(WireModel):
    entity_id: str
    entity_type: str
    description: str
    source_chunk_ids: list[str] = Field(default_factory=list)
    file_path: str
    created_at: str | None = None


class Relation(WireModel):
    src_id: str
    tgt_id: str
    relation_type: str
    description: str
    #: Support count or extraction strength — *not* a vector similarity. Used
    #: for graph-expansion ordering (spec §3.5).
    weight: float = 1.0
    source_chunk_ids: list[str] = Field(default_factory=list)
    file_path: str
    created_at: str | None = None


class SearchHit(WireModel):
    """One vector-search result.

    `metadata` stays a free-form object because each search tool fills it with
    different keys (spec §4.2 / §4.6 / §4.7), and the SDK generates the schema
    from these models — a union of three shapes would advertise something
    stricter than the contract.
    """

    id: str
    score: float
    distance: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# ------------------------------------------------------------ tool payloads
class ChunkSearchData(WireModel):
    metric: str
    dimension: int
    hits: list[SearchHit] = Field(default_factory=list)


class ChunkListData(WireModel):
    chunks: list[Chunk] = Field(default_factory=list)


class DocumentListData(WireModel):
    documents: list[Document] = Field(default_factory=list)


class EntitySearchData(WireModel):
    metric: str
    dimension: int
    hits: list[SearchHit] = Field(default_factory=list)


class RelationSearchData(WireModel):
    metric: str
    dimension: int
    hits: list[SearchHit] = Field(default_factory=list)


class NodeListData(WireModel):
    nodes: list[Entity] = Field(default_factory=list)


class NodeEdgesData(WireModel):
    #: Keyed by `entity_id`. A node with no edges is present with `[]`, so a
    #: caller never has to distinguish "absent" from "no edges".
    edges: dict[str, list[dict[str, str]]] = Field(default_factory=dict)


class EdgeListData(WireModel):
    edges: list[Relation] = Field(default_factory=list)


class NodeDegreesData(WireModel):
    #: Keyed by `entity_id`; unknown nodes read as 0 (spec §4.9).
    degrees: dict[str, int] = Field(default_factory=dict)


class EdgeDegreesData(WireModel):
    """One entry per requested pair, aligned by position.

    An array rather than a map: entity ids are arbitrary strings, so a
    composite string key would collide (spec §4.12).
    """

    class Pair(WireModel):
        src_id: str
        tgt_id: str
        degree: int

    degrees: list[Pair] = Field(default_factory=list)


class ChunkVectorsData(WireModel):
    #: Keyed by `chunk_id`. Every id that exists must be present — the caller
    #: falls back to frequency ranking when a vector is missing, which would
    #: silently diverge from our own ordering (spec §4.14).
    vectors: dict[str, list[float]] = Field(default_factory=dict)


class HealthData(WireModel):
    class Component(WireModel):
        status: str
        detail: str = ""

    status: str
    latency_ms: int | None = None
    version: str | None = None
    timestamp: str | None = None
    #: Additive, ignored by the spec's callers: which backend is degraded and
    #: why. Without it a `degraded` answer is unactionable.
    components: dict[str, "HealthData.Component"] = Field(default_factory=dict)


class DescribeData(WireModel):
    embedding_model: str
    dimension: int
    metric: str
    index_updated_at: str | None = None
    supported_filters: list[str] = Field(default_factory=list)
    #: Additive diagnostics: the resolved names a caller must match when it
    #: files a support ticket ("which collections did it actually read?").
    collections: dict[str, str] = Field(default_factory=dict)
    neo4j_label: str = ""
    neo4j_label_source: str = ""
    schema_version: str = ""


def as_data(model: type[T], payload: dict[str, Any]) -> T:
    """Validate an adapter payload into its wire model.

    A validation failure is ours, not the caller's: it means a backend column
    changed shape. It becomes `INTERNAL` at the wrapper, which is right — the
    message names the field so the log is actionable.
    """
    return model.model_validate(payload)
