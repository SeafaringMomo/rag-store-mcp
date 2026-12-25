"""Graph services: node attributes, degrees, incident edges, edge attributes.

The spec's graph surface is small but has three semantics that are easy to get
wrong and are all implemented here rather than in the adapter, so they can be
tested without Neo4j:

* **Degree is incident edges, multi-edges counted** (spec §4.9).
* **Edge degree is `deg(src) + deg(tgt)`**, *not* the number of edges between
  the two nodes (spec §4.12) — the name invites the wrong reading.
* **One key, one edge in the response** (spec §4.11): when the graph holds
  several edges for the same triple they are merged, with a stated rule for
  each field.
"""
from __future__ import annotations

import logging
from typing import Any, Iterable, Sequence

from kb_mcp.container import Container
from kb_mcp.convert import UNKNOWN_RELATION_TYPE, epoch_to_iso, require_ids, split_refs
from kb_mcp.envelope import invalid
from kb_mcp.models import EdgeDegreesData, EdgeListData, Entity, NodeDegreesData, NodeEdgesData, NodeListData, Relation

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------- nodes
def get_nodes(container: Container, *, entity_ids: Sequence[str]) -> NodeListData:
    settings = container.settings
    ids = require_ids(entity_ids, limit=settings.max_ids, field="entity_ids")
    found = container.neo4j.nodes(ids)

    nodes: list[Entity] = []
    # Iterate the request, not the result: the response order is unspecified,
    # but it must be deterministic across identical calls, and the driver's
    # row order is not.
    for entity_id in ids:
        row = found.get(entity_id)
        if row is None:
            continue
        nodes.append(Entity(
            entity_id=entity_id,
            entity_type=str(row.get("entity_type") or ""),
            description=str(row.get("description") or ""),
            source_chunk_ids=split_refs(row.get("source_id")),
            file_path=str(row.get("file_path") or ""),
            created_at=epoch_to_iso(row.get("created_at"), settings.timezone),
        ))
    return NodeListData(nodes=nodes)


def get_node_degrees(container: Container, *, entity_ids: Sequence[str]) -> NodeDegreesData:
    ids = require_ids(entity_ids, limit=container.settings.max_ids, field="entity_ids")
    degrees = container.neo4j.degrees(ids)
    # Unknown ids read as 0: the spec requires the key to be present for every
    # requested id, so a missing entry would be a contract violation.
    return NodeDegreesData(degrees={entity_id: int(degrees.get(entity_id, 0))
                                    for entity_id in ids})


def get_node_edges(container: Container, *, entity_ids: Sequence[str]) -> NodeEdgesData:
    """Incident edge identities per entity.

    The `relation_type` on each identity is substituted with the sentinel when
    the graph has none. This matters for the follow-up call: the caller feeds
    these identities straight into `kb_get_edges`, and an empty string there
    is a key that can never match anything, whereas the sentinel is one
    `kb_get_edges` knows how to resolve.
    """
    ids = require_ids(entity_ids, limit=container.settings.max_ids, field="entity_ids")
    edges = container.neo4j.node_edges(ids)
    normalized: dict[str, list[dict[str, str]]] = {}
    for entity_id in ids:
        identities = []
        for identity in edges.get(entity_id, []):
            identities.append({
                "src_id": identity["src_id"],
                "tgt_id": identity["tgt_id"],
                "relation_type": identity.get("relation_type") or UNKNOWN_RELATION_TYPE,
            })
        normalized[entity_id] = identities
    return NodeEdgesData(edges=normalized)


# --------------------------------------------------------------------- edges
def get_edges(container: Container, *, relations: Iterable[Any]) -> EdgeListData:
    """Edges by `(src_id, tgt_id, relation_type)`.

    The request is a list of objects rather than a list of triples because the
    spec names the fields (`src`, `tgt` would be rejected). Duplicate keys are
    de-duplicated before the query — the caller is responsible for its own
    de-duplication, but sending the same key twice only makes the merge
    ambiguous.

    A key whose `relation_type` is the `UNKNOWN` sentinel is *resolved* against
    the pair's actual edges when exactly one type exists. Without this, the
    degraded state (`relation_type` absent on every edge) would be a dead end:
    `kb_search_relationships` could only report `UNKNOWN`, and the follow-up
    `kb_get_edges` would never match. Ambiguous pairs are still omitted —
    guessing between two real types would be worse than saying nothing.
    """
    settings = container.settings
    keys = _parse_relation_keys(relations, limit=settings.max_ids)

    exact = [key for key in keys if key[2] != UNKNOWN_RELATION_TYPE]
    unresolved = [key for key in keys if key[2] == UNKNOWN_RELATION_TYPE]

    rows = container.neo4j.edges(exact) if exact else {}
    if unresolved:
        rows.update(_resolve_unknown_keys(container, unresolved))

    edges: list[Relation] = []
    for key in keys:
        candidates = rows.get(key)
        if not candidates:
            continue
        edges.append(_merge_edge(key, candidates, timezone=settings.timezone))
    return EdgeListData(edges=edges)


def _resolve_unknown_keys(
        container: Container, keys: Sequence[tuple[str, str, str]]
) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    """Answer `(src, tgt, UNKNOWN)` from the pair's edges, when unambiguous.

    Two ways this can succeed, and they are different states of the data:

    * the graph *has* types and this pair has exactly one → return it under an
      exact-type key, so the merge path is identical to a normal request;
    * the graph has *no* type at all (the current deployment) → the pair's
      edge is the only candidate, so it is returned as-is.

    A pair with two or more distinct types stays unresolved: picking one would
    invent an answer the data contradicts.
    """
    if not keys:
        return {}
    by_pair = container.neo4j.edges_by_pairs([(src, tgt) for src, tgt, _ in keys])
    out: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for src, tgt, _ in keys:
        candidates = by_pair.get((src, tgt), [])
        if not candidates:
            continue
        types = {str(row.get("relation_type") or "").strip() for row in candidates}
        types.discard("")
        if len(types) > 1:
            continue
        out[(src, tgt, UNKNOWN_RELATION_TYPE)] = candidates
    return out


def _parse_relation_keys(relations: Any, *, limit: int) -> list[tuple[str, str, str]]:
    if not isinstance(relations, (list, tuple)):
        raise invalid("relations must be an array of {src_id, tgt_id, relation_type}")
    if not relations:
        raise invalid("relations must not be empty")
    keys: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for index, item in enumerate(relations):
        if not isinstance(item, dict):
            raise invalid(f"relations[{index}] must be an object")
        missing = [name for name in ("src_id", "tgt_id", "relation_type")
                   if not str(item.get(name) or "").strip()]
        if missing:
            # The spec calls this out by name because `src`/`tgt` is the
            # natural mistake; echoing the received keys is what makes it obvious.
            raise invalid(
                f"relations[{index}] is missing {', '.join(missing)}",
                index=index, missing=missing, received=sorted(item))
        key = (str(item["src_id"]), str(item["tgt_id"]), str(item["relation_type"]))
        if key in seen:
            continue
        seen.add(key)
        keys.append(key)
    if len(keys) > limit:
        raise invalid(f"relations has {len(keys)} keys; the limit is {limit}",
                      count=len(keys), limit=limit)
    return keys


def _merge_edge(key: tuple[str, str, str], candidates: list[dict[str, Any]], *,
                timezone: str) -> Relation:
    """Collapse several graph edges for one key into one contract object.

    The merge rules are the spec's, and each exists for a reason: descriptions
    are concatenated because dropping one loses information the caller may
    cite; weights take the maximum because the weight is a support count and
    the strongest evidence is the honest summary; chunk ids are unioned because
    they are the citation set.
    """
    descriptions: list[str] = []
    weight = 0.0
    chunk_ids: list[str] = []
    file_path = ""
    created: int | None = None
    for row in candidates:
        description = str(row.get("description") or "").strip()
        if description and description not in descriptions:
            descriptions.append(description)
        try:
            weight = max(weight, float(row.get("weight") or 0.0))
        except (TypeError, ValueError):
            pass
        for chunk_id in split_refs(row.get("source_id")):
            if chunk_id not in chunk_ids:
                chunk_ids.append(chunk_id)
        if not file_path and row.get("file_path"):
            file_path = str(row["file_path"])
        stamp = row.get("created_at")
        if stamp:
            try:
                created = max(created or 0, int(stamp))
            except (TypeError, ValueError):
                pass
    return Relation(
        src_id=key[0], tgt_id=key[1], relation_type=key[2],
        description="\n".join(descriptions),
        weight=weight if weight else 1.0,
        source_chunk_ids=chunk_ids,
        file_path=file_path,
        created_at=epoch_to_iso(created, timezone),
    )


def get_edge_degrees(container: Container, *, pairs: Iterable[Any]) -> EdgeDegreesData:
    """`deg(src) + deg(tgt)` per pair, in request order.

    The degree of *both endpoints*, which is the spec's definition and the
    opposite of what the name suggests — the response comment in the spec says
    so explicitly because the wrong reading is the natural one.
    """
    settings = container.settings
    parsed = _parse_pairs(pairs, limit=settings.max_ids)
    node_ids = list(dict.fromkeys([src for src, _ in parsed] + [tgt for _, tgt in parsed]))
    degrees = container.neo4j.degrees(node_ids)
    return EdgeDegreesData(degrees=[
        EdgeDegreesData.Pair(src_id=src, tgt_id=tgt,
                             degree=int(degrees.get(src, 0)) + int(degrees.get(tgt, 0)))
        for src, tgt in parsed
    ])


def _parse_pairs(pairs: Any, *, limit: int) -> list[tuple[str, str]]:
    if not isinstance(pairs, (list, tuple)):
        raise invalid("pairs must be an array of {src_id, tgt_id}")
    if not pairs:
        raise invalid("pairs must not be empty")
    parsed: list[tuple[str, str]] = []
    for index, item in enumerate(pairs):
        if not isinstance(item, dict):
            raise invalid(f"pairs[{index}] must be an object")
        missing = [name for name in ("src_id", "tgt_id") if not str(item.get(name) or "").strip()]
        if missing:
            raise invalid(f"pairs[{index}] is missing {', '.join(missing)}",
                          index=index, missing=missing, received=sorted(item))
        parsed.append((str(item["src_id"]), str(item["tgt_id"])))
    if len(parsed) > limit:
        raise invalid(f"pairs has {len(parsed)} entries; the limit is {limit}",
                      count=len(parsed), limit=limit)
    return parsed
