"""Test doubles for the three adapters.

Each fake implements only the adapter surface the services use, and records
its calls so a test can assert *what was asked of the backend* — not just what
came back. Several contract rules are about the query (the `filter`
expression, the batch size, the exact triple key), and those only fail in
production when they are wrong.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from kb_mcp.container import Container
from kb_mcp.envelope import KbError


@dataclass
class FakeMilvus:
    settings: Any
    search_rows: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    query_rows: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    fields: dict[str, list[str]] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    latest: dict[str, int | None] = field(default_factory=dict)
    health_result: dict[str, Any] = field(default_factory=lambda: {"status": "ok", "detail": ""})
    fail_on: dict[str, KbError] = field(default_factory=dict)
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def _maybe_fail(self, action: str) -> None:
        if action in self.fail_on:
            raise self.fail_on[action]

    def search(self, kind: str, vector, *, top_k: int, filter_expr: str = "",
               output_fields: Sequence[str] = ()) -> list[dict[str, Any]]:
        self._maybe_fail(f"search:{kind}")
        self.calls.append(("search", {"kind": kind, "top_k": top_k,
                                      "filter": filter_expr, "vector_len": len(vector),
                                      "output_fields": list(output_fields)}))
        return list(self.search_rows.get(kind, []))

    def query_by_ids(self, kind: str, ids, *, output_fields: Sequence[str] = (),
                     chunk_size: int = 256) -> list[dict[str, Any]]:
        self._maybe_fail(f"query_by_ids:{kind}")
        self.calls.append(("query_by_ids", {"kind": kind, "ids": list(ids),
                                            "output_fields": list(output_fields),
                                            "chunk_size": chunk_size}))
        wanted = set(ids)
        return [row for row in self.query_rows.get(kind, [])
                if str(row.get("id")) in wanted]

    def query(self, kind: str, *, filter_expr: str = "", output_fields: Sequence[str] = (),
              limit: int = 16384) -> list[dict[str, Any]]:
        self._maybe_fail(f"query:{kind}")
        self.calls.append(("query", {"kind": kind, "filter": filter_expr, "limit": limit}))
        rows = list(self.query_rows.get(kind, []))
        # Honour simple `field == "value"` equality filters. A fake that
        # ignored the filter would make a real filtering bug pass here and
        # fail in production — which is the one thing a fake must not do.
        for field_name, value in _equality_filters(filter_expr).items():
            rows = [row for row in rows if str(row.get(field_name)) == value]
        return rows[:limit]

    def count(self, kind: str, filter_expr: str = "") -> int:
        return self.counts.get(kind, 0)

    def latest_created_at(self, kind: str) -> int | None:
        return self.latest.get(kind)

    def describe(self, kind: str) -> dict[str, Any]:
        self._maybe_fail(f"describe:{kind}")
        return {"collection": self.settings.collections[kind],
                "fields": list(self.fields.get(kind, ["id", "vector"])),
                "dimension": self.settings.dimension, "metric": "COSINE",
                "load_state": "Loaded"}

    def has_field(self, kind: str, field_name: str) -> bool:
        return field_name in self.fields.get(kind, [])

    def health(self) -> dict[str, Any]:
        return dict(self.health_result)

    def close(self) -> None:
        pass


@dataclass
class FakeNeo4j:
    settings: Any
    nodes_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    degrees_by_id: dict[str, int] = field(default_factory=dict)
    node_edges_by_id: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    edges_by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = field(default_factory=dict)
    edges_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = field(default_factory=dict)
    types_by_pair: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=lambda: {"edges": 0, "missing_relation_type": 0,
                                                           "coverage": 0.0})
    health_result: dict[str, Any] = field(default_factory=lambda: {"status": "ok", "detail": ""})
    label_raw: str = "base"
    label_source: str = "config"
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def nodes(self, entity_ids):
        self.calls.append(("nodes", {"ids": list(entity_ids)}))
        return {i: self.nodes_by_id[i] for i in entity_ids if i in self.nodes_by_id}

    def degrees(self, entity_ids):
        self.calls.append(("degrees", {"ids": list(entity_ids)}))
        return {i: self.degrees_by_id.get(i, 0) for i in entity_ids}

    def node_edges(self, entity_ids):
        self.calls.append(("node_edges", {"ids": list(entity_ids)}))
        return {i: self.node_edges_by_id.get(i, []) for i in entity_ids}

    def edges(self, keys):
        self.calls.append(("edges", {"keys": list(keys)}))
        return {k: self.edges_by_key[k] for k in keys if k in self.edges_by_key}

    def edges_by_pairs(self, pairs):
        self.calls.append(("edges_by_pairs", {"pairs": list(pairs)}))
        return {p: self.edges_by_pair[p] for p in pairs if p in self.edges_by_pair}

    def relation_types_for_pairs(self, pairs):
        self.calls.append(("relation_types_for_pairs", {"pairs": list(pairs)}))
        return {p: self.types_by_pair[p] for p in pairs if p in self.types_by_pair}

    def relation_type_stats(self):
        return dict(self.stats)

    def counts(self):
        return {"nodes": len(self.nodes_by_id), "edges": len(self.edges_by_key)}

    def health(self):
        return dict(self.health_result)

    def close(self):
        pass


@dataclass
class FakePg:
    settings: Any
    documents_map: dict[str, dict[str, Any]] = field(default_factory=dict)
    orders_map: dict[str, int] = field(default_factory=dict)
    enabled: bool = False
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def documents(self, document_ids):
        self.calls.append(("documents", {"ids": list(document_ids)}))
        if not self.enabled:
            return {}
        return {i: self.documents_map[i] for i in document_ids if i in self.documents_map}

    def chunk_orders(self, chunk_ids):
        self.calls.append(("chunk_orders", {"ids": list(chunk_ids)}))
        if not self.enabled:
            return {}
        return {i: self.orders_map[i] for i in chunk_ids if i in self.orders_map}

    def health(self):
        return {"status": "ok" if self.enabled else "disabled",
                "detail": "" if self.enabled else "KB_PG_DSN is empty"}

    def close(self):
        pass


def _equality_filters(expression: str) -> dict[str, str]:
    """Extract `field == "value"` clauses from a Milvus expression.

    Deliberately narrow: the fakes only need to model the equality filters the
    services actually send (`full_doc_id == ...`). Anything else is ignored,
    so a fake never pretends to implement Milvus' whole expression language.
    """
    import re

    return dict(re.findall(r'(\w+)\s*==\s*"([^"]*)"', expression or ""))


def make_container(settings, *, milvus=None, neo4j=None, pg=None) -> Container:
    return Container(settings=settings,
                     milvus=milvus or FakeMilvus(settings),
                     neo4j=neo4j or FakeNeo4j(settings),
                     pg=pg or FakePg(settings))
