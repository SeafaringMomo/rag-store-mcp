"""Neo4j adapter: the only module that speaks Cypher.

Three rules this module keeps, each earned from a way the graph can be wrong:

* **The label is never trusted from a constant.** The deployed data sits under
  `lightrag` while the conventional default is `base`, and a wrong label is not
  an error — it is an empty graph. Discovery therefore reports every candidate
  so a misconfiguration is visible in the log.
* **The label is backtick-escaped; every value is bound.** Cypher cannot
  parameterise a label, so escaping is the only defence, and a parameter is
  the only defence for a value.
* **Every read carries a timeout.** A traversal over a pathological node can
  outlive the caller's 10 s budget, and the client-side timeout is what turns
  that into `TIMEOUT` instead of a hung tool call.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Iterable, Sequence

from neo4j import Driver, GraphDatabase, Query
from neo4j.exceptions import AuthError, ClientError, Neo4jError, ServiceUnavailable

from kb_mcp.config import Settings
from kb_mcp.envelope import KbError, TIMEOUT, UNAVAILABLE, internal

logger = logging.getLogger(__name__)

NODE_PROPS = ("entity_type", "description", "source_id", "file_path", "created_at")
EDGE_PROPS = ("description", "keywords", "weight", "source_id", "file_path",
              "created_at", "relation_type")


def _escape_label(label: str) -> str:
    """Escape for backtick quoting: a backtick inside an identifier doubles."""
    return label.replace("`", "``")


class Neo4jAdapter:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._driver: Driver | None = None
        self._label: str | None = None
        self._label_source: str = ""

    # ------------------------------------------------------------- driver
    @property
    def driver(self) -> Driver:
        if self._driver is None:
            if not self.settings.neo4j_uri:
                raise KbError(UNAVAILABLE, "KB_NEO4J_URI is not configured")
            self._driver = GraphDatabase.driver(
                self.settings.neo4j_uri,
                auth=(self.settings.neo4j_user, self.settings.neo4j_password),
                # Fail fast: a graph that is down must become a quick
                # UNAVAILABLE, not a request that holds the worker thread.
                connection_timeout=min(self.settings.query_timeout_s, 5),
                max_connection_lifetime=300,
            )
        return self._driver

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def _session(self):
        return self.driver.session(database=self.settings.neo4j_database or None)

    def run(self, cypher: str, **params: Any) -> list[dict[str, Any]]:
        """Run a read and return plain dicts.

        One place for the timeout, the session, and the exception mapping, so
        no query can accidentally run unbounded or surface a driver class to
        the service layer.
        """
        query = Query(cypher, timeout=self.settings.query_timeout_s)
        try:
            with self._session() as session:
                return [dict(record) for record in session.run(query, **params)]
        except (ServiceUnavailable, AuthError, OSError) as exc:
            raise KbError(UNAVAILABLE, f"Neo4j unreachable: {exc}") from exc
        except ClientError as exc:
            # The driver reports a server-side timeout as a ClientError with a
            # TransactionTimedOut code, so the code string is the discriminator
            # — matching on the exception class alone would call it INTERNAL.
            if "TimedOut" in (getattr(exc, "code", "") or ""):
                raise KbError(TIMEOUT, f"Neo4j query timed out: {exc}") from exc
            raise internal(f"Neo4j query failed: {exc}") from exc
        except Neo4jError as exc:
            raise internal(f"Neo4j query failed: {exc}") from exc

    # -------------------------------------------------------------- label
    @property
    def label(self) -> str:
        """Resolved, escaped workspace label (for interpolation)."""
        return _escape_label(self.label_raw)

    @property
    def label_raw(self) -> str:
        if self._label is None:
            self._resolve_label()
        assert self._label is not None
        return self._label

    @property
    def label_source(self) -> str:
        if self._label is None:
            self._resolve_label()
        return self._label_source

    def _resolve_label(self) -> None:
        configured = self.settings.neo4j_label.strip()
        if configured:
            self._label, self._label_source = configured, "config"
            return
        if not self.settings.neo4j_label_auto:
            self._label, self._label_source = "base", "default"
            return
        rows = self.run(
            "MATCH (n) UNWIND labels(n) AS label "
            "RETURN label, count(*) AS nodes ORDER BY nodes DESC")
        candidates = [{"label": r["label"], "nodes": r["nodes"]} for r in rows]
        if not candidates:
            # An empty database is a valid state, but silently choosing `base`
            # would hide a wrong DSN until the first query returns nothing.
            self._label, self._label_source = "base", "empty-database"
            logger.warning("Neo4j has no labels; defaulting to 'base'")
            return
        self._label, self._label_source = candidates[0]["label"], "auto"
        logger.info("Neo4j label discovered label=%s candidates=%s",
                    self._label, candidates)

    # --------------------------------------------------------------- read
    def nodes(self, entity_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """Batch node lookup; missing ids are simply absent from the result."""
        if not entity_ids:
            return {}
        rows = self.run(
            f"UNWIND $ids AS id "
            f"MATCH (n:`{self.label}` {{entity_id: id}}) "
            f"RETURN id AS entity_id, n.entity_type AS entity_type, "
            f"       n.description AS description, n.source_id AS source_id, "
            f"       n.file_path AS file_path, n.created_at AS created_at",
            ids=list(entity_ids))
        return {row["entity_id"]: row for row in rows}

    def degrees(self, entity_ids: Sequence[str]) -> dict[str, int]:
        """Node degree = incident relationships, both directions, multi-edges counted.

        A requested node that does not exist is returned as 0 rather than
        omitted: the spec says the key must match the request (spec §4.9).
        """
        if not entity_ids:
            return {}
        rows = self.run(
            f"UNWIND $ids AS id "
            f"OPTIONAL MATCH (n:`{self.label}` {{entity_id: id}}) "
            f"OPTIONAL MATCH (n)-[r:DIRECTED]-() "
            f"RETURN id AS entity_id, count(r) AS degree",
            ids=list(entity_ids))
        return {str(row["entity_id"]): int(row["degree"] or 0) for row in rows}

    def node_edges(self, entity_ids: Sequence[str]) -> dict[str, list[dict[str, str]]]:
        """Incident edge identities per node, both directions, de-duplicated.

        Direction comes from the physical `startNode`/`endNode` of the
        `:DIRECTED` edge, which is the direction the writer meant. The old
        `source`/`target` properties are not used: they are absent on every
        edge in this deployment, so falling back to them would report `""`.
        """
        if not entity_ids:
            return {}
        rows = self.run(
            f"UNWIND $ids AS id "
            f"MATCH (n:`{self.label}` {{entity_id: id}})-[r:DIRECTED]-(m) "
            f"RETURN id AS entity_id, startNode(r).entity_id AS src_id, "
            f"       endNode(r).entity_id AS tgt_id, r.relation_type AS relation_type",
            ids=list(entity_ids))
        out: dict[str, list[dict[str, str]]] = {entity_id: [] for entity_id in entity_ids}
        seen: dict[str, set[tuple[str, str, str]]] = {entity_id: set() for entity_id in entity_ids}
        for row in rows:
            entity_id = str(row["entity_id"])
            key = (str(row["src_id"] or ""), str(row["tgt_id"] or ""),
                   str(row["relation_type"] or ""))
            if key in seen[entity_id]:
                continue
            seen[entity_id].add(key)
            out[entity_id].append({"src_id": key[0], "tgt_id": key[1],
                                   "relation_type": key[2]})
        return out
    def edges(self, keys: Sequence[tuple[str, str, str]]) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
        """Edges for exact `(src, tgt, relation_type)` keys.

        Returns *lists* because the contract lets a key have several
        underlying edges that must be merged (spec §4.11); the merge itself is
        a service concern so it can be unit-tested without a driver.
        """
        if not keys:
            return {}
        rows = self.run(
            f"UNWIND $keys AS k "
            f"MATCH (a:`{self.label}` {{entity_id: k.src_id}})"
            f"-[r:DIRECTED]->(b:`{self.label}` {{entity_id: k.tgt_id}}) "
            f"WHERE coalesce(r.relation_type, '') = k.relation_type "
            f"RETURN k.src_id AS src_id, k.tgt_id AS tgt_id, "
            f"       r.relation_type AS relation_type, r.description AS description, "
            f"       r.weight AS weight, r.source_id AS source_id, "
            f"       r.file_path AS file_path, r.created_at AS created_at",
            keys=[{"src_id": s, "tgt_id": t, "relation_type": rt} for s, t, rt in keys])
        out: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for row in rows:
            key = (str(row["src_id"]), str(row["tgt_id"]), str(row["relation_type"] or ""))
            out.setdefault(key, []).append(row)
        return out

    def edges_by_pairs(self, pairs: Sequence[tuple[str, str]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
        """Edges for `(src, tgt)` regardless of type.

        Only used to serve the degraded state, where the graph carries no
        `relation_type` at all: an exact-type match can then never succeed, so
        the only honest answer is "this pair's edge(s)" and let the service
        decide whether the pair is unambiguous.
        """
        wanted = list(dict.fromkeys(pairs))
        if not wanted:
            return {}
        rows = self.run(
            f"UNWIND $pairs AS p "
            f"MATCH (a:`{self.label}` {{entity_id: p.src_id}})"
            f"-[r:DIRECTED]->(b:`{self.label}` {{entity_id: p.tgt_id}}) "
            f"RETURN p.src_id AS src_id, p.tgt_id AS tgt_id, "
            f"       r.description AS description, r.weight AS weight, "
            f"       r.source_id AS source_id, r.file_path AS file_path, "
            f"       r.created_at AS created_at, r.relation_type AS relation_type",
            pairs=[{"src_id": s, "tgt_id": t} for s, t in wanted])
        out: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in rows:
            out.setdefault((str(row["src_id"]), str(row["tgt_id"])), []).append(row)
        return out

    def relation_types_for_pairs(
            self, pairs: Iterable[tuple[str, str]]) -> dict[tuple[str, str], list[str]]:
        """`(src, tgt) → [relation_type…]`, used when Milvus lacks the column.

        Several types for one pair is normal (23 such pairs exist), so this
        returns a list and the caller decides whether the key is unambiguous.
        """
        wanted = list(dict.fromkeys(pairs))
        if not wanted:
            return {}
        rows = self.run(
            f"UNWIND $pairs AS p "
            f"MATCH (a:`{self.label}` {{entity_id: p.src_id}})"
            f"-[r:DIRECTED]->(b:`{self.label}` {{entity_id: p.tgt_id}}) "
            f"WHERE r.relation_type IS NOT NULL AND trim(toString(r.relation_type)) <> '' "
            f"RETURN p.src_id AS src_id, p.tgt_id AS tgt_id, "
            f"       collect(DISTINCT r.relation_type) AS relation_types",
            pairs=[{"src_id": s, "tgt_id": t} for s, t in wanted])
        return {(str(r["src_id"]), str(r["tgt_id"])): list(r["relation_types"] or [])
                for r in rows}

    # -------------------------------------------------------------- stats
    def relation_type_stats(self) -> dict[str, Any]:
        """Coverage of `relation_type` on edges — the P0 data gap's thermometer."""
        rows = self.run(
            f"MATCH (:`{self.label}`)-[r:DIRECTED]->(:`{self.label}`) "
            f"RETURN count(r) AS edges, "
            f"       sum(CASE WHEN r.relation_type IS NULL "
            f"                OR trim(toString(r.relation_type)) = '' THEN 1 ELSE 0 END) AS missing")
        row = rows[0] if rows else {"edges": 0, "missing": 0}
        edges, missing = int(row["edges"] or 0), int(row["missing"] or 0)
        return {"edges": edges, "missing_relation_type": missing,
                "coverage": (edges - missing) / edges if edges else 0.0}

    def counts(self) -> dict[str, int]:
        rows = self.run(
            f"MATCH (n:`{self.label}`) WITH count(n) AS nodes "
            f"MATCH (:`{self.label}`)-[r:DIRECTED]->(:`{self.label}`) "
            f"RETURN nodes, count(r) AS edges")
        row = rows[0] if rows else {"nodes": 0, "edges": 0}
        return {"nodes": int(row["nodes"] or 0), "edges": int(row["edges"] or 0)}

    # ------------------------------------------------------------ health
    def health(self) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            rows = self.run(
                f"MATCH (n:`{self.label}`) WITH count(n) AS nodes "
                f"OPTIONAL MATCH (:`{self.label}`)-[r:DIRECTED]->(:`{self.label}`) "
                f"RETURN nodes, count(r) AS edges")
            row = rows[0] if rows else {"nodes": 0, "edges": 0}
            return {"status": "ok",
                    "latency_ms": int((time.perf_counter() - started) * 1000),
                    "detail": f"label={self.label_raw} nodes={row['nodes']} edges={row['edges']}",
                    "label": self.label_raw, "label_source": self.label_source,
                    "nodes": int(row["nodes"] or 0), "edges": int(row["edges"] or 0)}
        except KbError as exc:
            return {"status": "error",
                    "latency_ms": int((time.perf_counter() - started) * 1000),
                    "detail": f"{exc.code}: {exc.message}"}
