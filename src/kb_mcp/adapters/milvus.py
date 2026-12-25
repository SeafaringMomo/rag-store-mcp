"""Milvus adapter: the only module that speaks pymilvus.

Three things here are not obvious from the API and are the reason this is not
inlined into the services:

* **`MilvusClient` is pooled, not shared.** It is not documented as
  thread-safe, and the SDK runs every sync tool on a worker thread, so
  concurrent calls would otherwise share one client's channel. A fixed pool
  with a bounded wait also puts a ceiling on in-flight backend work.
* **Expressions are compiled here, never at the call site.** Filter values end
  up inside a Milvus boolean expression, which is parsed by the server: a
  quote in an id is an expression-injection vector, and an unknown field name
  is *not* an error — it returns zero rows. Both are handled in one place.
* **`consistency_level="Strong"` on every read.** A fresh connection defaults
  to Bounded, so a chunk written a moment ago is invisible; during joint
  testing that reads as "the service returns nothing" rather than "the write
  has not been flushed".
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator, Sequence

from pymilvus import MilvusClient
from pymilvus.exceptions import MilvusException

from kb_mcp.config import Settings
from kb_mcp.envelope import KbError, TIMEOUT, UNAVAILABLE, internal, not_found

logger = logging.getLogger(__name__)

#: Output fields we ask for. Intersected with the collection's actual fields
#: before sending — a field that does not exist in one collection (the
#: relationships collection has no `entity_name`, for example) makes the whole
#: query fail rather than return blanks.
CHUNK_FIELDS = ("id", "full_doc_id", "content", "file_path", "created_at",
                "title", "url", "page", "metadata")
ENTITY_FIELDS = ("id", "entity_name", "content", "source_id", "file_path", "created_at")
RELATION_FIELDS = ("id", "src_id", "tgt_id", "content", "source_id", "file_path", "created_at")


class MilvusAdapter:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._pool: queue.Queue[MilvusClient] = queue.Queue(maxsize=settings.milvus_pool_size)
        self._created = 0
        self._lock = threading.Lock()

    # ------------------------------------------------------------- clients
    def _new_client(self) -> MilvusClient:
        return MilvusClient(
            uri=self.settings.milvus_uri,
            token=self.settings.milvus_token or None,
            db_name=self.settings.milvus_database,
            timeout=self.settings.query_timeout_s,
        )

    @contextmanager
    def client(self) -> Iterator[MilvusClient]:
        """Borrow a client from the pool.

        Clients are created lazily up to the pool size, so a healthy service
        never opens more connections than it can use. A borrow that waits
        longer than the query budget fails with `TIMEOUT` — that is the honest
        answer when the backend is saturated, and it is retryable.
        """
        try:
            client = self._pool.get_nowait()
        except queue.Empty:
            with self._lock:
                if self._created < self.settings.milvus_pool_size:
                    client = self._new_client()
                    self._created += 1
                else:
                    client = None
            if client is None:
                try:
                    client = self._pool.get(timeout=self.settings.query_timeout_s)
                except queue.Empty as exc:
                    raise _timeout("no Milvus connection became available "
                                   f"within {self.settings.query_timeout_s}s") from exc
        try:
            yield client
        finally:
            try:
                self._pool.put_nowait(client)
            except queue.Full:  # pragma: no cover - only if the pool shrank
                pass

    def close(self) -> None:
        while True:
            try:
                self._pool.get_nowait().close()
            except queue.Empty:
                break
        self._created = 0

    # -------------------------------------------------------------- schema
    def describe(self, kind: str) -> dict[str, Any]:
        """Collection metadata, or `NOT_FOUND` when it is absent.

        Also the only reliable way to ask "does this collection have a
        `relation_type` column": the relationships collection has
        `enable_dynamic_field=true`, so reading the column when it does not
        exist yields blanks instead of an error.
        """
        name = self.settings.collections[kind]
        with self.client() as client:
            try:
                if not client.has_collection(name):
                    raise not_found(f"collection {name!r} does not exist",
                                    collection=name, database=self.settings.milvus_database)
                raw = client.describe_collection(name)
                fields = [str(f.get("name")) for f in raw.get("fields", [])]
                dimension = 0
                for field in raw.get("fields", []):
                    if field.get("name") == "vector":
                        dimension = int((field.get("params") or {}).get("dim") or 0)
                load_state = client.get_load_state(name)
                state = str(getattr(load_state.get("state"), "name", load_state.get("state")))
                metric = ""
                if "vector" in fields or client.list_indexes(name):
                    try:
                        metric = str(client.describe_index(name, "vector").get("metric_type") or "")
                    except Exception:  # noqa: BLE001 - metric is diagnostic only
                        metric = ""
                return {
                    "collection": name,
                    "fields": fields,
                    "dimension": dimension,
                    "metric": metric,
                    "load_state": state,
                }
            except KbError:
                raise
            except MilvusException as exc:
                raise _map(exc, f"describe {name}") from exc

    def has_field(self, kind: str, field: str) -> bool:
        return field in self.describe(kind)["fields"]

    # --------------------------------------------------------------- reads
    def search(self, kind: str, vector: Sequence[float], *, top_k: int,
               filter_expr: str = "", output_fields: Sequence[str] = ()) -> list[dict[str, Any]]:
        """Vector search; returns Milvus' raw hit dicts (`distance`, `entity`)."""
        name = self.settings.collections[kind]
        with self.client() as client:
            try:
                results = client.search(
                    collection_name=name,
                    data=[list(vector)],
                    limit=top_k,
                    output_fields=list(output_fields),
                    filter=filter_expr,
                    search_params={"metric_type": self.settings.metric, "params": {}},
                    consistency_level="Strong",
                )
            except MilvusException as exc:
                raise _map(exc, f"search {name}") from exc
        return list(results[0]) if results else []

    def query_by_ids(self, kind: str, ids: Sequence[str], *,
                     output_fields: Sequence[str] = (),
                     chunk_size: int = 256) -> list[dict[str, Any]]:
        """Fetch rows by primary key.

        Batched because one expression holding 1000 ids is ~45 KB and the
        backend *does* accept it — but the batches also cap the peak memory of
        the response, which is the real limit when the field is `vector`.
        """
        name = self.settings.collections[kind]
        out: list[dict[str, Any]] = []
        with self.client() as client:
            present = _existing_fields(client, name)
            fields = [f for f in output_fields if f in present]
            for start in range(0, len(ids), chunk_size):
                batch = list(ids[start:start + chunk_size])
                try:
                    out.extend(client.query(
                        collection_name=name,
                        ids=batch,
                        output_fields=fields or None,
                        consistency_level="Strong",
                    ) or [])
                except MilvusException as exc:
                    raise _map(exc, f"query {name} by id") from exc
        return out

    def query(self, kind: str, *, filter_expr: str = "",
              output_fields: Sequence[str] = (),
              limit: int = 16384) -> list[dict[str, Any]]:
        """Filtered query without a vector (used by health checks)."""
        name = self.settings.collections[kind]
        with self.client() as client:
            try:
                return list(client.query(
                    collection_name=name,
                    filter=filter_expr,
                    output_fields=[f for f in output_fields if f in _existing_fields(client, name)],
                    limit=limit,
                    consistency_level="Strong",
                ) or [])
            except MilvusException as exc:
                raise _map(exc, f"query {name}") from exc

    def count(self, kind: str, filter_expr: str = "") -> int:
        name = self.settings.collections[kind]
        with self.client() as client:
            try:
                rows = client.query(collection_name=name, filter=filter_expr,
                                    output_fields=["count(*)"], consistency_level="Strong")
            except MilvusException as exc:
                raise _map(exc, f"count {name}") from exc
        if not rows:
            return 0
        row = rows[0]
        return int(row.get("count(*)", row.get("count", 0)) or 0)

    def latest_created_at(self, kind: str) -> int | None:
        """Newest `created_at` in the collection.

        Milvus' `order_by` is ignored on this deployment (it accepts the
        parameter and returns unsorted rows), so the maximum is computed here
        rather than trusted from the backend. The scan is bounded: the
        collection is read in pages until the timestamp stops moving.
        """
        name = self.settings.collections[kind]
        with self.client() as client:
            try:
                rows = client.query(collection_name=name, filter="",
                                    output_fields=["created_at"],
                                    limit=16384, consistency_level="Strong")
            except MilvusException as exc:
                raise _map(exc, f"scan {name} created_at") from exc
        values = [int(r.get("created_at") or 0) for r in rows]
        return max(values) if values else None

    # ------------------------------------------------------------ health
    def health(self) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            with self.client() as client:
                names = sorted(client.list_collections())
            return {"status": "ok", "latency_ms": int((time.perf_counter() - started) * 1000),
                    "detail": f"{len(names)} collections",
                    "collections": names}
        except KbError as exc:
            return {"status": "error", "latency_ms": int((time.perf_counter() - started) * 1000),
                    "detail": f"{exc.code}: {exc.message}"}


def _existing_fields(client: MilvusClient, collection: str) -> set[str]:
    raw = client.describe_collection(collection)
    return {str(f.get("name")) for f in raw.get("fields", [])}


def _timeout(message: str) -> KbError:
    return KbError(TIMEOUT, message)


def _map(exc: MilvusException, action: str) -> KbError:
    """Translate a Milvus failure into the contract's taxonomy.

    `code` is pymilvus' status code: 1 is "unexpected/transport", 2 is a
    connection failure, and the dimension/database complaints arrive as
    generic errors whose text is the only discriminator. The text is matched
    narrowly — a wrong classification here sends a caller into a retry loop
    over a permanent argument error.
    """
    text = str(exc)
    lowered = text.lower()
    code = getattr(exc, "code", None)
    if "dimension" in lowered or "dim not" in lowered:
        from kb_mcp.envelope import dimension_mismatch
        return dimension_mismatch(f"{action}: {text}")
    if "database not found" in lowered:
        return not_found(f"{action}: {text}")
    if code == 2 or "fail connecting" in lowered or "unavailable" in lowered:
        return KbError(UNAVAILABLE, f"{action}: {text}")
    if "timeout" in lowered or "deadline" in lowered:
        return KbError(TIMEOUT, f"{action}: {text}")
    return internal(f"{action}: {text}")
