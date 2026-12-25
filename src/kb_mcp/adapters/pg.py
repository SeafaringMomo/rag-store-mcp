"""OpenGauss adapter (optional): document and chunk metadata from LightRAG's KV.

This backend supplies what Milvus cannot: `chunk_order_index` and the document
`file_path`/`doc_name` pair. It is optional — the spec allows deriving the
document set from Milvus chunks — so every failure here degrades instead of
failing the tool, except when the caller explicitly required PG.

Two details that are not visible from the table names in the spec document:

* **Table names are lower-case.** The DDL is emitted unquoted, so PostgreSQL
  and OpenGauss fold `LIGHTRAG_DOC_FULL` to `lightrag_doc_full`. Querying the
  upper-case spelling errors out with "relation does not exist".
* **Every query carries `workspace`.** The primary key is `(workspace, id)`;
  without the filter, a multi-workspace deployment mixes tenants.
"""
from __future__ import annotations

import logging
from typing import Any, Iterable, Sequence

from kb_mcp.config import Settings
from kb_mcp.envelope import KbError

logger = logging.getLogger(__name__)

DOC_FULL = "lightrag_doc_full"
DOC_CHUNKS = "lightrag_doc_chunks"


class PgAdapter:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._pool = None

    @property
    def enabled(self) -> bool:
        return bool(self.settings.pg_dsn)

    def _get_pool(self):
        if self._pool is None:
            from psycopg_pool import ConnectionPool

            dsn = self.settings.pg_dsn
            self._pool = ConnectionPool(
                dsn, min_size=1, max_size=self.settings.pg_pool_size,
                timeout=self.settings.query_timeout_s, open=False,
                kwargs={"autocommit": True},
            )
            self._pool.open(wait=True, timeout=self.settings.query_timeout_s)
        return self._pool

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def _fetch(self, sql: str, params: Sequence[Any], action: str) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        try:
            # Server-side statement_timeout as well as the pool timeout: the
            # pool timeout frees the client thread, the server timeout stops
            # the query on the database side.
            with self._get_pool().connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(f"SET LOCAL statement_timeout = "
                                f"{int(self.settings.query_timeout_s * 1000)}")
                    cur.execute(sql, params)
                    columns = [d.name for d in cur.description or []]
                    return [dict(zip(columns, row)) for row in cur.fetchall()]
        except KbError:
            raise
        except Exception as exc:  # noqa: BLE001 - psycopg/pool error types vary by version
            name = type(exc).__name__
            logger.warning("OpenGauss %s failed: %s: %s", action, name, exc)
            return []  # degrade: callers fall back to Milvus

    # -------------------------------------------------------------- reads
    def documents(self, document_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        ids = list(dict.fromkeys(document_ids))
        if not ids or not self.enabled:
            return {}
        rows = self._fetch(
            f"SELECT id, doc_name FROM {DOC_FULL} WHERE workspace = %s AND id = ANY(%s)",
            [self.settings.pg_workspace, ids], "documents")
        return {str(row["id"]): {"document_id": str(row["id"]),
                                 "file_path": str(row["doc_name"] or "")} for row in rows}

    def chunk_orders(self, chunk_ids: Iterable[str]) -> dict[str, int]:
        """`chunk_id → chunk_order_index`.

        Only what Milvus lacks: content and file_path already came from the
        vector store, so asking PG for them would be a second source of truth
        for the same string.
        """
        ids = list(dict.fromkeys(chunk_ids))
        if not ids or not self.enabled:
            return {}
        rows = self._fetch(
            f"SELECT id, chunk_order_index FROM {DOC_CHUNKS} "
            f"WHERE workspace = %s AND id = ANY(%s)",
            [self.settings.pg_workspace, ids], "chunk_orders")
        return {str(row["id"]): int(row["chunk_order_index"] or 0) for row in rows}

    # ------------------------------------------------------------- health
    def health(self) -> dict[str, Any]:
        if not self.enabled:
            return {"status": "disabled", "detail": "KB_PG_DSN is empty"}
        rows = self._fetch("SELECT 1 AS ok", [], "health")
        if rows:
            return {"status": "ok", "detail": f"workspace={self.settings.pg_workspace}"}
        return {"status": "degraded",
                "detail": "configured but unreachable; documents fall back to Milvus"}
