"""Settings for kb-mcp.

Everything is environment-driven: a container gets its knobs from the
environment, a checkout reads `.env`. The field names map to `KB_*` through
`env_prefix`, so `milvus_uri` is `KB_MILVUS_URI` — one naming rule, no aliases
to keep in sync.

Two values are normalised at load time rather than at use time, because three
different modules need the same answer:

* the Milvus database name (Milvus rejects anything but letters, digits and
  underscores, so a configured `apptest-database` is really `apptest_database`),
* the collection names (every tool addresses the same three collections).

A module that re-derives either one will eventually disagree with the others,
and the disagreement shows up as "collection not found" in production only.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: The spec revision this service implements. Returned in every envelope so a
#: caller can tell which contract it is talking to after a rolling deploy.
SCHEMA_VERSION = "1.4"

#: The filter keys `kb_search_chunks` accepts. Milvus answers 0 hits for an
#: unknown field instead of raising, so an unchecked typo reads as "no results"
#: rather than "bad request" — the whitelist is what makes that difference.
SUPPORTED_FILTERS = (
    "document_ids",
    "file_path",
    "file_path_prefix",
    "created_after",
    "created_before",
)


def normalize_milvus_database(name: str) -> str:
    """Milvus' own spelling of a database name.

    Milvus only accepts letters, digits and `_`. A configured hyphen is
    replaced rather than rejected, because the deployment already stores one
    and the alternative is a startup failure whose message (`database not
    found[apptest-database]`) does not mention the rename.
    """
    return "".join(c if c.isalnum() or c == "_" else "_" for c in (name or "").strip())


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="KB_",
        extra="ignore",
        case_sensitive=False,
    )

    # ------------------------------------------------------------- Milvus
    milvus_uri: str = ""
    milvus_token: str = ""
    milvus_database: str = "default"
    milvus_collection_prefix: str = "lightrag"
    milvus_model_tag: str = "bge_m3"
    #: Pool size for Milvus clients. `MilvusClient` is not documented as
    #: thread-safe, so each concurrent tool call borrows one.
    milvus_pool_size: int = Field(default=8, ge=1, le=64)

    # -------------------------------------------------------------- Neo4j
    neo4j_uri: str = ""
    neo4j_user: str = ""
    neo4j_password: str = ""
    neo4j_database: str = ""
    #: Explicit label wins. Empty means discover the label with the most nodes
    #: and log every candidate — the deployed data lives under `lightrag`
    #: while the conventional default is `base`, and a silent wrong guess
    #: returns an empty graph rather than an error.
    neo4j_label: str = ""
    neo4j_label_auto: bool = True

    # ---------------------------------------------------- OpenGauss (opt.)
    pg_dsn: str = ""
    #: `lightrag_doc_*` is keyed by `(workspace, id)`; a query without the
    #: workspace silently mixes tenants.
    pg_workspace: str = "default"
    pg_pool_size: int = Field(default=4, ge=1, le=32)

    # ----------------------------------------------------------- contract
    dimension: int = Field(default=1024, ge=1)
    metric: str = "COSINE"
    embedding_model: str = "bge-m3"
    timezone: str = "Asia/Shanghai"

    # ------------------------------------------------------------- limits
    top_k_max: int = Field(default=100, ge=1)
    query_timeout_s: float = Field(default=3.0, gt=0)
    tool_timeout_s: float = Field(default=6.0, gt=0)
    max_ids: int = Field(default=1000, ge=1)
    vector_batch: int = Field(default=256, ge=1)
    #: Vectors are emitted with this many significant digits. Full float32
    #: repr would roughly double a 1000-vector response; similarity ranking
    #: does not notice 7 digits.
    vector_precision: int = Field(default=6, ge=1, le=17)

    # ------------------------------------------------------- startup/http
    strict_startup: bool = True
    relation_type_required: bool = False
    transport: str = "streamable-http"
    http_host: str = "127.0.0.1"
    http_port: int = Field(default=8770, ge=1, le=65535)
    http_path: str = "/mcp"
    #: Reported by `kb_health` so a caller can tell which build answered.
    service_version: str = "0.1.0"
    #: Hosts allowed by the SDK's DNS-rebinding guard. Loopback only by
    #: default; a reverse proxy or LAN client needs its name added here or
    #: every request comes back 421.
    allowed_hosts: list[str] = Field(
        default_factory=lambda: ["127.0.0.1:*", "localhost:*", "[::1]:*"])
    log_level: str = "INFO"

    @field_validator("milvus_database")
    @classmethod
    def _normalize_db(cls, value: str) -> str:
        return normalize_milvus_database(value)

    @field_validator("milvus_collection_prefix", "milvus_model_tag")
    @classmethod
    def _strip_underscores(cls, value: str) -> str:
        return value.strip().strip("_ ")

    @field_validator("transport")
    @classmethod
    def _check_transport(cls, value: str) -> str:
        allowed = {"streamable-http", "stdio"}
        if value not in allowed:
            raise ValueError(f"transport must be one of {sorted(allowed)}, got {value!r}")
        return value

    @property
    def collections(self) -> dict[str, str]:
        """The three collection names, derived once.

        Shape matches the writer: `{prefix}_{kind}_{model}_{dim}d`, with the
        model tag lowercased and non-alphanumerics collapsed to `_`.
        """
        model = "".join(c if c.isalnum() else "_" for c in self.milvus_model_tag.lower())
        prefix = self.milvus_collection_prefix
        return {
            kind: f"{prefix}_{kind}_{model}_{self.dimension}d"
            for kind in ("chunks", "entities", "relationships")
        }

    @property
    def neo4j_label_resolved(self) -> str:
        return self.neo4j_label.strip() or "base"


@lru_cache(maxsize=1)
def load_settings() -> Settings:
    """Process-wide settings.

    Cached because the MCP server, every adapter and the CLI must see one
    object: a second `Settings()` would re-read `.env` and could observe a
    different environment than the one the server was built with.
    """
    return Settings()
