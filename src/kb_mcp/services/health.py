"""`kb_health` and the startup preflight.

Health answers two different questions and must not conflate them:

* "can a caller use this service right now?" — a dead Milvus or Neo4j means
  `UNAVAILABLE`, because every tool above them would fail;
* "will it answer correctly?" — a missing `relation_type` or an absent
  OpenGauss degrades two tools but breaks nothing, so `status="degraded"`
  with `ok=true`.

Collapsing the second into the first would make a deployment with a known,
documented data gap look down, and callers would start failing over.

The preflight is the same checks run once at startup, where they can refuse to
start instead of answering slowly and wrongly.
"""
from __future__ import annotations

import logging
import time

from kb_mcp.config import SCHEMA_VERSION, SUPPORTED_FILTERS
from kb_mcp.container import Container
from kb_mcp.convert import epoch_to_iso, now_iso
from kb_mcp.envelope import KbError, UNAVAILABLE, unavailable
from kb_mcp.models import DescribeData, HealthData

logger = logging.getLogger(__name__)

#: Coverage below this is reported as degraded. Not 1.0: a single edge written
#: by hand without the property should not flip the whole service to degraded,
#: but a systematic gap (which is what we have now: 0.0) must be loud.
COVERAGE_FLOOR = 0.99


def health(container: Container) -> HealthData:
    started = time.perf_counter()
    settings = container.settings
    components: dict[str, HealthData.Component] = {}

    milvus = container.milvus.health()
    components["milvus"] = HealthData.Component(
        status=milvus["status"], detail=milvus.get("detail", ""))

    neo4j = container.neo4j.health()
    components["neo4j"] = HealthData.Component(
        status=neo4j["status"], detail=neo4j.get("detail", ""))

    pg = container.pg.health()
    components["opengauss"] = HealthData.Component(
        status=pg["status"], detail=pg.get("detail", ""))

    # A core backend being down is a service-down answer: the caller's own
    # retry logic keys on UNAVAILABLE, and reporting ok=true here would make
    # it treat a dead service as healthy.
    for name in ("milvus", "neo4j"):
        if components[name].status != "ok":
            raise unavailable(f"{name} is unavailable: {components[name].detail}",
                              component=name)

    degraded_reasons: list[str] = []

    # relation_type coverage: the spec requires it on two tools, and the
    # current data has none. This is a data state, not a service state.
    try:
        stats = container.neo4j.relation_type_stats()
        components["relation_type"] = HealthData.Component(
            status="ok" if stats["coverage"] >= COVERAGE_FLOOR else "degraded",
            detail=f"coverage={stats['coverage']:.3f} "
                   f"edges={stats['edges']} missing={stats['missing_relation_type']}")
        if stats["coverage"] < COVERAGE_FLOOR:
            if settings.relation_type_required:
                raise unavailable(
                    "relation_type coverage is below the required threshold",
                    coverage=stats["coverage"], missing=stats["missing_relation_type"])
            if stats["edges"]:
                degraded_reasons.append(
                    f"relation_type missing on {stats['missing_relation_type']}/"
                    f"{stats['edges']} edges")
    except KbError as exc:
        if exc.code == UNAVAILABLE and settings.relation_type_required:
            raise
        components["relation_type"] = HealthData.Component(
            status="degraded", detail=f"{exc.code}: {exc.message}")
        degraded_reasons.append("relation_type coverage unknown")

    if components["opengauss"].status == "degraded":
        degraded_reasons.append("opengauss unreachable; documents fall back to Milvus")

    status = "degraded" if degraded_reasons else "ok"
    if degraded_reasons:
        logger.warning("health degraded: %s", "; ".join(degraded_reasons))
    return HealthData(
        status=status,
        latency_ms=int((time.perf_counter() - started) * 1000),
        version=settings.service_version,
        timestamp=now_iso(settings.timezone),
        components=components,
    )


def describe(container: Container) -> DescribeData:
    settings = container.settings
    collections = settings.collections

    updated: int | None = None
    try:
        updated = container.milvus.latest_created_at("chunks")
    except KbError as exc:
        # Describe is a diagnostic call: reporting the contract even when the
        # timestamp is unavailable is more useful than failing outright.
        logger.warning("describe: created_at scan failed: %s", exc.message)

    return DescribeData(
        embedding_model=settings.embedding_model,
        dimension=settings.dimension,
        metric=settings.metric,
        index_updated_at=epoch_to_iso(updated, settings.timezone),
        supported_filters=list(SUPPORTED_FILTERS),
        collections=dict(collections),
        neo4j_label=container.neo4j.label_raw,
        neo4j_label_source=container.neo4j.label_source,
        schema_version=SCHEMA_VERSION,
    )


def preflight(container: Container) -> list[str]:
    """Startup checks. Returns problems; raises nothing.

    Every problem is collected rather than short-circuiting, because a
    misconfigured deployment usually has more than one and fixing them one
    restart at a time is how an afternoon disappears.
    """
    settings = container.settings
    problems: list[str] = []

    for kind, name in settings.collections.items():
        try:
            info = container.milvus.describe(kind)
        except KbError as exc:
            problems.append(f"milvus {kind}: {exc.code}: {exc.message}")
            continue
        if info["dimension"] != settings.dimension:
            problems.append(
                f"milvus {kind}: collection {name} is {info['dimension']}-dimensional, "
                f"KB_DIMENSION is {settings.dimension}")
        if info["metric"] and info["metric"].upper() != settings.metric.upper():
            problems.append(
                f"milvus {kind}: index metric is {info['metric']}, "
                f"KB_METRIC is {settings.metric}")
        if info["load_state"] and info["load_state"] != "Loaded":
            problems.append(f"milvus {kind}: collection state is {info['load_state']}")

    try:
        stats = container.neo4j.relation_type_stats()
        label = container.neo4j.label_raw
        source = container.neo4j.label_source
        logger.info("neo4j label=%s source=%s edges=%d relation_type_coverage=%.3f",
                    label, source, stats["edges"], stats["coverage"])
        if stats["edges"] and stats["coverage"] < COVERAGE_FLOOR:
            message = (f"neo4j: relation_type on {stats['edges'] - stats['missing_relation_type']}"
                       f"/{stats['edges']} edges (label={label}); "
                       f"kb_search_relationships and kb_get_edges are non-conformant")
            # A data gap is a problem only when the deployment says it must
            # not exist; otherwise it is logged and surfaces via kb_health.
            if settings.relation_type_required:
                problems.append(message)
            else:
                logger.warning("%s", message)
    except KbError as exc:
        problems.append(f"neo4j: {exc.code}: {exc.message}")

    if settings.pg_dsn:
        pg = container.pg.health()
        if pg["status"] != "ok":
            problems.append(f"opengauss: {pg['status']}: {pg.get('detail', '')}")
    else:
        logger.info("opengauss not configured; chunk order falls back to chunk_id parsing")

    return problems
