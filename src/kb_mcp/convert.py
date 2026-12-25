"""Shared converters: backend value shapes → contract value shapes.

Every rule here is one the spec states explicitly, so they live in one module
with one implementation instead of being re-derived per adapter.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Iterable
from zoneinfo import ZoneInfo

from kb_mcp.envelope import invalid

#: The literal the writer joins multi-valued fields with. It is not a control
#: character and can therefore appear inside a description by accident — see
#: `split_refs`.
GRAPH_FIELD_SEP = "<SEP>"

#: Shortest chunk id we are willing to parse an order index out of. The writer
#: emits `<document_id>-chunk-<NNN>`; anything else is left to OpenGauss.
_CHUNK_SUFFIX = "-chunk-"

#: Placeholder for a relation type the data does not carry.
#:
#: The deployed graph has no `relation_type` property at all (0 of 292 edges),
#: so every relation-keyed answer has to say something. An empty string would
#: read as "the type is blank"; `UNKNOWN` is a value a caller can recognise,
#: and `kb_get_edges` resolves it against the pair's real edges when the data
#: later gains one. Emitted only while the data gap in §8 of the design note
#: is open — after the loader re-run this string never appears.
UNKNOWN_RELATION_TYPE = "UNKNOWN"


def split_refs(value: Any) -> list[str]:
    """`source_id` → `source_chunk_ids`.

    Order is preserved (it is the order the writer saw the chunks in) and
    empties are dropped. Duplicates are removed: the same chunk can be cited
    twice for one entity by two extraction passes, and the spec's array is a
    set of source ids.
    """
    if not value:
        return []
    if isinstance(value, (list, tuple)):
        parts = [str(part) for part in value]
    else:
        parts = str(value).split(GRAPH_FIELD_SEP)
    seen: set[str] = set()
    out: list[str] = []
    for part in parts:
        part = part.strip()
        if part and part not in seen:
            seen.add(part)
            out.append(part)
    return out


def epoch_to_iso(value: Any, tz_name: str) -> str | None:
    """Unix seconds (int) → ISO 8601 with an offset.

    The writer stores seconds; the contract wants `2026-12-01T09:00:00+08:00`.
    A missing/zero value returns `None` so the field is omitted rather than
    sent as an empty string or the 1970 epoch.
    """
    if value is None or value == "":
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    if seconds <= 0:
        return None
    zone = _zone(tz_name)
    return datetime.fromtimestamp(seconds, tz=zone).isoformat()


def _zone(tz_name: str) -> timezone | ZoneInfo:
    try:
        return ZoneInfo(tz_name)
    except Exception:  # noqa: BLE001 - a bad tz name must not take the service down
        return timezone(timedelta(hours=8))


def now_iso(tz_name: str) -> str:
    # Second precision: the contract's timestamps are for humans and for
    # ordering, and microseconds in a health payload are noise.
    return datetime.now(tz=_zone(tz_name)).isoformat(timespec="seconds")


def chunk_order_index(chunk_id: str) -> int | None:
    """Parse the order index out of `<document_id>-chunk-<NNN>`.

    Used only when OpenGauss is unavailable. It is a fallback, not the primary
    source: the index is a column there, and a chunk id that does not follow
    the writer's convention would otherwise silently read as 0.
    """
    if not chunk_id:
        return None
    position = chunk_id.rfind(_CHUNK_SUFFIX)
    if position < 0:
        return None
    tail = chunk_id[position + len(_CHUNK_SUFFIX):]
    return int(tail) if tail.isdigit() else None


def document_id_from_chunk(chunk_id: str) -> str | None:
    """`<document_id>-chunk-<NNN>` → `<document_id>`.

    Only for the no-OpenGauss path in `kb_get_documents`: without the KV store
    the document id has to come from somewhere, and the writer's chunk id is
    the only place it exists. Returns `None` when the id does not follow the
    convention, so the caller can omit the document rather than invent an id.
    """
    if not chunk_id:
        return None
    position = chunk_id.rfind(_CHUNK_SUFFIX)
    if position <= 0:
        return None
    return chunk_id[:position]


def dedupe(items: Iterable[str]) -> list[str]:
    """Order-preserving de-duplication of ids."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def require_ids(values: Any, *, limit: int, field: str) -> list[str]:
    """Validate a batch request's id list.

    The spec calls the 1000 cap a recommendation; enforces it anyway because
    the failure mode above it is a slow query that the caller's 10 s budget
    turns into a `TIMEOUT` with no clue which request was too large.
    """
    if not isinstance(values, (list, tuple)):
        raise invalid(f"{field} must be an array of strings", field=field)
    ids = [str(value) for value in values if str(value).strip()]
    if not ids:
        raise invalid(f"{field} must not be empty", field=field)
    ids = dedupe(ids)
    if len(ids) > limit:
        raise invalid(f"{field} has {len(ids)} entries; the limit is {limit}",
                      field=field, count=len(ids), limit=limit)
    return ids
