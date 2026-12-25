"""Filter compilation for `kb_search_chunks`.

The contract's `filters` object is a small, closed vocabulary, and compiling it
here is what makes an unknown key an `INVALID_ARGUMENT` instead of zero hits:
Milvus evaluates an expression over a field that does not exist as *no match*,
not as an error, so an unvalidated typo is indistinguishable from "nothing is
relevant". The two behaviours look the same to a caller and only one is true.

Values are interpolated into the expression (Milvus has no bind parameters for
`filter`), so every value is escaped at the single point where that happens.
"""
from __future__ import annotations

from typing import Any

from kb_mcp.config import SUPPORTED_FILTERS
from kb_mcp.envelope import invalid

#: Which keys each collection can actually evaluate. The entities and
#: relationships collections have `file_path` and `created_at` but no
#: `full_doc_id`, so accepting `document_ids` there would compile into an
#: expression over a missing field — Milvus answers zero hits instead of
#: raising, which is the "your typo looks like no results" failure again.
FILTERS_BY_KIND: dict[str, tuple[str, ...]] = {
    "chunks": SUPPORTED_FILTERS,
    "entities": ("file_path", "file_path_prefix", "created_after", "created_before"),
    "relationships": ("file_path", "file_path_prefix", "created_after", "created_before"),
}


def quote_literal(value: str) -> str:
    """Escape and quote a string literal for a Milvus boolean expression.

    Backslash first, then the double quote: doing it in the other order would
    re-escape the backslash the quote escape just introduced. This is the only
    place a value becomes part of an expression, so it is the only place that
    has to be right.
    """
    escaped = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def compile_filters(filters: Any, *, kind: str = "chunks", timezone=None) -> str:
    """`filters` dict → Milvus expression string (empty when no filters).

    Accepts `None` and `{}` as "no filters" because the spec makes the object
    optional with a default of `{}`.
    """
    if filters is None:
        return ""
    if not isinstance(filters, dict):
        raise invalid("filters must be an object", filters_type=type(filters).__name__)

    supported = FILTERS_BY_KIND.get(kind, SUPPORTED_FILTERS)
    unknown = sorted(set(filters) - set(supported))
    if unknown:
        # Naming the supported keys is the difference between a caller fixing
        # the typo and a caller filing a bug about empty results.
        raise invalid(
            f"unsupported filter key(s) for {kind}: {', '.join(unknown)}",
            unsupported=unknown, supported=list(supported), kind=kind)

    clauses: list[str] = []

    document_ids = filters.get("document_ids")
    if document_ids is not None:
        if not isinstance(document_ids, (list, tuple)) or not document_ids:
            raise invalid("filters.document_ids must be a non-empty array")
        clauses.append("full_doc_id in [%s]" % ", ".join(quote_literal(i) for i in document_ids))

    file_path = filters.get("file_path")
    if file_path is not None:
        if not isinstance(file_path, str) or not file_path:
            raise invalid("filters.file_path must be a non-empty string")
        clauses.append(f"file_path == {quote_literal(file_path)}")

    prefix = filters.get("file_path_prefix")
    if prefix is not None:
        if not isinstance(prefix, str) or not prefix:
            raise invalid("filters.file_path_prefix must be a non-empty string")
        # `like` treats `%` and `_` as wildcards. A caller passing a literal
        # path prefix containing either would silently widen the match, so
        # they are escaped with backslashes (Milvus' LIKE escape character).
        literal = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        clauses.append(f'file_path like "{literal}%"')

    for key, comparison in (("created_after", ">"), ("created_before", "<")):
        if key not in filters:
            continue
        seconds = _epoch(filters[key], key)
        clauses.append(f"created_at {comparison} {seconds}")

    return " and ".join(clauses)


def _epoch(value: Any, field: str) -> int:
    """Coerce a `created_after`/`created_before` value to Unix seconds.

    Accepts an ISO 8601 string or an integer. The spec's filter object is
    loosely defined, and callers naturally write an ISO timestamp because that
    is what every response field uses; refusing it would be a papercut.
    """
    from datetime import datetime

    if isinstance(value, bool):
        raise invalid(f"filters.{field} must be an ISO 8601 string or epoch seconds")
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return int(text)
        try:
            return int(datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp())
        except ValueError as exc:
            raise invalid(f"filters.{field} is not a valid timestamp: {value!r}") from exc
    raise invalid(f"filters.{field} must be an ISO 8601 string or epoch seconds")
