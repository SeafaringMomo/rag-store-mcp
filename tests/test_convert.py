"""Value conversions: the rules in spec §3 and §6.

Each test names the contract sentence it enforces, because a future reader
deleting one needs to know which requirement it was protecting.
"""
from __future__ import annotations

import pytest

from kb_mcp.convert import (
    UNKNOWN_RELATION_TYPE,
    chunk_order_index,
    document_id_from_chunk,
    epoch_to_iso,
    now_iso,
    require_ids,
    split_refs,
)
from kb_mcp.envelope import KbError


class TestSplitRefs:
    """Multi-value fields are arrays, never separator-joined strings (§3.1.3)."""

    def test_splits_on_the_writer_separator(self):
        assert split_refs("a-chunk-1<SEP>b-chunk-2") == ["a-chunk-1", "b-chunk-2"]

    def test_single_value_has_no_separator(self):
        assert split_refs("only-one") == ["only-one"]

    def test_missing_value_is_an_empty_list_not_none(self):
        # An empty array is a valid `source_chunk_ids`; None would serialise
        # as null and break a caller that iterates it.
        assert split_refs(None) == []
        assert split_refs("") == []

    def test_duplicates_collapse_but_order_is_kept(self):
        # Two extraction passes can cite the same chunk; the array is a set
        # of source ids.
        assert split_refs("b<SEP>a<SEP>b") == ["b", "a"]

    def test_empty_segments_are_dropped(self):
        # A trailing separator is a writer bug that should not become an
        # empty chunk id in the response.
        assert split_refs("a<SEP><SEP>b") == ["a", "b"]

    def test_accepts_a_list_from_a_future_writer(self):
        assert split_refs(["a", "a", "b"]) == ["a", "b"]


class TestEpochToIso:
    """Times are ISO 8601 with an offset (§3.1.2)."""

    def test_seconds_become_an_offset_string(self):
        assert epoch_to_iso(1797923642, "Asia/Shanghai") == "2026-12-22T15:14:02+08:00"

    def test_utc_timezone_is_honoured(self):
        assert epoch_to_iso(1797923642, "UTC") == "2026-12-22T07:14:02+00:00"

    @pytest.mark.parametrize("value", [None, "", 0, -5, "not-a-number"])
    def test_missing_or_bogus_is_none_so_the_field_is_omitted(self, value):
        # The spec says omit or null, never an empty string (§3.1.2), and the
        # 1970 epoch is not a timestamp anyone meant.
        assert epoch_to_iso(value, "Asia/Shanghai") is None

    def test_an_unknown_zone_falls_back_instead_of_raising(self):
        # A bad KB_TIMEZONE must not take down every tool that formats a time.
        assert epoch_to_iso(1797923642, "Not/AZone").endswith("+08:00")


def test_now_iso_has_second_precision():
    # Microseconds in a health payload are noise and make golden-file tests
    # impossible. Assert on the absence of a fractional part rather than on
    # the colon count: the offset's own colon (`+08:00`) is part of the format.
    value = now_iso("Asia/Shanghai")
    time_part = value.split("T", 1)[1]
    assert "." not in time_part
    assert "+" in value


class TestChunkOrderIndex:
    """`chunk_order_index` is optional (§3.2); the id suffix is the fallback."""

    def test_parses_the_writer_convention(self):
        assert chunk_order_index("091dce18e7-chunk-012") == 12

    def test_returns_none_for_a_non_conventional_id(self):
        # None omits the field; 0 would claim "first chunk", which is wrong.
        assert chunk_order_index("ent-abc123") is None
        assert chunk_order_index("doc-chunk-xyz") is None
        assert chunk_order_index("") is None

    def test_the_last_occurrence_wins(self):
        # A document id could itself contain "-chunk-"; the suffix is last.
        assert chunk_order_index("a-chunk-1-chunk-7") == 7


class TestDocumentIdFromChunk:
    def test_strips_the_suffix(self):
        assert document_id_from_chunk("091dce18e7-chunk-000") == "091dce18e7"

    def test_returns_none_when_there_is_no_document_part(self):
        assert document_id_from_chunk("-chunk-000") is None
        assert document_id_from_chunk("plain-id") is None


class TestRequireIds:
    """Batch-id validation: dedupe, cap, and never an empty request."""

    def test_dedupes_and_preserves_order(self):
        assert require_ids(["b", "a", "b"], limit=10, field="ids") == ["b", "a"]

    def test_empty_is_an_argument_error(self):
        with pytest.raises(KbError) as exc:
            require_ids([], limit=10, field="chunk_ids")
        assert exc.value.code == "INVALID_ARGUMENT"

    def test_whitespace_only_ids_are_dropped(self):
        with pytest.raises(KbError):
            require_ids(["   "], limit=10, field="chunk_ids")

    def test_over_the_cap_is_rejected_not_truncated(self):
        # Truncating would answer a different question than the caller asked.
        with pytest.raises(KbError) as exc:
            require_ids([f"id-{i}" for i in range(11)], limit=10, field="chunk_ids")
        assert exc.value.code == "INVALID_ARGUMENT"
        assert exc.value.details["count"] == 11

    def test_a_non_array_is_rejected(self):
        with pytest.raises(KbError):
            require_ids("not-a-list", limit=10, field="chunk_ids")


def test_unknown_relation_type_is_a_named_constant():
    # The sentinel is part of the observable API while the data gap is open;
    # a test pins its spelling so it cannot drift silently.
    assert UNKNOWN_RELATION_TYPE == "UNKNOWN"
