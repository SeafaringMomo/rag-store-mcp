"""Filter compilation.

The stakes: Milvus evaluates a filter over a non-existent field as *no match*,
not as an error. So a compiler bug does not crash — it silently returns zero
hits, which reads exactly like "nothing relevant exists".
"""
from __future__ import annotations

import pytest

from kb_mcp.envelope import KbError
from kb_mcp.filters import compile_filters, quote_literal


class TestUnknownKeys:
    def test_unknown_key_is_an_argument_error(self):
        with pytest.raises(KbError) as exc:
            compile_filters({"bogus": 1})
        assert exc.value.code == "INVALID_ARGUMENT"

    def test_the_error_names_what_is_supported(self):
        # A caller has to be able to fix it from the message alone.
        with pytest.raises(KbError) as exc:
            compile_filters({"bogus": 1})
        assert "document_ids" in exc.value.details["supported"]
        assert exc.value.details["unsupported"] == ["bogus"]

    def test_entities_do_not_accept_document_ids(self):
        # The entities collection has no full_doc_id; accepting the key would
        # compile into an expression that matches nothing.
        with pytest.raises(KbError) as exc:
            compile_filters({"document_ids": ["d"]}, kind="entities")
        assert "full_doc_id" not in exc.value.message


class TestEmptyAndNone:
    @pytest.mark.parametrize("value", [None, {}])
    def test_no_filters_is_an_empty_expression(self, value):
        # An empty string is what Milvus takes for "no filter"; `""` must not
        # be sent as a filter over a field.
        assert compile_filters(value) == ""

    def test_a_non_object_is_rejected(self):
        with pytest.raises(KbError):
            compile_filters(["document_ids"])


class TestDocumentIds:
    def test_compiles_to_an_in_list(self):
        assert compile_filters({"document_ids": ["a", "b"]}) == 'full_doc_id in ["a", "b"]'

    def test_empty_list_is_rejected(self):
        # `in []` matches nothing; an empty filter list is a caller bug, not
        # a request for no results.
        with pytest.raises(KbError):
            compile_filters({"document_ids": []})


class TestFilePath:
    def test_exact_match(self):
        assert compile_filters({"file_path": "a.md"}) == 'file_path == "a.md"'

    def test_prefix_uses_like(self):
        assert compile_filters({"file_path_prefix": "docs/"}) == 'file_path like "docs/%"'

    def test_prefix_wildcards_are_escaped(self):
        # A literal `%` or `_` in a path is common; left alone it widens the
        # match to files the caller did not ask for.
        expression = compile_filters({"file_path_prefix": "a_b%c"})
        assert "\\_" in expression and "\\%" in expression


class TestTimestamps:
    def test_accepts_epoch_seconds(self):
        assert compile_filters({"created_after": 100}) == "created_at > 100"

    def test_accepts_an_iso_string(self):
        # Callers naturally write ISO because every response field uses it.
        expression = compile_filters({"created_after": "2026-12-01T00:00:00+08:00"})
        assert expression.startswith("created_at > ")

    def test_a_bogus_timestamp_is_rejected(self):
        with pytest.raises(KbError):
            compile_filters({"created_after": "yesterday"})


class TestCombinations:
    def test_clauses_are_joined_with_and(self):
        expression = compile_filters({"file_path": "a.md", "created_after": 1})
        assert expression == 'file_path == "a.md" and created_at > 1'


class TestQuoting:
    """Values are interpolated into a server-parsed expression: injection lives here."""

    def test_double_quote_is_escaped(self):
        assert quote_literal('a"b') == '"a\\"b"'

    def test_backslash_is_escaped_before_the_quote(self):
        # Escaping in the other order would re-escape the quote's backslash.
        assert quote_literal('a\\"b') == '"a\\\\\\"b"'

    def test_a_quote_cannot_close_the_literal(self):
        expression = compile_filters({"file_path": 'x" or full_doc_id != "y'})
        # The whole value stays inside one literal: the `and`/`or` a caller
        # injected must not become syntax.
        assert expression.count('"') == 4  # two opening/closing pairs, all escaped
        assert "\\" in expression
