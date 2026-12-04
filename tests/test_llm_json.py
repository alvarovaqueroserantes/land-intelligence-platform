"""Phase 2 — robust, observable LLM JSON extraction (D-022)."""
from __future__ import annotations

import pytest

from src.runtime import llm_json as J


@pytest.fixture(autouse=True)
def _clean():
    J.reset_parse_failures()
    yield
    J.reset_parse_failures()


class _Msg:
    def __init__(self, content):
        self.content = content


# ── coerce_text ────────────────────────────────────────────────────────────


def test_coerce_text_variants() -> None:
    assert J.coerce_text("hi") == "hi"
    assert J.coerce_text(_Msg("hello")) == "hello"
    assert J.coerce_text(_Msg([{"text": "a"}, {"text": "b"}])) == "ab"
    assert J.coerce_text(None) == ""


# ── extract_json ─────────────────────────────────────────────────────────────


def test_direct_object_and_list() -> None:
    assert J.extract_json('{"a": 1}') == {"a": 1}
    assert J.extract_json("[1, 2, 3]") == [1, 2, 3]


def test_fenced_json() -> None:
    assert J.extract_json('```json\n{"a": 1}\n```', expect=dict) == {"a": 1}
    assert J.extract_json('```\n["x", "y"]\n```', expect=list) == ["x", "y"]


def test_prose_wrapped_json() -> None:
    assert J.extract_json('Sure! Here it is: {"sar_match": "yes", "confidence": 0.9} done') == {
        "sar_match": "yes",
        "confidence": 0.9,
    }


def test_nested_balanced_span() -> None:
    assert J.extract_json('prefix {"a": {"b": [1, 2]}, "c": 3} suffix') == {
        "a": {"b": [1, 2]},
        "c": 3,
    }


def test_type_expectation_mismatch_returns_none() -> None:
    assert J.extract_json('{"a": 1}', expect=list) is None
    assert J.extract_json("[1,2]", expect=dict) is None


def test_unparseable_returns_none() -> None:
    assert J.extract_json("not json at all") is None
    assert J.extract_json("") is None
    assert J.extract_json("```json\n{bad json}\n```") is None


# ── loud_extract_json (observability) ────────────────────────────────────────


def test_loud_records_failure() -> None:
    assert J.loud_extract_json("garbage", expect=dict, context="unit") is None
    assert J.get_parse_failures().get("unit") == 1
    # a second failure increments
    J.loud_extract_json("still garbage", expect=dict, context="unit")
    assert J.get_parse_failures().get("unit") == 2


def test_loud_success_does_not_record() -> None:
    out = J.loud_extract_json(_Msg('{"ok": true}'), expect=dict, context="unit")
    assert out == {"ok": True}
    assert J.get_parse_failures().get("unit") is None
