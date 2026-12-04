"""P6.2 — OpenAI strict-mode JSON-Schema transformer tests.

Locks the invariants OpenAI ``response_format={"strict": true}`` mode
requires of any ``json_schema.schema`` payload we send:

  1. ``additionalProperties: false`` at every object level.
  2. Every key in ``properties`` also listed in ``required``.
  3. Unsupported draft-2020 keywords stripped (``default``, ``format``,
     ``minLength``, ``minimum``, etc.).
  4. ``anyOf`` / ``$defs`` / nested arrays-of-objects all walked.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from src.agentic_layer.claude_provider import _to_openai_strict_schema


class _Inner(BaseModel):
    score: float = Field(default=0.5, ge=0.0, le=1.0)
    note: str | None = None


class _Outer(BaseModel):
    name: str = Field(..., min_length=1)
    inner: _Inner
    tags: list[str] = Field(default_factory=list)
    optional_extra: str | None = None


def test_root_object_gets_strict_invariants():
    schema = _Outer.model_json_schema()
    strict = _to_openai_strict_schema(schema)
    assert strict["type"] == "object"
    assert strict["additionalProperties"] is False
    # Every property must be listed in `required` under strict mode.
    assert set(strict["required"]) == set(strict["properties"].keys())


def test_nested_object_via_dollar_defs_is_walked():
    schema = _Outer.model_json_schema()
    strict = _to_openai_strict_schema(schema)
    defs = strict.get("$defs") or {}
    inner = defs.get("_Inner") or {}
    assert inner.get("additionalProperties") is False
    # `_Inner` has `score` and `note` — both must be required.
    assert set(inner["required"]) == {"score", "note"}


def test_unsupported_keywords_stripped():
    schema = {
        "type": "object",
        "title": "X",
        "description": "Y",
        "properties": {
            "score": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "default": 0.5,
                "format": "float",
            },
            "name": {
                "type": "string",
                "minLength": 1,
                "maxLength": 100,
                "pattern": "^[A-Za-z]+$",
            },
        },
    }
    strict = _to_openai_strict_schema(schema)
    score = strict["properties"]["score"]
    assert "minimum" not in score
    assert "maximum" not in score
    assert "default" not in score
    assert "format" not in score
    name = strict["properties"]["name"]
    assert "minLength" not in name
    assert "maxLength" not in name
    assert "pattern" not in name


def test_anyof_branches_are_walked():
    """Optional fields modelled as `anyOf: [{type:object}, {type:null}]`
    must have the inner object node receive the strict invariants too."""
    schema = {
        "type": "object",
        "properties": {
            "maybe": {
                "anyOf": [
                    {"type": "object", "properties": {"x": {"type": "string"}}},
                    {"type": "null"},
                ],
            }
        },
    }
    strict = _to_openai_strict_schema(schema)
    inner = strict["properties"]["maybe"]["anyOf"][0]
    assert inner["additionalProperties"] is False
    assert inner["required"] == ["x"]


def test_pure_function_does_not_mutate_input():
    schema = _Outer.model_json_schema()
    snapshot = {**schema}
    _ = _to_openai_strict_schema(schema)
    assert schema == snapshot
