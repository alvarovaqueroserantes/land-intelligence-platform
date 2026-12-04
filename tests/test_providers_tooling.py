"""Phase 1A — neutral tool-use primitives + provider-agnostic translation.

Hermetic: no SDKs, no network. Exercises transcript → Anthropic and →OpenAI
translation (tool_use / tool_result + image blocks), the strict-schema sanitiser,
and the async classified-retry helper (which must reuse `is_retryable`).
"""

from __future__ import annotations

import asyncio

import pytest

from src.agentic_layer.providers.tooling import (
    AssistantMsg,
    ToolCall,
    ToolResult,
    ToolResultsMsg,
    ToolSpec,
    UserMsg,
    async_retry_with_jitter,
    to_openai_strict_schema,
    toolspecs_to_anthropic,
    toolspecs_to_openai,
    transcript_to_anthropic_messages,
    transcript_to_openai_messages,
)


def _transcript_with_image_and_tools():
    return [
        UserMsg(
            content=[
                {"type": "text", "text": "look at this"},
                {"type": "image", "source": {"media_type": "image/png", "data": "B64DATA"}},
            ]
        ),
        AssistantMsg(
            text="calling",
            tool_calls=[ToolCall(id="t1", name="search", arguments={"q": "x"})],
        ),
        ToolResultsMsg(results=[ToolResult(call_id="t1", content="found", is_error=False)]),
        UserMsg(content="thanks"),
    ]


# ── Anthropic translation ─────────────────────────────────────────────────────
def test_transcript_to_anthropic_tool_use_and_result():
    msgs = transcript_to_anthropic_messages(_transcript_with_image_and_tools())
    # user (image list), assistant (text + tool_use), user (tool_result), user (text)
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "user"]

    # image block passes through unchanged in the Anthropic block shape
    assert msgs[0]["content"][1]["type"] == "image"
    assert msgs[0]["content"][1]["source"]["data"] == "B64DATA"

    assistant = msgs[1]["content"]
    assert assistant[0] == {"type": "text", "text": "calling"}
    assert assistant[1] == {
        "type": "tool_use",
        "id": "t1",
        "name": "search",
        "input": {"q": "x"},
    }

    tool_result = msgs[2]["content"][0]
    assert tool_result["type"] == "tool_result"
    assert tool_result["tool_use_id"] == "t1"
    assert tool_result["content"] == "found"
    assert "is_error" not in tool_result  # False → omitted


def test_transcript_to_anthropic_error_result_sets_is_error():
    msgs = transcript_to_anthropic_messages(
        [ToolResultsMsg(results=[ToolResult(call_id="t9", content="boom", is_error=True)])]
    )
    assert msgs[0]["content"][0]["is_error"] is True


def test_toolspecs_to_anthropic():
    spec = ToolSpec(name="s", description="d", input_schema={"type": "object", "properties": {}})
    out = toolspecs_to_anthropic([spec])
    assert out == [{"name": "s", "description": "d", "input_schema": spec.input_schema}]


# ── OpenAI translation ────────────────────────────────────────────────────────
def test_transcript_to_openai_tool_calls_and_role_tool():
    msgs = transcript_to_openai_messages(_transcript_with_image_and_tools())
    assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "user"]

    # image block converted to OpenAI image_url part
    parts = msgs[0]["content"]
    assert parts[0] == {"type": "text", "text": "look at this"}
    assert parts[1]["type"] == "image_url"
    assert parts[1]["image_url"]["url"] == "data:image/png;base64,B64DATA"

    assistant = msgs[1]
    assert assistant["content"] == "calling"
    call = assistant["tool_calls"][0]
    assert call["id"] == "t1"
    assert call["type"] == "function"
    assert call["function"]["name"] == "search"
    import json

    assert json.loads(call["function"]["arguments"]) == {"q": "x"}

    tool_msg = msgs[2]
    assert tool_msg == {"role": "tool", "tool_call_id": "t1", "content": "found"}


def test_toolspecs_to_openai_runs_strict_schema():
    spec = ToolSpec(
        name="s",
        description="d",
        input_schema={
            "type": "object",
            "properties": {"a": {"type": "string", "default": "x"}},
        },
    )
    out = toolspecs_to_openai([spec])
    fn = out[0]["function"]
    assert out[0]["type"] == "function"
    assert fn["name"] == "s"
    params = fn["parameters"]
    assert params["additionalProperties"] is False
    assert params["required"] == ["a"]
    assert "default" not in params["properties"]["a"]  # stripped by strict-mode


# ── Strict-schema sanitiser ───────────────────────────────────────────────────
def test_to_openai_strict_schema_nested_and_strips_keywords():
    schema = {
        "type": "object",
        "title": "Root",
        "properties": {
            "name": {"type": "string", "minLength": 1, "description": "the name"},
            "nested": {
                "type": "object",
                "properties": {"n": {"type": "integer", "minimum": 0}},
            },
        },
    }
    out = to_openai_strict_schema(schema)
    assert out["additionalProperties"] is False
    assert set(out["required"]) == {"name", "nested"}
    # unsupported keywords stripped at every level
    assert "minLength" not in out["properties"]["name"]
    assert "minimum" not in out["properties"]["nested"]["properties"]["n"]
    # nested object also gets the invariants
    assert out["properties"]["nested"]["additionalProperties"] is False
    assert out["properties"]["nested"]["required"] == ["n"]
    # input is never mutated
    assert "minLength" in schema["properties"]["name"]


# ── async_retry_with_jitter reuses is_retryable ───────────────────────────────
def test_async_retry_retries_retryable_then_succeeds():
    calls = {"n": 0}

    async def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("rate limit exceeded (429)")  # retryable per is_retryable
        return "ok"

    async def noop_sleep(_):  # no real time in tests
        return None

    result = asyncio.run(
        async_retry_with_jitter(flaky, retries=5, sleep=noop_sleep, rand=lambda: 0.0)
    )
    assert result == "ok"
    assert calls["n"] == 3


def test_async_retry_does_not_retry_non_retryable():
    calls = {"n": 0}

    async def hard_fail():
        calls["n"] += 1
        raise RuntimeError("401 unauthorized")  # non-retryable

    async def noop_sleep(_):
        return None

    with pytest.raises(RuntimeError, match="401"):
        asyncio.run(async_retry_with_jitter(hard_fail, retries=5, sleep=noop_sleep))
    assert calls["n"] == 1  # never retried


def test_async_retry_exhausts_and_raises_last():
    calls = {"n": 0}

    async def always_retryable():
        calls["n"] += 1
        raise TimeoutError("timed out")

    async def noop_sleep(_):
        return None

    with pytest.raises(TimeoutError):
        asyncio.run(
            async_retry_with_jitter(always_retryable, retries=3, sleep=noop_sleep, rand=lambda: 0.0)
        )
    assert calls["n"] == 3  # attempts == retries
