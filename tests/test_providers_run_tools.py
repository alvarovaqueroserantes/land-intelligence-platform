"""Phase 1A — SDK response parsing + the run_tools middleware envelope.

Hermetic: the Anthropic/OpenAI clients are replaced with fakes (SimpleNamespace
responses); no network, no keys. Covers text-only / single tool_call / parallel
tool_calls / stop_reason / usage for both providers, plus the envelope
(breaker + telemetry) via a patched client.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from src.agentic_layer.providers.anthropic_provider import (
    AnthropicProvider,
    parse_anthropic_response,
)
from src.agentic_layer.providers.base import reset_rate_limiters
from src.agentic_layer.providers.openai_provider import (
    OpenAIProvider,
    parse_openai_response,
)
from src.agentic_layer.providers.tooling import ToolSpec, UserMsg
from src.runtime.llm_circuit_breaker import reset_llm_breakers
from src.runtime.llm_telemetry import get_llm_metrics_snapshot, reset_llm_metrics


@pytest.fixture(autouse=True)
def _reset_state():
    reset_llm_breakers()
    reset_llm_metrics()
    reset_rate_limiters()
    yield
    reset_llm_breakers()
    reset_llm_metrics()
    reset_rate_limiters()


# ── Anthropic response parsing ────────────────────────────────────────────────
def test_parse_anthropic_text_only():
    resp = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="hello world")],
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=12, output_tokens=4),
    )
    turn = parse_anthropic_response(resp)
    assert turn.text == "hello world"
    assert turn.tool_calls == []
    assert turn.stop_reason == "end_turn"
    assert turn.usage == (12, 4)


def test_parse_anthropic_single_tool_call():
    resp = SimpleNamespace(
        content=[
            SimpleNamespace(type="text", text="let me search"),
            SimpleNamespace(type="tool_use", id="tu_1", name="search", input={"q": "parcels"}),
        ],
        stop_reason="tool_use",
        usage=SimpleNamespace(input_tokens=20, output_tokens=8),
    )
    turn = parse_anthropic_response(resp)
    assert turn.text == "let me search"
    assert turn.stop_reason == "tool_use"
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].id == "tu_1"
    assert turn.tool_calls[0].name == "search"
    assert turn.tool_calls[0].arguments == {"q": "parcels"}


def test_parse_anthropic_parallel_tool_calls():
    resp = SimpleNamespace(
        content=[
            SimpleNamespace(type="tool_use", id="a", name="t1", input={"x": 1}),
            SimpleNamespace(type="tool_use", id="b", name="t2", input={"y": 2}),
        ],
        stop_reason="tool_use",
        usage=SimpleNamespace(input_tokens=5, output_tokens=5),
    )
    turn = parse_anthropic_response(resp)
    assert [c.name for c in turn.tool_calls] == ["t1", "t2"]
    assert [c.id for c in turn.tool_calls] == ["a", "b"]


def test_anthropic_run_tools_envelope_records_telemetry(monkeypatch):
    provider = AnthropicProvider(model="claude-sonnet-4-6", role="qualify")

    captured = {}

    class _FakeMessages:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text="done")],
                stop_reason="end_turn",
                usage=SimpleNamespace(input_tokens=100, output_tokens=25),
            )

    monkeypatch.setattr(provider, "_client", lambda: SimpleNamespace(messages=_FakeMessages()))

    tools = [ToolSpec(name="s", description="d", input_schema={"type": "object", "properties": {}})]
    turn = asyncio.run(
        provider.run_tools(system="sys", transcript=[UserMsg(content="hi")], tools=tools)
    )
    assert turn.text == "done"
    assert turn.usage == (100, 25)
    # tool_choice is ALWAYS auto when tools are present
    assert captured["tool_choice"] == {"type": "auto"}
    assert captured["system"] == "sys"
    # telemetry recorded under provider:model
    snap = get_llm_metrics_snapshot()
    assert snap["providers"]["anthropic:claude-sonnet-4-6"]["calls"] == 1
    assert snap["providers"]["anthropic:claude-sonnet-4-6"]["input_tokens"] == 100


# ── OpenAI response parsing ───────────────────────────────────────────────────
def test_parse_openai_text_only():
    resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="hi", tool_calls=None), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3),
    )
    turn = parse_openai_response(resp)
    assert turn.text == "hi"
    assert turn.tool_calls == []
    assert turn.stop_reason == "stop"
    assert turn.usage == (7, 3)


def test_parse_openai_single_tool_call():
    tc = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name="search", arguments='{"q": "x"}'))
    resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]), finish_reason="tool_calls")],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=6),
    )
    turn = parse_openai_response(resp)
    assert turn.stop_reason == "tool_calls"
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].id == "c1"
    assert turn.tool_calls[0].name == "search"
    assert turn.tool_calls[0].arguments == {"q": "x"}


def test_parse_openai_parallel_tool_calls_and_bad_args():
    tc1 = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name="t1", arguments='{"a": 1}'))
    tc2 = SimpleNamespace(id="c2", type="function", function=SimpleNamespace(name="t2", arguments="not-json"))
    resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[tc1, tc2]), finish_reason="tool_calls")],
        usage=None,
    )
    turn = parse_openai_response(resp)
    assert [c.name for c in turn.tool_calls] == ["t1", "t2"]
    assert turn.tool_calls[0].arguments == {"a": 1}
    assert turn.tool_calls[1].arguments == {}  # unparsable args → empty dict, no raise
    assert turn.usage is None


def test_openai_run_tools_envelope(monkeypatch):
    provider = OpenAIProvider(model="gpt-4.1-mini", role="reason")

    class _FakeCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="answer", tool_calls=None), finish_reason="stop")],
                usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    monkeypatch.setattr(provider, "_client", lambda: fake_client)

    turn = asyncio.run(provider.run_tools(system="", transcript=[UserMsg(content="q")], tools=[]))
    assert turn.text == "answer"
    assert turn.usage == (3, 2)
    snap = get_llm_metrics_snapshot()
    assert snap["providers"]["openai:gpt-4.1-mini"]["calls"] == 1
