"""Phase 1A — the native tool-use loop + structured-output fallback.

Hermetic: a scriptable FakeProvider (a real AIProvider subclass) drives the loop
so the middleware envelope is exercised too. Covers the happy path, max_steps /
max_changes budgets, the DeepSeek identical-repeat guard, parallel dispatch, and
the supports_tools=False → structured fallback (same AssistantTurn shape).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from src.agentic_layer.providers.agent_loop import run_agent
from src.agentic_layer.providers.base import AIProvider, reset_rate_limiters
from src.agentic_layer.providers.tooling import (
    AssistantTurn,
    ToolCall,
    ToolResult,
    ToolSpec,
    UserMsg,
)
from src.runtime.llm_circuit_breaker import reset_llm_breakers
from src.runtime.llm_telemetry import reset_llm_metrics


@pytest.fixture(autouse=True)
def _reset_state():
    reset_llm_breakers()
    reset_llm_metrics()
    reset_rate_limiters()
    yield
    reset_llm_breakers()
    reset_llm_metrics()
    reset_rate_limiters()


class FakeProvider(AIProvider):
    """Scriptable provider. ``script`` is a list where each element is either an
    ``AssistantTurn`` or a callable ``(call_index, transcript) -> AssistantTurn``.
    Once exhausted the last element repeats."""

    name = "fake"

    def __init__(self, script, *, supports_tools=True, role="test"):
        super().__init__(model="fake-model", role=role)
        self.supports_tools = supports_tools
        self._script = list(script)
        self.calls = 0

    async def _run_tools_raw(self, *, system, transcript, tools, tool_choice="auto"):
        idx = min(self.calls, len(self._script) - 1)
        self.calls += 1
        item = self._script[idx]
        if callable(item):
            return item(self.calls, transcript)
        return item

    async def _stream_raw(self, *, system, transcript, tools=None) -> AsyncIterator[str]:
        if False:  # pragma: no cover
            yield ""

    def available(self) -> bool:
        return True


_TOOLS = [ToolSpec(name="search", description="d", input_schema={"type": "object", "properties": {}})]


def _tc(name="search", **args):
    return ToolCall(id=f"id_{name}", name=name, arguments=args)


# ── Happy path ────────────────────────────────────────────────────────────────
def test_happy_path_one_tool_then_final():
    dispatched = []

    def dispatch(call: ToolCall):
        dispatched.append(call.name)
        return f"result-for-{call.name}"

    provider = FakeProvider(
        [
            AssistantTurn(text="calling", tool_calls=[_tc(q="x")], stop_reason="tool_use"),
            AssistantTurn(text="all done", tool_calls=[], stop_reason="end_turn"),
        ]
    )
    result = asyncio.run(
        run_agent(provider, system="s", transcript=[UserMsg(content="go")], tools=_TOOLS, dispatch=dispatch)
    )
    assert isinstance(result, AssistantTurn)
    assert result.text == "all done"
    assert result.tool_calls == []
    assert dispatched == ["search"]
    assert provider.calls == 2


# ── Parallel dispatch ─────────────────────────────────────────────────────────
def test_parallel_dispatch_gathers_all_calls():
    order = []

    async def dispatch(call: ToolCall):
        order.append(("start", call.name))
        await asyncio.sleep(0)  # let the sibling start too
        order.append(("end", call.name))
        return ToolResult(call_id=call.id, content=f"ok-{call.name}")

    provider = FakeProvider(
        [
            AssistantTurn(text="", tool_calls=[_tc("t1", a=1), _tc("t2", b=2)], stop_reason="tool_use"),
            AssistantTurn(text="fin", tool_calls=[], stop_reason="end_turn"),
        ]
    )
    result = asyncio.run(
        run_agent(provider, transcript=[UserMsg(content="go")], tools=_TOOLS, dispatch=dispatch)
    )
    assert result.text == "fin"
    names_started = [n for kind, n in order if kind == "start"]
    assert set(names_started) == {"t1", "t2"}
    # both started before either ended → genuinely concurrent
    assert order[0][0] == "start" and order[1][0] == "start"


# ── max_steps budget ──────────────────────────────────────────────────────────
def test_max_steps_budget():
    def dispatch(call):
        return "ok"

    # varying args so the repeat-guard never fires; always requests a tool
    provider = FakeProvider(
        [lambda n, t: AssistantTurn(text=f"step{n}", tool_calls=[_tc(n=n)], stop_reason="tool_use")]
    )
    result = asyncio.run(
        run_agent(provider, transcript=[UserMsg(content="go")], tools=_TOOLS, dispatch=dispatch, max_steps=3)
    )
    assert result.stop_reason == "max_steps"
    assert provider.calls == 3


# ── max_changes budget ────────────────────────────────────────────────────────
def test_max_changes_budget():
    dispatched = []

    def dispatch(call):
        dispatched.append(call.name)
        return "ok"

    provider = FakeProvider(
        [lambda n, t: AssistantTurn(text=f"s{n}", tool_calls=[_tc(n=n)], stop_reason="tool_use")]
    )
    result = asyncio.run(
        run_agent(
            provider,
            transcript=[UserMsg(content="go")],
            tools=_TOOLS,
            dispatch=dispatch,
            max_steps=12,
            max_changes=2,
        )
    )
    assert result.stop_reason == "max_changes"
    assert len(dispatched) == 2  # only two tool calls ever executed


# ── DeepSeek identical-repeat guard ───────────────────────────────────────────
def test_identical_repeat_guard():
    dispatched = []

    def dispatch(call):
        dispatched.append(call.name)
        return "ok"

    # identical tool call every step → guard trips on the 2nd turn
    provider = FakeProvider(
        [AssistantTurn(text="loop", tool_calls=[_tc(q="same")], stop_reason="tool_use")]
    )
    result = asyncio.run(
        run_agent(provider, transcript=[UserMsg(content="go")], tools=_TOOLS, dispatch=dispatch, max_steps=10)
    )
    assert result.stop_reason == "repeat_guard"
    assert len(dispatched) == 1  # dispatched once, then guarded
    assert provider.calls == 2


# ── supports_tools=False → structured fallback ────────────────────────────────
def test_structured_fallback_final_answer():
    def dispatch(call):  # never called in the final-only case
        raise AssertionError("dispatch should not be called")

    provider = FakeProvider(
        [AssistantTurn(text='{"final": "the answer"}', tool_calls=[], stop_reason="stop")],
        supports_tools=False,
    )
    result = asyncio.run(
        run_agent(provider, system="s", transcript=[UserMsg(content="go")], tools=_TOOLS, dispatch=dispatch)
    )
    assert isinstance(result, AssistantTurn)  # SAME shape as native loop
    assert result.text == "the answer"
    assert result.tool_calls == []


def test_structured_fallback_tool_then_final():
    dispatched = []

    def dispatch(call: ToolCall):
        dispatched.append((call.name, call.arguments))
        return "tool-result"

    provider = FakeProvider(
        [
            AssistantTurn(text='{"tool": "search", "arguments": {"q": "x"}}', tool_calls=[], stop_reason="stop"),
            AssistantTurn(text='{"final": "done"}', tool_calls=[], stop_reason="stop"),
        ],
        supports_tools=False,
    )
    result = asyncio.run(
        run_agent(provider, transcript=[UserMsg(content="go")], tools=_TOOLS, dispatch=dispatch)
    )
    assert result.text == "done"
    assert dispatched == [("search", {"q": "x"})]
