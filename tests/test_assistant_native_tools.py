"""Phase 1D — the Platform Assistant native tool-use loop (flag-gated).

When `REOS_ASSISTANT_NATIVE_TOOLS=1` AND the built provider supports native tools,
the turn is driven by `providers.agent_loop.run_agent`; otherwise the
structured-output `AssistantPlan` loop runs (default / fallback). Both emit the
same SSE event surface. Hermetic: the provider + synthesizer are mocked; no
network, no keys.
"""

from __future__ import annotations

import pytest

from src.agentic_layer.assistant.agent import AssistantPlan, PlatformAssistant
from src.agentic_layer.providers.tooling import AssistantTurn, ToolCall


# ── fakes ─────────────────────────────────────────────────────────────────────
class _FakeProvider:
    """A native-tool-use `AIProvider` stand-in: returns canned turns in order."""

    name = "anthropic"
    model = "claude-sonnet-4-6"
    supports_tools = True

    def __init__(self, turns: list[AssistantTurn]) -> None:
        self._turns = list(turns)
        self.calls = 0

    async def run_tools(self, *, system, transcript, tools):
        turn = self._turns[min(self.calls, len(self._turns) - 1)]
        self.calls += 1
        return turn


class _FakeTools:
    def kg_search(self, *, query="", country=None, asset_class=None, limit=20):
        return {
            "observation": f"kg_search matched 3 parcels for {query!r}",
            "artifact": {"type": "table", "rows": []},
            "citations": [{"type": "entity", "id": "e1", "label": "Parcel A"}],
        }


class _FakeSynth:
    def stream(self, messages):
        yield "Final "
        yield "answer."


class _FinalPlanner:
    """Structured-loop planner that answers immediately (tool='final')."""

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        return AssistantPlan(tool="final", thought="answer directly")


def _msgs():
    return [{"role": "user", "content": "what land is available in countrya?"}]


# ── native path (flag on) ─────────────────────────────────────────────────────
def test_flag_on_drives_native_run_agent_path(monkeypatch):
    monkeypatch.setenv("REOS_ASSISTANT_NATIVE_TOOLS", "1")
    turns = [
        AssistantTurn(
            text="",
            tool_calls=[ToolCall(id="1", name="kg_search", arguments={"query": "countrya"})],
            stop_reason="tool_use",
        ),
        AssistantTurn(text="done", tool_calls=[], stop_reason="end_turn"),
    ]
    provider = _FakeProvider(turns)
    assistant = PlatformAssistant(tools=_FakeTools(), synthesizer=_FakeSynth(), native_provider=provider)
    monkeypatch.setattr(assistant, "_native_toolspecs", lambda: [])  # skip MCP discovery

    events = list(assistant.stream(_msgs()))
    types = [e["type"] for e in events]

    assert "tool_call" in types and "tool_result" in types
    assert "artifact" in types and "citations" in types
    assert "token" in types and events[-1]["type"] == "done"

    # the run_agent loop actually drove the provider (2 turns: call → stop)
    assert provider.calls >= 2

    # dispatch mapped the neutral ToolCall → the real Python tool with its args
    tool_call = next(e for e in events if e["type"] == "tool_call")
    assert tool_call["tool"] == "kg_search"
    assert tool_call["input"]["query"] == "countrya"

    # the tool result summary came from the Python tool's observation
    tool_result = next(e for e in events if e["type"] == "tool_result")
    assert "kg_search matched 3 parcels" in tool_result["summary"]

    tokens = "".join(e["text"] for e in events if e["type"] == "token")
    assert tokens == "Final answer."


def test_flag_on_provider_without_tools_falls_back_to_structured(monkeypatch):
    monkeypatch.setenv("REOS_ASSISTANT_NATIVE_TOOLS", "1")

    class _NoToolProvider:
        supports_tools = False

    assistant = PlatformAssistant(
        planner=_FinalPlanner(), synthesizer=_FakeSynth(), native_provider=_NoToolProvider()
    )
    events = list(assistant.stream(_msgs()))
    types = [e["type"] for e in events]
    assert "tool_call" not in types  # structured loop went straight to final
    assert "token" in types and events[-1]["type"] == "done"


# ── structured path (flag off) ────────────────────────────────────────────────
def test_flag_off_uses_structured_loop(monkeypatch):
    monkeypatch.delenv("REOS_ASSISTANT_NATIVE_TOOLS", raising=False)
    assistant = PlatformAssistant(planner=_FinalPlanner(), synthesizer=_FakeSynth())
    monkeypatch.setattr(
        assistant,
        "_native_provider",
        lambda: pytest.fail("native provider must not be built when the flag is off"),
    )
    events = list(assistant.stream(_msgs()))
    types = [e["type"] for e in events]
    assert "tool_call" not in types
    tokens = "".join(e["text"] for e in events if e["type"] == "token")
    assert tokens == "Final answer."
    assert events[-1]["type"] == "done"


# ── dispatch mapping (unit) ───────────────────────────────────────────────────
def test_native_execute_routes_assistant_tool():
    assistant = PlatformAssistant(tools=_FakeTools())
    outcome = assistant._native_execute(
        ToolCall(id="1", name="kg_search", arguments={"query": "region_a"})
    )
    assert "kg_search matched" in outcome["observation"]
    assert outcome["artifact"] is not None


def test_native_execute_routes_mcp_tool(monkeypatch):
    assistant = PlatformAssistant()

    class _Host:
        def call_tool(self, name, args):
            return {"ok": True, "result": {"gdv_eur": 123}}

    monkeypatch.setattr("src.agentic_layer.assistant.mcp_host.get_mcp_host", lambda: _Host())

    outcome = assistant._native_execute(
        ToolCall(id="x", name="simulate_site_valuation", arguments={"primary_area_sqm": 1000})
    )
    assert "simulate_site_valuation" in outcome["observation"]
    assert "123" in outcome["observation"]
    assert outcome["artifact"] is None


def test_native_toolspecs_include_assistant_tools(monkeypatch):
    assistant = PlatformAssistant()
    # avoid spinning up the real MCP server in the unit test
    monkeypatch.setattr(
        "src.agentic_layer.assistant.mcp_host.get_mcp_host",
        lambda: (_ for _ in ()).throw(RuntimeError("no mcp in test")),
    )
    specs = assistant._native_toolspecs()
    names = {s.name for s in specs}
    assert "kg_search" in names and "hybrid_graphrag_search" in names
    # a ToolSpec carries a JSON-Schema input_schema
    kg = next(s for s in specs if s.name == "kg_search")
    assert kg.input_schema["type"] == "object"
    assert "query" in kg.input_schema["properties"]
