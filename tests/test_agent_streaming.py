"""Phase 0 — real token streaming + AG-UI protocol mapping.

Locks: the provider wrappers' `.stream()` (Claude primary deltas + single-chunk
fallback), the `stream_text` helper (real stream vs invoke+chunk fallback for
non-streaming models / test fakes), and the `AGUIStreamMapper` (internal events
→ AG-UI standard events).
"""
from __future__ import annotations

from types import SimpleNamespace

from src.agentic_layer.assistant.agent import stream_text
from src.agentic_layer.assistant.protocol.agui import AGUIEventType, AGUIStreamMapper
from src.agentic_layer.claude_provider import FallbackChatModel, OpenAICompatChatModel


# ── provider .stream() ───────────────────────────────────────────────────────
class _FakePrimary:
    """Duck-typed ChatAnthropic: .stream yields chunks with .content."""

    def __init__(self, deltas: list[str], *, raise_after: int | None = None) -> None:
        self._deltas = deltas
        self._raise_after = raise_after

    def stream(self, _messages):
        for i, d in enumerate(self._deltas):
            if self._raise_after is not None and i >= self._raise_after:
                raise RuntimeError("primary stream boom")
            yield SimpleNamespace(content=d)


class _FakeAdapter:
    model = "fallback-model"

    def __init__(self, text: str) -> None:
        self._text = text

    def invoke(self, _messages):
        return SimpleNamespace(content=self._text)


def test_fallback_stream_uses_primary_deltas() -> None:
    m = FallbackChatModel(primary=_FakePrimary(["Hello ", "world"]), fallback=None, role="test_stream_primary")
    assert list(m.stream([{"role": "user", "content": "x"}])) == ["Hello ", "world"]


def test_fallback_stream_falls_back_when_no_primary() -> None:
    m = FallbackChatModel(primary=None, fallback=_FakeAdapter("fallback text"), role="test_stream_fb")
    assert list(m.stream([{"role": "user", "content": "x"}])) == ["fallback text"]


def test_fallback_stream_no_duplication_on_mid_stream_error() -> None:
    # Primary emits one delta then errors → we keep the partial, do NOT re-run the
    # fallback (which would duplicate). Result is just the partial delta.
    m = FallbackChatModel(
        primary=_FakePrimary(["partial ", "more"], raise_after=1),
        fallback=_FakeAdapter("FULL"),
        role="test_stream_partial",
    )
    out: list[str] = []
    try:
        for d in m.stream([{"role": "user", "content": "x"}]):
            out.append(d)
    except RuntimeError:
        pass
    assert out == ["partial "]  # no "FULL" duplication


def test_openai_compat_stream_single_chunk() -> None:
    m = OpenAICompatChatModel(adapter=_FakeAdapter("deepseek answer"), role="test_ds", provider="deepseek")
    assert list(m.stream([{"role": "user", "content": "x"}])) == ["deepseek answer"]


# ── stream_text helper ───────────────────────────────────────────────────────
class _StreamingModel:
    def stream(self, _messages):
        yield from ["a", "b", "c"]


class _InvokeOnlyModel:
    def invoke(self, _messages):
        return SimpleNamespace(content="hello world from invoke")


class _BadStreamModel:
    def stream(self, _messages):
        raise RuntimeError("no stream")
        yield  # pragma: no cover — make it a generator

    def invoke(self, _messages):
        return SimpleNamespace(content="recovered")


def test_stream_text_real_stream() -> None:
    assert "".join(stream_text(_StreamingModel(), [])) == "abc"


def test_stream_text_invoke_fallback_for_nonstreaming_model() -> None:
    # Mirrors the test fakes / non-streaming providers: no .stream → invoke+chunk.
    assert "".join(stream_text(_InvokeOnlyModel(), [])) == "hello world from invoke"


def test_stream_text_falls_back_when_stream_errors_pre_output() -> None:
    assert "".join(stream_text(_BadStreamModel(), [])) == "recovered"


# ── AG-UI mapper ─────────────────────────────────────────────────────────────
def _counter_ids():
    n = {"i": 0}

    def _next() -> str:
        n["i"] += 1
        return f"id{n['i']}"

    return _next


def test_agui_mapper_token_lifecycle_and_run_frames() -> None:
    m = AGUIStreamMapper(thread_id="conv1", run_id="run1", id_factory=_counter_ids())
    events: list[dict] = []
    for ev in [
        {"type": "conversation", "id": "conv1", "title": "T"},
        {"type": "agent_start", "agent": "kg_analyst", "label": "KG", "model": "DeepSeek"},
        {"type": "tool_call", "tool": "kg_search", "input": {"country": "MY"}},
        {"type": "tool_result", "tool": "kg_search", "summary": "2 hits"},
        {"type": "agent_end", "agent": "kg_analyst"},
        {"type": "token", "text": "Hello "},
        {"type": "token", "text": "world"},
        {"type": "done"},
    ]:
        events.extend(m.map(ev))
    types = [e["type"] for e in events]

    assert types[0] == AGUIEventType.RUN_STARTED
    assert AGUIEventType.STEP_STARTED in types and AGUIEventType.STEP_FINISHED in types
    # tool-call lifecycle
    assert AGUIEventType.TOOL_CALL_START in types
    assert AGUIEventType.TOOL_CALL_ARGS in types
    assert AGUIEventType.TOOL_CALL_END in types
    assert AGUIEventType.TOOL_CALL_RESULT in types
    # text message lifecycle: exactly one START, two CONTENT, one END, in order
    assert types.count(AGUIEventType.TEXT_MESSAGE_START) == 1
    assert types.count(AGUIEventType.TEXT_MESSAGE_CONTENT) == 2
    assert types.count(AGUIEventType.TEXT_MESSAGE_END) == 1
    assert types.index(AGUIEventType.TEXT_MESSAGE_START) < types.index(AGUIEventType.TEXT_MESSAGE_END)
    assert types[-1] == AGUIEventType.RUN_FINISHED
    # content deltas preserved
    deltas = [e["delta"] for e in events if e["type"] == AGUIEventType.TEXT_MESSAGE_CONTENT]
    assert deltas == ["Hello ", "world"]


def test_agui_mapper_artifact_and_interrupt_are_custom() -> None:
    m = AGUIStreamMapper(id_factory=_counter_ids())
    art = m.map({"type": "artifact", "artifact": {"type": "chart"}})
    assert art[-1]["type"] == AGUIEventType.CUSTOM and art[-1]["name"] == "artifact"
    intr = m.map({"type": "interrupt", "action": "launch_run", "cost": 5})
    assert intr[-1]["type"] == AGUIEventType.CUSTOM and intr[-1]["name"] == "interrupt"


def test_agui_mapper_error_closes_message() -> None:
    m = AGUIStreamMapper(id_factory=_counter_ids())
    m.map({"type": "token", "text": "partial"})
    err = m.map({"type": "error", "message": "boom"})
    assert err[0]["type"] == AGUIEventType.TEXT_MESSAGE_END
    assert err[-1]["type"] == AGUIEventType.RUN_ERROR and err[-1]["message"] == "boom"
