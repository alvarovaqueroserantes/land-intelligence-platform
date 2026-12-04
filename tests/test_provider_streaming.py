"""Phase 1E — real SSE streaming in the provider layer (`_stream_raw`).

Hermetic: the async Anthropic / OpenAI clients are replaced with fakes that yield
canned deltas; no network, no keys, no SDK required. Covers real incremental
deltas + the graceful single-chunk non-streaming fallback when the stream errors.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from src.agentic_layer.providers.anthropic_provider import AnthropicProvider
from src.agentic_layer.providers.deepseek_provider import DeepSeekProvider
from src.agentic_layer.providers.openai_provider import OpenAIProvider
from src.agentic_layer.providers.tooling import UserMsg


async def _drain(agen: object) -> list[str]:
    return [chunk async for chunk in agen]  # type: ignore[attr-defined]


def _run_stream(provider: object, **kwargs: object) -> list[str]:
    return asyncio.run(_drain(provider._stream_raw(**kwargs)))  # type: ignore[attr-defined]


# ── Anthropic async streaming fakes ───────────────────────────────────────────
class _FakeTextStream:
    def __init__(self, deltas: list[str]) -> None:
        self._deltas = list(deltas)

    def __aiter__(self):
        async def _gen():
            for d in self._deltas:
                yield d

        return _gen()


class _FakeAnthropicStreamCtx:
    def __init__(self, deltas: list[str]) -> None:
        self._deltas = deltas

    async def __aenter__(self):
        return SimpleNamespace(text_stream=_FakeTextStream(self._deltas))

    async def __aexit__(self, *exc: object) -> bool:
        return False


class _FakeAnthropicAsyncMessages:
    def __init__(self, deltas: list[str]) -> None:
        self._deltas = deltas
        self.seen: dict[str, object] = {}

    def stream(self, **kwargs: object) -> _FakeAnthropicStreamCtx:
        self.seen.update(kwargs)
        return _FakeAnthropicStreamCtx(self._deltas)


def test_anthropic_stream_raw_yields_real_deltas(monkeypatch):
    provider = AnthropicProvider(model="claude-sonnet-4-6", role="assistant")
    msgs = _FakeAnthropicAsyncMessages(["Hello, ", "world", "!"])
    monkeypatch.setattr(provider, "_async_client", lambda: SimpleNamespace(messages=msgs))

    out = _run_stream(provider, system="sys", transcript=[UserMsg(content="hi")])
    assert out == ["Hello, ", "world", "!"]
    # the system prompt + messages reached the streaming SDK call
    assert msgs.seen["system"] == "sys"
    assert msgs.seen["model"] == "claude-sonnet-4-6"


def test_anthropic_stream_raw_falls_back_to_non_streaming_on_error(monkeypatch):
    provider = AnthropicProvider(model="claude-sonnet-4-6", role="assistant")

    def _boom():
        raise RuntimeError("stream endpoint down")

    monkeypatch.setattr(provider, "_async_client", _boom)

    class _FakeMessages:
        def create(self, **kwargs):
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text="fallback answer")],
                stop_reason="end_turn",
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            )

    monkeypatch.setattr(provider, "_client", lambda: SimpleNamespace(messages=_FakeMessages()))

    out = _run_stream(provider, system="sys", transcript=[UserMsg(content="hi")])
    assert out == ["fallback answer"]


# ── OpenAI / DeepSeek async streaming fakes ───────────────────────────────────
class _FakeOpenAIAsyncStream:
    def __init__(self, deltas: list[str]) -> None:
        self._deltas = list(deltas)

    def __aiter__(self):
        async def _gen():
            for d in self._deltas:
                yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=d))])

        return _gen()


class _FakeOpenAIAsyncCompletions:
    def __init__(self, deltas: list[str]) -> None:
        self._deltas = deltas
        self.seen: dict[str, object] = {}

    async def create(self, **kwargs):
        self.seen.update(kwargs)
        assert kwargs.get("stream") is True
        return _FakeOpenAIAsyncStream(self._deltas)


def test_openai_stream_raw_yields_real_deltas(monkeypatch):
    provider = OpenAIProvider(model="gpt-4.1-mini", role="assistant")
    comps = _FakeOpenAIAsyncCompletions(["ans", "wer", "."])
    fake = SimpleNamespace(chat=SimpleNamespace(completions=comps))
    monkeypatch.setattr(provider, "_async_client", lambda: fake)

    out = _run_stream(provider, system="", transcript=[UserMsg(content="q")])
    assert out == ["ans", "wer", "."]


def test_openai_stream_raw_falls_back_on_error(monkeypatch):
    provider = OpenAIProvider(model="gpt-4.1-mini", role="assistant")

    def _boom():
        raise RuntimeError("async client missing")

    monkeypatch.setattr(provider, "_async_client", _boom)

    class _FakeCompletions:
        def create(self, **kwargs):
            assert "stream" not in kwargs  # fallback is non-streaming
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="fb answer", tool_calls=None),
                        finish_reason="stop",
                    )
                ],
                usage=None,
            )

    monkeypatch.setattr(
        provider, "_client", lambda: SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    )

    out = _run_stream(provider, system="", transcript=[UserMsg(content="q")])
    assert out == ["fb answer"]


def test_deepseek_inherits_streaming(monkeypatch):
    provider = DeepSeekProvider(model="deepseek-v4-pro", role="assistant")
    comps = _FakeOpenAIAsyncCompletions(["deep", "seek"])
    monkeypatch.setattr(
        provider, "_async_client", lambda: SimpleNamespace(chat=SimpleNamespace(completions=comps))
    )
    out = _run_stream(provider, system="", transcript=[UserMsg(content="q")])
    assert out == ["deep", "seek"]
