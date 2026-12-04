"""Anthropic (Claude) provider — native tool-use via the ``anthropic`` SDK.

Phase 1A. The ``anthropic`` SDK is **lazy-imported inside the call methods** so
this module imports cleanly (and torch-free) even when the SDK is absent or a key
is not configured. ``tool_choice`` is ALWAYS ``{"type": "auto"}`` when tools are
present — never forced.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from typing import Any

from src.agentic_layer.providers.base import AIProvider, ProviderUnavailable
from src.agentic_layer.providers.tooling import (
    NO_TEMPERATURE_MODELS,
    AssistantTurn,
    ToolCall,
    ToolSpec,
    Transcript,
    toolspecs_to_anthropic,
    transcript_to_anthropic_messages,
)


def _battr(block: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` off an SDK content block (attribute) or a mock (dict)."""
    if isinstance(block, dict):
        return block.get(key, default)
    return getattr(block, key, default)


def parse_anthropic_response(resp: Any) -> AssistantTurn:
    """Parse an Anthropic Messages response into a neutral :class:`AssistantTurn`.

    Handles both SDK objects (attribute access) and plain dicts/namespaces (tests).
    """
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    content = _battr(resp, "content", []) or []
    for block in content:
        btype = _battr(block, "type")
        if btype == "text":
            text = _battr(block, "text", "") or ""
            if text:
                text_parts.append(str(text))
        elif btype == "tool_use":
            tool_calls.append(
                ToolCall(
                    id=str(_battr(block, "id", "") or ""),
                    name=str(_battr(block, "name", "") or ""),
                    arguments=dict(_battr(block, "input", {}) or {}),
                )
            )
    stop_reason = str(_battr(resp, "stop_reason", "") or "")
    usage_obj = _battr(resp, "usage")
    usage: tuple[int, int] | None = None
    if usage_obj is not None:
        usage = (
            int(_battr(usage_obj, "input_tokens", 0) or 0),
            int(_battr(usage_obj, "output_tokens", 0) or 0),
        )
    return AssistantTurn(
        text="\n".join(text_parts),
        tool_calls=tool_calls,
        stop_reason=stop_reason,
        usage=usage,
    )


class AnthropicProvider(AIProvider):
    name = "anthropic"
    supports_tools = True

    def __init__(
        self,
        *,
        model: str,
        role: str,
        max_tokens: int | None = None,
        temperature: float | None = 0.0,
        api_key: str | None = None,
        rpm: int = 0,
    ) -> None:
        super().__init__(
            model=model,
            role=role,
            max_tokens=max_tokens,
            temperature=temperature,
            rpm=rpm,
        )
        self._api_key = api_key

    # ── Key / client ────────────────────────────────────────────────────
    def _resolve_key(self) -> str | None:
        return (
            self._api_key
            or os.getenv("CLAUDE_API_KEY")
            or os.getenv("ANTHROPIC_API_KEY")
        )

    def available(self) -> bool:
        return bool(self._resolve_key())

    def _client(self) -> Any:
        try:
            import anthropic  # lazy — SDK optional at import time
        except ImportError as exc:  # pragma: no cover - SDK is installed here
            raise ProviderUnavailable("anthropic SDK is not installed.") from exc
        key = self._resolve_key()
        if not key:
            raise ProviderUnavailable(
                "Anthropic key missing (CLAUDE_API_KEY / ANTHROPIC_API_KEY)."
            )
        return anthropic.Anthropic(api_key=key)

    def _async_client(self) -> Any:
        """The async Anthropic client used for real incremental SSE streaming."""
        try:
            import anthropic  # lazy — SDK optional at import time
        except ImportError as exc:  # pragma: no cover - SDK is installed here
            raise ProviderUnavailable("anthropic SDK is not installed.") from exc
        key = self._resolve_key()
        if not key:
            raise ProviderUnavailable(
                "Anthropic key missing (CLAUDE_API_KEY / ANTHROPIC_API_KEY)."
            )
        return anthropic.AsyncAnthropic(api_key=key)

    # ── Translation ─────────────────────────────────────────────────────
    def _to_anthropic_messages(
        self, system: str, transcript: Transcript, tools: list[ToolSpec]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        return (
            transcript_to_anthropic_messages(transcript),
            toolspecs_to_anthropic(tools),
        )

    def _build_kwargs(
        self,
        *,
        system: str,
        transcript: Transcript,
        tools: list[ToolSpec],
        with_tools: bool,
    ) -> dict[str, Any]:
        messages, atools = self._to_anthropic_messages(system, transcript, tools)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": int(self.max_tokens or 4096),
            "messages": messages,
        }
        if system:
            kwargs["system"] = system
        if with_tools and atools:
            kwargs["tools"] = atools
            kwargs["tool_choice"] = {"type": "auto"}  # ALWAYS auto — never forced
        if self.model not in NO_TEMPERATURE_MODELS and self.temperature is not None:
            kwargs["temperature"] = self.temperature
        return kwargs

    # ── Raw hooks ───────────────────────────────────────────────────────
    async def _run_tools_raw(
        self,
        *,
        system: str,
        transcript: Transcript,
        tools: list[ToolSpec],
        tool_choice: str = "auto",
    ) -> AssistantTurn:
        client = self._client()
        kwargs = self._build_kwargs(
            system=system, transcript=transcript, tools=tools, with_tools=True
        )
        resp = await asyncio.to_thread(client.messages.create, **kwargs)
        return parse_anthropic_response(resp)

    async def _stream_raw(
        self,
        *,
        system: str,
        transcript: Transcript,
        tools: list[ToolSpec] | None = None,
    ) -> AsyncIterator[str]:
        # Phase 1E: real incremental Anthropic SSE via ``AsyncAnthropic``
        # ``messages.stream(...).text_stream``. If the SDK/stream errors *before*
        # emitting any text we degrade to a single-chunk non-streaming completion
        # so the chat never crashes; if it errors *after* partial output we stop
        # (re-running would duplicate the answer).
        kwargs = self._build_kwargs(
            system=system, transcript=transcript, tools=tools or [], with_tools=False
        )
        produced = False
        try:
            client = self._async_client()
            async with client.messages.stream(**kwargs) as stream:
                async for text in stream.text_stream:
                    if text:
                        produced = True
                        yield text
            return
        except Exception:  # noqa: BLE001 — fall back to non-streaming below
            if produced:
                return
        # Fallback: single-chunk non-streaming completion.
        resp = await asyncio.to_thread(self._client().messages.create, **kwargs)
        turn = parse_anthropic_response(resp)
        if turn.text:
            yield turn.text


__all__ = ["AnthropicProvider", "parse_anthropic_response"]
