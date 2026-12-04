"""OpenAI provider — native ``tool_calls`` + ``role:"tool"`` messages.

Phase 1A. The ``openai`` SDK is **lazy-imported inside the call methods** so this
module imports cleanly even when the SDK is not installed (it currently isn't in
this environment). Tools are declared as
``[{type:function, function:{name, description, parameters}}]`` with the schema
run through the strict-schema sanitiser.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from typing import Any

from src.agentic_layer.providers.base import AIProvider, ProviderUnavailable
from src.agentic_layer.providers.tooling import (
    AssistantTurn,
    ToolCall,
    ToolSpec,
    Transcript,
    toolspecs_to_openai,
    transcript_to_openai_messages,
)


def _oattr(obj: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` off an SDK object (attribute) or a mock (dict)."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def parse_openai_stream_delta(chunk: Any) -> str:
    """Extract the incremental text of one streaming chunk (``choices[0].delta.content``).

    Tolerates SDK objects (attribute access) and dicts/namespaces (tests)."""
    choices = _oattr(chunk, "choices", []) or []
    if not choices:
        return ""
    delta = _oattr(choices[0], "delta", None)
    if delta is None:
        return ""
    return str(_oattr(delta, "content", "") or "")


def parse_openai_response(resp: Any) -> AssistantTurn:
    """Parse an OpenAI chat-completions response into a neutral turn.

    Tolerates SDK objects (attribute access) and dicts/namespaces (tests).
    """
    choices = _oattr(resp, "choices", []) or []
    if not choices:
        return AssistantTurn(text="", tool_calls=[], stop_reason="", usage=None)
    choice = choices[0]
    message = _oattr(choice, "message", {}) or {}

    text = _oattr(message, "content", "") or ""
    tool_calls: list[ToolCall] = []
    for raw in _oattr(message, "tool_calls", None) or []:
        fn = _oattr(raw, "function", {}) or {}
        args_raw = _oattr(fn, "arguments", "") or ""
        if isinstance(args_raw, str):
            try:
                arguments = json.loads(args_raw) if args_raw.strip() else {}
            except Exception:
                arguments = {}
        elif isinstance(args_raw, dict):
            arguments = args_raw
        else:
            arguments = {}
        tool_calls.append(
            ToolCall(
                id=str(_oattr(raw, "id", "") or ""),
                name=str(_oattr(fn, "name", "") or ""),
                arguments=arguments,
            )
        )

    stop_reason = str(_oattr(choice, "finish_reason", "") or "")
    usage_obj = _oattr(resp, "usage")
    usage: tuple[int, int] | None = None
    if usage_obj is not None:
        usage = (
            int(_oattr(usage_obj, "prompt_tokens", 0) or 0),
            int(_oattr(usage_obj, "completion_tokens", 0) or 0),
        )
    return AssistantTurn(
        text=str(text),
        tool_calls=tool_calls,
        stop_reason=stop_reason,
        usage=usage,
    )


class OpenAIProvider(AIProvider):
    name = "openai"
    supports_tools = True
    # Default base_url = OpenAI. Subclasses (DeepSeek) override.
    base_url: str | None = None

    def __init__(
        self,
        *,
        model: str,
        role: str,
        max_tokens: int | None = None,
        temperature: float | None = 0.0,
        api_key: str | None = None,
        base_url: str | None = None,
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
        if base_url is not None:
            self.base_url = base_url

    # ── Key / client ────────────────────────────────────────────────────
    def _resolve_key(self) -> str | None:
        return (
            self._api_key
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("OPEN_AI_API_KEY")
        )

    def available(self) -> bool:
        return bool(self._resolve_key())

    def _client_kwargs(self) -> dict[str, Any]:
        key = self._resolve_key()
        if not key:
            raise ProviderUnavailable(f"{self.name} key missing.")
        kwargs: dict[str, Any] = {"api_key": key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        return kwargs

    def _client(self) -> Any:
        try:
            import openai  # lazy — SDK is optional at import time
        except ImportError as exc:
            raise ProviderUnavailable("openai SDK is not installed.") from exc
        return openai.OpenAI(**self._client_kwargs())

    def _async_client(self) -> Any:
        """The async OpenAI client used for real incremental SSE streaming."""
        try:
            import openai  # lazy — SDK is optional at import time
        except ImportError as exc:
            raise ProviderUnavailable("openai SDK is not installed.") from exc
        return openai.AsyncOpenAI(**self._client_kwargs())

    # ── Tool-choice policy (overridden by DeepSeek) ─────────────────────
    def _tool_choice(self, tool_choice: str) -> Any:
        return tool_choice or "auto"

    # ── Translation ─────────────────────────────────────────────────────
    def _to_openai_payload(
        self, system: str, transcript: Transcript, tools: list[ToolSpec]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.extend(transcript_to_openai_messages(transcript))
        return messages, toolspecs_to_openai(tools)

    def _build_kwargs(
        self,
        *,
        system: str,
        transcript: Transcript,
        tools: list[ToolSpec],
        tool_choice: str,
        with_tools: bool,
    ) -> dict[str, Any]:
        messages, otools = self._to_openai_payload(system, transcript, tools)
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if self.max_tokens:
            kwargs["max_tokens"] = int(self.max_tokens)
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if with_tools and otools:
            kwargs["tools"] = otools
            kwargs["tool_choice"] = self._tool_choice(tool_choice)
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
            system=system,
            transcript=transcript,
            tools=tools,
            tool_choice=tool_choice,
            with_tools=True,
        )
        resp = await asyncio.to_thread(client.chat.completions.create, **kwargs)
        return parse_openai_response(resp)

    async def _stream_raw(
        self,
        *,
        system: str,
        transcript: Transcript,
        tools: list[ToolSpec] | None = None,
    ) -> AsyncIterator[str]:
        # Phase 1E: real OpenAI/DeepSeek SSE via ``AsyncOpenAI`` +
        # ``chat.completions.create(stream=True)``, yielding ``delta.content``. If
        # the SDK/stream errors *before* any text we degrade to a single-chunk
        # non-streaming completion (so the chat never crashes); after partial
        # output we stop (re-running would duplicate the answer).
        kwargs = self._build_kwargs(
            system=system,
            transcript=transcript,
            tools=tools or [],
            tool_choice="auto",
            with_tools=False,
        )
        produced = False
        try:
            client = self._async_client()
            stream = await client.chat.completions.create(**kwargs, stream=True)
            async for chunk in stream:
                delta = parse_openai_stream_delta(chunk)
                if delta:
                    produced = True
                    yield delta
            return
        except Exception:  # noqa: BLE001 — fall back to non-streaming below
            if produced:
                return
        # Fallback: single-chunk non-streaming completion.
        resp = await asyncio.to_thread(self._client().chat.completions.create, **kwargs)
        turn = parse_openai_response(resp)
        if turn.text:
            yield turn.text


__all__ = ["OpenAIProvider", "parse_openai_response", "parse_openai_stream_delta"]
