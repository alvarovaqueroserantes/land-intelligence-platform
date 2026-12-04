"""Gemini (Google) provider — native tool-use via the ``google-genai`` SDK.

Phase 1F. Additive: registering ``gemini`` needs only this module + the two
data-driven hooks in :mod:`config` (model ids) and :mod:`factory` (auto-order /
instantiation). The ``google-genai`` SDK is **lazy-imported inside the call
methods** so this module imports cleanly (and torch-free) even when the SDK is
absent or a key is not configured.

Gemini's wire shape differs from Anthropic/OpenAI: turns use roles ``user`` /
``model``; a tool call is a ``functionCall`` part on a ``model`` turn and a tool
result is a ``functionResponse`` part on a ``user`` turn. Function calls have no
provider-side id, so we use the function *name* as the neutral ``ToolCall.id``
(and match responses by that name). Tools are declared as
``[{function_declarations: [...]}]`` and ``system`` is passed via the request
config's ``system_instruction``.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from typing import Any

from src.agentic_layer.providers.base import AIProvider, ProviderUnavailable
from src.agentic_layer.providers.tooling import (
    AssistantMsg,
    AssistantTurn,
    ToolCall,
    ToolResultsMsg,
    ToolSpec,
    Transcript,
    UserMsg,
    convert_message_content_for_openai,
)


def _gattr(obj: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` off an SDK object (attribute) or a mock (dict)."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


# ══════════════════════════════════════════════════════════════════════════════
# Pure translation (independently testable, no SDK needed)
# ══════════════════════════════════════════════════════════════════════════════
def _content_to_gemini_parts(content: Any) -> list[dict[str, Any]]:
    """A neutral ``UserMsg.content`` → Gemini ``parts`` list.

    Reuses the OpenAI content converter to turn Anthropic-shaped image blocks into
    ``inline_data`` parts; plain text becomes a single ``text`` part."""
    if isinstance(content, str):
        return [{"text": content or " "}]
    parts: list[dict[str, Any]] = []
    for block in convert_message_content_for_openai(content) if isinstance(content, list) else []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text" and block.get("text"):
            parts.append({"text": str(block["text"])})
        elif block.get("type") == "image_url":
            url = str((block.get("image_url") or {}).get("url", ""))
            if url.startswith("data:") and ";base64," in url:
                header, data = url.split(";base64,", 1)
                media_type = header[len("data:"):] or "image/jpeg"
                parts.append({"inline_data": {"mime_type": media_type, "data": data}})
    return parts or [{"text": " "}]


def transcript_to_gemini_contents(transcript: Transcript) -> list[dict[str, Any]]:
    """Neutral transcript → Gemini ``contents`` (roles ``user`` / ``model``;
    ``function_call`` / ``function_response`` parts)."""
    contents: list[dict[str, Any]] = []
    for msg in transcript or []:
        if isinstance(msg, UserMsg):
            contents.append({"role": "user", "parts": _content_to_gemini_parts(msg.content)})
        elif isinstance(msg, AssistantMsg):
            parts: list[dict[str, Any]] = []
            if msg.text:
                parts.append({"text": msg.text})
            for call in msg.tool_calls:
                parts.append({"function_call": {"name": call.name, "args": call.arguments}})
            contents.append({"role": "model", "parts": parts or [{"text": msg.text or " "}]})
        elif isinstance(msg, ToolResultsMsg):
            parts = [
                {
                    "function_response": {
                        # ToolResult.call_id carries the function name for Gemini.
                        "name": res.call_id,
                        "response": {"result": res.content},
                    }
                }
                for res in msg.results
            ]
            contents.append({"role": "user", "parts": parts})
    return contents


def toolspecs_to_gemini(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    """Neutral tool specs → Gemini ``[{function_declarations: [...]}]``.

    An empty ``parameters`` object is omitted (Gemini rejects a declaration whose
    schema has no properties)."""
    declarations: list[dict[str, Any]] = []
    for t in tools or []:
        decl: dict[str, Any] = {"name": t.name, "description": t.description}
        schema = t.input_schema or {}
        props = schema.get("properties") if isinstance(schema, dict) else None
        if isinstance(props, dict) and props:
            decl["parameters"] = schema
        declarations.append(decl)
    return [{"function_declarations": declarations}] if declarations else []


def parse_gemini_response(resp: Any) -> AssistantTurn:
    """Parse a Gemini ``generate_content`` response into a neutral turn.

    Tolerates SDK objects (attribute access) and dicts/namespaces (tests)."""
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    candidates = _gattr(resp, "candidates", []) or []
    stop_reason = ""
    if candidates:
        first = candidates[0]
        stop_reason = str(_gattr(first, "finish_reason", "") or "")
        content = _gattr(first, "content", None)
        parts = (_gattr(content, "parts", []) or []) if content is not None else []
        for part in parts:
            fc = _gattr(part, "function_call", None)
            if fc is not None:
                name = str(_gattr(fc, "name", "") or "")
                args = dict(_gattr(fc, "args", {}) or {})
                tool_calls.append(ToolCall(id=name, name=name, arguments=args))
                continue
            text = _gattr(part, "text", "")
            if text:
                text_parts.append(str(text))
    usage_obj = _gattr(resp, "usage_metadata", None)
    usage: tuple[int, int] | None = None
    if usage_obj is not None:
        usage = (
            int(_gattr(usage_obj, "prompt_token_count", 0) or 0),
            int(_gattr(usage_obj, "candidates_token_count", 0) or 0),
        )
    return AssistantTurn(
        text="\n".join(text_parts),
        tool_calls=tool_calls,
        stop_reason=stop_reason,
        usage=usage,
    )


class GeminiProvider(AIProvider):
    name = "gemini"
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
            or os.getenv("GOOGLE_GEMINI_API_KEY")
            or os.getenv("GEMINI_API_KEY")
        )

    def available(self) -> bool:
        return bool(self._resolve_key())

    def _client(self) -> Any:
        try:
            from google import genai  # lazy — SDK optional at import time
        except ImportError as exc:
            raise ProviderUnavailable("google-genai SDK is not installed.") from exc
        key = self._resolve_key()
        if not key:
            raise ProviderUnavailable(
                "Gemini key missing (GOOGLE_GEMINI_API_KEY / GEMINI_API_KEY)."
            )
        return genai.Client(api_key=key)

    # ── Request config ──────────────────────────────────────────────────
    def _generate_config(self, *, system: str, tools: list[ToolSpec]) -> Any:
        """Build the ``GenerateContentConfig`` (falls back to a plain dict so the
        call path is exercisable with a mocked client and no SDK installed)."""
        cfg: dict[str, Any] = {}
        if system:
            cfg["system_instruction"] = system
        if self.temperature is not None:
            cfg["temperature"] = self.temperature
        if self.max_tokens:
            cfg["max_output_tokens"] = int(self.max_tokens)
        gemini_tools = toolspecs_to_gemini(tools)
        if gemini_tools:
            cfg["tools"] = gemini_tools
        try:  # prefer the typed config when the SDK is available
            from google.genai import types  # type: ignore

            return types.GenerateContentConfig(**cfg)
        except Exception:  # noqa: BLE001 — dict config is accepted by the SDK + mocks
            return cfg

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
        contents = transcript_to_gemini_contents(transcript)
        config = self._generate_config(system=system, tools=tools)
        resp = await asyncio.to_thread(
            client.models.generate_content,
            model=self.model,
            contents=contents,
            config=config,
        )
        return parse_gemini_response(resp)

    async def _stream_raw(
        self,
        *,
        system: str,
        transcript: Transcript,
        tools: list[ToolSpec] | None = None,
    ) -> AsyncIterator[str]:
        # Real Gemini SSE via ``generate_content_stream``; degrade to a single-chunk
        # non-streaming completion if the SDK/stream errors before any text.
        contents = transcript_to_gemini_contents(transcript)
        config = self._generate_config(system=system, tools=[])
        produced = False
        try:
            client = self._client()

            def _collect() -> list[Any]:
                return list(
                    client.models.generate_content_stream(
                        model=self.model, contents=contents, config=config
                    )
                )

            for chunk in await asyncio.to_thread(_collect):
                text = _gattr(chunk, "text", "") or ""
                if text:
                    produced = True
                    yield str(text)
            return
        except Exception:  # noqa: BLE001 — fall back to non-streaming below
            if produced:
                return
        resp = await asyncio.to_thread(
            self._client().models.generate_content,
            model=self.model,
            contents=contents,
            config=config,
        )
        turn = parse_gemini_response(resp)
        if turn.text:
            yield turn.text


__all__ = [
    "GeminiProvider",
    "parse_gemini_response",
    "transcript_to_gemini_contents",
    "toolspecs_to_gemini",
]
