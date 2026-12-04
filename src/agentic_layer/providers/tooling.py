"""Neutral tool-use primitives + provider-agnostic message translation.

Phase 1A — the ADDITIVE foundation of the Unified Provider Layer. This module is
deliberately **torch-free** (it must be importable without pulling the heavy ML
stack) and has no dependency on ``claude_provider`` (which imports ``torch`` and
``langchain_anthropic``). The small translation helpers that already existed as
private functions in ``claude_provider`` are **copied here verbatim** rather than
imported, exactly as the Phase-1A brief requires — importing them would drag
torch into every consumer of the provider layer.

What lives here:

  * neutral, provider-agnostic dataclasses (``ToolSpec`` / ``ToolCall`` /
    ``ToolResult`` / ``AssistantTurn``) and transcript message types
    (``UserMsg`` / ``AssistantMsg`` / ``ToolResultsMsg``);
  * pure translation functions turning a neutral transcript + tool specs into
    the Anthropic and OpenAI wire shapes (and back), including image blocks and
    the OpenAI strict-schema sanitiser;
  * :func:`async_retry_with_jitter`, an async sibling of
    ``src.runtime.llm_retry.retry_with_jitter`` that **reuses the same
    ``is_retryable`` classifier** (no forked logic).
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from src.runtime.llm_retry import is_retryable

T = TypeVar("T")

# Models that reject an explicit ``temperature`` (depth via output_config.effort).
# Mirrors ``claude_provider._NO_TEMPERATURE_MODELS`` — copied to keep this module
# torch-free (importing claude_provider would pull torch + langchain_anthropic).
NO_TEMPERATURE_MODELS: frozenset[str] = frozenset(
    {
        "claude-fable-5",
        "claude-opus-4-8",
        "claude-opus-4-7",
        "claude-opus-4-6",
        "claude-opus-4-5",
    }
)


# ══════════════════════════════════════════════════════════════════════════════
# Neutral tool-use primitives
# ══════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class ToolSpec:
    """A provider-agnostic tool declaration (JSON-Schema ``input_schema``)."""

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """A single tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    """The result of dispatching a :class:`ToolCall` back to the model."""

    call_id: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class AssistantTurn:
    """One assistant turn: free text + any requested tool calls + stop reason.

    ``usage`` is ``(input_tokens, output_tokens)`` when the provider reported it,
    else ``None``.
    """

    text: str
    tool_calls: list[ToolCall]
    stop_reason: str
    usage: tuple[int, int] | None = None


# ══════════════════════════════════════════════════════════════════════════════
# Transcript message types
# ══════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class UserMsg:
    """A user message — plain text, or a content-block list (e.g. image blocks
    in the Anthropic block shape ``{"type":"image","source":{...}}``)."""

    content: str | list[dict[str, Any]]


@dataclass(frozen=True)
class AssistantMsg:
    """A prior assistant message replayed into the transcript (text + tool calls)."""

    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass(frozen=True)
class ToolResultsMsg:
    """Tool results fed back to the model after an ``AssistantMsg`` with calls."""

    results: list[ToolResult]


TranscriptItem = UserMsg | AssistantMsg | ToolResultsMsg
Transcript = list  # list[TranscriptItem] — kept unsubscripted for broad tolerance


# ══════════════════════════════════════════════════════════════════════════════
# Async classified retry (reuses the SAME is_retryable classifier)
# ══════════════════════════════════════════════════════════════════════════════
async def async_retry_with_jitter(
    fn: Callable[[], Awaitable[T]],
    *,
    retries: int = 4,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    retriable: Callable[[BaseException], bool] = is_retryable,
    sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    rand: Callable[[], float] = random.random,
) -> T:
    """Await ``fn()`` with classified retry + full-jitter backoff.

    ``retries`` is the maximum number of attempts (including the first). The
    retry *classifier* is the shared :func:`src.runtime.llm_retry.is_retryable`
    — this is the async twin of ``retry_with_jitter``, not a fork of its policy.
    Non-retryable errors raise immediately; the last attempt always raises.
    ``sleep`` / ``rand`` are injectable so tests need no real time.
    """
    attempts = max(1, int(retries))
    for attempt in range(attempts):
        try:
            return await fn()
        except Exception as exc:  # noqa: BLE001 — classify then re-raise/retry
            if not retriable(exc) or attempt == attempts - 1:
                raise
            cap = min(max_delay, base_delay * (2**attempt))
            await sleep(rand() * cap)  # full jitter ∈ [0, cap)
    raise RuntimeError("async_retry_with_jitter: unreachable")  # pragma: no cover


# ══════════════════════════════════════════════════════════════════════════════
# Content / message translation helpers (copied verbatim from claude_provider to
# keep this module torch-free — see module docstring).
# ══════════════════════════════════════════════════════════════════════════════
def normalize_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                text = block.get("text")
                if text:
                    parts.append(str(text))
            else:
                text = getattr(block, "text", None)
                if text:
                    parts.append(str(text))
        return "\n".join(parts)
    return str(content)


def convert_message_content_for_openai(content: Any) -> Any:
    if isinstance(content, str):
        return content or " "
    if isinstance(content, list):
        openai_parts: list[dict[str, Any]] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    text = block.get("text")
                    if text:
                        openai_parts.append({"type": "text", "text": str(text)})
                    continue
                source = block.get("source")
                if block.get("type") == "image" and isinstance(source, dict):
                    media_type = str(source.get("media_type", "image/jpeg"))
                    data = str(source.get("data", ""))
                    if data:
                        openai_parts.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{media_type};base64,{data}"},
                            }
                        )
                    continue
            text = getattr(block, "text", None)
            if text:
                openai_parts.append({"type": "text", "text": str(text)})
        return openai_parts if openai_parts else " "
    return str(content) or " "


def convert_messages_for_openai(messages: Any) -> list[dict[str, Any]]:
    if isinstance(messages, str):
        return [{"role": "user", "content": messages or " "}]

    items = messages if isinstance(messages, (list, tuple)) else [messages]
    normalized: list[dict[str, Any]] = []
    for message in items:
        if isinstance(message, dict):
            role = str(message.get("role", "user")).lower()
            content = message.get("content", "")
        elif isinstance(message, BaseMessage):
            if isinstance(message, SystemMessage):
                role = "system"
            elif isinstance(message, HumanMessage):
                role = "user"
            else:
                role = "assistant"
            content = message.content
        else:
            role = "user"
            content = str(message)

        if role not in {"system", "user", "assistant"}:
            role = "user"

        normalized.append(
            {"role": role, "content": convert_message_content_for_openai(content)}
        )
    return normalized


def extract_openai_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(part for part in parts if part)
    return str(content)


def _extract_json_object(text: str) -> str:
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        return match.group(0)
    return text


def _looks_like_instance(data: dict[str, Any], schema: type[BaseModel]) -> bool:
    """True if ``data`` already carries the schema's own field names at the top
    level (so a ``properties`` key is a real field, not the schema envelope)."""
    try:
        fields = set(getattr(schema, "model_fields", {}).keys())
    except Exception:  # noqa: BLE001
        return False
    return bool(fields) and len(fields & set(data.keys())) >= max(1, len(fields) // 2)


def parse_structured_response(text: str, schema: type[BaseModel]) -> BaseModel:
    """Validate an OpenAI-compatible reply against ``schema``, tolerating the
    JSON-Schema *envelope* some providers (notably DeepSeek) emit.

    Copied from ``claude_provider._parse_structured_response`` — first tries the
    flat parse, then unwraps up to two ``{"properties": {...}}`` envelopes.
    """
    cleaned = _extract_json_object(text)
    try:
        return schema.model_validate_json(cleaned)
    except Exception:
        try:
            data = json.loads(cleaned)
        except Exception:
            raise  # not JSON at all — surface the original failure
        for _ in range(2):
            if (
                isinstance(data, dict)
                and isinstance(data.get("properties"), dict)
                and not _looks_like_instance(data, schema)
            ):
                data = data["properties"]
            else:
                break
        return schema.model_validate(data)


def to_openai_strict_schema(schema: Any) -> Any:
    """Coerce a Pydantic-generated JSON Schema into OpenAI ``strict`` shape.

    Copied verbatim from ``claude_provider._to_openai_strict_schema``: enforces
    ``additionalProperties: false`` + every property ``required`` at every object
    level and strips the draft-2020 keywords OpenAI strict mode rejects. Pure
    function — never mutates the input.
    """
    _STRICT_UNSUPPORTED_KEYWORDS = {
        "default", "examples", "minLength", "maxLength", "pattern",
        "format", "minimum", "maximum",
        "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
        "contentEncoding", "contentMediaType",
        "discriminator", "deprecated", "readOnly", "writeOnly",
    }

    def _walk(node: Any) -> Any:
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if not isinstance(node, dict):
            return node
        out: dict[str, Any] = {}
        for k, v in node.items():
            if k in _STRICT_UNSUPPORTED_KEYWORDS:
                continue
            out[k] = _walk(v)
        is_object = (out.get("type") == "object") or ("properties" in out)
        if is_object:
            out.setdefault("type", "object")
            out["additionalProperties"] = False
            props = out.get("properties") or {}
            if isinstance(props, dict) and props:
                out["required"] = list(props.keys())
        return out

    return _walk(schema)


# ══════════════════════════════════════════════════════════════════════════════
# Transcript ⇄ provider wire-format translation (pure functions, independently
# testable). Providers call these; parsing of SDK responses lives in the provider
# classes (it needs the SDK object shapes).
# ══════════════════════════════════════════════════════════════════════════════
def toolspecs_to_anthropic(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {"name": t.name, "description": t.description, "input_schema": t.input_schema}
        for t in (tools or [])
    ]


def toolspecs_to_openai(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": to_openai_strict_schema(t.input_schema),
            },
        }
        for t in (tools or [])
    ]


def transcript_to_anthropic_messages(transcript: Transcript) -> list[dict[str, Any]]:
    """Neutral transcript → Anthropic ``messages`` list (tool_use / tool_result
    content blocks). The system prompt is passed separately by the provider."""
    messages: list[dict[str, Any]] = []
    for msg in transcript or []:
        if isinstance(msg, UserMsg):
            messages.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AssistantMsg):
            blocks: list[dict[str, Any]] = []
            if msg.text:
                blocks.append({"type": "text", "text": msg.text})
            for call in msg.tool_calls:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": call.arguments,
                    }
                )
            messages.append({"role": "assistant", "content": blocks or (msg.text or "")})
        elif isinstance(msg, ToolResultsMsg):
            result_blocks: list[dict[str, Any]] = []
            for res in msg.results:
                block: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": res.call_id,
                    "content": res.content,
                }
                if res.is_error:
                    block["is_error"] = True
                result_blocks.append(block)
            messages.append({"role": "user", "content": result_blocks})
    return messages


def transcript_to_openai_messages(transcript: Transcript) -> list[dict[str, Any]]:
    """Neutral transcript → OpenAI ``messages`` list (native ``tool_calls`` on the
    assistant message + ``role:"tool"`` messages for results). Image blocks in a
    ``UserMsg`` are converted to OpenAI ``image_url`` parts."""
    messages: list[dict[str, Any]] = []
    for msg in transcript or []:
        if isinstance(msg, UserMsg):
            messages.append(
                {"role": "user", "content": convert_message_content_for_openai(msg.content)}
            )
        elif isinstance(msg, AssistantMsg):
            entry: dict[str, Any] = {"role": "assistant", "content": msg.text or None}
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(call.arguments, ensure_ascii=False),
                        },
                    }
                    for call in msg.tool_calls
                ]
            messages.append(entry)
        elif isinstance(msg, ToolResultsMsg):
            for res in msg.results:
                messages.append(
                    {"role": "tool", "tool_call_id": res.call_id, "content": res.content}
                )
    return messages


__all__ = [
    "ToolSpec",
    "ToolCall",
    "ToolResult",
    "AssistantTurn",
    "UserMsg",
    "AssistantMsg",
    "ToolResultsMsg",
    "TranscriptItem",
    "Transcript",
    "NO_TEMPERATURE_MODELS",
    "async_retry_with_jitter",
    "normalize_message_content",
    "convert_message_content_for_openai",
    "convert_messages_for_openai",
    "extract_openai_text",
    "parse_structured_response",
    "to_openai_strict_schema",
    "toolspecs_to_anthropic",
    "toolspecs_to_openai",
    "transcript_to_anthropic_messages",
    "transcript_to_openai_messages",
]
