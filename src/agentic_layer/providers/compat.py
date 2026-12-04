"""``LangChainCompat`` — a ``.invoke`` / ``.with_structured_output`` / ``.stream``
shim over an :class:`AIProvider`.

Phase 1A. Lets existing LangChain-style call-sites consume the new provider layer
unchanged. It builds a neutral transcript from LangChain messages (or a plain
string / dict list), calls the provider's ``run_tools`` / ``stream``, and reuses
the copied ``parse_structured_response`` / ``loud_extract_json`` for structured
output. Async→sync bridging uses the loop-aware pattern from
``assistant/mcp_host.py::_run`` (``asyncio.run`` when there is no running loop, a
one-shot worker thread when called from inside one).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
from typing import TYPE_CHECKING, Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from src.agentic_layer.providers.tooling import (
    AssistantMsg,
    UserMsg,
    parse_structured_response,
    to_openai_strict_schema,
)
from src.runtime.llm_json import loud_extract_json

if TYPE_CHECKING:
    from src.agentic_layer.providers.base import AIProvider


def _run(coro: Any) -> Any:
    """Run a coroutine to completion from a sync OR async context.

    Mirrors ``assistant/mcp_host.py::_run``: ``asyncio.run`` when no loop is
    running, else a one-shot worker thread with its own loop.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(coro)).result()


async def _drain(agen: Any) -> list[str]:
    chunks: list[str] = []
    async for chunk in agen:
        chunks.append(chunk)
    return chunks


def _role_content(message: Any) -> tuple[str, Any]:
    if isinstance(message, dict):
        return str(message.get("role", "user")).lower(), message.get("content", "")
    if isinstance(message, BaseMessage):
        if isinstance(message, SystemMessage):
            return "system", message.content
        if isinstance(message, HumanMessage):
            return "user", message.content
        return "assistant", message.content
    if isinstance(message, (list, tuple)) and len(message) == 2:
        return str(message[0]).lower(), message[1]
    return "user", str(message)


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("text"):
                parts.append(str(block["text"]))
        return "\n".join(parts)
    return str(content)


def _messages_to_transcript(messages: Any) -> tuple[list[Any], str]:
    if isinstance(messages, str):
        return [UserMsg(content=messages)], ""
    items = messages if isinstance(messages, (list, tuple)) else [messages]
    system_parts: list[str] = []
    transcript: list[Any] = []
    for message in items:
        role, content = _role_content(message)
        if role == "system":
            system_parts.append(_text(content))
        elif role == "assistant":
            transcript.append(AssistantMsg(text=_text(content), tool_calls=[]))
        else:
            transcript.append(UserMsg(content=content))
    return transcript, "\n\n".join(p for p in system_parts if p)


class LangChainCompat:
    """A minimal LangChain-chat-model-shaped adapter over an :class:`AIProvider`."""

    def __init__(self, provider: AIProvider) -> None:
        self._provider = provider
        self.role = getattr(provider, "role", "")
        self.model = getattr(provider, "model", "")

    def invoke(self, messages: Any) -> AIMessage:
        transcript, system = _messages_to_transcript(messages)
        turn = _run(
            self._provider.run_tools(system=system, transcript=transcript, tools=[])
        )
        return AIMessage(content=turn.text or "")

    def with_structured_output(self, schema: Any, **_: Any) -> _CompatStructured:
        return _CompatStructured(self._provider, schema)

    def stream(self, messages: Any):
        transcript, system = _messages_to_transcript(messages)
        chunks = _run(
            _drain(self._provider.stream(system=system, transcript=transcript, tools=[]))
        )
        yield from chunks


class _CompatStructured:
    """The ``.with_structured_output(schema).invoke(...)`` surface."""

    def __init__(self, provider: AIProvider, schema: Any) -> None:
        self._provider = provider
        self._schema = schema

    def invoke(self, messages: Any) -> Any:
        transcript, system = _messages_to_transcript(messages)
        instruction = self._schema_instruction()
        sys_prompt = f"{system}\n\n{instruction}" if system else instruction
        turn = _run(
            self._provider.run_tools(
                system=sys_prompt, transcript=transcript, tools=[]
            )
        )
        if isinstance(self._schema, type) and issubclass(self._schema, BaseModel):
            return parse_structured_response(turn.text, self._schema)
        return loud_extract_json(turn.text, expect=dict, context="compat_structured")

    def _schema_instruction(self) -> str:
        try:
            if isinstance(self._schema, type) and issubclass(self._schema, BaseModel):
                strict = to_openai_strict_schema(self._schema.model_json_schema())
            elif isinstance(self._schema, dict):
                strict = to_openai_strict_schema(self._schema)
            else:
                strict = {}
        except Exception:  # noqa: BLE001
            strict = {}
        return (
            "Return ONLY a JSON object matching this schema — a flat instance, not "
            'the schema itself, not wrapped in a "properties" object:\n'
            f"{json.dumps(strict, ensure_ascii=True)}"
        )


__all__ = ["LangChainCompat"]
