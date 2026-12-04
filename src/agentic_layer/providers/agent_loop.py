"""``run_agent`` — a native tool-use agent loop with a structured-output fallback.

Phase 1A. Given a provider, a system prompt, a transcript, tool specs, and a
``dispatch`` coroutine/callable, :func:`run_agent`:

  * calls ``provider.run_tools`` and appends the assistant turn to the transcript;
  * stops when the model returns no tool calls (or hits a budget);
  * dispatches all requested tool calls **in parallel** (``asyncio.gather``) and
    feeds the results back as a ``ToolResultsMsg``;
  * guards against the DeepSeek "identical tool call on repeat" loop;
  * honours ``max_steps`` and ``max_changes`` budgets.

When ``provider.supports_tools`` is False it transparently degrades to
:func:`run_agent_structured`, a minimal structured-output ReAct loop that plans
one JSON step at a time (parsed with ``loud_extract_json``) and returns the SAME
:class:`AssistantTurn` shape.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Callable
from typing import Any

from src.agentic_layer.providers.base import AIProvider
from src.agentic_layer.providers.tooling import (
    AssistantMsg,
    AssistantTurn,
    ToolCall,
    ToolResult,
    ToolResultsMsg,
    ToolSpec,
    Transcript,
    UserMsg,
)
from src.runtime.llm_json import loud_extract_json

Dispatch = Callable[[ToolCall], Any]  # sync or async → str / ToolResult
Emit = Callable[[Any], Any] | None


def _signature(calls: list[ToolCall]) -> tuple[tuple[str, str], ...]:
    return tuple(
        (c.name, json.dumps(c.arguments, sort_keys=True, ensure_ascii=False)) for c in calls
    )


async def _maybe_emit(emit: Emit, event: Any) -> None:
    if emit is None:
        return
    try:
        res = emit(event)
        if inspect.isawaitable(res):
            await res
    except Exception:  # noqa: BLE001 — an observer must never break the loop
        pass


async def _dispatch_one(dispatch: Dispatch, call: ToolCall) -> ToolResult:
    try:
        res = dispatch(call)
        if inspect.isawaitable(res):
            res = await res
    except Exception as exc:  # noqa: BLE001 — surface tool failure to the model
        return ToolResult(call_id=call.id, content=f"error: {exc}", is_error=True)
    if isinstance(res, ToolResult):
        return res
    return ToolResult(call_id=call.id, content="" if res is None else str(res))


async def run_agent(
    provider: AIProvider,
    *,
    system: str = "",
    transcript: Transcript,
    tools: list[ToolSpec] | None = None,
    dispatch: Dispatch,
    max_steps: int = 12,
    max_changes: int | None = None,
    emit: Emit = None,
) -> AssistantTurn:
    """Run a native tool-use loop, degrading to the structured fallback when the
    provider does not support native tools."""
    tools = tools or []
    if not provider.supports_tools:
        return await run_agent_structured(
            provider,
            system=system,
            transcript=transcript,
            tools=tools,
            dispatch=dispatch,
            max_steps=max_steps,
            max_changes=max_changes,
            emit=emit,
        )

    work: Transcript = list(transcript)
    changes = 0
    prev_signature: tuple[tuple[str, str], ...] | None = None
    last_turn: AssistantTurn | None = None

    for _ in range(max(1, max_steps)):
        turn = await provider.run_tools(system=system, transcript=work, tools=tools)
        last_turn = turn
        await _maybe_emit(emit, turn)

        if not turn.tool_calls:
            return turn

        signature = _signature(turn.tool_calls)
        if signature == prev_signature:
            # DeepSeek (and others) can repeat the exact same call forever.
            return AssistantTurn(
                text=turn.text,
                tool_calls=[],
                stop_reason="repeat_guard",
                usage=turn.usage,
            )
        prev_signature = signature

        calls = list(turn.tool_calls)
        if max_changes is not None:
            remaining = max_changes - changes
            if remaining <= 0:
                return AssistantTurn(
                    text=turn.text,
                    tool_calls=[],
                    stop_reason="max_changes",
                    usage=turn.usage,
                )
            calls = calls[:remaining]

        work.append(AssistantMsg(text=turn.text, tool_calls=calls))
        results = await asyncio.gather(*[_dispatch_one(dispatch, c) for c in calls])
        changes += len(calls)
        work.append(ToolResultsMsg(results=list(results)))

    return AssistantTurn(
        text=last_turn.text if last_turn else "",
        tool_calls=[],
        stop_reason="max_steps",
        usage=last_turn.usage if last_turn else None,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Structured-output fallback (providers without native tool use)
# ══════════════════════════════════════════════════════════════════════════════
def _structured_plan_instructions(tools: list[ToolSpec]) -> str:
    lines = [
        "You are an agent that plans ONE step at a time. On each turn reply with a "
        "single JSON object and NOTHING else.",
        'To call a tool: {"tool": "<name>", "arguments": {<json args>}}.',
        'When you are done: {"final": "<your final answer>"}.',
    ]
    if tools:
        lines.append("Available tools:")
        for t in tools:
            lines.append(f"  - {t.name}: {t.description}")
    return "\n".join(lines)


async def run_agent_structured(
    provider: AIProvider,
    *,
    system: str = "",
    transcript: Transcript,
    tools: list[ToolSpec] | None = None,
    dispatch: Dispatch,
    max_steps: int = 12,
    max_changes: int | None = None,
    emit: Emit = None,
) -> AssistantTurn:
    """Minimal structured-output ReAct fallback. Returns the same
    :class:`AssistantTurn` shape as :func:`run_agent`."""
    tools = tools or []
    work: Transcript = list(transcript)
    changes = 0
    prev_signature: tuple[str, str] | None = None
    last_text = ""

    plan_instructions = _structured_plan_instructions(tools)
    sys_prompt = f"{system}\n\n{plan_instructions}" if system else plan_instructions

    for step in range(max(1, max_steps)):
        turn = await provider.run_tools(system=sys_prompt, transcript=work, tools=[])
        last_text = turn.text
        await _maybe_emit(emit, turn)

        plan = loud_extract_json(turn.text, expect=dict, context="provider_structured_plan")
        if not isinstance(plan, dict) or (
            "tool" not in plan or plan.get("final") is not None or "answer" in plan
        ):
            final_text = ""
            if isinstance(plan, dict):
                final_text = str(plan.get("final") or plan.get("answer") or turn.text)
            else:
                final_text = turn.text
            return AssistantTurn(
                text=final_text, tool_calls=[], stop_reason="stop", usage=turn.usage
            )

        name = str(plan.get("tool"))
        raw_args = plan.get("arguments")
        args = raw_args if isinstance(raw_args, dict) else {}

        signature = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
        if signature == prev_signature:
            return AssistantTurn(
                text=turn.text, tool_calls=[], stop_reason="repeat_guard", usage=turn.usage
            )
        prev_signature = signature

        if max_changes is not None and changes >= max_changes:
            return AssistantTurn(
                text=turn.text, tool_calls=[], stop_reason="max_changes", usage=turn.usage
            )

        call = ToolCall(id=f"call_{step}", name=name, arguments=args)
        result = await _dispatch_one(dispatch, call)
        changes += 1
        work.append(AssistantMsg(text=turn.text, tool_calls=[call]))
        work.append(ToolResultsMsg(results=[result]))

    return AssistantTurn(
        text=last_text, tool_calls=[], stop_reason="max_steps", usage=None
    )


# Re-exported so callers can hand-build a transcript quickly.
def user_turn(content: str | list[dict[str, Any]]) -> UserMsg:
    return UserMsg(content=content)


__all__ = ["run_agent", "run_agent_structured", "user_turn"]
