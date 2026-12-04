"""AG-UI event mapping.

`AGUIStreamMapper` translates the agent's internal event dicts (`conversation`,
`thought`, `agent_start/agent_end`, `tool_call`, `tool_result`, `artifact`,
`token`, `citations`, `done`, `error`, and the future `interrupt`/`state`) into
the AG-UI standard event stream. It is stateful only to the minimum the protocol
requires: it tracks the open assistant **text message** (so a run of `token`s
becomes `TEXT_MESSAGE_START` → `TEXT_MESSAGE_CONTENT…` → `TEXT_MESSAGE_END`) and
assigns ids to runs/messages/tool-calls.

Pure + deterministic given an injected id factory (tests pass a counter); in
production `uuid4` hex ids are used. One internal event maps to zero-or-more
AG-UI events (`map(event) -> list[dict]`); call `finish()` to close a dangling
text message if the stream ended without `done`/`error`.

Reference: AG-UI protocol (https://docs.ag-ui.com/introduction).
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from typing import Any


class AGUIEventType:
    """AG-UI standard event types (string constants)."""

    RUN_STARTED = "RUN_STARTED"
    RUN_FINISHED = "RUN_FINISHED"
    RUN_ERROR = "RUN_ERROR"
    STEP_STARTED = "STEP_STARTED"
    STEP_FINISHED = "STEP_FINISHED"
    TEXT_MESSAGE_START = "TEXT_MESSAGE_START"
    TEXT_MESSAGE_CONTENT = "TEXT_MESSAGE_CONTENT"
    TEXT_MESSAGE_END = "TEXT_MESSAGE_END"
    TOOL_CALL_START = "TOOL_CALL_START"
    TOOL_CALL_ARGS = "TOOL_CALL_ARGS"
    TOOL_CALL_END = "TOOL_CALL_END"
    TOOL_CALL_RESULT = "TOOL_CALL_RESULT"
    STATE_SNAPSHOT = "STATE_SNAPSHOT"
    STATE_DELTA = "STATE_DELTA"
    CUSTOM = "CUSTOM"  # app-specific: artifact, thought, citations, interrupt, conversation


class AGUIStreamMapper:
    """Map internal agent events → AG-UI events. See module docstring."""

    def __init__(
        self,
        *,
        thread_id: str | None = None,
        run_id: str | None = None,
        id_factory: Callable[[], str] | None = None,
    ) -> None:
        self._id = id_factory or (lambda: uuid.uuid4().hex)
        self.thread_id = thread_id or self._id()
        self.run_id = run_id or self._id()
        self._run_started = False
        self._message_id: str | None = None  # open assistant text message
        self._tool_seq = 0

    # ── helpers ───────────────────────────────────────────────────────────
    def _start_run(self, out: list[dict[str, Any]]) -> None:
        if not self._run_started:
            self._run_started = True
            out.append({
                "type": AGUIEventType.RUN_STARTED,
                "threadId": self.thread_id,
                "runId": self.run_id,
            })

    def _close_message(self, out: list[dict[str, Any]]) -> None:
        if self._message_id is not None:
            out.append({"type": AGUIEventType.TEXT_MESSAGE_END, "messageId": self._message_id})
            self._message_id = None

    def _custom(self, name: str, value: Any) -> dict[str, Any]:
        return {"type": AGUIEventType.CUSTOM, "name": name, "value": value}

    # ── main mapping ──────────────────────────────────────────────────────
    def map(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        etype = event.get("type")
        out: list[dict[str, Any]] = []

        if etype == "conversation":
            self.thread_id = str(event.get("id") or self.thread_id)
            self._start_run(out)
            out.append(self._custom("conversation", {"id": self.thread_id, "title": event.get("title")}))
            return out

        # Any substantive event implies the run has started.
        self._start_run(out)

        if etype == "token":
            text = str(event.get("text") or "")
            if not text:
                return out
            if self._message_id is None:
                self._message_id = self._id()
                out.append({
                    "type": AGUIEventType.TEXT_MESSAGE_START,
                    "messageId": self._message_id,
                    "role": "assistant",
                })
            out.append({
                "type": AGUIEventType.TEXT_MESSAGE_CONTENT,
                "messageId": self._message_id,
                "delta": text,
            })
            return out

        if etype == "thought":
            return out + [self._custom("thought", str(event.get("text") or ""))]

        if etype == "agent_start":
            return out + [{
                "type": AGUIEventType.STEP_STARTED,
                "stepName": str(event.get("agent") or "agent"),
                "label": event.get("label"),
                "model": event.get("model"),
            }]

        if etype == "agent_end":
            return out + [{
                "type": AGUIEventType.STEP_FINISHED,
                "stepName": str(event.get("agent") or "agent"),
            }]

        if etype == "tool_call":
            self._tool_seq += 1
            # Prefer the provider-native tool-use id so a parallel result can
            # reference the exact call; fall back to a generated id.
            tool_call_id = str(event.get("id") or f"tc-{self._tool_seq}-{self._id()[:8]}")
            return out + [
                {
                    "type": AGUIEventType.TOOL_CALL_START,
                    "toolCallId": tool_call_id,
                    "toolCallName": str(event.get("tool") or "tool"),
                },
                {
                    "type": AGUIEventType.TOOL_CALL_ARGS,
                    "toolCallId": tool_call_id,
                    "delta": json.dumps(event.get("input") or {}),
                },
                {"type": AGUIEventType.TOOL_CALL_END, "toolCallId": tool_call_id},
            ]

        if etype == "tool_result":
            result_event: dict[str, Any] = {
                "type": AGUIEventType.TOOL_CALL_RESULT,
                "toolCallName": str(event.get("tool") or "tool"),
                "content": str(event.get("summary") or ""),
            }
            # Correlate to the originating call when the native tool-use id is present.
            if event.get("id"):
                result_event["toolCallId"] = str(event["id"])
            return out + [result_event]

        if etype == "artifact":
            return out + [self._custom("artifact", event.get("artifact"))]

        if etype == "citations":
            return out + [self._custom("citations", event.get("citations") or [])]

        if etype == "interrupt":  # human-in-the-loop approval (Phase 3)
            return out + [self._custom("interrupt", {k: v for k, v in event.items() if k != "type"})]

        if etype == "state":  # shared-state delta (Phase 5)
            return out + [{"type": AGUIEventType.STATE_DELTA, "delta": event.get("delta")}]

        if etype == "done":
            self._close_message(out)
            out.append({"type": AGUIEventType.RUN_FINISHED, "threadId": self.thread_id, "runId": self.run_id})
            return out

        if etype == "error":
            self._close_message(out)
            out.append({
                "type": AGUIEventType.RUN_ERROR,
                "message": str(event.get("message") or "error"),
            })
            return out

        # Unknown internal event → pass through as CUSTOM (forward-compatible).
        return out + [self._custom(str(etype or "event"), {k: v for k, v in event.items() if k != "type"})]

    def finish(self) -> list[dict[str, Any]]:
        """Close a dangling text message if the stream ended without done/error."""
        out: list[dict[str, Any]] = []
        self._close_message(out)
        return out


__all__ = ["AGUIEventType", "AGUIStreamMapper"]
