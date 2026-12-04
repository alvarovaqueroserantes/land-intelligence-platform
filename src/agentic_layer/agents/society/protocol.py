"""Society communication protocol — structured message passing between agents.

Inspired by HiGraAgent (ACL 2026) Seeker+Librarian dual-agent protocol,
extended to 5 roles for land intelligence.
"""
from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Intent(str, Enum):
    REPORT = "report"       # Agent shares findings
    CRITIQUE = "critique"   # Agent flags issues in another's findings
    QUERY = "query"         # Agent requests information
    COMMAND = "command"     # Strategist directs another agent
    RESPONSE = "response"   # Reply to a query


class SocietyMessage(BaseModel):
    """One message in the agent society."""

    sender: str = Field(min_length=1)
    recipient: str = ""  # empty = broadcast
    intent: Intent = Intent.REPORT
    payload: dict[str, Any] = Field(default_factory=dict)
    message_id: str = Field(default="")
    in_reply_to: str = ""  # references another message_id
    sent_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    confidence: float = 0.5


class SocietyBoard:
    """Shared message board for the agent society.

    Agents post messages and subscribe to relevant ones. The Strategist
    reads the full board to make allocation decisions. The Librarian
    archives resolved messages to the KG.
    """

    def __init__(self) -> None:
        self._messages: list[SocietyMessage] = []
        self._resolved: set[str] = set()

    def post(self, msg: SocietyMessage) -> str:
        """Post a message. Returns the message_id."""
        if not msg.message_id:
            import uuid

            msg.message_id = uuid.uuid4().hex[:12]
        self._messages.append(msg)
        return msg.message_id

    def inbox(self, recipient: str, *, intent: Intent | None = None) -> list[SocietyMessage]:
        """Messages addressed to ``recipient`` or broadcast, newest first."""
        msgs = [
            m for m in self._messages
            if (m.recipient == recipient or m.recipient == "")
            and (intent is None or m.intent == intent)
            and m.message_id not in self._resolved
        ]
        return sorted(msgs, key=lambda m: m.sent_at, reverse=True)

    def resolve(self, message_id: str) -> None:
        """Mark a message as resolved (archived by Librarian)."""
        self._resolved.add(message_id)

    @property
    def pending_count(self) -> int:
        return sum(1 for m in self._messages if m.message_id not in self._resolved)

    @property
    def all_messages(self) -> list[SocietyMessage]:
        return list(self._messages)


__all__ = ["SocietyBoard", "SocietyMessage", "Intent"]
