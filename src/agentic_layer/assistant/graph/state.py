"""State schema for the durable assistant graph.

`scratchpad` + `citations` accumulate across specialist visits (reducer); the
other fields are last-write-wins. `messages` is set once from the turn input.
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict


def _extend(left: list[Any] | None, right: list[Any] | None) -> list[Any]:
    """Append reducer — accumulate findings/citations across the supervisor loop."""
    return (left or []) + (right or [])


class AssistantState(TypedDict, total=False):
    messages: list[dict[str, Any]]
    scratchpad: Annotated[list[str], _extend]
    citations: Annotated[list[dict[str, Any]], _extend]
    next_agent: str
    instruction: str
    rounds: int


__all__ = ["AssistantState"]
