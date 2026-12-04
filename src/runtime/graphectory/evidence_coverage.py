"""Evidence coverage helpers."""
from __future__ import annotations

from typing import Any


def missing_required_sections(state: dict[str, Any]) -> list[str]:
    required = ("artifact_paths", "agent_reports", "investment_verdict", "final_memo")
    return [key for key in required if not state.get(key)]

