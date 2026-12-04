"""Policy decision persistence helpers."""
from __future__ import annotations

from pathlib import Path

from src.config.settings import read_json_file, write_json_file
from src.runtime.policy.schemas import PolicyDecision


def append_policy_decisions(path: Path, decisions: list[PolicyDecision]) -> list[dict]:
    current = read_json_file(path, default=[])
    if not isinstance(current, list):
        current = []
    current.extend(decision.to_dict() for decision in decisions)
    write_json_file(path, current)
    return current

