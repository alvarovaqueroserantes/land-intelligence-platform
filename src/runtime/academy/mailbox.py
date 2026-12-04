"""Run mailbox abstraction for run-scoped events and operator messages."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config.settings import read_json_file, write_json_file
from src.runtime.academy.schemas import utc_now_iso


@dataclass
class RunMailbox:
    run_ref: str
    path: Path

    def append(self, message_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        current = read_json_file(self.path, default=[])
        if not isinstance(current, list):
            current = []
        message = {
            "type": message_type,
            "payload": payload,
            "createdAt": utc_now_iso(),
        }
        current.append(message)
        write_json_file(self.path, current)
        return message

    def read(self) -> list[dict[str, Any]]:
        current = read_json_file(self.path, default=[])
        return current if isinstance(current, list) else []


def mailbox_for_run(runtime_root: Path, run_ref: str) -> RunMailbox:
    return RunMailbox(run_ref=run_ref, path=runtime_root / "mailboxes" / f"{run_ref}.json")

