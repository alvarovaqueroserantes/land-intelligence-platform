"""Durable memory store for the Agent Platform (JSON-backed, fail-soft).

Two memory kinds share one store, namespaced by scope (``user`` / ``project``):

- **core** — a small, self-edited profile (Letta-style) that is *always* injected
  into the agent's context (durable preferences / facts the operator wants the
  agent to keep in mind).
- **long_term** — episodic/semantic facts retrieved by relevance each turn
  (keyword-overlap + recency scoring — deterministic, no embedding model needed).

The store is the default backend; a pgvector backend (reusing
`services/vector_store_interface`) is the production upgrade path. Every method is
fail-soft — a storage hiccup degrades to "no memory", never breaks chat.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config.logger import get_logger
from src.config.settings import config

logger = get_logger("assistant.memory.store")

_TOKEN = re.compile(r"[a-z0-9]+")


@dataclass
class MemoryRecord:
    id: str
    text: str
    kind: str  # "core" | "long_term"
    source: str = "agent"  # "agent" | "user" | "extracted"
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall((text or "").lower()))


def memory_dir() -> Path:
    override = os.getenv("REOS_AGENT_MEMORY_PATH", "").strip()
    if override:
        return Path(override)
    return config.Paths.BASE_DIR / "data" / "runtime" / "agent_memory"


class MemoryStore:
    """Per-namespace JSON file of `MemoryRecord`s with CRUD + relevance recall."""

    def __init__(self, namespace: str = "project") -> None:
        self.namespace = re.sub(r"[^a-z0-9_-]", "_", namespace.lower()) or "project"

    def _path(self) -> Path:
        return memory_dir() / f"{self.namespace}.json"

    def _load(self) -> list[dict[str, Any]]:
        path = self._path()
        if not path.exists():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception as exc:  # noqa: BLE001
            logger.warning("Memory read failed (%s): %s", path, exc)
            return []

    def _save(self, records: list[dict[str, Any]]) -> bool:
        try:
            path = self._path()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Memory write failed: %s", exc)
            return False

    # ── CRUD ────────────────────────────────────────────────────────────────
    def add(self, text: str, *, kind: str = "long_term", source: str = "agent") -> MemoryRecord | None:
        text = (text or "").strip()
        if not text:
            return None
        records = self._load()
        # De-dupe exact repeats (same kind + text).
        for r in records:
            if r.get("text") == text and r.get("kind") == kind:
                return MemoryRecord(**r)
        record = MemoryRecord(id=uuid.uuid4().hex[:12], text=text, kind=kind, source=source)
        records.append(record.to_dict())
        self._save(records)
        return record

    def all(self) -> list[MemoryRecord]:
        return [MemoryRecord(**r) for r in self._load() if r.get("id")]

    def core(self) -> list[MemoryRecord]:
        return [m for m in self.all() if m.kind == "core"]

    def delete(self, memory_id: str) -> bool:
        records = self._load()
        kept = [r for r in records if r.get("id") != memory_id]
        if len(kept) == len(records):
            return False
        self._save(kept)
        return True

    def clear(self) -> int:
        n = len(self._load())
        self._save([])
        return n

    # ── recall ───────────────────────────────────────────────────────────────
    def recall(self, query: str, *, k: int = 5) -> list[MemoryRecord]:
        """Top-k long_term memories by keyword overlap, recency as tie-breaker."""
        q = _tokens(query)
        scored: list[tuple[float, str, MemoryRecord]] = []
        for m in self.all():
            if m.kind == "core":
                continue
            overlap = len(q & _tokens(m.text))
            if overlap == 0 and q:
                continue
            scored.append((float(overlap), m.created_at, m))
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return [m for _, _, m in scored[:k]]


__all__ = ["MemoryRecord", "MemoryStore", "memory_dir"]
