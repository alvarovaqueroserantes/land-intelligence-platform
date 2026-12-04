"""MemoryService — the agent's long-term + core memory, opt-in and fail-soft.

- **read** — `context_block(query)` returns the always-in-context core profile
  plus the most relevant long-term memories, formatted for injection into the
  agent's prompt.
- **write** — `remember(text, core=…)` stores a memory; `extract_and_store(...)`
  runs a best-effort LLM extraction of durable facts from a finished turn (after
  the answer is streamed, so it never adds latency).

Everything is gated by `REOS_AGENT_MEMORY` (default off) and degrades to a no-op on
any error — memory enriches chat but is never load-bearing.
"""

from __future__ import annotations

import os
from typing import Any

from src.config.logger import get_logger

from .store import MemoryRecord, MemoryStore

logger = get_logger("assistant.memory.service")

_MAX_CONTEXT_CHARS = 1400


def memory_enabled() -> bool:
    return os.getenv("REOS_AGENT_MEMORY", "0").strip().lower() in {"1", "true", "yes", "on"}


def extraction_enabled() -> bool:
    """Whether to LLM-extract durable facts on turn end (default on when memory
    is on; `REOS_AGENT_MEMORY_EXTRACT=0` disables just the extraction pass)."""
    return memory_enabled() and os.getenv("REOS_AGENT_MEMORY_EXTRACT", "1").strip().lower() not in {
        "0", "false", "no", "off",
    }


_EXTRACT_SYSTEM = (
    "You curate an AI assistant's long-term memory. From the latest exchange, extract "
    "only DURABLE, reusable facts or preferences about the user or project worth "
    "remembering for future conversations (e.g. 'prefers Region A industrial plots near ports', "
    "'budget is €30M'). Ignore one-off questions, pleasantries and transient details. "
    "Return 0-3 short, self-contained statements, one per line. If nothing is durable, "
    "return an empty response."
)


class MemoryService:
    def __init__(self, namespace: str = "project", *, store: MemoryStore | None = None) -> None:
        self.store = store or MemoryStore(namespace)

    # ── read ──────────────────────────────────────────────────────────────────
    def recall(self, query: str, *, k: int = 5) -> list[MemoryRecord]:
        if not memory_enabled():
            return []
        try:
            return self.store.recall(query, k=k)
        except Exception as exc:  # noqa: BLE001
            logger.warning("recall failed: %s", exc)
            return []

    def core_profile(self) -> list[MemoryRecord]:
        if not memory_enabled():
            return []
        try:
            return self.store.core()
        except Exception as exc:  # noqa: BLE001
            logger.warning("core_profile failed: %s", exc)
            return []

    def context_block(self, query: str, *, k: int = 5) -> str:
        """The memory context to inject into the agent prompt (or "" when off)."""
        if not memory_enabled():
            return ""
        core = self.core_profile()
        recalled = self.recall(query, k=k)
        if not core and not recalled:
            return ""
        lines: list[str] = []
        if core:
            lines.append("What you remember about the user/project:")
            lines += [f"- {m.text}" for m in core]
        if recalled:
            lines.append("Relevant past notes:")
            lines += [f"- {m.text}" for m in recalled]
        return "\n".join(lines)[:_MAX_CONTEXT_CHARS]

    # ── write ──────────────────────────────────────────────────────────────────
    def remember(self, text: str, *, core: bool = False, source: str = "user") -> MemoryRecord | None:
        if not memory_enabled():
            return None
        try:
            return self.store.add(text, kind="core" if core else "long_term", source=source)
        except Exception as exc:  # noqa: BLE001
            logger.warning("remember failed: %s", exc)
            return None

    def forget(self, memory_id: str) -> bool:
        if not memory_enabled():
            return False
        try:
            return self.store.delete(memory_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("forget failed: %s", exc)
            return False

    def extract_and_store(
        self, messages: list[dict[str, Any]], *, llm: Any | None = None, max_facts: int = 3
    ) -> list[MemoryRecord]:
        """Best-effort: LLM-extract durable facts from the recent exchange and
        store them as long-term memories. Never raises."""
        if not extraction_enabled():
            return []
        try:
            from langchain_core.messages import HumanMessage, SystemMessage

            from src.agentic_layer.assistant.agent import PlatformAssistant

            convo = PlatformAssistant._conversation_text(messages[-6:])
            if not convo.strip():
                return []
            model = llm
            if model is None:
                # Use the FAST tier (DeepSeek V4 Flash by default) so memory
                # extraction follows the configured model tiers — not a hardcoded
                # Claude call that surprises an all-DeepSeek session. Graceful
                # Claude fallback only when the DeepSeek key is missing.
                from src.agentic_layer.assistant.model_tiers import build_tier_model

                model = build_tier_model("fast", temperature=0.0).model
            result = model.invoke([
                SystemMessage(content=_EXTRACT_SYSTEM),
                HumanMessage(content=f"Latest exchange:\n{convo}\n\nDurable memories:"),
            ])
            text = getattr(result, "content", result)
            text = text if isinstance(text, str) else str(text)
            stored: list[MemoryRecord] = []
            for line in text.splitlines():
                fact = line.strip().lstrip("-•* ").strip()
                if len(fact) < 4:
                    continue
                rec = self.store.add(fact, kind="long_term", source="extracted")
                if rec is not None:
                    stored.append(rec)
                if len(stored) >= max_facts:
                    break
            return stored
        except Exception as exc:  # noqa: BLE001
            logger.warning("extract_and_store failed: %s", exc)
            return []


def get_memory_service(namespace: str = "project") -> MemoryService:
    return MemoryService(namespace)


__all__ = ["MemoryService", "get_memory_service", "memory_enabled", "extraction_enabled"]
