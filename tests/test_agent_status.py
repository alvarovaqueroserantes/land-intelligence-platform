"""Agent Platform observability — `agent_status()` (Inspector/monitoring surface)."""
from __future__ import annotations

from pathlib import Path

from src.agentic_layer.assistant.conversation_store import (
    JsonConversationStore,
    RedisConversationStore,
)


class _FakeRedis:
    def hset(self, *a, **k):
        return 1

    def hget(self, *a, **k):
        return None

    def zadd(self, *a, **k):
        return 1

    def zrevrange(self, *a, **k):
        return []

    def ping(self):
        return True


def test_agent_status_json_backend(tmp_path: Path, monkeypatch) -> None:
    store = JsonConversationStore(root=tmp_path)
    store.create()
    store.create()
    monkeypatch.setattr("src.api.conversation_service.get_default_conversation_store", lambda: store)
    from src.api.conversation_service import agent_status

    s = agent_status()
    assert s["store"]["backend"] == "json"
    assert s["store"]["reachable"] is True
    assert s["store"]["conversationCount"] == 2
    assert "totals" in s["llm"] and "byProvider" in s["llm"]
    assert "orchestrator" in s["runtime"] and "providerDefault" in s["runtime"]


def test_agent_status_redis_backend(monkeypatch) -> None:
    store = RedisConversationStore(client=_FakeRedis())
    monkeypatch.setattr("src.api.conversation_service.get_default_conversation_store", lambda: store)
    from src.api.conversation_service import agent_status

    s = agent_status()
    assert s["store"]["backend"] == "redis"
    assert s["store"]["reachable"] is True
    assert s["store"]["conversationCount"] == 0  # empty fake


def test_agent_status_runtime_flags(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("REOS_ASSISTANT_ORCHESTRATOR", "0")
    monkeypatch.setenv("REOS_AGENT_MEMORY", "1")
    monkeypatch.setenv("REOS_AGENT_ACTIONS_ENABLED", "0")  # explicit off (default is now on)
    monkeypatch.setattr(
        "src.api.conversation_service.get_default_conversation_store",
        lambda: JsonConversationStore(root=tmp_path),
    )
    from src.api.conversation_service import agent_status

    runtime = agent_status()["runtime"]
    assert runtime["orchestrator"] is False
    assert runtime["memoryEnabled"] is True
    assert runtime["actionsEnabled"] is False
