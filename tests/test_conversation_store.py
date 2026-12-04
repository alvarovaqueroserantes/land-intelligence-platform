"""Conversation persistence — store (JSON + Redis parity), chat persistence,
and the CRUD/search service.

The store backs the resumable Assistant threads; these lock its lifecycle
(create → append → rename → pin → search → delete), the JSON↔Redis parity (via
an in-memory fake client), and that `stream_assistant` emits a `conversation`
frame + persists the turn.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.agentic_layer.assistant.conversation_store import (
    JsonConversationStore,
    RedisConversationStore,
    derive_title,
)


# ── in-memory fake redis (hset/hget/zadd/zrevrange/zrem/delete/ping) ──────────
class _FakeRedis:
    def __init__(self) -> None:
        self.h: dict[str, dict[str, str]] = {}
        self.z: dict[str, dict[str, float]] = {}

    def hset(self, key, mapping=None, **kw):
        self.h.setdefault(key, {}).update(mapping or kw)
        return 1

    def hget(self, key, field):
        return self.h.get(key, {}).get(field)

    def zadd(self, key, mapping):
        self.z.setdefault(key, {}).update(mapping)
        return len(mapping)

    def zrevrange(self, key, start, end):
        ids = [k for k, _ in sorted(self.z.get(key, {}).items(), key=lambda kv: kv[1], reverse=True)]
        end = len(ids) - 1 if end == -1 else end
        return ids[start : end + 1]

    def zrem(self, key, member):
        return 1 if self.z.get(key, {}).pop(member, None) is not None else 0

    def delete(self, key):
        return 1 if self.h.pop(key, None) is not None else 0

    def ping(self):
        return True


def _stores(base: Path):
    return [JsonConversationStore(root=base / "json"), RedisConversationStore(client=_FakeRedis())]


# ── title derivation ─────────────────────────────────────────────────────────
def test_derive_title_from_first_user_message() -> None:
    assert derive_title([{"role": "assistant", "content": "hi"}, {"role": "user", "content": "Residential in Region A?"}]) == "Residential in Region A?"
    assert derive_title([]) == "New conversation"
    long = "x" * 200
    assert derive_title([{"role": "user", "content": long}]).endswith("…")


# ── full lifecycle, run against BOTH backends (parity) ───────────────────────
def test_store_lifecycle_parity(tmp_path: Path) -> None:
    for store in _stores(tmp_path):
        convo = store.create(provider="deepseek")
        cid = convo["id"]
        assert store.get(cid)["provider"] == "deepseek"
        assert store.get(cid)["title"] == "New conversation"

        # append a turn → title derives from the first user message
        store.append_turn(
            cid,
            {"role": "user", "content": "Where is the most residential_land?"},
            {"role": "assistant", "content": "CountryA.", "artifacts": [{"type": "chart"}]},
        )
        got = store.get(cid)
        assert got["title"] == "Where is the most residential_land?"
        assert [m["role"] for m in got["messages"]] == ["user", "assistant"]
        assert got["messages"][1]["artifacts"] == [{"type": "chart"}]

        # summaries: preview = last message, messageCount, ordering helpers present
        summaries = store.list_summaries()
        assert len(summaries) == 1
        assert summaries[0]["messageCount"] == 2
        assert summaries[0]["preview"] == "CountryA."

        # rename + pin
        store.rename(cid, "My memo")
        assert store.get(cid)["title"] == "My memo"
        store.set_pinned(cid, True)
        assert store.get(cid)["pinned"] is True

        # search hits title + body, misses on nonsense
        assert any(s["id"] == cid for s in store.search("residential_land"))  # body
        assert any(s["id"] == cid for s in store.search("memo"))  # title
        assert store.search("zzz-nope") == []

        # delete
        assert store.delete(cid) is True
        assert store.get(cid) is None
        assert store.delete(cid) is False  # idempotent


def test_list_orders_pinned_first_then_recent(tmp_path: Path) -> None:
    store = JsonConversationStore(root=tmp_path)
    a = store.create()
    b = store.create()
    c = store.create()
    store.append_turn(a["id"], {"role": "user", "content": "a"})  # bumps a's updatedAt last-ish
    store.set_pinned(c["id"], True)
    ids = [s["id"] for s in store.list_summaries()]
    assert ids[0] == c["id"]  # pinned first
    assert set(ids) == {a["id"], b["id"], c["id"]}


# ── chat persistence wiring (stream_assistant) ───────────────────────────────
def test_stream_assistant_emits_conversation_and_persists(tmp_path: Path, monkeypatch) -> None:
    store = JsonConversationStore(root=tmp_path)

    class _FakeAgent:
        def __init__(self, **_kw): ...
        def stream(self, _messages):
            yield {"type": "token", "text": "Hello "}
            yield {"type": "token", "text": "world"}
            yield {"type": "artifact", "artifact": {"type": "chart", "title": "c"}}
            yield {"type": "citations", "citations": [{"type": "entity", "id": "e1", "label": "E1"}]}
            yield {"type": "done"}

    import src.agentic_layer.assistant as pkg

    monkeypatch.setattr(pkg, "PlatformAssistant", _FakeAgent)
    monkeypatch.setenv("REOS_ASSISTANT_ORCHESTRATOR", "0")  # exercise the single-agent persistence path
    from src.api.assistant_service import stream_assistant

    frames = list(
        stream_assistant([{"role": "user", "content": "hi"}], provider="claude", store=store)
    )
    decoded = [json.loads(f[len(b"data: ") : -2]) for f in frames]
    assert decoded[0]["type"] == "conversation" and decoded[0]["id"]
    cid = decoded[0]["id"]

    saved = store.get(cid)
    assert saved is not None
    assert [m["role"] for m in saved["messages"]] == ["user", "assistant"]
    assistant_turn = saved["messages"][1]
    assert assistant_turn["content"] == "Hello world"
    assert assistant_turn["artifacts"] == [{"type": "chart", "title": "c"}]
    assert assistant_turn["citations"] == [{"type": "entity", "id": "e1", "label": "E1"}]
    assert saved["title"] == "hi"  # derived


def test_stream_assistant_resumes_existing_conversation(tmp_path: Path, monkeypatch) -> None:
    store = JsonConversationStore(root=tmp_path)
    convo = store.create()
    store.append_turn(
        convo["id"],
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "one"},
    )

    class _FakeAgent:
        def __init__(self, **_kw): ...
        def stream(self, _messages):
            yield {"type": "token", "text": "two"}
            yield {"type": "done"}

    import src.agentic_layer.assistant as pkg

    monkeypatch.setattr(pkg, "PlatformAssistant", _FakeAgent)
    monkeypatch.setenv("REOS_ASSISTANT_ORCHESTRATOR", "0")  # exercise the single-agent persistence path
    from src.api.assistant_service import stream_assistant

    list(stream_assistant([{"role": "user", "content": "second"}], conversation_id=convo["id"], store=store))
    saved = store.get(convo["id"])
    # original 2 turns + new user + new assistant = 4
    assert len(saved["messages"]) == 4
    assert saved["messages"][-1]["content"] == "two"


# ── service layer ────────────────────────────────────────────────────────────
def test_service_patch_and_search(tmp_path: Path, monkeypatch) -> None:
    store = JsonConversationStore(root=tmp_path)
    monkeypatch.setattr(
        "src.api.conversation_service.get_default_conversation_store", lambda: store
    )
    from src.api import conversation_service as svc

    convo = store.create()
    store.append_turn(convo["id"], {"role": "user", "content": "servicing costs in CountryA"})

    listed = svc.list_conversations()["conversations"]
    assert len(listed) == 1

    patched = svc.patch_conversation(convo["id"], title="Renamed", pinned=True)
    assert patched["title"] == "Renamed" and patched["pinned"] is True

    found = svc.search_conversations("servicing costs")["conversations"]
    assert any(s["id"] == convo["id"] for s in found)

    assert svc.delete_conversation(convo["id"]) is True
    assert svc.get_conversation(convo["id"]) is None
