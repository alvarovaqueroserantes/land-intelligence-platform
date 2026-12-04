"""PostgresConversationStore — relational conversation persistence.

Exercised against an in-memory psycopg-shaped fake connection (the repo's stub
pattern) so the full CRUD contract is covered without a live Postgres: create →
append turns → get (reconstruct, incl. assistant tool steps/artifacts) → list
(ordering) → search → rename → pin → delete, plus the pure row→dict helpers.
"""
from __future__ import annotations

import contextlib
import itertools
from typing import Any

import pytest

from src.agentic_layer.assistant import conversation_store as cs


# ── in-memory psycopg-shaped fake ───────────────────────────────────────────
class _FakeCursor:
    def __init__(self, conn: _FakePg) -> None:
        self._conn = conn
        self._result: list[tuple] = []
        self.rowcount = 0

    def execute(self, sql: str, params: tuple = ()) -> None:
        self._result, self.rowcount = self._conn.run(sql, params)

    def fetchone(self):
        return self._result[0] if self._result else None

    def fetchall(self):
        return list(self._result)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakePg:
    """Simulates the two tables in memory, keyed off SQL keywords."""

    def __init__(self) -> None:
        self.convs: dict[str, dict[str, Any]] = {}
        self.turns: list[dict[str, Any]] = []
        self._clock = itertools.count(1)

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self)

    def commit(self) -> None:  # noqa: D401
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def _summary_rows(self, ids: list[str]) -> list[tuple]:
        rows = []
        for cid in ids:
            c = self.convs[cid]
            cturns = [t for t in self.turns if t["conversation_id"] == cid]
            preview = cturns[-1]["content"] if cturns else None
            rows.append((cid, c["title"], c["provider"], c["pinned"], c["created_at"],
                         c["updated_at"], len(cturns), preview))
        rows.sort(key=lambda r: (1 if r[3] else 0, r[5]), reverse=True)
        return rows

    def run(self, sql: str, params: tuple) -> tuple[list[tuple], int]:
        s = " ".join(sql.split())
        if s.startswith("CREATE TABLE") or s.startswith("CREATE INDEX") or "CREATE TABLE IF NOT EXISTS" in s:
            return [], 0
        if s.startswith("INSERT INTO assistant_conversations"):
            cid, title, provider = params
            t = next(self._clock)
            self.convs[cid] = {"title": title, "provider": provider, "pinned": False,
                               "created_at": t, "updated_at": t}
            c = self.convs[cid]
            return [(cid, c["title"], c["provider"], c["pinned"], c["created_at"], c["updated_at"])], 1
        if s.startswith("SELECT c.title, COALESCE"):
            (cid,) = params
            if cid not in self.convs:
                return [], 0
            seqs = [t["seq"] for t in self.turns if t["conversation_id"] == cid]
            return [(self.convs[cid]["title"], max(seqs) if seqs else 0)], 1
        if s.startswith("INSERT INTO assistant_turns"):
            cid, seq, role, content, ts, arts, cits, trace = params
            self.turns.append({"conversation_id": cid, "seq": seq, "role": role, "content": content,
                               "tool_steps": ts, "artifacts": arts, "citations": cits, "agent_trace": trace})
            return [], 1
        if s.startswith("UPDATE assistant_conversations SET updated_at = now(), title = COALESCE"):
            new_title, cid = params
            if cid not in self.convs:
                return [], 0
            if new_title is not None:
                self.convs[cid]["title"] = new_title
            self.convs[cid]["updated_at"] = next(self._clock)
            return [], 1
        if s.startswith("UPDATE assistant_conversations SET title ="):
            title, cid = params
            if cid not in self.convs:
                return [], 0
            self.convs[cid]["title"] = title
            self.convs[cid]["updated_at"] = next(self._clock)
            return [], 1
        if s.startswith("UPDATE assistant_conversations SET pinned ="):
            pinned, cid = params
            if cid not in self.convs:
                return [], 0
            self.convs[cid]["pinned"] = bool(pinned)
            self.convs[cid]["updated_at"] = next(self._clock)
            return [], 1
        if s.startswith("DELETE FROM assistant_conversations"):
            (cid,) = params
            existed = cid in self.convs
            self.convs.pop(cid, None)
            self.turns = [t for t in self.turns if t["conversation_id"] != cid]
            return [], (1 if existed else 0)
        if s.startswith("SELECT id, title, provider, pinned, created_at, updated_at FROM assistant_conversations"):
            (cid,) = params
            if cid not in self.convs:
                return [], 0
            c = self.convs[cid]
            return [(cid, c["title"], c["provider"], c["pinned"], c["created_at"], c["updated_at"])], 1
        if s.startswith("SELECT role, content, tool_steps"):
            (cid,) = params
            rows = sorted((t for t in self.turns if t["conversation_id"] == cid), key=lambda t: t["seq"])
            return ([(t["role"], t["content"], t["tool_steps"], t["artifacts"], t["citations"], t["agent_trace"])
                     for t in rows], len(rows))
        if "WHERE c.title ILIKE" in s:  # search
            like, _like2, _limit = params
            needle = like.strip("%").lower()
            hits = [cid for cid, c in self.convs.items()
                    if needle in (c["title"] or "").lower()
                    or any(needle in (t["content"] or "").lower()
                           for t in self.turns if t["conversation_id"] == cid)]
            return self._summary_rows(hits), len(hits)
        if "FROM assistant_conversations c" in s:  # list_summaries
            return self._summary_rows(list(self.convs)), len(self.convs)
        raise AssertionError(f"unhandled SQL: {s[:80]}")


@pytest.fixture
def pg(monkeypatch):
    fake = _FakePg()

    @contextlib.contextmanager
    def _conn():
        yield fake

    monkeypatch.setattr("src.runtime.db.connection", _conn, raising=False)
    monkeypatch.setattr("src.runtime.db.is_available", lambda: True, raising=False)
    return cs.PostgresConversationStore()


# ── tests ────────────────────────────────────────────────────────────────────
def test_create_get_roundtrip(pg) -> None:
    conv = pg.create(provider="auto", title=None)
    assert conv["id"] and conv["messages"] == [] and conv["provider"] == "auto"
    got = pg.get(conv["id"])
    assert got["id"] == conv["id"]
    assert pg.get("missing") is None


def test_append_turns_reconstructs_assistant_steps(pg) -> None:
    conv = pg.create()
    pg.append_turn(
        conv["id"],
        {"role": "user", "content": "Best industrial land sites in CountryA?"},
        {"role": "assistant", "content": "Here you go.",
         "toolSteps": [{"tool": "kg_search"}], "artifacts": [{"type": "table"}],
         "citations": [{"type": "entity", "id": "e1"}], "agentTrace": [{"type": "agent_start"}]},
    )
    got = pg.get(conv["id"])
    assert [m["role"] for m in got["messages"]] == ["user", "assistant"]
    asst = got["messages"][1]
    assert asst["toolSteps"] == [{"tool": "kg_search"}]
    assert asst["artifacts"] == [{"type": "table"}]
    assert asst["citations"][0]["id"] == "e1"
    assert asst["agentTrace"] == [{"type": "agent_start"}]
    # title auto-derived from the first user message
    assert got["title"].startswith("Best industrial land sites")


def test_append_to_missing_returns_none(pg) -> None:
    assert pg.append_turn("nope", {"role": "user", "content": "x"}) is None


def test_list_summaries_orders_pinned_then_recent(pg) -> None:
    a = pg.create(title="Alpha")
    b = pg.create(title="Beta")
    pg.append_turn(a["id"], {"role": "user", "content": "later edit to A"})  # A now most recent
    pg.set_pinned(b["id"], True)  # B pinned → first regardless of recency
    summaries = pg.list_summaries()
    assert summaries[0]["id"] == b["id"] and summaries[0]["pinned"] is True
    assert {s["id"] for s in summaries} == {a["id"], b["id"]}
    assert summaries[0]["messageCount"] == 0


def test_search_matches_title_and_content(pg) -> None:
    a = pg.create(title="CountryA residential_land")
    b = pg.create(title="Unrelated")
    pg.append_turn(b["id"], {"role": "user", "content": "tell me about industrial land in Region A"})
    assert {s["id"] for s in pg.search("countrya")} == {a["id"]}
    assert {s["id"] for s in pg.search("region_a")} == {b["id"]}
    assert pg.search("   ") == []


def test_rename_pin_delete(pg) -> None:
    conv = pg.create(title="Old")
    assert pg.rename(conv["id"], "New name")["title"] == "New name"
    assert pg.set_pinned(conv["id"], True)["pinned"] is True
    assert pg.delete(conv["id"]) is True
    assert pg.delete(conv["id"]) is False
    assert pg.get(conv["id"]) is None


def test_build_store_selects_postgres(monkeypatch) -> None:
    monkeypatch.setenv("REOS_CONVERSATION_STORE", "postgres")
    monkeypatch.setattr("src.runtime.db.is_available", lambda: True, raising=False)
    fake = _FakePg()

    @contextlib.contextmanager
    def _conn():
        yield fake

    monkeypatch.setattr("src.runtime.db.connection", _conn, raising=False)
    cs.reset_default_conversation_store()
    store = cs.build_conversation_store()
    assert type(store).__name__ == "PostgresConversationStore"
    cs.reset_default_conversation_store()


# ── pure helpers ─────────────────────────────────────────────────────────────
def test_as_list_handles_str_and_list() -> None:
    assert cs._as_list('[{"a":1}]') == [{"a": 1}]
    assert cs._as_list([{"b": 2}]) == [{"b": 2}]
    assert cs._as_list(None) == [] and cs._as_list("not json") == []
