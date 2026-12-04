"""Conversation persistence for the platform Assistant.

The Assistant chat was stateless (the thread lived only in the browser). This
store makes conversations durable + resumable, mirroring the Academy job-bus
pattern: **Redis primary, JSON-on-disk fallback** so it works offline by default
and scales when `REOS_REDIS_URL` is configured.

A conversation is ``{id, title, createdAt, updatedAt, pinned, provider,
messages:[turn]}`` where a turn is the verbatim shape the cockpit renders +
the orchestrator produces: ``{role, content, toolSteps, artifacts, citations,
agentTrace}``. Both backends are defensive — a missing/corrupt record yields
``None``/empty rather than raising, so the chat path never breaks on a storage
hiccup.

Backend selection (`build_conversation_store`), by `REOS_CONVERSATION_STORE`:
**`postgres`** (relational — one row per conversation + one per turn, tool steps /
artifacts / citations / agent trace as JSONB, so every step is durable AND
queryable; uses the shared `runtime.db` pool) → **`redis`** (when `REOS_REDIS_URL`
is set) → **JSON-on-disk** (default, ``data/runtime/conversations/``). Each tier
falls back to the next on failure so the chat path never breaks.
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from src.config.settings import config, read_json_file, write_json_file

logger = logging.getLogger(__name__)

MAX_TITLE_LEN = 80


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _new_id() -> str:
    return uuid.uuid4().hex


def _epoch(iso: str | None) -> float:
    if not iso:
        return 0.0
    try:
        return datetime.fromisoformat(iso).timestamp()
    except ValueError:
        return 0.0


def derive_title(messages: list[dict[str, Any]]) -> str:
    """First user message → a short title (the chat-app convention)."""
    for msg in messages:
        if msg.get("role") == "user":
            text = str(msg.get("content") or "").strip().replace("\n", " ")
            if text:
                return text[:MAX_TITLE_LEN] + ("…" if len(text) > MAX_TITLE_LEN else "")
    return "New conversation"


def _summary(conv: dict[str, Any]) -> dict[str, Any]:
    """Compact list-row view of a conversation (no message bodies)."""
    messages = conv.get("messages") or []
    preview = ""
    for msg in reversed(messages):
        if msg.get("content"):
            preview = str(msg["content"]).strip().replace("\n", " ")[:140]
            break
    return {
        "id": conv.get("id"),
        "title": conv.get("title") or "Untitled",
        "createdAt": conv.get("createdAt"),
        "updatedAt": conv.get("updatedAt"),
        "pinned": bool(conv.get("pinned")),
        "provider": conv.get("provider"),
        "messageCount": len(messages),
        "preview": preview,
    }


def _new_conversation(*, provider: str, title: str | None) -> dict[str, Any]:
    now = _now()
    return {
        "id": _new_id(),
        "title": (title or "New conversation")[:MAX_TITLE_LEN],
        "createdAt": now,
        "updatedAt": now,
        "pinned": False,
        "provider": provider,
        "messages": [],
    }


def _order_summaries(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pinned first, then most-recently-updated."""
    return sorted(
        summaries,
        key=lambda s: (1 if s.get("pinned") else 0, _epoch(s.get("updatedAt"))),
        reverse=True,
    )


def _matches(conv: dict[str, Any], needle: str) -> bool:
    if needle in (conv.get("title") or "").lower():
        return True
    return any(needle in str(m.get("content") or "").lower() for m in (conv.get("messages") or []))


class ConversationStore(Protocol):
    def create(self, *, provider: str = "claude", title: str | None = None) -> dict[str, Any]: ...
    def get(self, conversation_id: str) -> dict[str, Any] | None: ...
    def list_summaries(self, *, limit: int = 100) -> list[dict[str, Any]]: ...
    def append_turn(
        self, conversation_id: str, *turns: dict[str, Any], title: str | None = None
    ) -> dict[str, Any] | None: ...
    def rename(self, conversation_id: str, title: str) -> dict[str, Any] | None: ...
    def set_pinned(self, conversation_id: str, pinned: bool) -> dict[str, Any] | None: ...
    def delete(self, conversation_id: str) -> bool: ...
    def search(self, query: str, *, limit: int = 50) -> list[dict[str, Any]]: ...


# ---------------------------------------------------------------------------
# JSON-on-disk backend (default / offline)
# ---------------------------------------------------------------------------
class JsonConversationStore:
    """One JSON file per conversation under ``data/runtime/conversations/``."""

    def __init__(self, *, root: Path | None = None) -> None:
        self.root = Path(root) if root else (config.Paths.BASE_DIR / "data" / "runtime" / "conversations")
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, conversation_id: str) -> Path:
        return self.root / f"{conversation_id}.json"

    def create(self, *, provider: str = "claude", title: str | None = None) -> dict[str, Any]:
        conv = _new_conversation(provider=provider, title=title)
        write_json_file(self._path(conv["id"]), conv)
        return conv

    def get(self, conversation_id: str) -> dict[str, Any] | None:
        payload = read_json_file(self._path(conversation_id), default=None)
        # read_json_file returns {} for a missing/empty file, so gate on a real id.
        return payload if isinstance(payload, dict) and payload.get("id") else None

    def _all(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for path in self.root.glob("*.json"):
            payload = read_json_file(path, default=None)
            if isinstance(payload, dict) and payload.get("id"):
                out.append(payload)
        return out

    def list_summaries(self, *, limit: int = 100) -> list[dict[str, Any]]:
        return _order_summaries([_summary(c) for c in self._all()])[: max(0, int(limit))]

    def append_turn(
        self, conversation_id: str, *turns: dict[str, Any], title: str | None = None
    ) -> dict[str, Any] | None:
        conv = self.get(conversation_id)
        if conv is None:
            return None
        conv.setdefault("messages", []).extend(turns)
        if title:
            conv["title"] = title[:MAX_TITLE_LEN]
        elif conv.get("title") in (None, "", "New conversation"):
            conv["title"] = derive_title(conv["messages"])
        conv["updatedAt"] = _now()
        write_json_file(self._path(conversation_id), conv)
        return conv

    def _patch(self, conversation_id: str, **fields: Any) -> dict[str, Any] | None:
        conv = self.get(conversation_id)
        if conv is None:
            return None
        conv.update(fields)
        conv["updatedAt"] = _now()
        write_json_file(self._path(conversation_id), conv)
        return conv

    def rename(self, conversation_id: str, title: str) -> dict[str, Any] | None:
        return self._patch(conversation_id, title=(title or "Untitled")[:MAX_TITLE_LEN])

    def set_pinned(self, conversation_id: str, pinned: bool) -> dict[str, Any] | None:
        return self._patch(conversation_id, pinned=bool(pinned))

    def delete(self, conversation_id: str) -> bool:
        path = self._path(conversation_id)
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:
            logger.warning("Could not delete conversation %s: %s", conversation_id, exc)
            return False

    def search(self, query: str, *, limit: int = 50) -> list[dict[str, Any]]:
        needle = (query or "").strip().lower()
        if not needle:
            return []
        hits = [_summary(c) for c in self._all() if _matches(c, needle)]
        return _order_summaries(hits)[: max(0, int(limit))]


# ---------------------------------------------------------------------------
# Redis backend (production; mirrors RedisJobBus)
# ---------------------------------------------------------------------------
class RedisConversationStore:
    """Hash per conversation + a ZSET index scored by updatedAt for ordering."""

    CONV_KEY = "arx:conv:{id}"
    INDEX_KEY = "arx:conv:index"

    def __init__(self, *, redis_url: str | None = None, client: Any | None = None) -> None:
        if client is not None:
            self.client = client
            return
        if redis_url is None:
            raise RuntimeError("RedisConversationStore requires either redis_url or a client.")
        try:
            import redis  # type: ignore
        except ImportError as exc:  # pragma: no cover — optional dep
            raise RuntimeError("redis package is required for RedisConversationStore") from exc
        self.client = redis.Redis.from_url(redis_url, decode_responses=True)

    def _key(self, conversation_id: str) -> str:
        return self.CONV_KEY.format(id=conversation_id)

    def _save(self, conv: dict[str, Any]) -> dict[str, Any]:
        self.client.hset(self._key(conv["id"]), mapping={"payload": json.dumps(conv)})
        self.client.zadd(self.INDEX_KEY, {conv["id"]: _epoch(conv.get("updatedAt"))})
        return conv

    def create(self, *, provider: str = "claude", title: str | None = None) -> dict[str, Any]:
        return self._save(_new_conversation(provider=provider, title=title))

    def get(self, conversation_id: str) -> dict[str, Any] | None:
        raw = self.client.hget(self._key(conversation_id), "payload")
        if not raw:
            return None
        try:
            payload = json.loads(raw)
            return payload if isinstance(payload, dict) else None
        except (ValueError, TypeError):
            return None

    def _all(self) -> list[dict[str, Any]]:
        ids = self.client.zrevrange(self.INDEX_KEY, 0, -1) or []
        out: list[dict[str, Any]] = []
        for cid in ids:
            conv = self.get(str(cid))
            if conv is not None:
                out.append(conv)
        return out

    def list_summaries(self, *, limit: int = 100) -> list[dict[str, Any]]:
        return _order_summaries([_summary(c) for c in self._all()])[: max(0, int(limit))]

    def append_turn(
        self, conversation_id: str, *turns: dict[str, Any], title: str | None = None
    ) -> dict[str, Any] | None:
        conv = self.get(conversation_id)
        if conv is None:
            return None
        conv.setdefault("messages", []).extend(turns)
        if title:
            conv["title"] = title[:MAX_TITLE_LEN]
        elif conv.get("title") in (None, "", "New conversation"):
            conv["title"] = derive_title(conv["messages"])
        conv["updatedAt"] = _now()
        return self._save(conv)

    def rename(self, conversation_id: str, title: str) -> dict[str, Any] | None:
        conv = self.get(conversation_id)
        if conv is None:
            return None
        conv["title"] = (title or "Untitled")[:MAX_TITLE_LEN]
        conv["updatedAt"] = _now()
        return self._save(conv)

    def set_pinned(self, conversation_id: str, pinned: bool) -> dict[str, Any] | None:
        conv = self.get(conversation_id)
        if conv is None:
            return None
        conv["pinned"] = bool(pinned)
        conv["updatedAt"] = _now()
        return self._save(conv)

    def delete(self, conversation_id: str) -> bool:
        removed = self.client.delete(self._key(conversation_id))
        self.client.zrem(self.INDEX_KEY, conversation_id)
        return bool(removed)

    def search(self, query: str, *, limit: int = 50) -> list[dict[str, Any]]:
        needle = (query or "").strip().lower()
        if not needle:
            return []
        hits = [_summary(c) for c in self._all() if _matches(c, needle)]
        return _order_summaries(hits)[: max(0, int(limit))]


# ---------------------------------------------------------------------------
# Factory + singleton
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Postgres backend (relational: conversations + per-turn rows → queryable steps)
# ---------------------------------------------------------------------------
_PG_SCHEMA = """
CREATE TABLE IF NOT EXISTS assistant_conversations (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL DEFAULT 'New conversation',
    provider    TEXT,
    pinned      BOOLEAN NOT NULL DEFAULT FALSE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS assistant_turns (
    id              BIGSERIAL PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES assistant_conversations(id) ON DELETE CASCADE,
    seq             INTEGER NOT NULL,
    role            TEXT NOT NULL,
    content         TEXT,
    tool_steps      JSONB NOT NULL DEFAULT '[]'::jsonb,
    artifacts       JSONB NOT NULL DEFAULT '[]'::jsonb,
    citations       JSONB NOT NULL DEFAULT '[]'::jsonb,
    agent_trace     JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_assistant_turns_conv ON assistant_turns (conversation_id, seq);
CREATE INDEX IF NOT EXISTS ix_assistant_conv_updated ON assistant_conversations (updated_at DESC);
"""


def _iso(value: Any) -> str:
    """A TIMESTAMPTZ (datetime) or pre-formatted str → ISO-8601 string."""
    if value is None:
        return ""
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _as_list(value: Any) -> list[Any]:
    """JSONB column → list (psycopg may hand back a decoded list or a JSON str)."""
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


def _pg_turn_from_row(row: tuple[Any, ...]) -> dict[str, Any]:
    """(role, content, tool_steps, artifacts, citations, agent_trace) → turn dict."""
    role, content, tool_steps, artifacts, citations, agent_trace = row
    turn: dict[str, Any] = {"role": role, "content": content or ""}
    if role == "assistant":
        turn["toolSteps"] = _as_list(tool_steps)
        turn["artifacts"] = _as_list(artifacts)
        turn["citations"] = _as_list(citations)
        turn["agentTrace"] = _as_list(agent_trace)
    return turn


def _pg_conversation_from_rows(conv_row: tuple[Any, ...], turn_rows: list[tuple[Any, ...]]) -> dict[str, Any]:
    """(conversation row, ordered turn rows) → the canonical conversation dict."""
    cid, title, provider, pinned, created_at, updated_at = conv_row
    return {
        "id": cid,
        "title": title or "Untitled",
        "createdAt": _iso(created_at),
        "updatedAt": _iso(updated_at),
        "pinned": bool(pinned),
        "provider": provider,
        "messages": [_pg_turn_from_row(r) for r in turn_rows],
    }


def _pg_summary_from_row(row: tuple[Any, ...]) -> dict[str, Any]:
    """(id,title,provider,pinned,created_at,updated_at,msg_count,preview) → summary."""
    cid, title, provider, pinned, created_at, updated_at, msg_count, preview = row
    return {
        "id": cid,
        "title": title or "Untitled",
        "createdAt": _iso(created_at),
        "updatedAt": _iso(updated_at),
        "pinned": bool(pinned),
        "provider": provider,
        "messageCount": int(msg_count or 0),
        "preview": (str(preview).strip().replace("\n", " ")[:140] if preview else ""),
    }


_SUMMARY_COLS = (
    "c.id, c.title, c.provider, c.pinned, c.created_at, c.updated_at, "
    "(SELECT count(*) FROM assistant_turns t WHERE t.conversation_id = c.id) AS msg_count, "
    "(SELECT content FROM assistant_turns t WHERE t.conversation_id = c.id ORDER BY seq DESC LIMIT 1) AS preview"
)


class PostgresConversationStore:
    """Relational conversation store: one row per conversation + one row per turn
    (tool steps / artifacts / citations / agent trace as JSONB), so every turn and
    reasoning step is durable AND queryable for analytics / the monitoring view.

    Uses the shared `runtime.db` pooled connection; the schema is created lazily +
    idempotently. Mirrors the `ConversationStore` protocol so it is a drop-in via
    `REOS_CONVERSATION_STORE=postgres`."""

    def __init__(self) -> None:
        self._schema_ready = False

    # connection / schema -----------------------------------------------------
    def _connect(self) -> Any:
        from src.runtime.db import connection

        return connection()

    def _ensure_schema(self, conn: Any) -> None:
        if self._schema_ready:
            return
        with conn.cursor() as cur:
            cur.execute(_PG_SCHEMA)
        conn.commit()
        self._schema_ready = True

    # writes ------------------------------------------------------------------
    def create(self, *, provider: str = "claude", title: str | None = None) -> dict[str, Any]:
        cid = _new_id()
        clean_title = (title or "New conversation")[:MAX_TITLE_LEN]
        with self._connect() as conn:
            self._ensure_schema(conn)
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO assistant_conversations (id, title, provider) VALUES (%s, %s, %s) "
                    "RETURNING id, title, provider, pinned, created_at, updated_at",
                    (cid, clean_title, provider),
                )
                row = cur.fetchone()
            conn.commit()
        return _pg_conversation_from_rows(row, [])

    def append_turn(
        self, conversation_id: str, *turns: dict[str, Any], title: str | None = None
    ) -> dict[str, Any] | None:
        with self._connect() as conn:
            self._ensure_schema(conn)
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT c.title, COALESCE((SELECT MAX(seq) FROM assistant_turns t "
                    "WHERE t.conversation_id = c.id), 0) FROM assistant_conversations c WHERE c.id = %s",
                    (conversation_id,),
                )
                head = cur.fetchone()
                if head is None:
                    return None
                current_title, max_seq = head[0], int(head[1] or 0)
                for offset, turn in enumerate(turns, start=1):
                    cur.execute(
                        "INSERT INTO assistant_turns (conversation_id, seq, role, content, "
                        "tool_steps, artifacts, citations, agent_trace) "
                        "VALUES (%s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb)",
                        (
                            conversation_id, max_seq + offset,
                            str(turn.get("role") or "user"), str(turn.get("content") or ""),
                            json.dumps(turn.get("toolSteps") or []),
                            json.dumps(turn.get("artifacts") or []),
                            json.dumps(turn.get("citations") or []),
                            json.dumps(turn.get("agentTrace") or []),
                        ),
                    )
                new_title = title[:MAX_TITLE_LEN] if title else None
                if new_title is None and current_title in (None, "", "New conversation"):
                    new_title = derive_title(list(turns))
                cur.execute(
                    "UPDATE assistant_conversations SET updated_at = now(), "
                    "title = COALESCE(%s, title) WHERE id = %s",
                    (new_title, conversation_id),
                )
            conn.commit()
        return self.get(conversation_id)

    def rename(self, conversation_id: str, title: str) -> dict[str, Any] | None:
        return self._update_returning(
            "UPDATE assistant_conversations SET title = %s, updated_at = now() WHERE id = %s",
            ((title or "Untitled")[:MAX_TITLE_LEN], conversation_id), conversation_id,
        )

    def set_pinned(self, conversation_id: str, pinned: bool) -> dict[str, Any] | None:
        return self._update_returning(
            "UPDATE assistant_conversations SET pinned = %s, updated_at = now() WHERE id = %s",
            (bool(pinned), conversation_id), conversation_id,
        )

    def _update_returning(self, sql: str, params: tuple[Any, ...], conversation_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            self._ensure_schema(conn)
            with conn.cursor() as cur:
                cur.execute(sql, params)
                changed = cur.rowcount
            conn.commit()
        return self.get(conversation_id) if changed else None

    def delete(self, conversation_id: str) -> bool:
        with self._connect() as conn:
            self._ensure_schema(conn)
            with conn.cursor() as cur:
                cur.execute("DELETE FROM assistant_conversations WHERE id = %s", (conversation_id,))
                deleted = cur.rowcount
            conn.commit()
        return bool(deleted)

    # reads -------------------------------------------------------------------
    def get(self, conversation_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            self._ensure_schema(conn)
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, title, provider, pinned, created_at, updated_at "
                    "FROM assistant_conversations WHERE id = %s",
                    (conversation_id,),
                )
                conv_row = cur.fetchone()
                if conv_row is None:
                    return None
                cur.execute(
                    "SELECT role, content, tool_steps, artifacts, citations, agent_trace "
                    "FROM assistant_turns WHERE conversation_id = %s ORDER BY seq",
                    (conversation_id,),
                )
                turn_rows = cur.fetchall()
        return _pg_conversation_from_rows(conv_row, list(turn_rows or []))

    def list_summaries(self, *, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            self._ensure_schema(conn)
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {_SUMMARY_COLS} FROM assistant_conversations c "
                    "ORDER BY c.pinned DESC, c.updated_at DESC LIMIT %s",
                    (max(0, int(limit)),),
                )
                rows = cur.fetchall()
        return [_pg_summary_from_row(r) for r in (rows or [])]

    def search(self, query: str, *, limit: int = 50) -> list[dict[str, Any]]:
        needle = (query or "").strip()
        if not needle:
            return []
        like = f"%{needle}%"
        with self._connect() as conn:
            self._ensure_schema(conn)
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {_SUMMARY_COLS} FROM assistant_conversations c WHERE c.title ILIKE %s "
                    "OR EXISTS (SELECT 1 FROM assistant_turns t WHERE t.conversation_id = c.id "
                    "AND t.content ILIKE %s) ORDER BY c.pinned DESC, c.updated_at DESC LIMIT %s",
                    (like, like, max(0, int(limit))),
                )
                rows = cur.fetchall()
        return [_pg_summary_from_row(r) for r in (rows or [])]


def _postgres_enabled() -> bool:
    if os.getenv("REOS_CONVERSATION_STORE", "json").strip().lower() != "postgres":
        return False
    from src.runtime.db import is_available

    return is_available()


def _redis_enabled() -> bool:
    url = (os.getenv("REOS_REDIS_URL") or os.getenv("REDIS_URL") or "").strip()
    backend = os.getenv("REOS_CONVERSATION_STORE", "json").strip().lower()
    return bool(url) and backend == "redis"


def build_conversation_store() -> ConversationStore:
    """Backend by `REOS_CONVERSATION_STORE`: `postgres` (relational, queryable
    turns) → `redis` → JSON-on-disk (default). Each higher tier falls back to the
    next on a construction/connection failure so the chat path stays green."""
    if _postgres_enabled():
        try:
            store = PostgresConversationStore()
            store.list_summaries(limit=1)  # forces a connection + schema creation
            logger.info("Conversation store: Postgres (relational turns).")
            return store
        except Exception as exc:  # noqa: BLE001 — defensive fallback
            logger.warning("Postgres conversation store unavailable (%s); trying Redis/JSON.", exc)
    if _redis_enabled():
        try:
            url = os.getenv("REOS_REDIS_URL") or os.getenv("REDIS_URL")
            store = RedisConversationStore(redis_url=url)
            store.client.ping()
            logger.info("Conversation store: Redis (%s).", url)
            return store
        except Exception as exc:  # noqa: BLE001 — defensive fallback
            logger.warning("Redis conversation store unavailable (%s); using JSON.", exc)
    return JsonConversationStore()


_DEFAULT_STORE: ConversationStore | None = None


def get_default_conversation_store() -> ConversationStore:
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        _DEFAULT_STORE = build_conversation_store()
    return _DEFAULT_STORE


def reset_default_conversation_store() -> None:
    """Test-only: drop the cached singleton."""
    global _DEFAULT_STORE
    _DEFAULT_STORE = None


__all__ = [
    "ConversationStore",
    "JsonConversationStore",
    "RedisConversationStore",
    "PostgresConversationStore",
    "build_conversation_store",
    "get_default_conversation_store",
    "reset_default_conversation_store",
    "derive_title",
]
