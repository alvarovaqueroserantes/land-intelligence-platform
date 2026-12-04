"""Caller-owned-commit write-service over the JSON :class:`KGStore`.

The platform's ``KGStore.upsert_entity`` flushes on every call. For a batched,
atomic change-set we need to mutate N rows in memory and flush **once**. This
service does exactly that: every write goes through ``flush=False`` (or a direct
in-memory delete under the store lock), and the *caller* (the change-set engine)
owns the single ``flush()`` at commit time. Rollback restores a deep-copied
snapshot of just the touched rows.

Only this service and the JSON mutation backend reach into ``KGStore`` internals
(``_entities`` / ``_edges`` / ``_lock`` / ``_flush`` / ``_invalidate_indexes``);
everything else uses the public interface.
"""
from __future__ import annotations

from typing import Any

from src.agentic_layer.schemas.knowledge_graph import KGEdge, KGEntity
from src.agentic_layer.services.kg_store import KGStore

# Sentinel meaning "this row did not exist at capture time" (restore ⇒ delete).
ABSENT = "__absent__"


class KgEntityWriteService:
    """Batched, non-flushing writes over a JSON ``KGStore``."""

    def __init__(self, store: KGStore) -> None:
        self._store = store

    # ── reads ─────────────────────────────────────────────────────────────
    def get_entity(self, entity_id: str) -> KGEntity | None:
        with self._store._lock:  # noqa: SLF001 — intentional internal access
            return self._store._entities.get(entity_id)  # noqa: SLF001

    def get_edge(self, edge_id: str) -> KGEdge | None:
        with self._store._lock:  # noqa: SLF001
            return self._store._edges.get(edge_id)  # noqa: SLF001

    # ── writes (no flush) ─────────────────────────────────────────────────
    def upsert_entity(self, entity: KGEntity, *, run_ref: str | None) -> KGEntity:
        return self._store.upsert_entity(entity, run_ref=run_ref or "changeset", flush=False)

    def put_entity(self, entity: KGEntity) -> KGEntity:
        """Set the row *exactly* to ``entity`` (no merge / coalesce). The
        change-set engine builds the fully-merged after-image itself so an update
        never silently reverts a field outside ``KGStore``'s merge subset."""
        with self._store._lock:  # noqa: SLF001
            self._store._entities[entity.entity_id] = entity  # noqa: SLF001
            self._store._invalidate_indexes()  # noqa: SLF001
            return entity

    def delete_entity(self, entity_id: str) -> KGEntity | None:
        with self._store._lock:  # noqa: SLF001
            removed = self._store._entities.pop(entity_id, None)  # noqa: SLF001
            if removed is not None:
                self._store._invalidate_indexes()  # noqa: SLF001
            return removed

    def upsert_edge(self, edge: KGEdge, *, run_ref: str | None) -> KGEdge:
        # KGStore.upsert_edge always flushes; do the merge-free in-memory write
        # ourselves so the caller owns the single flush.
        with self._store._lock:  # noqa: SLF001
            self._store._edges[edge.edge_id] = edge  # noqa: SLF001
            self._store._invalidate_indexes()  # noqa: SLF001
            return edge

    def delete_edge(self, edge_id: str) -> KGEdge | None:
        with self._store._lock:  # noqa: SLF001
            removed = self._store._edges.pop(edge_id, None)  # noqa: SLF001
            if removed is not None:
                self._store._invalidate_indexes()  # noqa: SLF001
            return removed

    # ── snapshot / restore (rollback + undo point) ────────────────────────
    def snapshot_entities(self, ids: list[str]) -> dict[str, Any]:
        """Serialized before-image per id (``ABSENT`` when the row is missing)."""
        out: dict[str, Any] = {}
        with self._store._lock:  # noqa: SLF001
            for entity_id in ids:
                existing = self._store._entities.get(entity_id)  # noqa: SLF001
                out[entity_id] = existing.to_serializable() if existing is not None else ABSENT
        return out

    def snapshot_edges(self, ids: list[str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        with self._store._lock:  # noqa: SLF001
            for edge_id in ids:
                existing = self._store._edges.get(edge_id)  # noqa: SLF001
                out[edge_id] = existing.to_serializable() if existing is not None else ABSENT
        return out

    def restore_entities(self, snapshot: dict[str, Any]) -> None:
        with self._store._lock:  # noqa: SLF001
            for entity_id, payload in snapshot.items():
                if payload == ABSENT:
                    self._store._entities.pop(entity_id, None)  # noqa: SLF001
                else:
                    self._store._entities[entity_id] = KGEntity.model_validate(payload)  # noqa: SLF001
            self._store._invalidate_indexes()  # noqa: SLF001

    def restore_edges(self, snapshot: dict[str, Any]) -> None:
        with self._store._lock:  # noqa: SLF001
            for edge_id, payload in snapshot.items():
                if payload == ABSENT:
                    self._store._edges.pop(edge_id, None)  # noqa: SLF001
                else:
                    self._store._edges[edge_id] = KGEdge.model_validate(payload)  # noqa: SLF001
            self._store._invalidate_indexes()  # noqa: SLF001

    def flush(self) -> None:
        with self._store._lock:  # noqa: SLF001
            self._store._flush()  # noqa: SLF001


__all__ = ["KgEntityWriteService", "ABSENT"]
