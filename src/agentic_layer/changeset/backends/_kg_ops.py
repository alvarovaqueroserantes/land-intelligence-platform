"""Shared KG entity/edge construction for the three KG mutation backends.

Turns a neutral :class:`ChangeOp` into a validated ``KGEntity`` / ``KGEdge`` with
create-vs-update semantics that never silently drop a field (the after-image is
the full merged row, not ``KGStore``'s narrower merge subset).
"""
from __future__ import annotations

from typing import Any

from src.agentic_layer.changeset.backends.base import OpApplyError
from src.agentic_layer.changeset.ops import ChangeOp
from src.agentic_layer.schemas.knowledge_graph import (
    KGEdge,
    KGEntity,
    derive_edge_id,
    derive_entity_id,
)

# Fields a change-op may set on an entity. Superset of the JSON/Neo4j column set;
# each backend persists what its store supports (Postgres carries the core
# columns, mirroring the platform's own behaviour).
_ENTITY_FIELD_NAMES: frozenset[str] = frozenset(KGEntity.model_fields.keys())


def resolve_entity_id(op: ChangeOp) -> str:
    """The entity_id an op targets (explicit id, args id, or derived id)."""
    if op.target_id:
        return op.target_id
    args = op.args or {}
    explicit = str(args.get("entity_id") or "").strip()
    if explicit:
        return explicit
    return derive_entity_id(
        country_iso2=args.get("country_iso2"),
        canonical_name=str(args.get("canonical_name") or ""),
    )


def build_created_entity(args: dict[str, Any], *, run_ref: str | None) -> KGEntity:
    data = {k: v for k, v in (args or {}).items() if k in _ENTITY_FIELD_NAMES}
    data.setdefault("entity_type", "company")
    if not data.get("entity_id"):
        data["entity_id"] = derive_entity_id(
            country_iso2=data.get("country_iso2"),
            canonical_name=str(data.get("canonical_name") or ""),
        )
    now = run_ref or "changeset"
    data.setdefault("first_seen_run_ref", now)
    data["last_seen_run_ref"] = now
    try:
        return KGEntity(**data)
    except Exception as exc:  # noqa: BLE001 — surfaced as a typed op failure
        raise OpApplyError(-1, f"invalid kg_entity payload: {exc}") from exc


def build_updated_entity(existing: KGEntity, args: dict[str, Any], *, run_ref: str | None) -> KGEntity:
    patch = {k: v for k, v in (args or {}).items() if k in _ENTITY_FIELD_NAMES}
    # target_id + identity fields stay pinned to the existing row.
    patch.pop("entity_id", None)
    patch.pop("first_seen_run_ref", None)
    merged = {**existing.to_serializable(), **patch}
    merged["last_seen_run_ref"] = run_ref or "changeset"
    try:
        return KGEntity.model_validate(merged)
    except Exception as exc:  # noqa: BLE001
        raise OpApplyError(-1, f"invalid kg_entity update: {exc}") from exc


def build_created_edge(args: dict[str, Any], *, run_ref: str | None) -> KGEdge:
    data = dict(args or {})
    subject_id = str(data.get("subject_id") or "").strip()
    predicate = str(data.get("predicate") or "").strip()
    object_id = str(data.get("object_id") or "").strip()
    if not (subject_id and predicate and object_id):
        raise OpApplyError(-1, "kg_edge requires subject_id, predicate, object_id")
    edge_id = str(data.get("edge_id") or "").strip() or derive_edge_id(
        subject_id=subject_id, predicate=predicate, object_id=object_id
    )
    try:
        return KGEdge(
            edge_id=edge_id,
            subject_id=subject_id,
            predicate=predicate,
            object_id=object_id,
            confidence=float(data.get("confidence") or 0.6),
            evidence_run_refs=list(data.get("evidence_run_refs") or ([run_ref] if run_ref else [])),
        )
    except Exception as exc:  # noqa: BLE001
        raise OpApplyError(-1, f"invalid kg_edge payload: {exc}") from exc


__all__ = [
    "resolve_entity_id",
    "build_created_entity",
    "build_updated_entity",
    "build_created_edge",
]
