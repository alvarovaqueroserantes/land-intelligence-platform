"""Neo4j KG mutation backend (native transaction, ``native_tx=True``).

Every op — and the audit record — runs inside ONE explicit transaction opened in
``capture``. ``commit`` / ``rollback`` are the transaction's own, so a row exists
⇔ the tx committed. Opt-in only: reached solely when ``resolve_kg_backend()``
returns ``neo4j`` (credentials present). Never exercised on the offline default.
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from src.agentic_layer.changeset.backends._kg_ops import (
    build_created_edge,
    build_created_entity,
    build_updated_entity,
    resolve_entity_id,
)
from src.agentic_layer.changeset.backends.base import BackendError, OpApplyError, build_diff_rows
from src.agentic_layer.changeset.ops import ChangeOp, DiffRow

_MERGE_ENTITY = """
MERGE (e:Entity {entity_id: $entity_id})
ON CREATE SET e.first_seen_run_ref = coalesce($first_seen_run_ref, $run_ref)
SET e.last_seen_run_ref = $run_ref,
    e.canonical_name = $canonical_name,
    e.entity_type = $entity_type,
    e.country_iso2 = $country_iso2,
    e.asset_class = $asset_class,
    e.latitude = $latitude,
    e.longitude = $longitude,
    e.address_line = $address_line,
    e.locality = $locality,
    e.region = $region,
    e.land_relevance_score = $land_relevance_score,
    e.investment_score = $investment_score,
    e.gdv = $gdv,
    e.area_sqm = $area_sqm,
    e.price_per_sqm = $price_per_sqm
RETURN e {.*} AS e
"""

_READ_ENTITY = "MATCH (e:Entity {entity_id: $entity_id}) RETURN e {.*} AS e"
_DELETE_ENTITY = "MATCH (e:Entity {entity_id: $entity_id}) DETACH DELETE e"
_READ_EDGE = (
    "MATCH (s:Entity)-[r:REL {edge_id: $edge_id}]->(o:Entity) "
    "RETURN r {.*, subject_id: s.entity_id, object_id: o.entity_id} AS r"
)
_AUDIT_CREATE = "CREATE (a:AgentAction $props) RETURN a.audit_id AS audit_id"


class KGNeo4jMutationBackend:
    kind = "kg_neo4j"
    native_tx = True

    def __init__(self, store: Any) -> None:
        self._store = store
        self._session: Any = None
        self._tx: Any = None
        self._targets: dict[int, tuple[str, str]] = {}
        self._before: dict[int, dict[str, Any] | None] = {}

    def _ensure_tx(self) -> Any:
        if self._tx is not None:
            return self._tx
        if not getattr(self._store, "is_ready", lambda: False)():
            raise BackendError("Neo4jKGStore is not ready; cannot open a transaction.")
        driver = self._store._driver  # noqa: SLF001
        self._session = driver.session(database=getattr(self._store, "_database", "neo4j"))
        self._tx = self._session.begin_transaction()
        return self._tx

    def _entity_to_dict(self, node: dict[str, Any] | None) -> dict[str, Any] | None:
        entity = self._store._node_to_entity(node)  # noqa: SLF001
        return entity.to_serializable() if entity is not None else None

    def _target_of(self, op: ChangeOp) -> tuple[str, str]:
        if op.entity == "kg_edge":
            args = op.args or {}
            from src.agentic_layer.schemas.knowledge_graph import derive_edge_id

            edge_id = op.target_id or str(args.get("edge_id") or "").strip() or derive_edge_id(
                subject_id=str(args.get("subject_id") or ""),
                predicate=str(args.get("predicate") or ""),
                object_id=str(args.get("object_id") or ""),
            )
            return ("edge", edge_id)
        return ("entity", resolve_entity_id(op))

    def capture(self, ops: list[ChangeOp]) -> dict[str, Any]:
        tx = self._ensure_tx()
        self._targets = {i: self._target_of(op) for i, op in enumerate(ops)}
        self._before = {}
        for i, (kind, tid) in self._targets.items():
            if kind == "entity":
                rows = tx.run(_READ_ENTITY, entity_id=tid).data()
                self._before[i] = self._entity_to_dict(rows[0]["e"]) if rows else None
            else:
                rows = tx.run(_READ_EDGE, edge_id=tid).data()
                self._before[i] = rows[0]["r"] if rows else None
        return {"kind": self.kind, "before": self._before}

    def stage_and_apply(self, ops: list[ChangeOp], *, run_ref: str | None) -> int:
        tx = self._ensure_tx()
        applied = 0
        for i, op in enumerate(ops):
            try:
                self._apply_one(tx, op, run_ref=run_ref)
            except OpApplyError as exc:
                raise OpApplyError(i, exc.message) from exc
            except Exception as exc:  # noqa: BLE001
                raise OpApplyError(i, str(exc)) from exc
            applied += 1
        return applied

    def _apply_one(self, tx: Any, op: ChangeOp, *, run_ref: str | None) -> None:
        if op.entity == "kg_entity":
            if op.verb == "delete":
                tx.run(_DELETE_ENTITY, entity_id=(op.target_id or resolve_entity_id(op)))
            elif op.verb == "create":
                ent = build_created_entity(op.args, run_ref=run_ref)
                tx.run(_MERGE_ENTITY, **self._merge_params(ent, run_ref))
            else:
                entity_id = op.target_id or resolve_entity_id(op)
                rows = tx.run(_READ_ENTITY, entity_id=entity_id).data()
                if not rows:
                    raise OpApplyError(-1, f"kg_entity {entity_id!r} not found for update")
                existing = self._store._node_to_entity(rows[0]["e"])  # noqa: SLF001
                merged = build_updated_entity(existing, op.args, run_ref=run_ref)
                tx.run(_MERGE_ENTITY, **self._merge_params(merged, run_ref))
        elif op.entity == "kg_edge":
            edge = build_created_edge(op.args, run_ref=run_ref)
            if op.verb == "delete":
                tx.run(
                    "MATCH ()-[r:REL {edge_id: $edge_id}]-() DELETE r",
                    edge_id=(op.target_id or edge.edge_id),
                )
            else:
                tx.run(
                    "MATCH (s:Entity {entity_id: $subject_id}) "
                    "MATCH (o:Entity {entity_id: $object_id}) "
                    "MERGE (s)-[r:REL {edge_id: $edge_id}]->(o) "
                    "SET r.predicate=$predicate, r.confidence=$confidence, "
                    "r.evidence_run_refs=$evidence_run_refs",
                    edge_id=edge.edge_id,
                    subject_id=edge.subject_id,
                    object_id=edge.object_id,
                    predicate=edge.predicate,
                    confidence=edge.confidence,
                    evidence_run_refs=list(edge.evidence_run_refs or []),
                )
        else:  # pragma: no cover
            raise OpApplyError(-1, f"kg_neo4j backend cannot apply entity {op.entity!r}")

    @staticmethod
    def _merge_params(entity: Any, run_ref: str | None) -> dict[str, Any]:
        return {
            "entity_id": entity.entity_id,
            "first_seen_run_ref": entity.first_seen_run_ref,
            "run_ref": run_ref or "changeset",
            "canonical_name": entity.canonical_name,
            "entity_type": entity.entity_type,
            "country_iso2": entity.country_iso2,
            "asset_class": entity.asset_class,
            "latitude": entity.latitude,
            "longitude": entity.longitude,
            "address_line": entity.address_line,
            "locality": entity.locality,
            "region": entity.region,
            "land_relevance_score": entity.land_relevance_score,
            "investment_score": entity.investment_score,
            "gdv": entity.gdv,
            "area_sqm": entity.area_sqm,
            "price_per_sqm": entity.price_per_sqm,
        }

    def diff(self, ops: list[ChangeOp]) -> list[DiffRow]:
        tx = self._ensure_tx()
        after: dict[int, dict[str, Any] | None] = {}
        for i, (kind, tid) in self._targets.items():
            if kind == "entity":
                rows = tx.run(_READ_ENTITY, entity_id=tid).data()
                after[i] = self._entity_to_dict(rows[0]["e"]) if rows else None
            else:
                rows = tx.run(_READ_EDGE, edge_id=tid).data()
                after[i] = rows[0]["r"] if rows else None
        return build_diff_rows(ops, self._before, after)

    def stage_audit(self, record: dict[str, Any]) -> None:
        tx = self._ensure_tx()
        props = {
            "audit_id": str(record.get("auditId") or record.get("audit_id") or ""),
            "phase": str(record.get("phase") or "applied"),
            "backend": self.kind,
            "op_count": int(record.get("opCount") or 0),
            "snapshot_id": str(record.get("snapshotId") or ""),
            "user": str(record.get("user") or ""),
            "conversation_id": str(record.get("conversationId") or ""),
            "created_at": datetime.now(UTC).isoformat(),
        }
        tx.run(_AUDIT_CREATE, props=props)

    def commit(self) -> None:
        if self._tx is not None:
            self._tx.commit()
        self._close()

    def rollback(self, snapshot: dict[str, Any]) -> None:
        if self._tx is not None:
            try:
                self._tx.rollback()
            except Exception:  # noqa: BLE001 — tx may already be closed
                pass
        self._close()

    def _close(self) -> None:
        if self._session is not None:
            try:
                self._session.close()
            except Exception:  # noqa: BLE001
                pass
        self._tx = None
        self._session = None


__all__ = ["KGNeo4jMutationBackend"]
