"""v1 invariant: a change-set must target a single backend. A set that mixes KG
ops with registry ops is rejected at dry-run with a clear error and no writes."""
from __future__ import annotations

from pathlib import Path

from src.agentic_layer.changeset import ChangeOp, ChangeSet, ChangeSetEngine
from src.agentic_layer.changeset.backends.base import MultiBackendError
from src.agentic_layer.changeset.backends.resolver import resolve_backend_for_changeset
from src.agentic_layer.services.kg_store import KGStore


def test_mixed_backend_changeset_is_rejected(
    isolated_runtime: Path, kg_store: KGStore, seeded_entity_id: str, registry_path: Path
) -> None:
    engine = ChangeSetEngine(kg_store=kg_store, registry_path=registry_path)
    cs = ChangeSet(
        ops=(
            ChangeOp(verb="update", entity="kg_entity", target_id=seeded_entity_id,
                     args={"canonical_name": "X"}, summary="kg op"),
            ChangeOp(verb="update", entity="candidate", target_id="cand-1",
                     args={"approval_state": "rejected"}, summary="registry op"),
        ),
    )
    result = engine.dry_run(cs)
    assert result.ok is False
    assert result.error is not None and "single backend" in result.error

    # apply is guarded by the same re-dry-run.
    applied = engine.apply(cs, user="op", conversation_id="c")
    assert applied.ok is False
    assert applied.applied_count == 0


def test_resolver_raises_on_mixed_backends(kg_store: KGStore) -> None:
    cs = ChangeSet(
        ops=(
            ChangeOp(verb="update", entity="kg_entity", target_id="e1", args={}, summary=""),
            ChangeOp(verb="update", entity="portfolio_artifact", target_id="p1", args={}, summary=""),
        ),
    )
    try:
        resolve_backend_for_changeset(cs, kg_store=kg_store)
    except MultiBackendError as exc:
        assert "single backend" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected MultiBackendError")


def test_single_backend_changeset_resolves(kg_store: KGStore) -> None:
    cs = ChangeSet(
        ops=(
            ChangeOp(verb="update", entity="kg_entity", target_id="e1", args={"canonical_name": "A"}, summary=""),
        ),
    )
    backend = resolve_backend_for_changeset(cs, kg_store=kg_store)
    assert backend.kind == "kg_json"
    assert backend.native_tx is False
