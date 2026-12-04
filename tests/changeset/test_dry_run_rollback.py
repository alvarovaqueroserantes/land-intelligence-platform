"""dry_run is side-effect-free: the JSON KG store is byte-identical afterwards,
and a failing op reports the correct ``failed_index``."""
from __future__ import annotations

import hashlib
from pathlib import Path

from src.agentic_layer.changeset import ChangeOp, ChangeSet, ChangeSetEngine
from src.agentic_layer.services.kg_store import KGStore


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_dry_run_leaves_store_byte_identical(
    isolated_runtime: Path, kg_store: KGStore, seeded_entity_id: str
) -> None:
    store_path = kg_store._store_path  # noqa: SLF001
    before = _sha(store_path)

    engine = ChangeSetEngine(kg_store=kg_store)
    cs = ChangeSet(
        ops=(
            ChangeOp(
                verb="update",
                entity="kg_entity",
                target_id=seeded_entity_id,
                args={"price_per_sqm": 900.0},
                summary="bump price",
            ),
        ),
        run_ref="r1",
    )
    result = engine.dry_run(cs)

    assert result.ok is True
    assert result.failed_index is None
    assert result.diff is not None and len(result.diff.rows) == 1
    row = result.diff.rows[0]
    assert "price_per_sqm" in row.changed_fields
    # On disk: untouched. In memory: untouched (rolled back).
    assert _sha(store_path) == before
    reloaded = KGStore(store_path=store_path)
    assert reloaded.get_entity(seeded_entity_id).price_per_sqm == 400.0
    assert kg_store.get_entity(seeded_entity_id).price_per_sqm == 400.0


def test_dry_run_reports_failed_index(
    isolated_runtime: Path, kg_store: KGStore, seeded_entity_id: str
) -> None:
    engine = ChangeSetEngine(kg_store=kg_store)
    cs = ChangeSet(
        ops=(
            ChangeOp(verb="update", entity="kg_entity", target_id=seeded_entity_id,
                     args={"price_per_sqm": 500.0}, summary="ok op-0"),
            ChangeOp(verb="update", entity="kg_entity", target_id="missing-entity",
                     args={"canonical_name": "Nope"}, summary="bad op-1"),
        ),
    )
    result = engine.dry_run(cs)

    assert result.ok is False
    assert result.failed_index == 1
    assert result.error is not None
    # Even a failed dry-run rolls back.
    assert kg_store.get_entity(seeded_entity_id).price_per_sqm == 400.0


def test_dry_run_rejects_empty_changeset(isolated_runtime: Path, kg_store: KGStore) -> None:
    result = ChangeSetEngine(kg_store=kg_store).dry_run(ChangeSet(ops=()))
    assert result.ok is False
    assert result.error and "empty" in result.error.lower()
