"""Snapshot undo restores the pre-apply state — and restore is operator-only
(never registered as an agent tool)."""
from __future__ import annotations

from pathlib import Path

from src.agentic_layer.changeset import ChangeOp, ChangeSet, ChangeSetEngine
from src.agentic_layer.changeset.tools import WRITE_TOOLS
from src.agentic_layer.services.kg_store import KGStore


def test_undo_restores_pre_apply_state(
    isolated_runtime: Path, kg_store: KGStore, seeded_entity_id: str
) -> None:
    engine = ChangeSetEngine(kg_store=kg_store)
    cs = ChangeSet(
        ops=(
            ChangeOp(verb="update", entity="kg_entity", target_id=seeded_entity_id,
                     args={"price_per_sqm": 999.0}, summary="bump"),
        ),
        run_ref="r",
    )
    applied = engine.apply(cs, user="op", conversation_id="c")
    assert applied.ok and applied.snapshot_id
    assert kg_store.get_entity(seeded_entity_id).price_per_sqm == 999.0
    assert KGStore(store_path=kg_store._store_path).get_entity(seeded_entity_id).price_per_sqm == 999.0  # noqa: SLF001

    undo_result = engine.undo(applied.snapshot_id, user="op")
    assert undo_result["ok"] is True
    # Pre-apply value restored in memory AND on disk.
    assert kg_store.get_entity(seeded_entity_id).price_per_sqm == 400.0
    assert KGStore(store_path=kg_store._store_path).get_entity(seeded_entity_id).price_per_sqm == 400.0  # noqa: SLF001


def test_undo_of_a_create_deletes_the_new_row(
    isolated_runtime: Path, kg_store: KGStore
) -> None:
    from src.agentic_layer.schemas.knowledge_graph import derive_entity_id

    new_id = derive_entity_id(country_iso2="MY", canonical_name="Brand New Estate")
    engine = ChangeSetEngine(kg_store=kg_store)
    cs = ChangeSet(
        ops=(
            ChangeOp(verb="create", entity="kg_entity",
                     args={"canonical_name": "Brand New Estate", "country_iso2": "MY", "entity_type": "company"},
                     summary="create"),
        ),
        run_ref="r",
    )
    applied = engine.apply(cs, user="op", conversation_id="c")
    assert applied.ok
    assert kg_store.get_entity(new_id) is not None

    engine.undo(applied.snapshot_id, user="op")
    # The row that did not exist before is gone again.
    assert kg_store.get_entity(new_id) is None
    assert KGStore(store_path=kg_store._store_path).get_entity(new_id) is None  # noqa: SLF001


def test_restore_is_not_an_agent_tool() -> None:
    """The write-tool registry stages changes only — undo/restore/rollback are
    operator-only surfaces and must never be callable by an LLM."""
    names = set(WRITE_TOOLS.keys())
    assert names == {"kg_upsert_entity", "kg_delete_entity", "candidate_update", "candidate_reject"}
    for forbidden in ("restore", "undo", "rollback", "snapshot_restore", "revert"):
        assert forbidden not in names
