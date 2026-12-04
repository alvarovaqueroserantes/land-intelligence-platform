"""An apply that can't stage every op commits NOTHING — zero applied, the store
is byte-identical, and no audit row / snapshot undo point leaks."""
from __future__ import annotations

import hashlib
from pathlib import Path

from src.agentic_layer.changeset import ChangeOp, ChangeSet, ChangeSetEngine
from src.agentic_layer.services.kg_store import KGStore


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_apply_with_failing_op_commits_nothing(
    isolated_runtime: Path, kg_store: KGStore, seeded_entity_id: str
) -> None:
    store_path = kg_store._store_path  # noqa: SLF001
    before = _sha(store_path)
    audit_path = isolated_runtime / "agent_audit.jsonl"
    snap_dir = isolated_runtime / "snaps"

    engine = ChangeSetEngine(kg_store=kg_store)
    cs = ChangeSet(
        ops=(
            ChangeOp(verb="create", entity="kg_entity",
                     args={"canonical_name": "Fresh Co", "country_iso2": "MY", "entity_type": "company"},
                     summary="op-0 create"),
            ChangeOp(verb="update", entity="kg_entity", target_id=seeded_entity_id,
                     args={"price_per_sqm": 700.0}, summary="op-1 update"),
            ChangeOp(verb="update", entity="kg_entity", target_id="does-not-exist",
                     args={"canonical_name": "X"}, summary="op-2 FAILS"),
        ),
        run_ref="r",
    )
    result = engine.apply(cs, user="tester", conversation_id="conv-1")

    assert result.ok is False
    assert result.applied_count == 0
    assert result.snapshot_id is None
    assert result.audit_id is None
    # Store byte-identical → nothing committed (op-0 create rolled back too).
    assert _sha(store_path) == before
    assert kg_store.get_entity(seeded_entity_id).price_per_sqm == 400.0
    # No audit row, no snapshot leak.
    assert not audit_path.exists() or audit_path.read_text(encoding="utf-8").strip() == ""
    assert not snap_dir.exists() or list(snap_dir.glob("*.json")) == []


def test_successful_apply_writes_one_audit_and_one_snapshot(
    isolated_runtime: Path, kg_store: KGStore, seeded_entity_id: str
) -> None:
    audit_path = isolated_runtime / "agent_audit.jsonl"
    snap_dir = isolated_runtime / "snaps"

    engine = ChangeSetEngine(kg_store=kg_store)
    cs = ChangeSet(
        ops=(
            ChangeOp(verb="update", entity="kg_entity", target_id=seeded_entity_id,
                     args={"price_per_sqm": 650.0}, summary="bump"),
        ),
        run_ref="r",
    )
    result = engine.apply(cs, user="tester", conversation_id="conv-1")

    assert result.ok is True
    assert result.applied_count == 1
    assert result.snapshot_id and result.audit_id
    # Committed to disk.
    assert KGStore(store_path=kg_store._store_path).get_entity(seeded_entity_id).price_per_sqm == 650.0  # noqa: SLF001
    # Exactly one audit line + one snapshot file.
    lines = [ln for ln in audit_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    assert len(list(snap_dir.glob("*.json"))) == 1
