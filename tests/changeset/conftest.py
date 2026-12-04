"""Shared fixtures for the change-set engine tests — fully hermetic (no network,
no spend). Isolates the audit JSONL + snapshot dir under a temp path and builds a
JSON KGStore + a candidate registry the engine can be pointed at directly."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.agentic_layer.schemas.knowledge_graph import KGEntity, derive_entity_id
from src.agentic_layer.services.kg_store import KGStore


@pytest.fixture
def isolated_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the audit log + snapshot store at a throwaway directory."""
    monkeypatch.setenv("REOS_AGENT_AUDIT_PATH", str(tmp_path / "agent_audit.jsonl"))
    monkeypatch.setenv("REOS_AGENT_SNAPSHOT_DIR", str(tmp_path / "snaps"))
    # Both switches ON only where a test explicitly wants the API gate; the engine
    # itself is pure. Ensure no ambient DSN routes snapshots to Postgres.
    for var in ("REOS_POSTGRES_DSN", "REOS_PGVECTOR_DSN", "DATABASE_URL"):
        monkeypatch.delenv(var, raising=False)
    return tmp_path


@pytest.fixture
def kg_store(tmp_path: Path) -> KGStore:
    store = KGStore(store_path=tmp_path / "kg.json")
    entity_id = derive_entity_id(country_iso2="MY", canonical_name="Acme Estate")
    store.upsert_entity(
        KGEntity(
            entity_id=entity_id,
            canonical_name="Acme Estate",
            entity_type="company",
            country_iso2="MY",
            asset_class="industrial_land",
            area_sqm=10_000.0,
            price_per_sqm=400.0,
        ),
        run_ref="seed",
    )
    return store


@pytest.fixture
def seeded_entity_id() -> str:
    return derive_entity_id(country_iso2="MY", canonical_name="Acme Estate")


@pytest.fixture
def registry_path(tmp_path: Path) -> Path:
    path = tmp_path / "maps_candidate_registry.json"
    doc: dict[str, Any] = {
        "candidates": [
            {
                "candidate_id": "cand-1",
                "company_name": "Parcel One",
                "country_iso2": "MY",
                "category": "industrial_land",
                "area_sqm": 5_000.0,
                "price_per_sqm": 300.0,
                "approval_state": "approved",
                "promote_to_optimizer": True,
            }
        ]
    }
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return path
