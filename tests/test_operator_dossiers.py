"""Tests for the H3.C operator-dossier builder."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.agentic_layer.services.entity_capacity_kg import (
    get_entity_capacity_kg,
    reset_entity_capacity_kg_singleton,
)


@pytest.fixture(autouse=True)
def _isolated_kg(tmp_path, monkeypatch):
    monkeypatch.setenv("REOS_ENTITY_CAPACITY_KG_PATH", str(tmp_path / "kg.sqlite3"))
    reset_entity_capacity_kg_singleton()
    yield
    reset_entity_capacity_kg_singleton()


def _seed(records):
    kg = get_entity_capacity_kg()
    for r in records:
        kg.upsert(
            canonical_name=r["canonical"],
            h3_r10_cell=r["cell"],
            category=r.get("category", "industrial_land"),
            estimated_gdv=r["t"],
            confidence=r.get("confidence", 0.7),
            valuation_tier=r.get("source", "public_registry_lookup"),
            citation=r.get("citation", "seed"),
            sources=r.get("sources", []),
            run_ref=r.get("run_ref", "test"),
        )


def test_dossier_groups_by_operator_brand(tmp_path: Path):
    _seed([
        {"canonical": "peerj example_site", "cell": "a", "t": 13500},
        {"canonical": "peerj example_town", "cell": "b", "t": 10000},
        {"canonical": "peerj example_town", "cell": "c", "t": 10200},
        {"canonical": "peerl citys", "cell": "d", "t": 13500},
        {"canonical": "peerl sungai buloh", "cell": "e", "t": 17000},
        {"canonical": "peeri example_town", "cell": "f", "t": 10000},  # 1 record only
    ])
    from scripts.build_operator_dossiers import build
    out = tmp_path / "dossiers"
    written = build(category="industrial_land", min_records=2, out_dir=out)
    assert "peerj" in written
    assert "peerl" in written
    # PEERI only has 1 record → below min_records → not written.
    assert "peeri" not in written
    # Peer B dossier contains all 3 Peer B plants.
    peerj = (out / "peerj.md").read_text()
    assert "peerj example_site" in peerj
    assert "peerj example_town" in peerj
    assert "peerj example_town" in peerj


def test_dossier_index_lists_communities(tmp_path: Path):
    _seed([
        {"canonical": "peerj a", "cell": "a", "t": 1000},
        {"canonical": "peerj b", "cell": "b", "t": 2000},
    ])
    from scripts.build_operator_dossiers import build
    out = tmp_path / "d"
    build(category="industrial_land", min_records=2, out_dir=out)
    idx = (out / "index.md").read_text()
    assert "Operator Dossier Index" in idx
    assert "peerj" in idx.lower()


def test_min_records_filter(tmp_path: Path):
    _seed([
        {"canonical": "peerj a", "cell": "a", "t": 1000},
        {"canonical": "peerl b", "cell": "b", "t": 2000},
        {"canonical": "peeri c", "cell": "c", "t": 3000},
    ])
    from scripts.build_operator_dossiers import build
    out = tmp_path / "d"
    # min_records=2 → no cluster qualifies because each is singleton
    written = build(category="industrial_land", min_records=2, out_dir=out)
    assert written == {}


def test_no_records_no_output(tmp_path: Path):
    from scripts.build_operator_dossiers import build
    out = tmp_path / "d"
    written = build(category="industrial_land", min_records=2, out_dir=out)
    assert written == {}
    assert not out.exists()


def test_category_filter(tmp_path: Path):
    _seed([
        {"canonical": "peerj a", "cell": "a", "t": 1000, "category": "industrial_land"},
        {"canonical": "peerj b", "cell": "b", "t": 2000, "category": "residential_land"},
    ])
    from scripts.build_operator_dossiers import build
    out = tmp_path / "d"
    # Filter to industrial_land → only 1 Peer B record qualifies → below min_records.
    written = build(category="industrial_land", min_records=2, out_dir=out)
    assert written == {}
