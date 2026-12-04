"""P2.1 — Temporal KG layer tests.

Verifies append-only fact recording, current value resolution,
history retrieval, and change detection.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.agentic_layer.schemas.temporal_kg import (
    TemporalChange,
    TemporalKGFact,
    TemporalKGStore,
)


class TestTemporalKGFact:
    def test_fact_serialises(self):
        fact = TemporalKGFact(
            entity_id="e1", property="price_per_sqm", value=500.0,
            run_ref="run-001", source="market_sweep",
        )
        d = fact.model_dump()
        assert d["entity_id"] == "e1"
        assert d["value"] == 500.0

    def test_previous_value_captured(self):
        fact = TemporalKGFact(
            entity_id="e1", property="price_per_sqm", value=450.0,
            previous_value=500.0,
        )
        assert fact.previous_value == 500.0


class TestTemporalKGStore:
    def test_record_and_current(self, tmp_path: Path):
        store = TemporalKGStore(store_path=tmp_path / "t.jsonl")
        store.record_fact("e1", "price_per_sqm", 500, run_ref="r1")
        store.record_fact("e1", "price_per_sqm", 450, run_ref="r2")
        assert store.current_value("e1", "price_per_sqm") == 450

    def test_history_oldest_first(self, tmp_path: Path):
        store = TemporalKGStore(store_path=tmp_path / "t.jsonl")
        store.record_fact("e1", "price", 100, run_ref="r1")
        store.record_fact("e1", "price", 200, run_ref="r2")
        store.record_fact("e1", "price", 150, run_ref="r3")
        hist = store.history("e1", "price")
        assert len(hist) == 3
        assert hist[0].value == 100
        assert hist[-1].value == 150

    def test_detect_changes_price_drop(self, tmp_path: Path):
        store = TemporalKGStore(store_path=tmp_path / "t.jsonl")
        store.record_fact("e1", "price_per_sqm", 1000, run_ref="r1")
        store.record_fact("e1", "price_per_sqm", 800, run_ref="r2")
        changes = store.detect_changes(property="price_per_sqm")
        assert len(changes) >= 1
        ch = changes[0]
        assert ch.property == "price_per_sqm"
        assert ch.from_value == 1000
        assert ch.to_value == 800
        assert ch.delta_pct is not None
        assert ch.delta_pct < 0  # price drop

    def test_detect_changes_zoning(self, tmp_path: Path):
        store = TemporalKGStore(store_path=tmp_path / "t.jsonl")
        store.record_fact("e1", "current_zoning_type", "agricultural", run_ref="r1")
        store.record_fact("e1", "current_zoning_type", "industrial", run_ref="r2")
        changes = store.detect_changes(property="current_zoning_type")
        assert len(changes) >= 1
        assert changes[0].from_value == "agricultural"
        assert changes[0].to_value == "industrial"

    def test_fact_count(self, tmp_path: Path):
        store = TemporalKGStore(store_path=tmp_path / "t.jsonl")
        store.record_fact("e1", "price", 100, run_ref="r1")
        store.record_fact("e2", "price", 200, run_ref="r1")
        assert store.fact_count == 2

    def test_persistence_across_instances(self, tmp_path: Path):
        path = tmp_path / "t.jsonl"
        store1 = TemporalKGStore(store_path=path)
        store1.record_fact("e1", "price", 100, run_ref="r1")

        store2 = TemporalKGStore(store_path=path)
        assert store2.current_value("e1", "price") == 100
        assert store2.fact_count == 1

    def test_missing_entity_returns_none(self, tmp_path: Path):
        store = TemporalKGStore(store_path=tmp_path / "t.jsonl")
        assert store.current_value("nonexistent", "price") is None
        assert store.history("nonexistent", "price") == []


class TestTemporalChange:
    def test_change_model(self):
        ch = TemporalChange(
            entity_id="e1", property="price_per_sqm",
            from_value=1000, to_value=800,
            from_observed_at="2026-01-01", to_observed_at="2026-06-01",
            delta_pct=-20.0,
        )
        assert ch.change_type == "update"
        assert ch.delta_pct == -20.0
