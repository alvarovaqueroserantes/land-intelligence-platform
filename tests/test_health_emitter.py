"""Phase 6 (G-14) — HealthEmitter unit tests.

Locks the documented `landintel_health` block schema and the aggregation
arithmetic across providers, sweep tiers, and qualification stats.
"""
from __future__ import annotations

from typing import Any

import pytest

from src.agentic_layer.services.health_emitter import (
    LANDINTEL_HEALTH_SCHEMA_VERSION,
    HealthEmitter,
)


def _provider_records(*, with_failure: bool = False) -> list[dict[str, Any]]:
    base = [
        {"provider": "google_places", "configured": False, "status": "degraded", "message": "no key"},
        {"provider": "brightdata_dataset", "configured": True, "status": "ready", "message": "ok"},
        {"provider": "brightdata_google_maps", "configured": True, "status": "ready", "message": "ok"},
        {"provider": "overpass_osm", "configured": True, "status": "ready", "message": "ok"},
    ]
    if with_failure:
        base.append({"provider": "brave_search", "configured": False, "status": "degraded", "message": "no key"})
    return base


def _sweep_tiers() -> list[dict[str, Any]]:
    return [
        {"tier_index": 0, "tier_radius_km": 25.0, "raw_count": 12, "qualified_count": 8, "stop_reason": "none"},
        {"tier_index": 1, "tier_radius_km": 50.0, "raw_count": 30, "qualified_count": 18, "stop_reason": "saturation"},
    ]


def _rag_status_ok() -> dict[str, Any]:
    return {
        "sources": ["doc1.pdf", "doc2.pdf"],
        "doc_count": 2,
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "index_hash": "sha256:test-hash",
        "ingested_at": "2026-05-09T10:00:00Z",
        "ingest_status": "ok",
        "degradation": None,
        "mode": "auto",
    }


# ---------------------------------------------------------------------------
# Schema shape
# ---------------------------------------------------------------------------


def test_health_block_top_level_keys() -> None:
    emitter = HealthEmitter()
    block = emitter.build()
    expected = {
        "schema_version",
        "per_provider",
        "per_target",
        "plan",
        "inventory_fallback_used",
        "qualification",
    }
    assert expected.issubset(block.keys())


def test_health_block_schema_version_is_constant() -> None:
    block = HealthEmitter().build()
    assert block["schema_version"] == LANDINTEL_HEALTH_SCHEMA_VERSION


def test_per_target_is_a_list_of_dicts() -> None:
    block = HealthEmitter().build(target_id="ANCHOR-1")
    assert isinstance(block["per_target"], list)
    assert len(block["per_target"]) == 1
    record = block["per_target"][0]
    expected_fields = {
        "target_id",
        "raw_count",
        "qualified_count",
        "dedup_count",
        "staged_count",
        "stop_reason",
        "tiers_used",
    }
    assert expected_fields.issubset(record.keys())
    assert record["target_id"] == "ANCHOR-1"


# ---------------------------------------------------------------------------
# per_provider aggregation
# ---------------------------------------------------------------------------


def test_per_provider_counts_ready_as_success() -> None:
    block = HealthEmitter().build(
        provider_health_records=_provider_records(),
    )
    per_provider = block["per_provider"]
    assert "google_places" in per_provider
    assert "brightdata_dataset" in per_provider
    # Ready status → 1 request, 1 success, 0 failures.
    assert per_provider["brightdata_dataset"]["successes"] == 1
    assert per_provider["brightdata_dataset"]["failures"] == 0
    # Degraded → 1 failure.
    assert per_provider["google_places"]["failures"] == 1
    assert per_provider["google_places"]["successes"] == 0


def test_per_provider_carries_documented_fields() -> None:
    block = HealthEmitter().build(provider_health_records=_provider_records())
    expected_fields = {
        "requests",
        "successes",
        "failures",
        "p50_latency_ms",
        "p95_latency_ms",
        "cost_units",
    }
    for record in block["per_provider"].values():
        assert expected_fields.issubset(record.keys())


def test_per_provider_handles_no_records() -> None:
    block = HealthEmitter().build(provider_health_records=[])
    assert block["per_provider"] == {}


# ---------------------------------------------------------------------------
# per_target aggregation from sweep_tiers
# ---------------------------------------------------------------------------


def test_per_target_aggregates_sweep_tiers() -> None:
    block = HealthEmitter().build(
        target_id="ANCHOR-A",
        sweep_tiers=_sweep_tiers(),
        sweep_final_stop_reason="saturation",
        sweep_schedule_km=[25.0, 50.0],
        candidate_count_total=26,
        candidate_count_after_dedup=20,
    )
    record = block["per_target"][0]
    assert record["raw_count"] == 12 + 30
    assert record["qualified_count"] == 8 + 18
    assert record["staged_count"] == 20
    assert record["dedup_count"] == 26 - 20
    assert record["stop_reason"] == "saturation"
    assert record["tiers_used"] == [25.0, 50.0]


def test_per_target_with_no_sweep_tiers() -> None:
    block = HealthEmitter().build(target_id="EMPTY")
    record = block["per_target"][0]
    assert record["raw_count"] == 0
    assert record["qualified_count"] == 0


# ---------------------------------------------------------------------------
# plan block (RAG mirror)
# ---------------------------------------------------------------------------


def test_plan_block_mirrors_rag_status_when_ok() -> None:
    block = HealthEmitter().build(rag_status=_rag_status_ok())
    plan = block["plan"]
    assert plan["mode"] == "auto"
    assert plan["rag_doc_count"] == 2
    assert plan["plan_hash"] == "sha256:test-hash"
    assert plan["rag_ingest_status"] == "ok"
    assert plan["rag_degradation"] is None


def test_plan_block_falls_back_to_unknown_when_rag_status_empty() -> None:
    block = HealthEmitter().build(rag_status={})
    plan = block["plan"]
    assert plan["mode"] == "unknown"
    assert plan["rag_doc_count"] == 0
    assert plan["plan_hash"] is None


def test_plan_block_carries_degradation_reason_when_rag_off() -> None:
    block = HealthEmitter().build(
        rag_status={
            "ingest_status": "degraded",
            "degradation": "RAG disabled by operator",
            "mode": "0",
            "doc_count": 0,
        }
    )
    plan = block["plan"]
    assert plan["rag_ingest_status"] == "degraded"
    assert plan["rag_degradation"] == "RAG disabled by operator"


# ---------------------------------------------------------------------------
# qualification block (Phase-6 critic stats)
# ---------------------------------------------------------------------------


def test_qualification_revision_rate_zero_when_no_attempts() -> None:
    block = HealthEmitter().build()
    qualification = block["qualification"]
    assert qualification["critique_attempts"] == 0
    assert qualification["critique_revised"] == 0
    assert qualification["critique_revision_rate"] == 0.0


def test_qualification_revision_rate_computed() -> None:
    block = HealthEmitter().build(
        critique_attempts=20,
        critique_revised=1,
        qualification_warning_count=3,
    )
    qualification = block["qualification"]
    assert qualification["critique_attempts"] == 20
    assert qualification["critique_revised"] == 1
    assert qualification["critique_revision_rate"] == pytest.approx(0.05, abs=0.001)
    assert qualification["qualification_warnings"] == 3


def test_qualification_block_carries_warning_breakdown() -> None:
    block = HealthEmitter().build(
        critique_attempts=10,
        critique_revised=2,
        qualification_warning_count=4,
        qualification_warning_breakdown={
            "gdv_off_prior": 2,
            "no_evidence_for_non_trivial_claims": 2,
        },
    )
    breakdown = block["qualification"]["qualification_warning_breakdown"]
    assert breakdown == {
        "gdv_off_prior": 2,
        "no_evidence_for_non_trivial_claims": 2,
    }


# ---------------------------------------------------------------------------
# Convenience flags
# ---------------------------------------------------------------------------


def test_inventory_fallback_used_propagates() -> None:
    on = HealthEmitter().build(inventory_fallback_used=True)["inventory_fallback_used"]
    off = HealthEmitter().build(inventory_fallback_used=False)["inventory_fallback_used"]
    assert on is True
    assert off is False


# ---------------------------------------------------------------------------
# Acceptance criterion 1: ≥ 95% pass-clean (revision rate < 5%)
# ---------------------------------------------------------------------------


def test_revision_rate_acceptance_threshold_satisfiable() -> None:
    """The block computes the rate the Phase-6 acceptance criterion gates on
    (critique_revision_rate). Verify the math is correct at the boundary."""
    block = HealthEmitter().build(critique_attempts=100, critique_revised=4)
    assert block["qualification"]["critique_revision_rate"] == 0.04
    # 4% revisions ≡ 96% pass-clean → above the 95% acceptance threshold.
