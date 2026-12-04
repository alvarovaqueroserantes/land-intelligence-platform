"""Phase 3 (G-05 / G-06 / G-07) — agent wiring locks.

Static-analysis-style tests confirming:
  • `schema_version` bumped to "2.0.2".
  • ProvenanceBundle, priority_score, dedup imports are present.
  • The combined-candidate dict carries `provenance_bundle`, `priority_score`,
    `priority_components`, `dedup_cluster_id`, `dedup_confidence`,
    `is_duplicate`, `duplicate_of`.
  • Dedup pass is invoked AFTER the assembly loop and BEFORE the safety ceiling.
  • Registry payload exposes `dedup_clusters` + Phase-3 counts.
  • Phase-1 + Phase-2 contracts preserved.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_SOURCE = (REPO_ROOT / "src" / "agentic_layer" / "land_intel_agent.py").read_text(
    encoding="utf-8"
)


def test_schema_version_at_or_above_2_0_2_floor() -> None:
    """Phase 3 introduces `schema_version >= 2.0.2`. Later phases bump higher;
    each phase's exact version is asserted by its own wiring test."""
    import re

    match = re.search(
        r'LANDINTEL_REGISTRY_SCHEMA_VERSION\s*=\s*"(\d+)\.(\d+)\.(\d+)"',
        AGENT_SOURCE,
    )
    assert match is not None
    major, minor, patch = (int(g) for g in match.groups())
    assert (major, minor, patch) >= (2, 0, 2), (
        f"schema_version regressed to {major}.{minor}.{patch}; Phase 3 floor is 2.0.2"
    )


def test_provenance_and_priority_and_dedup_imported() -> None:
    assert "from src.agentic_layer.schemas.provenance import compute_provenance_strength" in AGENT_SOURCE
    assert "from src.agentic_layer.services.priority_score import compute_priority_score, haversine_km" in AGENT_SOURCE
    assert "from src.agentic_layer.services.dedup import cluster_and_keep_winners" in AGENT_SOURCE


def test_provider_to_evidence_source_helper_present() -> None:
    """Module-level helper used by the assembly loop to translate provider
    names into Phase-3 EvidenceItem source tokens."""
    assert "def _provider_to_evidence_source(" in AGENT_SOURCE
    # Must be importable as a module-level symbol.
    from src.agentic_layer.land_intel_agent import _provider_to_evidence_source

    assert _provider_to_evidence_source("brightdata_dataset") == "brightdata_dataset"
    assert _provider_to_evidence_source("brightdata_google_maps") == "brightdata_google_maps"
    assert _provider_to_evidence_source("google_places") == "google_places"
    assert _provider_to_evidence_source("brave_search") == "brave_search"
    assert _provider_to_evidence_source("overpass_osm") == "overpass_osm"
    assert _provider_to_evidence_source("ddgs") == "ddgs"
    assert _provider_to_evidence_source("") == "client_inventory"
    assert _provider_to_evidence_source("unknown_provider") == "client_inventory"


def test_combined_candidate_carries_phase_3_fields() -> None:
    """Each staged candidate dict must carry every Phase-3 contract field."""
    for required_literal in (
        '"provenance_bundle": provenance_bundle,',
        '"priority_score": priority_score,',
        '"priority_components": priority_components,',
        '"dedup_cluster_id": None,',
        '"dedup_confidence": 0.0,',
        '"is_duplicate": False,',
        '"duplicate_of": None,',
    ):
        assert required_literal in AGENT_SOURCE, (
            f"Combined-candidate dict missing Phase-3 field literal: {required_literal!r}"
        )


def test_dedup_runs_after_assembly_and_before_safety_ceiling() -> None:
    dedup_idx = AGENT_SOURCE.index("dedup_result = cluster_and_keep_winners(combined_candidates)")
    ceiling_idx = AGENT_SOURCE.index("Apply safety ceiling after full qualification")
    payload_idx = AGENT_SOURCE.index('"schema_version": LANDINTEL_REGISTRY_SCHEMA_VERSION,')
    assert dedup_idx < ceiling_idx < payload_idx, (
        "Dedup must run after the assembly loop and before the safety ceiling and registry write."
    )


def test_registry_payload_exposes_dedup_clusters_block() -> None:
    assert '"dedup_clusters": dedup_clusters_summary,' in AGENT_SOURCE


def test_registry_payload_counts_block_includes_phase_3_telemetry() -> None:
    for required_literal in (
        '"dedup_raw": dedup_telemetry["raw_count"],',
        '"dedup_kept": dedup_telemetry["kept_count"],',
        '"dedup_duplicates": dedup_telemetry["duplicate_count"],',
        '"dedup_clusters": dedup_telemetry["cluster_count"],',
    ):
        assert required_literal in AGENT_SOURCE, (
            f"Phase-3 counts block missing {required_literal!r}"
        )


def test_priority_score_uses_provenance_strength_input() -> None:
    """The deterministic score must consume `provenance_strength`. Locks the
    G-05 / G-07 connection — Phase 3+ refactors that drop this coupling are a
    contract regression."""
    assert "provenance_strength=float(provenance_strength)" in AGENT_SOURCE


def test_phase_2_rag_status_emission_preserved() -> None:
    """Phase 2 contract: every registry carries a `rag_status` block."""
    assert '"rag_status": rag_status if isinstance(rag_status, dict)' in AGENT_SOURCE


def test_phase_1_completeness_gate_preserved() -> None:
    """Phase 1 contract: candidates that fail the LocationIdentity gate are skipped."""
    assert "completeness_gate_passes(identity)" in AGENT_SOURCE
    assert "gate_rejections += 1" in AGENT_SOURCE


def test_phase_0_cognitive_circuit_breaker_contract_preserved() -> None:
    """Failure payload still emits the Phase-0 contract keys."""
    for required_literal in (
        '"status": "failed"',
        '"cognitive_failure": True',
        '"error": "COGNITIVE_API_UNAVAILABLE"',
    ):
        assert required_literal in AGENT_SOURCE
