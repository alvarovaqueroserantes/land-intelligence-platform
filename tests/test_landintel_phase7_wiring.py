"""Phase 7 (G-11 / G-12) — agent wiring locks.

Static-analysis tests confirming:
  • `schema_version` bumped to "2.1.1".
  • KGStore + KGUpserter wired into `GraphRAGExtractor`.
  • `discovery_plan.kg_hints` attached via `DiscoveryPlanService`.
  • `kg_links: list[KGEdgeRef]` field on every candidate dict.
  • Registry payload exposes `kg_telemetry` block.
  • Phase-7 telemetry counters in `counts` block.
  • Earlier-phase contracts preserved.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_SOURCE = (REPO_ROOT / "src" / "agentic_layer" / "land_intel_agent.py").read_text(
    encoding="utf-8"
)


def test_schema_version_at_or_above_2_1_1_floor() -> None:
    """Phase 7 introduces `schema_version >= 2.1.1`. Later phases bump higher;
    each phase's exact version is asserted by its own wiring test."""
    import re

    match = re.search(
        r'LANDINTEL_REGISTRY_SCHEMA_VERSION\s*=\s*"(\d+)\.(\d+)\.(\d+)"',
        AGENT_SOURCE,
    )
    assert match is not None
    major, minor, patch = (int(g) for g in match.groups())
    assert (major, minor, patch) >= (2, 1, 1), (
        f"schema_version regressed to {major}.{minor}.{patch}; Phase 7 floor is 2.1.1"
    )


def test_graphrag_extractor_owns_kg_store() -> None:
    """Phase-7 contract: the GraphRAGExtractor facade owns a KG store handle.
    The concrete backend is env-selected (`REOS_KG_STORE`: json | neo4j |
    postgres) and `KGStoreInterface` is a non-runtime_checkable Protocol, so we
    assert the interface surface by duck-typing rather than pinning a concrete
    class. Verified directly against the live agent (not just text)."""
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    agent = LandIntelAgent()
    assert hasattr(agent.graphrag_extractor, "kg_store")
    assert hasattr(agent.graphrag_extractor, "kg_upserter")
    store = agent.graphrag_extractor.kg_store
    for method in (
        "upsert_entity",
        "upsert_edge",
        "get_hints_for_geography",
        "entity_count",
        "edge_count",
    ):
        assert callable(getattr(store, method, None)), f"kg_store missing {method}"


def test_kg_hints_attached_to_resolved_plan() -> None:
    """The discovery_plan_service.attach_kg_hints call must run AFTER the
    plan resolution + RAG expansion."""
    expansion_idx = AGENT_SOURCE.index("self._apply_rag_query_expansion(resolved_plan)")
    hints_idx = AGENT_SOURCE.index("self.discovery_plan_service.attach_kg_hints(", expansion_idx)
    assert expansion_idx < hints_idx


def test_kg_upsert_runs_after_dossier_and_attaches_links() -> None:
    """The KG upsert + kg_links attachment must run AFTER the dossier
    compilation but BEFORE the registry payload is assembled."""
    dossier_idx = AGENT_SOURCE.index("_compile_regional_dossier(")
    upsert_idx = AGENT_SOURCE.index(
        "self.graphrag_extractor.upsert_triplets_into_kg(", dossier_idx
    )
    attach_idx = AGENT_SOURCE.index(
        "self.graphrag_extractor.attach_kg_links_to_candidates(", upsert_idx
    )
    payload_idx = AGENT_SOURCE.index(
        '"kg_telemetry":', attach_idx
    )
    assert dossier_idx < upsert_idx < attach_idx < payload_idx


def test_candidate_dict_has_kg_links_default() -> None:
    """Every candidate dict must include `kg_links: []` so the field is always
    present on the registry, even when KG upsert fails or is skipped."""
    assert '"kg_links": [],' in AGENT_SOURCE


def test_registry_payload_exposes_kg_telemetry_block() -> None:
    for required_literal in (
        '"kg_telemetry":',
        "**kg_upsert_summary,",
        '"kg_links_attached_count": kg_links_attached_count,',
        '"vector_store_backend": "faiss",',
    ):
        assert required_literal in AGENT_SOURCE, (
            f"Phase-7 registry payload missing {required_literal!r}"
        )


def test_counts_block_includes_phase_7_kg_telemetry() -> None:
    for required_literal in (
        '"kg_upserted_entities": kg_upsert_summary.get("upserted_entities", 0),',
        '"kg_upserted_edges": kg_upsert_summary.get("upserted_edges", 0),',
        '"kg_links_attached": kg_links_attached_count,',
        '"kg_entity_count_after": kg_upsert_summary.get("entity_count_after", 0),',
        '"kg_edge_count_after": kg_upsert_summary.get("edge_count_after", 0),',
    ):
        assert required_literal in AGENT_SOURCE


def test_kg_modules_exist_on_disk() -> None:
    services_dir = REPO_ROOT / "src" / "agentic_layer" / "services"
    schemas_dir = REPO_ROOT / "src" / "agentic_layer" / "schemas"
    for module in ("kg_store.py", "vector_store_interface.py"):
        assert (services_dir / module).exists(), f"Missing Phase-7 service: {module}"
    assert (schemas_dir / "knowledge_graph.py").exists()


def test_phase_7_kg_hint_round_trips_through_graphrag_extractor() -> None:
    """Live functional check: hints from a populated KGStore surface through
    the GraphRAGExtractor's `get_hints_for_geography` method."""
    from src.agentic_layer.land_intel_agent import LandIntelAgent
    from src.agentic_layer.schemas.knowledge_graph import (
        KGEdge,
        KGEntity,
        derive_edge_id,
        derive_entity_id,
    )

    agent = LandIntelAgent()
    store = agent.graphrag_extractor.kg_store
    # Plant one triplet directly via the store.
    a = store.upsert_entity(
        KGEntity(
            entity_id=derive_entity_id(country_iso2="ZZ", canonical_name="WiringTest A"),
            canonical_name="WiringTest A",
            entity_type="company",
            country_iso2="ZZ",
            asset_class="industrial_land",
        ),
        run_ref="phase-7-wiring",
    )
    b = store.upsert_entity(
        KGEntity(
            entity_id=derive_entity_id(country_iso2="ZZ", canonical_name="WiringTest B"),
            canonical_name="WiringTest B",
            entity_type="company",
            country_iso2="ZZ",
        ),
        run_ref="phase-7-wiring",
    )
    store.upsert_edge(
        KGEdge(
            edge_id=derive_edge_id(
                subject_id=a.entity_id,
                predicate="NEAR",
                object_id=b.entity_id,
            ),
            subject_id=a.entity_id,
            predicate="NEAR",
            object_id=b.entity_id,
        ),
        run_ref="phase-7-wiring",
    )

    hints = agent.graphrag_extractor.get_hints_for_geography(country_iso2="ZZ")
    canonical_names = {h["canonical_name"] for h in hints}
    assert "WiringTest A" in canonical_names


# ---------------------------------------------------------------------------
# Earlier-phase contracts preserved
# ---------------------------------------------------------------------------


def test_phase_6_critique_block_preserved() -> None:
    assert "self.candidate_qualifier.critique(" in AGENT_SOURCE
    assert '"qualification_warning": qualification_warnings,' in AGENT_SOURCE


def test_phase_5_facades_still_wired() -> None:
    for assignment in (
        "self.provider_router = MapsProviderRouter(agent=self)",
        "self.candidate_qualifier = CandidateQualifier(agent=self)",
        "self.graphrag_extractor = GraphRAGExtractor(agent=self)",
        "self.registry_builder = RegistryBuilder(agent=self)",
    ):
        assert assignment in AGENT_SOURCE


def test_phase_4_sweep_tier_block_preserved() -> None:
    assert "tier_controller.run(" in AGENT_SOURCE
    assert '"sweep_tiers": sweep_tiers_telemetry,' in AGENT_SOURCE


def test_phase_3_dedup_block_preserved() -> None:
    assert "dedup_result = cluster_and_keep_winners(combined_candidates)" in AGENT_SOURCE


def test_phase_2_rag_status_block_preserved() -> None:
    assert '"rag_status": rag_status if isinstance(rag_status, dict)' in AGENT_SOURCE


def test_phase_1_completeness_gate_preserved() -> None:
    assert "completeness_gate_passes(identity)" in AGENT_SOURCE


def test_phase_0_cognitive_circuit_breaker_preserved() -> None:
    for required_literal in (
        '"status": "failed"',
        '"cognitive_failure": True',
        '"error": "COGNITIVE_API_UNAVAILABLE"',
    ):
        assert required_literal in AGENT_SOURCE
