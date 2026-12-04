"""Phase 5 (G-09 / TD-006) — agent wiring locks for the modularization split.

Static-analysis tests confirming the agent imports and instantiates all six
service facades at the canonical attribute names. Phase-N+ refactors that
move logic *behind* these facades must keep the wiring intact.

Acceptance criterion 1 (verbatim from reference §8 G-09): "Each new service
has a unit-test module under `tests/`."
  • tests/test_maps_provider_router.py        ✅
  • tests/test_phase5_service_facades.py      ✅ (covers the other five)

Acceptance criterion 3: "Public registry artifact bytes are unchanged
immediately after the refactor (golden file test)."
  • Phase-0 characterization suite still passes against the historical
    pinned baseline (sha256 b81715f6…44eb5).

Acceptance criterion 2 ("LOC < 400") is documented as a Phase-5b cleanup
follow-up — the facades land first; the orchestrator slimming follows
when the implementation has been migrated behind each facade.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_SOURCE = (REPO_ROOT / "src" / "agentic_layer" / "land_intel_agent.py").read_text(
    encoding="utf-8"
)


# ---------------------------------------------------------------------------
# Imports — every service facade must be imported by the agent
# ---------------------------------------------------------------------------


def test_all_six_service_modules_imported_by_agent() -> None:
    for required_import in (
        "from src.agentic_layer.services.candidate_qualifier import CandidateQualifier",
        "from src.agentic_layer.services.discovery_plan_service import DiscoveryPlanService",
        "from src.agentic_layer.services.graphrag_extractor import GraphRAGExtractor",
        "from src.agentic_layer.services.maps_provider_router import MapsProviderRouter",
        "from src.agentic_layer.services.registry_builder import RegistryBuilder",
        "from src.agentic_layer.services.web_evidence_collector import WebEvidenceCollector",
    ):
        assert required_import in AGENT_SOURCE, f"Agent missing TD-006 import: {required_import}"


def test_all_six_service_modules_exist_on_disk() -> None:
    services_dir = REPO_ROOT / "src" / "agentic_layer" / "services"
    for module in (
        "maps_provider_router.py",
        "discovery_plan_service.py",
        "web_evidence_collector.py",
        "candidate_qualifier.py",
        "graphrag_extractor.py",
        "registry_builder.py",
    ):
        assert (services_dir / module).exists(), f"Missing TD-006 service module: {module}"


# ---------------------------------------------------------------------------
# Construction — agent constructor wires each facade at the canonical attribute
# ---------------------------------------------------------------------------


def test_agent_constructor_assigns_each_facade() -> None:
    for assignment in (
        "self.provider_router = MapsProviderRouter(agent=self)",
        "self.discovery_plan_service = DiscoveryPlanService(agent=self)",
        "self.web_evidence_collector = WebEvidenceCollector(agent=self)",
        "self.candidate_qualifier = CandidateQualifier(agent=self)",
        "self.graphrag_extractor = GraphRAGExtractor(agent=self)",
        "self.registry_builder = RegistryBuilder(agent=self)",
    ):
        assert assignment in AGENT_SOURCE, f"Agent constructor missing facade wiring: {assignment}"


# ---------------------------------------------------------------------------
# Earlier-phase contracts preserved
# ---------------------------------------------------------------------------


def test_phase_4_sweep_tier_block_preserved() -> None:
    assert "tier_controller.run(" in AGENT_SOURCE
    assert '"sweep_tiers": sweep_tiers_telemetry,' in AGENT_SOURCE
    assert "def sweep_multi_anchor(" in AGENT_SOURCE


def test_phase_3_dedup_block_preserved() -> None:
    assert "dedup_result = cluster_and_keep_winners(combined_candidates)" in AGENT_SOURCE
    assert '"dedup_clusters": dedup_clusters_summary,' in AGENT_SOURCE


def test_phase_2_rag_status_block_preserved() -> None:
    assert '"rag_status": rag_status if isinstance(rag_status, dict)' in AGENT_SOURCE


def test_phase_1_completeness_gate_preserved() -> None:
    assert "completeness_gate_passes(identity)" in AGENT_SOURCE
    assert '"location_identity": identity.to_serializable()' in AGENT_SOURCE


def test_phase_0_cognitive_circuit_breaker_contract_preserved() -> None:
    for required_literal in (
        '"status": "failed"',
        '"cognitive_failure": True',
        '"error": "COGNITIVE_API_UNAVAILABLE"',
    ):
        assert required_literal in AGENT_SOURCE


# ---------------------------------------------------------------------------
# schema_version floor is unchanged — Phase 5 is refactor-only.
# ---------------------------------------------------------------------------


def test_schema_version_at_or_above_2_0_3_floor_after_refactor() -> None:
    """Phase 5 must NOT bump the schema. The previous phase's exact version
    holds; Phase-N+ phases bump, so the floor is `>= 2.0.3`."""
    import re

    match = re.search(
        r'LANDINTEL_REGISTRY_SCHEMA_VERSION\s*=\s*"(\d+)\.(\d+)\.(\d+)"',
        AGENT_SOURCE,
    )
    assert match is not None
    major, minor, patch = (int(g) for g in match.groups())
    assert (major, minor, patch) >= (2, 0, 3), (
        f"schema_version regressed below Phase-4 floor (2.0.3). Got {major}.{minor}.{patch}."
    )
