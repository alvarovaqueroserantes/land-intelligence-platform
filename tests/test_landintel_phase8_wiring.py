"""Phase 8 (G-13 / G-18) — agent wiring locks.

Static-analysis tests confirming:
  • Active-learning weights attached after KG hints in the plan flow.
  • DiscoveryPlanService owns the QueryPosteriorStore + ThompsonSampler.
  • Schema_version unchanged (Phase 8 is no-bump per phases doc §11).
  • Earlier-phase contracts preserved.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_SOURCE = (REPO_ROOT / "src" / "agentic_layer" / "land_intel_agent.py").read_text(
    encoding="utf-8"
)
SERVICE_SOURCE = (
    REPO_ROOT / "src" / "agentic_layer" / "services" / "discovery_plan_service.py"
).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Phase 8 wiring (agent side)
# ---------------------------------------------------------------------------


def test_active_learning_weights_attached_in_agent() -> None:
    """Phase-8 wiring must be a live, uncommented call site — not a comment."""
    for line in AGENT_SOURCE.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if "self.discovery_plan_service.attach_active_learning_weights(" in stripped:
            return
    raise AssertionError(
        "No live (uncommented) call to "
        "`self.discovery_plan_service.attach_active_learning_weights(` found in agent."
    )


def test_active_learning_runs_after_kg_hints() -> None:
    """Plan-flow ordering: KG hints first, then active learning re-weights."""
    kg_hints_idx = AGENT_SOURCE.index("self.discovery_plan_service.attach_kg_hints(")
    al_idx = AGENT_SOURCE.index(
        "self.discovery_plan_service.attach_active_learning_weights(", kg_hints_idx
    )
    queries_idx = AGENT_SOURCE.index(
        "resolved_queries = list(queries or queries_from_land_plan(resolved_plan)",
        al_idx,
    )
    assert kg_hints_idx < al_idx < queries_idx


def test_phase_8_failure_falls_back_gracefully() -> None:
    """Phase-0 invariant: Phase-8 wiring must never crash the sweep."""
    block_start = AGENT_SOURCE.index("self.discovery_plan_service.attach_active_learning_weights(")
    # Pull the surrounding try/except block.
    surrounding = AGENT_SOURCE[max(0, block_start - 200) : block_start + 600]
    assert "Phase-8 active-learning weights attach failed" in surrounding


# ---------------------------------------------------------------------------
# Phase 8 wiring (service side)
# ---------------------------------------------------------------------------


def test_discovery_plan_service_owns_posterior_store() -> None:
    """The third Phase-5b migration: DiscoveryPlanService owns the
    QueryPosteriorStore + ThompsonSampler."""
    from src.agentic_layer.land_intel_agent import LandIntelAgent
    from src.agentic_layer.services.query_posterior_store import (
        SQLiteQueryPosteriorStore,
        ThompsonSampler,
    )

    agent = LandIntelAgent()
    service = agent.discovery_plan_service
    assert hasattr(service, "posterior_store")
    assert hasattr(service, "thompson_sampler")
    assert isinstance(service.posterior_store, SQLiteQueryPosteriorStore)
    assert isinstance(service.thompson_sampler, ThompsonSampler)


def test_attach_active_learning_weights_method_exists_on_service() -> None:
    assert "def attach_active_learning_weights(" in SERVICE_SOURCE


def test_attach_active_learning_weights_returns_query_weights() -> None:
    """Functional smoke test: the method returns a plan with
    `query_active_learning_weights` on every target."""
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    agent = LandIntelAgent()
    plan = {
        "version": "global_oracle_heuristic_v1",
        "targets": [
            {
                "target_id": "T1",
                "asset_role": "greenfield",
                "optimizer_category": "industrial_land",
                "maps_queries": ["prime land mill", "olive mill"],
            },
            {
                "target_id": "T2",
                "asset_role": "brownfield",
                "optimizer_category": "residential_land",
                "maps_queries": ["residential_land farm"],
            },
        ],
    }
    out = agent.discovery_plan_service.attach_active_learning_weights(
        plan=plan, country_iso2="MY"
    )
    for target in out["targets"]:
        assert "query_active_learning_weights" in target
        for entry in target["query_active_learning_weights"]:
            assert "thompson_sample" in entry
            assert "posterior_mean" in entry
            assert "cold_start" in entry
    summary = out["active_learning_summary"]
    assert summary["geography"] == "MY"
    assert summary["total_queries_scored"] == 3


# ---------------------------------------------------------------------------
# G-18 contract — feedback store Protocol exposes the documented surface
# ---------------------------------------------------------------------------


def test_field_feedback_store_protocol_has_all_documented_methods() -> None:
    from src.agentic_layer.services.field_feedback_store import (
        PostgresFieldFeedbackStore,
        SQLiteFieldFeedbackStore,
    )

    for adapter_class in (SQLiteFieldFeedbackStore, PostgresFieldFeedbackStore):
        for method in (
            "store",
            "get_for_run",
            "all_records",
            "compute_accuracy",
            "negative_reward_records",
        ):
            assert callable(getattr(adapter_class, method)), (
                f"{adapter_class.__name__} missing {method!r}"
            )


# ---------------------------------------------------------------------------
# Schema_version stays at the Phase-7 floor (Phase 8 = no-bump)
# ---------------------------------------------------------------------------


def test_schema_version_floor_at_or_above_2_1_1() -> None:
    """Phase 8 is refactor-light — registry shape unchanged. The Phase-7 floor
    holds; Phase-N+ bumps."""
    import re

    match = re.search(
        r'LANDINTEL_REGISTRY_SCHEMA_VERSION\s*=\s*"(\d+)\.(\d+)\.(\d+)"',
        AGENT_SOURCE,
    )
    assert match is not None
    major, minor, patch = (int(g) for g in match.groups())
    assert (major, minor, patch) >= (2, 1, 1), (
        f"schema_version regressed below Phase-7 floor (2.1.1). Got {major}.{minor}.{patch}"
    )


# ---------------------------------------------------------------------------
# Earlier-phase contracts preserved
# ---------------------------------------------------------------------------


def test_phase_7_kg_hints_block_preserved() -> None:
    assert "self.discovery_plan_service.attach_kg_hints(" in AGENT_SOURCE
    assert "self.graphrag_extractor.upsert_triplets_into_kg(" in AGENT_SOURCE
    assert "self.graphrag_extractor.attach_kg_links_to_candidates(" in AGENT_SOURCE


def test_phase_6_critique_block_preserved() -> None:
    assert "self.candidate_qualifier.critique(" in AGENT_SOURCE


def test_phase_5_facades_still_wired() -> None:
    for assignment in (
        "self.provider_router = MapsProviderRouter(agent=self)",
        "self.candidate_qualifier = CandidateQualifier(agent=self)",
        "self.graphrag_extractor = GraphRAGExtractor(agent=self)",
        "self.registry_builder = RegistryBuilder(agent=self)",
    ):
        assert assignment in AGENT_SOURCE


def test_phase_0_cognitive_circuit_breaker_preserved() -> None:
    for required_literal in (
        '"status": "failed"',
        '"cognitive_failure": True',
        '"error": "COGNITIVE_API_UNAVAILABLE"',
    ):
        assert required_literal in AGENT_SOURCE
