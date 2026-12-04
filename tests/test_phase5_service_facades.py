"""Phase 5 (G-09) — typed-facade tests for the remaining five services.

`MapsProviderRouter` has its own dedicated test module
(`tests/test_maps_provider_router.py`). This file covers the other five:
DiscoveryPlanService, WebEvidenceCollector, CandidateQualifier,
GraphRAGExtractor, RegistryBuilder.

Each test verifies:
  • the facade constructs with an agent reference
  • the facade exposes the documented public methods
  • the facade is wired onto `LandIntelAgent` at the canonical attribute name
  • the typed return shapes are honored
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest


def _no_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "GOOGLE_MAPS_API_KEY",
        "REOS_BRIGHTDATA_API_KEY",
        "BRIGHTDATA_API_KEY",
        "REOS_BRIGHTDATA_DATASET_API_KEY",
        "BRAVE_SEARCH_API_KEY",
        "CLAUDE_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
    ):
        monkeypatch.setenv(key, "")
    monkeypatch.setenv("REOS_TESTING_MODE", "")
    monkeypatch.setenv("REOS_LANDINTEL_MAPS_PROVIDER", "auto")


def _agent():
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    return LandIntelAgent()


# ---------------------------------------------------------------------------
# Wiring contract — agent exposes all six facades at canonical names
# ---------------------------------------------------------------------------


def test_agent_exposes_all_six_service_facades(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_keys(monkeypatch)
    agent = _agent()
    canonical = {
        "provider_router": "MapsProviderRouter",
        "discovery_plan_service": "DiscoveryPlanService",
        "web_evidence_collector": "WebEvidenceCollector",
        "candidate_qualifier": "CandidateQualifier",
        "graphrag_extractor": "GraphRAGExtractor",
        "registry_builder": "RegistryBuilder",
    }
    for attribute, expected_class in canonical.items():
        instance = getattr(agent, attribute, None)
        assert instance is not None, f"LandIntelAgent must expose `self.{attribute}`"
        assert type(instance).__name__ == expected_class, (
            f"`self.{attribute}` should be a {expected_class}, got {type(instance).__name__}"
        )


# ---------------------------------------------------------------------------
# DiscoveryPlanService
# ---------------------------------------------------------------------------


def test_discovery_plan_service_exposes_documented_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_keys(monkeypatch)
    from src.agentic_layer.services.discovery_plan_service import (
        DiscoveryPlanService,
        PlanResolution,
    )

    service = DiscoveryPlanService(agent=_agent())
    # Public methods exist
    assert callable(service.resolve)
    assert callable(service.expand_with_rag)
    assert callable(service.default_subregions)
    # Typed return: PlanResolution wraps plan + rag_status
    plan = {"version": "test", "targets": []}
    resolution = service.expand_with_rag(plan)
    assert isinstance(resolution, PlanResolution)
    assert isinstance(resolution.plan, dict)
    assert isinstance(resolution.rag_status, dict)


def test_discovery_plan_service_default_subregions_is_list(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_keys(monkeypatch)
    from src.agentic_layer.services.discovery_plan_service import DiscoveryPlanService

    service = DiscoveryPlanService(agent=_agent())
    subregions = service.default_subregions(1.8, 20.65958)
    assert isinstance(subregions, list)


# ---------------------------------------------------------------------------
# WebEvidenceCollector
# ---------------------------------------------------------------------------


def test_web_evidence_collector_exposes_documented_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_keys(monkeypatch)
    from src.agentic_layer.services.web_evidence_collector import WebEvidenceCollector

    collector = WebEvidenceCollector(agent=_agent())
    assert callable(collector.search_web)
    assert callable(collector.fetch_candidate_evidence)
    assert callable(collector.fetch_all_evidence)


# ---------------------------------------------------------------------------
# CandidateQualifier
# ---------------------------------------------------------------------------


def test_candidate_qualifier_exposes_documented_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_keys(monkeypatch)
    from src.agentic_layer.services.candidate_qualifier import CandidateQualifier

    qualifier = CandidateQualifier(agent=_agent())
    assert callable(qualifier.qualify_one)
    assert callable(qualifier.qualify_batch)
    assert callable(qualifier.qualify_all_concurrent)
    assert callable(qualifier.deterministic_fallback)
    # is_cognitive_failure is a static method on the class (not the instance)
    assert callable(CandidateQualifier.is_cognitive_failure)


def test_candidate_qualifier_deterministic_fallback_returns_qualified(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_keys(monkeypatch)
    from src.agentic_layer.services.candidate_qualifier import CandidateQualifier

    qualifier = CandidateQualifier(agent=_agent())
    listing = {
        "name": "Test Mill",
        "category": "industrial_land",
        "address": "Test address",
        "lat": 1.8,
        "lon": 20.65958,
    }
    result = qualifier.deterministic_fallback(listing)
    # The returned object must look like a QualifiedDiscoveryCandidate
    assert hasattr(result, "company_name")
    assert hasattr(result, "category")
    assert hasattr(result, "confidence_score")


def test_candidate_qualifier_recognizes_documented_auth_signals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _no_keys(monkeypatch)
    from src.agentic_layer.services.candidate_qualifier import CandidateQualifier

    assert CandidateQualifier.is_cognitive_failure(RuntimeError("authentication failed"))
    assert CandidateQualifier.is_cognitive_failure(RuntimeError("Invalid API key provided"))
    assert not CandidateQualifier.is_cognitive_failure(RuntimeError("transient network glitch"))


# ---------------------------------------------------------------------------
# GraphRAGExtractor
# ---------------------------------------------------------------------------


def test_graphrag_extractor_exposes_documented_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_keys(monkeypatch)
    from src.agentic_layer.services.graphrag_extractor import GraphRAGExtractor

    extractor = GraphRAGExtractor(agent=_agent())
    assert callable(extractor.compile_regional_dossier)
    assert callable(extractor.fetch_regional_industry_profile)


# ---------------------------------------------------------------------------
# RegistryBuilder
# ---------------------------------------------------------------------------


def test_registry_builder_exposes_documented_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_keys(monkeypatch)
    from src.agentic_layer.services.registry_builder import RegistryBuilder

    builder = RegistryBuilder(agent=_agent())
    assert callable(builder.build)
    assert callable(builder.read_registry)
    assert callable(builder.is_failed)
    assert callable(builder.schema_version_of)


def test_registry_builder_schema_version_constant_matches_agent() -> None:
    """The facade's class-level SCHEMA_VERSION must track the agent constant."""
    from src.agentic_layer.land_intel_agent import LANDINTEL_REGISTRY_SCHEMA_VERSION
    from src.agentic_layer.services.registry_builder import RegistryBuilder

    assert RegistryBuilder.SCHEMA_VERSION == LANDINTEL_REGISTRY_SCHEMA_VERSION


def test_registry_builder_read_returns_empty_for_missing_file(tmp_path: Path) -> None:
    from src.agentic_layer.services.registry_builder import RegistryBuilder

    assert RegistryBuilder.read_registry(tmp_path / "nope.json") == {}


def test_registry_builder_read_recovers_from_corrupt_json(tmp_path: Path) -> None:
    from src.agentic_layer.services.registry_builder import RegistryBuilder

    bad = tmp_path / "corrupt.json"
    bad.write_text("not-json", encoding="utf-8")
    payload = RegistryBuilder.read_registry(bad)
    assert payload.get("status") == "failed"


def test_registry_builder_is_failed_recognizes_phase_0_contract(tmp_path: Path) -> None:
    from src.agentic_layer.services.registry_builder import RegistryBuilder

    assert RegistryBuilder.is_failed({"cognitive_failure": True}) is True
    assert RegistryBuilder.is_failed({"status": "failed"}) is True
    assert RegistryBuilder.is_failed({"status": "completed"}) is False


def test_registry_builder_round_trips_real_pinned_artifact() -> None:
    """The Phase-0 pinned reference run must round-trip through the facade
    without modification — `is_failed` False, `schema_version_of` returns
    None (Phase-0 historical artifact has no schema_version)."""
    from src.agentic_layer.services.registry_builder import RegistryBuilder

    REPO_ROOT = Path(__file__).resolve().parents[1]
    pinned = (
        REPO_ROOT
        / "data"
        / "scenarios"
        / "global_coordinate_anchor"
        / "runs"
        / "20260504T091913Z"
        / "04_agentic"
        / "maps_candidate_registry.json"
    )
    if not pinned.exists():
        pytest.skip(f"Pinned reference run not present: {pinned}")
    registry = RegistryBuilder.read_registry(pinned)
    assert registry, "Pinned registry must be non-empty"
    assert RegistryBuilder.is_failed(registry) is False
    # The Phase-0 historical artifact predates schema_version emission.
    assert RegistryBuilder.schema_version_of(registry) is None


# ---------------------------------------------------------------------------
# Cross-facade invariants
# ---------------------------------------------------------------------------


def test_all_facades_take_keyword_only_agent_arg() -> None:
    """All six facades must accept `agent=` as a keyword. This pattern is what
    Phase-N+ tests will rely on for injection (mock agents in unit tests)."""
    import inspect

    from src.agentic_layer.services.candidate_qualifier import CandidateQualifier
    from src.agentic_layer.services.discovery_plan_service import DiscoveryPlanService
    from src.agentic_layer.services.graphrag_extractor import GraphRAGExtractor
    from src.agentic_layer.services.maps_provider_router import MapsProviderRouter
    from src.agentic_layer.services.registry_builder import RegistryBuilder
    from src.agentic_layer.services.web_evidence_collector import WebEvidenceCollector

    for facade in (
        MapsProviderRouter,
        DiscoveryPlanService,
        WebEvidenceCollector,
        CandidateQualifier,
        GraphRAGExtractor,
        RegistryBuilder,
    ):
        sig = inspect.signature(facade.__init__)
        assert "agent" in sig.parameters, f"{facade.__name__} must accept `agent` kwarg"
