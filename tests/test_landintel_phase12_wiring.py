"""Phase 12 (G-20 / G-25) — wiring locks for cost-aware routing + sweep
policy gate.

Confirms:
  • `CostAwareRouter` lives inside the `MapsProviderRouter` facade module
    (the sixth and final Phase-5b implementation migration).
  • `MapsProviderRouter.cost_router` is exposed and `attach_cost_telemetry`
    is wired through to `HealthEmitter._build_per_provider`.
  • The agent calls `record_query` on every search and `attach_cost_telemetry`
    when building `landintel_health` — both via *live* (uncommented) lines.
  • `PolicyEngine.evaluate_landintel_sweep_launch` is reachable.
  • `POST /api/v1/land-intel` invokes the gate and returns `policyDecisions`.
  • Earlier-phase contracts preserved (Phase 7 KG, Phase 8 active learning,
    Phase 9 streaming, Phase 10 subprocess termination, Phase 11 country/
    district context).
  • Phase-0 Cognitive Circuit Breaker invariant preserved.
  • No `schema_version` bump (Phase 12 is operational hardening only).
"""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_SOURCE = (REPO_ROOT / "src" / "agentic_layer" / "land_intel_agent.py").read_text(
    encoding="utf-8"
)
ROUTER_SOURCE = (
    REPO_ROOT / "src" / "agentic_layer" / "services" / "maps_provider_router.py"
).read_text(encoding="utf-8")
ENGINE_SOURCE = (REPO_ROOT / "src" / "runtime" / "policy" / "engine.py").read_text(
    encoding="utf-8"
)
APP_SOURCE = (REPO_ROOT / "src" / "api" / "app.py").read_text(encoding="utf-8")
HEALTH_EMITTER_SOURCE = (
    REPO_ROOT / "src" / "agentic_layer" / "services" / "health_emitter.py"
).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# G-20 — CostAwareRouter migration into the facade body
# ---------------------------------------------------------------------------


def test_cost_aware_router_class_exists_in_facade_module() -> None:
    """Phase-5b migration: the cost router lives in the facade module —
    not in the agent. The class must be importable from
    `services/maps_provider_router.py`."""
    from src.agentic_layer.services.maps_provider_router import CostAwareRouter

    assert callable(getattr(CostAwareRouter, "record_query", None))
    assert callable(getattr(CostAwareRouter, "is_budget_exhausted", None))
    assert callable(getattr(CostAwareRouter, "filter_chain", None))
    assert callable(getattr(CostAwareRouter, "cost_units_snapshot", None))


def test_maps_provider_router_exposes_cost_router_property() -> None:
    from src.agentic_layer.services.maps_provider_router import MapsProviderRouter

    descriptor = getattr(MapsProviderRouter, "cost_router", None)
    assert isinstance(descriptor, property)


def test_attach_cost_telemetry_method_exists() -> None:
    from src.agentic_layer.services.maps_provider_router import MapsProviderRouter

    assert callable(getattr(MapsProviderRouter, "attach_cost_telemetry", None))


def test_brightdata_primary_seed_present() -> None:
    """Operational decision: the prior seed must be BrightData-primary
    (project lead, recorded in Phase-1 sign-off). Seed values must place
    BrightData providers strictly above Google Places."""
    from src.agentic_layer.services.maps_provider_router import (
        DEFAULT_PROVIDER_PRIOR_SEED,
    )

    assert DEFAULT_PROVIDER_PRIOR_SEED["brightdata_dataset"][0] > DEFAULT_PROVIDER_PRIOR_SEED["google_places"][0]
    assert DEFAULT_PROVIDER_PRIOR_SEED["brightdata_google_maps"][0] > DEFAULT_PROVIDER_PRIOR_SEED["google_places"][0]


# ---------------------------------------------------------------------------
# G-20 — agent calls record_query + attach_cost_telemetry on LIVE lines.
# ---------------------------------------------------------------------------


def test_agent_calls_record_query_live() -> None:
    """Phase-8 / Phase-10 lesson: substring matches false-pass on commented
    code. `record_query` must appear on at least one uncommented line."""
    live_lines = [
        line
        for line in AGENT_SOURCE.splitlines()
        if "cost_router.record_query(" in line and not line.strip().startswith("#")
    ]
    assert live_lines, (
        "No live `cost_router.record_query(` call found in land_intel_agent.py — "
        "Phase-12 G-20 cost accounting is missing."
    )


def test_agent_calls_attach_cost_telemetry_before_health_build_live() -> None:
    """`attach_cost_telemetry` must be invoked on a *live* line and the call
    must precede `health_emitter.build(...)` so the merged-in cost_units
    field reaches `_build_per_provider`."""
    live_lines = [
        line
        for line in AGENT_SOURCE.splitlines()
        if "attach_cost_telemetry(" in line and not line.strip().startswith("#")
    ]
    assert live_lines

    attach_idx = AGENT_SOURCE.index(".attach_cost_telemetry(")
    health_idx = AGENT_SOURCE.index("self.health_emitter.build(")
    assert attach_idx < health_idx, (
        "attach_cost_telemetry must run BEFORE health_emitter.build() so "
        "cost_units reach the per-provider block."
    )


def test_agent_skips_paid_providers_when_budget_exhausted() -> None:
    """The agent must check `is_budget_exhausted()` inside its provider
    loop so the documented G-20 acceptance — budget exhaustion downgrades
    to overpass only — actually fires."""
    live_lines = [
        line
        for line in AGENT_SOURCE.splitlines()
        if "is_budget_exhausted()" in line and not line.strip().startswith("#")
    ]
    assert live_lines, (
        "No live `is_budget_exhausted()` call found in the agent's provider loop. "
        "Phase-12 G-20 acceptance criterion 1 is not enforced."
    )


# ---------------------------------------------------------------------------
# G-20 — health emitter consumes cost_units field
# ---------------------------------------------------------------------------


def test_health_emitter_reads_cost_units_field() -> None:
    """The injected `cost_units` value must be read inside
    `_build_per_provider` so the Phase-6 health surface actually surfaces
    Phase-12 cost telemetry."""
    body_idx = HEALTH_EMITTER_SOURCE.index("def _build_per_provider(")
    next_method = HEALTH_EMITTER_SOURCE.find("\n    def ", body_idx + 1)
    body = HEALTH_EMITTER_SOURCE[body_idx:next_method]
    assert "cost_units" in body, (
        "_build_per_provider must read the merged `cost_units` field "
        "injected by MapsProviderRouter.attach_cost_telemetry."
    )


# ---------------------------------------------------------------------------
# G-25 — sweep-launch policy gate
# ---------------------------------------------------------------------------


def test_policy_engine_has_evaluate_landintel_sweep_launch() -> None:
    from src.runtime.policy import PolicyEngine

    assert callable(getattr(PolicyEngine, "evaluate_landintel_sweep_launch", None))


def test_post_land_intel_invokes_policy_gate_live() -> None:
    """`POST /api/v1/land-intel` must call `evaluate_landintel_sweep_launch`
    on a live (uncommented) line so the gate actually fires."""
    live_lines = [
        line
        for line in APP_SOURCE.splitlines()
        if "evaluate_landintel_sweep_launch(" in line
        and not line.strip().startswith("#")
    ]
    assert live_lines


def test_post_land_intel_response_includes_policy_decisions() -> None:
    """Response payload must include `policyDecisions` analogous to the
    documented site / tribunal routes (G-25 acceptance criterion 1)."""
    route_idx = APP_SOURCE.index("async def post_land_intel(")
    next_route_marker = APP_SOURCE.find("@app.", route_idx + 1)
    block = APP_SOURCE[route_idx:next_route_marker if next_route_marker != -1 else None]
    assert "\"policyDecisions\":" in block


def test_landintel_request_has_phase12_fields() -> None:
    """The request schema must accept `budgetUnits`, `providerStrategy`,
    `allowInventoryFallback`, `runProfile` — the four fields the policy
    gate consumes."""
    from src.api.app import LandIntelRequest

    fields = set(LandIntelRequest.model_fields.keys())
    assert {"budgetUnits", "providerStrategy", "allowInventoryFallback", "runProfile"}.issubset(fields)


# ---------------------------------------------------------------------------
# No schema bump — Phase 12 is operational hardening only
# ---------------------------------------------------------------------------


def test_schema_version_unchanged_at_2_2_0_floor() -> None:
    """Phase 12 = operational hardening; registry shape unchanged. Floor
    holds at 2.2.0 (Phase 11)."""
    match = re.search(
        r'LANDINTEL_REGISTRY_SCHEMA_VERSION\s*=\s*"(\d+)\.(\d+)\.(\d+)"',
        AGENT_SOURCE,
    )
    assert match is not None
    major, minor, patch = (int(g) for g in match.groups())
    assert (major, minor, patch) >= (2, 2, 0)


# ---------------------------------------------------------------------------
# Earlier-phase contracts preserved
# ---------------------------------------------------------------------------


def test_phase_7_kg_hints_still_wired() -> None:
    assert "self.discovery_plan_service.attach_kg_hints(" in AGENT_SOURCE


def test_phase_8_active_learning_still_wired() -> None:
    assert "self.discovery_plan_service.attach_active_learning_weights(" in AGENT_SOURCE


def test_phase_9_streaming_still_wired() -> None:
    assert "self.registry_builder.open_stream(" in AGENT_SOURCE
    assert "self.registry_builder.finalize_stream(" in AGENT_SOURCE


def test_phase_10_subprocess_tracker_still_registered() -> None:
    service_source = (REPO_ROOT / "src" / "api" / "service.py").read_text(encoding="utf-8")
    live_lines = [
        line
        for line in service_source.splitlines()
        if "get_default_tracker().register(" in line
        and not line.strip().startswith("#")
    ]
    assert live_lines


def test_phase_11_country_district_context_still_wired() -> None:
    live_lines = [
        line
        for line in AGENT_SOURCE.splitlines()
        if "attach_country_district_context(" in line
        and not line.strip().startswith("#")
    ]
    assert live_lines


def test_phase_0_cognitive_circuit_breaker_preserved() -> None:
    for required_literal in (
        '"status": "failed"',
        '"cognitive_failure": True',
        '"error": "COGNITIVE_API_UNAVAILABLE"',
    ):
        assert required_literal in AGENT_SOURCE
