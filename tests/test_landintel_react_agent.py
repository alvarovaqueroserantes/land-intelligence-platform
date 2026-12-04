"""Tests for the H3.B ReAct loop."""
from __future__ import annotations

import pytest

from src.agentic_layer.agents.landintel_react_agent import (
    LandIntelReActAgent,
    ReActAction,
    get_landintel_react_agent,
)
from src.agentic_layer.services.entity_capacity_kg import (
    get_entity_capacity_kg,
    reset_entity_capacity_kg_singleton,
)


@pytest.fixture(autouse=True)
def _reset_kg_singleton(tmp_path, monkeypatch):
    """Isolate each test from the live KG by pointing at a tmp DB."""
    monkeypatch.setenv("REOS_ENTITY_CAPACITY_KG_PATH", str(tmp_path / "kg.sqlite3"))
    reset_entity_capacity_kg_singleton()
    yield
    reset_entity_capacity_kg_singleton()


@pytest.fixture
def agent() -> LandIntelReActAgent:
    return LandIntelReActAgent()


# ── KG fast path ─────────────────────────────────────────────────────────────

def test_react_loop_returns_kg_hit_when_seeded(agent):
    """Pre-seed the KG and confirm step 1 returns immediately."""
    kg = get_entity_capacity_kg()
    kg.upsert(
        canonical_name="acme industrial park",
        h3_r10_cell="kg_test_cell",
        category="industrial_land",
        estimated_gdv=13500.0,
        confidence=0.80,
        valuation_tier="public_registry_lookup",
        citation="seed",
        sources=["title_registry"],
        run_ref="prev_run",
    )
    candidate = {
        "company_name": "Acme Industrial Park",
        "lat": 1.7393, "lon": 20.5,
        "category": "industrial_land",
    }
    result = agent.run(candidate, category="industrial_land")
    assert result.success
    assert result.gdv == 13500.0
    assert result.valuation_tier == "public_registry_lookup"
    # Only 1 step — short-circuit on KG hit.
    assert len(result.steps) == 1
    assert result.steps[0].action == ReActAction.QUERY_KG


# ── Registry fan-out path (inert on land) ─────────────────────────────────────

def test_react_loop_registry_fanout_is_inert_when_kg_misses(agent):
    """No KG record → step 2 consults the multi-registry fan-out, but on land the
    default fan-out ships no enrichers (palm registries retired), so it returns a
    miss and the loop falls through to Sentinel-2 / factor scaling rather than
    short-circuiting on a registry hit."""
    candidate = {
        "company_name": "Unknown Estate Holdings",
        "lat": 1.7393, "lon": 20.5,
        "category": "industrial_land",
    }
    result = agent.run(candidate, category="industrial_land")
    # The fan-out is consulted at step 2 but does not resolve (inert on land).
    assert result.steps[0].action == ReActAction.QUERY_KG
    assert result.steps[1].action == ReActAction.LOOKUP_REGISTRY
    assert result.steps[1].observation.get("hit") is False
    # Loop falls through past the registry (Sentinel-2 disabled by default →
    # legacy factor scaling is inert on land) → no valuation extracted.
    assert result.steps[-1].action == ReActAction.APPLY_FACTOR
    assert result.valuation_tier == "no_info_extracted"
    assert result.success is False


# ── Sentinel-2 fallback ──────────────────────────────────────────────────────

def test_react_loop_uses_sentinel_when_kg_and_registry_miss(monkeypatch, agent):
    monkeypatch.setenv("REOS_H3_SENTINEL_SIZE_PROXY", "true")
    candidate = {
        "company_name": "Unknown Estate",
        "lat": 5.5, "lon": 102.0,
        "category": "industrial_land",
        "sentinel2_footprint_ha": 4.5,  # an observed footprint
    }
    result = agent.run(candidate, category="industrial_land")
    assert result.success
    assert result.gdv is not None
    assert result.valuation_tier == "satellite_size_proxy"
    # Steps: KG (miss) → registry (miss) → sentinel (hit)
    assert len(result.steps) == 3
    assert result.steps[2].action == ReActAction.COMPUTE_SENTINEL


def test_react_loop_never_reaches_the_satellite_tier_without_an_observed_footprint(monkeypatch, agent):
    """No footprint on the candidate and no scene → the Sentinel step misses. A coordinate hash used to
    hit here and was reported as `satellite_size_proxy` evidence."""
    import src.agentic_layer.services.sentinel_fetcher as sentinel_fetcher

    class _NoScene:
        def fetch(self, **_kwargs):
            return None

    monkeypatch.setattr(sentinel_fetcher, "CachedSentinel2Fetcher", _NoScene)
    monkeypatch.setenv("REOS_H3_SENTINEL_SIZE_PROXY", "true")
    candidate = {"company_name": "Unknown Estate", "lat": 5.5, "lon": 102.0, "category": "industrial_land"}
    result = agent.run(candidate, category="industrial_land")
    assert result.valuation_tier != "satellite_size_proxy"
    sentinel_steps = [s for s in result.steps if s.action == ReActAction.COMPUTE_SENTINEL]
    assert sentinel_steps and sentinel_steps[0].observation.get("hit") is False


# ── Factor scaling fall-through (inert on land) ───────────────────────────────

def test_react_loop_falls_through_to_factor_scaling(agent):
    """Disabled Sentinel + unknown parcel → ends at the factor-scaling step.

    On land the factor-scaling fall-through is the legacy path, which
    only resolves for the retired legacy category; for land asset classes it
    reports ``not implemented`` so the loop ends at ``no_info_extracted`` (no
    legacy valuation reaches operator output)."""
    candidate = {
        "company_name": "Unknown Estate",
        "lat": 5.5, "lon": 102.0,
        "category": "industrial_land",
    }
    # Sentinel disabled by default → step 3 misses → fall-through
    result = agent.run(candidate, category="industrial_land")
    # The factor-scaling step is reached but is inert on land.
    assert any(s.action == ReActAction.APPLY_FACTOR for s in result.steps)
    assert result.valuation_tier == "no_info_extracted"
    assert result.gdv is None
    assert result.success is False


# ── Action cap ───────────────────────────────────────────────────────────────

def test_react_loop_respects_max_actions(agent):
    candidate = {
        "company_name": "Unknown Estate",
        "lat": 5.5, "lon": 102.0,
        "category": "industrial_land",
    }
    result = agent.run(candidate, category="industrial_land")
    # Sequence: KG (miss) → registry (miss) → sentinel-skipped/factor
    # The factor step always runs once at the end. Step count is bounded.
    assert len(result.steps) <= LandIntelReActAgent.MAX_ACTIONS + 1


# ── Unknown category ─────────────────────────────────────────────────────────

def test_react_loop_unknown_category_falls_through_failed(agent):
    candidate = {
        "company_name": "Random Op",
        "lat": 1.0, "lon": 100.0,
        "category": "textile_recycling",  # no specialist
    }
    result = agent.run(candidate, category="textile_recycling")
    assert result.success is False
    assert result.gdv is None
    assert result.valuation_tier == "no_info_extracted"


# ── Singleton ────────────────────────────────────────────────────────────────

def test_singleton():
    a = get_landintel_react_agent()
    b = get_landintel_react_agent()
    assert a is b
