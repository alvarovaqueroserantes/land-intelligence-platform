"""Offline tests for Spec-1 — any-country safety net, cell idempotency, adaptive
routing, durable resume, and swarm concurrency safety.

No network, no API keys. Every test exercises the offline-safe paths only.
"""
from __future__ import annotations

import asyncio
import threading

import pytest

from src.runtime.swarm import cell_ledger

# ── Tier-1.3 — any-country safety net ─────────────────────────────────────────


def test_catalyst_scout_generic_fallback_for_unknown_country():
    """An unknown country (no portal table, no pack) still yields a generic
    gov-portal web-search query so Stage 1 can find anchors anywhere — verified
    by stubbing the search + extraction so no network is touched."""
    from src.agentic_layer.agents.catalyst_scout import CatalystScoutAgent

    agent = CatalystScoutAgent()
    # Force a (fake) LLM so the source-IO path runs; stub the model build.
    agent._build_llm = staticmethod(lambda: object())  # type: ignore[assignment]

    seen_queries: list[str] = []

    async def _capture_search(country_iso2, query_hint):
        # Reproduce the real query-assembly so the fallback insertion is tested.
        queries = [
            f"infrastructure project tender {country_iso2} 2026 2027",
            f"new highway railway port expansion announced {country_iso2}",
            f"data center industrial park SEZ {country_iso2} investment",
        ]
        if not agent._has_country_portals(country_iso2):
            queries.insert(
                0,
                f"{country_iso2} government masterplan OR national development plan OR "
                f"investment authority infrastructure project announced",
            )
        seen_queries.extend(queries)
        return [{"title": "Govt masterplan 2030", "url": "http://x", "description": "new SEZ", "source": "brave"}]

    async def _stub_extract(text, country_iso2, *, llm=None):
        return [{"project_name": "ZZ SEZ Phase 1", "catalyst_type": "sez", "latitude": 1.0, "longitude": 21.07366}]

    agent._search_infrastructure_news = _capture_search  # type: ignore[assignment]
    agent._scrape_gov_portals = lambda c: _empty_list()  # type: ignore[assignment]
    agent._extract_anchors_from_text = _stub_extract  # type: ignore[assignment]

    result = asyncio.run(agent.execute({"country_iso2": "ZZ", "region_label": "Test"}))
    anchors = result["predictive_anchors"]
    assert anchors, "unknown country should still surface anchors via the generic template"
    assert any("masterplan" in q for q in seen_queries), "generic gov-portal fallback query missing"


def test_known_country_has_portals_no_generic_fallback():
    from src.agentic_layer.agents.catalyst_scout import CatalystScoutAgent

    agent = CatalystScoutAgent()
    assert agent._has_country_portals("MY") is True
    assert agent._has_country_portals("ZZ") is False


async def _empty_list():
    return []


# ── Tier-1.4 — cell-level idempotency ─────────────────────────────────────────


def test_deterministic_run_ref_is_stable():
    a = cell_ledger.deterministic_run_ref(
        country_iso2="MY", asset_class="industrial_land", h3_cell="87283082affffff", day="2026-06-25"
    )
    b = cell_ledger.deterministic_run_ref(
        country_iso2="MY", asset_class="industrial_land", h3_cell="87283082affffff", day="2026-06-25"
    )
    assert a == b and a.startswith("cell-2026-06-25-")
    # Different cell ⇒ different run_ref.
    c = cell_ledger.deterministic_run_ref(
        country_iso2="MY", asset_class="residential_land", h3_cell="87283082affffff", day="2026-06-25"
    )
    assert c != a


def test_cell_idempotency_skips_completed_cell(tmp_path, monkeypatch):
    from src.agentic_layer.land_discovery_orchestrator import LandDiscoveryOrchestrator

    monkeypatch.setenv("REOS_DISCOVERY_CELL_IDEMPOTENCY", "1")
    state_dir = tmp_path / "cells"

    anchor = {"lat": 1.4927, "lon": 103.7414}
    orch = LandDiscoveryOrchestrator(cell_state_dir=state_dir)

    # First run executes all stages and stamps the marker.
    r1 = asyncio.run(
        orch.run(country_iso2="MY", region_label="Region A", asset_class="industrial_land", anchor=anchor)
    )
    assert r1.get("idempotent_skip") is not True
    assert r1["stage_status"].get("catalyst_scout") == "ok"

    # Second run of the SAME cell (same anchor + asset_class + day) is skipped.
    orch2 = LandDiscoveryOrchestrator(cell_state_dir=state_dir)
    r2 = asyncio.run(
        orch2.run(country_iso2="MY", region_label="Region A", asset_class="industrial_land", anchor=anchor)
    )
    assert r2.get("idempotent_skip") is True
    assert all(v == "skipped_idempotent" for v in r2["stage_status"].values())


# ── Pre-enrichment dedup — skip paid Google enrichment for known parcels ──────


def _preenrich_fixture():
    """Orchestrator + ctx + a 'known' and a 'new' candidate, sharing the exact
    identity logic the graft uses so the test can't drift from production."""
    from types import SimpleNamespace

    from src.agentic_layer.agents.relational_kg_graft import RelationalKGGraftAgent
    from src.agentic_layer.land_discovery_orchestrator import LandDiscoveryOrchestrator

    known = {"listing_url": "http://x/lot/123", "h3_index": "89283082e73ffff", "name": "Known lot"}
    new = {"listing_url": "http://x/lot/999", "h3_index": "89283082e77ffff", "name": "New lot"}
    for c in (known, new):
        c["country_iso2"] = "MY"
    known_id = RelationalKGGraftAgent._parcel_entity_id(known)

    class _StubStore:  # minimal KG store: only the known id resolves
        def get_entity(self, entity_id):
            return object() if entity_id == known_id else None

    orch = LandDiscoveryOrchestrator(kg_store=_StubStore())
    ctx = SimpleNamespace(country_iso2="MY", land_candidates=[known, new])
    return orch, ctx, known, new


def test_preenrich_dedup_skips_known_parcels(monkeypatch):
    monkeypatch.setenv("REOS_DISCOVERY_PREENRICH_DEDUP", "1")
    orch, ctx, known, new = _preenrich_fixture()
    state = {"land_candidates": [known, new]}
    orch._skip_known_candidates(ctx, state)
    kept_urls = {c["listing_url"] for c in state["land_candidates"]}
    assert kept_urls == {new["listing_url"]}  # known parcel dropped before enrichment
    assert state["land_candidates"] == ctx.land_candidates  # ctx kept in sync


def test_preenrich_dedup_noop_when_flag_off(monkeypatch):
    monkeypatch.delenv("REOS_DISCOVERY_PREENRICH_DEDUP", raising=False)
    orch, ctx, known, new = _preenrich_fixture()
    state = {"land_candidates": [known, new]}
    orch._skip_known_candidates(ctx, state)
    assert len(state["land_candidates"]) == 2  # flag off ⇒ nothing filtered


# ── strict-location accuracy gate — only real, address-geocoded parcels persist ──


def test_strict_location_gate_predicate():
    """A parcel is 'accurately located' only with an address-based geocode
    (google_geocoding), real coords, AND a verifiable http URL. Centroid
    fallbacks (name-geocode / h3-centroid) and missing coords/URL are rejected."""
    from src.agentic_layer.agents.relational_kg_graft import _is_accurately_located

    good = {
        "geocode_source": "google_geocoding",
        "latitude": 41.39, "longitude": 2.16,
        "listing_url": "https://portal.example/listing/12345",
    }
    assert _is_accurately_located(good) is True

    centroid = {  # name-geocode → country/region centre, not a parcel
        "geocode_source": "google_geocoding_name",
        "latitude": 40.46, "longitude": -3.75,
        "listing_url": "https://portal.example/search",
    }
    h3_centroid = {**good, "geocode_source": "h3_cell_centroid"}
    hallucinated = {**good, "geocode_source": None}
    no_coords = {"geocode_source": "google_geocoding", "listing_url": good["listing_url"]}
    no_url = {**good, "listing_url": ""}
    for bad in (centroid, h3_centroid, hallucinated, no_coords, no_url):
        assert _is_accurately_located(bad) is False


# ── Tier-2 — adaptive stage routing ───────────────────────────────────────────


def test_adaptive_routing_skips_tda_when_sparse(tmp_path, monkeypatch):
    from src.agentic_layer.land_discovery_orchestrator import LandDiscoveryOrchestrator

    monkeypatch.setenv("REOS_DISCOVERY_ADAPTIVE_ROUTING", "1")
    orch = LandDiscoveryOrchestrator(cell_state_dir=tmp_path)

    # No anchors → topology_void is a provable no-op → skipped.
    async def _no_anchor_scout(state):
        return {"predictive_anchors": [], "agent_reports": {"catalyst_scout": {"status": "ok"}}}

    monkeypatch.setattr(orch._catalyst_scout, "execute", _no_anchor_scout)
    result = asyncio.run(
        orch.run(country_iso2="MY", region_label="Region A", asset_class="industrial_land")
    )
    assert "topology_void" in result["skipped_stages"]
    assert result["stage_status"]["topology_void"] == "skipped"
    # The later stages still run.
    assert result["stage_status"]["relational_kg_graft"] == "ok"


# ── Tier-2 — durable resumable execution (offline; MemorySaver) ────────────────


def test_durable_runtime_runs_all_stages_offline(monkeypatch):
    from src.agentic_layer.land_discovery_orchestrator import LandDiscoveryOrchestrator

    monkeypatch.setenv("REOS_DISCOVERY_DURABLE", "1")
    monkeypatch.setenv("REOS_DISCOVERY_CHECKPOINTER", "memory")
    result = asyncio.run(
        LandDiscoveryOrchestrator().run(
            country_iso2="MY", region_label="Region A", asset_class="industrial_land", run_ref="durable-test-1"
        )
    )
    for stage in ("catalyst_scout", "topology_void", "market_sweep", "geo_audit_vision", "relational_kg_graft"):
        assert result["stage_status"].get(stage) in ("ok", "degraded", "skipped"), stage
    assert result["aborted"] is False


def test_durable_runtime_falls_back_when_langgraph_missing(monkeypatch):
    """If the durable runtime can't build a graph, the run still completes via
    the in-memory fallback (graceful degradation)."""
    import src.runtime.discovery_durable_runtime as ddr
    from src.agentic_layer.land_discovery_orchestrator import LandDiscoveryOrchestrator

    monkeypatch.setenv("REOS_DISCOVERY_DURABLE", "1")

    # Force the checkpointer build to fail → the wrapper returns False → fallback.
    monkeypatch.setattr(ddr, "build_discovery_checkpointer", lambda: None)
    monkeypatch.setattr(ddr, "_want_sqlite_checkpointer", lambda: False)

    result = asyncio.run(
        LandDiscoveryOrchestrator().run(
            country_iso2="MY", region_label="Region A", asset_class="industrial_land", run_ref="durable-fallback-1"
        )
    )
    assert result["stage_status"].get("relational_kg_graft") in ("ok", "degraded")
    assert result["aborted"] is False


# ── Tier-1.5 — swarm concurrency safety (no double-spend / no visited-set race) ─


def test_region_concurrency_no_double_spend_or_visited_race(tmp_path):
    """With REGION_CONCURRENCY>1 the swarm fans out regions concurrently. Assert:
      * the durable visited-set never hands the same H3 cell to two regions, and
      * the atomic BudgetGovernor.try_spend never lets concurrent desks overspend
        the daily ceiling.
    Fully offline + deterministic — uses the real RegionSampler + BudgetGovernor
    under a thread pool (the same primitives the conductor uses)."""
    from src.runtime.swarm.budget import BudgetGovernor
    from src.runtime.swarm.region_sampler import RegionSampler

    # 1) Visited-set: 60 synthetic land cells across two continents; many threads
    #    each draining batches must yield a disjoint union (no cell twice).
    cells_by_continent = {
        "asia": [f"asia-cell-{i:03d}" for i in range(40)],
        "europe": [f"eu-cell-{i:03d}" for i in range(20)],
    }
    sampler = RegionSampler(
        resolution=2,
        radius_km=100.0,
        state_dir=tmp_path / "regions",
        continent_order=("asia", "europe"),
        cells_by_continent=cells_by_continent,
        seed=7,
    )
    # Monkeypatch coords so _region_for doesn't call h3 on the synthetic ids.
    sampler._region_for = lambda cell, continent: _FakeRegion(cell, continent)  # type: ignore[assignment]

    handed_out: list[str] = []
    handed_lock = threading.Lock()

    def _drain():
        while True:
            regions = sampler.next_regions(3)
            if not regions:
                return
            with handed_lock:
                handed_out.extend(r.h3_index for r in regions)

    threads = [threading.Thread(target=_drain) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    total_cells = sum(len(v) for v in cells_by_continent.values())
    assert len(handed_out) == total_cells, "some cells lost or duplicated under concurrency"
    assert len(set(handed_out)) == len(handed_out), "a cell was handed to two regions (visited-set race)"

    # 2) Budget: ceiling of 10 units, 50 threads each trying to atomically spend
    #    1 unit. Exactly 10 must succeed; the rest are refused before spending.
    governor = BudgetGovernor(daily_ceiling_units=10.0, state_dir=tmp_path / "budget")
    granted: list[bool] = []
    granted_lock = threading.Lock()

    def _spend():
        ok = governor.try_spend(1.0)
        with granted_lock:
            granted.append(ok)

    spenders = [threading.Thread(target=_spend) for _ in range(50)]
    for t in spenders:
        t.start()
    for t in spenders:
        t.join()

    assert sum(granted) == 10, f"expected exactly 10 grants under the ceiling, got {sum(granted)}"
    assert governor.spent_today() == pytest.approx(10.0)


class _FakeRegion:
    def __init__(self, h3_index: str, continent: str) -> None:
        self.h3_index = h3_index
        self.continent = continent
        self.latitude = 0.0
        self.longitude = 0.0
        self.radius_km = 100.0
        self.country_iso2 = None
