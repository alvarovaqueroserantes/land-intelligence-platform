"""S4.5 — Country pack discovery agent tests (mocked tools)."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.agentic_layer.agents.country_pack_discovery_agent import (
    CountryPackDiscoveryAgent,
    DiscoveryAction,
    discovery_agent_enabled,
    get_country_pack_discovery_agent,
    reset_country_pack_discovery_agent_singleton,
)
from src.agentic_layer.agents.tools import (
    EuOpenDataTool,
    FaostatTool,
    OpenDataPortalsTool,
    WorldBankTool,
)


@pytest.fixture(autouse=True)
def _isolate():
    reset_country_pack_discovery_agent_singleton()
    yield
    reset_country_pack_discovery_agent_singleton()


@pytest.fixture
def mocked_agent() -> CountryPackDiscoveryAgent:
    return CountryPackDiscoveryAgent(
        faostat_tool=FaostatTool(fetch_impl=lambda **kw: {"v": 1}),
        world_bank_tool=WorldBankTool(fetch_impl=lambda **kw: {"v": 2}),
        portals_tool=OpenDataPortalsTool(fetch_impl=lambda **kw: {"datasets": []}),
        eu_tool=EuOpenDataTool(fetch_impl=lambda **kw: {"datasets": []}),
    )


@pytest.fixture
def cleanup_drafts():
    """Remove any draft pollution from the actual config dir after each test."""
    yield
    drafts_dir = (
        Path(__file__).resolve().parents[1]
        / "config" / "country_packs" / "_drafts"
    )
    for iso in ("BR", "ES", "XX", "TT", "ZZ"):
        path = drafts_dir / f"{iso}.yaml"
        if path.exists():
            path.unlink()


# ── Feature flag ──────────────────────────────────────────────────────────


def test_discovery_agent_disabled_by_default(monkeypatch):
    monkeypatch.delenv("REOS_S4_DISCOVERY_AGENT", raising=False)
    assert discovery_agent_enabled() is False


def test_discovery_agent_enabled_by_env(monkeypatch):
    monkeypatch.setenv("REOS_S4_DISCOVERY_AGENT", "true")
    assert discovery_agent_enabled() is True


# ── Invalid input ─────────────────────────────────────────────────────────


def test_invalid_iso2_returns_failure(mocked_agent):
    result = mocked_agent.discover(country_iso2="X")
    assert result.success is False
    assert "invalid_country_iso2" in result.warnings


def test_empty_iso2_returns_failure(mocked_agent):
    result = mocked_agent.discover(country_iso2="")
    assert not result.success


# ── Successful discover ──────────────────────────────────────────────────


def test_discover_brazil_writes_draft(mocked_agent, cleanup_drafts):
    result = mocked_agent.discover(
        country_iso2="BR", country_name="Brazil",
        country_iso3="BRA",
        categories=("industrial_land",),
        write_draft=True,
    )
    assert result.success
    assert result.draft_path is not None
    assert result.draft_path.exists()
    draft = yaml.safe_load(result.draft_path.read_text())
    assert draft["country_iso2"] == "BR"
    assert draft["country_name"] == "Brazil"
    assert draft["currency"]["iso"] == "BRL"          # default lookup
    assert draft["languages"]["primary"]["code"] == "pt"
    assert "industrial_land" in draft["categories"]
    # Land asset classes resolve to ISIC 6810 (real-estate activities) via
    # the land ISIC taxonomy.
    assert draft["categories"]["industrial_land"]["isic"] == "6810"


def test_discover_spain_uses_eu_tool(mocked_agent, cleanup_drafts):
    """ES is EU → discovery loop calls the EU Open Data tool."""
    result = mocked_agent.discover(
        country_iso2="ES", country_name="Spain",
        country_iso3="ESP",
        categories=("commercial_land",),
        write_draft=False,
    )
    # Expect at least one EU_OPEN_DATA step in the trace.
    actions = {step.action for step in result.steps}
    assert DiscoveryAction.EU_OPEN_DATA in actions


def test_discover_non_eu_skips_eu_tool(mocked_agent, cleanup_drafts):
    """VN is not EU → no EU_OPEN_DATA step."""
    result = mocked_agent.discover(
        country_iso2="VN", country_name="CountryB",
        country_iso3="VNM",
        categories=("commercial_land",),
        write_draft=False,
    )
    actions = {step.action for step in result.steps}
    assert DiscoveryAction.EU_OPEN_DATA not in actions


def test_synthesise_step_always_runs_last(mocked_agent, cleanup_drafts):
    result = mocked_agent.discover(
        country_iso2="VN", country_iso3="VNM",
        categories=("industrial_land",),
        write_draft=False,
    )
    assert result.steps[-1].action == DiscoveryAction.SYNTHESISE_PACK


def test_provenance_block_lists_every_tool_invocation(mocked_agent, cleanup_drafts):
    result = mocked_agent.discover(
        country_iso2="BR", country_iso3="BRA",
        categories=("industrial_land",), write_draft=True,
    )
    draft = yaml.safe_load(result.draft_path.read_text())
    prov = draft.get("_provenance") or {}
    assert "drafted_by" in prov
    assert "sources" in prov and len(prov["sources"]) >= 3
    # Every source must carry a fetch_status field.
    for s in prov["sources"]:
        assert "fetch_status" in s


def test_categories_carry_placeholder_factor_blocks(mocked_agent, cleanup_drafts):
    result = mocked_agent.discover(
        country_iso2="BR", country_iso3="BRA",
        categories=("industrial_land", "residential_land"),
        write_draft=True,
    )
    draft = yaml.safe_load(result.draft_path.read_text())
    for cat in ("industrial_land", "residential_land"):
        cat_block = draft["categories"][cat]
        assert "_TODO" in cat_block["valuation_factors"]
        assert "_TODO" in cat_block["default_operator_proxy"]
        assert "price_bounds" in cat_block
        assert cat_block["price_bounds"]["gdv_max"] > 0


# ── Singleton ─────────────────────────────────────────────────────────────


def test_singleton_returns_same_instance():
    a = get_country_pack_discovery_agent()
    b = get_country_pack_discovery_agent()
    assert a is b
