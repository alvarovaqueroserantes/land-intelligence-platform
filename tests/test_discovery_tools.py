"""S4.4 — Discovery tools smoke tests (mocked HTTP)."""
from __future__ import annotations

import pytest

from src.agentic_layer.agents.tools import (
    EuOpenDataTool,
    FaostatTool,
    IsicSubtreeTool,
    OpenDataPortalsTool,
    WorldBankTool,
)


@pytest.fixture(autouse=True)
def _isolate_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("REOS_DISCOVERY_TOOLS_CACHE_DIR", str(tmp_path / "cache"))
    yield


# ── ISIC tool ──────────────────────────────────────────────────────────────


def test_isic_tool_resolves_land_asset_class():
    r = IsicSubtreeTool().lookup(internal_category="industrial_land")
    assert r.fetch_status == "ok"
    assert r.payload["primary_isic_code"] == "6810"
    assert r.payload["parent_section"] == "L"


def test_isic_tool_unknown_category():
    r = IsicSubtreeTool().lookup(internal_category="nonsense")
    assert r.fetch_status == "no_match"


def test_isic_tool_empty_category():
    r = IsicSubtreeTool().lookup(internal_category="")
    assert r.fetch_status == "error"


# ── FAOSTAT tool ──────────────────────────────────────────────────────────


def test_faostat_invalid_country_iso():
    r = FaostatTool().lookup(country_iso3="MY", internal_category="agro_industrial")  # 2-letter, wrong
    assert r.fetch_status == "error"


def test_faostat_no_mapping_for_category():
    r = FaostatTool().lookup(country_iso3="MYS", internal_category="industrial_land")
    assert r.fetch_status == "no_match"


def test_faostat_without_fetch_impl_skips():
    r = FaostatTool().lookup(country_iso3="MYS", internal_category="agro_industrial")
    assert r.fetch_status == "skipped_disabled"


def test_faostat_with_fetch_impl_returns_payload():
    def fake(**kw):
        return {"value_t": 19000000, "year": 2023}
    r = FaostatTool(fetch_impl=fake).lookup(country_iso3="MYS", internal_category="agro_industrial")
    assert r.fetch_status == "ok"
    assert r.payload["value_t"] == 19000000


def test_faostat_caches_response_across_calls():
    calls = {"n": 0}
    def fake(**kw):
        calls["n"] += 1
        return {"value_t": 1234}
    tool = FaostatTool(fetch_impl=fake)
    tool.lookup(country_iso3="MYS", internal_category="agro_industrial")
    r2 = tool.lookup(country_iso3="MYS", internal_category="agro_industrial")
    assert calls["n"] == 1
    assert r2.cache_hit is True


# ── World Bank tool ────────────────────────────────────────────────────────


def test_world_bank_invalid_country():
    r = WorldBankTool().lookup(country_iso2="MYS", internal_category="agro_industrial")
    assert r.fetch_status == "error"


def test_world_bank_no_mapping_for_unknown_category():
    r = WorldBankTool().lookup(country_iso2="MY", internal_category="unknown_xyz")
    assert r.fetch_status == "no_match"


def test_world_bank_with_fetch_impl():
    r = WorldBankTool(fetch_impl=lambda **kw: {"v": 1}).lookup(
        country_iso2="MY", internal_category="industrial_land",
    )
    assert r.fetch_status == "ok"


# ── Open Data Portals ─────────────────────────────────────────────────────


def test_open_data_portals_no_portal_for_unknown_country():
    r = OpenDataPortalsTool().lookup(country_iso2="ZZ", keywords=["prime land"])
    assert r.fetch_status == "no_match"
    assert "opendata_inception_url" in r.payload   # fallback hint


def test_open_data_portals_skipped_without_impl():
    r = OpenDataPortalsTool().lookup(country_iso2="MY", keywords=["prime land"])
    assert r.fetch_status == "skipped_disabled"


# ── EU Open Data ──────────────────────────────────────────────────────────


def test_eu_open_data_eligibility():
    assert EuOpenDataTool.is_eligible("ES")
    assert EuOpenDataTool.is_eligible("DE")
    assert EuOpenDataTool.is_eligible("NO")    # EEA
    assert not EuOpenDataTool.is_eligible("MY")
    assert not EuOpenDataTool.is_eligible("US")
    assert not EuOpenDataTool.is_eligible("BR")


def test_eu_open_data_non_member_returns_no_match():
    r = EuOpenDataTool().lookup(country_iso2="MY", keywords=["palm"])
    assert r.fetch_status == "no_match"


def test_eu_open_data_member_skipped_without_impl():
    r = EuOpenDataTool().lookup(country_iso2="ES", keywords=["olive oil"])
    assert r.fetch_status == "skipped_disabled"


# ── Shared cache behavior ─────────────────────────────────────────────────


def test_each_tool_id_is_unique():
    ids = {
        IsicSubtreeTool().tool_id,
        FaostatTool().tool_id,
        WorldBankTool().tool_id,
        OpenDataPortalsTool().tool_id,
        EuOpenDataTool().tool_id,
    }
    assert len(ids) == 5
