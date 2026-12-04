"""Country-neutral market sweep + global discovery coverage.

Locks:
1. The SE-Asia leak fix (Malay keyword / iProperty / cell-country stamp).
2. Global portal registry — NL/DE/US/IN/ZA all get country-specific portals.
3. Brave search uses registry portals, not hardcoded SE-Asia domains.
4. Fallback for unknown countries is graceful (no crash, generic query).

Hermetic: no network, no API keys — every external call is stubbed.
"""
from __future__ import annotations

import asyncio

from src.agentic_layer.agents.coordinate_enricher import (
    CoordinateEnrichmentAgent,
    _country_iso2_from_components,
)
from src.agentic_layer.agents.market_sweep import (
    MarketSweepAgent,
    _GLOBAL_PORTAL_REGISTRY,
    _LOCAL_LAND_QUERIES,
    _get_country_label,
)


def _run_sweep(country_iso2: str, monkeypatch) -> dict:
    agent = MarketSweepAgent()
    seen: dict = {"iproperty": 0, "propertyguru": [], "queries": []}

    async def _pg(country, district):
        seen["propertyguru"].append(country)
        return []

    async def _ip(district):
        seen["iproperty"] += 1
        return []

    async def _search(query, *, country_iso2="", asset_class=""):
        seen["queries"].append(query)
        return []

    monkeypatch.setattr(agent, "_scrape_propertyguru", _pg)
    monkeypatch.setattr(agent, "_scrape_iproperty", _ip)
    monkeypatch.setattr(agent, "_search_brave_tavily", _search)
    asyncio.run(
        agent.execute(
            {
                "country_iso2": country_iso2,
                "region_label": "Test Region",
                "asset_class": "residential_land",
            }
        )
    )
    return seen


def test_web_query_has_no_hardcoded_malay_keyword(monkeypatch):
    seen = _run_sweep("CN", monkeypatch)
    assert seen["queries"], "web search should run"
    q = seen["queries"][0].lower()
    assert "tanah untuk dijual" not in q, "Malay keyword must not bias non-Malay searches"
    assert "land for sale" in q
    assert "cn" in q  # the country token localises the query


def test_iproperty_only_scraped_for_countrya(monkeypatch):
    # China: iProperty (a CountryA-only portal) must be skipped.
    assert _run_sweep("CN", monkeypatch)["iproperty"] == 0
    # CountryA: iProperty is scraped.
    assert _run_sweep("MY", monkeypatch)["iproperty"] == 1


def test_country_iso2_from_components():
    comps = [
        {"long_name": "Example Region", "types": ["locality", "political"]},
        {"long_name": "CountryA", "short_name": "MY", "types": ["country", "political"]},
    ]
    assert _country_iso2_from_components(comps) == "MY"
    assert _country_iso2_from_components([]) is None
    assert _country_iso2_from_components([{"types": ["locality"]}]) is None


# ── Global portal registry ───────────────────────────────────────────────────


def test_global_registry_covers_major_markets():
    """Every major non-SE-Asia market must have portals in the registry."""
    required = {
        "NL": "pararius.nl",
        "DE": "immobilienscout24.de",
        "FR": "seloger.com",
        "ES": "idealista.com",
        "IT": "immobiliare.it",
        "US": "zillow.com",
        "IN": "99acres.com",
        "ZA": "property24.com",
        "AU": "realestate.com.au",
        "AE": "bayut.com",
        "BR": "vivareal.com.br",
        "CN": "fang.com",
        "JP": "suumo.jp",
    }
    for iso2, expected_domain in required.items():
        portals = _GLOBAL_PORTAL_REGISTRY.get(iso2, [])
        assert portals, f"No portals registered for {iso2}"
        assert any(expected_domain in p for p in portals), (
            f"{expected_domain} not in {iso2} portals: {portals}"
        )


def test_brave_query_uses_country_portals_not_se_asia(monkeypatch):
    """The Brave search for NL must use Dutch portals, NOT propertyguru.com.my — and never funda.nl,
    whose terms ban scraping and AI use."""
    agent = MarketSweepAgent()
    agent._brave_api_key = "fake_key"

    captured: list[str] = []

    async def _fake_call_with_budget(fn, *, provider="", **kw):
        import inspect
        if inspect.iscoroutinefunction(fn):
            pass
        # Capture the actual call by inspecting closures
        src = fn.__code__.co_consts if hasattr(fn, "__code__") else []
        # Simpler: call fn with a mock client that records the request
        raise Exception("stop_after_capture")

    # Instead of intercepting call_with_budget, inspect the Brave query directly
    brave_calls: list[dict] = []

    class _FakeResp:
        status_code = 200
        def json(self):
            return {"web": {"results": []}}

    async def _fake_get(url, *, headers=None, params=None, **kw):
        brave_calls.append({"url": url, "params": params or {}})
        return _FakeResp()

    class _FakeClient:
        async def get(self, url, **kw):
            return await _fake_get(url, **kw)
        async def post(self, *a, **kw):
            return _FakeResp()
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass

    monkeypatch.setattr(agent, "_http_client", _FakeClient())
    monkeypatch.setattr(agent, "_tavily_api_key", None)

    async def _no_enhanced(*a, **kw):
        return []

    monkeypatch.setattr(agent, "_search_land_listings_enhanced", _no_enhanced)

    import asyncio
    asyncio.run(agent._search_brave_tavily(
        "land for sale NL Netherlands",
        country_iso2="NL",
        asset_class="residential_land",
    ))

    assert brave_calls, "Brave was not called"
    query_str = brave_calls[0]["params"].get("q", "")
    assert "pararius.nl" in query_str, f"Expected a Dutch portal in Brave query, got: {query_str}"
    assert "funda.nl" not in query_str, f"ToS-blocked portal must not appear in NL Brave query: {query_str}"
    assert "propertyguru.com.my" not in query_str, (
        f"SE-Asia portal must not appear in NL Brave query: {query_str}"
    )
    assert "iproperty.com.my" not in query_str, (
        f"SE-Asia portal must not appear in NL Brave query: {query_str}"
    )


def test_unknown_country_brave_query_falls_back_gracefully(monkeypatch):
    """An unknown ISO-2 must produce a generic query, not crash."""
    agent = MarketSweepAgent()
    agent._brave_api_key = "fake_key"

    brave_calls: list[dict] = []

    class _FakeResp:
        status_code = 200
        def json(self):
            return {"web": {"results": []}}

    class _FakeClient:
        async def get(self, url, *, headers=None, params=None, **kw):
            brave_calls.append(params or {})
            return _FakeResp()
        async def post(self, *a, **kw): return _FakeResp()

    monkeypatch.setattr(agent, "_http_client", _FakeClient())
    monkeypatch.setattr(agent, "_tavily_api_key", None)

    async def _no_enhanced(*a, **kw):
        return []

    monkeypatch.setattr(agent, "_search_land_listings_enhanced", _no_enhanced)

    import asyncio
    asyncio.run(agent._search_brave_tavily(
        "land for sale ZZ",
        country_iso2="ZZ",
        asset_class="residential_land",
    ))
    # Should not crash; if Brave ran, query must not contain SE-Asia portals
    for call in brave_calls:
        q = call.get("q", "")
        assert "propertyguru.com.my" not in q
        assert "iproperty.com.my" not in q


def test_country_labels_cover_major_markets():
    """Human-readable labels must be returned for common markets."""
    assert _get_country_label("NL") == "Netherlands"
    assert _get_country_label("DE") == "Germany"
    assert _get_country_label("US") == "United States"
    assert _get_country_label("ZA") == "South Africa"
    assert _get_country_label("JP") == "Japan"
    assert _get_country_label("AU") == "Australia"
    # Unknown code falls back to the code itself (not empty / not an error)
    assert _get_country_label("ZZ") == "ZZ"


def test_local_land_queries_cover_major_languages():
    """Key non-English markets must have a native-language land query."""
    assert "NL" in _LOCAL_LAND_QUERIES   # Dutch
    assert "DE" in _LOCAL_LAND_QUERIES   # German
    assert "FR" in _LOCAL_LAND_QUERIES   # French
    assert "ES" in _LOCAL_LAND_QUERIES   # Spanish
    assert "CN" in _LOCAL_LAND_QUERIES   # Chinese
    assert "JP" in _LOCAL_LAND_QUERIES   # Japanese
    assert "TR" in _LOCAL_LAND_QUERIES   # Turkish
    assert "BR" in _LOCAL_LAND_QUERIES   # Portuguese (Brazil)
    # Values must be non-empty
    for iso2, query in _LOCAL_LAND_QUERIES.items():
        assert query.strip(), f"Empty local query for {iso2}"


def test_geocoded_country_overrides_cell_country(monkeypatch):
    """A CountryA listing discovered while walking a China cell must persist as
    country=MY — the parcel's country follows its resolved location."""
    agent = CoordinateEnrichmentAgent()

    async def _fake_extract(c):
        return "Jalan Test, Example Region, Region C"

    async def _fake_geocode(address):
        return 3.82, 20.3672, "MY"  # real CountryA coords + authoritative country

    monkeypatch.setattr(agent, "_extract_address_from_listing", _fake_extract)
    monkeypatch.setattr(agent, "_google_geocode", _fake_geocode)

    cand = {"title": "Residential land", "country_iso2": "CN", "area_sqm": 1000.0}
    result = asyncio.run(agent.execute({"land_candidates": [cand]}))
    out = result["land_candidates"][0]
    assert out["country_iso2"] == "MY", "geocoded country must override the cell country"
    assert out["geocode_source"] == "google_geocoding"
    assert out["latitude"] == 3.82 and out["longitude"] == 20.3672
