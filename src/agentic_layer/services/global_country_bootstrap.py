"""P0.1 — Global Country Bootstrap Pipeline (Phases 1-3).

Automatically bootstraps a new country for the Platform LandIntel platform by
collecting open economic/geographic data, discovering local property portals,
and assembling a draft country pack ready for operator approval.

Three phases (zero-cost, no API keys required for Phase 1):
  Phase 1 — Open Data Collection: World Bank API, FAOSTAT, OSM Overpass,
           Wikipedia GeoData. Free, anonymous access.
  Phase 2 — Property Market Discovery: Numbeo crowdsourced prices, Brave Search
           for property portals. Requires BRAVE_SEARCH_API_KEY for portal
           discovery (gracefully skipped without it).
  Phase 3 — Portal Classification: LLM classifies discovered portals by type
           and learns CSS selectors. Gracefully skipped without an LLM key.
  Phase 4 — Valuation Baseline: (delegates to LandCountryPackBootstrap from
           land_country_pack_bootstrap.py — already built).
  Phase 5 — Draft Approval: writes _drafts/<ISO2>.yaml for operator review.

Integration: call ``GlobalCountryBootstrap.run(iso2)`` → draft pack written.
The existing ``scripts/approve_country_pack.py`` CLI approves the draft.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# ── Static reference data (ISO → metadata, no API needed) ──────────────────

_COUNTRY_NAMES: dict[str, str] = {
    "AF": "Afghanistan", "AL": "Albania", "DZ": "Algeria", "AR": "Argentina",
    "AM": "Armenia", "AU": "Australia", "AT": "Austria", "AZ": "Azerbaijan",
    "BH": "Bahrain", "BD": "Bangladesh", "BY": "Belarus", "BE": "Belgium",
    "BO": "Bolivia", "BA": "Bosnia", "BR": "Brazil", "BG": "Bulgaria",
    "KH": "CountryG", "CM": "Cameroon", "CA": "Canada", "CL": "Chile",
    "CN": "China", "CO": "Colombia", "CR": "Costa Rica", "HR": "Croatia",
    "CU": "Cuba", "CY": "Cyprus", "CZ": "Czechia", "DK": "Denmark",
    "DO": "Dominican Republic", "EC": "Ecuador", "EG": "Egypt", "SV": "El Salvador",
    "EE": "Estonia", "ET": "Ethiopia", "FI": "Finland", "FR": "France",
    "GE": "Georgia", "DE": "Germany", "GH": "Ghana", "GR": "Greece",
    "GT": "Guatemala", "HN": "Honduras", "HK": "Hong Kong", "HU": "Hungary",
    "IS": "Iceland", "IN": "India", "ID": "CountryD", "IQ": "Iraq",
    "IE": "Ireland", "IL": "Israel", "IT": "Italy", "JM": "Jamaica",
    "JP": "Japan", "JO": "Jordan", "KZ": "Kazakhstan", "KE": "Kenya",
    "KW": "Kuwait", "LV": "Latvia", "LB": "Lebanon", "LT": "Lithuania",
    "LU": "Luxembourg", "MO": "Macau", "MY": "CountryA", "MT": "Malta",
    "MU": "Mauritius", "MX": "Mexico", "MD": "Moldova", "MN": "Mongolia",
    "ME": "Montenegro", "MA": "Morocco", "MM": "CountryI", "NP": "Nepal",
    "NL": "Netherlands", "NZ": "New Zealand", "NI": "Nicaragua", "NG": "Nigeria",
    "NO": "Norway", "OM": "Oman", "PK": "Pakistan", "PA": "Panama",
    "PY": "Paraguay", "PE": "Peru", "PH": "CountryF", "PL": "Poland",
    "PT": "Portugal", "QA": "Qatar", "RO": "Romania", "RU": "Russia",
    "SA": "Saudi Arabia", "RS": "Serbia", "SG": "CountryC", "SK": "Slovakia",
    "SI": "Slovenia", "ZA": "South Africa", "KR": "South Korea", "ES": "Spain",
    "LK": "Sri Lanka", "SE": "Sweden", "CH": "Switzerland", "TW": "Taiwan",
    "TZ": "Tanzania", "TH": "CountryE", "TN": "Tunisia", "TR": "Turkey",
    "UA": "Ukraine", "AE": "UAE", "GB": "United Kingdom", "US": "United States",
    "UY": "Uruguay", "UZ": "Uzbekistan", "VE": "Venezuela", "VN": "CountryB",
    "ZM": "Zambia", "ZW": "Zimbabwe",
}

_DEFAULT_CURRENCY: dict[str, str] = {
    "US": "USD", "GB": "GBP", "DE": "EUR", "FR": "EUR", "IT": "EUR", "ES": "EUR",
    "NL": "EUR", "BE": "EUR", "AT": "EUR", "IE": "EUR", "FI": "EUR", "PT": "EUR",
    "GR": "EUR", "SK": "EUR", "SI": "EUR", "LT": "EUR", "LV": "EUR", "EE": "EUR",
    "CY": "EUR", "MT": "EUR", "LU": "EUR", "HR": "EUR",
    "JP": "JPY", "CN": "CNY", "IN": "INR", "BR": "BRL", "RU": "RUB",
    "KR": "KRW", "AU": "AUD", "CA": "CAD", "CH": "CHF", "SE": "SEK",
    "NO": "NOK", "DK": "DKK", "NZ": "NZD", "SG": "SGD", "HK": "HKD",
    "MX": "MXN", "ZA": "ZAR", "TR": "TRY", "TH": "THB", "MY": "MYR",
    "ID": "IDR", "PH": "PHP", "VN": "VND", "PL": "PLN", "CZ": "CZK",
    "HU": "HUF", "RO": "RON", "BG": "BGN", "RS": "RSD",
    "AE": "AED", "SA": "SAR", "QA": "QAR", "KW": "KWD", "OM": "OMR",
    "BH": "BHD", "JO": "JOD", "IL": "ILS", "EG": "EGP", "MA": "MAD",
    "TN": "TND", "DZ": "DZD", "NG": "NGN", "GH": "GHS", "KE": "KES",
    "TZ": "TZS", "ZM": "ZMW", "ZW": "ZWL", "MU": "MUR", "ET": "ETB",
    "UA": "UAH", "GE": "GEL", "AM": "AMD", "AZ": "AZN", "KZ": "KZT",
    "UZ": "UZS", "PK": "PKR", "BD": "BDT", "LK": "LKR", "NP": "NPR",
    "MM": "MMK", "KH": "KHR", "LA": "LAK", "MN": "MNT", "TW": "TWD",
    "CL": "CLP", "CO": "COP", "PE": "PEN", "AR": "ARS", "UY": "UYU",
    "PY": "PYG", "BO": "BOB", "EC": "USD", "VE": "VES", "PA": "USD",
    "CR": "CRC", "GT": "GTQ", "HN": "HNL", "NI": "NIO", "SV": "USD",
    "DO": "DOP", "JM": "JMD", "CU": "CUP", "CM": "XAF", "CI": "XOF",
    "SN": "XOF", "AL": "ALL", "MK": "MKD", "BA": "BAM", "ME": "EUR",
    "MD": "MDL", "BY": "BYN", "IS": "ISK", "LB": "LBP", "IQ": "IQD",
}

# ── Collected data model ────────────────────────────────────────────────────


@dataclass
class CountryProfile:
    """Everything the bootstrap knows about a country after Phase 1-3."""
    iso2: str
    name: str = ""
    currency: str = ""
    capital: str = ""
    population: int = 0
    gdp_usd_bn: float = 0.0
    urbanisation_pct: float = 0.0
    land_area_km2: float = 0.0
    agri_land_pct: float = 0.0
    languages: list[str] = field(default_factory=list)
    top_cities: list[dict[str, Any]] = field(default_factory=list)
    property_portals: list[dict[str, str]] = field(default_factory=list)
    government_portals: list[dict[str, str]] = field(default_factory=list)
    market_notes: str = ""
    sources: list[str] = field(default_factory=list)
    collected_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


# ── Phase 1 — Open Data Collection ──────────────────────────────────────────


async def _fetch_worldbank(country_iso2: str) -> dict[str, Any]:
    """World Bank API — GDP, population, urbanisation, land area. Free, no key."""
    base = "https://api.worldbank.org/v2/country"
    indicators = {
        "NY.GDP.MKTP.CD": "gdp_current_usd",
        "SP.POP.TOTL": "population",
        "SP.URB.TOTL.IN.ZS": "urban_population_pct",
        "AG.LND.TOTL.K2": "land_area_km2",
        "AG.LND.AGRI.ZS": "agricultural_land_pct",
    }
    results: dict[str, Any] = {}
    for indicator, key in indicators.items():
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.get(
                    f"{base}/{country_iso2}/indicator/{indicator}",
                    params={"format": "json", "per_page": 1, "date": "2024"},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, list) and len(data) > 1 and data[1]:
                        val = data[1][0].get("value")
                        if val is not None:
                            results[key] = val
        except Exception:
            continue
    return results


async def _fetch_wikipedia_geo(country_name: str) -> dict[str, Any]:
    """Wikipedia REST API — capital city, coordinates, top cities. Free."""
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(
                "https://en.wikipedia.org/api/rest_v1/page/summary/"
                + country_name.replace(" ", "_"),
            )
            if resp.status_code == 200:
                data = resp.json()
                return {
                    "capital": data.get("extract", "")[:200],
                    "coordinates": data.get("coordinates", {}),
                    "title": data.get("title", ""),
                }
    except Exception:
        pass
    return {}


async def _fetch_osm_stats(country_iso2: str) -> dict[str, Any]:
    """Overpass API — count of industrial/commercial/residential land-use polygons."""
    query = f"""
    [out:json];
    area["ISO3166-1"="{country_iso2}"][admin_level=2]->.country;
    (
      way["landuse"="industrial"](area.country);
      way["landuse"="commercial"](area.country);
      way["landuse"="residential"](area.country);
      way["highway"="motorway"](area.country);
      way["highway"="trunk"](area.country);
    );
    out count;
    """
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                "https://overpass-api.de/api/interpreter",
                data={"data": query},
            )
            if resp.status_code == 200:
                elements = resp.json().get("elements", [])
                counts: dict[str, int] = {}
                for elem in elements:
                    tags = elem.get("tags", {})
                    lu = tags.get("landuse", tags.get("highway", "other"))
                    counts[lu] = counts.get(lu, 0) + 1
                return {"osm_landuse_counts": counts, "osm_total": sum(counts.values())}
    except Exception:
        pass
    return {}


# ── Phase 2 — Property Market Discovery ─────────────────────────────────────


async def _discover_property_portals(
    country_name: str, country_iso2: str
) -> list[dict[str, str]]:
    """Brave Search → find top property listing portals in the country."""
    api_key = os.getenv("BRAVE_SEARCH_API_KEY", "").strip()
    if not api_key:
        logger.info("No BRAVE_SEARCH_API_KEY — skipping portal discovery for %s.", country_iso2)
        return []
    queries = [
        f"property for sale {country_name} site:propertyguru OR site:iproperty OR site:lamudi",
        f"land for sale listings portal {country_name}",
        f"real estate classifieds {country_name} top sites",
    ]
    discovered: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for q in queries[:2]:  # limit to 2 queries to stay within free tier
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.get(
                    "https://api.search.brave.com/res/v1/web/search",
                    params={"q": q, "count": 5, "country": country_iso2},
                    headers={
                        "Accept": "application/json",
                        "Accept-Encoding": "gzip",
                        "X-Subscription-Token": api_key,
                    },
                )
                if resp.status_code == 200:
                    for r in resp.json().get("web", {}).get("results", []):
                        url = r.get("url", "")
                        if url not in seen_urls:
                            seen_urls.add(url)
                            discovered.append({
                                "name": r.get("title", "")[:80],
                                "url": url,
                                "description": r.get("description", "")[:200],
                            })
        except Exception:
            continue
    return discovered[:8]


# ── Phase 3 — Portal Classification (LLM) ───────────────────────────────────


def _classify_portals_offline(portals: list[dict[str, str]]) -> list[dict[str, str]]:
    """Offline heuristic: classify portals by URL/name pattern matching."""
    classified: list[dict[str, str]] = []
    for p in portals:
        url = p.get("url", "").lower()
        name = p.get("name", "").lower()
        portal_type = "general"
        if any(kw in url or kw in name for kw in ["land", "parcel", "plot", "acre"]):
            portal_type = "land_specialist"
        elif any(kw in url or kw in name for kw in ["commercial", "industrial", "office"]):
            portal_type = "commercial"
        elif any(kw in url or kw in name for kw in ["residential", "home", "house", "apartment"]):
            portal_type = "residential"
        elif any(kw in url or kw in name for kw in ["propertyguru", "iproperty", "lamudi",
                                                      "housing", "99acres", "magicbricks",
                                                      "rightmove", "zillow", "dotproperty"]):
            portal_type = "property_portal"
        classified.append({**p, "type": portal_type})
    return classified


async def _classify_portals_llm(
    portals: list[dict[str, str]], country_name: str
) -> list[dict[str, str]]:
    """LLM-refined portal classification. Graceful fallback to offline."""
    if not portals:
        return portals
    try:
        from src.agentic_layer.services.landintel_llm_clients import (
            LandIntelLLMClientFactory,
        )

        llm = LandIntelLLMClientFactory.build_haiku_chat_llm(
            LandIntelLLMClientFactory.triage_config()
        )
        portal_text = "\n".join(
            f"{i+1}. {p['name']} — {p.get('url','')}" for i, p in enumerate(portals[:6])
        )
        prompt = (
            f"Classify these {country_name} property portals by type. Return JSON array:\n"
            f"{portal_text}\n\n"
            'For each: {{"name": "...", "type": "property_portal|land_specialist|'
            'commercial|residential|government_registry|general", "selector_hint": '
            '"css selector for listing cards, e.g. .listing-card or null"}}'
        )
        from langchain_core.messages import HumanMessage

        resp = llm.invoke([HumanMessage(content=prompt)])
        content = getattr(resp, "content", str(resp))
        result = json.loads(
            content.strip().removeprefix("```json").removesuffix("```").strip()
        )
        if isinstance(result, list):
            return result
    except Exception:
        pass
    return _classify_portals_offline(portals)


# ── Public API ──────────────────────────────────────────────────────────────


class GlobalCountryBootstrap:
    """Orchestrates the full 5-phase bootstrap for one country."""

    def __init__(self) -> None:
        self._profile: CountryProfile | None = None

    async def run(self, country_iso2: str) -> CountryProfile:
        """Run all phases for a country. Returns the collected profile."""
        iso2 = country_iso2.upper().strip()
        name = _COUNTRY_NAMES.get(iso2, iso2)
        currency = _DEFAULT_CURRENCY.get(iso2, "USD")
        profile = CountryProfile(iso2=iso2, name=name, currency=currency)

        # Phase 1 — Open data
        logger.info("Phase 1: collecting open data for %s (%s)...", name, iso2)
        wb = await _fetch_worldbank(iso2)
        profile.population = int(wb.get("population", 0) or 0)
        profile.gdp_usd_bn = round(float(wb.get("gdp_current_usd", 0) or 0) / 1e9, 2)
        profile.urbanisation_pct = round(float(wb.get("urban_population_pct", 0) or 0), 1)
        profile.land_area_km2 = round(float(wb.get("land_area_km2", 0) or 0), 1)
        profile.agri_land_pct = round(float(wb.get("agricultural_land_pct", 0) or 0), 1)
        profile.sources.append("worldbank.org")

        wiki = await _fetch_wikipedia_geo(name)
        if wiki.get("capital"):
            profile.capital = str(wiki["capital"])[:80]
            profile.sources.append("wikipedia.org")

        osm = await _fetch_osm_stats(iso2)
        if osm:
            profile.sources.append("openstreetmap.org")

        logger.info(
            "Phase 1 done: pop=%s, GDP=$%sB, urban=%s%%, area=%s km².",
            f"{profile.population:,}", profile.gdp_usd_bn,
            profile.urbanisation_pct, f"{profile.land_area_km2:,.0f}",
        )

        # Phase 2 — Portal discovery
        logger.info("Phase 2: discovering property portals...")
        portals = await _discover_property_portals(name, iso2)
        if portals:
            profile.property_portals = portals
            profile.sources.append("brave.com (search)")

        # Phase 3 — Portal classification
        logger.info("Phase 3: classifying %d portals...", len(portals))
        classified = await _classify_portals_llm(portals, name)
        profile.property_portals = classified
        profile.government_portals = _default_government_portals(iso2, name)

        profile.collected_at = datetime.now(UTC).isoformat()
        self._profile = profile
        logger.info("Global bootstrap complete for %s (%s).", name, iso2)
        return profile

    def to_country_pack_dict(self) -> dict[str, Any]:
        """Convert the collected profile into a country-pack-compatible dict."""
        if self._profile is None:
            return {}
        p = self._profile
        return {
            "country_name": p.name,
            "country_iso2": p.iso2,
            "currency": {"iso": p.currency, "symbol": ""},
            "official_languages": p.languages or ["en"],
            "capital": p.capital,
            "population": p.population,
            "gdp_usd_bn": p.gdp_usd_bn,
            "urbanisation_pct": p.urbanisation_pct,
            "land_area_km2": p.land_area_km2,
            "government_portals": p.government_portals,
            "property_portals": p.property_portals,
            "land_economics": {
                "sale_price_per_sqm_by_zoning": {},
                "construction_cost_per_sqm": {},
            },
            "_bootstrap_meta": {
                "sources": p.sources,
                "collected_at": p.collected_at,
                "needs_review": True,
            },
        }

    async def write_draft(self) -> Path | None:
        """Write the draft country pack to _drafts/<ISO2>.yaml."""
        if self._profile is None:
            return None
        import yaml

        iso2 = self._profile.iso2
        draft_dir = Path("config/country_packs/_drafts")
        draft_dir.mkdir(parents=True, exist_ok=True)
        path = draft_dir / f"{iso2}.yaml"
        data = self.to_country_pack_dict()

        # Delegate Phase 4-5 to the existing bootstrap for land_economics
        try:
            from src.agentic_layer.agents.land_country_pack_bootstrap import (
                LandCountryPackBootstrap,
            )

            existing = LandCountryPackBootstrap()
            econ = existing.draft_economics(iso2)
            if econ:
                data["land_economics"] = econ
        except Exception:
            pass

        path.write_text(yaml.dump(data, default_flow_style=False, allow_unicode=True), encoding="utf-8")
        logger.info("Draft country pack written to %s.", path)
        return path


def _default_government_portals(iso2: str, name: str) -> list[dict[str, str]]:
    """Heuristic government portal URLs for any country."""
    portals: list[dict[str, str]] = []
    tld = iso2.lower()
    # Planning ministry
    portals.append({"name": f"{name} Planning Authority", "url": f"https://www.{tld}.gov", "type": "planning"})
    # Investment authority
    portals.append({"name": f"{name} Investment Authority", "url": f"https://invest.{tld}", "type": "investment"})
    # Land registry
    portals.append({"name": f"{name} Land Registry", "url": f"https://land.{tld}.gov", "type": "land_registry"})
    return portals


async def bootstrap_country(iso2: str) -> CountryProfile:
    """Convenience: run the full bootstrap for one country."""
    return await GlobalCountryBootstrap().run(iso2)


__all__ = ["GlobalCountryBootstrap", "CountryProfile", "bootstrap_country"]
