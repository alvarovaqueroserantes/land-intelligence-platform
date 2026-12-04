"""CoordinateEnrichmentAgent — Stage 5.5 of the LandIntel Discovery DAG.

Runs between ListingDeepExtractor (5) and GeoAuditVision (6). For every
verified listing that has structured data but NO coordinates, extracts
location hints from the listing content/name via LLM, then geocodes via
Google Geocoding API. Falls back to H3 cell centroid from the swarm cell.

This is the MISSING LINK between structured data and map display.
Without it, entities with price/area/zoning never appear on the map.
"""
from __future__ import annotations

import asyncio
import os
from typing import Any

import httpx

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.config.logger import get_logger

logger = get_logger("CoordinateEnricher")

# Geocode sources that yield a SPECIFIC parcel location: an authoritative
# cadastre resolve, or an address extracted from the listing and geocoded.
# Name-based ("google_geocoding_name") and H3-centroid ("h3_cell_centroid")
# sources resolve to region/country centres, not real parcels — the strict-
# location gate treats only this set as accurate.
_ACCURATE_GEOCODE_SOURCES = {"cadastre", "google_geocoding"}

GEOCODE_SYSTEM = """\
Extract a physical location/address from this property listing content.
Return a single JSON object with:
- full_address: the most specific address/location mentioned (city + country minimum)
- confidence: 0.0-1.0 how confident you are this is the correct location
- source_field: which field contained the location (title, description, page_content)

If no address can be found, return {"full_address": null, "confidence": 0.0, "source_field": null}.
Return ONLY JSON. No explanation."""


def _country_iso2_from_components(components: list[dict[str, Any]]) -> str | None:
    """Extract the ISO-3166-1 alpha-2 country code from a Google Geocoding
    ``address_components`` array (the ``country`` component's ``short_name``).
    Returns ``None`` when absent so the caller keeps the existing value."""
    for comp in components or []:
        if "country" in (comp.get("types") or []):
            short = str(comp.get("short_name") or "").strip().upper()
            return short or None
    return None


class CoordinateEnrichmentAgent(LandStageAgent):
    """Geocodes land parcel entities using Google Geocoding API.

    Reads ``state["land_candidates"]``, finds entities with structured data
    but no coordinates, extracts addresses via LLM, geocodes via Google,
    and annotates entities in-place with lat/lon.

    Falls back to H3 cell centroid when geocoding fails (still ~8km precision
    vs ~500km for country centroid).
    """

    _agent_name = "coordinate_enricher"
    _MAX_CONCURRENT = 3  # Google Geocoding rate limit friendly
    _MAX_TO_GEOCODE = 20  # per desk call — cost control
    _HEALTH_TOKEN = "google_geocoding"  # shared Google-API circuit-breaker key

    def __init__(self) -> None:
        super().__init__(rpm=20, daily_budget_usd=1.0)

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        candidates = state.get("land_candidates", []) or []
        if not candidates:
            return self._empty_result()

        # Geocode entities that have structured data but LACK a trustworthy,
        # address-level geocode. Previously this skipped anything that already had
        # lat/lon — but upstream stages assign fallback/hallucinated coordinates
        # (LLM-guessed anchors, country/region centroids), so the real geocode
        # never ran and parcels persisted at country-centre points. Re-geocoding
        # anything not already `google_geocoding` (the address-based path) lets a
        # real listing earn a specific location; an aggregator page with no
        # extractable address simply won't (and the strict-location gate drops it).
        to_geocode = [
            c for c in candidates
            if (c.get("price_per_sqm") or c.get("area_sqm") or c.get("current_zoning_type"))
            and str(c.get("geocode_source") or "") not in _ACCURATE_GEOCODE_SOURCES
        ][:self._MAX_TO_GEOCODE]

        if not to_geocode:
            logger.info("CoordinateEnricher: no candidates need geocoding.")
            return self._empty_result()

        enriched = 0
        failed = 0
        sem = asyncio.Semaphore(self._MAX_CONCURRENT)

        async def _geocode_one(c: dict[str, Any]) -> int:
            nonlocal failed
            # Try 1: Extract address from listing page content via LLM
            address = await self._extract_address_from_listing(c)
            if address:
                lat, lon, geo_country = await self._google_geocode(address)
                if lat and lon:
                    c["latitude"] = lat
                    c["longitude"] = lon
                    c["geocoded_address"] = address
                    c["geocode_source"] = "google_geocoding"
                    if geo_country:
                        # Authoritative: the parcel's country follows its resolved
                        # location, overriding the discovery cell's country.
                        c["country_iso2"] = geo_country
                    return 1

            # Try 2: Geocode entity name + country directly
            name = c.get("title") or c.get("canonical_name") or ""
            country = c.get("country_iso2", "")
            if name:
                lat, lon, geo_country = await self._google_geocode(f"{name}, {country}")
                if lat and lon:
                    c["latitude"] = lat
                    c["longitude"] = lon
                    c["geocode_source"] = "google_geocoding_name"
                    if geo_country:
                        c["country_iso2"] = geo_country
                    return 1

            # Try 3: H3 cell centroid from the swarm state
            region = state.get("region_label", "")
            if region and "asia/" in str(region):
                lat, lon = self._h3_centroid(str(region))
                if lat and lon:
                    c["latitude"] = lat
                    c["longitude"] = lon
                    c["geocode_source"] = "h3_cell_centroid"
                    return 1

            failed += 1
            return 0

        async def _with_sem(c: dict[str, Any]) -> int:
            async with sem:
                return await _geocode_one(c)

        tasks = [_with_sem(c) for c in to_geocode]
        results = await asyncio.gather(*tasks)
        enriched = sum(results)

        summary = (
            f"Geocoded {enriched}/{len(to_geocode)} candidates "
            f"({failed} failed)."
        )
        logger.info("CoordinateEnricher: %s", summary)
        return {
            "land_candidates": candidates,
            "agent_reports": self._report(
                status="ok" if failed < len(to_geocode) else "degraded",
                summary=summary,
                data={"attempted": len(to_geocode), "enriched": enriched, "failed": failed},
            ),
        }

    async def _extract_address_from_listing(self, c: dict[str, Any]) -> str | None:
        """Extract address from listing page content via LLM."""
        title = c.get("title", "")
        description = c.get("description", "")
        if not title and not description:
            return None
        llm = self._build_llm()
        if llm is None:
            return None
        user = f"TITLE: {title}\nDESC: {description}"
        try:
            from langchain_core.messages import HumanMessage, SystemMessage
            def _call():
                resp = llm.invoke([SystemMessage(content=GEOCODE_SYSTEM), HumanMessage(content=user)])
                return getattr(resp, "content", str(resp))
            content = await asyncio.to_thread(_call)
            import json
            import re
            text = (content or "").strip()
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
            data = json.loads(text) if text else {}
            addr = data.get("full_address")
            return str(addr) if addr else None
        except Exception:
            return None

    async def _google_geocode(
        self, address: str
    ) -> tuple[float | None, float | None, str | None]:
        """Geocode an address via Google Geocoding API.

        Returns ``(lat, lon, country_iso2)`` — the country is read from the
        response's ``address_components`` so a parcel's country always follows
        its *resolved location*, never the discovery cell it was found near.

        Shares the Google-API circuit breaker (``services.google_apis``): a 401/403
        auth error hard-disables geocoding for the process, and N consecutive
        transient failures trip a bounded cooldown — so a dead/misconfigured key
        fast-fails instead of burning the geocode budget every cycle.
        """
        from src.agentic_layer.services.google_apis import (
            circuit_open,
            circuit_record,
            emit_provider_health,
            is_permanent_http_error,
        )

        api_key = os.getenv("REOS_GOOGLE_GEOCODING_API_KEY", "").strip()
        if not api_key:
            return None, None, None
        if circuit_open(self._HEALTH_TOKEN):
            return None, None, None
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(
                    "https://maps.googleapis.com/maps/api/geocode/json",
                    params={"address": address, "key": api_key},
                )
            if resp.status_code == 200:
                # The API call succeeded; a 200 with no match is not a provider
                # failure (the address just didn't resolve), so record success.
                circuit_record(self._HEALTH_TOKEN, ok=True)
                emit_provider_health(self._HEALTH_TOKEN, ok=True)
                results = resp.json().get("results", [])
                if results:
                    loc = results[0]["geometry"]["location"]
                    country = _country_iso2_from_components(
                        results[0].get("address_components", [])
                    )
                    return loc["lat"], loc["lng"], country
                return None, None, None
            permanent = is_permanent_http_error(resp.status_code)
            circuit_record(self._HEALTH_TOKEN, ok=False, permanent=permanent)
            emit_provider_health(self._HEALTH_TOKEN, ok=False)
            logger.debug("Google geocode HTTP %s for '%s'", resp.status_code, address[:60])
        except Exception as exc:  # timeout / network — transient
            circuit_record(self._HEALTH_TOKEN, ok=False)
            emit_provider_health(self._HEALTH_TOKEN, ok=False)
            logger.debug("Google geocode failed for '%s': %s", address[:60], exc)
        return None, None, None

    @staticmethod
    def _h3_centroid(region_label: str) -> tuple[float, float] | tuple[None, None]:
        """Get approximate centroid from H3 cell label."""
        try:
            import h3
            h3_id = region_label.split("/")[-1] if "/" in region_label else region_label
            lat, lon = h3.cell_to_latlng(h3_id)
            return lat, lon
        except Exception:
            pass
        return None, None

    def _build_llm(self) -> Any | None:
        """Catalog-governed when the flag is on (tier → provider layer), else the
        legacy triage client. Flag OFF → byte-identical."""
        return self._resolve_llm(self._legacy_build_llm)

    @staticmethod
    def _legacy_build_llm() -> Any | None:
        try:
            from src.agentic_layer.services.landintel_llm_clients import (
                LandIntelLLMClientFactory,
            )
            return LandIntelLLMClientFactory.build_haiku_chat_llm(
                LandIntelLLMClientFactory.triage_config()
            )
        except Exception:
            return None

    def _empty_result(self) -> dict[str, Any]:
        return {
            "land_candidates": [],
            "agent_reports": self._report(status="ok", summary="No candidates to geocode."),
        }


__all__ = ["CoordinateEnrichmentAgent"]
