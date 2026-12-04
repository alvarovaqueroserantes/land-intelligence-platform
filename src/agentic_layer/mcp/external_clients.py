"""External MCP Client Integration (E5) — connect to external MCP servers.

⚠️ EXPERIMENTAL — NOT WIRED. `MCPClientRegistry` has **zero callers** anywhere in
the running system, and the three named commercial providers below (Precisely,
PropertyDNA, HouseCanary) are **only declared** in `_KNOWN_MCP_SERVERS` — no method
ever calls them (they speak no MCP protocol yet). The two working methods hit free
public services directly: `reverse_geocode` → OSM Nominatim, `get_flood_risk` →
open-elevation.com (a crude elevation-threshold heuristic); `find_comps` runs
Cypher against the internal KG. Treat this as scaffolding for a future
third-party-data integration, not a live capability. (Audit docs-vault:docs/08-knowledge/re-os/report/2026-07-13_multi-agent-systems-audit-and-improvement-report.md §4.4.)

Intended (not-yet-implemented) providers:

  - Precisely MCP: geocoding, demographics, property risk
  - PropertyDNA MCP: comparable sales, flood zone
  - HouseCanary MCP: 36-month value forecasts
  - Open data: cadastral records, zoning maps, climate data

All clients follow a consistent pattern: async fetch, typed response,
graceful degradation on timeout/auth failure.

Usage:
    from src.agentic_layer.mcp.external_clients import MCPClientRegistry
    registry = MCPClientRegistry()
    risk = await registry.get_flood_risk(lat, lon)
    comps = await registry.find_comps(entity_id, radius_km=5)
"""
from __future__ import annotations

import asyncio
import os
from typing import Any

import httpx

from src.config.logger import get_logger

logger = get_logger("MCP.ExternalClients")

# Known external MCP server endpoints (public/free tier).
_KNOWN_MCP_SERVERS: dict[str, dict[str, str]] = {
    "precisely": {
        "name": "Precisely Location Intelligence",
        "endpoint": "https://api.precisely.com/mcp/v1",
        "docs": "https://www.precisely.com/blog/location-intelligence/",
        "requires_key": True,
    },
    "propertydna": {
        "name": "PropertyDNA",
        "endpoint": "https://api.propertydna.com/mcp/v1",
        "docs": "https://socket.dev/npm/package/@propertydna/mcp-server",
        "requires_key": True,
    },
    "housecanary": {
        "name": "HouseCanary",
        "endpoint": "https://api.housecanary.com/mcp/v1",
        "docs": "https://www.housecanary.com/blog/housecanary-mcp-server",
        "requires_key": True,
    },
    "nominatim": {
        "name": "OpenStreetMap Nominatim",
        "endpoint": "https://nominatim.openstreetmap.org",
        "docs": "https://nominatim.org/release-docs/develop/api/Reverse/",
        "requires_key": False,
    },
    "overpass": {
        "name": "OpenStreetMap Overpass",
        "endpoint": "https://overpass-api.de/api/interpreter",
        "docs": "https://wiki.openstreetmap.org/wiki/Overpass_API",
        "requires_key": False,
    },
}


class MCPClientRegistry:
    """Registry of external MCP clients available for entity enrichment.

    Each client is lazily initialised and gracefully degrades when the
    external service is unreachable or not configured.
    """

    def __init__(self) -> None:
        self._clients: dict[str, Any] = {}
        self._http: httpx.AsyncClient | None = None

    async def _get_http(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(
                timeout=httpx.Timeout(15.0),
                headers={"User-Agent": "Platform-LandIntel/3.0 MCP-Client"},
            )
        return self._http

    @property
    def available_servers(self) -> list[str]:
        """List external MCP servers that are configured (key present or free)."""
        available = []
        for key, info in _KNOWN_MCP_SERVERS.items():
            if not info["requires_key"]:
                available.append(key)
            elif os.getenv(f"MCP_{key.upper()}_API_KEY", "").strip():
                available.append(key)
            elif os.getenv(f"{key.upper()}_API_KEY", "").strip():
                available.append(key)
        return available

    def server_status(self) -> dict[str, Any]:
        """Status of all known external MCP servers for the cockpit."""
        status = {}
        for key, info in _KNOWN_MCP_SERVERS.items():
            configured = key in self.available_servers
            status[key] = {
                "name": info["name"],
                "configured": configured,
                "requires_key": info["requires_key"],
                "docs": info["docs"],
            }
        return status

    # ── Geocoding (free — Nominatim) ───────────────────────────────────────

    async def reverse_geocode(
        self, lat: float, lon: float
    ) -> dict[str, Any] | None:
        """Free reverse geocode via Nominatim. Returns address components or None."""
        try:
            client = await self._get_http()
            resp = await client.get(
                "https://nominatim.openstreetmap.org/reverse",
                params={"lat": lat, "lon": lon, "format": "json", "zoom": 18},
            )
            if resp.status_code == 200:
                data = resp.json()
                return {
                    "display_name": data.get("display_name", ""),
                    "address": data.get("address", {}),
                    "country_code": (data.get("address", {}) or {}).get("country_code", ""),
                }
        except Exception as exc:
            logger.debug("Nominatim reverse geocode failed: %s", exc)
        return None

    # ── Flood risk (free — open data) ──────────────────────────────────────

    async def get_flood_risk(
        self, lat: float, lon: float
    ) -> dict[str, Any] | None:
        """Estimate flood risk from terrain/elevation context. Free tier only."""
        try:
            client = await self._get_http()
            resp = await client.get(
                "https://api.open-elevation.com/api/v1/lookup",
                params={"locations": f"{lat},{lon}"},
            )
            if resp.status_code == 200:
                data = resp.json()
                elev = (data.get("results", [{}])[0] or {}).get("elevation", 0)
                # Simple heuristic: <5m elevation = high flood risk
                if elev < 5:
                    risk = "high"
                elif elev < 20:
                    risk = "medium"
                else:
                    risk = "low"
                return {"elevation_m": elev, "flood_risk": risk, "source": "open-elevation"}
        except Exception as exc:
            logger.debug("Flood risk check failed: %s", exc)
        return None

    # ── Property comps (stub — needs paid MCP key) ─────────────────────────

    async def find_comps(
        self, entity_id: str, radius_km: float = 5.0
    ) -> list[dict[str, Any]]:
        """Find comparable parcels near the given entity.

        Currently uses internal KG query. Future: PropertyDNA/HouseCanary MCP.
        """
        try:
            from src.agentic_layer.services.kg_store_neo4j import Neo4jKGStore
            store = Neo4jKGStore()
            # Find the entity, then query nearby parcels with similar asset class
            with store._driver.session(database=store._database) as s:  # type: ignore
                entity = s.run(
                    "MATCH (n:Entity {entity_id: $id}) "
                    "RETURN n.latitude AS lat, n.longitude AS lon, n.asset_class AS ac",
                    id=entity_id,
                ).single()
                if not entity:
                    return []
                lat, lon, ac = entity.get("lat"), entity.get("lon"), entity.get("ac")
                if lat is None or lon is None:
                    return []
                # Haversine-based proximity search
                results = s.run(
                    """
                    MATCH (n:Entity)
                    WHERE n.latitude IS NOT NULL AND n.longitude IS NOT NULL
                      AND n.asset_class = $ac AND n.entity_id <> $id
                      AND point.distance(
                        point({latitude: n.latitude, longitude: n.longitude}),
                        point({latitude: $lat, longitude: $lon})
                      ) < $radius
                    RETURN n.entity_id AS id, n.canonical_name AS name,
                           n.price_per_sqm AS price, n.area_sqm AS area,
                           n.gdv AS gdv
                    LIMIT 10
                    """,
                    id=entity_id, lat=lat, lon=lon, ac=ac,
                    radius=radius_km * 1000,
                )
                return [dict(r) for r in results]
        except Exception as exc:
            logger.debug("Comps query failed: %s", exc)
        return []


__all__ = ["MCPClientRegistry", "_KNOWN_MCP_SERVERS"]
