"""Agent Card Discovery (E6) — publish platform capabilities as A2A Agent Cards.

Follows the Google A2A Protocol (2026) and Cotality OSI standard.
External agents (Claude, ChatGPT, Gemini) can discover Platform LandIntel
capabilities and delegate land-parcel discovery tasks.

Usage:
    card = get_agent_card()
    # Returns JSON-serializable dict ready for A2A Agent Discovery endpoint
"""

from __future__ import annotations

AGENT_CARD = {
    "name": "Platform LandIntel",
    "version": "3.0.0",
    "description": (
        "Autonomous land-parcel discovery and spatial-intelligence platform. "
        "Discovers land parcels in any country using a multi-agent swarm, "
        "Google Places, web search cascade (Serper/Brave/Tavily/DDG), and "
        "DeepSeek/Claude LLMs. Produces structured investment data with "
        "explainable valuation scoring."
    ),
    "provider": {
        "name": "Platform Spatial Intelligence",
        "url": "https://github.com/platform-landintel",
    },
    "capabilities": {
        "discovery": True,
        "valuation": True,
        "geocoding": True,
        "entity_resolution": True,
        "streaming": True,
    },
    "tools": [
        {
            "name": "search_parcels",
            "description": "Search land parcels by country, asset class, price range, and area",
            "parameters": {
                "country_iso2": "ISO-3166-1 alpha-2 country code (MY, SG, VN, TH, etc.)",
                "asset_class": "industrial_land, residential_land, commercial_land, agricultural_land, mixed_development_land, transit_oriented_land",
                "min_price_per_sqm": "Minimum price per square meter (optional)",
                "max_price_per_sqm": "Maximum price per square meter (optional)",
                "min_area_sqm": "Minimum land area in sqm (optional)",
                "max_area_sqm": "Maximum land area in sqm (optional)",
            },
        },
        {
            "name": "get_parcel_detail",
            "description": "Get full structured data for a specific land parcel by entity ID",
            "parameters": {
                "entity_id": "UUID5 entity identifier from the knowledge graph",
            },
        },
        {
            "name": "market_summary",
            "description": "Get market statistics (avg price, count, GDV range) by country and asset class",
            "parameters": {
                "country_iso2": "ISO-3166-1 alpha-2 country code",
                "asset_class": "Asset class to summarize (optional, all if omitted)",
            },
        },
        {
            "name": "find_comps",
            "description": "Find comparable land parcels within a radius of a given parcel",
            "parameters": {
                "entity_id": "Reference parcel entity ID",
                "radius_km": "Search radius in kilometers (default 5)",
            },
        },
        {
            "name": "get_catalyst_impact",
            "description": "Get all parcels affected by a specific infrastructure catalyst",
            "parameters": {
                "catalyst_name": "Name of the catalyst (e.g., 'Long Thanh International Airport')",
                "radius_km": "Impact radius in kilometers (default 10)",
            },
        },
        {
            "name": "start_swarm_run",
            "description": "Start an autonomous land-parcel discovery run across specified countries",
            "parameters": {
                "countries": "List of ISO-3166-1 alpha-2 country codes",
                "provider": "LLM provider: deepseek or claude",
                "geo_provider": "Geo provider: google or free",
                "web_search_providers": "Ordered list: tavily, brave, serper, deepseek_ddg",
            },
        },
        {
            "name": "get_swarm_status",
            "description": "Get the current status of the autonomous discovery swarm",
        },
    ],
    "data_sources": [
        "Google Places API (primary discovery)",
        "Google Geocoding API (reverse geocode)",
        "Serper.dev (Google SERP)",
        "Brave Search API",
        "Tavily Search API",
        "DuckDuckGo (zero-cost fallback)",
        "OpenStreetMap / Overpass API (free geospatial)",
        "Nominatim (free reverse geocode)",
    ],
    "models": [
        "deepseek-v4-flash (extraction, $0.14/M)",
        "deepseek-v4-pro (reasoning, $0.435/M)",
        "claude-opus-4-8 (tribunal, $15/M)",
        "claude-haiku-4-5 (fallback, $1/M)",
    ],
    "endpoints": {
        "rest_api": "http://127.0.0.1:8000/api/v1",
        "mcp_server": "http://127.0.0.1:8001/sse",
        "swarm_cockpit": "http://localhost:3077/swarm",
    },
}


def get_agent_card() -> dict:
    """Return the Platform LandIntel Agent Card for A2A discovery."""
    return AGENT_CARD


def get_tools() -> list[dict]:
    """Return just the tools list for MCP/A2A registration."""
    return AGENT_CARD["tools"]


__all__ = ["AGENT_CARD", "get_agent_card", "get_tools"]
