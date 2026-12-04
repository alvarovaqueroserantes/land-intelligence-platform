"""S4 — EU Open Data Portal tool.

`data.europa.eu` aggregates every EU member-state's open data catalogue
into a single SPARQL + REST endpoint. For any EU/EEA country, this is
usually the highest-quality first-stop registry-discovery source.

Endpoint reference:
  - https://data.europa.eu/api/hub/search
  - https://data.europa.eu/api/hub/repo (SPARQL)
"""
from __future__ import annotations

from typing import Any

from src.agentic_layer.agents.tools._base import (
    BaseDiscoveryTool,
    ToolResult,
    cache_read,
    cache_write,
)


EU_OPEN_DATA_API = "https://data.europa.eu/api/hub/search"

# ISO-2 codes of EU + EEA member states. The agent skips this tool for
# non-members rather than wasting an HTTP round-trip.
_EU_EEA_MEMBERS: frozenset[str] = frozenset({
    "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE",
    "GR", "HU", "IE", "IT", "LV", "LT", "LU", "MT", "NL", "PL", "PT",
    "RO", "SK", "SI", "ES", "SE",                          # EU
    "IS", "LI", "NO",                                       # EEA-only
})


class EuOpenDataTool(BaseDiscoveryTool):
    tool_id = "eu_open_data"
    user_agent = "platform-landintel/1.0 (S4-discovery; data.europa.eu)"

    @staticmethod
    def is_eligible(country_iso2: str) -> bool:
        return (country_iso2 or "").upper() in _EU_EEA_MEMBERS

    def lookup(
        self,
        *,
        country_iso2: str,
        keywords: list[str],
        top_k: int = 10,
    ) -> ToolResult:
        country_iso2 = (country_iso2 or "").upper()
        if not country_iso2 or not keywords:
            return self._build_result(
                query=f"{country_iso2}/{keywords}", payload={},
                fetch_status="error", error="country_iso2 and keywords required",
            )
        if not self.is_eligible(country_iso2):
            return self._build_result(
                query=country_iso2, payload={
                    "reason": f"{country_iso2} not in EU/EEA — skip EU Open Data Portal",
                },
                fetch_status="no_match",
            )
        key = self._cache_key(
            country=country_iso2,
            keywords="|".join(sorted(keywords)),
            top_k=top_k,
        )
        cached = cache_read(self.tool_id, key)
        if cached is not None:
            return self._build_result(
                query=key, payload=cached,
                citations=("EU Open Data Portal", EU_OPEN_DATA_API),
                cache_hit=True, fetch_status="cached",
            )

        if self._fetch_impl is None:
            return self._build_result(
                query=key, payload={
                    "reason": "fetch_impl not provided; live EU Open Data fetch disabled",
                    "would_query": EU_OPEN_DATA_API,
                    "country": country_iso2,
                    "keywords": keywords,
                },
                fetch_status="skipped_disabled",
            )
        try:
            payload = self._fetch_impl(
                country_iso2=country_iso2,
                keywords=keywords,
                top_k=top_k,
            )
        except Exception as exc:  # noqa: BLE001
            return self._build_result(
                query=key, payload={}, fetch_status="error", error=str(exc),
            )
        cache_write(self.tool_id, key, payload)
        return self._build_result(
            query=key, payload=payload,
            citations=("EU Open Data Portal", EU_OPEN_DATA_API),
            fetch_status="ok",
        )
