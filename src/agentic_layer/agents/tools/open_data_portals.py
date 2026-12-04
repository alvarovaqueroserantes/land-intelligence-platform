"""S4 — Open Data Portals discovery tool.

Searches a known set of open-data catalogue endpoints for registries
relevant to the target country + ISIC sub-tree. Sources:

  - **OpenData Inception** (https://opendatainception.io/) — meta-index
    of ~3,500 open-data catalogues globally.
  - **National portals** (data.gov, data.gov.uk, data.gov.in, data.gov.br,
    data.gov.id, …) — picked from a country-keyed map.

The agent ranks the returned dataset hits by keyword overlap with the
target ISIC label and the country's primary industry vocabulary, then
includes the top-K in the draft pack's `registries[]` block for human
approval.
"""
from __future__ import annotations

from typing import Any

from src.agentic_layer.agents.tools._base import (
    BaseDiscoveryTool,
    ToolResult,
    cache_read,
    cache_write,
)


# Known national data portals — every entry is the CKAN/DKAN /datasets
# search endpoint (or an equivalent JSON API). Discovery agent extends
# this map per request.
_KNOWN_PORTALS: dict[str, str] = {
    "MY": "https://www.data.gov.my/data/api/3/action/package_search",
    "ID": "https://data.go.id/api/3/action/package_search",
    "BR": "https://dados.gov.br/api/3/action/package_search",
    "IN": "https://api.data.gov.in/resource",
    "US": "https://catalog.data.gov/api/3/action/package_search",
    "GB": "https://data.gov.uk/api/3/action/package_search",
    "TH": "https://data.go.th/dataset.json",
    "VN": "https://data.gov.vn/api/3/action/package_search",
    "AR": "https://datos.gob.ar/api/3/action/package_search",
    "MX": "https://datos.gob.mx/busca/api/3/action/package_search",
    "ZA": "https://data.gov.za/api/3/action/package_search",
}


class OpenDataPortalsTool(BaseDiscoveryTool):
    tool_id = "open_data_portals"
    user_agent = "platform-landintel/1.0 (S4-discovery; portals)"

    def lookup(
        self,
        *,
        country_iso2: str,
        keywords: list[str],
        top_k: int = 5,
    ) -> ToolResult:
        if not country_iso2 or not keywords:
            return self._build_result(
                query=f"{country_iso2}/{keywords}", payload={},
                fetch_status="error",
                error="country_iso2 and keywords required",
            )
        portal_url = _KNOWN_PORTALS.get(country_iso2.upper())
        if portal_url is None:
            return self._build_result(
                query=country_iso2, payload={
                    "reason": f"no national portal mapping for {country_iso2}",
                    "fallback": "OpenData Inception meta-index",
                    "opendata_inception_url": (
                        f"https://opendatainception.io/?#country={country_iso2.upper()}"
                    ),
                },
                fetch_status="no_match",
                citations=(
                    "OpenData Inception",
                    "https://opendatainception.io/",
                ),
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
                citations=("Open Data Portal", portal_url),
                cache_hit=True, fetch_status="cached",
            )

        if self._fetch_impl is None:
            return self._build_result(
                query=key, payload={
                    "reason": "fetch_impl not provided; live portal fetch disabled",
                    "would_query": portal_url,
                    "keywords": keywords,
                },
                fetch_status="skipped_disabled",
            )
        try:
            payload = self._fetch_impl(
                portal_url=portal_url,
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
            citations=("Open Data Portal", portal_url),
            fetch_status="ok",
        )
