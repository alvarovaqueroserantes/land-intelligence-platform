"""S4 — FAOSTAT industrial-statistics tool.

FAOSTAT (https://www.fao.org/faostat/) carries country × commodity
production statistics that the discovery agent uses to size the
candidate-pack's default operator-proxy block.

Approach: hit the FAOSTAT bulk download API for a country code + a
small set of relevant commodity items. The response gives annual
production volumes which the agent converts to per-month
operator-class defaults.

Networkless mode: when `fetch_impl` is provided in the constructor
(tests, dry-run), it returns parsed JSON without an HTTP call.
"""
from __future__ import annotations

from typing import Any

from src.agentic_layer.agents.tools._base import (
    BaseDiscoveryTool,
    ToolResult,
    cache_read,
    cache_write,
)


# FAOSTAT covers agricultural production only — land asset classes
# (industrial / residential / commercial land) have no crop or livestock
# commodity code, so they are intentionally absent and resolve to `no_match`.
# Only categories with a genuine FAOSTAT production proxy are mapped; sourced
# from https://www.fao.org/faostat/en/#data/QCL (Crops & livestock products).
# Discovery agent extends this map per request.
_DEFAULT_ITEM_CODES: dict[str, list[int]] = {
    "agro_industrial":   [27, 56, 156, 882],  # Rice, Cassava, Sugar cane, Milk
}

FAOSTAT_BULK_URL = (
    "https://bulks-faostat.fao.org/production/Production_Crops_Livestock_E_All_Data_(Normalized).zip"
)


class FaostatTool(BaseDiscoveryTool):
    tool_id = "faostat"
    user_agent = "platform-landintel/1.0 (S4-discovery; FAOSTAT)"

    def lookup(
        self,
        *,
        country_iso3: str,
        internal_category: str,
        latest_year_only: bool = True,
    ) -> ToolResult:
        if not country_iso3 or len(country_iso3) != 3:
            return self._build_result(
                query=country_iso3,
                payload={},
                fetch_status="error",
                error="country_iso3 must be a 3-letter ISO code",
            )
        items = _DEFAULT_ITEM_CODES.get(internal_category, [])
        if not items:
            return self._build_result(
                query=f"{country_iso3}/{internal_category}",
                payload={"reason": "no FAOSTAT mapping for this category"},
                fetch_status="no_match",
            )
        key = self._cache_key(
            country=country_iso3,
            items=",".join(str(i) for i in items),
            latest=int(latest_year_only),
        )
        cached = cache_read(self.tool_id, key)
        if cached is not None:
            return self._build_result(
                query=key,
                payload=cached,
                citations=("FAOSTAT — Food & Agriculture Organization", "https://www.fao.org/faostat/"),
                cache_hit=True,
                fetch_status="cached",
            )

        if self._fetch_impl is None:
            # Live HTTP path is intentionally a stub. Production
            # operators should provide a `fetch_impl` (e.g. a wrapped
            # `requests.get`) or call the discovery agent in offline
            # mode. The FAOSTAT bulk download is too large to fetch
            # ad-hoc per agent invocation; the right pattern is a
            # pre-staged copy at `data/04_external/faostat/...`.
            return self._build_result(
                query=key,
                payload={"reason": "fetch_impl not provided; live FAOSTAT fetch disabled"},
                fetch_status="skipped_disabled",
            )
        try:
            payload = self._fetch_impl(
                country_iso3=country_iso3, items=items,
                latest_year_only=latest_year_only,
            )
        except Exception as exc:  # noqa: BLE001
            return self._build_result(
                query=key, payload={}, fetch_status="error", error=str(exc),
            )
        cache_write(self.tool_id, key, payload)
        return self._build_result(
            query=key,
            payload=payload,
            citations=("FAOSTAT — Food & Agriculture Organization", "https://www.fao.org/faostat/"),
            fetch_status="ok",
        )
