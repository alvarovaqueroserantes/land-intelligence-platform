"""S4 — World Bank Open Data tool.

The World Bank Open Data API (https://data.worldbank.org/) is free,
key-less, and structured. The discovery agent uses it to pull two
classes of indicator:

  - **Industrial value-add by ISIC division** (NV.IND.MANF.CD,
    NV.IND.MANF.ZS) — country-level scale anchor.
  - **Agricultural production** (AG.LND.AGRI.ZS, AG.YLD.CREL.KG) —
    proxy for the size of the agricultural sector that feeds the
    target categories.

The output feeds the Bayesian capacity model's UNIDO/World-Bank prior
when bootstrapping a new country pack.
"""
from __future__ import annotations

from typing import Any

from src.agentic_layer.agents.tools._base import (
    BaseDiscoveryTool,
    ToolResult,
    cache_read,
    cache_write,
)


WORLD_BANK_API = "https://api.worldbank.org/v2"

# World-Bank indicator codes per internal category. Land asset classes map to
# the closest macro land-use / urbanisation indicators (manufacturing value
# added, urban population share, population density) — real demand proxies for
# industrial / residential / commercial land.
_DEFAULT_INDICATORS: dict[str, list[str]] = {
    "industrial_land":   ["NV.IND.MANF.CD", "SP.URB.TOTL.IN.ZS"],
    "residential_land":  ["SP.URB.TOTL.IN.ZS", "EN.POP.DNST"],
    "commercial_land":   ["NV.SRV.TOTL.CD", "SP.URB.TOTL.IN.ZS"],
    "agro_industrial":   ["NV.IND.MANF.CD", "NV.IND.MANF.ZS"],
}


class WorldBankTool(BaseDiscoveryTool):
    tool_id = "world_bank"
    user_agent = "platform-landintel/1.0 (S4-discovery; World Bank)"

    def lookup(
        self,
        *,
        country_iso2: str,
        internal_category: str,
        most_recent_only: bool = True,
    ) -> ToolResult:
        if not country_iso2 or len(country_iso2) != 2:
            return self._build_result(
                query=country_iso2, payload={},
                fetch_status="error",
                error="country_iso2 must be a 2-letter ISO code",
            )
        indicators = _DEFAULT_INDICATORS.get(internal_category, [])
        if not indicators:
            return self._build_result(
                query=f"{country_iso2}/{internal_category}",
                payload={"reason": "no World-Bank mapping for this category"},
                fetch_status="no_match",
            )
        key = self._cache_key(
            country=country_iso2,
            inds=",".join(indicators),
            recent=int(most_recent_only),
        )
        cached = cache_read(self.tool_id, key)
        if cached is not None:
            return self._build_result(
                query=key, payload=cached,
                citations=(
                    "World Bank Open Data",
                    "https://data.worldbank.org/",
                ),
                cache_hit=True, fetch_status="cached",
            )

        if self._fetch_impl is None:
            return self._build_result(
                query=key,
                payload={"reason": "fetch_impl not provided; live World-Bank fetch disabled"},
                fetch_status="skipped_disabled",
            )
        try:
            payload = self._fetch_impl(
                country_iso2=country_iso2,
                indicators=indicators,
                most_recent_only=most_recent_only,
            )
        except Exception as exc:  # noqa: BLE001
            return self._build_result(
                query=key, payload={}, fetch_status="error", error=str(exc),
            )
        cache_write(self.tool_id, key, payload)
        return self._build_result(
            query=key, payload=payload,
            citations=("World Bank Open Data", "https://data.worldbank.org/"),
            fetch_status="ok",
        )
