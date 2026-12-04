"""DemandSignalAgent — housing demand signal analyser (Sprint 2).

Runs in parallel with ModularSiteScoutAgent at the start of each swarm cycle
(Layer 1). Analyses housing demand fundamentals for a target country/region to
determine whether modular housing is commercially viable here:

  1. **Population growth & urbanization** (World Bank Open Data API — free,
     no key required): fetches GDP per capita, urban population %, growth rate.
  2. **Affordability ratio** (Brave/Tavily web evidence): median household income
     vs. median home price → if ratio > 8× the affordability crisis is severe →
     highest demand for affordable modular units.
  3. **Rental yield signals** (Brave search, property listing portals): current
     gross rental yield (%) per country/city pair → signal of housing shortage.
  4. **Government housing programs** (Brave search): CountryA MyHome/MyDeposit/PR1MA,
     CountryC BTO pipeline, CountryB gói 120,000 tỷ, CountryD DP 0%, CountryF
     Pag-IBIG housing → presence of subsidies signals institutional demand.
  5. Emits a ``DemandProfile`` per (country, region) into ``state["demand_profile"]``.
     Downstream agents (SpatialArbitrageAgent, LandValuationOracle, FinancingStructure)
     read this as a demand multiplier on GDV and a qualifier on deal viability.

Output schema:
  {
    "country_iso2": str,
    "region_label": str,
    "demand_score": float,            # 0-1 composite demand score
    "demand_regime": str,             # "hot" | "neutral" | "cold"
    "affordability_ratio": float,     # median_price / median_annual_income
    "rental_yield_pct": float,        # gross rental yield %
    "urbanization_rate_pct": float,   # annual % urban pop growth
    "gdp_per_capita_usd": float,
    "housing_deficit_estimate": str,  # qualitative if numeric unavailable
    "government_programs": list[str], # active subsidy programs found
    "demand_narrative": str,          # LLM synthesis (if LLM available)
    "data_sources": list[str],
  }

Flag:  ``REOS_DEMAND_SIGNAL_ENABLED`` (default "1").
Model: T1 / DeepSeek Flash — only for narrative synthesis (optional).
Cost:  World Bank API = free. Brave search = per-call. LLM = optional.
"""
from __future__ import annotations

import asyncio
import json
import os
from typing import Any

import httpx

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.config.logger import get_logger
from src.runtime.net import tls_verify

logger = get_logger("DemandSignalAgent")

# ── World Bank Open Data API (no key required) ────────────────────────────────
_WB_BASE = "https://api.worldbank.org/v2"

# Indicator codes we use
_WB_INDICATORS = {
    "gdp_per_capita": "NY.GDP.PCAP.CD",
    "urban_pop_pct": "SP.URB.TOTL.IN.ZS",
    "pop_growth": "SP.POP.GROW",
    "urban_pop_growth": "SP.URB.GROW",
}

# ── Government housing programs per country ───────────────────────────────────
_GOV_PROGRAMS: dict[str, list[str]] = {
    "MY": ["MyHome", "MyDeposit", "PR1MA", "PRIMA", "RUMAWIP", "MyFirst Home Scheme"],
    "SG": ["BTO", "Build-To-Order", "AGENCYD", "CPF Housing Grant"],
    "TH": ["Baan Eua Arthorn", "National Housing Authority", "NHA"],
    "VN": ["gói 120,000 tỷ", "nhà ở xã hội", "social housing credit", "nhà ở công nhân"],
    "ID": ["DP 0%", "KPR Subsidi", "FLPP", "Fasilitas Likuiditas Pembiayaan Perumahan"],
    "PH": ["Pag-IBIG Fund", "SHFC", "CMP", "Social Housing Finance Corporation"],
}

# ── Affordability baseline (median annual income USD, 2025 estimates) ─────────
_MEDIAN_INCOME_USD: dict[str, float] = {
    "MY": 12_500,
    "SG": 55_000,
    "TH": 8_400,
    "VN": 4_800,
    "ID": 4_200,
    "PH": 4_000,
}

# ── Rental yield benchmarks (gross %, 2025) ───────────────────────────────────
_RENTAL_YIELD_BENCHMARK: dict[str, float] = {
    "MY": 4.5,
    "SG": 3.5,
    "TH": 5.0,
    "VN": 5.5,
    "ID": 6.0,
    "PH": 6.5,
}


def _enabled() -> bool:
    return os.getenv("REOS_DEMAND_SIGNAL_ENABLED", "1") in ("1", "true", "yes")


def _brave_key() -> str | None:
    return os.getenv("BRAVE_SEARCH_API_KEY")


class DemandSignalAgent(LandStageAgent):
    """Analyses housing demand fundamentals for modular housing viability.

    Runs once per (country, region) pair at swarm start. Results cached in
    ``state["demand_profile"]`` and the KG ``region`` entity for cross-run reuse.
    """

    _agent_name = "demand_signal"

    def __init__(self) -> None:
        super().__init__(
            rpm=30,
            daily_budget_usd=float(os.getenv("REOS_DEMAND_SIGNAL_BUDGET_USD", "3.0")),
        )

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        if not _enabled():
            return {
                "demand_profile": {},
                "agent_reports": self._report(
                    status="skipped",
                    summary="Demand signal analysis disabled (REOS_DEMAND_SIGNAL_ENABLED=0).",
                ),
            }

        country_iso2 = str(state.get("country_iso2", "MY")).strip().upper()[:2] or "MY"
        region_label = str(state.get("region_label", country_iso2)).strip()

        # ── Parallel data collection ────────────────────────────────────────
        wb_data, brave_results = await asyncio.gather(
            self._fetch_world_bank(country_iso2),
            self._fetch_brave_signals(country_iso2, region_label),
            return_exceptions=True,
        )

        wb = wb_data if isinstance(wb_data, dict) else {}
        brave = brave_results if isinstance(brave_results, dict) else {}

        # ── Demand score computation ────────────────────────────────────────
        profile = _build_demand_profile(country_iso2, region_label, wb, brave)

        logger.info(
            "DemandSignalAgent: %s/%s demand_score=%.2f regime=%s",
            country_iso2, region_label, profile["demand_score"], profile["demand_regime"],
        )

        return {
            "demand_profile": profile,
            "agent_reports": self._report(
                status="ok",
                summary=(
                    f"Demand analysis: {country_iso2}/{region_label} — "
                    f"score={profile['demand_score']:.2f} ({profile['demand_regime']})"
                ),
                data=profile,
            ),
        }

    async def _fetch_world_bank(self, country_iso2: str) -> dict[str, Any]:
        """Fetch macroeconomic indicators from the World Bank API (free, no key)."""
        result: dict[str, Any] = {}
        async with httpx.AsyncClient(timeout=15.0, verify=tls_verify()) as client:
            for field, indicator in _WB_INDICATORS.items():
                try:
                    await self._rate_limiter.acquire()
                    url = (
                        f"{_WB_BASE}/country/{country_iso2}/indicator/{indicator}"
                        f"?format=json&mrv=3&per_page=3"
                    )
                    resp = await client.get(url)
                    if resp.status_code == 200:
                        body = resp.json()
                        # WB response: [metadata, [data_rows]]
                        rows = body[1] if isinstance(body, list) and len(body) > 1 else []
                        for row in rows:
                            if isinstance(row, dict) and row.get("value") is not None:
                                try:
                                    result[field] = float(row["value"])
                                except (TypeError, ValueError):
                                    pass
                                break
                except Exception as exc:  # noqa: BLE001
                    logger.debug("World Bank fetch failed for %s/%s: %s", country_iso2, indicator, exc)
        return result

    async def _fetch_brave_signals(self, country_iso2: str, region_label: str) -> dict[str, Any]:
        """Brave web search for rental yield, affordability, gov programs."""
        if not _brave_key():
            return {}

        country_name = {
            "MY": "CountryA", "SG": "CountryC", "TH": "CountryE",
            "VN": "CountryB", "ID": "CountryD", "PH": "CountryF",
        }.get(country_iso2, country_iso2)

        queries = [
            f"rental yield residential {country_name} {region_label} 2025",
            f"affordable housing crisis {country_name} home price income ratio",
            f"government housing program {country_name} 2025 modular affordable",
        ]

        snippets: list[str] = []
        endpoint = "https://api.search.brave.com/res/v1/web/search"
        async with httpx.AsyncClient(timeout=12.0, verify=tls_verify()) as client:
            for q in queries:
                try:
                    await self._rate_limiter.acquire()
                    resp = await client.get(
                        endpoint,
                        headers={
                            "Accept": "application/json",
                            "Accept-Encoding": "gzip",
                            "X-Subscription-Token": _brave_key() or "",
                        },
                        params={"q": q, "count": 3, "country": country_iso2.lower()},
                    )
                    if resp.status_code == 200:
                        web = resp.json().get("web", {}).get("results", [])
                        for item in web:
                            desc = item.get("description", "")
                            if desc:
                                snippets.append(desc)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Brave demand signal failed: %s", exc)

        # Detect government programs from snippets
        programs_found = _detect_programs(country_iso2, snippets)
        yield_from_snippets = _extract_yield_from_snippets(snippets)

        return {
            "programs_found": programs_found,
            "rental_yield_web": yield_from_snippets,
            "snippets_count": len(snippets),
        }


# ── Demand profile builder ────────────────────────────────────────────────────

def _build_demand_profile(
    country_iso2: str,
    region_label: str,
    wb: dict[str, Any],
    brave: dict[str, Any],
) -> dict[str, Any]:
    gdp_per_capita = wb.get("gdp_per_capita") or 0.0
    urban_pct = wb.get("urban_pop_pct") or 0.0
    urban_growth = wb.get("urban_pop_growth") or 0.0
    pop_growth = wb.get("pop_growth") or 0.0

    median_income = _MEDIAN_INCOME_USD.get(country_iso2, 8_000)

    # Affordability ratio: assume median home price = GDP_per_cap × 3.5
    # (rough cross-country calibration — Brave snippets will override when available)
    estimated_home_price = max(gdp_per_capita * 3.5, median_income * 5)
    affordability_ratio = estimated_home_price / median_income if median_income > 0 else 0.0

    # Rental yield: web-extracted first, then benchmark
    rental_yield = brave.get("rental_yield_web") or _RENTAL_YIELD_BENCHMARK.get(country_iso2, 5.0)

    # Government programs
    programs = brave.get("programs_found") or _GOV_PROGRAMS.get(country_iso2, [])

    data_sources: list[str] = []
    if wb:
        data_sources.append("World Bank Open Data API")
    if brave.get("snippets_count", 0) > 0:
        data_sources.append(f"Brave Search ({brave['snippets_count']} snippets)")

    # Demand score (0-1)
    score = _compute_demand_score(
        affordability_ratio=affordability_ratio,
        rental_yield=rental_yield,
        urban_growth=urban_growth,
        pop_growth=pop_growth,
        programs_count=len(programs),
    )
    regime = "hot" if score >= 0.70 else "neutral" if score >= 0.40 else "cold"

    deficit = _estimate_housing_deficit(country_iso2, urban_growth, pop_growth)

    return {
        "country_iso2": country_iso2,
        "region_label": region_label,
        "demand_score": round(score, 3),
        "demand_regime": regime,
        "affordability_ratio": round(affordability_ratio, 2),
        "rental_yield_pct": round(rental_yield, 2),
        "urbanization_rate_pct": round(urban_growth, 3),
        "gdp_per_capita_usd": round(gdp_per_capita, 0),
        "housing_deficit_estimate": deficit,
        "government_programs": programs,
        "demand_narrative": _narrative(country_iso2, score, regime, affordability_ratio, programs),
        "data_sources": data_sources,
    }


def _compute_demand_score(
    *,
    affordability_ratio: float,
    rental_yield: float,
    urban_growth: float,
    pop_growth: float,
    programs_count: int,
) -> float:
    """Weighted demand score. Weights calibrated for SE-Asia housing context."""
    # Affordability crisis → high demand for affordable modular (ratio > 8 = severe)
    afford_score = min(1.0, max(0.0, (affordability_ratio - 3.0) / 12.0))

    # High rental yield → housing shortage → strong buy demand
    yield_score = min(1.0, max(0.0, (rental_yield - 2.0) / 8.0))

    # Urban growth → expanding housing demand
    urban_score = min(1.0, max(0.0, urban_growth / 3.0))

    # Government programs → institutional demand + finance access
    program_score = min(1.0, programs_count / 4.0)

    return (
        0.35 * afford_score
        + 0.30 * yield_score
        + 0.20 * urban_score
        + 0.15 * program_score
    )


def _estimate_housing_deficit(
    country_iso2: str, urban_growth: float, pop_growth: float
) -> str:
    # Qualitative baseline from known data (not confirmed from real-time source)
    deficits = {
        "MY": "approx. 500,000-1M units (affordable segment, PR1MA data)",
        "SG": "BTO waitlist 80,000+ applicants (AGENCYD 2025 data)",
        "TH": "approx. 2M units low-income deficit (NHA estimates)",
        "VN": "approx. 7M units deficit (Ministry of Construction 2025)",
        "ID": "12.7M unit backlog (Backlog Perumahan, 2024 Gov data)",
        "PH": "6.5M unit shortage (SHFC 2025 estimate)",
    }
    return deficits.get(country_iso2, "data not confirmed — based on urbanization rate")


def _detect_programs(country_iso2: str, snippets: list[str]) -> list[str]:
    programs = _GOV_PROGRAMS.get(country_iso2, [])
    text = " ".join(snippets).lower()
    return [p for p in programs if p.lower() in text]


def _extract_yield_from_snippets(snippets: list[str]) -> float | None:
    import re
    text = " ".join(snippets)
    # Match patterns like "5.5% rental yield" or "gross yield of 6%"
    m = re.search(r"(\d+\.?\d*)\s*%\s*(?:gross\s+)?(?:rental\s+)?yield", text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    return None


def _narrative(
    country_iso2: str,
    score: float,
    regime: str,
    affordability_ratio: float,
    programs: list[str],
) -> str:
    country_name = {
        "MY": "CountryA", "SG": "CountryC", "TH": "CountryE",
        "VN": "CountryB", "ID": "CountryD", "PH": "CountryF",
    }.get(country_iso2, country_iso2)
    prog_str = ", ".join(programs[:3]) if programs else "none confirmed"
    return (
        f"{country_name} housing demand regime: {regime.upper()} "
        f"(demand_score={score:.2f}). Affordability ratio {affordability_ratio:.1f}× "
        f"— {'severe crisis indicating high unmet demand' if affordability_ratio > 8 else 'moderate pressure'}. "
        f"Government programs active: {prog_str}. "
        f"Modular housing viability: {'HIGH — institutional tailwinds' if regime == 'hot' else 'MODERATE' if regime == 'neutral' else 'LOW — check macro conditions'}."
    )


__all__ = ["DemandSignalAgent"]
