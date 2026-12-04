"""SpatialArbitrageAgent — pure alpha discovery engine (Sprint 4).

Identifies where the gap between land cost per m² and modular housing sale
price per m² is largest — the "arbitrage spread". This is the purest
expression of the business goal: buy cheap land + build modular homes at
low CAPEX + sell/rent at demand price = maximum profit spread.

Formula (per parcel):
  arbitrage_spread = (sale_price_per_sqm_gfa × FAR) - land_cost_per_sqm - capex_per_sqm_gfa

Where:
  - land_cost_per_sqm:    from LandValuationOracle (listing price / area)
  - capex_per_sqm_gfa:    from ConstructionCostIntelligenceAgent
  - sale_price_per_sqm:   from DemandSignalAgent rental yield → back-calculated
                          OR from comparable sales in the KG
                          OR from country benchmarks (below)
  - FAR:                  from zoning data (permitted_far) or country default

Gross margin = arbitrage_spread / (sale_price_per_sqm × FAR)
Commercial viability threshold: gross_margin > 30 %

Country sale price benchmarks (EUR/m² GFA, new modular/IBS housing, 2026):
  MY: €600–900 (landed: RM 3,000–4,500/sqft * FAR 1.5)
  SG: €5,000–7,000 (AGENCYD resale comparable for private)
  TH: €800–1,400 (landed: ฿ 35,000–60,000/m²)
  VN: €700–1,100 (landed: VND 20M–35M/m²)
  ID: €500–800 (landed: Rp 10M–16M/m²)
  PH: €600–900 (landed: ₱ 40,000–60,000/m²)

Also computes z-score ranking across all candidates in a run so the
portfolio assembler can select the top-K by spread.

Output per candidate:
  arbitrage_analysis = {
    "land_cost_eur_per_sqm": float,
    "sale_price_eur_per_sqm_gfa": float,
    "capex_eur_per_sqm_gfa": float,
    "far": float,
    "arbitrage_spread_eur_per_sqm": float,  # per m² GFA
    "gross_margin_pct": float,
    "viable": bool,                         # gross_margin > 30%
    "z_score": float,                       # within-run ranking
    "arbitrage_tier": str,                  # "A+"|"A"|"B"|"C"|"D"
  }

Also writes ``state["arbitrage_matrix"]`` — a sorted list of
{candidate_id, arbitrage_spread, gross_margin, tier} for the
PortfolioAssemblyAgent.

Flag:  ``REOS_SPATIAL_ARBITRAGE_ENABLED`` (default "1").
Model: None — purely deterministic arithmetic.
"""
from __future__ import annotations

import math
import os
import statistics
from typing import Any

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.config.logger import get_logger

logger = get_logger("SpatialArbitrageAgent")

# ── Country sale price benchmarks (EUR/m² GFA, mid-band) ─────────────────────
_SALE_PRICE_BENCHMARKS: dict[str, float] = {
    "MY": 720,
    "SG": 5800,
    "TH": 1050,
    "VN": 850,
    "ID": 630,
    "PH": 720,
}
_DEFAULT_SALE_PRICE = 700.0

# ── Default FAR by asset class ─────────────────────────────────────────────────
_DEFAULT_FAR: dict[str, float] = {
    "residential_land": 1.5,
    "mixed_development_land": 2.0,
    "transit_oriented_land": 2.5,
    "commercial_land": 3.0,
    "industrial_land": 1.2,
}

# ── Viability threshold ────────────────────────────────────────────────────────
_VIABILITY_MARGIN = 0.30   # 30% gross margin minimum


def _enabled() -> bool:
    return os.getenv("REOS_SPATIAL_ARBITRAGE_ENABLED", "1") in ("1", "true", "yes")


class SpatialArbitrageAgent(LandStageAgent):
    """Computes the arbitrage spread for each candidate parcel.

    Stage position: after construction_cost_intelligence (needs capex data),
    before owner_network_analyst / relational_kg_graft. Pure arithmetic —
    zero LLM cost, zero API cost.
    """

    _agent_name = "spatial_arbitrage"

    def __init__(self) -> None:
        super().__init__(rpm=120, daily_budget_usd=0.0)  # pure local computation

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        if not _enabled():
            return {
                "arbitrage_matrix": [],
                "agent_reports": self._report(
                    status="skipped",
                    summary="Spatial arbitrage disabled (REOS_SPATIAL_ARBITRAGE_ENABLED=0).",
                ),
            }

        candidates: list[dict[str, Any]] = state.get("land_candidates", []) or []
        country_iso2 = str(state.get("country_iso2", "MY")).strip().upper()[:2] or "MY"
        demand_profile: dict[str, Any] = state.get("demand_profile") or {}

        # ── 1. Compute per-candidate spread ─────────────────────────────────
        spreads: list[float] = []
        analyses: list[dict[str, Any]] = []

        for c in candidates:
            if c.get("dropped_by_geo_audit"):
                continue
            analysis = _compute_spread(c, country_iso2, demand_profile)
            c["arbitrage_analysis"] = analysis
            spreads.append(analysis["arbitrage_spread_eur_per_sqm"])
            analyses.append({
                "candidate_id": c.get("candidate_id") or c.get("name", ""),
                "name": c.get("name", ""),
                **analysis,
            })

        # ── 2. Z-score normalization ─────────────────────────────────────────
        if len(spreads) >= 2:
            mu = statistics.mean(spreads)
            sigma = statistics.stdev(spreads) or 1.0
            for c in candidates:
                if c.get("arbitrage_analysis"):
                    raw_spread = c["arbitrage_analysis"]["arbitrage_spread_eur_per_sqm"]
                    z = (raw_spread - mu) / sigma
                    c["arbitrage_analysis"]["z_score"] = round(z, 3)
                    c["arbitrage_analysis"]["arbitrage_tier"] = _tier(z)
            for a in analyses:
                raw = a["arbitrage_spread_eur_per_sqm"]
                z = (raw - mu) / sigma
                a["z_score"] = round(z, 3)
                a["arbitrage_tier"] = _tier(z)
        else:
            for c in candidates:
                if c.get("arbitrage_analysis"):
                    c["arbitrage_analysis"].setdefault("z_score", 0.0)
                    c["arbitrage_analysis"].setdefault("arbitrage_tier", "C")
            for a in analyses:
                a.setdefault("z_score", 0.0)
                a.setdefault("arbitrage_tier", "C")

        # ── 3. Build arbitrage matrix (sorted by spread) ─────────────────────
        matrix = sorted(analyses, key=lambda x: -x["arbitrage_spread_eur_per_sqm"])
        viable_count = sum(1 for a in matrix if a.get("viable"))
        tier_a_plus = sum(1 for a in matrix if a.get("arbitrage_tier") == "A+")

        logger.info(
            "SpatialArbitrageAgent: %d candidates, %d viable (>30%% margin), %d A+ tier.",
            len(matrix), viable_count, tier_a_plus,
        )
        return {
            "land_candidates": candidates,
            "arbitrage_matrix": matrix,
            "agent_reports": self._report(
                status="ok",
                summary=(
                    f"Arbitrage: {viable_count}/{len(matrix)} viable (>30% margin), "
                    f"{tier_a_plus} A+ tier."
                ),
                data={
                    "total": len(matrix),
                    "viable": viable_count,
                    "tier_a_plus": tier_a_plus,
                    "top_spread_eur": matrix[0]["arbitrage_spread_eur_per_sqm"] if matrix else 0,
                },
            ),
        }


# ── Core spread computation ───────────────────────────────────────────────────

def _compute_spread(
    candidate: dict[str, Any],
    country_iso2: str,
    demand_profile: dict[str, Any],
) -> dict[str, Any]:
    # Land cost (per m² site area)
    land_cost_per_sqm = _land_cost(candidate)

    # FAR: zoning > asset_class default
    far = _sf(candidate.get("permitted_far")) or _DEFAULT_FAR.get(
        str(candidate.get("asset_class", "residential_land")), 1.5
    )

    # Sale price (per m² GFA)
    sale_price = _sale_price(candidate, country_iso2, demand_profile)

    # CAPEX (per m² GFA) — from ConstructionCostIntelligenceAgent if available
    capex_profile = candidate.get("modular_capex_profile") or {}
    capex_per_sqm_gfa = _sf(capex_profile.get("total_capex_eur_per_sqm")) or _default_capex(country_iso2)

    # Revenue (per m² site area, after FAR amplification)
    revenue_per_sqm_site = sale_price * far
    # Cost (per m² site area)
    cost_per_sqm_site = land_cost_per_sqm + capex_per_sqm_gfa * far

    spread = revenue_per_sqm_site - cost_per_sqm_site
    gross_margin = spread / revenue_per_sqm_site if revenue_per_sqm_site > 0 else 0.0
    viable = gross_margin >= _VIABILITY_MARGIN

    return {
        "land_cost_eur_per_sqm": round(land_cost_per_sqm, 1),
        "sale_price_eur_per_sqm_gfa": round(sale_price, 1),
        "capex_eur_per_sqm_gfa": round(capex_per_sqm_gfa, 1),
        "far": far,
        "arbitrage_spread_eur_per_sqm": round(spread, 1),
        "gross_margin_pct": round(gross_margin * 100, 2),
        "viable": viable,
        "z_score": 0.0,          # filled after normalization
        "arbitrage_tier": "C",   # filled after normalization
    }


def _land_cost(candidate: dict[str, Any]) -> float:
    """Land cost per m² site area in EUR."""
    area = _sf(candidate.get("area_sqm") or candidate.get("registered_area_sqm")) or 500.0
    price = _sf(candidate.get("total_asking_price"))
    gdv = _sf(candidate.get("gdv"))

    if price and price > 0 and area > 0:
        # Assume listing price is in local currency; price_per_sqm may already be EUR-normalized
        ppsm = _sf(candidate.get("price_per_sqm"))
        if ppsm and 50 < ppsm < 20_000:
            return ppsm
        return price / area

    if gdv and gdv > 0:
        # Use 25% of GDV as land residual (conservative land residual method)
        return (gdv * 0.25) / area

    # Fallback: GDV-based oracle valuation
    oracle_val = _sf(candidate.get("oracle_land_value_per_sqm"))
    if oracle_val:
        return oracle_val

    return 0.0  # unknown → spread = revenue - capex (land appears "free" = residual method)


def _sale_price(
    candidate: dict[str, Any],
    country_iso2: str,
    demand_profile: dict[str, Any],
) -> float:
    """Modular housing sale price per m² GFA in EUR."""
    # TOD premium factor
    tod_factor = _sf(candidate.get("tod_premium_factor")) or 1.0

    # Benchmark base price
    base = _SALE_PRICE_BENCHMARKS.get(country_iso2, _DEFAULT_SALE_PRICE)

    # Demand regime modifier: hot = +15%, cold = -10%
    regime = str(demand_profile.get("demand_regime", "neutral"))
    regime_mod = {"hot": 1.15, "neutral": 1.0, "cold": 0.90}.get(regime, 1.0)

    # Neighborhood quality modifier (from street view audit)
    sv = candidate.get("street_view_audit") or {}
    nq = _sf(sv.get("neighborhood_quality"))
    nq_mod = 1.0 + (((nq or 3.0) - 3.0) / 3.0) * 0.10  # ±10% for quality 1-5

    return base * tod_factor * regime_mod * nq_mod


def _default_capex(country_iso2: str) -> float:
    """Static CAPEX fallback (all-in EUR/m² GFA) when ConstructionCostAgent hasn't run."""
    fallback = {"MY": 600, "SG": 2800, "TH": 900, "VN": 580, "ID": 540, "PH": 650}
    return float(fallback.get(country_iso2, 650))


def _tier(z: float) -> str:
    if z >= 1.5:
        return "A+"
    if z >= 0.5:
        return "A"
    if z >= -0.5:
        return "B"
    if z >= -1.5:
        return "C"
    return "D"


def _sf(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return f if f == f else None  # noqa: PLR0124
    except (TypeError, ValueError):
        return None


__all__ = ["SpatialArbitrageAgent"]
