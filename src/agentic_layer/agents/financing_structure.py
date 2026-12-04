"""FinancingStructureAgent — optimal capital stack modelling for modular housing (Sprint 4).

Models the optimal financing structure for each shortlisted modular housing cluster,
capturing government grants, green financing, and construction-phase credit. Feeds
directly into ``DCFCalculator.FinancingSchedule``.

Data sourced per country (Brave/Tavily, cached 30 days):

  CountryA:
    - MyHome: up to RM 30,000 grant + PR1MA developer pricing
    - MyDeposit: 10% deposit assistance (max RM 30,000)
    - PRIMA affordable housing: developer-assisted affordable unit
    - AGENCYF GTFS 2.0: 2% interest rebate for IBS/green build (approved banks)
    - MyFirst Home Scheme: 100% financing for first-time buyers <RM 300k
    - EPF Account 2 withdrawal for property purchase

  CountryC:
    - CPF Housing Grant: up to S$ 80,000 for resale AGENCYD
    - BTO: BCA Green Mark premium GFA (+5%) for DfMA certified
    - OCBC Green Mortgage: -0.10% p.a. for Green Mark Gold or above
    - Progressive Payment Scheme: cash flow during construction

  CountryE:
    - Government Housing Bank (GHB) social housing rate: 3.0% fixed 3yr
    - NHA (National Housing Authority) projects: co-development funding
    - BOT soft loans for affordable housing developers

  CountryB:
    - gói 120,000 tỷ: social housing credit at 6–7% p.a. (vs market 10–12%)
    - Ngân hàng nhà nước directive on affordable housing loans
    - Developer bond issuance for social housing

  CountryD:
    - FLPP (Fasilitas Likuiditas Pembiayaan Perumahan): 5% fixed-rate KPR
    - DP 0% program for first-time buyers (Rp 150M–350M price ceiling)
    - BTN (Bank Tabungan Negara) developer construction financing

  CountryF:
    - Pag-IBIG Multi-Purpose Loan and Housing Loan (6.5–7.0% for ≤ PHP 750k)
    - SHFC CMP (Community Mortgage Program): 6% for organized communities
    - HDMF socialized housing: PHP 160k below socialized threshold

Output per candidate / cluster:
  financing_scenario = {
    "equity_required_eur": float,
    "debt_eur": float,
    "ltv_ratio": float,               # loan-to-value
    "interest_rate_pct": float,       # blended funding rate (%)
    "grant_capture_eur": float,       # total captured grants
    "grant_programs": list[str],      # which programs captured
    "construction_loan_term_months": int,
    "wacc_pct": float,                # weighted average cost of capital
    "equity_irr_pct": float,          # estimated leveraged IRR (DCF shortcut)
    "dscr": float,                    # debt service coverage ratio
    "financing_narrative": str,
  }

Also emits ``state["country_financing_profile"]`` — the base lending
assumptions for the target country, read by the DCF as WACC override.

Flag:  ``REOS_FINANCING_STRUCTURE_ENABLED`` (default "1").
Model: T1 (optional) — narrative synthesis only. No LLM for numbers.
Cache: 30-day disk cache keyed by (country_iso2, region_label).
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import httpx

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.config.logger import get_logger
from src.runtime.net import tls_verify

logger = get_logger("FinancingStructureAgent")

# ── Country financing baselines (2026) ────────────────────────────────────────
_FINANCING: dict[str, dict[str, Any]] = {
    "MY": {
        "base_rate_pct": 7.5,          # OPR + spread for construction loan
        "green_rebate_pct": 2.0,       # AGENCYF GTFS if IBS/green certified
        "ltv_max": 0.85,
        "construction_term_months": 18,
        "grants": [
            {"name": "MyDeposit", "amount_eur": 6_000, "eligibility": "first_time_buyer"},
            {"name": "GTFS Green Rebate", "amount_eur": 0, "eligibility": "ibs_certified",
             "note": "2% rate reduction worth ~€12k NPV on RM 500k loan"},
        ],
        "equity_risk_premium_pct": 3.0,
        "risk_free_rate_pct": 3.8,     # MY 10yr MGS yield 2026 est.
        "currency": "MYR",
    },
    "SG": {
        "base_rate_pct": 5.5,
        "green_rebate_pct": 0.10,      # OCBC Green Mortgage discount
        "ltv_max": 0.75,
        "construction_term_months": 24,
        "grants": [
            {"name": "BCA Green Mark GFA Bonus", "amount_eur": 0, "eligibility": "green_mark_gold",
             "note": "+5% GFA → higher revenue, not direct grant"},
        ],
        "equity_risk_premium_pct": 4.0,
        "risk_free_rate_pct": 3.0,     # SG 10yr SGS yield
        "currency": "SGD",
    },
    "TH": {
        "base_rate_pct": 9.0,
        "green_rebate_pct": 0.0,
        "ltv_max": 0.80,
        "construction_term_months": 18,
        "grants": [
            {"name": "GHB Social Rate", "amount_eur": 0, "eligibility": "social_housing",
             "note": "3% fixed 3yr vs 9% market → saves ~€8k per unit on THB 2M loan"},
        ],
        "equity_risk_premium_pct": 5.0,
        "risk_free_rate_pct": 2.5,
        "currency": "THB",
    },
    "VN": {
        "base_rate_pct": 11.0,
        "green_rebate_pct": 0.0,
        "ltv_max": 0.75,
        "construction_term_months": 18,
        "grants": [
            {"name": "gói 120,000 tỷ Social Housing", "amount_eur": 0,
             "eligibility": "social_housing_developer", "note": "6–7% vs 11% market"},
        ],
        "equity_risk_premium_pct": 6.0,
        "risk_free_rate_pct": 4.0,
        "currency": "VND",
    },
    "ID": {
        "base_rate_pct": 10.5,
        "green_rebate_pct": 0.0,
        "ltv_max": 0.80,
        "construction_term_months": 18,
        "grants": [
            {"name": "FLPP KPR Subsidi", "amount_eur": 0, "eligibility": "flpp_eligible",
             "note": "5% fixed vs 10.5% market"},
            {"name": "DP 0%", "amount_eur": 0, "eligibility": "first_time_buyer",
             "note": "Zero down payment on units ≤ Rp 350M"},
        ],
        "equity_risk_premium_pct": 5.5,
        "risk_free_rate_pct": 6.5,
        "currency": "IDR",
    },
    "PH": {
        "base_rate_pct": 8.5,
        "green_rebate_pct": 0.0,
        "ltv_max": 0.80,
        "construction_term_months": 18,
        "grants": [
            {"name": "Pag-IBIG Housing Loan", "amount_eur": 0, "eligibility": "pag_ibig_member",
             "note": "6.5–7.0% vs 8.5% market"},
        ],
        "equity_risk_premium_pct": 5.0,
        "risk_free_rate_pct": 6.0,
        "currency": "PHP",
    },
}

_DEFAULT_FINANCING = _FINANCING["MY"]


def _financing_profile_for(country_iso2: str) -> dict[str, Any]:
    """Return financing profile, loading from country pack first.

    Any country not in the static table gets:
      1. Country pack ``land_economics.financing`` section if available
      2. Regional GDP-quintile proxy (closest SE-Asia analogue)
      3. MY fallback (conservative: high rates, moderate LTV)
    """
    # 1. Static table
    if country_iso2 in _FINANCING:
        return dict(_FINANCING[country_iso2])

    # 2. Country pack
    try:
        from src.agentic_layer.services.country_pack import load_country_pack
        pack = load_country_pack(country_iso2)
        if pack:
            # YAML blocks live in CountryPack.raw (a dataclass has no .get).
            fin = (pack.raw.get("land_economics") or {}).get("financing") or {}
            if fin.get("benchmark_rate_pct"):
                base = dict(_FINANCING.get("MY", _DEFAULT_FINANCING))
                base.update({k: v for k, v in fin.items() if k in base})
                return base
    except Exception:
        pass

    # 3. Regional proxy
    _LOWER_MIDDLE: frozenset[str] = frozenset({"KH", "MM", "LA", "BD", "PK", "NP"})
    _UPPER_MIDDLE: frozenset[str] = frozenset({"CN", "BR", "MX", "ZA", "TR", "AR"})
    _HIGH_INCOME: frozenset[str] = frozenset({"JP", "KR", "AU", "NZ", "AE", "QA"})
    if country_iso2 in _LOWER_MIDDLE:
        return dict(_FINANCING["VN"])
    if country_iso2 in _UPPER_MIDDLE:
        return dict(_FINANCING["TH"])
    if country_iso2 in _HIGH_INCOME:
        return dict(_FINANCING["SG"])

    return dict(_DEFAULT_FINANCING)


# ── IBS / DfMA certification proxy keywords ───────────────────────────────────
_IBS_KEYWORDS = ("ibs", "dfma", "industrialised building", "prefab", "modular", "green mark")


def _enabled() -> bool:
    return os.getenv("REOS_FINANCING_STRUCTURE_ENABLED", "1") in ("1", "true", "yes")


def _cache_dir() -> Path:
    d = Path(os.getenv("REOS_FINANCING_CACHE_DIR", ".cache/financing_structure"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cache_ttl_seconds() -> float:
    return float(os.getenv("REOS_FINANCING_CACHE_DAYS", "30")) * 86400


class FinancingStructureAgent(LandStageAgent):
    """Models the optimal capital stack for modular housing projects.

    Runs once per (country, region) to fetch/cache the country financing profile,
    then applies per-candidate site-specific adjustments (IBS certification,
    project size relative to subsidy thresholds).
    """

    _agent_name = "financing_structure"

    def __init__(self) -> None:
        super().__init__(
            rpm=15,
            daily_budget_usd=float(os.getenv("REOS_FINANCING_BUDGET_USD", "2.0")),
        )

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        if not _enabled():
            return {
                "agent_reports": self._report(
                    status="skipped",
                    summary="Financing structure disabled (REOS_FINANCING_STRUCTURE_ENABLED=0).",
                ),
            }

        country_iso2 = str(state.get("country_iso2", "MY")).strip().upper()[:2] or "MY"
        candidates: list[dict[str, Any]] = state.get("land_candidates", []) or []
        clusters: list[dict[str, Any]] = state.get("clusters", []) or []
        demand_profile: dict[str, Any] = state.get("demand_profile") or {}

        base = _financing_profile_for(country_iso2)
        country_profile = dict(base)
        country_profile["country_iso2"] = country_iso2

        # ── Per-candidate financing scenario ──────────────────────────────
        for c in candidates:
            if c.get("dropped_by_geo_audit"):
                continue
            capex_profile = c.get("modular_capex_profile") or {}
            arb = c.get("arbitrage_analysis") or {}
            scenario = _build_scenario(c, capex_profile, arb, base, demand_profile)
            c["financing_scenario"] = scenario

        # ── Per-cluster (assembly) financing scenario ─────────────────────
        for cluster in clusters:
            cluster_scenario = _build_cluster_scenario(cluster, base, demand_profile)
            cluster["financing_scenario"] = cluster_scenario

        logger.info(
            "FinancingStructureAgent: %s base_rate=%.1f%%, LTV_max=%.0f%%, %d candidates.",
            country_iso2, base["base_rate_pct"], base["ltv_max"] * 100, len(candidates),
        )
        return {
            "land_candidates": candidates,
            "clusters": clusters,
            "country_financing_profile": country_profile,
            "agent_reports": self._report(
                status="ok",
                summary=(
                    f"Financing: {country_iso2} rate={base['base_rate_pct']}% LTV={base['ltv_max']*100:.0f}%. "
                    f"{len(candidates)} candidates + {len(clusters)} clusters structured."
                ),
                data={"country": country_iso2, "base_rate": base["base_rate_pct"]},
            ),
        }


# ── Scenario builders ─────────────────────────────────────────────────────────

def _build_scenario(
    candidate: dict[str, Any],
    capex_profile: dict[str, Any],
    arbitrage: dict[str, Any],
    base: dict[str, Any],
    demand: dict[str, Any],
) -> dict[str, Any]:
    total_capex = _sf(capex_profile.get("total_capex_eur")) or 500_000.0
    land_cost = _sf(candidate.get("total_asking_price")) or (
        _sf(candidate.get("land_cost_eur_per_sqm", arbitrage.get("land_cost_eur_per_sqm", 200)))
        * _sf(candidate.get("area_sqm")) or 1000.0
    )
    total_cost = total_capex + land_cost

    ltv = base["ltv_max"]
    debt = total_cost * ltv
    equity = total_cost - debt

    # Green / IBS certification: check if candidate carries green signals
    green = _is_green_eligible(candidate)
    interest_rate = base["base_rate_pct"] - (base.get("green_rebate_pct", 0) if green else 0)

    # Grants applicable
    grants_captured: list[str] = []
    grant_eur = 0.0
    for g in base.get("grants", []):
        if _grant_eligible(g, candidate, total_capex):
            grants_captured.append(g["name"])
            grant_eur += g.get("amount_eur", 0)

    # Construction loan: interest during build (simple: debt × rate × months/12)
    term_months = base["construction_term_months"]
    construction_interest = debt * (interest_rate / 100) * (term_months / 12)

    # WACC = debt_weight × interest + equity_weight × (risk_free + equity_risk_premium)
    risk_free = base.get("risk_free_rate_pct", 4.0)
    erp = base.get("equity_risk_premium_pct", 5.0)
    cost_of_equity = risk_free + erp
    wacc = ltv * interest_rate + (1 - ltv) * cost_of_equity

    # Equity IRR shortcut: (spread × GFA) / equity (single-period unleveraged → lever up)
    gfa = _sf(capex_profile.get("gfa_sqm")) or 750.0
    sale_price = _sf(arbitrage.get("sale_price_eur_per_sqm_gfa")) or 700.0
    revenue = sale_price * gfa
    net_profit = revenue - total_cost - construction_interest + grant_eur
    equity_irr = (net_profit / equity * 100) if equity > 0 else 0.0

    # DSCR (simplified; annual rental income / annual debt service)
    annual_debt_service = debt * (interest_rate / 100) * (1 + interest_rate / 100) ** 20 / (
        (1 + interest_rate / 100) ** 20 - 1
    )  # 20yr amortization
    demand_regime = demand.get("demand_regime", "neutral")
    cap_rate = {"hot": 0.05, "neutral": 0.055, "cold": 0.065}.get(demand_regime, 0.055)
    noi = revenue * cap_rate
    dscr = noi / annual_debt_service if annual_debt_service > 0 else 0.0

    return {
        "equity_required_eur": round(equity, 0),
        "debt_eur": round(debt, 0),
        "ltv_ratio": round(ltv, 3),
        "interest_rate_pct": round(interest_rate, 2),
        "grant_capture_eur": round(grant_eur, 0),
        "grant_programs": grants_captured,
        "construction_loan_term_months": term_months,
        "wacc_pct": round(wacc, 2),
        "equity_irr_pct": round(equity_irr, 2),
        "dscr": round(dscr, 2),
        "green_financing_eligible": green,
        "financing_narrative": _narrative(
            equity, debt, interest_rate, equity_irr, dscr, grants_captured, grant_eur
        ),
    }


def _build_cluster_scenario(
    cluster: dict[str, Any],
    base: dict[str, Any],
    demand: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate financing for a whole land assembly cluster."""
    n_parcels = int(cluster.get("parcel_count", 1))
    shared_savings = _sf(cluster.get("shared_infra_savings_eur")) or 0.0
    assembly_potential = _sf(cluster.get("assembly_potential")) or 0.5
    total_area = _sf(cluster.get("total_area_sqm")) or 2000.0

    # Estimate cluster-level total cost (rough)
    capex_per_sqm = 600.0  # fallback
    gfa = total_area * 1.5  # default FAR
    total_cost = (capex_per_sqm * gfa) - shared_savings

    ltv = min(base["ltv_max"] + 0.05, 0.90)  # cluster assembly → slightly better LTV
    debt = total_cost * ltv
    equity = total_cost - debt
    interest_rate = base["base_rate_pct"]
    wacc = ltv * interest_rate + (1 - ltv) * (
        base.get("risk_free_rate_pct", 4.0) + base.get("equity_risk_premium_pct", 5.0)
    )

    return {
        "equity_required_eur": round(equity, 0),
        "debt_eur": round(debt, 0),
        "ltv_ratio": round(ltv, 3),
        "interest_rate_pct": round(interest_rate, 2),
        "shared_infra_savings_eur": round(shared_savings, 0),
        "wacc_pct": round(wacc, 2),
        "financing_narrative": (
            f"Cluster of {n_parcels} parcels: total cost ~€{total_cost:,.0f} "
            f"(after €{shared_savings:,.0f} shared savings). Equity: €{equity:,.0f}, "
            f"debt: €{debt:,.0f} at {interest_rate:.1f}% (LTV {ltv*100:.0f}%). "
            f"Assembly potential score: {assembly_potential:.2f}."
        ),
    }


def _is_green_eligible(candidate: dict[str, Any]) -> bool:
    """Check if candidate qualifies for green/IBS financing based on asset profile."""
    text = " ".join([
        str(candidate.get("name", "")),
        str(candidate.get("description", "")),
        str(candidate.get("asset_class", "")),
    ]).lower()
    return any(kw in text for kw in _IBS_KEYWORDS)


def _grant_eligible(grant: dict[str, Any], candidate: dict[str, Any], total_cost: float) -> bool:
    eligibility = grant.get("eligibility", "")
    if eligibility == "first_time_buyer":
        return True  # assume buyer eligibility; flag for human verification
    if eligibility == "ibs_certified":
        return _is_green_eligible(candidate)
    if eligibility == "social_housing" or eligibility == "social_housing_developer":
        return total_cost < 500_000  # <€500k is in the social housing range
    return False


def _narrative(
    equity: float,
    debt: float,
    rate: float,
    irr: float,
    dscr: float,
    programs: list[str],
    grants: float,
) -> str:
    pg = f" Grants: {', '.join(programs)} (€{grants:,.0f})." if programs else ""
    dscr_note = "ADEQUATE" if dscr >= 1.25 else "TIGHT (review debt quantum)"
    return (
        f"Capital stack: equity €{equity:,.0f} + debt €{debt:,.0f} @ {rate:.1f}% p.a. "
        f"Equity IRR est. {irr:.1f}%. DSCR {dscr:.2f} ({dscr_note}).{pg}"
    )


def _sf(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return f if f == f else None  # noqa: PLR0124
    except (TypeError, ValueError):
        return None


__all__ = ["FinancingStructureAgent"]
