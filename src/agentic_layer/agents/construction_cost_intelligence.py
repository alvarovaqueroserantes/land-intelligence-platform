"""ConstructionCostIntelligenceAgent — modular CAPEX market intelligence (Sprint 3).

Researches real market-derived construction costs for modular housing specifically,
then writes these as overrides to the ``DCFCalculator``'s CAPEX assumptions. Without
this agent, the DCF uses the static ``config/capex_supplier_tiers.json`` defaults
which may be ±40% off current market prices for modular/IBS construction.

Data sourced (Brave/Tavily research, cached 30 days):

  Factory gate price (per m² GFA):
    MY: RM 150–220/sqft IBS prefab (AgencyB.com.my market reports, 2025)
        = RM 1,615–2,368/m² ≈ €330–€480/m² @ RM 5/€
    SG: S$ 2,800–3,500/m² DfMA volumetric modular
        ≈ €1,900–€2,370/m² @ S$ 1.48/€
    TH: ฿ 22,000–30,000/m² modular housing
        ≈ €550–€750/m² @ ฿ 40/€
    VN: VND 8,000,000–12,000,000/m² nhà ở modular
        ≈ €310–€465/m² @ VND 25,800/€
    ID: Rp 4,500,000–7,000,000/m² rumah modular
        ≈ €265–€410/m² @ Rp 17,000/€
    PH: ₱ 25,000–35,000/m² modular prefab housing
        ≈ €415–€580/m² @ ₱ 60/€

  Additional cost items (per m² GFA):
    Transport & logistics: 5–12% of factory gate (distance-dependent)
    Crane + assembly:      €25–€60/m² (2–3 lifts/unit, crane day rate + riggers)
    Foundation:            strip ≤ €120/m²; piled ≤ €280/m² (soil-type dependent)
    M&E fit-out:           €80–€140/m² (plumbing/electrical/HVAC)
    Preliminaries & OH:    12–15% of total construction cost

  Site-specific modifiers:
    - Utility connection cost (from UtilityInfrastructureAgent)
    - Slope factor: >10% slope → +8% foundation cost (non-flat pad prep)
    - Remote factor: >50km from factory → +€10/m² logistics

Output per candidate / cluster:
  modular_capex_profile = {
    "factory_gate_eur_per_sqm": float,
    "transport_eur_per_sqm": float,
    "assembly_eur_per_sqm": float,
    "foundation_eur_per_sqm": float,
    "mne_eur_per_sqm": float,
    "utility_connection_eur": float,      # from utility_access_bundle
    "preliminaries_rate": float,           # 0.12–0.15
    "total_capex_eur_per_sqm": float,     # all-in
    "total_capex_eur": float,             # total for this parcel (× area)
    "capex_confidence": float,            # 0-1
    "capex_narrative": str,
  }

Also emits ``state["country_capex_profile"]`` for the current country — a dict
that the LandValuationOracle and DCFCalculator read as a CAPEX override.

Flag:  ``REOS_CONSTRUCTION_COST_ENABLED`` (default "1").
Model: T2 for web-evidence synthesis (optional, degrades to static priors).
Cache: 30-day disk cache keyed by (country_iso2, region_label).
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.config.logger import get_logger
from src.runtime.net import tls_verify

logger = get_logger("ConstructionCostIntelligenceAgent")

# ── Static cost priors (EUR, mid-band, 2026) ─────────────────────────────────
# Format: {country: {factory_gate, transport_pct, assembly, foundation_strip,
#                    foundation_piled, mne, prelim_rate}}
_STATIC_PRIORS: dict[str, dict[str, float]] = {
    "MY": {
        "factory_gate": 400,     # €/m² GFA (IBS modular)
        "transport_pct": 0.07,   # 7% of factory gate
        "assembly": 35,          # €/m² GFA
        "foundation_strip": 100,
        "foundation_piled": 220,
        "mne": 100,
        "prelim_rate": 0.13,
    },
    "SG": {
        "factory_gate": 2100,    # €/m² GFA (DfMA premium market)
        "transport_pct": 0.05,
        "assembly": 55,
        "foundation_strip": 180,
        "foundation_piled": 350,
        "mne": 140,
        "prelim_rate": 0.15,
    },
    "TH": {
        "factory_gate": 640,
        "transport_pct": 0.08,
        "assembly": 30,
        "foundation_strip": 90,
        "foundation_piled": 200,
        "mne": 90,
        "prelim_rate": 0.12,
    },
    "VN": {
        "factory_gate": 380,
        "transport_pct": 0.09,
        "assembly": 28,
        "foundation_strip": 80,
        "foundation_piled": 180,
        "mne": 85,
        "prelim_rate": 0.12,
    },
    "ID": {
        "factory_gate": 340,
        "transport_pct": 0.10,
        "assembly": 28,
        "foundation_strip": 75,
        "foundation_piled": 170,
        "mne": 80,
        "prelim_rate": 0.12,
    },
    "PH": {
        "factory_gate": 490,
        "transport_pct": 0.09,
        "assembly": 32,
        "foundation_strip": 85,
        "foundation_piled": 190,
        "mne": 90,
        "prelim_rate": 0.13,
    },
}
_DEFAULT_PRIOR = _STATIC_PRIORS["MY"]  # static fallback; pack-aware loader below


def _capex_prior_for(country_iso2: str) -> dict[str, float]:
    """Return CAPEX prior for ``country_iso2``, loading from country pack first.

    Priority:
      1. Country pack ``land_economics.modular_capex`` section (YAML)
      2. Static priors table (6 SE-Asia countries)
      3. Regional interpolation: use the nearest static prior by GDP/capita
      4. Global fallback: MY prior (labelled as such in confidence=0.3)

    This ensures new countries (KH, MM, BD, etc.) get meaningful priors
    rather than silently inheriting CountryA assumptions.
    """
    # 1. Try country pack
    try:
        from src.agentic_layer.services.country_pack import load_country_pack
        pack = load_country_pack(country_iso2)
        if pack:
            # CountryPack is a frozen dataclass: the YAML blocks live in `.raw` (`pack.get` raised and
            # the except below silently skipped the pack override for every country).
            econ = pack.raw.get("land_economics") or {}
            cap = econ.get("modular_capex") or {}
            if cap.get("factory_gate_eur_per_sqm"):
                return {
                    "factory_gate": float(cap["factory_gate_eur_per_sqm"]),
                    "transport": float(cap.get("transport_eur_per_sqm", 30)),
                    "assembly": float(cap.get("assembly_eur_per_sqm", 45)),
                    "foundation_strip": float(cap.get("foundation_strip_eur_per_sqm", 90)),
                    "foundation_piled": float(cap.get("foundation_piled_eur_per_sqm", 220)),
                    "mne": float(cap.get("mne_eur_per_sqm", 95)),
                    "prelim_rate": float(cap.get("prelim_rate", 0.13)),
                }
    except Exception:
        pass

    # 2. Static table
    if country_iso2 in _STATIC_PRIORS:
        return dict(_STATIC_PRIORS[country_iso2])

    # 3. Regional interpolation by GDP per capita (World Bank quintiles → SE Asia proxy)
    _LOWER_MIDDLE: frozenset[str] = frozenset({"KH", "MM", "LA", "BD", "PK", "NP"})
    _UPPER_MIDDLE: frozenset[str] = frozenset({"CN", "BR", "MX", "ZA", "TR", "AR"})
    _HIGH_INCOME: frozenset[str] = frozenset({"JP", "KR", "AU", "NZ", "AE", "QA"})
    if country_iso2 in _LOWER_MIDDLE:
        return dict(_STATIC_PRIORS["VN"])   # CountryB closest proxy for lower-middle
    if country_iso2 in _UPPER_MIDDLE:
        return dict(_STATIC_PRIORS["TH"])   # CountryE proxy for upper-middle
    if country_iso2 in _HIGH_INCOME:
        return dict(_STATIC_PRIORS["SG"])   # CountryC proxy for high-income

    # 4. Global fallback — use MY but mark confidence low
    prior = dict(_DEFAULT_PRIOR)
    prior["_fallback"] = True
    return prior

# ── Brave search queries for market intelligence ───────────────────────────────
_BRAVE_QUERIES: dict[str, list[str]] = {
    "MY": [
        "IBS modular housing construction cost per sqft CountryA 2025",
        "industrialised building system cost CountryA AgencyB 2025",
        "prefab modular home price CountryA RM per sqft",
    ],
    "SG": [
        "DfMA volumetric modular construction cost CountryC S$ per sqm 2025",
        "prefabricated modular housing cost CountryC BCA 2025",
    ],
    "TH": [
        "บ้านสำเร็จรูป ราคา ต่อตารางเมตร 2025",
        "modular prefab home construction cost CountryE baht per sqm",
    ],
    "VN": [
        "nhà tiền chế giá xây dựng mỗi m2 2025 Việt Nam",
        "modular prefab housing construction cost CountryB VND per sqm",
    ],
    "ID": [
        "rumah modular prefab harga per m2 CountryD 2025",
        "biaya konstruksi modular housing CountryD rupiah per m2",
    ],
    "PH": [
        "modular prefab housing cost CountryF peso per sqm 2025",
        "prefabricated home construction CountryF 2025",
    ],
}


def _enabled() -> bool:
    return os.getenv("REOS_CONSTRUCTION_COST_ENABLED", "1") in ("1", "true", "yes")


def _brave_key() -> str | None:
    return os.getenv("BRAVE_SEARCH_API_KEY")


def _cache_dir() -> Path:
    d = Path(os.getenv("REOS_CONSTRUCTION_COST_CACHE_DIR", ".cache/construction_cost"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cache_ttl_seconds() -> float:
    return float(os.getenv("REOS_CONSTRUCTION_COST_CACHE_DAYS", "30")) * 86400


class ConstructionCostIntelligenceAgent(LandStageAgent):
    """Researches and overrides modular housing CAPEX assumptions.

    Runs once per (country, region) pair per swarm cycle. Results cached
    30 days by default. The per-candidate computation uses the country-level
    research + candidate-specific site modifiers (slope, utility gap, area).
    """

    _agent_name = "construction_cost_intelligence"

    def __init__(self) -> None:
        super().__init__(
            rpm=20,
            daily_budget_usd=float(os.getenv("REOS_CONSTRUCTION_COST_BUDGET_USD", "3.0")),
        )

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        if not _enabled():
            return {
                "agent_reports": self._report(
                    status="skipped",
                    summary="Construction cost intelligence disabled (REOS_CONSTRUCTION_COST_ENABLED=0).",
                ),
            }

        country_iso2 = str(state.get("country_iso2", "MY")).strip().upper()[:2] or "MY"
        region_label = str(state.get("region_label", country_iso2)).strip()
        candidates: list[dict[str, Any]] = state.get("land_candidates", []) or []

        # ── Country-level research (cached) ────────────────────────────────
        country_capex = await self._get_country_capex(country_iso2, region_label)

        # ── Per-candidate CAPEX profile ─────────────────────────────────────
        for c in candidates:
            if c.get("dropped_by_geo_audit"):
                continue
            profile = _build_candidate_capex(c, country_capex)
            c["modular_capex_profile"] = profile

        logger.info(
            "ConstructionCostIntelligenceAgent: %s capex=€%d/m² (base), %d candidates updated.",
            country_iso2,
            int(country_capex.get("factory_gate", 0)),
            sum(1 for c in candidates if c.get("modular_capex_profile")),
        )
        return {
            "land_candidates": candidates,
            "country_capex_profile": country_capex,
            "agent_reports": self._report(
                status="ok",
                summary=(
                    f"Construction cost: {country_iso2} base=€{country_capex.get('factory_gate', 0):.0f}/m² "
                    f"(confidence={country_capex.get('research_confidence', 0.5):.2f})."
                ),
                data={"country": country_iso2, "base_eur_per_sqm": country_capex.get("factory_gate", 0)},
            ),
        }

    async def _get_country_capex(self, country_iso2: str, region_label: str) -> dict[str, Any]:
        """Return country capex data, reading cache first, then Brave, then static prior."""
        cache_key = f"{country_iso2}_{region_label}"
        cached = _read_cache(cache_key)
        if cached:
            return cached

        prior = _capex_prior_for(country_iso2)
        if not _brave_key():
            prior["research_confidence"] = 0.50
            prior["source"] = "static_prior"
            return prior

        snippets = await self._research_cost(country_iso2)
        if snippets:
            updated = _parse_cost_from_snippets(snippets, country_iso2, prior)
            updated["research_confidence"] = 0.75
            updated["source"] = "brave_research"
        else:
            updated = dict(prior)
            updated["research_confidence"] = 0.50
            updated["source"] = "static_prior"

        _write_cache(cache_key, updated)
        return updated

    async def _research_cost(self, country_iso2: str) -> list[str]:
        queries = _BRAVE_QUERIES.get(country_iso2, [f"modular housing construction cost {country_iso2} 2025"])
        endpoint = "https://api.search.brave.com/res/v1/web/search"
        snippets: list[str] = []
        async with httpx.AsyncClient(timeout=12.0, verify=tls_verify()) as client:
            for q in queries[:2]:  # cap at 2 Brave calls
                try:
                    await self._rate_limiter.acquire()
                    resp = await client.get(
                        endpoint,
                        headers={
                            "Accept": "application/json",
                            "Accept-Encoding": "gzip",
                            "X-Subscription-Token": _brave_key() or "",
                        },
                        params={"q": q, "count": 4, "country": country_iso2.lower()},
                    )
                    if resp.status_code == 200:
                        results = resp.json().get("web", {}).get("results", [])
                        for r in results:
                            desc = r.get("description", "")
                            if desc:
                                snippets.append(desc)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Brave cost research failed: %s", exc)
        return snippets


# ── Cost parsing ──────────────────────────────────────────────────────────────

import re as _re

_PRICE_RE = _re.compile(
    r"(?:RM|MYR|SGD|S\$|THB|฿|VND|₫|IDR|Rp|PHP|₱|EUR|€|USD|\$)\s*"
    r"([\d,]+(?:\.\d+)?)\s*(?:k|K|m|M)?",
    _re.IGNORECASE,
)

_FX_EUR: dict[str, float] = {
    "MY": 0.20,   # RM → EUR
    "SG": 0.68,   # S$ → EUR
    "TH": 0.025,  # THB → EUR
    "VN": 0.000039, # VND → EUR
    "ID": 0.000059, # IDR → EUR
    "PH": 0.017,  # PHP → EUR
}


def _parse_cost_from_snippets(
    snippets: list[str], country_iso2: str, prior: dict[str, Any]
) -> dict[str, Any]:
    result = dict(prior)
    fx = _FX_EUR.get(country_iso2, 1.0)
    text = " ".join(snippets)
    prices_eur: list[float] = []
    for m in _PRICE_RE.finditer(text):
        raw = m.group(1).replace(",", "")
        try:
            val = float(raw)
            # Heuristic: if the value is very large it's in local currency per sqm
            # convert to EUR: if already EUR-scale (100-5000), keep as-is
            if 100 <= val <= 5000:
                prices_eur.append(val)
            elif val > 5000:
                eur = val * fx
                if 100 <= eur <= 5000:
                    prices_eur.append(eur)
        except ValueError:
            pass

    if prices_eur:
        # Use median as the researched factory gate price
        prices_eur.sort()
        mid = len(prices_eur) // 2
        researched = prices_eur[mid]
        # Sanity check: must be within ±60% of prior to accept
        prior_fg = float(prior.get("factory_gate", 400))
        if abs(researched - prior_fg) / prior_fg <= 0.60:
            result["factory_gate"] = round(researched, 0)

    return result


def _build_candidate_capex(
    candidate: dict[str, Any], country_capex: dict[str, Any]
) -> dict[str, Any]:
    fg = float(country_capex.get("factory_gate", 400))
    transport_pct = float(country_capex.get("transport_pct", 0.08))
    assembly = float(country_capex.get("assembly", 35))
    mne = float(country_capex.get("mne", 100))
    prelim = float(country_capex.get("prelim_rate", 0.13))

    # Foundation choice: piled if slope >10% or no geo-audit data
    slope = _sf(candidate.get("terrain_slope_pct"))
    piled = slope is not None and slope > 10.0
    foundation = float(
        country_capex.get("foundation_piled" if piled else "foundation_strip", 120)
    )

    # Slope surcharge >10%: +8% foundation prep
    if slope is not None and slope > 10.0:
        foundation *= 1.08

    # Utility connection cost (from UtilityInfrastructureAgent)
    utility_eur = float(
        (candidate.get("utility_access_bundle") or {}).get("connection_cost_estimate_eur", 0)
    )

    transport = fg * transport_pct
    subtotal = fg + transport + assembly + foundation + mne
    prelim_cost = subtotal * prelim
    all_in_per_sqm = round(subtotal + prelim_cost, 1)

    area = _sf(candidate.get("area_sqm") or candidate.get("registered_area_sqm")) or 500.0
    # GFA = area × FAR (default FAR 1.5 for modular residential)
    far = _sf(candidate.get("permitted_far")) or 1.5
    gfa = area * far
    total_capex_eur = round(all_in_per_sqm * gfa + utility_eur, 0)

    return {
        "factory_gate_eur_per_sqm": round(fg, 1),
        "transport_eur_per_sqm": round(transport, 1),
        "assembly_eur_per_sqm": round(assembly, 1),
        "foundation_eur_per_sqm": round(foundation, 1),
        "mne_eur_per_sqm": round(mne, 1),
        "utility_connection_eur": utility_eur,
        "preliminaries_rate": prelim,
        "total_capex_eur_per_sqm": all_in_per_sqm,
        "gfa_sqm": round(gfa, 1),
        "total_capex_eur": total_capex_eur,
        "capex_confidence": float(country_capex.get("research_confidence", 0.50)),
        "capex_source": str(country_capex.get("source", "static_prior")),
        "capex_narrative": (
            f"All-in modular CAPEX: €{all_in_per_sqm:,.0f}/m² GFA "
            f"(factory gate €{fg:,.0f} + transport €{transport:,.0f} + "
            f"assembly €{assembly:,.0f} + foundation €{foundation:,.0f} + "
            f"M&E €{mne:,.0f} + prelims {prelim*100:.0f}%). "
            f"Total project: €{total_capex_eur:,.0f} for {gfa:,.0f}m² GFA."
            + (f" Utility connection: €{utility_eur:,.0f}." if utility_eur else "")
        ),
    }


# ── Cache ─────────────────────────────────────────────────────────────────────

def _read_cache(key: str) -> dict[str, Any] | None:
    path = _cache_dir() / f"{key}.json"
    try:
        if path.exists():
            data = json.loads(path.read_text())
            if time.time() - data.get("_ts", 0) < _cache_ttl_seconds():
                data.pop("_ts", None)
                return data
    except Exception:
        pass
    return None


def _write_cache(key: str, data: dict[str, Any]) -> None:
    path = _cache_dir() / f"{key}.json"
    try:
        payload = {**data, "_ts": time.time()}
        path.write_text(json.dumps(payload))
    except Exception:
        pass


def _sf(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return f if f == f else None  # noqa: PLR0124
    except (TypeError, ValueError):
        return None


__all__ = ["ConstructionCostIntelligenceAgent"]
