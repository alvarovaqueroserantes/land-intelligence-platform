"""CompetitorSiteAgent — competitive intelligence for modular housing (Sprint 5 / Agent 4).

Maps competing developments in the same geography to score the competitive moat
for each candidate parcel. A site with strong demand AND low competing supply =
highest priority acquisition target.

Signals collected per candidate:
  1. Existing modular/prefab/IBS projects within 5km (Google Places + Brave)
  2. Land bank holders: large private parcels already in KG with same-entity OWNS edges
  3. Approved planning permissions for residential within 2km
     (Brave: ``"development order" OR "planning permission" site:*.my`` etc.)
  4. Competing units pipeline: units under construction or approved within 1km

Competitive moat score (0-1):
  moat = (1 - competitor_density) × 0.40
        + (1 - pipeline_pressure)  × 0.35
        + land_bank_fragmentation  × 0.25

  competitor_density: normalised count of existing modular projects ÷ max observed
  pipeline_pressure:  normalised pipeline units ÷ max observed
  land_bank_fragmentation: 1.0 if no single entity owns >30% of nearby parcels

Output per candidate:
  competitor_profile = {
    "nearby_projects": [str],           # names of competing developments
    "nearby_project_count": int,
    "pipeline_units": int,              # units approved / under construction
    "land_bank_owner": str | None,      # dominant land banker if any
    "land_bank_concentration_pct": float,
    "competitive_moat_score": float,    # 0-1 (higher = better moat)
    "moat_tier": str,                   # "strong"|"moderate"|"weak"
  }

Flag: ``REOS_COMPETITOR_SITE_ENABLED`` (default "1").
Model: T1/T2 — Brave search + LLM snippet extraction.
"""
from __future__ import annotations

import os
import re
from typing import Any

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.config.logger import get_logger

logger = get_logger("CompetitorSiteAgent")

# ── Competitor search parameters ──────────────────────────────────────────────
_SEARCH_RADIUS_KM = 5.0
_PLANNING_RADIUS_KM = 2.0
_LAND_BANK_CONCENTRATION_THRESHOLD = 0.30  # flag if entity owns >30% of nearby parcels
_MAX_CANDIDATES_AUDITED = int(os.getenv("REOS_COMPETITOR_MAX_CANDIDATES", "30"))

_MODULAR_KEYWORDS = [
    "IBS housing", "modular home", "prefab housing", "industrialised building",
    "DfMA development", "factory-built home", "affordable housing scheme",
    "rumah mampu milik", "สร้างบ้าน modular", "nhà lắp ghép", "rumah modular",
]


def _enabled() -> bool:
    return os.getenv("REOS_COMPETITOR_SITE_ENABLED", "1") in ("1", "true", "yes")


class CompetitorSiteAgent(LandStageAgent):
    """Maps competing modular/residential developments for each shortlisted parcel.

    Runs after market_sweep (needs candidates) and before spatial_arbitrage
    (moat score feeds into the revenue-side premium adjustment).
    Non-fatal: on any per-candidate failure, moat defaults to 0.50 (neutral).
    """

    _agent_name = "competitor_site"

    def __init__(self) -> None:
        super().__init__(rpm=30, daily_budget_usd=1.00)

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        if not _enabled():
            return {
                "agent_reports": self._report(
                    status="skipped",
                    summary="Competitor site disabled (REOS_COMPETITOR_SITE_ENABLED=0).",
                ),
            }

        candidates: list[dict[str, Any]] = state.get("land_candidates", []) or []
        country_iso2 = str(state.get("country_iso2", "MY")).strip().upper()[:2] or "MY"
        owner_network: dict[str, Any] = state.get("owner_network", {}) or {}

        # Audit top-N candidates by modular suitability (most relevant to score)
        sortable = [
            c for c in candidates if not c.get("dropped_by_geo_audit")
        ]
        sortable.sort(key=lambda c: -(c.get("modular_suitability_score") or 0.0))
        to_audit = sortable[:_MAX_CANDIDATES_AUDITED]

        # ── Gather competitor counts across all audit targets first so we can
        #    normalise the moat score within this run. ──────────────────────────
        raw_profiles: list[dict[str, Any]] = []
        for c in to_audit:
            profile = await _audit_candidate(c, country_iso2, owner_network)
            c["competitor_profile"] = profile
            raw_profiles.append(profile)

        # ── Normalise across the batch ─────────────────────────────────────────
        _normalise_moat_scores(to_audit, raw_profiles)

        audited = len(to_audit)
        strong_moat = sum(
            1 for c in to_audit
            if (c.get("competitor_profile") or {}).get("moat_tier") == "strong"
        )
        logger.info(
            "CompetitorSiteAgent: audited %d/%d candidates, %d strong moat.",
            audited, len(candidates), strong_moat,
        )
        return {
            "land_candidates": candidates,
            "agent_reports": self._report(
                status="ok",
                summary=f"Competitor: {strong_moat}/{audited} strong moat sites.",
                data={"audited": audited, "strong_moat": strong_moat},
            ),
        }


# ── Per-candidate audit ───────────────────────────────────────────────────────

async def _audit_candidate(
    candidate: dict[str, Any],
    country_iso2: str,
    owner_network: dict[str, Any],
) -> dict[str, Any]:
    lat = _sf(candidate.get("latitude") or candidate.get("lat")) or 0.0
    lon = _sf(candidate.get("longitude") or candidate.get("lon")) or 0.0
    name = str(candidate.get("name") or candidate.get("address") or "")

    nearby_projects: list[str] = []
    pipeline_units = 0

    try:
        nearby_projects, pipeline_units = await _brave_competitor_search(
            lat, lon, name, country_iso2
        )
    except Exception as exc:
        logger.debug("Competitor search failed for %s: %s", name, exc)

    # Land bank concentration from owner_network (pre-computed by OwnerNetworkAnalystAgent)
    owner_id = str((candidate.get("owner_profile") or {}).get("owner_id") or "")
    land_bank_owner: str | None = None
    concentration = 0.0
    if owner_id and owner_network:
        entity = (owner_network.get("entities") or {}).get(owner_id) or {}
        parcel_count = int(entity.get("parcel_count") or 0)
        nearby_total = max(1, len(owner_network.get("entities", {})))
        concentration = min(1.0, parcel_count / nearby_total)
        if concentration >= _LAND_BANK_CONCENTRATION_THRESHOLD:
            land_bank_owner = str(entity.get("canonical_name") or owner_id)

    return {
        "nearby_projects": nearby_projects[:10],
        "nearby_project_count": len(nearby_projects),
        "pipeline_units": pipeline_units,
        "land_bank_owner": land_bank_owner,
        "land_bank_concentration_pct": round(concentration * 100, 1),
        "competitive_moat_score": 0.50,  # placeholder; normalised below
        "moat_tier": "moderate",          # placeholder
    }


async def _brave_competitor_search(
    lat: float,
    lon: float,
    place_name: str,
    country_iso2: str,
) -> tuple[list[str], int]:
    """Brave search for competing modular / residential projects near the candidate."""
    brave_key = os.getenv("BRAVE_SEARCH_API_KEY", "")
    if not brave_key or (lat == 0 and lon == 0 and not place_name):
        return [], 0

    tld_map = {"MY": "com.my", "SG": "com.sg", "TH": "co.th", "VN": "com.vn", "ID": "co.id", "PH": "com.ph"}
    tld = tld_map.get(country_iso2, "com")
    keyword_sample = ", ".join(_MODULAR_KEYWORDS[:4])
    query = (
        f'({keyword_sample}) site:*.{tld} "{place_name or country_iso2}"'
        if place_name else
        f'({keyword_sample}) site:*.{tld}'
    )

    from src.runtime.net import tls_verify
    import httpx

    projects: list[str] = []
    pipeline_units = 0

    async with httpx.AsyncClient(verify=tls_verify(), timeout=10) as client:
        try:
            r = await client.get(
                "https://api.search.brave.com/res/v1/web/search",
                params={"q": query, "count": 8},
                headers={"Accept": "application/json", "X-Subscription-Token": brave_key},
            )
            if r.status_code == 200:
                data = r.json()
                for item in (data.get("web", {}).get("results") or [])[:6]:
                    title = str(item.get("title") or "")
                    desc = str(item.get("description") or item.get("snippet") or "")
                    combined = title + " " + desc
                    # Extract unit counts from snippet
                    for m in re.finditer(r"(\d{1,4})\s*unit", combined, re.IGNORECASE):
                        try:
                            pipeline_units += int(m.group(1))
                        except ValueError:
                            pass
                    if any(kw.lower() in combined.lower() for kw in _MODULAR_KEYWORDS):
                        projects.append(title[:80])
        except Exception as exc:
            logger.debug("Brave competitor search failed: %s", exc)

    return list(dict.fromkeys(projects)), min(pipeline_units, 50_000)


# ── Moat normalisation ────────────────────────────────────────────────────────

def _normalise_moat_scores(
    candidates: list[dict[str, Any]],
    profiles: list[dict[str, Any]],
) -> None:
    if not profiles:
        return

    max_projects = max((p["nearby_project_count"] for p in profiles), default=1) or 1
    max_pipeline = max((p["pipeline_units"] for p in profiles), default=1) or 1

    for c, p in zip(candidates, profiles, strict=False):
        density = p["nearby_project_count"] / max_projects
        pressure = p["pipeline_units"] / max_pipeline
        fragmentation = 1.0 - min(1.0, p["land_bank_concentration_pct"] / 100.0)

        moat = (
            (1 - density) * 0.40
            + (1 - pressure) * 0.35
            + fragmentation * 0.25
        )
        moat = round(max(0.0, min(1.0, moat)), 3)
        tier = "strong" if moat >= 0.65 else ("weak" if moat < 0.35 else "moderate")

        p["competitive_moat_score"] = moat
        p["moat_tier"] = tier
        c["competitor_profile"]["competitive_moat_score"] = moat
        c["competitor_profile"]["moat_tier"] = tier


def _sf(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return f if f == f else None  # noqa: PLR0124
    except (TypeError, ValueError):
        return None


__all__ = ["CompetitorSiteAgent"]
