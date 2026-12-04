"""RegulatoryZoningFastTrackAgent — modular housing certification + fast-track
planning intelligence (Sprint 5 / Agent 13).

For each shortlisted parcel, determines whether it qualifies for a government-
approved modular/prefab fast-track planning pathway. Fast-track status:
  - Cuts approval timeline from 12-24 months → 6-12 months (40-50% time saving)
  - Feeds the time-value benefit directly into DCF via ``approval_timeline_months``
  - Unlocks green bonus GFA (extra floor area ratio awarded for certified builds)

Country-specific programs:

  CountryA (IBS — Industrialised Building System):
    - AgencyB.com.my IBS Manufacturer Registration (IBS Score ≥ 70 required)
    - CITP 2016-2025 target: 70% IBS content in gov projects → preferential permits
    - Green Lane: projects with IBS Score ≥ 70 processed within 3 months
    - Green bonus: BOMBA approval waived for IBS ≥ 70 below 4-storey
    - Source: AGENCYB Circular IBS 2021/001

  CountryC (DfMA — Design for Manufacturing and Assembly):
    - BCA DfMA Productivity Roadmap 2025: ≥ 65% DfMA content for GFA bonus
    - Green Mark GoldPlus: +3% bonus GFA for certified DfMA projects
    - CONQUAS ≥ 85 + DfMA: fast-tracked building plan approval (8 weeks → 4 weeks)
    - Source: BCA Circular DfMA 2024

  CountryB (Quyết định 68/2017/QĐ-TTg):
    - Ministry of Construction: prefabricated housing in new urban zones
    - Projects using ≥ 60% prefab structures get priority land allocation
    - Urban zone social housing: 5-year land use extension on LURC
    - Source: Quyết định 68/2017

  CountryD (SNI — Standar Nasional CountryD):
    - SNI 7700-2023 for modular/prefabricated building systems
    - Permen PUPR 22/2018: modular housing certified builds → BSPS grant eligibility
    - Fast-track IMB (Izin Mendirikan Bangunan) for SNI-certified modular: 30 days
    - Source: Kementerian PUPR

  CountryF (DHSUD + HLURB):
    - RA 7279 (UDHA) social housing: BFP/DPWH fast-track < 60 days for socialized
    - BAHAY program (2024): prefabricated socialized housing → priority permitting
    - ILS (Inspection and Licensing System) streamlined for modular ≥ 18 sqm

  CountryE (CPEIP):
    - BOI Section 7(1): manufacturing-integrated construction → promoted activity
    - EEC (Eastern Economic Corridor) zone: BOI promoted building → 8yr tax holiday
    - CPEIP modular permits: 45 days (vs 120 days standard)

Output per candidate (merged into ``title_profile`` → ``fast_track_profile``):
  {
    "fast_track_eligible": bool,
    "certification_pathway": str,           # e.g. "IBS Score ≥ 70 (AGENCYB)"
    "approval_timeline_months": int,        # post-fast-track approval estimate
    "standard_timeline_months": int,        # without fast track
    "time_saving_months": int,
    "green_bonus_gfa_pct": float,           # extra GFA % from certification
    "grant_eligible": bool,                 # BSPS / BAHAY / BTO-alike grants
    "certification_cost_eur": float,        # estimated registration/compliance cost
    "fast_track_confidence": float,         # 0-1 — how certain we are about eligibility
    "fast_track_notes": str,
  }

Flag: ``REOS_REGULATORY_FAST_TRACK_ENABLED`` (default "1").
Model: T2 — LLM classification from Brave snippets + country-pack data.
"""
from __future__ import annotations

import json
import os
from typing import Any

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.config.logger import get_logger

logger = get_logger("RegulatoryZoningFastTrackAgent")

# ── Country fast-track program tables ────────────────────────────────────────

_PROGRAMS: dict[str, dict[str, Any]] = {
    "MY": {
        "name": "IBS (Industrialised Building System) — AGENCYB",
        "min_score_pct": 70,
        "fast_track_months": 3,
        "standard_months": 12,
        "green_bonus_gfa_pct": 5.0,
        "grant_eligible": True,
        "certification_cost_eur": 800,
        "keywords": ["IBS score", "industrialised building", "AGENCYB", "IBS manufacturer",
                     "modular housing", "prefabricated"],
        "zoning_boost": ["residential", "mixed", "transit_oriented"],
    },
    "SG": {
        "name": "DfMA (Design for Manufacturing and Assembly) — BCA",
        "min_score_pct": 65,
        "fast_track_months": 1,
        "standard_months": 3,
        "green_bonus_gfa_pct": 3.0,
        "grant_eligible": False,
        "certification_cost_eur": 2500,
        "keywords": ["DfMA", "design for manufacturing", "BCA", "CONQUAS", "Green Mark",
                     "modular integrated construction", "MiC"],
        "zoning_boost": ["residential", "commercial"],
    },
    "VN": {
        "name": "Quyết định 68/2017 — Ministry of Construction (Bộ Xây dựng)",
        "min_score_pct": 60,
        "fast_track_months": 6,
        "standard_months": 18,
        "green_bonus_gfa_pct": 0.0,
        "grant_eligible": True,
        "certification_cost_eur": 400,
        "keywords": ["nhà ở xã hội", "nhà lắp ghép", "nhà công nghiệp hóa",
                     "prefabricated", "modular", "68/2017"],
        "zoning_boost": ["residential", "social_housing"],
    },
    "ID": {
        "name": "SNI 7700-2023 + Permen PUPR 22/2018 — Kementerian PUPR",
        "min_score_pct": 0,
        "fast_track_months": 1,
        "standard_months": 4,
        "green_bonus_gfa_pct": 0.0,
        "grant_eligible": True,
        "certification_cost_eur": 600,
        "keywords": ["SNI", "modular", "pracetak", "prefabrikasi", "PUPR",
                     "rumah modular", "BSPS"],
        "zoning_boost": ["residential"],
    },
    "PH": {
        "name": "DHSUD BAHAY Program + RA 7279 — DHSUD/BFP",
        "min_score_pct": 0,
        "fast_track_months": 2,
        "standard_months": 6,
        "green_bonus_gfa_pct": 0.0,
        "grant_eligible": True,
        "certification_cost_eur": 300,
        "keywords": ["BAHAY", "DHSUD", "socialized housing", "modular", "prefabricated",
                     "HLURB", "RA 7279"],
        "zoning_boost": ["residential", "social_housing"],
    },
    "TH": {
        "name": "CPEIP Fast-Track + BOI Section 7(1)",
        "min_score_pct": 0,
        "fast_track_months": 2,
        "standard_months": 4,
        "green_bonus_gfa_pct": 0.0,
        "grant_eligible": False,
        "certification_cost_eur": 700,
        "keywords": ["BOI", "prefabricated", "โมดูลาร์", "อาคารสำเร็จรูป",
                     "modular", "CPEIP", "EEC"],
        "zoning_boost": ["residential", "industrial", "transit_oriented"],
    },
}

# Regional fallback for countries outside the 6-country table
_REGIONAL_FALLBACK: dict[str, str] = {
    # Lower-middle income: use CountryB profile
    "KH": "VN", "LA": "VN", "MM": "VN", "BD": "VN",
    # Upper-middle income: use CountryE profile
    "CN": "TH", "IN": "TH",
    # High income: use CountryC profile
    "AU": "SG", "NZ": "SG", "JP": "SG", "KR": "SG", "AE": "SG",
}


def _enabled() -> bool:
    return os.getenv("REOS_REGULATORY_FAST_TRACK_ENABLED", "1") in ("1", "true", "yes")


def _program_for(country_iso2: str) -> dict[str, Any] | None:
    """Return program table for ``country_iso2``, with country-pack override and
    regional fallback for countries outside the 6-country static table."""
    iso2 = country_iso2.upper()[:2]
    # Try country pack first
    try:
        from src.agentic_layer.services.country_pack import load_country_pack
        pack = load_country_pack(iso2)
        # YAML blocks live in CountryPack.raw (a dataclass has no .get / [] access).
        if pack and pack.raw.get("modular_fast_track"):
            ft = pack.raw["modular_fast_track"]
            base = _PROGRAMS.get(iso2, _PROGRAMS.get(_REGIONAL_FALLBACK.get(iso2, "MY"), {})).copy()
            base.update(ft)
            return base
    except Exception:
        pass
    if iso2 in _PROGRAMS:
        return _PROGRAMS[iso2]
    # Regional proxy
    proxy = _REGIONAL_FALLBACK.get(iso2)
    if proxy and proxy in _PROGRAMS:
        prog = _PROGRAMS[proxy].copy()
        prog["_proxy_for"] = proxy
        prog["fast_track_confidence"] = 0.50  # lower confidence for proxied countries
        return prog
    return None


class RegulatoryZoningFastTrackAgent(LandStageAgent):
    """Modular housing certification + fast-track planning intelligence.

    Runs per-batch (all candidates at once) rather than per-parcel to limit
    Brave API calls: one search per (country, zoning_type) pair, then applies
    the result to all matching candidates.

    Non-fatal: on any failure returns a safe default (non-fast-track) profile
    so the DAG continues. The DCF still benefits from the time_saving = 0
    base case rather than crashing.
    """

    _agent_name = "regulatory_zoning_fast_track"

    def __init__(self) -> None:
        super().__init__(rpm=20, daily_budget_usd=0.30)

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        if not _enabled():
            return {
                "agent_reports": self._report(
                    status="skipped",
                    summary="Regulatory fast-track disabled (REOS_REGULATORY_FAST_TRACK_ENABLED=0).",
                ),
            }

        candidates: list[dict[str, Any]] = list(state.get("land_candidates") or [])
        if not candidates:
            return {
                "agent_reports": self._report(
                    status="ok",
                    summary="No candidates to assess for fast-track eligibility.",
                ),
            }

        country_iso2 = str(state.get("country_iso2", "MY")).strip().upper()[:2] or "MY"
        program = _program_for(country_iso2)

        # Gather one Brave context per unique zoning type (batch-level, not per-parcel)
        zoning_snippets = await self._search_fast_track_context(country_iso2, program)

        enriched = 0
        eligible = 0
        for c in candidates:
            try:
                profile = await self._assess_candidate(c, country_iso2, program, zoning_snippets)
                c["fast_track_profile"] = profile
                if profile.get("fast_track_eligible"):
                    eligible += 1
                enriched += 1
            except Exception as exc:
                logger.debug("Fast-track assessment failed for %s: %s", c.get("name"), exc)
                c["fast_track_profile"] = _default_profile(country_iso2, program)

        logger.info(
            "RegulatoryZoningFastTrackAgent: %d/%d candidates enriched, %d fast-track eligible.",
            enriched, len(candidates), eligible,
        )
        return {
            "land_candidates": candidates,
            "agent_reports": self._report(
                status="ok",
                summary=(
                    f"Fast-track: {eligible}/{enriched} candidates eligible "
                    f"({country_iso2} program: {program['name'] if program else 'none'})."
                ),
                data={"eligible": eligible, "enriched": enriched},
            ),
        }

    async def _search_fast_track_context(
        self,
        country_iso2: str,
        program: dict[str, Any] | None,
    ) -> str:
        """One Brave search for the country's fast-track program context."""
        if not program:
            return ""
        brave_key = os.getenv("BRAVE_SEARCH_API_KEY", "")
        if not brave_key:
            return ""

        import httpx
        from src.runtime.net import tls_verify

        # Build a targeted query from the program name and keywords
        kw = " OR ".join(f'"{k}"' for k in (program.get("keywords") or [])[:3])
        from src.agentic_layer.agents.macro_regime import _country_name
        name = _country_name(country_iso2)
        query = f"{name} modular housing {kw} planning permit fast track 2025 2026"

        snippets: list[str] = []
        try:
            async with httpx.AsyncClient(verify=tls_verify(), timeout=10) as client:
                r = await client.get(
                    "https://api.search.brave.com/res/v1/web/search",
                    params={"q": query[:200], "count": 5},
                    headers={
                        "Accept": "application/json",
                        "X-Subscription-Token": brave_key,
                    },
                )
                if r.status_code == 200:
                    for item in (r.json().get("web", {}).get("results") or [])[:4]:
                        desc = item.get("description") or item.get("snippet") or ""
                        if desc:
                            snippets.append(desc)
        except Exception as exc:
            logger.debug("Brave fast-track search failed: %s", exc)

        return "\n".join(snippets[:4])

    async def _assess_candidate(
        self,
        candidate: dict[str, Any],
        country_iso2: str,
        program: dict[str, Any] | None,
        context_snippets: str,
    ) -> dict[str, Any]:
        """Return a fast_track_profile dict for one candidate."""
        if not program:
            return _default_profile(country_iso2, None)

        # Rule-based eligibility from zoning type (no LLM cost for simple cases)
        zoning = str(candidate.get("zoning_type") or candidate.get("land_use") or "").lower()
        boost_zonings = [z.lower() for z in (program.get("zoning_boost") or [])]
        zoning_ok = any(z in zoning for z in boost_zonings) if boost_zonings else True

        # Area check: modular fast-track typically requires min parcel size
        area_sqm = float(candidate.get("area_sqm") or 0)
        area_ok = area_sqm >= 150  # at least 150 sqm to be meaningful

        # Title check: encumbered titles rarely qualify
        title_profile = candidate.get("title_profile") or {}
        clean_title = title_profile.get("clean_title", True)  # default optimistic

        # Base eligibility: zoning + area + title
        base_eligible = zoning_ok and area_ok and clean_title

        # If context snippets are available and we have an LLM, refine with it
        fast_track_confidence = 0.75 if base_eligible else 0.30
        if context_snippets and base_eligible:
            try:
                llm_profile = await self._llm_assess(
                    candidate, country_iso2, program, context_snippets
                )
                if llm_profile:
                    base_eligible = llm_profile.get("fast_track_eligible", base_eligible)
                    fast_track_confidence = float(llm_profile.get("confidence", fast_track_confidence))
            except Exception as exc:
                logger.debug("LLM fast-track assessment failed: %s", exc)

        standard_months = int(program.get("standard_months", 12))
        fast_months = int(program.get("fast_track_months", 6))
        time_saving = standard_months - fast_months if base_eligible else 0

        return {
            "fast_track_eligible": base_eligible,
            "certification_pathway": program["name"] if base_eligible else "Standard planning process",
            "approval_timeline_months": fast_months if base_eligible else standard_months,
            "standard_timeline_months": standard_months,
            "time_saving_months": time_saving,
            "green_bonus_gfa_pct": float(program.get("green_bonus_gfa_pct", 0.0)) if base_eligible else 0.0,
            "grant_eligible": bool(program.get("grant_eligible", False)) if base_eligible else False,
            "certification_cost_eur": float(program.get("certification_cost_eur", 0.0)),
            "fast_track_confidence": round(fast_track_confidence, 2),
            "fast_track_notes": _eligibility_notes(base_eligible, zoning_ok, area_ok, clean_title, program),
        }

    async def _llm_assess(
        self,
        candidate: dict[str, Any],
        country_iso2: str,
        program: dict[str, Any],
        snippets: str,
    ) -> dict[str, Any]:
        """LLM refinement of eligibility from program context snippets."""
        from src.agentic_layer.claude_provider import FallbackChatModel
        from langchain_core.messages import HumanMessage, SystemMessage

        system = (
            "You are a regulatory expert in SE-Asia modular/prefabricated housing approvals. "
            "Answer ONLY with valid JSON. Do not fabricate regulations not mentioned in the snippets."
        )
        c_desc = (
            f"Country: {country_iso2}\n"
            f"Zoning: {candidate.get('zoning_type', 'unknown')}\n"
            f"Area sqm: {candidate.get('area_sqm', 0)}\n"
            f"Program: {program['name']}\n\n"
            f"Regulatory context snippets:\n{snippets[:2000]}\n\n"
            "Return JSON with keys:\n"
            "  fast_track_eligible: bool\n"
            "  confidence: float 0-1\n"
            "  notes: str (max 120 chars)\n"
        )

        llm = FallbackChatModel(
            model=os.getenv("REOS_DEEPSEEK_MODEL", "deepseek-chat"),
            temperature=0.0,
            max_tokens=200,
        )
        resp = await llm.ainvoke([SystemMessage(content=system), HumanMessage(content=c_desc)])
        raw = str(resp.content).strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1].lstrip("json").strip()
        return json.loads(raw)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _default_profile(country_iso2: str, program: dict[str, Any] | None) -> dict[str, Any]:
    """Safe fallback when assessment fails — non-fast-track, conservative timeline."""
    standard = int((program or {}).get("standard_months", 12))
    return {
        "fast_track_eligible": False,
        "certification_pathway": "Standard planning process",
        "approval_timeline_months": standard,
        "standard_timeline_months": standard,
        "time_saving_months": 0,
        "green_bonus_gfa_pct": 0.0,
        "grant_eligible": False,
        "certification_cost_eur": 0.0,
        "fast_track_confidence": 0.0,
        "fast_track_notes": "Assessment not completed — using conservative standard timeline.",
    }


def _eligibility_notes(
    eligible: bool,
    zoning_ok: bool,
    area_ok: bool,
    clean_title: bool,
    program: dict[str, Any],
) -> str:
    if eligible:
        return (
            f"Eligible for {program['name']}. "
            f"Time saving: {program['standard_months'] - program['fast_track_months']} months. "
            f"GFA bonus: {program.get('green_bonus_gfa_pct', 0):.0f}%."
        )
    reasons = []
    if not zoning_ok:
        boost = ", ".join(program.get("zoning_boost") or ["any"])
        reasons.append(f"zoning not in approved types ({boost})")
    if not area_ok:
        reasons.append("parcel < 150 sqm minimum")
    if not clean_title:
        reasons.append("title encumbrance detected")
    return "Not eligible: " + "; ".join(reasons) + "." if reasons else "Not eligible (standard process applies)."


__all__ = ["RegulatoryZoningFastTrackAgent"]
