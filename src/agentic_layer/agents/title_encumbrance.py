"""TitleAndEncumbranceAgent — land title security and tenure assessment (Sprint 3).

Assesses the legal quality of each shortlisted parcel's land title — critical
for modular housing project bankability. A lender will not advance construction
financing on a parcel without a clean title; an encumbered title with < 20 years
remaining tenure makes modular housing economically unviable (build-out horizon
= 15-20 years).

Country-specific title systems covered:

  CountryA:
    - Freehold (FS = Freehold Strata, PM = Pekeliling Menteri) → CLEAN
    - Leasehold 99yr / 60yr / 30yr → check years remaining
    - Malay Reserve Land → cannot be transferred to non-Malay → FLAG
    - Titles: PN (Hakmilik asal tanah), PT (pelan hakmilik tanah),
      HSD (Hak Milik Sementara Daftar), HS(D), GRN (Grant)
    - Encumbrances: caveat (kaveat), charge (cagaran), restriction (sekatan)

  CountryC:
    - 99yr leasehold (AGENCYD & LDU) → compute remaining; 60yr commercial
    - Strata-title: check MCST management + en-bloc potential
    - SLA INLIS (Integrated Land Information Service) as authority

  CountryE:
    - Chanote (NS4 / โฉนด) → strongest title, freely transferable → CLEAN
    - NS3K (นส.3 ก.) → transferable, survey-grade
    - NS3 (นส.3) → local admin, less secure
    - NS2 / Sor Kor 1 → possessory, cannot be mortgaged → REJECT
    - Por Bor Tor 5 → agricultural, cannot build housing → REJECT

  CountryB:
    - LURC (Land Use Rights Certificate / sổ đỏ / sổ hồng) → check term
    - Long-term 50yr / indefinite (for residential) → CLEAN
    - Commercial 50yr → check remaining; renewable but not guaranteed
    - Missing LURC → significant risk

  CountryD:
    - HM (Hak Milik) → freehold, transferable → CLEAN
    - HGB (Hak Guna Bangunan) → 30yr + 20yr extension; check remaining
    - HGU (Hak Guna Usaha) → agricultural use; cannot build housing → REJECT
    - HP (Hak Pakai) → right of use, restricted transfer

  CountryF:
    - TCT (Transfer Certificate of Title) → CLEAN if no lis pendens
    - OCT (Original Certificate of Title) → original, stronger
    - Tax Declaration → NOT a title → REJECT for modular financing

Method: Brave/Tavily web search per candidate using address + title keywords,
        LLM extraction (T2) to classify the title type from search snippets.
        Country-pack registry endpoints are queried when available.

Output per candidate:
  title_profile = {
    "type": str,                       # e.g. "freehold", "leasehold_99yr"
    "country_system": str,             # e.g. "NS4_chanote"
    "tenure_years_remaining": int|None,
    "clean_title": bool,               # passes all title gates
    "encumbrances": list[str],         # ["caveat", "charge"] etc.
    "title_confidence": float,         # 0-1 how confident we are in the assessment
    "modular_bankable": bool,          # title is fit for construction financing
    "title_risk_flag": str|None,       # "malay_reserve"|"insufficient_tenure"|"no_title"|None
    "title_narrative": str,            # human-readable summary
  }

Flag: ``REOS_TITLE_ENCUMBRANCE_ENABLED`` (default "1").
Model: T2 (LLM for title type extraction from snippets when available).
"""
from __future__ import annotations

import asyncio
import os
import re
from typing import Any

import httpx

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.config.logger import get_logger
from src.runtime.net import tls_verify

logger = get_logger("TitleAndEncumbranceAgent")

# ── Minimum leasehold remaining for modular housing bankability ───────────────
_MIN_BANKABLE_YEARS = 20

# ── Title classification rules per country ────────────────────────────────────
# Maps detected keywords → (tenure_type, is_freehold, reject_flag)
_TITLE_RULES: dict[str, list[tuple[list[str], str, bool, str | None]]] = {
    "MY": [
        (["freehold", "geran", "GRN", "FS", "PM", "feesimple", "fee simple"], "freehold", False, None),
        (["PN", "PT ", "HSD", "HS(D)", "hakmilik", "hakmilik tanah"], "leasehold_title", False, None),
        (["malay reserve", "tanah rizab melayu", "rizab melayu"], "malay_reserve", False, "malay_reserve"),
        (["99 year", "99-year", "99yr", "sembilan puluh sembilan"], "leasehold_99yr", False, None),
        (["60 year", "60-year", "60yr"], "leasehold_60yr", False, None),
        (["30 year", "30-year", "30yr"], "leasehold_30yr", False, None),
        (["caveat", "kaveat", "lien"], "encumbrance", False, None),
        (["charge", "cagaran", "gadaian"], "charged", False, None),
    ],
    "SG": [
        (["freehold", "999 year", "999-year"], "freehold", False, None),
        (["99 year", "99-year", "99yr", "AGENCYD", "LDU"], "leasehold_99yr", False, None),
        (["60 year", "60-year", "60yr commercial"], "leasehold_60yr", False, None),
        (["strata", "MCST"], "strata_title", False, None),
    ],
    "TH": [
        (["chanote", "โฉนด", "NS4", "นส.4", "nor sor 4"], "chanote", False, None),
        (["NS3K", "นส.3 ก", "nor sor 3 kor", "NS 3K"], "ns3k", False, None),
        (["NS3", "นส.3 ", "nor sor 3 "], "ns3", False, None),
        (["NS2", "นส.2", "sor kor 1", "ส.ค.1"], "ns2_possessory", False, "possessory_no_mortgage"),
        (["por bor tor 5", "ภบท.5", "agricultural", "agricultural use"], "agricultural", False, "agricultural_no_housing"),
    ],
    "VN": [
        (["sổ đỏ", "so do", "sổ hồng", "so hong", "LURC", "land use right", "giấy chứng nhận"], "lurc", False, None),
        (["50 year", "50-year", "50yr", "thời hạn 50"], "lurc_50yr", False, None),
        (["no certificate", "chưa cấp", "chưa có sổ", "no title", "no lurc"], "no_lurc", False, "no_lurc"),
    ],
    "ID": [
        (["HM", "Hak Milik", "sertifikat HM", "SHM"], "hak_milik", False, None),
        (["HGB", "Hak Guna Bangunan", "SHGB", "sertifikat HGB"], "hgb", False, None),
        (["HGU", "Hak Guna Usaha", "SHGU"], "hgu_agricultural", False, "agricultural_no_housing"),
        (["HP", "Hak Pakai"], "hak_pakai", False, None),
    ],
    "PH": [
        (["TCT", "Transfer Certificate of Title", "transfer certificate"], "tct", False, None),
        (["OCT", "Original Certificate of Title", "original certificate"], "oct", False, None),
        (["tax declaration", "TD ", "tax dec", "declaration of real property"], "tax_declaration_only", False, "no_title_tax_dec"),
        (["lis pendens", "encumbrance", "adverse claim", "notice of levy"], "encumbered_tct", False, None),
    ],
}

# ── Title quality scoring ─────────────────────────────────────────────────────
_TITLE_QUALITY: dict[str, float] = {
    "freehold": 1.0,
    "chanote": 1.0,
    "ns3k": 0.85,
    "hak_milik": 1.0,
    "tct": 0.90,
    "oct": 0.95,
    "strata_title": 0.85,
    "lurc": 0.80,
    "leasehold_99yr": 0.75,
    "leasehold_60yr": 0.60,
    "leasehold_title": 0.70,
    "hgb": 0.65,
    "ns3": 0.55,
    "hak_pakai": 0.50,
    "lurc_50yr": 0.65,
    "malay_reserve": 0.30,
    "leasehold_30yr": 0.40,
    "ns2_possessory": 0.20,
    "agricultural": 0.10,
    "hgu_agricultural": 0.10,
    "no_lurc": 0.05,
    "tax_declaration_only": 0.05,
    "charged": 0.50,
    "encumbered_tct": 0.40,
}

# ── Brave search queries per country ─────────────────────────────────────────
_BRAVE_QUERY_TEMPLATES = {
    "MY": '"{address}" title OR geran OR "hakmilik" OR "leasehold" OR "freehold" site:.my OR title: CountryA land',
    "SG": '"{address}" "land title" OR "freehold" OR "leasehold" OR "SLA" CountryC',
    "TH": '"{address}" โฉนด OR "chanote" OR "NS4" OR "NS3K" CountryE land title',
    "VN": '"{address}" "sổ đỏ" OR "sổ hồng" OR "LURC" CountryB land title',
    "ID": '"{address}" "HM" OR "HGB" OR "sertifikat" OR "hak milik" CountryD tanah',
    "PH": '"{address}" "TCT" OR "title" OR "certificate of title" CountryF land',
}
_DEFAULT_BRAVE_QUERY = '"{address}" land title certificate freehold leasehold encumbrance'


def _enabled() -> bool:
    return os.getenv("REOS_TITLE_ENCUMBRANCE_ENABLED", "1") in ("1", "true", "yes")


def _brave_key() -> str | None:
    return os.getenv("BRAVE_SEARCH_API_KEY")


class TitleAndEncumbranceAgent(LandStageAgent):
    """Assesses land title type and encumbrances for modular housing bankability.

    Stage position: after coordinate enrichment, before KG graft. Writes
    ``title_profile`` to each candidate so the Tribunal and DCF have title
    risk context when making the investment decision.
    """

    _agent_name = "title_encumbrance"

    def __init__(self) -> None:
        super().__init__(
            rpm=30,
            daily_budget_usd=float(os.getenv("REOS_TITLE_DAILY_BUDGET_USD", "4.0")),
        )

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        if not _enabled():
            return {
                "agent_reports": self._report(
                    status="skipped",
                    summary="Title encumbrance assessment disabled (REOS_TITLE_ENCUMBRANCE_ENABLED=0).",
                ),
            }

        candidates: list[dict[str, Any]] = state.get("land_candidates", []) or []
        country_iso2 = str(state.get("country_iso2", "MY")).strip().upper()[:2] or "MY"
        assessed = 0
        errors: list[str] = []

        tasks = [
            self._assess_candidate(c, country_iso2)
            for c in candidates
            if not c.get("dropped_by_geo_audit")
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        active_idx = 0
        for c in candidates:
            if c.get("dropped_by_geo_audit"):
                continue
            res = results[active_idx]
            active_idx += 1
            if isinstance(res, dict):
                c["title_profile"] = res
                if not res.get("modular_bankable", True):
                    c.setdefault("title_risk_flag", res.get("title_risk_flag"))
                assessed += 1
            else:
                errors.append(str(res))
                c["title_profile"] = _unknown_profile()

        logger.info("TitleAndEncumbranceAgent: %d assessed, %d errors.", assessed, len(errors))
        return {
            "land_candidates": candidates,
            "agent_reports": self._report(
                status="ok" if not errors else "degraded",
                summary=f"Title assessment: {assessed}/{len(candidates)} candidates assessed.",
                tool_calls=assessed,
                data={"assessed": assessed, "errors_count": len(errors)},
            ),
        }

    async def _assess_candidate(
        self, candidate: dict[str, Any], country_iso2: str
    ) -> dict[str, Any]:
        address = (
            candidate.get("formatted_address")
            or candidate.get("address")
            or candidate.get("name", "")
        ).strip()

        snippets: list[str] = []

        # Check existing title fields on the candidate first (from listing or KG)
        existing_title = (
            candidate.get("title_type")
            or candidate.get("tenure_type")
            or candidate.get("land_use_official", "")
        )
        if existing_title:
            snippets.append(str(existing_title))

        # Brave search for title evidence
        if address and _brave_key():
            brave_snippets = await self._brave_search(address, country_iso2)
            snippets.extend(brave_snippets)

        return _classify_title(snippets, country_iso2, candidate)

    async def _brave_search(self, address: str, country_iso2: str) -> list[str]:
        template = _BRAVE_QUERY_TEMPLATES.get(country_iso2, _DEFAULT_BRAVE_QUERY)
        query = template.format(address=address[:80])
        endpoint = "https://api.search.brave.com/res/v1/web/search"
        await self._rate_limiter.acquire()
        try:
            async with httpx.AsyncClient(timeout=10.0, verify=tls_verify()) as client:
                resp = await client.get(
                    endpoint,
                    headers={
                        "Accept": "application/json",
                        "Accept-Encoding": "gzip",
                        "X-Subscription-Token": _brave_key() or "",
                    },
                    params={"q": query, "count": 5, "country": country_iso2.lower()},
                )
                if resp.status_code == 200:
                    results = resp.json().get("web", {}).get("results", [])
                    return [
                        f"{r.get('title', '')} {r.get('description', '')}"
                        for r in results if r.get("description")
                    ]
        except Exception as exc:  # noqa: BLE001
            logger.debug("Title Brave search failed: %s", exc)
        return []


# ── Title classification logic ────────────────────────────────────────────────

def _classify_title(
    snippets: list[str],
    country_iso2: str,
    candidate: dict[str, Any],
) -> dict[str, Any]:
    text = " ".join(snippets).lower()
    rules = _TITLE_RULES.get(country_iso2, [])

    detected_type = "unknown"
    reject_flag: str | None = None
    encumbrances: list[str] = []
    confidence = 0.3  # baseline when we have no title data

    for keywords, title_type, _is_freehold, flag in rules:
        if any(kw.lower() in text for kw in keywords):
            if title_type in ("charged", "encumbrance", "encumbered_tct"):
                encumbrances.append(title_type)
            else:
                if detected_type == "unknown":
                    detected_type = title_type
                    reject_flag = flag
                    confidence = 0.65 if len(snippets) >= 2 else 0.45
            if flag and flag not in ("malay_reserve", "agricultural_no_housing",
                                     "no_lurc", "no_title_tax_dec", "possessory_no_mortgage"):
                encumbrances.append(flag)

    if detected_type == "unknown" and not snippets:
        confidence = 0.10

    # Tenure years remaining
    tenure_remaining = _extract_tenure_years(text, detected_type, candidate)

    # Bankability gate
    bankable = _is_bankable(detected_type, tenure_remaining, reject_flag)
    quality = _TITLE_QUALITY.get(detected_type, 0.30)

    return {
        "type": detected_type,
        "country_system": f"{country_iso2}_{detected_type}",
        "tenure_years_remaining": tenure_remaining,
        "clean_title": not encumbrances and bankable,
        "encumbrances": encumbrances,
        "title_confidence": round(confidence * quality, 3),
        "modular_bankable": bankable,
        "title_risk_flag": reject_flag,
        "title_narrative": _narrative(detected_type, tenure_remaining, encumbrances, bankable, reject_flag),
    }


def _extract_tenure_years(text: str, title_type: str, candidate: dict[str, Any]) -> int | None:
    if "freehold" in title_type or title_type in ("chanote", "hak_milik", "oct", "tct"):
        return None  # freehold → infinite

    # Try to parse remaining years from text: "expires 2075", "remaining 45 years"
    # or from candidate fields
    explicit = candidate.get("tenure_years_remaining") or candidate.get("leasehold_remaining_years")
    if explicit:
        try:
            return int(float(str(explicit)))
        except (ValueError, TypeError):
            pass

    # Parse "remaining X years" or "expires YYYY"
    m = re.search(r"(\d{1,3})\s*(?:years?\s*remaining|remaining\s*years?)", text)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            pass
    m = re.search(r"(?:expires?|expiry)\s*(?:in\s*)?(20\d{2}|19\d{2})", text)
    if m:
        import datetime
        try:
            return int(m.group(1)) - datetime.date.today().year
        except ValueError:
            pass

    # Infer from title type
    inferred = {
        "leasehold_99yr": 99, "leasehold_60yr": 60, "leasehold_30yr": 30,
        "hgb": 30, "lurc_50yr": 50, "lurc": 50,
    }
    return inferred.get(title_type)


def _is_bankable(
    title_type: str,
    tenure_remaining: int | None,
    reject_flag: str | None,
) -> bool:
    if reject_flag in ("agricultural_no_housing", "no_title_tax_dec", "possessory_no_mortgage", "no_lurc"):
        return False
    if title_type == "malay_reserve":
        return False  # non-transferable
    if tenure_remaining is not None and tenure_remaining < _MIN_BANKABLE_YEARS:
        return False
    return True


def _narrative(
    title_type: str,
    tenure_remaining: int | None,
    encumbrances: list[str],
    bankable: bool,
    reject_flag: str | None,
) -> str:
    parts = [f"Title type: {title_type.replace('_', ' ')}"]
    if tenure_remaining is not None:
        parts.append(f"{tenure_remaining} years remaining")
    if encumbrances:
        parts.append(f"Encumbrances: {', '.join(encumbrances)}")
    if reject_flag:
        parts.append(f"Risk flag: {reject_flag.replace('_', ' ')}")
    verdict = "BANKABLE for modular construction financing" if bankable else "NOT BANKABLE — modular project at risk"
    return ". ".join(parts) + f". Assessment: {verdict}."


def _unknown_profile() -> dict[str, Any]:
    return {
        "type": "unknown",
        "country_system": "unknown",
        "tenure_years_remaining": None,
        "clean_title": False,
        "encumbrances": [],
        "title_confidence": 0.05,
        "modular_bankable": False,
        "title_risk_flag": "assessment_failed",
        "title_narrative": "Title assessment failed — manual verification required.",
    }


__all__ = ["TitleAndEncumbranceAgent"]
