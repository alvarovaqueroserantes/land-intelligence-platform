"""ModularSiteScoutAgent — modular-housing-first land discovery (Sprint 2).

Runs in parallel with the general ``CatalystScoutAgent`` DAG. Unlike the
general discovery path, this agent pre-applies ``config/modular_home_profile.yaml``
constraints as early-stage filters so API budget is never wasted on sites that
will never pass the modular suitability gate:

  1. Builds housing-specific query terms from ``config/discovery_keywords/``
     (residential_land + mixed_development_land + transit_oriented_land).
  2. Runs Google Places text search for "land for sale" in the target area.
  3. Runs Brave web search for property listing portals with modular-focused
     query terms (IBS, modular, prefab, development land).
  4. Merges and deduplicates results via lat/lon proximity (200 m threshold).
  5. Scores each candidate with ``score_modular_suitability()`` — the
     deterministic zoning+area+buildability scorer — and drops any with
     ``suitable=False``.
  6. Returns candidates annotated with ``modular_suitability_score`` for
     downstream ranking in ALNS + Tribunal.

The agent is intentionally additive: it inserts candidates into
``state["land_candidates"]`` alongside candidates from ``MarketSweepAgent``,
not instead of them. Deduplication is handled at the KG graft layer via UUID5.

Flag: ``REOS_MODULAR_SITE_SCOUT_ENABLED`` (default "1" — on).
Model: T1 (DeepSeek V4 Flash or Claude Haiku) for per-candidate LLM scoring
       rationale — only fires when ``REOS_MODULAR_SCOUT_LLM_RATIONALE=1``.
"""
from __future__ import annotations

import asyncio
import math
import os
import uuid
from typing import Any

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.agentic_layer.services.modular_suitability import (
    load_modular_profile,
    score_modular_suitability,
)
from src.config.logger import get_logger

logger = get_logger("ModularSiteScoutAgent")

# ── Asset classes that modular housing spans ─────────────────────────────────
_MODULAR_ASSET_CLASSES = ("residential_land", "mixed_development_land", "transit_oriented_land")

# ── Core search terms per country ──────────────────────────────────────────────
_PLACE_QUERIES: dict[str, list[str]] = {
    "MY": [
        "tanah kediaman untuk dijual",
        "residential land for sale CountryA",
        "development land housing",
        "tanah pembangunan IBS",
        "kavling perumahan dijual",
    ],
    "SG": [
        "residential plot for sale CountryC",
        "land for sale freehold residential",
        "DfMA development site",
        "housing development land",
    ],
    "TH": [
        "ที่ดินจัดสรร ขาย",
        "residential land for sale CountryE",
        "land near BTS MRT for sale",
        "ที่ดินพัฒนาที่อยู่อาศัย",
    ],
    "VN": [
        "đất nền dự án bán",
        "đất phát triển nhà ở giá rẻ",
        "land for sale CityM",
        "đất thổ cư bán",
    ],
    "ID": [
        "kavling perumahan dijual",
        "tanah pengembangan perumahan",
        "land for sale CityK",
        "kavling siap bangun",
    ],
    "PH": [
        "residential lot for sale CountryF",
        "land for development housing",
        "lot for sale near MRT",
        "residential land affordable",
    ],
}

_BRAVE_QUERIES: dict[str, list[str]] = {
    "MY": [
        'site:propertyguru.com.my "tanah" OR "land" "for sale" "residential"',
        '"IBS" OR "modular home" land for sale CountryA',
        '"development land" "bungalow" OR "housing" CountryA',
    ],
    "SG": [
        'site:propertyguru.com.sg "land" "residential" "for sale"',
        '"DfMA" OR "modular" development site CountryC',
        '"GCB" OR "Good Class Bungalow" land CountryC',
    ],
    "TH": [
        'site:ddproperty.com "land" "residential" "for sale"',
        '"ที่ดิน" "จัดสรร" ขาย',
        'land for sale CountryE modular OR prefab development',
    ],
    "VN": [
        'site:batdongsan.com.vn "đất nền" "bán"',
        '"nhà ở xã hội" đất bán CountryB',
        'land for sale CountryB residential development',
    ],
    "ID": [
        'site:rumah123.com "kavling" "dijual"',
        '"perumahan modular" OR "rumah prefab" tanah dijual',
        'land for sale CountryD residential development',
    ],
    "PH": [
        'site:lamudi.com.ph "lot" "residential" "for sale"',
        '"modular home" OR "prefab" land CountryF',
        'affordable housing land CountryF for sale',
    ],
}

_DEFAULT_PLACE_QUERIES = [
    "residential land for sale",
    "development land housing",
    "modular home land for sale",
]
_DEFAULT_BRAVE_QUERIES = [
    "residential land for sale",
    "development land modular housing",
]

# ── Deduplication threshold (200 m ≈ same parcel / same block) ───────────────
_DEDUP_RADIUS_KM = 0.20

# ── Max candidates from this scout per run (budget guard) ───────────────────
_MAX_CANDIDATES = int(os.getenv("REOS_MODULAR_SCOUT_MAX_CANDIDATES", "50"))


def _enabled() -> bool:
    return os.getenv("REOS_MODULAR_SITE_SCOUT_ENABLED", "1") in ("1", "true", "yes")


class ModularSiteScoutAgent(LandStageAgent):
    """Modular-housing-first parallel land discovery agent.

    Runs alongside (not replacing) the general MarketSweepAgent. It emits
    additional candidates already pre-filtered for modular suitability, so
    downstream stages spend budget on viable parcels only.
    """

    _agent_name = "modular_site_scout"

    def __init__(self) -> None:
        super().__init__(
            rpm=60,
            daily_budget_usd=float(os.getenv("REOS_MODULAR_SCOUT_DAILY_BUDGET_USD", "10.0")),
        )
        self._google_places: Any = None
        self._brave: Any = None

    def _get_google(self) -> Any:
        if self._google_places is None:
            try:
                from src.agentic_layer.maps_provider import GooglePlacesProvider
                self._google_places = GooglePlacesProvider()
            except Exception:
                self._google_places = False
        return self._google_places or None

    def _get_brave(self) -> Any:
        if self._brave is None:
            try:
                from src.agentic_layer.maps_provider import BraveSearchProvider
                self._brave = BraveSearchProvider()
            except Exception:
                self._brave = False
        return self._brave or None

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        if not _enabled():
            return {
                "modular_scout_candidates": [],
                "agent_reports": self._report(
                    status="skipped",
                    summary="ModularSiteScoutAgent disabled (REOS_MODULAR_SITE_SCOUT_ENABLED=0).",
                ),
            }

        country_iso2 = str(state.get("country_iso2", "MY")).strip().upper()[:2] or "MY"
        region_label = str(state.get("region_label", "")).strip()
        bbox = state.get("bbox") or _bbox_from_state(state)
        profile = load_modular_profile()

        raw_candidates: list[dict[str, Any]] = []

        # ── Google Places parallel sweep ────────────────────────────────────
        gp = self._get_google()
        if gp and gp.availability().status == "ready" and bbox:
            place_queries = _PLACE_QUERIES.get(country_iso2, _DEFAULT_PLACE_QUERIES)
            gp_results = await asyncio.gather(
                *[
                    asyncio.to_thread(
                        gp.search_text,
                        query=q,
                        bbox=bbox,
                        language_code=_lang_code(country_iso2),
                        region_code=country_iso2.lower(),
                        max_result_count=10,
                    )
                    for q in place_queries[:3]  # cap at 3 queries to stay in budget
                ],
                return_exceptions=True,
            )
            for res in gp_results:
                if isinstance(res, dict):
                    for place in res.get("candidates", []):
                        if isinstance(place, dict):
                            raw_candidates.append(_normalize_google_place(place, country_iso2))

        # ── Brave web search sweep ──────────────────────────────────────────
        brave = self._get_brave()
        if brave and brave.availability().status == "ready":
            brave_queries = _BRAVE_QUERIES.get(country_iso2, _DEFAULT_BRAVE_QUERIES)
            if region_label:
                brave_queries = [f"{q} {region_label}" for q in brave_queries]
            brave_results = await asyncio.gather(
                *[
                    asyncio.to_thread(
                        brave.search_web,
                        query=q,
                        count=5,
                        country=country_iso2.lower(),
                    )
                    for q in brave_queries[:3]
                ],
                return_exceptions=True,
            )
            for res in brave_results:
                if isinstance(res, dict):
                    for item in res.get("results", []):
                        if isinstance(item, dict):
                            cand = _normalize_brave_result(item, country_iso2)
                            if cand:
                                raw_candidates.append(cand)

        # ── Dedup + modular suitability filter ─────────────────────────────
        deduped = _dedup_by_proximity(raw_candidates, radius_km=_DEDUP_RADIUS_KM)
        suitable: list[dict[str, Any]] = []
        for c in deduped:
            result = score_modular_suitability(c, profile)
            c["modular_suitability_score"] = result.score
            c["modular_suitable"] = result.suitable
            c["modular_reasons"] = result.reasons
            c["asset_class"] = "residential_land"
            c["provenance"] = "modular_scout"
            if result.suitable:
                suitable.append(c)

        # Keep top-N by score
        suitable.sort(key=lambda x: -x.get("modular_suitability_score", 0.0))
        final = suitable[:_MAX_CANDIDATES]

        # ── Merge into existing state candidates ────────────────────────────
        existing = list(state.get("land_candidates", []) or [])
        merged = _merge_into_existing(existing, final)

        logger.info(
            "ModularSiteScoutAgent: %d raw → %d deduped → %d suitable → %d final (merged with %d existing).",
            len(raw_candidates), len(deduped), len(suitable), len(final), len(existing),
        )
        return {
            "land_candidates": merged,
            "modular_scout_candidates": final,
            "agent_reports": self._report(
                status="ok",
                summary=(
                    f"Modular scout: {len(final)} pre-filtered candidates from "
                    f"{len(raw_candidates)} raw results in {country_iso2}."
                ),
                tool_calls=len(raw_candidates),
                data={
                    "country": country_iso2,
                    "raw_count": len(raw_candidates),
                    "suitable_count": len(suitable),
                    "final_count": len(final),
                },
            ),
        }


# ── Normalizers ──────────────────────────────────────────────────────────────

def _normalize_google_place(place: dict[str, Any], country_iso2: str) -> dict[str, Any]:
    loc = place.get("location") or {}
    lat = _sf(loc.get("latitude"))
    lon = _sf(loc.get("longitude"))
    display_name = (place.get("displayName") or {}).get("text", "")
    return {
        "candidate_id": place.get("id") or _stable_id(lat, lon),
        "name": display_name,
        "formatted_address": place.get("formattedAddress", ""),
        "latitude": lat,
        "longitude": lon,
        "lat": lat,
        "lon": lon,
        "country_iso2": country_iso2,
        "source": "google_places_modular_scout",
        "google_place_id": place.get("id"),
    }


def _normalize_brave_result(item: dict[str, Any], country_iso2: str) -> dict[str, Any] | None:
    url = item.get("url", "")
    title = item.get("title", "")
    description = item.get("description", "")
    if not url and not title:
        return None
    # Extract price signal from snippet (e.g. "RM 250,000", "SGD 500,000")
    price = _extract_price(description + " " + title)
    # Area signal ("5,000 sqft", "1,000 sqm", "0.5 acres")
    area = _extract_area(description + " " + title)
    if not price and not area:
        return None  # aggregator/index page with no economic signal
    return {
        "candidate_id": _stable_id(None, None, url),
        "name": title,
        "url": url,
        "description": description,
        "latitude": None,
        "longitude": None,
        "lat": None,
        "lon": None,
        "country_iso2": country_iso2,
        "source": "brave_modular_scout",
        "total_asking_price": price,
        "area_sqm": area,
    }


# ── Deduplication ─────────────────────────────────────────────────────────────

def _dedup_by_proximity(
    candidates: list[dict[str, Any]], radius_km: float
) -> list[dict[str, Any]]:
    """Remove lat/lon near-duplicates within radius_km. No-lat candidates are kept."""
    seen: list[tuple[float, float]] = []
    result: list[dict[str, Any]] = []
    for c in candidates:
        lat = _sf(c.get("latitude") or c.get("lat"))
        lon = _sf(c.get("longitude") or c.get("lon"))
        if lat is None or lon is None:
            result.append(c)
            continue
        duplicate = False
        for slat, slon in seen:
            if _haversine_km(lat, lon, slat, slon) < radius_km:
                duplicate = True
                break
        if not duplicate:
            seen.append((lat, lon))
            result.append(c)
    return result


def _merge_into_existing(
    existing: list[dict[str, Any]], new_candidates: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Merge scout candidates into the existing list, avoiding near-duplicates."""
    existing_coords: list[tuple[float, float]] = []
    for c in existing:
        lat = _sf(c.get("latitude") or c.get("lat"))
        lon = _sf(c.get("longitude") or c.get("lon"))
        if lat is not None and lon is not None:
            existing_coords.append((lat, lon))

    additions: list[dict[str, Any]] = []
    for c in new_candidates:
        lat = _sf(c.get("latitude") or c.get("lat"))
        lon = _sf(c.get("longitude") or c.get("lon"))
        if lat is None or lon is None:
            additions.append(c)
            continue
        duplicate = any(
            _haversine_km(lat, lon, elat, elon) < _DEDUP_RADIUS_KM
            for elat, elon in existing_coords
        )
        if not duplicate:
            existing_coords.append((lat, lon))
            additions.append(c)
    return existing + additions


# ── Geometry helpers ──────────────────────────────────────────────────────────

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return 2 * r * math.asin(math.sqrt(max(0.0, a)))


def _bbox_from_state(state: dict[str, Any]) -> dict[str, float] | None:
    """Derive a bounding box from anchor lat/lon in state if bbox is absent."""
    anchors = state.get("predictive_anchors") or []
    if not anchors:
        return None
    lats = [_sf(a.get("latitude") or a.get("lat")) for a in anchors if isinstance(a, dict)]
    lons = [_sf(a.get("longitude") or a.get("lon")) for a in anchors if isinstance(a, dict)]
    lats_clean = [v for v in lats if v is not None]
    lons_clean = [v for v in lons if v is not None]
    if not lats_clean or not lons_clean:
        return None
    # 15 km buffer around anchor centroid
    clat = sum(lats_clean) / len(lats_clean)
    clon = sum(lons_clean) / len(lons_clean)
    deg_km = 1 / 111.0
    buf = 15.0 * deg_km
    return {
        "south": clat - buf,
        "north": clat + buf,
        "west": clon - buf,
        "east": clon + buf,
    }


# ── Price / area signal extraction ───────────────────────────────────────────

import re as _re

_PRICE_RE = _re.compile(
    r"(?:RM|MYR|SGD|S\$|THB|฿|VND|₫|IDR|Rp|PHP|₱|USD|\$)\s*[\d,\.]+(?:k|K|m|M)?",
    _re.IGNORECASE,
)
_AREA_RE = _re.compile(
    r"(\d[\d,\.]*)\s*(?:sqm|sq\.?\s*m|m²|sqft|sq\.?\s*ft|acres?)",
    _re.IGNORECASE,
)


def _extract_price(text: str) -> float | None:
    m = _PRICE_RE.search(text)
    if not m:
        return None
    raw = _re.sub(r"[^\d\.]", "", m.group())
    try:
        val = float(raw)
        return val * 1000 if val < 1000 else val
    except ValueError:
        return None


def _extract_area(text: str) -> float | None:
    m = _AREA_RE.search(text)
    if not m:
        return None
    try:
        area = float(m.group(1).replace(",", ""))
        unit = m.group(0).lower()
        if "sqft" in unit or "sq ft" in unit:
            area = area * 0.0929
        elif "acre" in unit:
            area = area * 4046.86
        return round(area, 1)
    except ValueError:
        return None


# ── Misc helpers ──────────────────────────────────────────────────────────────

def _stable_id(lat: float | None, lon: float | None, url: str = "") -> str:
    seed = url or f"{round(lat or 0, 4)}_{round(lon or 0, 4)}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))


def _sf(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return f if f == f else None  # noqa: PLR0124
    except (TypeError, ValueError):
        return None


def _lang_code(country_iso2: str) -> str:
    return {"MY": "ms", "SG": "en", "TH": "th", "VN": "vi", "ID": "id", "PH": "en"}.get(
        country_iso2.upper(), "en"
    )


__all__ = ["ModularSiteScoutAgent"]
