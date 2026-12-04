"""Global land-opportunity discovery heuristics for coordinate-anchored sourcing.

Reference market knowledge is used as transferable siting intelligence: one
greenfield development-land class and one brownfield / rezoning redevelopment
class. The generated targets are search intents (acquirable land parcels and
development sites), not local spatial facts.
"""
from __future__ import annotations

from datetime import UTC, datetime
import functools
import json
import os
import re
from typing import Any

PLAN_VERSION = "global_oracle_heuristic_v1"

GREENFIELD_TARGET_ID = "greenfield_development_land"
REDEVELOPMENT_TARGET_ID = "brownfield_redevelopment_land"

# Backward-compatible aliases (legacy callers / replays referencing the old
# carbon/nitrogen target ids resolve to the land-domain ids).
CARBON_TARGET_ID = GREENFIELD_TARGET_ID
NITROGEN_TARGET_ID = REDEVELOPMENT_TARGET_ID

# Per-country real-estate development sector priorities. First entry = highest
# priority land-opportunity sector for the local market.
_COUNTRY_SECTOR_PRIORITIES: dict[str, list[str]] = {
    # Southeast Asia
    "MY": ["industrial land", "logistics land", "residential development", "mixed-use development", "commercial land", "transit-oriented land", "agricultural land", "data center land"],
    "ID": ["industrial land", "logistics land", "residential development", "commercial land", "mixed-use development", "agricultural land", "transit-oriented land", "data center land"],
    "TH": ["industrial land", "logistics land", "residential development", "commercial land", "transit-oriented land", "mixed-use development", "agricultural land", "data center land"],
    "VN": ["industrial land", "logistics land", "residential development", "commercial land", "transit-oriented land", "mixed-use development", "agricultural land", "data center land"],
    "PH": ["residential development", "commercial land", "industrial land", "logistics land", "mixed-use development", "transit-oriented land", "agricultural land"],
    "SG": ["commercial land", "mixed-use development", "industrial land", "logistics land", "transit-oriented land"],
    # South Asia
    "IN": ["residential development", "industrial land", "logistics land", "commercial land", "transit-oriented land", "data center land", "agricultural land", "mixed-use development"],
    "BD": ["residential development", "industrial land", "commercial land", "logistics land", "mixed-use development"],
    # East Asia
    "CN": ["industrial land", "logistics land", "residential development", "commercial land", "mixed-use development", "transit-oriented land", "data center land"],
    "JP": ["commercial land", "residential development", "logistics land", "industrial land", "transit-oriented land", "mixed-use development"],
    "KR": ["residential development", "commercial land", "logistics land", "industrial land", "transit-oriented land"],
    # Europe
    "ES": ["residential development", "commercial land", "logistics land", "industrial land", "mixed-use development", "tourism land", "agricultural land", "transit-oriented land"],
    "PT": ["residential development", "commercial land", "logistics land", "industrial land", "tourism land", "mixed-use development", "agricultural land"],
    "IT": ["residential development", "commercial land", "logistics land", "industrial land", "tourism land", "mixed-use development", "agricultural land"],
    "FR": ["residential development", "logistics land", "commercial land", "industrial land", "mixed-use development", "agricultural land", "transit-oriented land"],
    "DE": ["logistics land", "industrial land", "residential development", "commercial land", "data center land", "mixed-use development", "transit-oriented land"],
    "NL": ["logistics land", "industrial land", "residential development", "commercial land", "data center land", "mixed-use development"],
    "PL": ["logistics land", "industrial land", "residential development", "commercial land", "data center land", "mixed-use development"],
    "GB": ["residential development", "logistics land", "commercial land", "industrial land", "mixed-use development", "data center land"],
    # Latin America
    "BR": ["residential development", "logistics land", "industrial land", "commercial land", "agricultural land", "mixed-use development", "transit-oriented land"],
    "CO": ["residential development", "logistics land", "industrial land", "commercial land", "agricultural land", "mixed-use development"],
    "MX": ["industrial land", "logistics land", "residential development", "commercial land", "agricultural land", "mixed-use development", "transit-oriented land"],
    "AR": ["residential development", "agricultural land", "industrial land", "logistics land", "commercial land", "mixed-use development"],
    # Middle East & North Africa
    "SA": ["mixed-use development", "residential development", "commercial land", "industrial land", "logistics land", "tourism land"],
    "MA": ["residential development", "commercial land", "industrial land", "logistics land", "tourism land", "agricultural land"],
    "EG": ["residential development", "industrial land", "logistics land", "commercial land", "agricultural land", "mixed-use development"],
    "TR": ["residential development", "commercial land", "industrial land", "logistics land", "tourism land", "mixed-use development"],
    # Sub-Saharan Africa
    "NG": ["residential development", "commercial land", "industrial land", "logistics land", "agricultural land", "mixed-use development"],
    "KE": ["residential development", "commercial land", "industrial land", "logistics land", "agricultural land", "mixed-use development"],
    "ZA": ["residential development", "commercial land", "industrial land", "logistics land", "agricultural land", "tourism land", "mixed-use development"],
    # North America
    "US": ["residential development", "logistics land", "industrial land", "commercial land", "data center land", "mixed-use development", "transit-oriented land"],
    "CA": ["residential development", "logistics land", "industrial land", "commercial land", "data center land", "mixed-use development"],
    # Oceania
    "AU": ["residential development", "logistics land", "industrial land", "commercial land", "agricultural land", "tourism land", "mixed-use development"],
    # Fallback
    "GLOBAL": ["industrial land", "residential development", "logistics land", "commercial land", "mixed-use development", "agricultural land", "transit-oriented land", "data center land"],
}

# Runtime override table — LandIntel can inject web-discovered priorities per run
_DYNAMIC_SECTOR_OVERRIDES: dict[str, list[str]] = {}


def inject_dynamic_sector_priorities(country_code: str, priorities: list[str]) -> None:
    """Override sector priorities for a specific country for the current process lifetime.

    Called by LandIntel after web research to inject locally-verified land-market
    intelligence. Does not mutate the static dict — uses a separate override table
    so the static baseline is always recoverable.

    Args:
        country_code: ISO 3166-1 alpha-2 code (e.g. "MY", "FR") or "GLOBAL".
        priorities: Ordered list of sector labels. First entry = highest priority.
    """
    if country_code and isinstance(priorities, list) and priorities:
        _DYNAMIC_SECTOR_OVERRIDES[country_code.upper()] = [str(p) for p in priorities if p]

# Land-sector → concrete maps-query expansions. Each priority sector fans out
# into the parcel / development-site search intents that surface acquirable land.
_SECTOR_QUERY_EXPANSIONS: dict[str, list[str]] = {
    "industrial land": ["industrial land for sale", "industrial estate plot", "factory land for sale", "industrial development site"],
    "logistics land": ["logistics land for sale", "warehouse development site", "distribution hub land", "logistics park plot"],
    "residential development": ["residential land for sale", "development plot", "housing development land", "residential development site"],
    "commercial land": ["commercial land for sale", "retail development site", "office development plot", "commercial development land"],
    "mixed-use development": ["mixed-use development site", "mixed-use land for sale", "redevelopment site"],
    "transit-oriented land": ["land near transit station", "TOD development site", "land near MRT station", "land near railway station"],
    "agricultural land": ["agricultural land for sale", "farmland for sale", "plantation land for sale", "rural land for sale"],
    "data center land": ["data center land for sale", "data center development site", "land near power substation"],
    "tourism land": ["tourism development land", "hospitality development site", "resort land for sale"],
    "brownfield": ["brownfield site for sale", "former industrial site", "redevelopment land"],
}


def _now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _safe_float(value: Any, default: float | None = None) -> float | None:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except Exception:
        return default


def _coerce_anchor_site(anchor_site: Any) -> dict[str, float] | None:
    if isinstance(anchor_site, dict):
        lat = _safe_float(anchor_site.get("lat"))
        lon = _safe_float(anchor_site.get("lon"))
    elif isinstance(anchor_site, (tuple, list)) and len(anchor_site) >= 2:
        lat = _safe_float(anchor_site[0])
        lon = _safe_float(anchor_site[1])
    else:
        return None
    if lat is None or lon is None:
        return None
    return {"lat": float(lat), "lon": float(lon)}


def infer_location_context(anchor_site: Any = None, locality_label: str | None = None) -> dict[str, Any]:
    """Infer a conservative location context without adding a geocoder dependency."""
    anchor = _coerce_anchor_site(anchor_site)
    label = str(locality_label or "").strip()
    country_code = ""
    country = "Unresolved"
    region_label = label or "Coordinate anchor"
    if anchor:
        lat = anchor["lat"]
        lon = anchor["lon"]
        # Southeast Asia
        if 0.8 <= lat <= 7.5 and 99.0 <= lon <= 120.0:
            country_code, country = "MY", "CountryA"
        elif 1.1 <= lat <= 1.5 and 103.5 <= lon <= 104.1:
            country_code, country = "SG", "CountryC"
        elif -11.5 <= lat <= 6.5 and 95.0 <= lon <= 141.5:
            country_code, country = "ID", "CountryD"
        elif 5.0 <= lat <= 21.5 and 97.0 <= lon <= 106.0:
            country_code, country = "TH", "CountryE"
        elif 8.0 <= lat <= 23.5 and 102.0 <= lon <= 110.0:
            country_code, country = "VN", "CountryB"
        elif 4.5 <= lat <= 21.5 and 115.0 <= lon <= 127.0:
            country_code, country = "PH", "CountryF"
        # South Asia
        elif 6.5 <= lat <= 37.5 and 68.0 <= lon <= 97.5:
            country_code, country = "IN", "India"
        elif 20.0 <= lat <= 27.0 and 88.0 <= lon <= 93.0:
            country_code, country = "BD", "Bangladesh"
        # East Asia
        elif 18.0 <= lat <= 53.5 and 73.0 <= lon <= 135.0:
            country_code, country = "CN", "China"
        elif 24.0 <= lat <= 45.5 and 123.0 <= lon <= 146.0:
            country_code, country = "JP", "Japan"
        elif 33.0 <= lat <= 38.5 and 125.0 <= lon <= 130.0:
            country_code, country = "KR", "South Korea"
        # Europe
        elif 35.0 <= lat <= 44.5 and -10.0 <= lon <= 5.0:
            country_code, country = "ES", "Spain"
        elif 36.5 <= lat <= 42.5 and -9.5 <= lon <= -6.0:
            country_code, country = "PT", "Portugal"
        elif 35.5 <= lat <= 47.5 and 6.5 <= lon <= 19.0:
            country_code, country = "IT", "Italy"
        elif 41.0 <= lat <= 51.5 and -5.5 <= lon <= 10.0:
            country_code, country = "FR", "France"
        elif 47.0 <= lat <= 55.5 and 6.0 <= lon <= 15.5:
            country_code, country = "DE", "Germany"
        elif 49.0 <= lat <= 61.0 and -8.5 <= lon <= 2.5:
            country_code, country = "GB", "United Kingdom"
        elif 50.0 <= lat <= 55.0 and 14.0 <= lon <= 24.5:
            country_code, country = "PL", "Poland"
        elif 50.5 <= lat <= 53.6 and 3.4 <= lon <= 7.3:
            country_code, country = "NL", "Netherlands"
        # Latin America
        elif -34.0 <= lat <= 5.5 and -74.0 <= lon <= -34.0:
            country_code, country = "BR", "Brazil"
        elif -56.0 <= lat <= -22.0 and -73.5 <= lon <= -53.5:
            country_code, country = "AR", "Argentina"
        elif 14.0 <= lat <= 33.0 and -120.0 <= lon <= -86.0:
            country_code, country = "MX", "Mexico"
        elif -5.0 <= lat <= 13.0 and -79.0 <= lon <= -66.0:
            country_code, country = "CO", "Colombia"
        # Middle East & North Africa
        elif 16.0 <= lat <= 32.5 and 36.5 <= lon <= 56.0:
            country_code, country = "SA", "Saudi Arabia"
        elif 27.0 <= lat <= 36.0 and -13.5 <= lon <= -1.0:
            country_code, country = "MA", "Morocco"
        elif 22.0 <= lat <= 32.0 and 24.5 <= lon <= 37.5:
            country_code, country = "EG", "Egypt"
        elif 35.5 <= lat <= 42.5 and 25.5 <= lon <= 44.5:
            country_code, country = "TR", "Turkey"
        # Sub-Saharan Africa
        elif 4.0 <= lat <= 14.0 and 2.5 <= lon <= 15.0:
            country_code, country = "NG", "Nigeria"
        elif -5.0 <= lat <= 5.5 and 33.5 <= lon <= 42.5:
            country_code, country = "KE", "Kenya"
        elif -35.0 <= lat <= -22.0 and 16.5 <= lon <= 33.0:
            country_code, country = "ZA", "South Africa"
        # North America
        elif 24.5 <= lat <= 49.5 and -125.0 <= lon <= -66.5:
            country_code, country = "US", "United States"
        elif 42.0 <= lat <= 70.0 and -141.0 <= lon <= -52.5:
            country_code, country = "CA", "Canada"
        # Oceania
        elif -44.0 <= lat <= -10.0 and 113.0 <= lon <= 154.0:
            country_code, country = "AU", "Australia"
    if not country_code:
        country_code = "GLOBAL"
    # Dynamic overrides from LandIntel web research take precedence
    sector_priorities = list(
        _DYNAMIC_SECTOR_OVERRIDES.get(country_code)
        or _COUNTRY_SECTOR_PRIORITIES.get(country_code)
        or _COUNTRY_SECTOR_PRIORITIES["GLOBAL"]
    )
    return {
        "country": country,
        "country_code": None if country_code == "GLOBAL" else country_code,
        "region_label": region_label,
        "sector_priorities": sector_priorities,
        "resolution_source": "coordinate_bbox_heuristic" if anchor else "fallback",
    }


_LEGACY_DEFAULT_TARGETS: list[dict[str, Any]] = [
    {
        "target_id": GREENFIELD_TARGET_ID,
        "asset_role": "greenfield",
        "optimizer_category": "industrial_land",
        "reference_parcel": "Greenfield development land",
        "search_terms": [
            "industrial land for sale",
            "industrial estate plot",
            "logistics land for sale",
            "warehouse development site",
            "development plot for sale",
            "vacant land for sale",
            "greenfield development site",
            "land for sale near highway",
            "industrial development site",
        ],
        "maps_queries": [
            "industrial land for sale",
            "industrial estate plot",
            "logistics land for sale",
            "warehouse development site",
            "development plot for sale",
            "vacant land for sale",
            "greenfield development site",
            "land for sale near highway",
            "industrial development site",
        ],
        "rationale": (
            "Search for acquirable greenfield development land and vacant "
            "industrial / logistics plots near the anchor."
        ),
    },
    {
        "target_id": REDEVELOPMENT_TARGET_ID,
        "asset_role": "brownfield",
        "optimizer_category": "mixed_development_land",
        "reference_parcel": "Brownfield / rezoning redevelopment land",
        "search_terms": [
            "brownfield site for sale",
            "former industrial site",
            "redevelopment site for sale",
            "mixed-use development site",
            "land for redevelopment",
            "rezoning opportunity land",
            "underused commercial site",
            "land near transit station",
        ],
        "maps_queries": [
            "brownfield site for sale",
            "former industrial site",
            "redevelopment site for sale",
            "mixed-use development site",
            "land for redevelopment",
            "rezoning opportunity land",
            "underused commercial site",
            "land near transit station",
        ],
        "rationale": (
            "Brownfield and rezoning plays are treated as higher-uplift "
            "redevelopment land. Search for underused, transit-adjacent, or "
            "rezonable sites that can be repositioned to a higher-value use."
        ),
    },
]


@functools.lru_cache(maxsize=1)
def _known_categories() -> frozenset[str]:
    """P7 — Authoritative set of optimizer_category strings.

    Source of truth is the keyword corpus (one YAML per category at
    ``config/discovery_keywords/<cat>.yaml``). The specialist factory,
    the approval gate, and the discovery-plan generator all read from
    the same set so a new category is added by dropping in a YAML —
    not by editing five hardcoded allowlists.
    """
    try:
        from src.agentic_layer.config.keyword_corpus import load_corpus
        return frozenset(load_corpus().category_ids)
    except Exception:
        # Conservative fail-safe — preserves legacy behaviour when the
        # corpus hasn't loaded yet (early-bootstrap test contexts).
        return frozenset({"industrial_land", "mixed_development_land"})


def reset_categories_cache() -> None:
    """Drop the corpus-derived category cache. Tests call this after
    monkey-patching env vars that change the active corpus."""
    _known_categories.cache_clear()


def _categories_to_emit() -> list[str]:
    """P7 — Manifest-aware active-category selector.

    Precedence (highest → lowest):

      1. **Manifest quotas** (``REOS_PER_CATEGORY_QUOTAS_JSON`` +
         ``REOS_QUOTA_STRATEGY``, set by ``pipeline_orchestrator`` from
         ``manifest.discovery.per_category_quotas``). When
         ``strategy='strict'``, only asset classes with ``quota > 0`` are
         emitted — industrial_land=0 means the discovery layer scouts
         residential_land, commercial_land, etc. instead.
      2. **Legacy env override** (``REOS_DISCOVERY_CATEGORIES`` —
         comma-separated). Preserved for replays that don't set the
         manifest env vars.
      3. **Corpus default** — every asset class the corpus YAML knows
         about. No hardcoded allowlist.

    Returns at least one asset class — falls back to
    ``["industrial_land", "mixed_development_land"]`` only when the corpus
    is unavailable AND no env vars are set (the early-bootstrap or
    unit-test path).
    """
    known = _known_categories()
    quota_raw = os.getenv("REOS_PER_CATEGORY_QUOTAS_JSON", "").strip()
    if quota_raw:
        try:
            parsed = json.loads(quota_raw)
        except Exception:  # noqa: BLE001
            parsed = None
        if isinstance(parsed, dict):
            strategy = os.getenv("REOS_QUOTA_STRATEGY", "fill_down").strip().lower()
            if strategy == "strict":
                active = [str(c).strip().lower()
                          for c, q in parsed.items()
                          if _safe_int(q) > 0]
            else:
                active = [str(c).strip().lower() for c in parsed.keys()]
            cats = [c for c in active if c in known]
            if cats:
                return cats
    raw = os.getenv("REOS_DISCOVERY_CATEGORIES", "").strip()
    if raw:
        env_cats = [c.strip().lower() for c in raw.split(",") if c.strip()]
        # P7 — also honour the strict-zero-quota filter when env-driven.
        # If both env vars are set with strategy=strict, drop quota=0
        # categories even on this fallback path.
        if quota_raw:
            try:
                parsed = json.loads(quota_raw)
            except Exception:
                parsed = None
            if isinstance(parsed, dict) and os.getenv("REOS_QUOTA_STRATEGY", "").strip().lower() == "strict":
                env_cats = [c for c in env_cats if _safe_int(parsed.get(c, 1)) > 0]
        if env_cats:
            return env_cats
    if known:
        return sorted(known)
    return ["industrial_land", "mixed_development_land"]


def _safe_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _legacy_target(optimizer_category: str) -> dict[str, Any] | None:
    for entry in _LEGACY_DEFAULT_TARGETS:
        if entry["optimizer_category"] == optimizer_category:
            return dict(entry)
    return None


def _default_targets() -> list[dict[str, Any]]:
    """Build the discovery target list from the externalised corpus.

    For each category in :func:`_categories_to_emit`, we try the YAML
    corpus first; if it's missing or empty for that category, we fall
    back to the hardcoded :data:`_LEGACY_DEFAULT_TARGETS`. This keeps
    existing replays byte-identical while enabling new asset classes
    (residential_land, commercial_land, agricultural_land,
    mixed_development_land, transit_oriented_land) by config flip.
    """
    from src.agentic_layer.config.keyword_corpus import load_corpus

    bundle = load_corpus()
    out: list[dict[str, Any]] = []
    for cat_name in _categories_to_emit():
        cat = bundle.get(cat_name)
        legacy = _legacy_target(cat_name)
        if cat is None:
            if legacy is not None:
                out.append(legacy)
            continue
        # Pull English synonyms; merge with legacy `maps_queries` so the
        # existing asset-class runs return byte-identical query plans.
        en_terms = list((cat.languages.get("en", {}) or {}).get("synonyms", []) or [])
        if legacy:
            legacy_terms = list(legacy.get("maps_queries", []))
            for term in legacy_terms:
                if term not in en_terms:
                    en_terms.append(term)
        out.append({
            "target_id": cat.target_id,
            "asset_role": cat.asset_role,
            "optimizer_category": cat.optimizer_category,
            "reference_parcel": (legacy or {}).get(
                "reference_parcel",
                cat.raw.get("reference_parcel")
                or cat.raw.get("reference_asset")
                or cat.category,
            ),
            "search_terms": en_terms,
            "maps_queries": en_terms,
            "rationale": (legacy or {}).get(
                "rationale",
                f"Search for {cat.category.replace('_', ' ')} parcels around the anchor.",
            ),
            "corpus_source": "yaml",
        })
    return out


def build_default_land_plan(
    *,
    anchor_site: Any = None,
    radius_km: float | None = None,
    locality_label: str | None = None,
    source: str = "deterministic_fallback",
    status: str = "fallback",
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    anchor = _coerce_anchor_site(anchor_site)
    location_context = infer_location_context(anchor_site=anchor, locality_label=locality_label)
    payload = {
        "version": PLAN_VERSION,
        "status": status,
        "source": source,
        "knowledge_mode": "transferred_knowledge",
        "generated_at": _now_iso(),
        "locality_label": str(locality_label or "").strip(),
        "anchor_site": anchor,
        "radius_km": _safe_float(radius_km, 50.0),
        "location_context": location_context,
        "sector_priorities": location_context["sector_priorities"],
        "query_generation_mode": source,
        "strategy_summary": (
            "Use the greenfield / redevelopment land-opportunity pattern as a "
            "heuristic: hunt for acquirable greenfield development parcels and "
            "brownfield / rezoning redevelopment sites around the user-provided "
            "coordinate, ranked by development potential."
        ),
        "targets": _default_targets(),
        "warnings": list(warnings or []),
    }
    _apply_sector_priority_queries(payload)
    return payload


def _normalize_role(value: Any) -> str:
    """Normalise a development-posture role token.

    Returns the canonical land posture (``greenfield`` / ``brownfield``).
    Redevelopment/rezoning aliases are folded onto ``brownfield`` so old
    plans and replays keep round-tripping deterministically; everything
    else defaults to ``greenfield``.
    """
    normalized = str(value or "").strip().lower()
    if normalized in {"brownfield", "redevelopment", "rezoning_play", "rezoning"}:
        return "brownfield"
    return "greenfield"


def _optimizer_category_for_role(role: str, explicit: Any = None) -> str:
    """P7 — Honour any LLM-emitted asset class that the corpus knows about.

    Previous behaviour silently coerced every non-default string back to a
    single category via the role, which made HARD ZERO multi-asset-class
    runs impossible (every parcel ended up tagged with one
    ``optimizer_category`` and dropped by the strict-quota gate). The rule:
    if the LLM emits a string that matches a corpus asset class, keep it;
    otherwise fall through to the posture-based legacy heuristic so existing
    replays stay deterministic.
    """
    explicit_normalized = str(explicit or "").strip().lower()
    if explicit_normalized and explicit_normalized in _known_categories():
        return explicit_normalized
    # Legacy posture-based fallback (preserves replay determinism for
    # plans that never set optimizer_category).
    posture = _normalize_role(role)
    return "mixed_development_land" if posture == "brownfield" else "industrial_land"


def _list_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, list):
        values = value
    else:
        values = []
    result: list[str] = []
    for item in values:
        safe = str(item).strip()
        if safe and safe not in result:
            result.append(safe)
    return result


def normalize_land_plan(
    plan: dict[str, Any] | None,
    *,
    anchor_site: Any = None,
    radius_km: float | None = None,
    locality_label: str | None = None,
) -> dict[str, Any]:
    """Return a complete, safe land-discovery plan for LandIntel and preview use."""
    base = build_default_land_plan(
        anchor_site=anchor_site,
        radius_km=radius_km,
        locality_label=locality_label,
    )
    if not isinstance(plan, dict) or not plan:
        return base

    merged = {**base, **plan}
    merged["version"] = str(merged.get("version") or PLAN_VERSION)
    merged["status"] = str(merged.get("status") or base["status"])
    merged["source"] = str(merged.get("source") or base["source"])
    merged["knowledge_mode"] = str(merged.get("knowledge_mode") or "transferred_knowledge")
    merged["generated_at"] = str(merged.get("generated_at") or _now_iso())
    merged["locality_label"] = str(merged.get("locality_label") or locality_label or "")
    merged["anchor_site"] = _coerce_anchor_site(merged.get("anchor_site")) or _coerce_anchor_site(anchor_site)
    merged["radius_km"] = _safe_float(merged.get("radius_km"), _safe_float(radius_km, 50.0))
    merged["warnings"] = _list_strings(merged.get("warnings"))
    location_context = merged.get("location_context")
    if not isinstance(location_context, dict):
        location_context = infer_location_context(anchor_site=merged["anchor_site"], locality_label=merged["locality_label"])
    merged["location_context"] = location_context
    merged["sector_priorities"] = _list_strings(merged.get("sector_priorities") or location_context.get("sector_priorities")) or _COUNTRY_SECTOR_PRIORITIES["GLOBAL"]
    merged["query_generation_mode"] = str(merged.get("query_generation_mode") or merged.get("source") or "deterministic_fallback")

    raw_targets = plan.get("targets")
    if not isinstance(raw_targets, list) or not raw_targets:
        merged["targets"] = base["targets"]
        _apply_sector_priority_queries(merged)
        return merged

    normalized_targets: list[dict[str, Any]] = []
    for index, raw_target in enumerate(raw_targets, start=1):
        if not isinstance(raw_target, dict):
            continue
        role = _normalize_role(raw_target.get("asset_role"))
        target_id = str(raw_target.get("target_id") or raw_target.get("id") or f"{role}_target_{index}").strip()
        maps_queries = _list_strings(raw_target.get("maps_queries"))
        search_terms = _list_strings(raw_target.get("search_terms") or raw_target.get("local_equivalents"))
        if not maps_queries:
            maps_queries = search_terms
        if not search_terms:
            search_terms = maps_queries
        if not maps_queries and not search_terms:
            continue
        normalized_targets.append(
            {
                "target_id": target_id,
                "asset_role": role,
                "optimizer_category": _optimizer_category_for_role(role, raw_target.get("optimizer_category")),
                "reference_parcel": str(
                    raw_target.get("reference_parcel")
                    or raw_target.get("reference_asset")
                    or (
                        "Brownfield / rezoning redevelopment land"
                        if role == "brownfield"
                        else "Greenfield development land"
                    )
                ),
                "search_terms": search_terms,
                "maps_queries": maps_queries,
                "rationale": str(raw_target.get("rationale") or raw_target.get("reasoning") or "").strip(),
            }
        )

    merged["targets"] = normalized_targets or base["targets"]
    _apply_sector_priority_queries(merged)
    return merged


def _apply_sector_priority_queries(plan: dict[str, Any]) -> None:
    # P9.B-fix · H1 — Skip sector-priority expansion when the plan was
    # generated by an asset-class-aware source (LLM Scout or corpus
    # fallback). The expansion is legacy 2-target-era logic that bins
    # every greenfield priority onto every greenfield target — which can
    # silently re-pollute a target with off-posture queries AFTER the
    # validator has just removed them. The multi-asset-class world emits
    # per-target queries directly; the legacy expansion is no longer
    # needed and actively harmful.
    source = str(plan.get("source") or "").strip().lower()
    if source in {
        "llm_coordinate_scout",
        "corpus_fallback_after_llm_failure",
    }:
        return
    priorities = _list_strings(plan.get("sector_priorities"))
    if not priorities:
        return
    for target in plan.get("targets", []):
        if not isinstance(target, dict):
            continue
        role = _normalize_role(target.get("asset_role"))
        current_queries = _list_strings(target.get("maps_queries"))
        priority_queries: list[str] = []
        for sector in priorities:
            lowered_sector = sector.lower()
            expansions = _SECTOR_QUERY_EXPANSIONS.get(lowered_sector, [])
            # Redevelopment-leaning sectors (brownfield / rezoning / mixed-use /
            # transit-oriented) belong to the brownfield posture; everything
            # else (greenfield development land) belongs to greenfield.
            is_redevelopment = any(
                token in lowered_sector
                for token in ("brownfield", "redevelop", "mixed-use", "transit", "rezoning")
            )
            if role == "brownfield" and not is_redevelopment:
                continue
            if role != "brownfield" and is_redevelopment:
                continue
            for query in expansions:
                if query not in priority_queries:
                    priority_queries.append(query)
        merged_queries = priority_queries + [query for query in current_queries if query not in priority_queries]
        if merged_queries:
            target["maps_queries"] = merged_queries
            target["search_terms"] = _list_strings(target.get("search_terms")) + [
                query for query in priority_queries if query not in _list_strings(target.get("search_terms"))
            ]


def queries_from_land_plan(plan: dict[str, Any] | None) -> list[str]:
    normalized = normalize_land_plan(plan)
    queries: list[str] = []
    for target in normalized.get("targets", []):
        for query in _list_strings(target.get("maps_queries")):
            if query not in queries:
                queries.append(query)
    return queries


def target_for_query(plan: dict[str, Any] | None, query: str) -> dict[str, Any]:
    normalized = normalize_land_plan(plan)
    safe_query = str(query or "").strip().lower()
    for target in normalized.get("targets", []):
        queries = [item.lower() for item in _list_strings(target.get("maps_queries")) + _list_strings(target.get("search_terms"))]
        if safe_query in queries:
            return dict(target)
    for target in normalized.get("targets", []):
        for token in re.findall(r"[a-z0-9]+", safe_query):
            if token and any(token in candidate.lower() for candidate in _list_strings(target.get("maps_queries"))):
                return dict(target)
    targets = list(normalized.get("targets", []))
    return dict(targets[0]) if targets else dict(_default_targets()[0])


def infer_land_plan(
    *,
    anchor_site: Any = None,
    radius_km: float | None = None,
    locality_label: str | None = None,
    enable_rag: bool = True,
) -> dict[str, Any]:
    """Infer a land-discovery plan, using RAG only when explicitly enabled."""
    fallback = build_default_land_plan(
        anchor_site=anchor_site,
        radius_km=radius_km,
        locality_label=locality_label,
    )
    if not enable_rag or os.getenv("REOS_ENABLE_RAG", "0").strip() in {"0", "false", "False"}:
        return fallback
    try:
        from src.agentic_layer.rag_knowledge_base import CorporateKnowledgeBase

        return CorporateKnowledgeBase().infer_land_hunt_plan(
            anchor_site=anchor_site,
            radius_km=radius_km,
            locality_label=locality_label,
        )
    except Exception as exc:
        fallback["warnings"].append(f"RAG heuristic inference unavailable: {exc}")
        return fallback
