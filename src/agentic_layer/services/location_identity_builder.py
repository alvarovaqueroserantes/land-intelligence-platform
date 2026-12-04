"""LocationIdentity builder — Phase 1 (G-01) wiring helper.

Translates the agent's existing listing-dict shape (the output of
`land_intel_agent._provider_candidate_to_listing`) into a fully populated
`LocationIdentity`. Designed as a pure function so it can be unit-tested
without invoking the agent.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §10.1 (StagedCandidate
schema) and §8 G-01 (LocationIdentity contract).
"""
from __future__ import annotations

from typing import Any

from src.agentic_layer.schemas.location_identity import (
    GEOCODE_METHODS,
    GEOCODE_SOURCES,
    LocationIdentity,
)

# ---------------------------------------------------------------------------
# Documented NACE mapping (technical/agentic-intelligence.md §1.4 + per Phase-1
# operational decision: keep the table here so it's owned by the schema layer
# rather than scattered across the agent monolith).
# ---------------------------------------------------------------------------

# asset class → (NACE Rev.2 industry_code, industry_label). Land parcels sit
# under NACE 68.10 (buying/selling own real estate); the label carries the
# asset class so downstream reporting stays specific.
_ASSET_CLASS_TO_NACE: dict[str, tuple[str, str]] = {
    "industrial_land": ("68.10", "Real estate — industrial land"),
    "residential_land": ("68.10", "Real estate — residential land"),
    "commercial_land": ("68.10", "Real estate — commercial land"),
    "agricultural_land": ("68.10", "Real estate — agricultural land"),
    "mixed_development_land": ("68.10", "Real estate — mixed-use land"),
    "transit_oriented_land": ("68.10", "Real estate — transit-oriented land"),
}

# Fallback for an unrecognised / missing asset class — generic real-estate NACE.
_DEFAULT_NACE: tuple[str, str] = ("68.10", "Real estate activities")

_PROVIDER_TO_GEOCODE_SOURCE: dict[str, str] = {
    "google_places": "google_places",
    "brightdata_dataset": "brightdata_dataset",
    "brightdata_google_maps": "brightdata_google_maps",
    "overpass_osm": "overpass_osm",
    "overpass_testing": "overpass_osm",
    "brave_search": "brave_search",
    "ddgs": "ddgs",
    "client_inventory": "client_inventory",
    "rag": "rag",
}


def _coalesce_str(*candidates: Any, default: str) -> str:
    """Return the first non-empty stripped string, else `default`."""
    for value in candidates:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return default


def _resolve_industry(asset_class: str) -> tuple[str, str]:
    cleaned = (asset_class or "").strip().lower()
    return _ASSET_CLASS_TO_NACE.get(cleaned, _DEFAULT_NACE)


def _resolve_geocode_source(provider_name: str) -> str:
    cleaned = (provider_name or "").strip().lower()
    if cleaned in _PROVIDER_TO_GEOCODE_SOURCE:
        return _PROVIDER_TO_GEOCODE_SOURCE[cleaned]
    if cleaned in GEOCODE_SOURCES:
        return cleaned
    return "unknown"


def _normalize_geocode_method(method: str) -> str:
    cleaned = (method or "").strip().lower()
    if cleaned in GEOCODE_METHODS:
        return cleaned
    # Fall back to provider-native — the most common Phase-1 outcome since
    # every documented maps provider returns lat/lon directly.
    return "provider_native"


def _normalize_country_iso2(value: str | None, *, default: str = "XX") -> str:
    if not value:
        return default
    cleaned = value.strip().upper()
    if len(cleaned) != 2 or not cleaned.isalpha():
        return default
    return cleaned


def build_location_identity_from_listing(
    *,
    listing: dict[str, Any],
    qualified_company_name: str,
    asset_class: str,
    asset_role: str,
    matched_target_id: str,
    provider_name: str,
    country_iso2: str | None = None,
    geocode_method: str | None = None,
    geocode_confidence: float | None = None,
    duplicate_of: str | None = None,
) -> LocationIdentity | None:
    """Build a `LocationIdentity` from the agent's existing listing dict.

    Returns `None` if the listing lacks required spatial data (no lat/lon and
    no address). The caller is responsible for either falling through to
    `GeocodeService` or rejecting the row.
    """
    lat_raw = listing.get("lat")
    lon_raw = listing.get("lon")
    if lat_raw in (None, "") or lon_raw in (None, ""):
        return None
    try:
        latitude = float(lat_raw)
        longitude = float(lon_raw)
    except (TypeError, ValueError):
        return None

    industry_code, industry_label = _resolve_industry(asset_class)
    address_line = _coalesce_str(listing.get("address"), default="Address not recorded")
    locality = _coalesce_str(listing.get("district"), listing.get("city"), default="Unknown")
    region = _coalesce_str(
        listing.get("province"),
        listing.get("region"),
        listing.get("state"),
        default="Unknown",
    )
    company_name = _coalesce_str(qualified_company_name, listing.get("name"), default="Unknown facility")
    asset_role_clean = _coalesce_str(asset_role, listing.get("asset_role"), default="mixed")
    bbox_membership = _coalesce_str(matched_target_id, listing.get("matched_target_id"), default="UNKNOWN")
    country = _normalize_country_iso2(country_iso2)

    method = _normalize_geocode_method(geocode_method or "provider_native")
    confidence = (
        float(geocode_confidence)
        if geocode_confidence is not None
        else (1.0 if method == "provider_native" else 0.5)
    )
    confidence = max(0.0, min(1.0, confidence))
    source = _resolve_geocode_source(provider_name)

    try:
        return LocationIdentity(
            company_name=company_name,
            legal_name=None,
            industry_label=industry_label,
            industry_code=industry_code,
            asset_class=(asset_class or "").strip().lower(),
            asset_role=asset_role_clean,
            address_line=address_line,
            locality=locality,
            region=region,
            country_iso2=country,
            postal_code=None,
            latitude=latitude,
            longitude=longitude,
            geocode_confidence=confidence,
            geocode_source=source,
            geocode_method=method,
            bbox_membership=bbox_membership,
            duplicate_of=duplicate_of,
        )
    except Exception:
        # Any validator failure falls through to the caller, which will skip
        # the candidate at the completeness gate. Never raise — Phase-0
        # characterization invariant: the agent must produce a registry,
        # never crash on a single bad row.
        return None
