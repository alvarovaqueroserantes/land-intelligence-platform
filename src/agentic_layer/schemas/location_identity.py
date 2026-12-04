"""LocationIdentity — Phase 1 (G-01) schema.

A required sub-record on every staged LandIntel candidate. Every candidate that
enters `04_agentic/maps_candidate_registry.json` MUST carry a fully populated
`LocationIdentity`; otherwise it is rejected at the completeness gate before
staging (see `completeness_gate_passes`).

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-01,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §4 Phase 1.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ---------------------------------------------------------------------------
# Allowed enums — kept as `set[str]` so validators are O(1) and the union is
# easy to extend in later phases without a new Pydantic version bump.
# ---------------------------------------------------------------------------

GEOCODE_SOURCES: set[str] = {
    "google_places",
    "brightdata_dataset",
    "brightdata_google_maps",
    "overpass_osm",
    "brave_search",
    "ddgs",
    "llm",
    "client_inventory",
    "rag",
    "unknown",
}

GEOCODE_METHODS: set[str] = {
    # Tier 0 — provider returned native lat/lon for this row
    "provider_native",
    # Tier 1 — BrightData Dataset reverse-resolution (operational primary)
    "brightdata_dataset_lookup",
    # Tier 2 — BrightData Maps SERP reverse-resolution
    "brightdata_serp_lookup",
    # Tier 3 — Overpass tag query
    "overpass_lookup",
    # Tier 4 — Google Places Find Place from Text (fallback only)
    "google_places_lookup",
    # Tier 5 — LLM-extracted address tokens (last resort)
    "llm_inferred",
}

# Completeness-gate threshold (reference plan G-01 acceptance criterion).
# A candidate without provider-native geometry whose geocode_confidence falls
# below this threshold is rejected before staging.
COMPLETENESS_GATE_MIN_CONFIDENCE = 0.40


class LocationIdentity(BaseModel):
    """Phase-1 mandatory identity record for every staged candidate.

    Required: company_name, industry_label, industry_code, asset_class,
    asset_role, address_line, locality, region, country_iso2, latitude,
    longitude, geocode_confidence, geocode_source, geocode_method,
    bbox_membership.

    Optional: legal_name, postal_code, duplicate_of.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    company_name: str = Field(min_length=1)
    legal_name: str | None = None

    industry_label: str = Field(min_length=1)
    industry_code: str = Field(min_length=1)
    asset_class: str = Field(min_length=1)
    asset_role: str = Field(min_length=1)

    address_line: str = Field(min_length=1)
    locality: str = Field(min_length=1)
    region: str = Field(min_length=1)
    country_iso2: str
    postal_code: str | None = None

    latitude: float
    longitude: float

    geocode_confidence: float
    geocode_source: str
    geocode_method: str

    bbox_membership: str = Field(min_length=1)
    duplicate_of: str | None = None

    # ---------------------------------------------------------------------
    # Validators
    # ---------------------------------------------------------------------

    @field_validator("country_iso2")
    @classmethod
    def _validate_country_iso2(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if len(cleaned) != 2 or not cleaned.isalpha():
            raise ValueError(
                f"country_iso2 must be a 2-letter ISO-3166-1 alpha-2 code; got {value!r}"
            )
        return cleaned

    @field_validator("latitude")
    @classmethod
    def _validate_latitude(cls, value: float) -> float:
        if not (-90.0 <= value <= 90.0):
            raise ValueError(f"latitude must be in [-90, 90]; got {value}")
        return float(value)

    @field_validator("longitude")
    @classmethod
    def _validate_longitude(cls, value: float) -> float:
        if not (-180.0 <= value <= 180.0):
            raise ValueError(f"longitude must be in [-180, 180]; got {value}")
        return float(value)

    @field_validator("geocode_confidence")
    @classmethod
    def _validate_geocode_confidence(cls, value: float) -> float:
        # Required field per G-01 acceptance criterion: never default silently.
        # Pydantic enforces presence by absence-of-default; this validator
        # additionally pins the [0, 1] range.
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"geocode_confidence must be in [0.0, 1.0]; got {value}")
        return float(value)

    @field_validator("geocode_source")
    @classmethod
    def _validate_geocode_source(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned not in GEOCODE_SOURCES:
            raise ValueError(
                f"geocode_source must be one of {sorted(GEOCODE_SOURCES)}; got {value!r}"
            )
        return cleaned

    @field_validator("geocode_method")
    @classmethod
    def _validate_geocode_method(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned not in GEOCODE_METHODS:
            raise ValueError(
                f"geocode_method must be one of {sorted(GEOCODE_METHODS)}; got {value!r}"
            )
        return cleaned

    # ---------------------------------------------------------------------
    # Convenience
    # ---------------------------------------------------------------------

    def has_provider_native_geometry(self) -> bool:
        """True if the lat/lon came directly from a provider, not via geocoding fallback."""
        return self.geocode_method == "provider_native"

    def to_serializable(self) -> dict[str, Any]:
        """Stable dict for embedding inside `maps_candidate_registry.json`."""
        return self.model_dump(mode="json")


def completeness_gate_passes(
    identity: LocationIdentity,
    *,
    min_confidence: float = COMPLETENESS_GATE_MIN_CONFIDENCE,
) -> bool:
    """Phase-1 completeness gate (reference plan G-01 acceptance criterion).

    A candidate is rejected before staging if **both** conditions hold:
      • `geocode_confidence < min_confidence`, AND
      • `geocode_method != "provider_native"` (i.e. no provider-native geometry).

    Provider-native geometry always passes regardless of the recorded
    confidence value, because the lat/lon was returned directly by Google
    Places / BrightData / Overpass and was not inferred.
    """
    if identity.has_provider_native_geometry():
        return True
    return identity.geocode_confidence >= min_confidence
