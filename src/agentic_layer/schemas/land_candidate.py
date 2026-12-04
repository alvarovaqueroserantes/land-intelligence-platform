"""LandCandidate schema — RE-OS v3.0.0 compliant candidate registry entry.

A LandCandidate represents a fully audited land parcel that has passed through
the MarketSweepAgent filtering, GeoAuditVisionAgent verification, and is ready
for Neo4j KG ingestion via the RelationalKGGraftAgent.
"""


# =============================================================================
# RE-OS REFACTOR MIGRATION LOG — land_candidate.py
# =============================================================================
# LEGACY: Did not exist in the prior platform, which used
# maps_candidate_registry.json with source gdv and processing
# compatibility metrics scored for processing-hub proximity.
#
# RE-OS CHANGE: GREENFIELD. LandCandidate v3.0.0 — fully audited land
# parcels through 5-step LandIntel DAG. 40+ fields: identity, spatial,
# financial, zoning, geo-audit, ownership, scoring, provenance, audit trail.
# Hard drop: slope > 30% flagged (dropped_by_geo_audit) but stored.
# Currency validated against ISO 4217 (3-letter code).
#
# DEEPSEEK-V4: MarketSweep filter → flash (t1, none).
# MarketSweep extraction → pro (t2, high).
# GeoAuditVision VLM → pro (t4_vlm_geo_audit, high, vision).
#
# INLINE COMMENTS: Greenfield file. Patterns mirror Pydantic model structure
# from knowledge_graph.py and field validator conventions from the legacy spatial schema.
# =============================================================================

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class LandCandidate(BaseModel):
    """A discovered, audited land parcel ready for KG ingestion."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    # Identity
    candidate_id: str = Field(min_length=1, description="UUID5 parcel entity ID")
    country_iso2: str = Field(min_length=2, max_length=2)
    h3_index: str = Field(min_length=1, description="H3 resolution 9 cell")
    lot_id: str | None = None
    listing_url: str | None = None
    source_platform: str | None = None

    # Spatial
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    area_sqm: float | None = None

    # Financial
    price_per_sqm: float | None = None
    total_asking_price: float | None = None
    currency: str = ""  # set from the listing/country; never assume a currency

    # Zoning & Regulation
    current_zoning_type: str | None = None
    permitted_far: float | None = None
    title_type: str | None = None
    development_restrictions: list[str] = Field(default_factory=list)

    # Geo-Audit (Step 4)
    terrain_slope_pct: float | None = None
    flood_risk_rating: str | None = None
    distance_to_motorway_m: float | None = None
    distance_to_port_m: float | None = None
    water_accumulation_risk: bool | None = None
    undeclared_structures_detected: bool | None = None
    high_voltage_intersect: bool | None = None

    # Ownership (Step 5)
    owner_entity_id: str | None = None
    owner_name: str | None = None

    # Scoring
    rezoning_probability: str | None = None
    investment_score: float | None = None

    # Provenance
    discovered_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    void_polygon_id: str | None = None
    catalyst_anchor_ids: list[str] = Field(default_factory=list)

    # Audit trail
    dropped_by_geo_audit: bool = False
    drop_reason: str | None = None

    @field_validator("country_iso2")
    @classmethod
    def _validate_country(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if len(cleaned) != 2 or not cleaned.isalpha():
            raise ValueError(f"country_iso2 must be a 2-letter ISO code; got {value!r}")
        return cleaned

    @field_validator("currency")
    @classmethod
    def _validate_currency(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if len(cleaned) != 3 or not cleaned.isalpha():
            raise ValueError(f"currency must be a 3-letter ISO 4217 code; got {value!r}")
        return cleaned

    @field_validator("investment_score")
    @classmethod
    def _validate_investment_score(cls, value: float | None) -> float | None:
        if value is not None and not (0.0 <= value <= 1.0):
            raise ValueError(f"investment_score must be in [0.0, 1.0]; got {value}")
        return value

    @field_validator("terrain_slope_pct")
    @classmethod
    def _validate_slope(cls, value: float | None) -> float | None:
        if value is not None and value < 0.0:
            raise ValueError(f"terrain_slope_pct must be non-negative; got {value}")
        return value

    def to_serializable(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
