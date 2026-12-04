"""Catalyst schema — predictive infrastructure anchor model for RE-OS LandIntel.

A CatalystAnchor represents a future or ongoing infrastructure development
project that signals land value appreciation in its surrounding H3 cells.
Extracted by the CatalystScoutAgent from government masterplans, tender
registers, and economic news portals.
"""


# =============================================================================
# RE-OS REFACTOR MIGRATION LOG — catalyst.py
# =============================================================================
# LEGACY: This file did not exist in the prior platform. Discovery was
# driven by point-density clustering (Ripser on source point clouds) and
# specialist agent keyword searches against industrial registries — no
# infrastructure catalyst concept existed.
#
# RE-OS CHANGE: GREENFIELD. New CatalystAnchor Pydantic model representing
# predictive infrastructure anchors (HSR stations, data centers, port
# expansions, industrial parks) signaling land value appreciation.
# CATALYST_TYPES enum defines 14 categories. Anchors feed into Step 2
# (TopologyVoidAgent) which maps point-density fields around them to
# isolate structural unbuilt spaces (cocycles).
#
# DEEPSEEK-V4: CatalystScoutAgent extraction → flash (t1, thinking_mode:
# none). Anchor confidence validation → pro (t2, thinking_mode: high).
#
# INLINE COMMENTS: Greenfield file — no legacy comments to preserve.
# Documentation follows Pydantic 2.x patterns from knowledge_graph.py.
# =============================================================================

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ---------------------------------------------------------------------------
# Allowed catalyst types
# ---------------------------------------------------------------------------

CATALYST_TYPES: set[str] = {
    "high_speed_rail_station",
    "highway_interchange",
    "port_expansion",
    "airport_expansion",
    "data_center",
    "industrial_park",
    "special_economic_zone",
    "power_substation",
    "water_treatment_plant",
    "university_campus",
    "hospital_complex",
    "transit_hub",
    "logistics_hub",
    "mixed_development",
    "other",
}


class CatalystAnchor(BaseModel):
    """One predictive infrastructure anchor."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    anchor_id: str = Field(min_length=1)
    project_name: str = Field(min_length=1)
    catalyst_type: str
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    h3_index: str = Field(min_length=1)
    country_iso2: str = Field(min_length=2, max_length=2)
    announcement_date: datetime | None = None
    expected_completion_date: datetime | None = None
    budget_usd: float | None = None
    source_urls: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    extracted_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    description: str | None = None
    status: str | None = None
    affected_h3_cells: list[str] = Field(default_factory=list)

    @field_validator("catalyst_type")
    @classmethod
    def _validate_catalyst_type(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned not in CATALYST_TYPES:
            raise ValueError(
                f"catalyst_type must be one of {sorted(CATALYST_TYPES)}; got {value!r}"
            )
        return cleaned

    @field_validator("country_iso2")
    @classmethod
    def _validate_country(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if len(cleaned) != 2 or not cleaned.isalpha():
            raise ValueError(f"country_iso2 must be a 2-letter ISO code; got {value!r}")
        return cleaned

    def to_serializable(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
