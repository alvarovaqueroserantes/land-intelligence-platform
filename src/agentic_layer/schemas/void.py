"""VoidPolygon schema — Step-2 topological void model for RE-OS LandIntel.

A VoidPolygon is a ranked "hole" in the built-environment density field around
a predictive infrastructure anchor: a region where *nothing has been built* yet
which is surrounded by high-value infrastructure. Persistent-homology H1
features (cocycles) over a Google-Places density point cloud isolate these
voids; the SNR of each feature ranks how probable it is to be vacant,
investable land.

Produced by ``TopologyVoidAgent`` (reusing ``src/topology``); consumed by
``MarketSweepAgent`` (which scopes the listing sweep to void cells).
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class VoidPolygon(BaseModel):
    """One ranked topological void around a catalyst anchor."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    void_polygon_id: str = Field(min_length=1, description="deterministic UUID5")
    rank: int = Field(default=0, ge=0)
    # Centroid of the void (best-effort; may be the anchor when the cocycle
    # boundary can't be georeferenced offline).
    centroid_lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    centroid_lon: float | None = Field(default=None, ge=-180.0, le=180.0)
    radius_m: float | None = Field(default=None, ge=0.0)
    # Persistent-homology signal.
    persistence_snr: float = Field(default=0.0, ge=0.0)
    warped_birth_m: float | None = None
    warped_death_m: float | None = None
    # H3 cells the void covers — the MarketSweep void-intersection key.
    h3_cells: list[str] = Field(default_factory=list)
    area_sqm_estimate: float | None = Field(default=None, ge=0.0)
    # Which catalyst anchors generated this void.
    catalyst_anchor_ids: list[str] = Field(default_factory=list)
    method: str = "persistent_homology"

    def to_serializable(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


__all__ = ["VoidPolygon"]
