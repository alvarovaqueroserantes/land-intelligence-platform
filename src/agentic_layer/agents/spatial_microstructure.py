"""Stage 1.5 — Spatial Microstructure Agent (Hansen gravity accessibility).

Runs between CatalystScout (Stage 1) and TopologyVoidDetector (Stage 2).
Computes a continuous accessibility surface from catalyst anchors and
produces density-weighted seed points that make TDA persistence sensitive
to *economically meaningful* voids.

Algorithm:
  A(x) = Σ_j C_j · exp(-β · d(x, j))
  where C_j = log-scaled catalyst capital, β = distance-decay per asset class.

Integration:
  - Input: ``state["predictive_anchors"]`` (anchors from Stage 1; the legacy
    ``state["catalyst_scout"]`` key is still accepted as a fallback)
  - Output: ``state["spatial_microstructure"]`` with accessibility_surface
    and top_cells[] fed as density weights into Stage 2.
"""
from __future__ import annotations

import logging
from typing import Any

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.pipeline.spatial.accessibility_model import (
    AccessibilitySurface,
    CatalystPoint,
    compute_accessibility_surface,
)

logger = logging.getLogger(__name__)

# Skip microstructure analysis if fewer than this many catalysts exist.
_MIN_CATALYSTS_FOR_SURFACE = 2


class SpatialMicrostructureAgent(LandStageAgent):
    """Compute spatial accessibility surface from catalyst anchors.

    Inherits ``call_with_budget()`` and rate-limiting from ``LandStageAgent``.
    """

    def __init__(self, *, rpm: int = 60, daily_budget_usd: float | None = None) -> None:
        super().__init__(rpm=rpm, daily_budget_usd=daily_budget_usd)
        self._agent_name = "spatial_microstructure"

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        """Run the accessibility surface computation.

        ``state`` is expected to carry at minimum:
          * ``country_iso2`` (str)
          * ``asset_class`` (str)
          * ``catalyst_scout`` (list[dict]) — anchors from Stage 1
          * ``region_label`` (str, optional)
        """
        # The CatalystScout stage writes its anchors to ``state["predictive_anchors"]``
        # (see LandDiscoveryOrchestrator._run_stage). This agent historically read
        # ``state["catalyst_scout"]``, which the orchestrator never sets — so on every
        # live run catalysts_raw was [] and the stage always short-circuited to
        # "insufficient_catalysts", making the whole accessibility surface (and its
        # density seeds feeding Stage-2 TDA) a permanent no-op. Read the canonical
        # key first; keep the legacy key as a fallback for direct unit-test seeding.
        catalysts_raw = state.get("predictive_anchors") or state.get("catalyst_scout") or []
        if not isinstance(catalysts_raw, list):
            catalysts_raw = []

        country = str(state.get("country_iso2", ""))
        asset_class = str(state.get("asset_class", "industrial_land"))
        region = str(state.get("region_label", ""))

        if len(catalysts_raw) < _MIN_CATALYSTS_FOR_SURFACE:
            logger.info(
                "SpatialMicrostructure: only %d catalysts (need ≥%d) — skipping surface.",
                len(catalysts_raw),
                _MIN_CATALYSTS_FOR_SURFACE,
            )
            return {
                "skipped": True,
                "reason": "insufficient_catalysts",
                "catalyst_count": len(catalysts_raw),
                "surface": None,
                "top_cells": [],
            }

        # Build catalyst points from Stage 1 anchors.
        cat_points: list[CatalystPoint] = []
        centre_lat_sum = centre_lon_sum = 0.0
        for a in catalysts_raw:
            if not isinstance(a, dict):
                continue
            lat = _safe_float(a.get("lat") or a.get("latitude"))
            lon = _safe_float(a.get("lon") or a.get("longitude"))
            if lat is None or lon is None:
                continue
            capital = _safe_float(
                a.get("announced_budget_usd")
                or a.get("capital_usd")
                or a.get("budget")
            )
            cat_points.append(
                CatalystPoint(
                    name=str(a.get("name", "")),
                    lat=lat,
                    lon=lon,
                    capital_usd=capital or 0.0,
                    type=str(a.get("type", "")),
                )
            )
            centre_lat_sum += lat
            centre_lon_sum += lon

        if not cat_points:
            return {
                "skipped": True,
                "reason": "no_geocoded_catalysts",
                "catalyst_count": len(catalysts_raw),
                "surface": None,
                "top_cells": [],
            }

        centre_lat = centre_lat_sum / len(cat_points)
        centre_lon = centre_lon_sum / len(cat_points)

        # Compute the accessibility surface.
        surface = compute_accessibility_surface(
            cat_points,
            centre_lat=centre_lat,
            centre_lon=centre_lon,
            asset_class=asset_class,
        )

        top_cells = surface.top_cells(n=20)

        # Produce density seed points for Stage 2 TDA.
        # Top accessibility cells become additional point-cloud seeds so
        # the Ripser filtration weights high-value zones more heavily.
        density_seeds: list[dict[str, Any]] = []
        for tc in top_cells:
            if tc.get("accessibility", 0.0) > 0.01:
                repeat = max(1, int(tc["accessibility"] / max(0.1, surface.values.max()) * 5))
                for _ in range(min(repeat, 5)):
                    density_seeds.append({
                        "lat": tc["lat"],
                        "lon": tc["lon"],
                        "weight": tc["accessibility"],
                        "source": "accessibility_surface",
                    })

        logger.info(
            "SpatialMicrostructure: %d catalysts → surface (%d×%d @ %.0fm), "
            "%d top cells, %d density seeds for TDA.",
            len(cat_points),
            surface.n_rows,
            surface.n_cols,
            surface.grid_m,
            len(top_cells),
            len(density_seeds),
        )

        return {
            "skipped": False,
            "catalyst_count": len(cat_points),
            "surface": {
                "origin_lat": round(surface.origin_lat, 6),
                "origin_lon": round(surface.origin_lon, 6),
                "grid_m": surface.grid_m,
                "n_rows": surface.n_rows,
                "n_cols": surface.n_cols,
                "max_accessibility": round(float(surface.values.max()), 4),
                "beta": surface.beta,
            },
            "top_cells": top_cells,
            "density_seeds": density_seeds,
        }


def _safe_float(v: Any) -> float | None:
    """Coerce to float, returning None on failure."""
    if v is None:
        return None
    try:
        f = float(v)
        return f if f == f else None  # NaN guard
    except (TypeError, ValueError):
        return None


__all__ = ["SpatialMicrostructureAgent"]
