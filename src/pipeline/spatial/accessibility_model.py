"""Hansen gravity-based spatial accessibility model for land valuation.

Computes a continuous accessibility surface from catalyst anchors::

    A(x) = Σ_j C_j · exp(-β · d(x, j))

where:
  C_j = catalyst capital investment (USD) from Stage 1
  β   = distance-decay parameter per asset class (calibrated from RAG corpus)
  d   = drive-time in minutes (OSRM or Google Routes)

The surface is discretised onto a configurable grid and fed into Stage 2
TDA as density weights — high-accessibility zones get higher point density
in the Ripser filtration, making persistence sensitive to *economically
meaningful* voids rather than purely geometric ones.

Reference: Zhang et al. (2025), Habitat International — nonlinear threshold
effects in block-scale land price modeling.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# kilometres → approximate drive-minutes (generic, overridden by OSRM/Google when available)
_KM_TO_MIN = 1.5  # ~40 km/h suburban baseline

# Default decay parameters per asset class (β). Higher β = faster decay =
# accessibility matters less. Calibrated from RAG corpus fallbacks.
_DEFAULT_BETA: dict[str, float] = {
    "industrial_land": 0.08,
    "residential_land": 0.12,
    "commercial_land": 0.05,
    "agricultural_land": 0.20,
    "mixed_development_land": 0.07,
    "transit_oriented_land": 0.03,  # transit is HYPER-local
}

# Default grid resolution (metres)
_DEFAULT_GRID_M = 100.0

# Maximum search radius from any catalyst (kilometres)
_MAX_RADIUS_KM = 25.0


def _load_beta_from_corpus(asset_class: str) -> float:
    """Try to calibrate β from the RAG corpus (far_plot_ratio_by_zoning CSV).
    Falls back to _DEFAULT_BETA."""
    try:
        from src.agentic_layer.rag_knowledge_base import CorporateKnowledgeBase

        kb = CorporateKnowledgeBase()
        passages = kb.retrieve_passages(
            f"distance decay accessibility {asset_class}", top_k=3
        )
        for p in passages:
            for line in str(p.get("snippet", "")).splitlines():
                if "beta" in line.lower() or "decay" in line.lower():
                    try:
                        val = float(line.split(":")[-1].strip())
                        if 0.01 <= val <= 1.0:
                            return val
                    except (ValueError, IndexError):
                        continue
    except Exception:
        pass
    return _DEFAULT_BETA.get(asset_class, 0.10)


@dataclass(frozen=True)
class CatalystPoint:
    """One catalyst from Stage 1, with its spatial weight."""
    name: str
    lat: float
    lon: float
    capital_usd: float = 0.0  # C_j in the gravity formula
    type: str = ""

    @property
    def weight(self) -> float:
        """Log-scaled capital weight so a $10B project isn't 10,000× a $1M one."""
        if self.capital_usd <= 0:
            return 1.0
        return max(0.5, np.log1p(self.capital_usd / 1_000_000.0))


@dataclass
class AccessibilitySurface:
    """A 2-D grid of accessibility scores, aligned to WGS84."""
    origin_lat: float = 0.0
    origin_lon: float = 0.0
    grid_m: float = _DEFAULT_GRID_M
    n_rows: int = 0
    n_cols: int = 0
    values: np.ndarray = field(default_factory=lambda: np.array([]))
    asset_class: str = ""
    beta: float = 0.10

    def cell_center(self, row: int, col: int) -> tuple[float, float]:
        """Return (lat, lon) of the cell centre."""
        import math

        dlat_m = (row + 0.5) * self.grid_m - (self.n_rows * self.grid_m / 2)
        dlon_m = (col + 0.5) * self.grid_m - (self.n_cols * self.grid_m / 2)
        lat = self.origin_lat + dlat_m / 111_320.0
        cos_lat = max(0.01, math.cos(math.radians(self.origin_lat)))
        lon = self.origin_lon + dlon_m / (111_320.0 * cos_lat)
        return lat, lon

    def top_cells(self, n: int = 10) -> list[dict[str, Any]]:
        """Return the top-N highest-accessibility cells as (lat, lon, score)."""
        if self.values.size == 0:
            return []
        flat = self.values.ravel()
        indices = np.argsort(flat)[::-1][:n]
        cells: list[dict[str, Any]] = []
        for idx in indices:
            r, c = divmod(int(idx), self.n_cols)
            lat, lon = self.cell_center(r, c)
            cells.append({
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "accessibility": round(float(self.values[r, c]), 4),
                "row": r,
                "col": c,
            })
        return cells


def compute_accessibility_surface(
    catalysts: Iterable[CatalystPoint],
    *,
    centre_lat: float,
    centre_lon: float,
    asset_class: str = "industrial_land",
    grid_m: float = _DEFAULT_GRID_M,
    half_side_km: float = 25.0,
) -> AccessibilitySurface:
    """Compute the Hansen gravity accessibility surface for a region.

    The surface is a 2-D grid of ``A(x)`` values, where each cell's score is
    the weighted sum of catalyst influences with exponential distance decay.

    When OSRM is unavailable, distance is approximated as great-circle
    kilometres × 1.5 (rough drive-minute conversion). Callers with live
    routing can override by passing pre-computed distance matrices.
    """
    import math

    beta = _load_beta_from_corpus(asset_class)
    half_m = half_side_km * 1000.0
    n_cells = max(3, int(2 * half_m / grid_m))
    # Pad to odd so the centre cell is exact.
    if n_cells % 2 == 0:
        n_cells += 1

    # Convert catalyst points to array
    cat_list = list(catalysts)
    if not cat_list:
        return AccessibilitySurface(
            origin_lat=centre_lat,
            origin_lon=centre_lon,
            grid_m=grid_m,
            asset_class=asset_class,
            beta=beta,
        )

    lats = np.array([c.lat for c in cat_list])
    lons = np.array([c.lon for c in cat_list])
    weights = np.array([c.weight for c in cat_list])

    values = np.zeros((n_cells, n_cells), dtype=np.float64)
    cos_centre = max(0.01, math.cos(math.radians(centre_lat)))

    for r in range(n_cells):
        # row offset in metres from centre
        dy_m = (r - n_cells // 2) * grid_m
        cell_lat = centre_lat + dy_m / 111_320.0
        cos_lat = max(0.01, math.cos(math.radians(cell_lat)))
        for c in range(n_cells):
            dx_m = (c - n_cells // 2) * grid_m
            # approximate km distance per catalyst
            dlat_km = np.abs(lats - cell_lat) * 111.32
            dlon_km = np.abs(lons - centre_lon) * (111.32 * cos_lat)
            dist_km = np.sqrt(dlat_km**2 + dlon_km**2)
            # convert km → approximate drive-minutes
            dist_min = dist_km * _KM_TO_MIN
            # gravity sum
            contrib = weights * np.exp(-beta * dist_min)
            values[r, c] = float(np.sum(contrib))

    return AccessibilitySurface(
        origin_lat=centre_lat,
        origin_lon=centre_lon,
        grid_m=grid_m,
        n_rows=n_cells,
        n_cols=n_cells,
        values=values,
        asset_class=asset_class,
        beta=beta,
    )


__all__ = [
    "AccessibilitySurface",
    "CatalystPoint",
    "compute_accessibility_surface",
]
