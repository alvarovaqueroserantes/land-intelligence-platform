"""Country geography for focus-aware region sampling (Flow-1 country launcher).

The global H3 walk tiles the planet at one resolution (default res-2 ≈ 365 km
cells) and keeps a cell only if its *center* reverse-geocodes to an allowlisted
country. Two failure modes follow from that:

  * **Wrong continent.** The walk only visits the continents in
    ``continent_order``; a country in a continent the order omits yields zero
    cells (e.g. Australia is ``oceania`` but the SE-Asia profile only walks
    ``asia``).
  * **Too small for the resolution.** A country smaller than one res-2 cell
    (CountryC ≈ 50 km) contains *no* cell center, so the strict allowlist drops
    every candidate.

This module makes a country focus self-sizing: for each selected country it
grid-samples that country's bounding box at a **per-country resolution + search
radius scaled to the country's size** (CountryC → res-5 / ~15 km, Australia →
res-2 / 100 km), reverse-geocode-confirms each cell so it stays inside the
country, and groups the result by continent. The conductor injects this directly
into :class:`RegionSampler` (bounded work — only the selected countries' boxes,
never the whole globe), so both failure modes disappear.

The table covers the cockpit launcher's curated country list
(``frontend/src/lib/swarm/countries.ts``). Boxes are deliberately a touch
generous; the per-cell reverse-geocode confirmation trims any overhang into
neighbours or the sea.
"""

from __future__ import annotations

from collections.abc import Callable

import h3

from src.config.logger import get_logger
from src.runtime.swarm.region_sampler import DEFAULT_CONTINENT_ORDER, classify_continent

logger = get_logger("Swarm.CountryGeo")

# ISO-3166-1 alpha-2 → (lat_min, lat_max, lon_min, lon_max). Mainland-focused
# (excludes far-flung overseas territories so the box stays tight).
COUNTRY_BBOX: dict[str, tuple[float, float, float, float]] = {
    # Southeast Asia
    "MY": (0.8, 7.4, 99.6, 119.3),
    "ID": (-11.0, 6.1, 95.0, 141.0),
    "TH": (5.6, 20.5, 97.3, 105.6),
    "VN": (8.2, 23.4, 102.1, 109.5),
    "PH": (4.6, 19.6, 116.9, 126.6),
    "SG": (1.15, 1.48, 20.65958, 104.1),
    "KH": (10.4, 14.7, 102.3, 107.6),
    "LA": (13.9, 22.5, 100.1, 107.7),
    "MM": (9.6, 28.5, 92.2, 101.2),
    "BN": (4.0, 5.1, 114.0, 115.4),
    "TL": (-9.5, -8.1, 124.0, 127.3),
    # East & South Asia
    "IN": (6.7, 35.5, 68.1, 97.4),
    "CN": (18.2, 53.6, 73.5, 134.8),
    "JP": (24.0, 45.6, 122.9, 145.8),
    "KR": (33.1, 38.6, 125.9, 129.6),
    "BD": (20.6, 26.6, 88.0, 92.7),
    "PK": (23.7, 37.1, 60.9, 77.8),
    "LK": (5.9, 9.9, 79.7, 81.9),
    # Europe
    "GB": (49.9, 58.7, -8.2, 1.8),
    "DE": (47.3, 55.1, 5.9, 15.0),
    "FR": (41.3, 51.1, -5.1, 9.6),
    "ES": (36.0, 43.8, -9.3, 3.3),
    "IT": (36.6, 47.1, 6.6, 18.5),
    "NL": (50.7, 53.6, 3.4, 7.2),
    "PL": (49.0, 54.9, 14.1, 24.2),
    # Americas
    "US": (24.5, 49.4, -124.8, -66.9),
    "BR": (-33.8, 5.3, -74.0, -34.8),
    "MX": (14.5, 32.7, -118.4, -86.7),
    "CA": (41.7, 70.0, -141.0, -52.6),
    "AR": (-55.1, -21.8, -73.6, -53.6),
    "CO": (-4.2, 12.5, -79.0, -66.9),
    # Africa & Middle East
    "NG": (4.3, 13.9, 2.7, 14.7),
    "ZA": (-34.8, -22.1, 16.5, 32.9),
    "EG": (22.0, 31.7, 25.0, 35.0),
    "KE": (-4.7, 5.0, 33.9, 41.9),
    "AE": (22.6, 26.1, 51.6, 56.4),
    "SA": (16.4, 32.2, 34.6, 55.7),
    # Oceania
    "AU": (-43.7, -10.0, 113.0, 153.7),
    "NZ": (-46.7, -34.4, 166.4, 178.6),
}


def known(code: str) -> bool:
    return code.strip().upper() in COUNTRY_BBOX


def bbox_for(code: str) -> tuple[float, float, float, float] | None:
    return COUNTRY_BBOX.get(code.strip().upper())


def _bbox_min_span_km(bbox: tuple[float, float, float, float]) -> float:
    """Smaller of the box's lat/lon extents in km (the dimension that limits how
    big a cell can be while still landing a center inside the country)."""
    lat_min, lat_max, lon_min, lon_max = bbox
    lat_km = (lat_max - lat_min) * 111.0
    mid_lat = (lat_min + lat_max) / 2.0
    import math

    lon_km = (lon_max - lon_min) * 111.0 * max(0.1, math.cos(math.radians(mid_lat)))
    return max(1.0, min(lat_km, lon_km))


def recommended_resolution(code: str, *, base_res: int = 2, max_res: int = 6) -> int:
    """Smallest H3 resolution (largest cells) whose cell diameter still fits
    inside the country's narrower dimension, so ≥1 cell center lands inside.
    Never coarser than ``base_res``."""
    bbox = bbox_for(code)
    if bbox is None:
        return base_res
    span_km = _bbox_min_span_km(bbox)
    for res in range(base_res, max_res + 1):
        diameter_km = 2.0 * h3.average_hexagon_edge_length(res, unit="km")
        if diameter_km <= span_km:
            return res
    return max_res


def recommended_radius_km(res: int, *, base_radius_km: float = 100.0) -> float:
    """Per-cell search radius = the cell's own size, so the sweep covers the cell
    without over-reaching into neighbours.

    A search circle must reach the hexagon's corners (circumradius = ``edge``) to
    cover the whole cell, and that is also the *smallest* radius that leaves no
    coverage gaps — any larger just re-scans neighbouring cells and makes them
    rediscover (and re-pay Google/web for) the same parcels, which
    entity-resolution then dedups away. So radius = ``edge``, capped at
    ``base_radius_km``.

    The removed ``max(15.0, edge)`` floor was the real waste: at res ≥ 5 (edge
    3.7–9.9 km) it forced a 15 km circle that swallowed 2–4 whole neighbours,
    the dominant source of duplicate parcels and burnt spend on fine sweeps."""
    edge_km = h3.average_hexagon_edge_length(res, unit="km")
    return float(min(base_radius_km, edge_km))


def _bbox_cells(bbox: tuple[float, float, float, float], res: int, *, cap: int = 4000) -> list[str]:
    """Unique H3 cells (at ``res``) whose centers tile the bbox — grid-sampled at
    ~0.7× the cell edge so no cell is missed. Bounded by ``cap`` (safety)."""
    lat_min, lat_max, lon_min, lon_max = bbox
    edge_deg = max(0.01, (h3.average_hexagon_edge_length(res, unit="km") / 111.0) * 0.7)
    cells: set[str] = set()
    lat = lat_min
    while lat <= lat_max:
        lon = lon_min
        while lon <= lon_max:
            cells.add(h3.latlng_to_cell(lat, lon, res))
            if len(cells) >= cap:
                return list(cells)
            lon += edge_deg
        lat += edge_deg
    return list(cells)


def cells_for_countries(
    codes: list[str],
    *,
    country_of: Callable[[float, float], str | None],
    base_res: int = 2,
    base_radius_km: float = 100.0,
) -> tuple[dict[str, list[str]], dict[str, float]]:
    """Build bounded, country-confirmed H3 cells for a focus set.

    For each known country: pick a resolution + radius scaled to its size,
    grid-sample its bbox, reverse-geocode each cell center (``country_of``) and
    keep only cells that resolve to *that* country, then group by continent.
    Returns ``(cells_by_continent, cell_radius_km)`` ready to inject into
    :class:`RegionSampler`. Unknown codes are skipped (caller falls back to the
    global walk for those)."""
    cells_by_continent: dict[str, list[str]] = {}
    cell_radius_km: dict[str, float] = {}
    seen: set[str] = set()
    for raw in codes:
        code = raw.strip().upper()
        bbox = bbox_for(code)
        if bbox is None:
            logger.warning("No bbox for country %s — skipping bounded generation.", code)
            continue
        res = recommended_resolution(code, base_res=base_res)
        radius = recommended_radius_km(res, base_radius_km=base_radius_km)
        kept = 0
        for cell in _bbox_cells(bbox, res):
            if cell in seen:
                continue
            lat, lon = h3.cell_to_latlng(cell)
            try:
                resolved = country_of(lat, lon)
            except Exception as exc:  # noqa: BLE001 — a geocode hiccup drops one cell, not the run
                logger.debug("country_of failed for %s: %s", cell, exc)
                continue
            if not resolved or resolved.upper() != code:
                continue
            continent = classify_continent(lat, lon)
            if continent is None:
                continue
            seen.add(cell)
            cells_by_continent.setdefault(continent, []).append(cell)
            cell_radius_km[cell] = radius
            kept += 1
        logger.info(
            "Country focus %s → res=%d radius=%.0fkm cells=%d", code, res, radius, kept
        )
    for cells in cells_by_continent.values():
        cells.sort()
    return cells_by_continent, cell_radius_km


def continent_order_for(cells_by_continent: dict[str, list[str]]) -> tuple[str, ...]:
    """Continents that actually have cells, in the canonical visit order."""
    return tuple(c for c in DEFAULT_CONTINENT_ORDER if cells_by_continent.get(c))


def continents_for_codes(codes: list[str]) -> tuple[str, ...]:
    """Best-effort continents a focus set spans (from bbox corners + center),
    in canonical order. Used to set the walk order on the global-walk fallback
    path for unknown codes."""
    found: set[str] = set()
    for raw in codes:
        bbox = bbox_for(raw.strip().upper())
        if bbox is None:
            continue
        lat_min, lat_max, lon_min, lon_max = bbox
        samples = [
            ((lat_min + lat_max) / 2, (lon_min + lon_max) / 2),
            (lat_min, lon_min), (lat_min, lon_max),
            (lat_max, lon_min), (lat_max, lon_max),
        ]
        for lat, lon in samples:
            c = classify_continent(lat, lon)
            if c is not None:
                found.add(c)
    return tuple(c for c in DEFAULT_CONTINENT_ORDER if c in found)


__all__ = [
    "COUNTRY_BBOX",
    "bbox_for",
    "cells_for_countries",
    "continent_order_for",
    "continents_for_codes",
    "known",
    "recommended_radius_km",
    "recommended_resolution",
]
