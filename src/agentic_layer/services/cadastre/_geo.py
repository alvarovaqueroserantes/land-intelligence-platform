"""Minimal, dependency-free geometry helpers for parcel selection.

Just enough to pick the parcel at a point and derive an authoritative centroid
from a GeoJSON geometry — no shapely/geos dependency (keeps the adapters light
and import-safe everywhere the discovery pipeline runs)."""
from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

_EARTH_RADIUS_M = 6371000.0


def iter_coords(geometry: dict[str, Any] | None) -> Iterator[tuple[float, float]]:
    """Yield every (lon, lat) vertex in a GeoJSON geometry (any type/nesting)."""
    if not isinstance(geometry, dict):
        return
    coords = geometry.get("coordinates")

    def _walk(node: Any) -> Iterator[tuple[float, float]]:
        if (
            isinstance(node, (list, tuple))
            and len(node) >= 2
            and all(isinstance(x, (int, float)) for x in node[:2])
        ):
            yield float(node[0]), float(node[1])
            return
        if isinstance(node, (list, tuple)):
            for child in node:
                yield from _walk(child)

    yield from _walk(coords)


def bbox(geometry: dict[str, Any] | None) -> tuple[float, float, float, float] | None:
    """(min_lon, min_lat, max_lon, max_lat) of a geometry, or None if empty."""
    xs: list[float] = []
    ys: list[float] = []
    for lon, lat in iter_coords(geometry):
        xs.append(lon)
        ys.append(lat)
    if not xs:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def centroid(geometry: dict[str, Any] | None) -> tuple[float, float] | None:
    """Vertex-average centroid (lon, lat). Good enough for parcel selection and a
    representative point; the true polygon is preserved as boundary_geojson."""
    xs: list[float] = []
    ys: list[float] = []
    for lon, lat in iter_coords(geometry):
        xs.append(lon)
        ys.append(lat)
    if not xs:
        return None
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def point_in_bbox(lon: float, lat: float, box: tuple[float, float, float, float]) -> bool:
    min_lon, min_lat, max_lon, max_lat = box
    return min_lon <= lon <= max_lon and min_lat <= lat <= max_lat


def bbox_around(lon: float, lat: float, half_deg: float = 0.0015) -> tuple[float, float, float, float]:
    """A small bbox around a point (~150 m at mid-latitudes) for a spatial query."""
    return (lon - half_deg, lat - half_deg, lon + half_deg, lat + half_deg)


def _exterior_ring(geometry: dict[str, Any] | None) -> list[Any] | None:
    """The exterior ring of a Polygon/MultiPolygon geometry, or None."""
    if not isinstance(geometry, dict):
        return None
    coords = geometry.get("coordinates")
    gtype = geometry.get("type")
    if gtype == "Polygon" and coords:
        return coords[0]
    if gtype == "MultiPolygon" and coords and coords[0]:
        return coords[0][0]
    return None


def polygon_area_sqm(geometry: dict[str, Any] | None) -> float | None:
    """Approximate area (m²) of a polygon's exterior ring.

    Uses an equirectangular projection around the ring's mean latitude, then the
    shoelace formula — dependency-free and accurate to a fraction of a percent at
    parcel scale (a few hundred metres), which is all parcel reasoning needs."""
    ring = _exterior_ring(geometry)
    if not ring or len(ring) < 3:
        return None
    try:
        pts = [(float(p[0]), float(p[1])) for p in ring if len(p) >= 2]
    except (TypeError, ValueError):
        return None
    if len(pts) < 3:
        return None
    lat0 = sum(p[1] for p in pts) / len(pts)
    cos_lat0 = math.cos(math.radians(lat0))

    def _xy(lon: float, lat: float) -> tuple[float, float]:
        return (
            math.radians(lon) * cos_lat0 * _EARTH_RADIUS_M,
            math.radians(lat) * _EARTH_RADIUS_M,
        )

    proj = [_xy(lon, lat) for lon, lat in pts]
    if proj[0] != proj[-1]:
        proj.append(proj[0])  # close the ring for the shoelace sum
    area2 = 0.0
    for (x1, y1), (x2, y2) in zip(proj[:-1], proj[1:], strict=False):
        area2 += x1 * y2 - x2 * y1
    return abs(area2) / 2.0


def smallest_containing_or_nearest(
    lon: float, lat: float, features: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Pick the *smallest* feature whose bbox contains the point (the tightest
    parcel around it), else fall back to the nearest by centroid. Prefers a
    specific plot over the large land-use block it may sit inside."""
    containing: list[dict[str, Any]] = []
    for feat in features:
        geom = feat.get("geometry") if isinstance(feat, dict) else None
        box = bbox(geom)
        if box is not None and point_in_bbox(lon, lat, box):
            containing.append(feat)
    if containing:
        return min(
            containing,
            key=lambda f: polygon_area_sqm(f.get("geometry")) or float("inf"),
        )
    return nearest_feature(lon, lat, features)


def nearest_feature(
    lon: float, lat: float, features: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Pick the feature containing the point (bbox test) else the nearest by
    centroid (squared-degree distance — fine for local selection)."""
    best: dict[str, Any] | None = None
    best_d = float("inf")
    for feat in features:
        geom = feat.get("geometry") if isinstance(feat, dict) else None
        box = bbox(geom)
        if box is None:
            continue
        if point_in_bbox(lon, lat, box):
            return feat
        c = centroid(geom)
        if c is None:
            continue
        d = (c[0] - lon) ** 2 + (c[1] - lat) ** 2
        if d < best_d:
            best_d, best = d, feat
    return best


__all__ = [
    "bbox",
    "bbox_around",
    "centroid",
    "iter_coords",
    "nearest_feature",
    "point_in_bbox",
    "polygon_area_sqm",
    "smallest_containing_or_nearest",
]
