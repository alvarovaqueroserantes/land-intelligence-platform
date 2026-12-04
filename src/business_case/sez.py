"""SEZ boundary helpers for business-case screening and map rendering."""
from __future__ import annotations

import json
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from typing import TYPE_CHECKING, Any

from shapely.geometry import Point, Polygon, shape
from shapely.ops import nearest_points
from shapely.ops import unary_union

from src.config.logger import get_logger
from src.config.settings import config

if TYPE_CHECKING:
    import folium

logger = get_logger("SEZBoundary")

ADMIN_COLORS = {
    "Example Town": "#b6a8d6",
    "Example Site": "#9ec5e5",
    "Region A Example Town": "#e6a5b5",
    "Example Town": "#eec9a8",
    "Example Town": "#dfd4c2",
}


def cache_path() -> Path:
    return config.Paths.CLIENT_INFRA / "js_sez_admin_boundaries.geojson"


def fallback_feature_collection() -> dict[str, Any]:
    polygon = Polygon(
        [
            (103.34, 1.98),
            (104.48, 1.98),
            (104.48, 1.08),
            (103.34, 1.08),
            (103.34, 1.98),
        ]
    )
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": polygon.__geo_interface__,
                "properties": {
                    "name": "JS-SEZ administrative screening envelope",
                    "source": "Local fallback approximation",
                    "boundary_mode": "fallback_envelope",
                },
            }
        ],
    }


def load_sez_feature_collection() -> dict[str, Any]:
    path = cache_path()
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as file_obj:
                payload = json.load(file_obj)
            if payload.get("features"):
                return payload
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Failed to read cached SEZ boundary at %s. Falling back. Error: %s", path, exc)
    return fallback_feature_collection()


def get_sez_geometry():
    feature_collection = load_sez_feature_collection()
    geometries = []
    for feature in feature_collection.get("features", []):
        geometry = feature.get("geometry")
        if not geometry:
            continue
        try:
            geometries.append(shape(geometry))
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Skipping malformed SEZ geometry. Error: %s", exc)
    if not geometries:
        geometries.append(shape(fallback_feature_collection()["features"][0]["geometry"]))
    return unary_union(geometries)


def _haversine_km(lat_a: float, lon_a: float, lat_b: float, lon_b: float) -> float:
    radius_km = 6371.0088
    d_lat = radians(lat_b - lat_a)
    d_lon = radians(lon_b - lon_a)
    a = sin(d_lat / 2.0) ** 2 + cos(radians(lat_a)) * cos(radians(lat_b)) * sin(d_lon / 2.0) ** 2
    return 2.0 * radius_km * asin(sqrt(a))


def classify_point(lat: float, lon: float) -> dict[str, Any]:
    feature_collection = load_sez_feature_collection()
    point = Point(float(lon), float(lat))
    matched_names: list[str] = []
    boundary_mode = "fallback_envelope"
    source = "Local fallback approximation"

    for feature in feature_collection.get("features", []):
        geometry = feature.get("geometry")
        if not geometry:
            continue
        polygon = shape(geometry)
        properties = feature.get("properties", {})
        boundary_mode = str(properties.get("boundary_mode", "admin_screening"))
        source = str(properties.get("source", source))
        if polygon.contains(point) or polygon.touches(point):
            matched_names.append(str(properties.get("name", "SEZ zone")))

    return {
        "is_inside_sez": bool(matched_names),
        "sez_zone_names": matched_names,
        "sez_boundary_mode": boundary_mode,
        "sez_boundary_source": source,
    }


def assess_point(lat: float, lon: float) -> dict[str, Any]:
    """Return SEZ screening plus distance-to-boundary context for business optimization."""

    point = Point(float(lon), float(lat))
    geometry = get_sez_geometry()
    classification = classify_point(lat, lon)

    if geometry.contains(point) or geometry.touches(point):
        nearest_lat = float(lat)
        nearest_lon = float(lon)
        distance_km = 0.0
    else:
        nearest_geom, _ = nearest_points(geometry, point)
        nearest_lon = float(nearest_geom.x)
        nearest_lat = float(nearest_geom.y)
        distance_km = _haversine_km(float(lat), float(lon), nearest_lat, nearest_lon)

    return {
        **classification,
        "distance_to_sez_km": float(distance_km),
        "nearest_in_zone_lat": float(nearest_lat),
        "nearest_in_zone_lon": float(nearest_lon),
    }


def _require_folium():
    try:
        import folium
    except ModuleNotFoundError as exc:  # pragma: no cover - legacy optional path
        raise RuntimeError(
            "folium is required only for the legacy compatibility map surface."
        ) from exc
    return folium


def add_sez_layer(map_obj: Any) -> Any:
    folium = _require_folium()
    layer = folium.FeatureGroup(name="SEZ Screening Layer", show=True)
    feature_collection = load_sez_feature_collection()

    def style_fn(feature: dict[str, Any]) -> dict[str, Any]:
        properties = feature.get("properties", {})
        name = str(properties.get("name", "SEZ screening area"))
        color = ADMIN_COLORS.get(name, "#5e81ac")
        return {
            "color": "#22577a",
            "weight": 1.5,
            "fillColor": color,
            "fillOpacity": 0.16,
        }

    folium.GeoJson(
        feature_collection,
        style_function=style_fn,
        tooltip=folium.GeoJsonTooltip(fields=["name"], aliases=["SEZ Screening Zone"]),
        popup=folium.GeoJsonPopup(fields=["name", "source"], aliases=["Zone", "Source"]),
        name="SEZ screening area",
    ).add_to(layer)

    strategic_markers = [
        ("A", 1.462, 103.763, "Region A Example Town Waterfront"),
        ("B", 1.446, 103.588, "Example Town"),
        ("C", 1.356, 103.546, "PortD side"),
        ("D", 1.355, 103.547, "PortD"),
        ("E", 1.421, 104.120, "Example Town-Kongkong"),
        ("F", 1.641, 20.5, "Example Town-Example Town"),
        ("G", 1.740, 103.560, "Example Site-Sedenak"),
    ]
    for code, lat, lon, label in strategic_markers:
        folium.Marker(
            [lat, lon],
            tooltip=f"{code}: {label}",
            icon=folium.DivIcon(
                html=(
                    "<div style='width:24px;height:24px;border-radius:50%;"
                    "background:#ffffff;border:2px solid #22577a;text-align:center;"
                    "line-height:20px;font-weight:700;font-size:12px;color:#1f2937;'>"
                    f"{code}</div>"
                )
            ),
        ).add_to(layer)

    layer.add_to(map_obj)
    return map_obj
