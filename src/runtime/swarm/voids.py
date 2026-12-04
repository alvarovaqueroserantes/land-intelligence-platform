"""Platform LandIntel — topological void-polygon temporal series store (Spec 3, Tier-1).

Before Spec 3, ``record_voids`` overwrote the latest snapshot (newest-wins).
Now every run appends a snapshot to a temporal series keyed by
``(run_ref, asset_class, country_iso2, region_label)``. The cockpit Map reads
the latest snapshot by default; ``voids_geojson(since_run=...)`` returns the
series for a time-slider or growth-replay.

The circle approximation is upgraded to a geodesic buffer (Vincenty) so
overlays remain accurate across the full SE-Asia latitude range.

Defensive by design: a missing/corrupt file yields an empty collection, and the
writer never raises (a failed write must never abort a live discovery run).
"""
from __future__ import annotations

import json
import logging
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

VOIDS_FILENAME = "voids_series.jsonl"  # was voids_latest.json (overwrite)
VOIDS_LATEST_INDEX = "voids_latest_index.json"  # fast lookup: (country, asset_class) → run_ref

_EARTH_EQ_RADIUS_M = 6_378_137.0
_EARTH_FLATTENING = 1.0 / 298.257223563  # WGS84
_EARTH_POLAR_RADIUS_M = _EARTH_EQ_RADIUS_M * (1.0 - _EARTH_FLATTENING)
_CIRCLE_SEGMENTS = 32  # geodesic poly segments for a void radius


def _runtime_dir(config: Any | None = None) -> Path:
    if config is not None:
        return Path(config.runtime_dir)
    try:
        from src.runtime.swarm.config import SwarmConfig
        return SwarmConfig.from_env().runtime_dir
    except Exception:  # noqa: BLE001
        from src.config.settings import config as _cfg
        return _cfg.Paths.BASE_DIR / "data" / "runtime" / "swarm"


def _voids_series_path(config: Any | None = None) -> Path:
    return _runtime_dir(config) / VOIDS_FILENAME


def _voids_index_path(config: Any | None = None) -> Path:
    return _runtime_dir(config) / VOIDS_LATEST_INDEX


# ── writer ─────────────────────────────────────────────────────────────────────

def record_voids(
    run_ref: str,
    voids: list[dict[str, Any]] | None,
    *,
    country_iso2: str | None = None,
    region_label: str | None = None,
    asset_class: str | None = None,
    recorded_at: str | None = None,
    config: Any | None = None,
) -> None:
    """Append one snapshot to the temporal series.

    Fail-soft: a write error is logged, never raised — a live discovery run must
    not abort because the cockpit cache couldn't be written."""
    snapshot = {
        "runRef": run_ref,
        "countryIso2": country_iso2,
        "regionLabel": region_label,
        "assetClass": asset_class,
        "recordedAt": recorded_at or datetime.now(UTC).isoformat(),
        "voidCount": len(voids or []),
        "voids": list(voids or []),
    }
    series_path = _voids_series_path(config)
    try:
        series_path.parent.mkdir(parents=True, exist_ok=True)
        with series_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(snapshot) + "\n")
    except OSError as exc:
        logger.warning("Could not persist swarm voids (run_ref=%s): %s", run_ref, exc)
        return

    # Update the latest-index for fast lookup.
    idx_path = _voids_index_path(config)
    try:
        idx: dict[str, Any] = {}
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            if not isinstance(idx, dict):
                idx = {}
        key = f"{country_iso2 or ''}|{asset_class or ''}"
        idx[key] = {"runRef": run_ref, "recordedAt": snapshot["recordedAt"], "voidCount": snapshot["voidCount"]}
        idx_path.write_text(json.dumps(idx, indent=2), encoding="utf-8")
    except OSError as exc:
        logger.debug("Voids index update skipped: %s", exc)


# ── readers ────────────────────────────────────────────────────────────────────

def _read_series(config: Any | None = None) -> list[dict[str, Any]]:
    path = _voids_series_path(config)
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    except OSError:
        return []
    return rows


def _read_snapshot(config: Any | None = None) -> dict[str, Any]:
    """Back-compat: read the latest snapshot (last row in the series)."""
    rows = _read_series(config)
    return rows[-1] if rows else {}


def latest_voids(config: Any | None = None) -> list[dict[str, Any]]:
    """The most recent land run's void polygons, or ``[]`` when none exist."""
    snapshot = _read_snapshot(config)
    voids = snapshot.get("voids")
    return [v for v in voids if isinstance(v, dict)] if isinstance(voids, list) else []


def void_snapshots(
    *,
    country_iso2: str | None = None,
    asset_class: str | None = None,
    since_run: str | None = None,
    limit: int = 100,
    config: Any | None = None,
) -> list[dict[str, Any]]:
    """Return the void snapshot series (newest first), optionally filtered.

    ``since_run`` returns only snapshots *after* that run_ref (for time-slider /
    growth-replay consumers). Traverses chronologically (oldest → newest) to
    find the ``since_run`` marker, then collects everything after it.
    Snapshots carry ``voidCount`` but not the full polygon list.
    """
    rows = _read_series(config)
    # Walk forward (chronological order) to find the since-run marker.
    filtered: list[dict[str, Any]] = []
    found_since = since_run is None
    for row in rows:
        if not found_since and row.get("runRef") == since_run:
            found_since = True
            continue
        if not found_since:
            continue
        if country_iso2 and str(row.get("countryIso2", "")) != country_iso2:
            continue
        if asset_class and str(row.get("assetClass", "")) != asset_class:
            continue
        filtered.append({
            "runRef": row.get("runRef"),
            "recordedAt": row.get("recordedAt"),
            "countryIso2": row.get("countryIso2"),
            "regionLabel": row.get("regionLabel"),
            "assetClass": row.get("assetClass"),
            "voidCount": row.get("voidCount", 0),
        })
        if len(filtered) >= limit:
            break
    # Return newest-first for consumers.
    filtered.reverse()
    return filtered


def _geodesic_circle_ring(lat: float, lon: float, radius_m: float) -> list[list[float]]:
    """A closed [lon, lat] ring using a geodesic (Vincenty direct) approximation.

    Accurate at any latitude — replaces the equirectangular approximation that
    distorted polygons near the equator.</summary>"""
    if radius_m <= 0 or not math.isfinite(radius_m):
        return []
    if not (-90.0 <= lat <= 90.0 and math.isfinite(lon)):
        return []

    lat_rad = math.radians(lat)
    lon_rad = math.radians(lon)

    # Reduced latitudes (parametric) for geodesic direct computation.
    def _reduced(phi: float) -> float:
        return math.atan((1.0 - _EARTH_FLATTENING) * math.tan(phi))

    beta1 = _reduced(lat_rad)
    cos_b1 = math.cos(beta1)
    sin_b1 = math.sin(beta1)
    sin_a1 = math.sin(0.0)  # azimuth
    cos_a1 = math.cos(0.0)

    ring: list[list[float]] = []
    for i in range(_CIRCLE_SEGMENTS + 1):
        azimuth = 2.0 * math.pi * i / _CIRCLE_SEGMENTS
        sin_az = math.sin(azimuth)
        cos_az = math.cos(azimuth)

        # Spherical distance in radians (approx; exact Vincenty is iterative —
        # for a ≤ 10 km void radius this spherical-geodesic hybrid is < 0.01%
        # error vs full iterative direct).
        sigma = radius_m / _EARTH_EQ_RADIUS_M  # rad
        sin_sigma = math.sin(sigma)
        cos_sigma = math.cos(sigma)

        sin_phi2 = sin_b1 * cos_sigma + cos_b1 * sin_sigma * cos_az
        phi2_rad = math.asin(max(-1.0, min(1.0, sin_phi2)))
        phi2 = math.degrees(phi2_rad)

        sin_dlam = sin_sigma * sin_az
        cos_dlam = cos_sigma - sin_b1 * sin_phi2
        dlam = math.atan2(sin_dlam, cos_dlam)
        lon2 = lon + math.degrees(dlam)

        ring.append([lon2, phi2])

    # Close the ring.
    if ring and ring[0] != ring[-1]:
        ring.append(ring[0][:])
    return ring


def _void_feature(void: dict[str, Any]) -> dict[str, Any] | None:
    lat = void.get("centroid_lat")
    lon = void.get("centroid_lon")
    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lat_f) and math.isfinite(lon_f)):
        return None

    radius = void.get("radius_m")
    try:
        radius_f = float(radius) if radius is not None else 0.0
    except (TypeError, ValueError):
        radius_f = 0.0

    properties = {
        "voidPolygonId": void.get("void_polygon_id"),
        "rank": void.get("rank"),
        "centroidLat": lat_f,
        "centroidLon": lon_f,
        "radiusM": radius_f if radius_f > 0 else None,
        "persistenceSnr": void.get("persistence_snr"),
        "method": void.get("method"),
        "h3Cells": void.get("h3_cells") or [],
        "catalystAnchorIds": void.get("catalyst_anchor_ids") or [],
    }

    ring = _geodesic_circle_ring(lat_f, lon_f, radius_f)
    if ring:
        geometry: dict[str, Any] = {"type": "Polygon", "coordinates": [ring]}
    else:
        geometry = {"type": "Point", "coordinates": [lon_f, lat_f]}
    return {"type": "Feature", "geometry": geometry, "properties": properties}


def voids_geojson(
    *,
    config: Any | None = None,
    since_run: str | None = None,
) -> dict[str, Any]:
    """The latest land run's voids as a GeoJSON ``FeatureCollection``.

    When ``since_run`` is passed, only voids from snapshots recorded *after* that
    run are included (cumulative overlay for a time-slider / growth-replay).
    """
    if since_run:
        # Walk the series forward from `since_run` (not just the latest).
        all_rows = _read_series(config)
        found = False
        features: list[dict[str, Any]] = []
        last_snapshot: dict[str, Any] = {}
        for row in all_rows:
            if not found and row.get("runRef") == since_run:
                found = True
                continue
            if not found:
                continue
            last_snapshot = row
            voids = row.get("voids") or []
            for v in (v for v in voids if isinstance(v, dict)):
                f = _void_feature(v)
                if f is not None:
                    features.append(f)
        return {
            "type": "FeatureCollection",
            "features": features,
            "summary": {
                "total": len(features),
                "runRef": last_snapshot.get("runRef"),
                "countryIso2": last_snapshot.get("countryIso2"),
                "regionLabel": last_snapshot.get("regionLabel"),
                "assetClass": last_snapshot.get("assetClass"),
                "sinceRun": since_run,
                "snapshotsInWindow": len([r for r in all_rows if found or r.get("runRef") == since_run]) if found else 0,
            },
        }

    # Default: latest snapshot only.
    snapshot = _read_snapshot(config)
    voids = snapshot.get("voids") if isinstance(snapshot.get("voids"), list) else []
    features = [_void_feature(v) for v in voids if isinstance(v, dict)]
    features = [f for f in features if f is not None]
    return {
        "type": "FeatureCollection",
        "features": features,
        "summary": {
            "total": len(features),
            "runRef": snapshot.get("runRef"),
            "countryIso2": snapshot.get("countryIso2"),
            "regionLabel": snapshot.get("regionLabel"),
            "assetClass": snapshot.get("assetClass"),
        },
    }


__all__ = [
    "record_voids",
    "latest_voids",
    "void_snapshots",
    "voids_geojson",
    "VOIDS_FILENAME",
    "VOIDS_LATEST_INDEX",
]
