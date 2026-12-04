"""Universal OpenStreetMap / Overpass cadastre adapter — the general baseline.

Unlike the authoritative national adapters (INSPIRE-WFS / OGC-API / national-REST),
this one needs **no per-country configuration**: a single global endpoint + one
query language resolves the land polygon at *any* coordinate in *any* country
from OpenStreetMap. It returns the same normalized :class:`CadastreParcel`
(boundary + area + land-use + an OSM element reference) as every other adapter,
so downstream reasoning is identical regardless of country — the "same for all,
self-sustaining" layer. Authoritative national cadastres, where configured or
discovered, remain a higher-fidelity upgrade over this baseline.

Provenance is explicit: ``source_authority`` records that the parcel came from
OpenStreetMap, so the investment thesis never mistakes an OSM land-use polygon
for an official cadastral parcel.
"""
from __future__ import annotations

import json
from typing import Any

import httpx

from src.agentic_layer.services.cadastre._geo import (
    centroid,
    polygon_area_sqm,
    smallest_containing_or_nearest,
)
from src.agentic_layer.services.cadastre.base import CadastreAdapter, CadastreParcel
from src.config.logger import get_logger
from src.runtime.net import tls_verify

logger = get_logger("Cadastre.Overpass")

#: Polygons larger than this (m²) are treated as land-use *districts*, not
#: parcels, and skipped — so the universal layer never snaps a candidate to the
#: centroid of a whole residential block. Overridable via ``params.max_parcel_sqm``
#: (an authoritative national cadastre, once configured, supplies fine parcels
#: where OSM only has coarse blocks). ~20 ha keeps large rural plots, drops districts.
_DEFAULT_MAX_PARCEL_SQM = 200_000.0

#: Public Overpass interpreter used when no endpoint is injected. Overridable via
#: config/env so the universal layer is never hardcoded to one mirror.
_DEFAULT_OVERPASS_ENDPOINT = "https://overpass-api.de/api/interpreter"

#: OSM tag filters that identify a "parcel-ish" land polygon. General across all
#: countries (OSM tagging is global); order is preferential (most specific first).
_DEFAULT_TAG_FILTERS = (
    '["boundary"="cadastral"]',
    '["place"="plot"]',
    '["landuse"]',
)


class OverpassCadastreAdapter(CadastreAdapter):
    """Resolve the enclosing OSM land polygon at a point — every country, no config."""

    protocol = "overpass_osm"

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("endpoint", _DEFAULT_OVERPASS_ENDPOINT)
        kwargs.setdefault(
            "capabilities",
            {"geometry": True, "area": True, "land_use": True, "ownership": False},
        )
        kwargs.setdefault("authority", "OpenStreetMap (Overpass)")
        super().__init__(**kwargs)
        # Resilience: a pool of mirror endpoints tried in order (config-injected).
        fallbacks = self.params.get("fallback_endpoints") or []
        self._endpoints = [e for e in [self.endpoint, *fallbacks] if e]
        self._radius_m = int(self.params.get("radius_m", 250))
        self._max_parcel_sqm = float(self.params.get("max_parcel_sqm", _DEFAULT_MAX_PARCEL_SQM))
        self._user_agent = str(
            self.params.get("user_agent", "Platform-Spatial-Intelligence-OS/1.0")
        )

    # ── contract ──────────────────────────────────────────────────────────────
    def resolve_parcel(self, latitude: float, longitude: float) -> CadastreParcel | None:
        data = self._fetch_overpass(self._build_query(latitude, longitude))
        if not isinstance(data, dict):
            return None
        features = [self._element_to_feature(e) for e in data.get("elements") or []]
        # Keep only parcel-sized polygons — never a whole land-use district.
        features = [
            f
            for f in features
            if f and (polygon_area_sqm(f["geometry"]) or 0.0) <= self._max_parcel_sqm
        ]
        if not features:
            return None
        feat = smallest_containing_or_nearest(longitude, latitude, features)
        if feat is None:
            return None
        return self._feature_to_parcel(feat, latitude, longitude)

    # ── query + parsing (dependency-free) ─────────────────────────────────────
    def _build_query(self, lat: float, lon: float) -> str:
        filters = self.params.get("tag_filters") or _DEFAULT_TAG_FILTERS
        clauses = "".join(
            f"  way(around:{self._radius_m},{lat},{lon}){f};\n" for f in filters
        )
        return f"[out:json][timeout:25];\n(\n{clauses});\nout geom tags;"

    @staticmethod
    def _element_to_feature(element: Any) -> dict[str, Any] | None:
        """Turn an Overpass ``way`` (with inline ``geometry``) into a GeoJSON Feature."""
        if not isinstance(element, dict) or element.get("type") != "way":
            return None
        geom = element.get("geometry")
        if not isinstance(geom, list) or len(geom) < 3:
            return None
        ring: list[list[float]] = []
        for pt in geom:
            if isinstance(pt, dict) and "lat" in pt and "lon" in pt:
                ring.append([float(pt["lon"]), float(pt["lat"])])
        if len(ring) < 3:
            return None
        if ring[0] != ring[-1]:
            ring.append(ring[0])  # close the polygon ring
        return {
            "type": "Feature",
            "id": element.get("id"),
            "properties": element.get("tags") or {},
            "geometry": {"type": "Polygon", "coordinates": [ring]},
        }

    def _feature_to_parcel(
        self, feature: dict[str, Any], q_lat: float, q_lon: float
    ) -> CadastreParcel:
        geom = feature["geometry"]
        tags: dict[str, Any] = feature.get("properties") or {}
        cen = centroid(geom)
        area = polygon_area_sqm(geom)
        land_use = tags.get("landuse") or tags.get("place") or tags.get("boundary")
        return CadastreParcel(
            cadastral_reference=self._cadastral_ref(tags, feature.get("id")),
            boundary_geojson=json.dumps(geom, separators=(",", ":")),
            latitude=round(cen[1], 7) if cen else q_lat,
            longitude=round(cen[0], 7) if cen else q_lon,
            area_sqm=round(area, 1) if area is not None else None,
            land_use=str(land_use) if land_use else None,
            source_authority=self.authority,
            attributes={"osm_type": "way", "osm_id": feature.get("id")},
        )

    @staticmethod
    def _cadastral_ref(tags: dict[str, Any], osm_id: Any) -> str | None:
        """A stable, verifiable reference: a country's cadastral ``ref:*`` tag when
        OSM carries one (e.g. imported cadastre), else the OSM element URI. Both are
        real, resolvable identifiers — never fabricated, never country-specific code."""
        for key, value in tags.items():
            low = str(key).lower()
            if value and "ref" in low and ("cadas" in low or "parcel" in low):
                return str(value)
        if tags.get("ref"):
            return str(tags["ref"])
        return f"osm:way/{osm_id}" if osm_id is not None else None

    # ── circuit-broken POST across the mirror pool ────────────────────────────
    def _fetch_overpass(self, query: str) -> Any | None:
        if self._circuit_open():
            return None
        last_exc: Exception | None = None
        for endpoint in self._endpoints:
            try:
                with httpx.Client(
                    timeout=self.timeout_seconds,
                    verify=tls_verify(),
                    headers={"User-Agent": self._user_agent},
                ) as client:
                    resp = client.post(endpoint, data={"data": query})
                resp.raise_for_status()
                payload = resp.json()
                self._record(ok=True)
                return payload
            except Exception as exc:  # noqa: BLE001 — try the next mirror, then degrade
                last_exc = exc
                continue
        self._record(ok=False, exc=last_exc)
        return None


def build_universal_osm_adapter() -> OverpassCadastreAdapter:
    """The zero-config universal adapter, using the platform's Overpass endpoints.

    Reuses the same primary + fallback mirror pool the rest of the app already
    trusts (``config.OSMnx``), so the universal cadastre layer inherits the
    project's Overpass configuration without a second source of truth."""
    endpoint = _DEFAULT_OVERPASS_ENDPOINT
    fallbacks: list[str] = []
    user_agent = "Platform-Spatial-Intelligence-OS/1.0"
    try:  # config is optional at import time; degrade to the public default
        from src.config.settings import config

        endpoint = config.OSMnx.DIRECT_ENDPOINT or endpoint
        fallbacks = [e for e in config.OSMnx.DIRECT_ENDPOINT_CANDIDATES() if e != endpoint]
        user_agent = config.OSMnx.HTTP_USER_AGENT or user_agent
    except Exception as exc:  # noqa: BLE001
        logger.debug("Overpass config unavailable, using public default: %s", exc)
    return OverpassCadastreAdapter(
        endpoint=endpoint,
        params={"fallback_endpoints": fallbacks, "user_agent": user_agent},
    )


__all__ = ["OverpassCadastreAdapter", "build_universal_osm_adapter"]
