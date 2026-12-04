"""OGC API - Features (GeoJSON) cadastre adapter — generic, no country logic.

Covers any modern JSON cadastre service that speaks OGC API - Features (or
WFS-GeoJSON). Fully config-driven: the pack supplies ``endpoint``, the collection
``layer``, and a ``field_map`` from normalized parcel fields to the GeoJSON
feature-property names for that service.
"""
from __future__ import annotations

import json
from typing import Any

from src.agentic_layer.services.cadastre._geo import bbox_around, centroid, nearest_feature
from src.agentic_layer.services.cadastre.base import CadastreAdapter, CadastreParcel


class OgcApiFeaturesAdapter(CadastreAdapter):
    """Resolve a parcel via an OGC API - Features `items` query (bbox at point)."""

    protocol = "ogc_api_features"

    def resolve_parcel(self, latitude: float, longitude: float) -> CadastreParcel | None:
        if not self.available():
            return None
        min_lon, min_lat, max_lon, max_lat = bbox_around(longitude, latitude)
        base = self.endpoint.rstrip("/")
        layer = self.layer or self.params.get("collection")
        url = f"{base}/collections/{layer}/items" if layer else base
        params: dict[str, Any] = {
            "bbox": f"{min_lon},{min_lat},{max_lon},{max_lat}",
            "f": "json",
            "limit": int(self.params.get("limit", 10)),
            **{k: v for k, v in self.params.items() if k not in {"collection", "limit"}},
        }
        data = self._fetch_json(url, params=params)
        features = (data or {}).get("features") if isinstance(data, dict) else None
        if not features:
            return None
        feat = nearest_feature(longitude, latitude, features)
        if not feat:
            return None
        return self._to_parcel(feat, fallback_lon=longitude, fallback_lat=latitude)

    def _to_parcel(
        self, feature: dict[str, Any], *, fallback_lon: float, fallback_lat: float
    ) -> CadastreParcel:
        props = feature.get("properties", {}) or {}
        geom = feature.get("geometry")
        cen = centroid(geom) or (fallback_lon, fallback_lat)
        caps = self.capabilities()

        def mapped(field: str) -> Any:
            key = self.field_map.get(field)
            return props.get(key) if key else None

        area = mapped("area_sqm")
        try:
            area = float(area) if area is not None else None
        except (TypeError, ValueError):
            area = None

        return CadastreParcel(
            cadastral_reference=_str(mapped("cadastral_reference")),
            boundary_geojson=json.dumps(geom) if geom else None,
            longitude=cen[0],
            latitude=cen[1],
            area_sqm=area,
            land_use=_str(mapped("land_use")),
            tenure=_str(mapped("tenure")),
            legal_status=_str(mapped("legal_status")),
            owner_name=_str(mapped("owner_name")) if caps.get("ownership") else None,
            encumbrances=_str(mapped("encumbrances")) if caps.get("ownership") else None,
            source_authority=self.authority,
            attributes={"provider_properties": props} if props else {},
        )


def _str(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s or None


__all__ = ["OgcApiFeaturesAdapter"]
