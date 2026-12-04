"""National REST cadastre adapter (templated point→parcel lookup) — generic.

Covers any parcel API that takes a coordinate and returns the parcel via a
templated querystring. Fully config-driven via the pack ``params``:
  - ``query_template``: querystring with ``{lon}``/``{lat}``/``{srid}`` placeholders
  - ``response_format``: ``delimited`` (a status line ``0`` followed by a
    pipe-delimited ``id|WKT`` record) or ``json``
  - ``srid``: EPSG code to request (default 4326 so geometry is lon/lat)
  - for JSON: ``field_map`` values are dotted paths into the response object.
"""
from __future__ import annotations

import re
from typing import Any

from src.agentic_layer.services.cadastre.base import CadastreAdapter, CadastreParcel

_WKT_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _wkt_to_geojson(wkt: str, coord_order: str) -> tuple[dict[str, Any] | None, tuple[float, float] | None]:
    """Parse a (MULTI)POLYGON WKT ring into a GeoJSON Polygon + centroid."""
    nums = [float(x) for x in _WKT_NUM.findall(wkt or "")]
    if len(nums) < 6:
        return None, None
    pts: list[list[float]] = []
    for i in range(0, len(nums) - 1, 2):
        a, b = nums[i], nums[i + 1]
        lon, lat = (b, a) if coord_order == "lat_lon" else (a, b)
        pts.append([lon, lat])
    if not pts:
        return None, None
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    return {"type": "Polygon", "coordinates": [pts]}, (cx, cy)


def _dotted(obj: Any, path: str | None) -> Any:
    if not path:
        return None
    cur = obj
    for part in str(path).split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        elif isinstance(cur, list) and part.isdigit():
            idx = int(part)
            cur = cur[idx] if 0 <= idx < len(cur) else None
        else:
            return None
    return cur


class NationalRestAdapter(CadastreAdapter):
    """Resolve a parcel via a templated national REST point-lookup."""

    protocol = "national_rest"

    def resolve_parcel(self, latitude: float, longitude: float) -> CadastreParcel | None:
        if not self.available():
            return None
        srid = str(self.params.get("srid", "4326"))
        fmt = str(self.params.get("response_format", "delimited")).lower()

        # Mode 1 — geom point query: pass a GeoJSON Point via an HTTP query PARAM so
        # httpx encodes it correctly ONCE (embedding raw JSON braces in the URL string
        # mis-encodes and silently returns the wrong/default parcel). ``geom_param`` is
        # the parameter name; ``query_params`` carries any static extras.
        geom_param = self.params.get("geom_param")
        if geom_param:
            import json as _json

            http_params: dict[str, Any] = {
                geom_param: _json.dumps({"type": "Point", "coordinates": [longitude, latitude]})
            }
            http_params.update(self.params.get("query_params", {}) or {})
            if fmt == "json":
                data = self._fetch_json(self.endpoint, params=http_params)
                return self._from_json(data, longitude, latitude) if data is not None else None
            text = self._fetch_text(self.endpoint, params=http_params)
            return self._from_delimited(text, longitude, latitude) if text else None

        # Mode 2 — templated querystring ({lon}/{lat}/{srid}).
        template = str(self.params.get("query_template", ""))
        sep = "" if ("?" in self.endpoint or not template) else "?"
        url = f"{self.endpoint}{sep}{template.format(lon=longitude, lat=latitude, srid=srid)}"
        text = self._fetch_text(url)
        if not text:
            return None
        if fmt == "json":
            import json as _json

            try:
                data = _json.loads(text)
            except ValueError:
                self._record(ok=False)
                return None
            return self._from_json(data, longitude, latitude)
        return self._from_delimited(text, longitude, latitude)

    def _from_delimited(self, text: str, lon: float, lat: float) -> CadastreParcel | None:
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines or not lines[0].strip().startswith("0"):
            return None  # first line "0" = success; anything else = miss/error
        payload = lines[1] if len(lines) > 1 else ""
        parts = payload.split("|")
        ref = parts[0].strip() if parts else None
        wkt = next((p for p in parts if "POLYGON" in p.upper()), "")
        geom, cen = _wkt_to_geojson(wkt, str(self.params.get("coord_order", "lon_lat")))
        import json as _json

        return CadastreParcel(
            cadastral_reference=ref or None,
            boundary_geojson=_json.dumps(geom) if geom else None,
            longitude=cen[0] if cen else lon,
            latitude=cen[1] if cen else lat,
            source_authority=self.authority,
        )

    def _from_json(self, data: Any, lon: float, lat: float) -> CadastreParcel | None:
        # A geom-query API commonly returns a GeoJSON FeatureCollection — pick the
        # parcel at the point and read its geometry + properties (field_map keys are
        # property names). Fully generic; no country logic.
        if isinstance(data, dict) and data.get("type") == "FeatureCollection":
            return self._from_feature_collection(data, lon, lat)
        caps = self.capabilities()

        def m(field: str) -> Any:
            return _dotted(data, self.field_map.get(field))

        ref = m("cadastral_reference")
        if ref is None:
            return None
        return CadastreParcel(
            cadastral_reference=str(ref).strip() or None,
            area_sqm=_to_float(m("area_sqm")),
            longitude=lon,
            latitude=lat,
            land_use=_s(m("land_use")),
            tenure=_s(m("tenure")),
            legal_status=_s(m("legal_status")),
            owner_name=_s(m("owner_name")) if caps.get("ownership") else None,
            source_authority=self.authority,
        )

    def _from_feature_collection(self, data: dict[str, Any], lon: float, lat: float) -> CadastreParcel | None:
        import json as _json

        from src.agentic_layer.services.cadastre._geo import centroid, nearest_feature

        caps = self.capabilities()
        feat = nearest_feature(lon, lat, data.get("features") or [])
        if not feat:
            return None
        props = feat.get("properties", {}) or {}
        geom = feat.get("geometry")
        cen = centroid(geom) or (lon, lat)

        def m(field: str) -> Any:
            key = self.field_map.get(field)
            return props.get(key) if key else None

        ref = m("cadastral_reference")
        if ref is None:
            return None
        return CadastreParcel(
            cadastral_reference=str(ref).strip() or None,
            boundary_geojson=_json.dumps(geom) if geom else None,
            longitude=cen[0],
            latitude=cen[1],
            area_sqm=_to_float(m("area_sqm")),
            land_use=_s(m("land_use")),
            tenure=_s(m("tenure")),
            legal_status=_s(m("legal_status")),
            owner_name=_s(m("owner_name")) if caps.get("ownership") else None,
            source_authority=self.authority,
        )


def _s(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s or None


def _to_float(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


__all__ = ["NationalRestAdapter"]
