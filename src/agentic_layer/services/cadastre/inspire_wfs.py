"""WFS (GML) cadastre adapter — generic, no country logic.

Covers any WFS GetFeature parcel service returning GML/XML (the OGC/INSPIRE
cadastral-parcels theme). Namespace-agnostic (matches by XML local-name) and
fully config-driven: the pack supplies ``endpoint``, ``layer`` (typeNames), a
``field_map`` from normalized fields → GML local tag names, and optional
``params`` (``version``, ``bbox_order`` = ``lat_lon``|``lon_lat``, ``coord_order``,
``count``).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any

from src.agentic_layer.services.cadastre._geo import point_in_bbox
from src.agentic_layer.services.cadastre.base import CadastreAdapter, CadastreParcel


def _localname(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _first_text(member: ET.Element, local: str) -> str | None:
    if not local:
        return None
    for el in member.iter():
        if _localname(el.tag) == local and (el.text or "").strip():
            return el.text.strip()
    return None


def _coords(member: ET.Element, coord_order: str) -> list[tuple[float, float]]:
    """Extract (lon, lat) vertices from any gml posList/pos/coordinates node."""
    out: list[tuple[float, float]] = []
    for el in member.iter():
        if _localname(el.tag) not in {"posList", "pos", "coordinates"} or not (el.text or "").strip():
            continue
        raw = el.text.replace(",", " ").split()
        try:
            nums = [float(x) for x in raw]
        except ValueError:
            continue
        for i in range(0, len(nums) - 1, 2):
            a, b = nums[i], nums[i + 1]
            lat, lon = (a, b) if coord_order == "lat_lon" else (b, a)
            out.append((lon, lat))
    return out


class InspireWfsAdapter(CadastreAdapter):
    """Resolve a parcel via WFS GetFeature (GML), selecting the parcel at the point."""

    protocol = "inspire_wfs"

    def resolve_parcel(self, latitude: float, longitude: float) -> CadastreParcel | None:
        if not self.available():
            return None
        version = str(self.params.get("version", "2.0.0"))
        count_key = "count" if version.startswith("2") else "maxFeatures"
        half = float(self.params.get("bbox_half_deg", 0.0015))
        # WFS 2.0 + EPSG:4326 defaults to lat,lon axis order; make it configurable.
        order = str(self.params.get("bbox_order", "lat_lon"))
        if order == "lat_lon":
            bbox = f"{latitude - half},{longitude - half},{latitude + half},{longitude + half}"
        else:
            bbox = f"{longitude - half},{latitude - half},{longitude + half},{latitude + half}"
        params: dict[str, Any] = {
            "service": "WFS",
            "version": version,
            "request": "GetFeature",
            "typeNames" if version.startswith("2") else "typeName": self.layer or "",
            "srsName": self.srs,
            "bbox": f"{bbox},{self.srs}",
            count_key: int(self.params.get("count", 10)),
            **{
                k: v
                for k, v in self.params.items()
                if k not in {"version", "bbox_order", "bbox_half_deg", "coord_order", "count"}
            },
        }
        text = self._fetch_text(self.endpoint, params=params)
        if not text:
            return None
        return self._parse(text, longitude=longitude, latitude=latitude)

    def _parse(self, xml_text: str, *, longitude: float, latitude: float) -> CadastreParcel | None:
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            self._record(ok=False)
            return None
        coord_order = str(self.params.get("coord_order", "lat_lon"))
        members = [
            el for el in root.iter() if _localname(el.tag) in {"member", "featureMember"}
        ] or list(root)
        best: ET.Element | None = None
        best_coords: list[tuple[float, float]] = []
        best_d = float("inf")
        for m in members:
            verts = _coords(m, coord_order)
            if not verts:
                continue
            xs = [v[0] for v in verts]
            ys = [v[1] for v in verts]
            box = (min(xs), min(ys), max(xs), max(ys))
            cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
            if point_in_bbox(longitude, latitude, box):
                best, best_coords = m, verts
                break
            d = (cx - longitude) ** 2 + (cy - latitude) ** 2
            if d < best_d:
                best_d, best, best_coords = d, m, verts
        if best is None:
            return None
        return self._to_parcel(best, best_coords)

    def _to_parcel(
        self, member: ET.Element, verts: list[tuple[float, float]]
    ) -> CadastreParcel:
        caps = self.capabilities()
        cx = sum(v[0] for v in verts) / len(verts)
        cy = sum(v[1] for v in verts) / len(verts)
        area = _first_text(member, self.field_map.get("area_sqm", ""))
        try:
            area_val = float(area) if area else None
        except ValueError:
            area_val = None
        ring = [[lon, lat] for lon, lat in verts]
        geojson = {"type": "Polygon", "coordinates": [ring]}
        import json as _json

        return CadastreParcel(
            cadastral_reference=_first_text(member, self.field_map.get("cadastral_reference", "")),
            boundary_geojson=_json.dumps(geojson),
            longitude=cx,
            latitude=cy,
            area_sqm=area_val,
            land_use=_first_text(member, self.field_map.get("land_use", "")),
            tenure=_first_text(member, self.field_map.get("tenure", "")),
            legal_status=_first_text(member, self.field_map.get("legal_status", "")),
            owner_name=(
                _first_text(member, self.field_map.get("owner_name", "")) if caps.get("ownership") else None
            ),
            source_authority=self.authority,
        )


__all__ = ["InspireWfsAdapter"]
