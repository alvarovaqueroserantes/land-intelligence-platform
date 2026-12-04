"""Executive business-case context loaders for site infrastructure and energy gateways."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from typing import Any
import posixpath
import xml.etree.ElementTree as ET
import zipfile

from src.config.logger import get_logger
from src.config.settings import config

logger = get_logger("BusinessInfra")

WORKBOOK_NS = {
    "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "rel": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "pkgrel": "http://schemas.openxmlformats.org/package/2006/relationships",
}


@dataclass(frozen=True)
class InfrastructureAsset:
    name: str
    asset_type: str
    latitude: float
    longitude: float
    source_sheet: str
    metadata: dict[str, Any]


def _cell_column(reference: str) -> str:
    letters: list[str] = []
    for char in reference:
        if char.isalpha():
            letters.append(char)
        else:
            break
    return "".join(letters)


def _parse_shared_strings(workbook: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in workbook.namelist():
        return []
    root = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
    values: list[str] = []
    for item in root.findall("main:si", WORKBOOK_NS):
        fragments = [node.text or "" for node in item.findall(".//main:t", WORKBOOK_NS)]
        values.append("".join(fragments))
    return values


def _sheet_xml_path(workbook: zipfile.ZipFile, sheet_name: str) -> str:
    workbook_root = ET.fromstring(workbook.read("xl/workbook.xml"))
    relationships_root = ET.fromstring(workbook.read("xl/_rels/workbook.xml.rels"))
    rel_lookup = {
        rel.attrib.get("Id"): rel.attrib.get("Target", "")
        for rel in relationships_root.findall("pkgrel:Relationship", WORKBOOK_NS)
    }
    for sheet in workbook_root.findall("main:sheets/main:sheet", WORKBOOK_NS):
        if sheet.attrib.get("name") != sheet_name:
            continue
        rel_id = sheet.attrib.get(f"{{{WORKBOOK_NS['rel']}}}id")
        target = rel_lookup.get(rel_id, "")
        if not target:
            break
        normalized = posixpath.normpath(posixpath.join("xl", target))
        return normalized
    raise KeyError(f"Sheet {sheet_name!r} is missing from workbook.")


def _parse_sheet_rows(path: Path, sheet_name: str) -> list[dict[str, str]]:
    with zipfile.ZipFile(path) as workbook:
        shared_strings = _parse_shared_strings(workbook)
        sheet_path = _sheet_xml_path(workbook, sheet_name)
        root = ET.fromstring(workbook.read(sheet_path))

    rows: list[dict[str, str]] = []
    headers_by_col: dict[str, str] = {}
    for row in root.findall(".//main:sheetData/main:row", WORKBOOK_NS):
        cell_values: dict[str, str] = {}
        for cell in row.findall("main:c", WORKBOOK_NS):
            ref = cell.attrib.get("r", "")
            column = _cell_column(ref)
            cell_type = cell.attrib.get("t")
            if cell_type == "inlineStr":
                value = "".join(node.text or "" for node in cell.findall(".//main:t", WORKBOOK_NS))
            else:
                raw = cell.findtext("main:v", default="", namespaces=WORKBOOK_NS)
                if cell_type == "s" and raw:
                    try:
                        value = shared_strings[int(raw)]
                    except (ValueError, IndexError):
                        value = raw
                else:
                    value = raw
            cell_values[column] = value.strip()

        if not cell_values:
            continue
        if not headers_by_col:
            headers_by_col = {column: value for column, value in cell_values.items() if value}
            continue
        row_payload = {}
        for column, value in cell_values.items():
            header = headers_by_col.get(column)
            if header:
                row_payload[header] = value
        if any(value for value in row_payload.values()):
            rows.append(row_payload)
    return rows


def _coerce_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(str(value).replace(",", ""))
    except ValueError:
        return None


def _is_inside_bbox(lat: float, lon: float, bbox: dict[str, float]) -> bool:
    return bbox["south"] <= lat <= bbox["north"] and bbox["west"] <= lon <= bbox["east"]


def _extract_assets(
    path: Path,
    *,
    sheet_name: str,
    asset_type: str,
    name_keys: tuple[str, ...],
    bbox: dict[str, float],
) -> list[InfrastructureAsset]:
    rows = _parse_sheet_rows(path, sheet_name)
    assets: list[InfrastructureAsset] = []
    for row in rows:
        lat = _coerce_float(row.get("Latitude"))
        lon = _coerce_float(row.get("Longitude"))
        if lat is None or lon is None or not _is_inside_bbox(lat, lon, bbox):
            continue
        name = next((str(row.get(key, "")).strip() for key in name_keys if str(row.get(key, "")).strip()), "")
        if not name:
            continue
        assets.append(
            InfrastructureAsset(
                name=name,
                asset_type=asset_type,
                latitude=float(lat),
                longitude=float(lon),
                source_sheet=sheet_name,
                metadata={
                    key: value
                    for key, value in row.items()
                    if key in {"Country", "Status", "Technology", "Operator", "Owner", "Capacity elec. (MW)"}
                    and str(value).strip()
                },
            )
        )
    return assets


@lru_cache(maxsize=16)
def load_business_case_assets_for_bbox(
    bbox_north: float,
    bbox_south: float,
    bbox_east: float,
    bbox_west: float,
) -> dict[str, list[dict[str, Any]]]:
    tracker_path = config.Paths.CLIENT_INFRA / "Asia-Gas-Tracker-2023-07.xlsx"
    if not tracker_path.exists():
        return {"waste_heat": [], "energy_gateway": []}
    bbox = {
        "north": float(bbox_north),
        "south": float(bbox_south),
        "east": float(bbox_east),
        "west": float(bbox_west),
    }
    try:
        waste_heat_assets = _extract_assets(
            tracker_path,
            sheet_name="Gas plants - data",
            asset_type="waste_heat",
            name_keys=("Plant name",),
            bbox=bbox,
        )
        gateway_assets = _extract_assets(
            tracker_path,
            sheet_name="LNG terminals - data",
            asset_type="energy_gateway",
            name_keys=("Terminal name", "Project name"),
            bbox=bbox,
        )
    except Exception as exc:
        logger.warning("Business-case infrastructure parsing failed. Error: %s", exc)
        return {"waste_heat": [], "energy_gateway": []}

    return {
        "waste_heat": [
            {
                "name": asset.name,
                "asset_type": asset.asset_type,
                "latitude": asset.latitude,
                "longitude": asset.longitude,
                "source_sheet": asset.source_sheet,
                "metadata": asset.metadata,
            }
            for asset in waste_heat_assets
        ],
        "energy_gateway": [
            {
                "name": asset.name,
                "asset_type": asset.asset_type,
                "latitude": asset.latitude,
                "longitude": asset.longitude,
                "source_sheet": asset.source_sheet,
                "metadata": asset.metadata,
            }
            for asset in gateway_assets
        ],
    }


def load_business_case_assets(bbox: dict[str, float] | None = None) -> dict[str, list[dict[str, Any]]]:
    resolved_bbox = bbox or config.Spatial.TARGET_BBOX
    return load_business_case_assets_for_bbox(
        float(resolved_bbox["north"]),
        float(resolved_bbox["south"]),
        float(resolved_bbox["east"]),
        float(resolved_bbox["west"]),
    )


def _haversine_km(lat_a: float, lon_a: float, lat_b: float, lon_b: float) -> float:
    radius_km = 6371.0088
    d_lat = radians(lat_b - lat_a)
    d_lon = radians(lon_b - lon_a)
    a = sin(d_lat / 2.0) ** 2 + cos(radians(lat_a)) * cos(radians(lat_b)) * sin(d_lon / 2.0) ** 2
    return 2.0 * radius_km * asin(sqrt(a))


def nearest_asset(
    lat: float,
    lon: float,
    asset_type: str,
    *,
    bbox: dict[str, float] | None = None,
) -> dict[str, Any] | None:
    assets = load_business_case_assets(bbox).get(asset_type, [])
    if not assets:
        return None
    best_asset: dict[str, Any] | None = None
    best_distance = float("inf")
    for asset in assets:
        distance_km = _haversine_km(lat, lon, float(asset["latitude"]), float(asset["longitude"]))
        if distance_km < best_distance:
            best_distance = distance_km
            best_asset = asset
    if best_asset is None:
        return None
    return {
        **best_asset,
        "distance_km": float(best_distance),
    }


def build_facility_business_context(
    lat: float,
    lon: float,
    *,
    bbox: dict[str, float] | None = None,
) -> dict[str, Any]:
    waste_heat = nearest_asset(lat, lon, "waste_heat", bbox=bbox)
    energy_gateway = nearest_asset(lat, lon, "energy_gateway", bbox=bbox)
    return {
        "nearest_waste_heat_name": None if waste_heat is None else str(waste_heat["name"]),
        "distance_to_waste_heat_km": None if waste_heat is None else float(waste_heat["distance_km"]),
        "nearest_energy_gateway_name": None if energy_gateway is None else str(energy_gateway["name"]),
        "distance_to_energy_gateway_km": None if energy_gateway is None else float(energy_gateway["distance_km"]),
    }
