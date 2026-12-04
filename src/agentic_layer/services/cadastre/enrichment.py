"""Cadastre enrichment — resolve a candidate to its authoritative parcel.

Given a candidate's (approximate) coordinate, look up the government cadastral
parcel and write the authoritative fields onto the candidate IN PLACE, snapping
the coordinate to the parcel centroid and tagging ``geocode_source="cadastre"``
so the strict-location gate treats it as accurate. Fail-soft throughout — any
miss/error leaves the candidate as-is (discovery continues on listing data).
"""
from __future__ import annotations

from typing import Any

from src.agentic_layer.services.cadastre.base import CadastreAdapter, CadastreParcel
from src.config.logger import get_logger

logger = get_logger("Cadastre.Enricher")

#: geocode_source value marking an authoritative cadastre-resolved coordinate.
CADASTRE_GEOCODE_SOURCE = "cadastre"


def enrich_candidate(candidate: dict[str, Any], adapter: CadastreAdapter) -> bool:
    """Resolve + write authoritative cadastre fields onto ``candidate`` in place.

    Returns True iff a specific authoritative parcel was found and applied."""
    lat, lon = candidate.get("latitude"), candidate.get("longitude")
    if lat is None or lon is None:
        return False
    try:
        parcel = adapter.resolve_parcel(float(lat), float(lon))
    except Exception as exc:  # noqa: BLE001 — enrichment must never break discovery
        logger.debug("Cadastre resolve failed: %s", exc)
        return False
    if parcel is None or not parcel.is_specific():
        return False
    _apply(candidate, parcel)
    return True


def _apply(candidate: dict[str, Any], parcel: CadastreParcel) -> None:
    candidate["cadastral_reference"] = parcel.cadastral_reference
    candidate["cadastre_source_authority"] = parcel.source_authority
    if parcel.boundary_geojson:
        candidate["parcel_boundary_geojson"] = parcel.boundary_geojson
    if parcel.area_sqm is not None:
        candidate["registered_area_sqm"] = parcel.area_sqm
        candidate.setdefault("area_sqm", parcel.area_sqm)  # backfill listing area if absent
    if parcel.land_use:
        candidate["land_use_official"] = parcel.land_use
    if parcel.tenure:
        candidate["tenure_type"] = parcel.tenure
    if parcel.legal_status:
        candidate["legal_status"] = parcel.legal_status
    if parcel.owner_name:  # only present when the country's ownership capability is on
        candidate.setdefault("owner_name", parcel.owner_name)
    if parcel.encumbrances:
        candidate["encumbrances"] = parcel.encumbrances
    # Authoritative geocode: snap to the parcel centroid + mark the source so the
    # strict-location gate keeps it (cadastre ∈ _ACCURATE_GEOCODE_SOURCES).
    if parcel.latitude is not None and parcel.longitude is not None:
        candidate["latitude"] = parcel.latitude
        candidate["longitude"] = parcel.longitude
    candidate["geocode_source"] = CADASTRE_GEOCODE_SOURCE


__all__ = ["CADASTRE_GEOCODE_SOURCE", "enrich_candidate"]
