"""Spatial clustering of nearby modular-suitable parcels into assemblies.

Groups discovered parcels that are close enough to be developed as ONE modular-
home project (a cluster / assembly), so the reasoning layer can argue them as a
combined investment opportunity rather than isolated entries. Deterministic +
dependency-free (single-link union-find within a distance threshold — an H3/DBSCAN-
style grouping); config-driven via the modular-home profile's ``cluster`` block.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return r * 2 * math.asin(min(1.0, math.sqrt(a)))


@dataclass
class ParcelCluster:
    cluster_id: str
    parcels: list[dict[str, Any]]
    country_iso2: str | None = None
    centroid_lat: float | None = None
    centroid_lon: float | None = None
    parcel_count: int = 0
    total_area_sqm: float = 0.0
    avg_modular_suitability: float = 0.0
    span_km: float = 0.0
    references: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "country_iso2": self.country_iso2,
            "parcel_count": self.parcel_count,
            "total_area_sqm": round(self.total_area_sqm, 1),
            "avg_modular_suitability": round(self.avg_modular_suitability, 3),
            "span_km": round(self.span_km, 2),
            "centroid": [self.centroid_lon, self.centroid_lat],
            "references": list(self.references),
        }


def _coord(p: dict[str, Any]) -> tuple[float, float] | None:
    lat, lon = p.get("latitude"), p.get("longitude")
    try:
        return (float(lat), float(lon)) if lat is not None and lon is not None else None
    except (TypeError, ValueError):
        return None


def cluster_parcels(
    parcels: list[dict[str, Any]],
    *,
    max_spacing_km: float = 5.0,
    min_parcels: int = 3,
    min_suitability: float = 0.0,
    require_suitable: bool = True,
) -> list[ParcelCluster]:
    """Group nearby modular-suitable parcels into assemblies (single-link within
    ``max_spacing_km``). Only clusters with ≥ ``min_parcels`` are returned."""
    pts: list[tuple[int, float, float]] = []
    eligible: list[dict[str, Any]] = []
    for p in parcels:
        if require_suitable and p.get("modular_suitable") is False:
            continue
        if float(p.get("modular_suitability_score") or 0.0) < min_suitability:
            continue
        c = _coord(p)
        if c is None:
            continue
        eligible.append(p)
        pts.append((len(eligible) - 1, c[0], c[1]))

    n = len(eligible)
    if n < min_parcels:
        return []

    # Union-find single-link clustering within the distance threshold.
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for a in range(n):
        for b in range(a + 1, n):
            if _haversine_km(pts[a][1], pts[a][2], pts[b][1], pts[b][2]) <= max_spacing_km:
                union(a, b)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    clusters: list[ParcelCluster] = []
    for root, members in groups.items():
        if len(members) < min_parcels:
            continue
        members_p = [eligible[i] for i in members]
        lats = [pts[i][1] for i in members]
        lons = [pts[i][2] for i in members]
        clat, clon = sum(lats) / len(lats), sum(lons) / len(lons)
        span = max(
            (_haversine_km(pts[i][1], pts[i][2], pts[j][1], pts[j][2]) for i in members for j in members),
            default=0.0,
        )
        country = next((p.get("country_iso2") for p in members_p if p.get("country_iso2")), None)
        refs = [str(p.get("cadastral_reference")) for p in members_p if p.get("cadastral_reference")]
        suit = [float(p.get("modular_suitability_score") or 0.0) for p in members_p]
        area = sum(
            float(p.get("registered_area_sqm") or p.get("area_sqm") or 0.0) for p in members_p
        )
        clusters.append(
            ParcelCluster(
                cluster_id=f"cluster-{(country or 'XX')}-{root}-{len(members)}",
                parcels=members_p,
                country_iso2=country,
                centroid_lat=round(clat, 6),
                centroid_lon=round(clon, 6),
                parcel_count=len(members_p),
                total_area_sqm=area,
                avg_modular_suitability=(sum(suit) / len(suit)) if suit else 0.0,
                span_km=span,
                references=refs,
            )
        )
    # Largest / best-located first.
    clusters.sort(key=lambda c: (c.parcel_count, c.avg_modular_suitability), reverse=True)
    return clusters


__all__ = ["ParcelCluster", "cluster_parcels"]
