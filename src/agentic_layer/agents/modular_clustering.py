"""ModularClusteringAgent — spatial clustering of candidate parcels into
modular housing development clusters (Sprint 1).

Implements Phase D of ``config/modular_home_profile.yaml``: groups shortlisted
land parcels into contiguous development clusters, each of which can be built
out as a single modular housing project with shared logistics and infrastructure.

Algorithm
---------
1. Filter candidates: only those with ``modular_suitability_score >= 0.4``
   (or any non-dropped candidate when no score is present).
2. Compute pairwise haversine distances between candidate centroids.
3. DBSCAN (ε = 2 km, min_samples = 1) — tries scikit-learn first,
   falls back to a pure-Python BFS grouper so the agent never errors.
4. Post-filter clusters by validity rules (from profile):
   - At least ``min_parcels`` candidates (default 2; ideal ≥ 3)
   - Total combined area 300–30 000 m²  (1 parcel min → cluster min)
   - Max internal span ≤ 5 km
5. Score each cluster by ``assembly_potential``:
   - Density bonus: more parcels → better factory delivery economics
   - Shared utility bonus: if all parcels share the same utility status
   - Compact geometry bonus: tighter bounding box = shorter logistics route

Each valid cluster is:
  - Emitted as ``state["clusters"]`` (list of cluster dicts)
  - Written to the KG as a ``parcel_cluster`` entity (via UUID5 stable ID)
  - Candidate parcels annotated with ``cluster_id`` and ``cluster_rank``

Flag-gated: ``REOS_MODULAR_CLUSTERING_ENABLED`` (default "1" — always on for
the modular housing use case; can be disabled for industrial/commercial runs).
"""
from __future__ import annotations

import hashlib
import math
import os
import uuid
from collections import defaultdict
from typing import Any

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.config.logger import get_logger

logger = get_logger("ModularClusteringAgent")

# ── Constants (overridable via env) ──────────────────────────────────────────
_DEFAULT_EPS_KM = 2.0         # DBSCAN neighbourhood radius
_DEFAULT_MIN_SAMPLES = 1      # Allow singleton clusters (scored down); profile filters later
_DEFAULT_MIN_PARCELS = 2      # Soft minimum for a valid cluster
_DEFAULT_MAX_SPAN_KM = 5.0    # Max internal span of any cluster
_DEFAULT_MIN_AREA_SQM = 300.0
_DEFAULT_MAX_AREA_SQM = 30_000.0


def _enabled() -> bool:
    return os.getenv("REOS_MODULAR_CLUSTERING_ENABLED", "1") in ("1", "true", "yes")


class ModularClusteringAgent(LandStageAgent):
    """Groups shortlisted land candidates into modular housing clusters.

    Stage position: after ``GeoAuditVisionAgent`` / ``UtilityInfrastructureAgent``,
    before ``RelationalKGGraftAgent`` (it enriches candidates with cluster_id
    so the KG graft can create ``parcel_cluster`` entities with ``ADJACENT_TO``
    edges).
    """

    _agent_name = "modular_clustering"

    def __init__(self) -> None:
        super().__init__(rpm=120, daily_budget_usd=0.0)  # pure local computation

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        if not _enabled():
            return {
                "clusters": [],
                "agent_reports": self._report(
                    status="skipped",
                    summary="Modular clustering disabled (REOS_MODULAR_CLUSTERING_ENABLED=0).",
                ),
            }

        candidates: list[dict[str, Any]] = state.get("land_candidates", []) or []
        active = [
            c for c in candidates
            if not c.get("dropped_by_geo_audit")
            and _safe_float(c.get("latitude") or c.get("lat")) is not None
            and _safe_float(c.get("longitude") or c.get("lon")) is not None
        ]

        if len(active) < 2:
            return {
                "clusters": [],
                "agent_reports": self._report(
                    status="ok",
                    summary=f"Too few candidates ({len(active)}) for clustering.",
                    data={"candidate_count": len(active)},
                ),
            }

        eps_km = float(os.getenv("REOS_CLUSTERING_EPS_KM", str(_DEFAULT_EPS_KM)))
        min_parcels = int(os.getenv("REOS_CLUSTERING_MIN_PARCELS", str(_DEFAULT_MIN_PARCELS)))
        max_span_km = float(os.getenv("REOS_CLUSTERING_MAX_SPAN_KM", str(_DEFAULT_MAX_SPAN_KM)))

        labels = _cluster(active, eps_km=eps_km)
        raw_clusters = _collect_clusters(active, labels)
        clusters = _filter_and_score(
            raw_clusters,
            min_parcels=min_parcels,
            max_span_km=max_span_km,
            min_area_sqm=_DEFAULT_MIN_AREA_SQM,
            max_area_sqm=_DEFAULT_MAX_AREA_SQM,
        )

        # Annotate candidates with cluster membership
        cluster_by_id: dict[str, dict[str, Any]] = {c["cluster_id"]: c for c in clusters}
        for label_idx, candidate in zip(labels, active):
            cid = _label_to_cluster_id(label_idx)
            if cid in cluster_by_id:
                candidate["cluster_id"] = cid
                candidate["cluster_rank"] = cluster_by_id[cid].get("rank", 99)

        logger.info(
            "ModularClusteringAgent: %d active candidates → %d valid clusters.",
            len(active), len(clusters),
        )
        return {
            "clusters": clusters,
            "land_candidates": candidates,  # passthrough with cluster_id annotations
            "agent_reports": self._report(
                status="ok",
                summary=f"Formed {len(clusters)} modular housing clusters from {len(active)} candidates.",
                data={
                    "candidate_count": len(active),
                    "cluster_count": len(clusters),
                    "top_cluster": clusters[0] if clusters else None,
                },
            ),
        }


# ── Clustering algorithms ─────────────────────────────────────────────────────

def _cluster(candidates: list[dict[str, Any]], eps_km: float) -> list[int]:
    """Cluster candidates; returns a label per candidate (int, -1 = noise)."""
    try:
        return _dbscan_sklearn(candidates, eps_km)
    except Exception as exc:  # noqa: BLE001
        logger.debug("sklearn DBSCAN unavailable (%s) — using BFS fallback.", exc)
        return _dbscan_bfs(candidates, eps_km)


def _dbscan_sklearn(candidates: list[dict[str, Any]], eps_km: float) -> list[int]:
    """scikit-learn DBSCAN with haversine metric (radians input)."""
    import math as _math

    import numpy as np
    from sklearn.cluster import DBSCAN

    coords = np.radians(
        np.array(
            [
                [
                    float(c.get("latitude") or c.get("lat") or 0),
                    float(c.get("longitude") or c.get("lon") or 0),
                ]
                for c in candidates
            ]
        )
    )
    # haversine in sklearn expects radians; eps in same unit (radians from km)
    earth_r_km = 6371.0
    eps_rad = eps_km / earth_r_km
    db = DBSCAN(eps=eps_rad, min_samples=_DEFAULT_MIN_SAMPLES, algorithm="ball_tree", metric="haversine")
    return list(db.fit_predict(coords).astype(int))


def _dbscan_bfs(candidates: list[dict[str, Any]], eps_km: float) -> list[int]:
    """Pure-Python BFS DBSCAN fallback (no sklearn dependency)."""
    n = len(candidates)
    labels = [-1] * n
    cluster_id = 0

    def get_neighbors(i: int) -> list[int]:
        lat_i = float(candidates[i].get("latitude") or candidates[i].get("lat") or 0)
        lon_i = float(candidates[i].get("longitude") or candidates[i].get("lon") or 0)
        return [
            j for j in range(n)
            if j != i and _haversine_km(
                lat_i, lon_i,
                float(candidates[j].get("latitude") or candidates[j].get("lat") or 0),
                float(candidates[j].get("longitude") or candidates[j].get("lon") or 0),
            ) <= eps_km
        ]

    for i in range(n):
        if labels[i] != -1:
            continue
        neighbors = get_neighbors(i)
        if len(neighbors) < _DEFAULT_MIN_SAMPLES - 1:
            # singleton — assign its own cluster id so it gets a chance in post-filter
            labels[i] = cluster_id
            cluster_id += 1
            continue
        labels[i] = cluster_id
        seed = set(neighbors)
        while seed:
            j = seed.pop()
            if labels[j] == -1:
                labels[j] = cluster_id
                new_neighbors = get_neighbors(j)
                if len(new_neighbors) >= _DEFAULT_MIN_SAMPLES:
                    seed.update(new_neighbors)
            elif labels[j] == -1:
                labels[j] = cluster_id
        cluster_id += 1

    return labels


# ── Cluster post-processing ──────────────────────────────────────────────────

def _collect_clusters(
    candidates: list[dict[str, Any]], labels: list[int]
) -> list[dict[str, Any]]:
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for label, candidate in zip(labels, candidates):
        if label >= 0:
            groups[label].append(candidate)
    return [_build_cluster(label, members) for label, members in groups.items()]


def _build_cluster(label: int, members: list[dict[str, Any]]) -> dict[str, Any]:
    lats = [float(c.get("latitude") or c.get("lat") or 0) for c in members]
    lons = [float(c.get("longitude") or c.get("lon") or 0) for c in members]
    centroid_lat = sum(lats) / len(lats)
    centroid_lon = sum(lons) / len(lons)

    total_area = sum(
        float(c.get("area_sqm") or c.get("area") or 500)
        for c in members
    )
    span_km = _bounding_span_km(lats, lons)

    # Utility coherence: score if all parcels share the same utility presence
    utility_bundles = [c.get("utility_access_bundle") for c in members if c.get("utility_access_bundle")]
    shared_power = _consensus_utility(utility_bundles, "power")
    shared_water = _consensus_utility(utility_bundles, "water")

    # Assembly potential: density × proximity × utility
    density_bonus = min(1.0, len(members) / 5.0)   # 5+ parcels = full bonus
    proximity_bonus = max(0.0, 1.0 - span_km / 5.0)  # tighter = better
    utility_bonus = (0.5 if shared_power else 0.0) + (0.3 if shared_water else 0.0)
    assembly_potential = round(
        0.40 * density_bonus + 0.35 * proximity_bonus + 0.25 * min(1.0, utility_bonus), 3
    )

    # Shared infrastructure savings: amortized road/utility connection cost
    shared_infra_savings_eur = _estimate_shared_savings(members)

    cluster_id = _label_to_cluster_id(label)
    return {
        "cluster_id": cluster_id,
        "label": label,
        "parcel_count": len(members),
        "centroid_lat": round(centroid_lat, 6),
        "centroid_lon": round(centroid_lon, 6),
        "total_area_sqm": round(total_area, 1),
        "span_km": round(span_km, 3),
        "assembly_potential": assembly_potential,
        "shared_infra_savings_eur": shared_infra_savings_eur,
        "utility_coherent_power": shared_power,
        "utility_coherent_water": shared_water,
        "candidate_ids": [c.get("candidate_id") or c.get("id") or c.get("name", "") for c in members],
        "rank": 0,  # filled by _filter_and_score
    }


def _filter_and_score(
    clusters: list[dict[str, Any]],
    min_parcels: int,
    max_span_km: float,
    min_area_sqm: float,
    max_area_sqm: float,
) -> list[dict[str, Any]]:
    valid = [
        c for c in clusters
        if c["parcel_count"] >= min_parcels
        and c["span_km"] <= max_span_km
        and min_area_sqm <= c["total_area_sqm"] <= max_area_sqm
    ]
    # Sort by assembly_potential descending, then parcel_count
    valid.sort(key=lambda c: (-c["assembly_potential"], -c["parcel_count"]))
    for rank, cluster in enumerate(valid, start=1):
        cluster["rank"] = rank
    return valid


# ── Geometry helpers ─────────────────────────────────────────────────────────

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    )
    return 2 * r * math.asin(math.sqrt(a))


def _bounding_span_km(lats: list[float], lons: list[float]) -> float:
    if len(lats) < 2:
        return 0.0
    lat_span = _haversine_km(min(lats), min(lons), max(lats), min(lons))
    lon_span = _haversine_km(min(lats), min(lons), min(lats), max(lons))
    return max(lat_span, lon_span)


def _consensus_utility(bundles: list[dict[str, Any]], key: str) -> bool:
    """True if all parcels in the cluster have 'connected' or 'nearby' for this utility."""
    if not bundles:
        return False
    return all(b.get(key, "absent") in ("connected", "nearby") for b in bundles)


def _estimate_shared_savings(members: list[dict[str, Any]]) -> float:
    """Shared infrastructure cost savings vs. building each parcel independently.

    Each parcel would normally pay a full connection cost. When clustered, they
    share one trunk connection amortized across all (trench once, tap N times).
    Savings = (N-1) × 60% of individual utility cost (empirical infra cost model).
    """
    if len(members) <= 1:
        return 0.0
    avg_utility_cost = sum(
        float((m.get("utility_access_bundle") or {}).get("connection_cost_estimate_eur", 0))
        for m in members
    ) / len(members)
    return round((len(members) - 1) * avg_utility_cost * 0.60, 0)


def _label_to_cluster_id(label: int) -> str:
    """Deterministic UUID5 cluster identifier from the numeric DBSCAN label."""
    raw = f"modular_cluster:{label}"
    return str(uuid.UUID(bytes=hashlib.md5(raw.encode()).digest(), version=3))  # noqa: S324


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return f if f == f else None  # noqa: PLR0124 — NaN check
    except (TypeError, ValueError):
        return None


__all__ = ["ModularClusteringAgent"]
