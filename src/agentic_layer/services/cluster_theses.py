"""Cluster investment theses — group nearby modular-suitable parcels and argue
them as ONE combined opportunity, persisted as a graph-grounded cluster.

Ties together the deterministic spatial clustering, the combined-thesis reasoning
(ModularInvestmentThesisAgent.generate_cluster_thesis), and KG persistence: a
``parcel_cluster`` node carrying the combined thesis + structured ADJACENT_TO
triplets among the member parcels (the plan's structured cluster relationships).
Money stays deterministic (combined GDV is a sum); the LLM only explains.
"""
from __future__ import annotations

import uuid
from typing import Any

from src.agentic_layer.schemas.knowledge_graph import KGEdge, KGEntity, derive_edge_id
from src.agentic_layer.services.spatial_clustering import ParcelCluster, cluster_parcels
from src.config.logger import get_logger

logger = get_logger("ClusterThesis")


def build_cluster_theses(
    parcels: list[dict[str, Any]],
    *,
    agent: Any | None = None,
    max_spacing_km: float = 5.0,
    min_parcels: int = 3,
    min_suitability: float = 0.0,
) -> list[tuple[ParcelCluster, str | None]]:
    """Cluster the parcels and generate a combined thesis per cluster."""
    clusters = cluster_parcels(
        parcels,
        max_spacing_km=max_spacing_km,
        min_parcels=min_parcels,
        min_suitability=min_suitability,
    )
    if not clusters:
        return []
    if agent is None:
        from src.agentic_layer.agents.modular_investment_thesis_agent import (
            ModularInvestmentThesisAgent,
        )

        agent = ModularInvestmentThesisAgent()
    out: list[tuple[ParcelCluster, str | None]] = []
    for cluster in clusters:
        try:
            thesis = agent.generate_cluster_thesis(cluster)
        except Exception:  # noqa: BLE001 — reasoning must never break the pass
            thesis = None
        out.append((cluster, thesis))
    return out


def _cluster_entity_id(cluster: ParcelCluster) -> str:
    seed = f"{cluster.country_iso2 or 'XX'}::CLUSTER::{cluster.cluster_id}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))


def persist_clusters(
    store: Any,
    clusters_with_thesis: list[tuple[ParcelCluster, str | None]],
    *,
    run_ref: str,
) -> int:
    """Persist each cluster as a ``parcel_cluster`` KGEntity (with the combined
    thesis + aggregates) plus ADJACENT_TO edges linking member parcels into a
    graph-grounded assembly. Fail-soft; returns the number of clusters persisted."""
    if store is None:
        return 0
    persisted = 0
    for cluster, thesis in clusters_with_thesis:
        try:
            cid = _cluster_entity_id(cluster)
            store.upsert_entity(
                KGEntity(
                    entity_id=cid,
                    canonical_name=f"Modular-home cluster ({cluster.parcel_count} parcels, {cluster.country_iso2 or '??'})",
                    entity_type="parcel_cluster",
                    country_iso2=cluster.country_iso2,
                    latitude=cluster.centroid_lat,
                    longitude=cluster.centroid_lon,
                    area_sqm=round(cluster.total_area_sqm, 1),
                    modular_suitability_score=round(cluster.avg_modular_suitability, 3),
                    investment_thesis=thesis,
                    assessment_summary=thesis,
                    source_ids=list(cluster.references),
                ),
                run_ref=run_ref,
            )
            persisted += 1
            # Structured adjacency among members (chain to stay O(n)); each edge is
            # an authoritative ADJACENT_TO triplet the cluster reasoning can traverse.
            member_ids = [str(p.get("entity_id")) for p in cluster.parcels if p.get("entity_id")]
            for a, b in zip(member_ids, member_ids[1:], strict=False):
                store.upsert_edge(
                    KGEdge(
                        edge_id=derive_edge_id(subject_id=a, predicate="ADJACENT_TO", object_id=b),
                        subject_id=a,
                        predicate="ADJACENT_TO",
                        object_id=b,
                        confidence=0.8,
                    ),
                    run_ref=run_ref,
                )
        except Exception as exc:  # noqa: BLE001 — one bad cluster can't break the pass
            logger.warning("Cluster persist skipped (%s): %s", cluster.cluster_id, exc)
    if persisted:
        logger.info("ClusterThesis: persisted %d modular-home cluster(s) with combined theses.", persisted)
    return persisted


__all__ = ["build_cluster_theses", "persist_clusters"]
