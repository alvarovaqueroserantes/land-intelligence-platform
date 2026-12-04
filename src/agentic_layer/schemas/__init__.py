"""Phase 1+ Pydantic schema modules for the LandIntel agent.

Each module here defines a typed boundary that the proposed TD-006 service split
(Phase 5) will use as its contract. Keeping schemas in their own package lets
Phase-1 wiring land before the full module split begins.
"""
from __future__ import annotations

from src.agentic_layer.schemas.location_identity import (
    GEOCODE_METHODS,
    GEOCODE_SOURCES,
    LocationIdentity,
    completeness_gate_passes,
)
from src.agentic_layer.schemas.provenance import (
    EVIDENCE_SOURCES,
    GRAPHRAG_PREDICATES,
    EvidenceItem,
    GraphRAGTripletRef,
    ProvenanceBundle,
    RAGPassageRef,
    compute_provenance_strength,
)
from src.agentic_layer.schemas.knowledge_graph import (
    KG_ENTITY_TYPES,
    KGEdge,
    KGEdgeRef,
    KGEntity,
    KGHint,
    derive_edge_id,
    derive_entity_id,
    normalize_canonical_name,
)
from src.agentic_layer.schemas.feedback import (
    FieldFeedbackRecord,
    QueryPosterior,
    make_posterior_key,
)
from src.agentic_layer.schemas.catalyst import CATALYST_TYPES, CatalystAnchor
from src.agentic_layer.schemas.land_candidate import LandCandidate
from src.agentic_layer.schemas.void import VoidPolygon

__all__ = [
    "GEOCODE_METHODS",
    "GEOCODE_SOURCES",
    "LocationIdentity",
    "completeness_gate_passes",
    "EVIDENCE_SOURCES",
    "GRAPHRAG_PREDICATES",
    "EvidenceItem",
    "GraphRAGTripletRef",
    "ProvenanceBundle",
    "RAGPassageRef",
    "compute_provenance_strength",
    "KG_ENTITY_TYPES",
    "KGEdge",
    "KGEdgeRef",
    "KGEntity",
    "KGHint",
    "derive_edge_id",
    "derive_entity_id",
    "normalize_canonical_name",
    "FieldFeedbackRecord",
    "QueryPosterior",
    "make_posterior_key",
    # LandIntel 5-step Discovery DAG schemas
    "CATALYST_TYPES",
    "CatalystAnchor",
    "LandCandidate",
    "VoidPolygon",
]
