"""W15 — GNN node/edge taxonomy loader + versioning.

Externalises the historical hardcoded node-type and edge-relation tuples
in :mod:`src.neural_graphs.dataset_builder` to YAML files under
``config/``. Each loaded taxonomy carries a content-hash fingerprint;
model checkpoints embed the fingerprint they were trained against, and
:class:`TaxonomyMismatchError` is raised on load when the fingerprints
diverge — preventing silent mis-mapped relation IDs.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from src.config.logger import get_logger
from src.config.settings import config

logger = get_logger("GNNTaxonomy")


class TaxonomyMismatchError(RuntimeError):
    """Raised when a saved model's taxonomy fingerprint doesn't match
    the currently-loaded taxonomy. Caller must retrain or roll back."""


@dataclass(frozen=True)
class NodeType:
    id: int
    name: str
    priority: float
    classifier_rule: str = "default"


@dataclass(frozen=True)
class EdgeRelation:
    id: int
    name: str
    symmetric: bool = False
    from_types: tuple[str, ...] = ()
    to_types: tuple[str, ...] = ()


@dataclass(frozen=True)
class GnnTaxonomy:
    schema_version: str
    node_types: tuple[NodeType, ...]
    edge_relations: tuple[EdgeRelation, ...]
    fingerprint: str
    source_paths: tuple[Path, ...] = ()

    def node_id(self, name: str) -> int | None:
        for nt in self.node_types:
            if nt.name == name:
                return nt.id
        return None

    def edge_id(self, name: str) -> int | None:
        for er in self.edge_relations:
            if er.name == name:
                return er.id
        return None

    @property
    def node_type_names(self) -> tuple[str, ...]:
        return tuple(nt.name for nt in self.node_types)

    @property
    def edge_relation_names(self) -> tuple[str, ...]:
        return tuple(er.name for er in self.edge_relations)


# ── Paths ───────────────────────────────────────────────────────────────────

def node_types_path() -> Path:
    return config.Paths.CONFIG_DIR / "gnn_node_types.yaml"


def edge_relations_path() -> Path:
    return config.Paths.CONFIG_DIR / "gnn_edge_relations.yaml"


# ── Loaders ─────────────────────────────────────────────────────────────────

def _content_hash(*payloads: Any) -> str:
    """SHA1 over JSON-canonicalised payloads. Stable across runs."""
    blob = json.dumps(payloads, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def _parse_node_types(payload: dict[str, Any]) -> tuple[NodeType, ...]:
    raw = payload.get("node_types", []) or []
    return tuple(
        NodeType(
            id=int(item["id"]),
            name=str(item["name"]),
            priority=float(item.get("priority", 5.0)),
            classifier_rule=str(item.get("classifier_rule", "default")),
        )
        for item in raw
    )


def _parse_edge_relations(payload: dict[str, Any]) -> tuple[EdgeRelation, ...]:
    raw = payload.get("edge_relations", []) or []
    return tuple(
        EdgeRelation(
            id=int(item["id"]),
            name=str(item["name"]),
            symmetric=bool(item.get("symmetric", False)),
            from_types=tuple(item.get("from_types", []) or []),
            to_types=tuple(item.get("to_types", []) or []),
        )
        for item in raw
    )


@lru_cache(maxsize=1)
def load_taxonomy() -> GnnTaxonomy:
    """Load + memoise the GNN taxonomy. Falls back to the legacy 4×4
    tuple when the YAML files are absent (preserves backwards-compat
    for legacy model checkpoints)."""
    nt_path = node_types_path()
    er_path = edge_relations_path()

    if not nt_path.exists() or not er_path.exists():
        return _legacy_fallback_taxonomy()

    try:
        nt_payload = yaml.safe_load(nt_path.read_text(encoding="utf-8")) or {}
        er_payload = yaml.safe_load(er_path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        logger.warning("Failed to parse GNN taxonomy YAML: %s — falling back to legacy 4×4 tuple.", exc)
        return _legacy_fallback_taxonomy()

    node_types = _parse_node_types(nt_payload)
    edge_relations = _parse_edge_relations(er_payload)
    schema_version = str(nt_payload.get("schema_version", "0.0.0"))

    fingerprint = _content_hash(
        [(n.id, n.name, n.priority, n.classifier_rule) for n in node_types],
        [(e.id, e.name, e.symmetric, e.from_types, e.to_types) for e in edge_relations],
    )

    return GnnTaxonomy(
        schema_version=schema_version,
        node_types=node_types,
        edge_relations=edge_relations,
        fingerprint=fingerprint,
        source_paths=(nt_path, er_path),
    )


def _legacy_fallback_taxonomy() -> GnnTaxonomy:
    # Land-domain fallback (used only when the YAML files are absent).
    node_types = (
        NodeType(id=0, name="road_junction", priority=4.0),
        NodeType(id=1, name="parcel", priority=2.0),
        NodeType(id=2, name="catalyst", priority=1.0),
        NodeType(id=3, name="zoning_district", priority=3.0),
    )
    edge_relations = (
        EdgeRelation(id=0, name="road_segment", symmetric=True),
        EdgeRelation(id=1, name="owns", symmetric=False),
        EdgeRelation(id=2, name="adjacent_to", symmetric=True),
        EdgeRelation(id=3, name="anchored_by", symmetric=False),
    )
    return GnnTaxonomy(
        schema_version="land_4x4",
        node_types=node_types,
        edge_relations=edge_relations,
        fingerprint=_content_hash(
            [(n.id, n.name, n.priority) for n in node_types],
            [(e.id, e.name, e.symmetric) for e in edge_relations],
        ),
        source_paths=(),
    )


# ── Checkpoint compatibility ────────────────────────────────────────────────

def assert_compatible(checkpoint_fingerprint: str | None) -> None:
    """Raise :class:`TaxonomyMismatchError` if the checkpoint was trained
    against a different taxonomy. ``None`` means "legacy untagged
    checkpoint" — we accept that with a warning.
    """
    current = load_taxonomy().fingerprint
    if checkpoint_fingerprint is None:
        logger.warning(
            "GNN checkpoint has no taxonomy fingerprint — assuming legacy 4×4 layout. "
            "Retrain to embed fingerprint %s.",
            current,
        )
        return
    if str(checkpoint_fingerprint) != current:
        raise TaxonomyMismatchError(
            f"GNN checkpoint was trained against taxonomy fingerprint "
            f"{checkpoint_fingerprint!r}; current taxonomy fingerprint is "
            f"{current!r}. Retrain the model or roll back the taxonomy YAML."
        )


def reset_cache() -> None:
    load_taxonomy.cache_clear()
