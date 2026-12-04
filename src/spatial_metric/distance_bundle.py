"""Sparse network-distance bundle helpers for MSSP-backed pipeline stages."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np


def _as_int64_array(values: list[int] | np.ndarray | None) -> np.ndarray:
    if values is None:
        return np.empty(0, dtype=np.int64)
    return np.asarray(values, dtype=np.int64)


def _as_float32_matrix(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float32)


@dataclass
class DistanceBundle:
    """In-memory representation of the sparse network distance contract."""

    source_node_indices: np.ndarray
    source_roles: np.ndarray
    source_to_all_m: np.ndarray
    landmark_node_indices: np.ndarray
    poi_node_indices: np.ndarray
    port_node_indices: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    primary_node_indices: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    secondary_node_indices: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.source_node_indices = _as_int64_array(self.source_node_indices)
        self.source_roles = np.asarray(self.source_roles)
        self.source_to_all_m = _as_float32_matrix(self.source_to_all_m)
        self.landmark_node_indices = _as_int64_array(self.landmark_node_indices)
        self.poi_node_indices = _as_int64_array(self.poi_node_indices)
        self.port_node_indices = _as_int64_array(self.port_node_indices)
        self.primary_node_indices = _as_int64_array(self.primary_node_indices)
        self.secondary_node_indices = _as_int64_array(self.secondary_node_indices)
        self.metadata = dict(self.metadata or {})
        self._source_lookup = {int(node_idx): position for position, node_idx in enumerate(self.source_node_indices.tolist())}

    @property
    def source_count(self) -> int:
        return int(len(self.source_node_indices))

    @property
    def node_count(self) -> int:
        return int(self.source_to_all_m.shape[1]) if self.source_to_all_m.ndim == 2 else 0

    def has_source(self, node_index: int) -> bool:
        return int(node_index) in self._source_lookup

    def source_position(self, node_index: int) -> int:
        safe_index = int(node_index)
        if safe_index not in self._source_lookup:
            raise KeyError(f"Node index {safe_index} is not materialized as an MSSP source.")
        return int(self._source_lookup[safe_index])

    def row_for_node(self, node_index: int) -> np.ndarray:
        return np.asarray(self.source_to_all_m[self.source_position(node_index)], dtype=np.float32)

    def subset(
        self,
        source_node_indices: list[int] | np.ndarray,
        target_node_indices: list[int] | np.ndarray,
    ) -> np.ndarray:
        source_nodes = np.asarray(source_node_indices, dtype=np.int64)
        target_cols = np.asarray(target_node_indices, dtype=np.int64)
        if len(source_nodes) == 0 or len(target_cols) == 0:
            return np.empty((len(source_nodes), len(target_cols)), dtype=np.float32)
        source_rows = [self.source_position(int(node_idx)) for node_idx in source_nodes]
        return np.asarray(self.source_to_all_m[np.asarray(source_rows, dtype=np.int64)][:, target_cols], dtype=np.float32)

    def landmark_to_all(self) -> np.ndarray:
        if len(self.landmark_node_indices) == 0:
            return np.empty((0, self.node_count), dtype=np.float32)
        return self.subset(self.landmark_node_indices, np.arange(self.node_count, dtype=np.int64))

    def landmark_to_landmark(self) -> np.ndarray:
        if len(self.landmark_node_indices) == 0:
            return np.empty((0, 0), dtype=np.float32)
        return self.subset(self.landmark_node_indices, self.landmark_node_indices)

    def landmark_to_ports(self, port_node_indices: list[int] | np.ndarray | None = None) -> np.ndarray:
        resolved_ports = self.port_node_indices if port_node_indices is None else np.asarray(port_node_indices, dtype=np.int64)
        if len(self.landmark_node_indices) == 0 or len(resolved_ports) == 0:
            return np.empty((len(self.landmark_node_indices), 0), dtype=np.float32)
        return self.subset(self.landmark_node_indices, resolved_ports)

    def candidate_pool(self, additional_node_indices: list[int] | np.ndarray | None = None) -> np.ndarray:
        ordered: list[int] = []
        seen: set[int] = set()
        blocks = [self.poi_node_indices, self.landmark_node_indices]
        extra = np.asarray(additional_node_indices, dtype=np.int64) if additional_node_indices is not None else np.empty(0, dtype=np.int64)
        if len(extra) > 0:
            blocks.append(extra)
        for value in np.concatenate(blocks):
            safe_value = int(value)
            if safe_value in seen:
                continue
            ordered.append(safe_value)
            seen.add(safe_value)
        return np.asarray(ordered, dtype=np.int64)


def write_distance_bundle(
    path: Path | None = None,
    *,
    output_path: Path | None = None,
    source_node_indices: list[int] | np.ndarray,
    source_roles: list[str] | np.ndarray | None = None,
    source_to_all_m: np.ndarray,
    landmark_node_indices: list[int] | np.ndarray,
    poi_node_indices: list[int] | np.ndarray,
    port_node_indices: list[int] | np.ndarray | None = None,
    primary_node_indices: list[int] | np.ndarray | None = None,
    secondary_node_indices: list[int] | np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Serialize the sparse MSSP bundle to a stable NPZ contract."""
    resolved_path = output_path or path
    if resolved_path is None:
        raise ValueError("write_distance_bundle requires `path` or `output_path`.")
    resolved_source_indices = _as_int64_array(source_node_indices)
    resolved_roles = (
        np.asarray(source_roles, dtype="<U32")
        if source_roles is not None
        else np.asarray(["source"] * len(resolved_source_indices), dtype="<U32")
    )
    resolved_metadata = dict(metadata or {})
    resolved_metadata.setdefault("distance_semantics", "metric_distance")
    resolved_metadata.setdefault("weight_unit", "meters")
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        resolved_path,
        source_node_indices=resolved_source_indices,
        source_roles=resolved_roles,
        source_to_all_m=_as_float32_matrix(source_to_all_m),
        landmark_node_indices=_as_int64_array(landmark_node_indices),
        poi_node_indices=_as_int64_array(poi_node_indices),
        port_node_indices=_as_int64_array(port_node_indices),
        primary_node_indices=_as_int64_array(primary_node_indices),
        secondary_node_indices=_as_int64_array(secondary_node_indices),
        metadata_json=np.asarray([json.dumps(resolved_metadata, sort_keys=True)], dtype="<U4096"),
    )
    return resolved_path


def load_distance_bundle(path: Path) -> DistanceBundle:
    """Load an MSSP sparse distance bundle from disk."""

    payload = np.load(path, allow_pickle=False)
    return DistanceBundle(
        source_node_indices=payload["source_node_indices"],
        source_roles=payload["source_roles"],
        source_to_all_m=payload["source_to_all_m"],
        landmark_node_indices=payload["landmark_node_indices"],
        poi_node_indices=payload["poi_node_indices"],
        port_node_indices=payload["port_node_indices"] if "port_node_indices" in payload else np.empty(0, dtype=np.int64),
        primary_node_indices=payload["primary_node_indices"] if "primary_node_indices" in payload else np.empty(0, dtype=np.int64),
        secondary_node_indices=payload["secondary_node_indices"] if "secondary_node_indices" in payload else np.empty(0, dtype=np.int64),
        metadata=(
            json.loads(str(payload["metadata_json"][0]))
            if "metadata_json" in payload and len(payload["metadata_json"]) > 0
            else {}
        ),
    )
