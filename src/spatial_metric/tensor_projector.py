"""
Spatial tensor projector with geopolitical and 3D physical friction engineering.
"""
from __future__ import annotations

import json
import math
from math import ceil
from pathlib import Path

import numpy as np
import osmnx as ox
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from src.business_case.registry_builder import AssetInputRegistryBuilder, BusinessContextRegistryBuilder
from src.config.cache_manager import StageCacheManager, fingerprint_file, safe_package_versions
from src.config.performance import collect_machine_preflight
from src.config.runtime import RunContext, build_legacy_run_context
from src.config.settings import config
from src.config.logger import get_logger
from src.spatial_metric.distance_bundle import write_distance_bundle
from src.spatial_metric.poi_registry import PoiRegistryBuilder

logger = get_logger("TensorProjector")


class SpatialTensorProjector:
    def __init__(self, run_context: RunContext | None = None, cache_manager: StageCacheManager | None = None):
        self.run_context = run_context or build_legacy_run_context()
        self.cache_manager = cache_manager or StageCacheManager(policy=self.run_context.cache_policy)
        self.input_path = self.run_context.raw_dir / "raw_topology.graphml"
        self.output_graph_path = self.run_context.interim_dir / "metric_topology.graphml"
        self.output_tensor_path = self.run_context.interim_dir / "apsp_distance_matrix.npy"
        self.output_bundle_path = self.run_context.interim_dir / "network_distance_bundle.npz"
        self.output_mapping_path = self.run_context.interim_dir / "node_index_mapping.json"
        self.output_poi_registry_path = self.run_context.interim_dir / "poi_registry.json"
        self.output_business_registry_path = self.run_context.interim_dir / "business_context_registry.json"
        self.output_asset_registry_path = self.run_context.interim_dir / "asset_input_registry.json"

        # TD-004 — pull the SG/MY border latitude (and friction multiplier)
        # from settings. Unset latitude means no border in this deployment,
        # so the friction loop short-circuits and edges are never penalized.
        self.BORDER_LATITUDE = config.Hyperparameters.BORDER_LATITUDE
        self.friction_multiplier = config.Hyperparameters.BORDER_FRICTION_MULTIPLIER
        self.metric_crs = self.run_context.metric_crs
        self.distance_backend = str(getattr(self.run_context, "distance_backend", config.Runtime.DISTANCE_BACKEND))
        self.cache_key: str | None = None
        self.cache_hit = False
        self.apsp_block_rows = 0
        self.source_count = 0
        self.poi_count = 0
        self.landmark_count = 0
        self.port_count = 0
        self.bundle_size_bytes = 0
        self.poi_registry_builder = PoiRegistryBuilder(run_context=self.run_context, cache_manager=self.cache_manager)
        self.business_registry_builder = BusinessContextRegistryBuilder(run_context=self.run_context)
        self.asset_registry_builder = AssetInputRegistryBuilder(run_context=self.run_context)

    def _cache_inputs(self) -> dict:
        return {
            "city": self.run_context.city_name,
            "raw_graph": fingerprint_file(self.input_path),
            "metric_crs": self.metric_crs,
            "friction_multiplier": self.friction_multiplier,
            "distance_semantics": "energy_friction",
            "packages": safe_package_versions(["osmnx", "scipy", "numpy"]),
        }

    def _resolve_dense_block_rows(self, num_nodes: int) -> int:
        if num_nodes <= 0:
            return 1
        preflight = collect_machine_preflight(self.run_context.root_dir)
        available_ram_bytes = int(
            max(1.0, preflight["memory"]["available_gb"] - config.Runtime.APSP_MEMORY_RESERVE_GB) * (1024 ** 3)
        )
        scratch_free_bytes = int(preflight["scratch_disk"]["free_gb"] * (1024 ** 3))
        if scratch_free_bytes < (num_nodes * num_nodes * 4):
            raise RuntimeError("Insufficient scratch disk free space for APSP memmap output.")

        target_bytes = min(
            int(config.Runtime.APSP_BLOCK_TARGET_MB * 1024 * 1024),
            max(4 * 1024 * 1024, available_ram_bytes // 3),
        )
        rows = max(1, target_bytes // max(4 * num_nodes, 1))
        return max(1, min(num_nodes, rows))

    def _resolve_sparse_block_rows(self, num_nodes: int, source_count: int) -> int:
        if num_nodes <= 0 or source_count <= 0:
            return 1
        target_bytes = int(config.Runtime.APSP_BLOCK_TARGET_MB * 1024 * 1024)
        rows = max(1, target_bytes // max(4 * num_nodes, 1))
        return max(1, min(source_count, rows))

    def _materialize_metric_graph(self):
        logger.info("Loading macro-topology for metric projection...")
        graph = ox.load_graphml(self.input_path)
        cache_inputs = self._cache_inputs()
        cache_entry = self.cache_manager.entry("metric_projection", cache_inputs)
        self.cache_key = cache_entry.cache_key

        if self.cache_manager.is_hit(cache_entry, ["metric_topology.graphml", "node_index_mapping.json"]):
            logger.info("Metric projection cache hit. Reusing projected graph and node mapping.")
            self.cache_hit = True
            self.cache_manager.materialize_into_run(
                cache_entry,
                files={
                    "metric_topology.graphml": self.output_graph_path,
                    "node_index_mapping.json": self.output_mapping_path,
                },
            )
            metric_graph = ox.load_graphml(self.output_graph_path)
            with open(self.output_mapping_path, "r", encoding="utf-8") as file_obj:
                node_to_idx = {str(key): int(value) for key, value in json.load(file_obj).items()}
            return graph, metric_graph, node_to_idx

        target_crs = self.metric_crs
        logger.info("Projecting trans-national graph to metric CRS: %s", target_crs)
        metric_graph = ox.project_graph(graph, to_crs=target_crs)
        metric_graph.graph["metric_crs"] = target_crs
        metric_graph.graph["base_crs"] = config.Spatial.BASE_CRS

        # TD-004 — friction is now optional. When BORDER_LATITUDE is None,
        # this is a deployment without a configured border crossing (e.g.
        # any non-SG/MY scenario), so we skip the friction multiplier
        # entirely and mark every edge as `is_border=False`.
        border_enabled = self.BORDER_LATITUDE is not None
        if border_enabled:
            logger.info(
                "Applying Geopolitical Friction (Factor: x%s, BorderLat: %s)...",
                self.friction_multiplier, self.BORDER_LATITUDE,
            )
        else:
            logger.info(
                "Geopolitical Friction disabled — REOS_BORDER_LATITUDE not set."
            )
        cross_border_count = 0
        for u, v, data in metric_graph.edges(data=True):
            u_lat = graph.nodes[u]["y"]
            v_lat = graph.nodes[v]["y"]
            is_cross_border = (
                border_enabled
                and (
                    (u_lat < self.BORDER_LATITUDE and v_lat >= self.BORDER_LATITUDE)
                    or (u_lat >= self.BORDER_LATITUDE and v_lat < self.BORDER_LATITUDE)
                )
            )
            if is_cross_border:
                original_len = float(data.get("length", 1.0))
                data["length"] = original_len * self.friction_multiplier
                data["is_border"] = True
                cross_border_count += 1
            else:
                data["is_border"] = False

            length_2d = float(data.get("length", 1.0) or 1.0)
            elev_u = float(metric_graph.nodes[u].get("elevation", graph.nodes[u].get("elevation", 0.0)) or 0.0)
            elev_v = float(metric_graph.nodes[v].get("elevation", graph.nodes[v].get("elevation", 0.0)) or 0.0)
            delta_elev = elev_v - elev_u
            length_3d = math.sqrt((length_2d ** 2) + (delta_elev ** 2))
            grade = 0.0 if length_2d <= 0.0 else delta_elev / length_2d
            # Roadmap 1.3 (Step 11) — coefficients are now config-driven
            # (`REOS_ELEVATION_PENALTY_ALPHA_UP/DOWN`,
            # `REOS_ENERGY_MULTIPLIER_MIN/MAX`). Defaults match the
            # pre-Step-11 hard-coded behaviour (15.0 / 2.0 / [0.25, 5.0])
            # so existing runs remain bit-identical when these env vars
            # are unset.
            if grade > 0.0:
                energy_multiplier = 1.0 + (config.Topology.ELEVATION_PENALTY_ALPHA_UP * grade)
            else:
                energy_multiplier = 1.0 + (config.Topology.ELEVATION_PENALTY_ALPHA_DOWN * abs(grade))
            energy_multiplier = min(
                max(energy_multiplier, config.Topology.ENERGY_MULTIPLIER_MIN),
                config.Topology.ENERGY_MULTIPLIER_MAX,
            )
            energy_weight = max(0.001, float(length_3d * energy_multiplier))

            data["length_2d_m"] = float(length_2d)
            data["length_3d_m"] = float(length_3d)
            data["grade"] = float(grade)
            data["grade_pct"] = float(grade * 100.0)
            data["energy_weight"] = float(energy_weight)
            data["energy_multiplier"] = float(energy_multiplier)

        logger.info("Friction applied to %s cross-border logistical edges.", cross_border_count)
        metric_graph.graph["distance_semantics"] = "energy_friction"
        metric_graph.graph["weight_unit"] = "relative_energy_cost"

        nodes = list(metric_graph.nodes())
        node_to_idx = {str(node_id): idx for idx, node_id in enumerate(nodes)}

        with open(self.output_mapping_path, "w", encoding="utf-8") as file_obj:
            json.dump(node_to_idx, file_obj, indent=2)

        logger.info("Saving metric topology to %s", self.output_graph_path)
        ox.save_graphml(metric_graph, filepath=self.output_graph_path)

        cache_entry.directory.mkdir(parents=True, exist_ok=True)
        ox.save_graphml(metric_graph, filepath=cache_entry.artifact_path("metric_topology.graphml"))
        with open(cache_entry.artifact_path("node_index_mapping.json"), "w", encoding="utf-8") as file_obj:
            json.dump(node_to_idx, file_obj, indent=2)
        self.cache_manager.write_manifest(
            cache_entry,
            cache_inputs=cache_inputs,
            artifacts={
                "metric_topology.graphml": cache_entry.artifact_path("metric_topology.graphml"),
                "node_index_mapping.json": cache_entry.artifact_path("node_index_mapping.json"),
            },
        )
        return graph, metric_graph, node_to_idx

    @staticmethod
    def _build_sparse_adjacency(metric_graph, node_to_idx: dict[str, int]) -> csr_matrix:
        rows: list[int] = []
        cols: list[int] = []
        weights: list[float] = []
        for u, v, data in metric_graph.edges(data=True):
            rows.append(int(node_to_idx[str(u)]))
            cols.append(int(node_to_idx[str(v)]))
            weights.append(float(data.get("energy_weight", data.get("length", 1.0))))
        num_nodes = len(node_to_idx)
        return csr_matrix((weights, (rows, cols)), shape=(num_nodes, num_nodes))

    @staticmethod
    def _unique_preserve_order(values: list[int]) -> list[int]:
        ordered: list[int] = []
        seen: set[int] = set()
        for value in values:
            safe_value = int(value)
            if safe_value in seen:
                continue
            ordered.append(safe_value)
            seen.add(safe_value)
        return ordered

    def _landmark_budget(self, num_nodes: int) -> int:
        if self.distance_backend == "dense_legacy" and num_nodes <= config.Runtime.TOPOLOGY_LEGACY_MAX_NODES:
            return num_nodes
        requested = ceil(config.Runtime.LANDMARK_FRACTION * num_nodes)
        return max(config.Runtime.LANDMARK_MIN, min(config.Runtime.LANDMARK_MAX, requested, num_nodes))

    def _select_landmarks(self, sparse_adj: csr_matrix, num_nodes: int) -> np.ndarray:
        budget = self._landmark_budget(num_nodes)
        if budget >= num_nodes:
            self.landmark_count = int(num_nodes)
            return np.arange(num_nodes, dtype=np.int64)

        logger.info("Selecting %s geodesic landmarks for witness topology...", budget)
        landmarks = [0]
        min_dist = np.asarray(
            shortest_path(
                csgraph=sparse_adj,
                directed=True,
                method="D",
                indices=np.asarray([0], dtype=np.int64),
                return_predecessors=False,
            )[0],
            dtype=np.float32,
        )
        min_dist[np.isinf(min_dist)] = np.finfo(np.float32).max / 8.0

        for _ in range(1, budget):
            next_idx = int(np.argmax(min_dist))
            landmarks.append(next_idx)
            next_row = np.asarray(
                shortest_path(
                    csgraph=sparse_adj,
                    directed=True,
                    method="D",
                    indices=np.asarray([next_idx], dtype=np.int64),
                    return_predecessors=False,
                )[0],
                dtype=np.float32,
            )
            next_row[np.isinf(next_row)] = np.finfo(np.float32).max / 8.0
            min_dist = np.minimum(min_dist, next_row)

        self.landmark_count = int(len(landmarks))
        return np.asarray(landmarks, dtype=np.int64)

    def _compute_source_rows(self, sparse_adj: csr_matrix, source_node_indices: np.ndarray, num_nodes: int) -> np.ndarray:
        if len(source_node_indices) == 0:
            return np.empty((0, num_nodes), dtype=np.float32)
        block_rows = self._resolve_sparse_block_rows(num_nodes, len(source_node_indices))
        source_to_all = np.empty((len(source_node_indices), num_nodes), dtype=np.float32)
        for start in range(0, len(source_node_indices), block_rows):
            end = min(len(source_node_indices), start + block_rows)
            source_block = np.asarray(source_node_indices[start:end], dtype=np.int64)
            distance_block = shortest_path(
                csgraph=sparse_adj,
                directed=True,
                method="D",
                indices=source_block,
                return_predecessors=False,
            )
            source_to_all[start:end] = np.asarray(distance_block, dtype=np.float32)
        return source_to_all

    def _dense_legacy_apsp(self, sparse_adj: csr_matrix, num_nodes: int) -> np.memmap:
        logger.info("Computing APSP Tensor (%sx%s) with blocked memmap writes...", num_nodes, num_nodes)
        self.apsp_block_rows = self._resolve_dense_block_rows(num_nodes)
        logger.info("APSP block rows resolved to %s.", self.apsp_block_rows)
        apsp_tensor = np.lib.format.open_memmap(
            self.output_tensor_path,
            mode="w+",
            dtype=np.float32,
            shape=(num_nodes, num_nodes),
        )
        for start in range(0, num_nodes, self.apsp_block_rows):
            end = min(num_nodes, start + self.apsp_block_rows)
            row_indices = np.arange(start, end, dtype=np.int64)
            apsp_block = shortest_path(
                csgraph=sparse_adj,
                directed=True,
                method="D",
                indices=row_indices,
                return_predecessors=False,
            )
            apsp_tensor[start:end, :] = np.asarray(apsp_block, dtype=np.float32)
            apsp_tensor.flush()
        if self.output_bundle_path.exists():
            self.output_bundle_path.unlink()
        return apsp_tensor

    def _materialize_sparse_bundle(self, metric_graph, sparse_adj: csr_matrix, num_nodes: int, poi_payload: dict[str, object], node_to_idx: dict[str, int]) -> Path:
        primary_node_indices = self._unique_preserve_order(
            [node_to_idx[str(raw_node)] for raw_node in dict(poi_payload.get("parcel_nodes", {})).keys() if str(raw_node) in node_to_idx]
        )
        secondary_node_indices = self._unique_preserve_order(
            [node_to_idx[str(raw_node)] for raw_node in dict(poi_payload.get("secondary_nodes", {})).keys() if str(raw_node) in node_to_idx]
        )
        port_node_indices = self._unique_preserve_order(
            [node_to_idx[str(raw_node)] for raw_node in list(poi_payload.get("port_nodes", [])) if str(raw_node) in node_to_idx]
        )
        poi_node_indices = self._unique_preserve_order(
            [node_to_idx[str(raw_node)] for raw_node in list(poi_payload.get("poi_node_ids", [])) if str(raw_node) in node_to_idx]
        )
        landmark_node_indices = self._select_landmarks(sparse_adj, num_nodes)

        source_roles: list[str] = []
        anchor_source_indices = self._resolve_anchor_source_indices(metric_graph=metric_graph, node_to_idx=node_to_idx)
        ordered_sources = self._unique_preserve_order(poi_node_indices + landmark_node_indices.tolist() + anchor_source_indices)
        source_node_indices = np.asarray(ordered_sources, dtype=np.int64)
        primary_set = set(primary_node_indices)
        secondary_set = set(secondary_node_indices)
        port_set = set(port_node_indices)
        landmark_set = set(int(value) for value in landmark_node_indices.tolist())
        anchor_set = set(int(value) for value in anchor_source_indices)
        for source_idx in ordered_sources:
            role_parts: list[str] = []
            if source_idx in primary_set:
                role_parts.append("primary")
            if source_idx in secondary_set:
                role_parts.append("secondary")
            if source_idx in port_set:
                role_parts.append("port")
            if source_idx in landmark_set:
                role_parts.append("landmark")
            if source_idx in anchor_set:
                role_parts.append("anchor")
            source_roles.append("|".join(role_parts) if role_parts else "source")

        source_to_all = self._compute_source_rows(sparse_adj, source_node_indices, num_nodes)
        write_distance_bundle(
            self.output_bundle_path,
            source_node_indices=source_node_indices,
            source_roles=source_roles,
            source_to_all_m=source_to_all,
            landmark_node_indices=landmark_node_indices,
            poi_node_indices=poi_node_indices,
            port_node_indices=port_node_indices,
            # The distance_bundle exposes domain-neutral primary/secondary
            # node buckets; here they carry the two dominant parcel signals.
            primary_node_indices=primary_node_indices,
            secondary_node_indices=secondary_node_indices,
            metadata={
                "distance_semantics": "energy_friction",
                "weight_unit": "relative_energy_cost",
                "metric_crs": self.metric_crs,
            },
        )
        if self.output_tensor_path.exists():
            self.output_tensor_path.unlink()
        self.source_count = int(len(source_node_indices))
        self.poi_count = int(len(poi_node_indices))
        self.port_count = int(len(port_node_indices))
        self.landmark_count = int(len(landmark_node_indices))
        self.bundle_size_bytes = int(self.output_bundle_path.stat().st_size)
        return self.output_bundle_path

    def _resolve_anchor_source_indices(self, *, metric_graph, node_to_idx: dict[str, int]) -> list[int]:
        resolved: list[int] = []
        if self.run_context.anchor_site is not None:
            lat, lon = self.run_context.anchor_site
            transformer = Transformer.from_crs(config.Spatial.BASE_CRS, self.metric_crs, always_xy=True)
            metric_x, metric_y = transformer.transform(float(lon), float(lat))
            snapped = ox.nearest_nodes(metric_graph, X=[metric_x], Y=[metric_y])
            snapped_value = snapped[0] if isinstance(snapped, (list, tuple, np.ndarray)) else snapped
            raw_node_id = str(snapped_value)
            if raw_node_id in node_to_idx:
                resolved.append(int(node_to_idx[raw_node_id]))
        if self.run_context.anchor_poi_id:
            safe_anchor_poi = str(self.run_context.anchor_poi_id)
            if safe_anchor_poi in node_to_idx:
                resolved.append(int(node_to_idx[safe_anchor_poi]))
        return self._unique_preserve_order(resolved)

    def execute(self):
        """Project the graph and materialize the selected distance backend."""

        self.run_context.create_dirs()
        _, metric_graph, node_to_idx = self._materialize_metric_graph()
        sparse_adj = self._build_sparse_adjacency(metric_graph, node_to_idx)
        num_nodes = len(node_to_idx)

        poi_payload = self.poi_registry_builder.execute(graph=metric_graph)
        self.business_registry_builder.execute()
        self.asset_registry_builder.execute()
        self.poi_count = int(len(poi_payload.get("poi_node_ids", [])))
        self.port_count = int(len(poi_payload.get("port_nodes", [])))

        if self.distance_backend == "dense_legacy":
            tensor = self._dense_legacy_apsp(sparse_adj, num_nodes)
            self.source_count = int(num_nodes)
            self.bundle_size_bytes = int(self.output_tensor_path.stat().st_size) if self.output_tensor_path.exists() else 0
            logger.info("Phase 1 (Dense APSP legacy) completed successfully.")
            return tensor

        bundle_path = self._materialize_sparse_bundle(metric_graph, sparse_adj, num_nodes, poi_payload, node_to_idx)
        logger.info(
            "Phase 1 (Sparse MSSP) completed successfully. Sources=%s | POIs=%s | Landmarks=%s | Bundle=%s bytes",
            self.source_count,
            self.poi_count,
            self.landmark_count,
            self.bundle_size_bytes,
        )
        return bundle_path
