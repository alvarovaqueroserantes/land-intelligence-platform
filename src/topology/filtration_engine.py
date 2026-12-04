"""
Gravity-Anchored Topological Data Analysis Engine.
Author: Lead AI Solutions Architect
Description:
Executes True TDA (Topological Data Analysis) over metric spaces warped by port gravity.
Enforces Triangle Inequality via Floyd-Warshall and calculates dynamic thresholds 
to extract mathematically rigorous persistent cocycles (logistical voids).
"""
from __future__ import annotations

import json
import numpy as np
import osmnx as ox
from pyproj import Transformer
from ripser import ripser
import torch

from src.config.acceleration import get_acceleration_profile, resolve_chunk_rows, synchronize, to_device_tensor
from src.config.logger import get_logger
from src.config.runtime import RunContext, build_legacy_run_context
from src.config.settings import config
from src.spatial_metric.distance_bundle import DistanceBundle, load_distance_bundle
from src.spatial_metric.poi_registry import load_poi_registry
from src.topology.persistence_analyzer import TopologicalPersistenceAnalyzer

logger = get_logger("FiltrationEngine")


class WitnessTopologyEngine:
    def __init__(
        self,
        run_context: RunContext | None = None,
        anchor_poi_id: str | None = None,
        anchor_site: tuple[float, float] | None = None,
    ):
        self.run_context = run_context or build_legacy_run_context()
        self.anchor_poi_id = anchor_poi_id
        self.anchor_site = anchor_site
        self.tensor_path = self.run_context.interim_dir / "apsp_distance_matrix.npy"
        self.bundle_path = self.run_context.interim_dir / "network_distance_bundle.npz"
        self.poi_registry_path = self.run_context.interim_dir / "poi_registry.json"
        self.mapping_path = self.run_context.interim_dir / "node_index_mapping.json"
        self.graph_path = self.run_context.interim_dir / "metric_topology.graphml"
        self.output_insights_path = self.run_context.processed_dir / "topological_insights.json"

        self.apsp_tensor = None
        self.distance_bundle: DistanceBundle | None = None
        self.poi_registry: dict[str, object] = {}
        self.node_to_idx: dict[str, int] = {}
        self.idx_to_node: dict[int, str] = {}
        self.graph_metric = None

        self.metric_crs = self.run_context.metric_crs
        self.base_crs = config.Spatial.BASE_CRS
        self.macro_region = config.Spatial.REGION_NAME
        self.gravity_weight = config.Hyperparameters.PORT_GRAVITY_WEIGHT
        self.topology_mode = self.run_context.topology_mode
        self.distance_backend = self.run_context.distance_backend
        self.acceleration_profile = get_acceleration_profile()
        self.execution_backend = self.acceleration_profile.to_metadata()
        self.execution_backend["topology_mode"] = self.topology_mode
        self.execution_backend["distance_backend"] = self.distance_backend
        self.execution_backend["landmark_count"] = 0
        if self.anchor_site or self.anchor_poi_id:
            self.execution_backend["execution_mode"] = "anchored_expansion"

    def _resolve_graph_node_key(self, raw_node_id: str | int) -> str | int:
        """Resolve a node identifier against graphml-loaded node key types."""
        if raw_node_id in self.graph_metric.nodes:
            return raw_node_id
        safe_node = str(raw_node_id)
        if safe_node in self.graph_metric.nodes:
            return safe_node
        if safe_node.lstrip("-").isdigit():
            candidate = int(safe_node)
            if candidate in self.graph_metric.nodes:
                return candidate
        raise KeyError(str(raw_node_id))

    def _load_structures(self) -> None:
        logger.info("Loading mathematical structures into memory...")
        with open(self.mapping_path, "r", encoding="utf-8") as file_obj:
            self.node_to_idx = {str(key): int(value) for key, value in json.load(file_obj).items()}
        self.idx_to_node = {value: key for key, value in self.node_to_idx.items()}
        self.graph_metric = ox.load_graphml(self.graph_path)
        self.poi_registry = load_poi_registry(self.poi_registry_path) if self.poi_registry_path.exists() else {}
        if self.distance_backend == "dense_legacy":
            self.apsp_tensor = np.load(self.tensor_path, mmap_mode="r")
        else:
            self.distance_bundle = load_distance_bundle(self.bundle_path)
            self.execution_backend["landmark_count"] = int(len(self.distance_bundle.landmark_node_indices))

    def _detect_port_indices(self) -> list[int]:
        logger.info("Resolving Port/Gas-grid nodes from canonical POI registry...")
        port_indices = []
        for raw_node_id in self.poi_registry.get("port_nodes", []):
            safe_node = str(raw_node_id)
            if safe_node in self.node_to_idx:
                port_indices.append(int(self.node_to_idx[safe_node]))
        return sorted(set(port_indices))

    def _compute_dense_legacy(self, port_indices: list[int]) -> dict | None:
        num_nodes = int(self.apsp_tensor.shape[0])
        logger.info("Executing dense legacy topology on %s nodes...", num_nodes)
        
        if not port_indices:
            deformed_tensor = np.asarray(self.apsp_tensor, dtype=np.float32)
        else:
            if self.acceleration_profile.enabled:
                row_chunk_size = resolve_chunk_rows(
                    self.acceleration_profile,
                    num_columns=num_nodes,
                    dtype=torch.float32,
                    buffers_per_row=3,
                    min_rows=32,
                    max_rows=num_nodes,
                )
            else:
                row_chunk_size = min(256, num_nodes)

            dist_to_ports = np.asarray(self.apsp_tensor[:, port_indices], dtype=np.float32)
            min_dist_to_port = np.min(dist_to_ports, axis=1)
            max_dist = float(np.max(min_dist_to_port))
            if max_dist == 0.0:
                deformed_tensor = np.asarray(self.apsp_tensor, dtype=np.float32)
            else:
                gravity_vector = self.gravity_weight * (1.0 - (min_dist_to_port / max_dist))
                deformed_tensor = np.empty((num_nodes, num_nodes), dtype=np.float32)
                for start in range(0, num_nodes, row_chunk_size):
                    end = min(num_nodes, start + row_chunk_size)
                    factor = 1.0 + gravity_vector[start:end, None] + gravity_vector[None, :]
                    deformed_tensor[start:end] = np.asarray(self.apsp_tensor[start:end], dtype=np.float32) * factor
                self.execution_backend["tda_chunk_rows"] = int(row_chunk_size)

        # --- TRUE TDA LOGIC INJECTION ---
        analyzer = TopologicalPersistenceAnalyzer(noise_threshold_percentile=90.0)
        
        # 1. Enforce strict metric space via Floyd-Warshall correction
        strict_metric_matrix = analyzer.enforce_metric_space(deformed_tensor)
        
        # 2. Calculate dynamic threshold to prevent RAM combinatorial explosion
        dynamic_thresh = analyzer.calculate_dynamic_threshold(strict_metric_matrix)

        # 3. Execute Ripser with exact thresholds and cocycle generation
        ripser_results = ripser(
            strict_metric_matrix, 
            distance_matrix=True, 
            maxdim=1, 
            thresh=dynamic_thresh, 
            do_cocycles=True
        )

        diagrams = ripser_results.get("dgms", [])
        cocycles = ripser_results.get("cocycles", [])

        if len(diagrams) > 1 and len(cocycles) > 1:
            ranked_voids = analyzer.filter_and_rank_cocycles(diagrams[1], cocycles[1])
        else:
            ranked_voids = []

        if not ranked_voids:
            return None
            
        dominant_void = ranked_voids[0]
        dominant_void["boundary_landmark_indices"] = list(dominant_void["boundary_nodes"])
        return dominant_void

    def _apply_gravity_to_landmarks(self, port_indices: list[int]) -> np.ndarray:
        if self.distance_bundle is None:
            return np.empty((0, 0), dtype=np.float32)

        base_landmark_tensor = self.distance_bundle.landmark_to_landmark()
        if not port_indices:
            self.execution_backend["tda_gravity_backend"] = "no_ports_identity"
            return base_landmark_tensor

        landmark_to_ports = self.distance_bundle.landmark_to_ports(port_indices)
        if landmark_to_ports.size == 0:
            self.execution_backend["tda_gravity_backend"] = "no_ports_identity"
            return base_landmark_tensor

        min_dist_to_port = np.min(landmark_to_ports, axis=1)
        max_dist = float(np.max(min_dist_to_port))
        if max_dist == 0.0:
            self.execution_backend["tda_gravity_backend"] = "landmark_identity"
            return base_landmark_tensor

        if self.acceleration_profile.enabled:
            try:
                landmark_tensor = to_device_tensor(base_landmark_tensor, self.acceleration_profile, dtype=torch.float32)
                port_tensor = to_device_tensor(landmark_to_ports, self.acceleration_profile, dtype=torch.float32)
                min_dist_gpu = port_tensor.min(dim=1).values
                gravity_vector = (self.gravity_weight * (1.0 - (min_dist_gpu / float(max_dist)))).to(torch.float32)
                gravity_matrix = 1.0 + gravity_vector.unsqueeze(1) + gravity_vector.unsqueeze(0)
                warped = landmark_tensor * gravity_matrix
                synchronize(self.acceleration_profile)
                self.execution_backend["tda_gravity_backend"] = "cuda_landmark"
                return warped.detach().cpu().numpy()
            except RuntimeError as exc:
                logger.warning("CUDA landmark deformation failed. Falling back to CPU path. Error: %s", exc)

        gravity_vector = self.gravity_weight * (1.0 - (min_dist_to_port / max_dist))
        gravity_matrix = 1.0 + gravity_vector[:, None] + gravity_vector[None, :]
        self.execution_backend["tda_gravity_backend"] = "numpy_landmark"
        return (base_landmark_tensor * gravity_matrix).astype(np.float32, copy=False)

    def _compute_landmark_witness(self, port_indices: list[int]) -> dict | None:
        if self.distance_bundle is None:
            return None

        landmark_indices = np.asarray(self.distance_bundle.landmark_node_indices, dtype=np.int64)
        if len(landmark_indices) == 0:
            logger.warning("Sparse bundle contains no landmarks; witness topology cannot run.")
            return None

        landmark_to_all = self.distance_bundle.landmark_to_all()
        witness_distances = np.asarray(landmark_to_all.T, dtype=np.float32)
        nearest_landmarks = np.argmin(witness_distances, axis=1).astype(np.int64)
        warped_landmark_tensor = self._apply_gravity_to_landmarks(port_indices)

        logger.info(
            "Executing landmark witness filtration on %s landmarks derived from %s nodes...",
            len(landmark_indices),
            self.distance_bundle.node_count,
        )
        
        # --- TRUE TDA LOGIC INJECTION ---
        analyzer = TopologicalPersistenceAnalyzer(noise_threshold_percentile=90.0)
        
        # 1. Correct the metric space
        strict_metric_matrix = analyzer.enforce_metric_space(warped_landmark_tensor)
        
        # 2. Dynamic threshold calculation
        dynamic_thresh = analyzer.calculate_dynamic_threshold(strict_metric_matrix)

        # 3. Ripser execution
        ripser_results = ripser(
            strict_metric_matrix, 
            distance_matrix=True, 
            maxdim=1, 
            thresh=dynamic_thresh, 
            do_cocycles=True
        )

        diagrams = ripser_results.get("dgms", [])
        cocycles = ripser_results.get("cocycles", [])

        if len(diagrams) > 1 and len(cocycles) > 1:
            ranked_voids = analyzer.filter_and_rank_cocycles(
                diagrams[1],
                cocycles[1],
                node_index_lookup=landmark_indices.tolist(),
            )
        else:
            ranked_voids = []

        if not ranked_voids:
            logger.warning(
                "Witness filtration returned no usable cocycle boundaries. "
                "Falling back to a landmark-medoid anchor."
            )
            if strict_metric_matrix.size == 0:
                return None
                
            # Use the strict_metric_matrix for the fallback to ensure precision
            medoid_local_idx = int(np.argmin(np.mean(strict_metric_matrix, axis=1)))
            fallback_boundary_size = int(min(12, len(landmark_indices)))
            fallback_boundary_local = np.argsort(strict_metric_matrix[medoid_local_idx])[-fallback_boundary_size:]
            fallback_boundary_global = landmark_indices[fallback_boundary_local].astype(np.int64).tolist()
            
            dominant_void = {
                "rank": 1,
                "warped_birth_m": 0.0,
                "warped_death_m": float(np.max(strict_metric_matrix[medoid_local_idx, fallback_boundary_local])),
                "persistence_snr": 0.0,
                "boundary_nodes": fallback_boundary_global,
                "boundary_landmark_indices": fallback_boundary_local.astype(np.int64).tolist(),
                "selection_mode": "landmark_medoid_fallback",
            }
            dominant_void["landmark_indices"] = landmark_indices.tolist()
            dominant_void["nearest_landmarks"] = nearest_landmarks.tolist()
            dominant_void["witness_distances_shape"] = list(witness_distances.shape)
            self.execution_backend["landmark_count"] = int(len(landmark_indices))
            self.execution_backend["topology_selection_mode"] = "landmark_medoid_fallback"
            return dominant_void

        dominant_void = ranked_voids[0]
        dominant_void["boundary_landmark_indices"] = [
            int(np.where(landmark_indices == global_idx)[0][0]) for global_idx in dominant_void["boundary_nodes"]
        ]
        dominant_void["landmark_indices"] = landmark_indices.tolist()
        dominant_void["nearest_landmarks"] = nearest_landmarks.tolist()
        dominant_void["witness_distances_shape"] = list(witness_distances.shape)
        self.execution_backend["landmark_count"] = int(len(landmark_indices))
        self.execution_backend["topology_selection_mode"] = "persistent_h1"
        return dominant_void

    def _compute_persistent_homology(self) -> dict | None:
        port_indices = self._detect_port_indices()
        if self.distance_backend == "dense_legacy":
            num_nodes = int(self.apsp_tensor.shape[0])
            if self.topology_mode == "dense_legacy" and num_nodes <= config.Runtime.TOPOLOGY_LEGACY_MAX_NODES:
                return self._compute_dense_legacy(port_indices)
            return self._compute_landmark_witness(port_indices) if self.distance_bundle is not None else self._compute_dense_legacy(port_indices)
        return self._compute_landmark_witness(port_indices)

    def _extract_sparse_centroid(self, dominant_void: dict) -> dict:
        boundary_indices = np.asarray([int(value) for value in dominant_void["boundary_nodes"]], dtype=np.int64)
        logger.info("Mapping primary logistical void from sparse landmarks (Boundary size: %s nodes)...", len(boundary_indices))
        sub_tensor = self.distance_bundle.subset(boundary_indices, boundary_indices)
        diameter_m = float(np.max(sub_tensor))
        radius_m = diameter_m / 2.0

        landmark_indices = np.asarray(self.distance_bundle.landmark_node_indices, dtype=np.int64)
        distances_to_boundary = self.distance_bundle.subset(landmark_indices, boundary_indices)
        max_distances = np.max(distances_to_boundary, axis=1)
        centroid_idx = int(landmark_indices[int(np.argmin(max_distances))])
        nearest_node_id = self.idx_to_node[centroid_idx]
        graph_node_key = self._resolve_graph_node_key(nearest_node_id)

        transformer = Transformer.from_crs(self.metric_crs, self.base_crs, always_xy=True)
        node_data = self.graph_metric.nodes[graph_node_key]
        utm_x, utm_y = float(node_data["x"]), float(node_data["y"])
        lon, lat = transformer.transform(utm_x, utm_y)

        return {
            "macro_region": self.macro_region,
            "metric_crs": self.metric_crs,
            "base_crs": self.base_crs,
            "topological_void_persistence_meters": diameter_m,
            "topological_void_diameter_m": diameter_m,
            "topological_void_radius_m": radius_m,
            "recommended_anchor_node_id": str(nearest_node_id),
            "recommended_utm_x": utm_x,
            "recommended_utm_y": utm_y,
            "recommended_wgs84_lat": float(lat),
            "recommended_wgs84_lon": float(lon),
            "business_insight": (
                "Gravity-Anchored Topology reveals a structural supply void linked to export infrastructure. "
                "Deploying the Master Plant here maximizes capture with logistics-aware reach."
            ),
            "accelerator": self.execution_backend,
        }

    def _extract_dense_centroid(self, dominant_void: dict) -> dict:
        boundary_indices = [int(value) for value in dominant_void["boundary_nodes"]]
        logger.info("Mapping primary logistical void (Boundary size: %s nodes)...", len(boundary_indices))

        sub_tensor = np.asarray(self.apsp_tensor[np.ix_(boundary_indices, boundary_indices)], dtype=np.float32)
        diameter_m = float(np.max(sub_tensor))
        radius_m = diameter_m / 2.0

        distances_to_boundary = np.asarray(self.apsp_tensor[:, boundary_indices], dtype=np.float32)
        max_distances = np.max(distances_to_boundary, axis=1)
        centroid_idx = int(np.argmin(max_distances))
        nearest_node_id = self.idx_to_node[centroid_idx]
        graph_node_key = self._resolve_graph_node_key(nearest_node_id)

        transformer = Transformer.from_crs(self.metric_crs, self.base_crs, always_xy=True)
        node_data = self.graph_metric.nodes[graph_node_key]
        utm_x, utm_y = float(node_data["x"]), float(node_data["y"])
        lon, lat = transformer.transform(utm_x, utm_y)

        return {
            "macro_region": self.macro_region,
            "metric_crs": self.metric_crs,
            "base_crs": self.base_crs,
            "topological_void_persistence_meters": diameter_m,
            "topological_void_diameter_m": diameter_m,
            "topological_void_radius_m": radius_m,
            "recommended_anchor_node_id": str(nearest_node_id),
            "recommended_utm_x": utm_x,
            "recommended_utm_y": utm_y,
            "recommended_wgs84_lat": float(lat),
            "recommended_wgs84_lon": float(lon),
            "business_insight": (
                "Gravity-Anchored Topology reveals a structural supply void linked to export infrastructure. "
                "Deploying the Master Plant here maximizes capture with logistics-aware reach."
            ),
            "accelerator": self.execution_backend,
        }

    def _extract_geometric_centroid(self, dominant_void: dict) -> dict:
        if self.distance_backend == "dense_legacy":
            return self._extract_dense_centroid(dominant_void)
        return self._extract_sparse_centroid(dominant_void)

    def _resolve_anchor_node_id(self) -> str | None:
        if not self.anchor_poi_id:
            return None
        named_sites = self.poi_registry.get("named_sites", [])
        for site in named_sites:
            if site.get("source_id") == self.anchor_poi_id or site.get("node_id") == self.anchor_poi_id:
                return str(site["node_id"])
        if self.anchor_poi_id in self.node_to_idx:
            return self.anchor_poi_id
        return None

    def _resolve_anchor_node_from_site(self) -> str | None:
        if not self.anchor_site:
            return None
        lat, lon = self.anchor_site
        transformer = Transformer.from_crs(self.base_crs, self.metric_crs, always_xy=True)
        metric_x, metric_y = transformer.transform(float(lon), float(lat))
        snapped = ox.nearest_nodes(self.graph_metric, X=[metric_x], Y=[metric_y])
        snapped_value = snapped[0] if hasattr(snapped, "__len__") and not isinstance(snapped, str) else snapped
        return str(snapped_value)

    def execute(self) -> None:
        logger.info("Initializing topology stage with acceleration profile: %s", self.acceleration_profile.summary())
        self._load_structures()

        anchor_node_id = None
        if self.anchor_site:
            anchor_node_id = self._resolve_anchor_node_from_site()
        elif self.anchor_poi_id:
            anchor_node_id = self._resolve_anchor_node_id()

        if anchor_node_id:
            if self.anchor_site:
                logger.info(
                    "Bypassing TDA discovery. Forcing anchor to provided anchor site: lat=%s lon=%s",
                    self.anchor_site[0],
                    self.anchor_site[1],
                )
            else:
                logger.info("Bypassing TDA discovery. Forcing anchor to provided POI ID: %s", self.anchor_poi_id)
            graph_node_key = self._resolve_graph_node_key(anchor_node_id)
            transformer = Transformer.from_crs(self.metric_crs, self.base_crs, always_xy=True)
            node_data = self.graph_metric.nodes[graph_node_key]
            utm_x, utm_y = float(node_data["x"]), float(node_data["y"])
            lon, lat = transformer.transform(utm_x, utm_y)
            insights = {
                "macro_region": self.macro_region,
                "metric_crs": self.metric_crs,
                "base_crs": self.base_crs,
                "topological_void_persistence_meters": 0.0,
                "topological_void_diameter_m": 0.0,
                "topological_void_radius_m": 0.0,
                "recommended_anchor_node_id": str(anchor_node_id),
                "recommended_utm_x": utm_x,
                "recommended_utm_y": utm_y,
                "recommended_wgs84_lat": float(lat),
                "recommended_wgs84_lon": float(lon),
                "anchor_input_wgs84_lat": float(self.anchor_site[0]) if self.anchor_site else None,
                "anchor_input_wgs84_lon": float(self.anchor_site[1]) if self.anchor_site else None,
                "business_insight": (
                    "TDA Homology discovery bypassed. "
                    "Master Plant location deterministically forced via Anchored Expansion paradigm."
                ),
                "accelerator": self.execution_backend,
            }
            void_data = True
        else:
            void_data = self._compute_persistent_homology()
            if void_data:
                insights = self._extract_geometric_centroid(void_data)

        if void_data:
            logger.info("Optimal Anchor Site Selected: Node %s", insights["recommended_anchor_node_id"])

            # Surface elevation source attribution so the frontend can show real vs synthetic badge
            # GraphML serialises dict graph-attrs as strings — parse back if needed.
            source_counts: dict = {}
            if self.graph_metric is not None:
                raw = self.graph_metric.graph.get("elevation_sources", {})
                if isinstance(raw, str):
                    try:
                        import ast
                        source_counts = ast.literal_eval(raw)
                    except Exception:
                        source_counts = {}
                elif isinstance(raw, dict):
                    source_counts = raw
            real_count = source_counts.get("local_dem", 0) + source_counts.get("open_topo_data", 0)

            # TensorProjector does not copy elevation_sources to metric_topology.graphml,
            # so real_count is 0 even after a successful SRTM run. Fall back to the
            # authoritative meta file written by GraphExtractor._save_persisted_elevation_cache.
            if real_count == 0:
                try:
                    meta_path = (
                        config.Paths.CACHE_DIR / "elevation"
                        / f"{self.run_context.city_slug}.meta.json"
                    )
                    if meta_path.exists():
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        src = meta.get("source", "unknown")
                        if src in ("open_topo_data", "local_dem"):
                            node_count = len(self.graph_metric.nodes) if self.graph_metric else 0
                            source_counts = {src: node_count}
                            real_count = node_count
                            logger.info(
                                "Elevation source resolved from cache meta file: %s (%s nodes)",
                                src, node_count,
                            )
                except Exception as exc:
                    logger.warning("Could not read elevation cache meta file: %s", exc)

            insights["elevation_data_source"] = "real" if real_count > 0 else "synthetic"
            insights["elevation_source_counts"] = source_counts

            logger.info("Saving topological insights to %s...", self.output_insights_path)
            with open(self.output_insights_path, "w", encoding="utf-8") as file_obj:
                json.dump(insights, file_obj, indent=4)
            logger.info("Phase 3.1 (Gravity-Anchored Topology) completed successfully.")
        else:
            logger.error("Filtration failed to extract insights.")


if __name__ == "__main__":
    WitnessTopologyEngine().execute()
