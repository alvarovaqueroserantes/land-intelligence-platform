"""
Advanced Topological Persistence Analyzer (True TDA).
Author: Lead AI Solutions Architect
Description: 
Enforces strict metric space properties (Triangle Inequality) on warped manifolds 
using Floyd-Warshall/Shortest-Path corrections. Processes raw Vietoris-Rips filtration 
barcodes, calculating dynamic thresholds and Signal-to-Noise Ratio (SNR) for H1 features 
to identify macro-logistical voids with absolute mathematical certainty.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import shortest_path
from src.config.logger import get_logger

logger = get_logger("PersistenceAnalyzer")


class TopologicalPersistenceAnalyzer:
    def __init__(self, noise_threshold_percentile: float = 90.0):
        self.noise_threshold = noise_threshold_percentile

    def enforce_metric_space(self, distance_matrix: np.ndarray) -> np.ndarray:
        """
        Forces a warped distance matrix to strictly comply with the Triangle Inequality.
        Ripser requires a strict metric space to compute cocycles correctly.
        We use All-Pairs Shortest Path (Floyd-Warshall/Dijkstra) to correct any metric violations
        introduced by the gravity/port-warping equations.
        """
        logger.info("Enforcing strict triangle inequality on the warped manifold via Floyd-Warshall...")

        # SciPy's Floyd-Warshall path requires a dense, C-contiguous matrix.
        working = np.ascontiguousarray(distance_matrix, dtype=np.float64)
        np.fill_diagonal(working, 0.0)

        # shortest_path computes the minimum bounding metric space.
        # directed=False ensures the metric remains symmetric.
        corrected_matrix = shortest_path(csgraph=working, directed=False, method="FW")

        # Ensure exact symmetry to satisfy Ripser's internal checks.
        corrected_matrix = (corrected_matrix + corrected_matrix.T) / 2.0
        corrected_matrix = np.ascontiguousarray(corrected_matrix, dtype=np.float32)
        np.fill_diagonal(corrected_matrix, 0.0)

        # Ripser cannot work with infinities; disconnected pairs are clipped to a large finite penalty.
        finite_mask = np.isfinite(corrected_matrix)
        finite_positive = corrected_matrix[finite_mask & (corrected_matrix > 0)]
        if finite_positive.size > 0:
            disconnection_penalty = float(np.max(finite_positive) * 1.05)
            corrected_matrix = np.where(finite_mask, corrected_matrix, disconnection_penalty).astype(np.float32, copy=False)
            np.fill_diagonal(corrected_matrix, 0.0)

        return corrected_matrix

    def calculate_dynamic_threshold(self, distance_matrix: np.ndarray) -> float:
        """
        Calculates a dynamic filtration threshold based on the variance of the distances.
        This prevents Ripser from building a massive, memory-crashing simplex while 
        ensuring macro-voids are captured.
        """
        # Filter out zero-distances (diagonals) for statistical accuracy
        non_zero_dists = distance_matrix[np.isfinite(distance_matrix) & (distance_matrix > 0)]
        if len(non_zero_dists) == 0:
            return 50000.0  # Safe fallback

        mean_dist = np.mean(non_zero_dists)
        std_dist = np.std(non_zero_dists)
        
        # Threshold = Mean + 1.5 * StdDev (captures >90% of connectivity without combinatorial explosion)
        dynamic_thresh = float(mean_dist + 1.5 * std_dist)
        logger.info(f"Calculated dynamic Ripser threshold: {dynamic_thresh:.2f} (Mean: {mean_dist:.2f}, Std: {std_dist:.2f})")
        
        return dynamic_thresh

    def filter_and_rank_cocycles(
        self,
        h1_diagram: np.ndarray,
        h1_cocycles: list,
        *,
        node_index_lookup: list[int] | None = None,
    ) -> list:
        """Ranks valid topological voids based on Signal-to-Noise Ratio (SNR)."""
        if len(h1_diagram) == 0:
            logger.warning("Empty H1 diagram. No topological voids to analyze.")
            return []

        logger.info(f"Analyzing {len(h1_diagram)} cyclical features in the corrected manifold...")
        persistences = h1_diagram[:, 1] - h1_diagram[:, 0]
        
        valid_persistences = persistences[np.isfinite(persistences)]
        if len(valid_persistences) == 0:
            return []

        p_threshold = np.percentile(valid_persistences, self.noise_threshold)
        logger.info(f"Calculated mathematical noise threshold: {p_threshold:.2f} warped units")

        ranked_voids = []
        for idx, (birth, death) in enumerate(h1_diagram):
            if not np.isfinite(death):
                continue
            persistence = death - birth
            if persistence < p_threshold:
                continue

            snr = persistence / (birth + 1e-9)

            # Extract physical boundaries (cocycles)
            if idx >= len(h1_cocycles):
                continue
            cocycle = h1_cocycles[idx]
            if cocycle is None or len(cocycle) == 0:
                continue

            involved_nodes = set()
            for edge in cocycle:
                if len(edge) < 2:
                    continue
                first = int(edge[0])
                second = int(edge[1])
                
                # Apply index mapping if provided
                if node_index_lookup is not None:
                    if (
                        first < 0
                        or second < 0
                        or first >= len(node_index_lookup)
                        or second >= len(node_index_lookup)
                    ):
                        continue
                    first = int(node_index_lookup[first])
                    second = int(node_index_lookup[second])
                    
                involved_nodes.add(first)
                involved_nodes.add(second)

            if not involved_nodes:
                continue
            
            ranked_voids.append({
                "rank": 0,
                "warped_birth_m": float(birth),
                "warped_death_m": float(death),
                "persistence_snr": float(snr),
                "boundary_nodes": list(involved_nodes)
            })

        ranked_voids = sorted(ranked_voids, key=lambda x: x["persistence_snr"], reverse=True)
        for rank, void in enumerate(ranked_voids):
            void["rank"] = rank + 1

        logger.info(f"Isolated {len(ranked_voids)} gravity-anchored macro-voids with valid boundaries.")
        return ranked_voids
