"""3D physical pipeline router using energy-aware shortest paths and trench CAPEX."""
from __future__ import annotations

import networkx as nx
from src.config.logger import get_logger

logger = get_logger("PipelineRouter")

class LandPipelineRouter:
    def __init__(self, graph: nx.MultiDiGraph):
        self.graph = graph
        # Average trenching & servicing-corridor construction cost (EUR/km)
        self.TRENCHING_COST_PER_KM = 120_000.0

    def _resolve_graph_node_id(self, raw_node_id: str | int) -> str | int:
        candidates = [raw_node_id, str(raw_node_id)]
        try:
            candidates.append(int(raw_node_id))
        except (TypeError, ValueError):
            pass
        for candidate in candidates:
            if candidate in self.graph:
                return candidate
        raise KeyError(f"Graph node {raw_node_id!r} is missing from the projected topology.")

    def route_to_gateway(self, hub_node_id: str, gateway_node_id: str) -> dict:
        """
        Routes the physical pipeline along the road network.
        Returns the exact geometry, 3D length and projected CAPEX.
        """
        if not gateway_node_id:
            logger.warning(f"Gateway node {gateway_node_id} not valid in graph. Pipeline routing aborted.")
            return {
                "has_pipeline": False,
                "pipeline_length_km": 0.0,
                "pipeline_capex_eur": 0.0,
                "route_nodes": [],
                "routing_mode": "unresolved_gateway",
                "failure_reason": "missing_gateway_node_id",
            }
        
        try:
            resolved_hub = self._resolve_graph_node_id(hub_node_id)
            resolved_gateway = self._resolve_graph_node_id(gateway_node_id)
            route = nx.shortest_path(self.graph, source=resolved_hub, target=resolved_gateway, weight="energy_weight")

            total_3d_length_m = 0.0
            total_capex_eur = 0.0
            for i in range(len(route) - 1):
                u = route[i]
                v = route[i + 1]
                edge_payload = self.graph.get_edge_data(u, v)
                if not edge_payload:
                    continue
                edge_data = edge_payload[next(iter(edge_payload.keys()))]
                length_2d = float(edge_data.get("length_2d_m", edge_data.get("length", 1.0)) or 1.0)
                length_3d = float(edge_data.get("length_3d_m", length_2d) or length_2d)
                grade = abs(float(edge_data.get("grade", 0.0) or 0.0))
                trenching_multiplier = 1.0 + (15.0 * (grade ** 2))
                total_3d_length_m += length_3d
                total_capex_eur += (length_3d / 1000.0) * self.TRENCHING_COST_PER_KM * trenching_multiplier

            length_km = total_3d_length_m / 1000.0

            logger.info(f"3D servicing corridor routed successfully: {length_km:.2f} km. Estimated CAPEX: €{total_capex_eur:,.2f}")

            return {
                "has_pipeline": True,
                "pipeline_length_km": float(length_km),
                "pipeline_capex_eur": float(total_capex_eur),
                "route_nodes": [str(node_id) for node_id in route],
                "routing_mode": "energy_weight_shortest_path",
                "failure_reason": None,
            }
        except nx.NetworkXNoPath:
            logger.warning(f"No physical path found between Hub {hub_node_id} and Gateway {gateway_node_id}.")
            return {
                "has_pipeline": False,
                "pipeline_length_km": 0.0,
                "pipeline_capex_eur": 0.0,
                "route_nodes": [],
                "routing_mode": "energy_weight_shortest_path",
                "failure_reason": "no_path",
            }
        except KeyError as exc:
            logger.warning("Pipeline routing failed because a graph node could not be resolved. Error: %s", exc)
            return {
                "has_pipeline": False,
                "pipeline_length_km": 0.0,
                "pipeline_capex_eur": 0.0,
                "route_nodes": [],
                "routing_mode": "energy_weight_shortest_path",
                "failure_reason": "unresolved_graph_node",
            }
