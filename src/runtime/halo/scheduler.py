"""Halo DAG builders for current Platform workflows."""
from __future__ import annotations

from src.runtime.halo.dag import HaloDAG, HaloNode
from src.runtime.halo.resource_model import ResourceRequirement


def build_pipeline_dag(*, include_landintel: bool = False, include_tribunal: bool = False) -> HaloDAG:
    nodes = [
        HaloNode("site_preview", "Site preview", resource=ResourceRequirement("cpu")),
        HaloNode("graph_extraction", "OSM graph extraction", dependencies=("site_preview",), resource=ResourceRequirement("io")),
        HaloNode("metric_projection", "Metric tensor projection", dependencies=("graph_extraction",), resource=ResourceRequirement("cpu")),
        HaloNode("topology", "Witness topology", dependencies=("metric_projection",), resource=ResourceRequirement("cpu")),
        HaloNode("gnn_dataset", "GNN dataset build", dependencies=("metric_projection",), resource=ResourceRequirement("cpu")),
        HaloNode("gnn_inference", "GATv2 inference", dependencies=("gnn_dataset",), resource=ResourceRequirement("gpu")),
        HaloNode("alns", "ALNS optimization", dependencies=("topology", "gnn_inference"), resource=ResourceRequirement("cpu")),
        HaloNode("business_case", "Business projection", dependencies=("alns",), resource=ResourceRequirement("cpu")),
        HaloNode("monte_carlo", "Monte Carlo sensitivity", dependencies=("business_case",), resource=ResourceRequirement("cpu")),
        HaloNode("dashboard_materialization", "Dashboard read model", dependencies=("monte_carlo",), resource=ResourceRequirement("cpu")),
    ]
    if include_landintel:
        nodes.extend(
            [
                HaloNode("landintel_maps_sweep", "LandIntel maps sweep", dependencies=("site_preview",), resource=ResourceRequirement("io")),
                HaloNode("candidate_registry", "Candidate registry staging", dependencies=("landintel_maps_sweep",), resource=ResourceRequirement("llm")),
                HaloNode("approved_candidate_promotion", "Approved candidate promotion", dependencies=("candidate_registry",), resource=ResourceRequirement("cpu")),
            ]
        )
    if include_tribunal:
        nodes.append(HaloNode("tribunal", "LangGraph investment tribunal", dependencies=("dashboard_materialization",), resource=ResourceRequirement("llm")))
    return HaloDAG(nodes)

