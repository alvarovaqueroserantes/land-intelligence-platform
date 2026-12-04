"""
ALNS-based Strategic Multi-Phase Land Portfolio Selector.
Author: Lead AI Solutions Architect
Description:
Converges the Topological Void and GNN Scores into a multi-period land
acquisition + development Master Plan. The objective is land-development
return: it weighs catalyst proximity, rezoning uplift, price/m², FAR
realisation, and absorption rate within the Stochastic Risk Engine.

NOTE: the numeric ALNS operators / acceptance / objective harness are the
faithful engine re-pointed at land inputs. Land carries no carbon economics,
so the objective weighs land-development return only (revenue, opex, servicing
savings, gateway readiness) and there is no carbon-credit / ETS term. The
interface labels and input semantics are land-domain end to end.
"""
from __future__ import annotations

import json
import math
import random
from copy import deepcopy
from typing import Any

import numpy as np
import osmnx as ox
import torch
from pyproj import Transformer

from src.business_case.assumptions import load_business_case_assumptions, load_dcf_defaults
from src.business_case.capex_resolver import resolve_facility_capex, use_variable_capex_enabled
from src.business_case.ci_score import estimate_development_incentive
from src.business_case.infrastructure_context import build_facility_business_context
from src.business_case.sez import assess_point
from src.config.acceleration import get_acceleration_profile
from src.config.logger import get_logger
from src.config.runtime import RunContext, build_legacy_run_context
from src.config.settings import config, read_json_file
from src.heuristics.alns_solver import ALNSOperators
from src.heuristics.monte_carlo_engine import StochasticRiskEngine
from src.spatial_metric.distance_bundle import DistanceBundle, load_distance_bundle
from src.spatial_metric.poi_registry import load_poi_registry

logger = get_logger("SiteSelectorALNS")


class ALNSSiteSelector:
    def __init__(
        self,
        run_context: RunContext | None = None,
        num_facilities: int = 5,
        coverage_radius_m: float = 15000.0,
        anchor_site: tuple[float, float] | None = None,
        anchor_poi_id: str | None = None,
    ):
        self.run_context = run_context or build_legacy_run_context()
        self.num_facilities = num_facilities
        self.coverage_radius = coverage_radius_m
        self.anchor_site = anchor_site
        self.anchor_poi_id = anchor_poi_id
        self.anchored_mode = anchor_site is not None or anchor_poi_id is not None

        self.tda_path = self.run_context.processed_dir / "topological_insights.json"
        self.gnn_path = self.run_context.processed_dir / "node_financial_scores.pt"
        self.bundle_path = self.run_context.interim_dir / "network_distance_bundle.npz"
        self.apsp_path = self.run_context.interim_dir / "apsp_distance_matrix.npy"
        self.mapping_path = self.run_context.interim_dir / "node_index_mapping.json"
        self.graph_path = self.run_context.interim_dir / "metric_topology.graphml"
        self.poi_registry_path = self.run_context.interim_dir / "poi_registry.json"
        self.business_registry_path = self.run_context.interim_dir / "business_context_registry.json"
        self.output_path = self.run_context.processed_dir / "site_selection_master_plan.json"

        # Financial Temporality — externalised via config/dcf_defaults.json
        _dcf_cfg = load_dcf_defaults()
        self.WACC = float(_dcf_cfg.get("wacc_pct", 0.08))
        self.PROJECT_LIFESPAN = int(_dcf_cfg.get("project_lifespan_years", 20))
        self.PHASE_YEARS = list(_dcf_cfg.get("phase_years", [0, 2, 4]))
        
        # Risk Management Engine Integration
        self.risk_engine = StochasticRiskEngine(
            samples=config.Runtime.ALNS_RAR_SAMPLES,
            risk_aversion_alpha=config.Runtime.ALNS_RAR_ALPHA,
        )

        self.distance_backend = self.run_context.distance_backend
        self.distance_bundle: DistanceBundle | None = None
        self.distance_matrix = None
        self.poi_registry: dict[str, object] = {}
        self.node_to_idx: dict[str, int] = {}
        self.idx_to_node: dict[int, str] = {}
        self.graph_metric = None
        self.gnn_scores = None
        self.tda_seed_node = None
        self.tda_seed_candidate_index = None
        self.port_indices_array = np.array([], dtype=np.int64)
        
        self.named_sites: list[dict[str, Any]] = []
        self.named_sites_by_node: dict[str, list[dict[str, Any]]] = {}
        self.facility_business_context_cache: dict[int, dict[str, Any]] = {}
        self.business_registry: dict[str, Any] = {}
        self.assumptions = load_business_case_assumptions()
        self.pricing_context: dict[str, Any] = {}
        self.ci_defaults: dict[str, Any] = {}
        self.anchor_metadata: dict[str, Any] | None = None
        self.anchor_node_id: str | None = None

        self.metric_crs = self.run_context.metric_crs
        self.base_crs = config.Spatial.BASE_CRS
        self.metric_to_wgs84 = Transformer.from_crs(self.metric_crs, self.base_crs, always_xy=True)
        self.wgs84_to_metric = Transformer.from_crs(self.base_crs, self.metric_crs, always_xy=True)
        self.acceleration_profile = get_acceleration_profile()
        self.execution_backend = self.acceleration_profile.to_metadata()
        self.execution_backend["distance_backend"] = self.distance_backend
        self.execution_backend["alns_objective_backend"] = "huff_gravity_multiperiod"
        if self.anchored_mode:
            self.execution_backend["execution_mode"] = "anchored_expansion"

        self.candidate_pool_global = np.array([], dtype=np.int64)
        self.candidate_scores = np.array([], dtype=np.float32)
        self.poi_site_indices = np.array([], dtype=np.int64)
        self.poi_primary_vector = np.array([], dtype=np.float32)
        self.poi_secondary_vector = np.array([], dtype=np.float32)
        self.poi_total_site_vector = np.array([], dtype=np.float32)
        self.candidate_to_poi_matrix = np.empty((0, 0), dtype=np.float32)
        self.candidate_to_hub_vector = np.array([], dtype=np.float32)
        self.hub_to_ports_vector = np.array([], dtype=np.float32)

        # Revenue / transport defaults — externalised via config/dcf_defaults.json
        self.SITE_VALUE_REV_PER_TON = float(_dcf_cfg.get("site_value_revenue_eur_per_ton", 150.0))
        self.TRANSPORT_COST_KM = float(_dcf_cfg.get("transport_cost_eur_per_km", 0.15))
        # Diffuse access multiplier (W10 aggregated multi-parcel basins) — config-driven.
        self.TRANSPORT_COST_KM_DIFFUSE = float(
            _dcf_cfg.get("transport_cost_eur_per_km_diffuse", self.TRANSPORT_COST_KM * 2.5)
        )
        _capex_cfg = load_business_case_assumptions().get("capex", {})
        self.CAPEX_MASTER = float(_capex_cfg.get("master_hub_eur", 12_000_000.0))
        self.CAPEX_SATELLITE = float(_capex_cfg.get("satellite_eur", 1_500_000.0))
        self.TRENCHING_COST_PER_KM = float(_capex_cfg.get("trenching_per_km_eur", 80_000.0))

    def _resolve_graph_node_id(self, raw_node_id: str):
        candidates = [raw_node_id, str(raw_node_id)]
        try: candidates.append(int(raw_node_id))
        except (TypeError, ValueError): pass
        for candidate in candidates:
            if candidate in self.graph_metric.nodes: return candidate
        raise KeyError(f"Graph node {raw_node_id!r} is missing from the projected topology.")

    def _load_tda_seed(self) -> int:
        with open(self.tda_path, "r", encoding="utf-8") as file_obj:
            tda_data = json.load(file_obj)
        tda_node = str(tda_data.get("recommended_anchor_node_id", tda_data.get("recommended_plant_node_id", "0")))
        if tda_node not in self.node_to_idx: return 0
        return int(self.node_to_idx[tda_node])

    def _anchor_metadata_from_node(
        self,
        raw_node_id: str,
        *,
        input_lat: float | None = None,
        input_lon: float | None = None,
        anchor_mode: str,
    ) -> dict[str, Any]:
        global_idx = int(self.node_to_idx[raw_node_id])
        _, snapped_lat, snapped_lon = self._global_index_to_wgs84(global_idx)
        display_context = self._resolve_display_context(raw_node_id, snapped_lat, snapped_lon)
        metadata = {
            "execution_mode": "anchored_expansion",
            "anchor_mode": anchor_mode,
            "node_id": raw_node_id,
            "input_wgs84_lat": float(input_lat) if input_lat is not None else float(snapped_lat),
            "input_wgs84_lon": float(input_lon) if input_lon is not None else float(snapped_lon),
            "snapped_wgs84_lat": float(snapped_lat),
            "snapped_wgs84_lon": float(snapped_lon),
            "display_name": display_context["display_name"],
            "site_context_label": display_context["site_context_label"],
            "nearest_named_site_name": display_context["nearest_named_site_name"],
            "nearest_named_site_category": display_context["nearest_named_site_category"],
            "distance_to_named_site_km": display_context["distance_to_named_site_km"],
        }
        return metadata

    def _resolve_anchor_seed_from_site(self) -> int:
        if self.anchor_site is None:
            raise KeyError("Anchor site coordinates were not provided.")
        lat, lon = self.anchor_site
        metric_x, metric_y = self.wgs84_to_metric.transform(float(lon), float(lat))
        snapped = ox.nearest_nodes(self.graph_metric, X=[metric_x], Y=[metric_y])
        snapped_value = snapped[0] if hasattr(snapped, "__len__") and not isinstance(snapped, str) else snapped
        raw_node_id = str(snapped_value)
        if raw_node_id not in self.node_to_idx:
            raise KeyError(f"Anchor site snapped to unknown node {raw_node_id!r}.")
        self.anchor_node_id = raw_node_id
        self.anchor_metadata = self._anchor_metadata_from_node(
            raw_node_id,
            input_lat=float(lat),
            input_lon=float(lon),
            anchor_mode="anchor_site",
        )
        logger.info(
            "Anchored mode: snapped requested anchor site lat=%s lon=%s to node %s.",
            lat,
            lon,
            raw_node_id,
        )
        return int(self.node_to_idx[raw_node_id])

    def _resolve_anchor_seed_from_poi(self) -> int:
        if not self.anchor_poi_id:
            raise KeyError("Anchor POI ID was not provided.")
        named_sites = self.poi_registry.get("named_sites", [])
        for site in named_sites:
            if site.get("source_id") == self.anchor_poi_id or site.get("node_id") == self.anchor_poi_id:
                raw_node_id = str(site.get("node_id", ""))
                if raw_node_id in self.node_to_idx:
                    self.anchor_node_id = raw_node_id
                    self.anchor_metadata = self._anchor_metadata_from_node(
                        raw_node_id,
                        input_lat=float(site.get("wgs84_lat", 0.0) or 0.0),
                        input_lon=float(site.get("wgs84_lon", 0.0) or 0.0),
                        anchor_mode="anchor_poi_id",
                    )
                    self.anchor_metadata["anchor_poi_id"] = self.anchor_poi_id
                    logger.info("Anchored mode: using requested anchor POI ID %s (Node %s).", self.anchor_poi_id, raw_node_id)
                    return int(self.node_to_idx[raw_node_id])

        if self.anchor_poi_id in self.node_to_idx:
            self.anchor_node_id = self.anchor_poi_id
            self.anchor_metadata = self._anchor_metadata_from_node(
                self.anchor_poi_id,
                anchor_mode="anchor_poi_id",
            )
            self.anchor_metadata["anchor_poi_id"] = self.anchor_poi_id
            logger.info("Anchored mode: using requested anchor Node ID %s directly.", self.anchor_poi_id)
            return int(self.node_to_idx[self.anchor_poi_id])

        raise KeyError(f"Anchor POI ID {self.anchor_poi_id} could not be resolved against POI Registry.")

    def _resolve_anchor_seed(self) -> int:
        # Operator-supplied POI id takes precedence over coordinate-based snap:
        # `--anchor-poi-id` expresses explicit intent ("anchor on *this* mill"),
        # whereas `--anchor-site` is a hint that may snap to a different node
        # depending on the road graph. If POI resolution fails, fall back to
        # the coordinate-based path.
        if self.anchor_poi_id:
            try:
                return self._resolve_anchor_seed_from_poi()
            except KeyError as exc:
                if self.anchor_site is None:
                    raise
                logger.warning(
                    "Anchor POI ID %s did not resolve (%s); falling back to "
                    "coordinate-based snap.",
                    self.anchor_poi_id,
                    exc,
                )
        if self.anchor_site is not None:
            return self._resolve_anchor_seed_from_site()
        return self._load_tda_seed()

    def _haversine_km(self, lat_a: float, lon_a: float, lat_b: float, lon_b: float) -> float:
        radius_km = 6371.0088
        d_lat = math.radians(lat_b - lat_a)
        d_lon = math.radians(lon_b - lon_a)
        a = math.sin(d_lat / 2.0) ** 2 + math.cos(math.radians(lat_a)) * math.cos(math.radians(lat_b)) * math.sin(d_lon / 2.0) ** 2
        return 2.0 * radius_km * math.asin(math.sqrt(a))

    def _resolve_display_context(self, raw_node_id: str, lat: float, lon: float) -> dict[str, Any]:
        exact_matches = [site for site in self.named_sites if str(site.get("node_id", "")) == str(raw_node_id)]
        if exact_matches:
            # When multiple named sites collide on the same snapped node, prefer
            # (1) the site explicitly marked is_anchor, (2) the site whose source_id
            # matches the operator-supplied anchor_poi_id, (3) the first hit.
            primary = next(
                (site for site in exact_matches if site.get("is_anchor")),
                None,
            ) or next(
                (
                    site for site in exact_matches
                    if self.anchor_poi_id and str(site.get("source_id", "")) == str(self.anchor_poi_id)
                ),
                None,
            ) or exact_matches[0]
            return {
                "display_name": str(primary.get("name", f"Node {raw_node_id}")),
                "site_context_label": str(primary.get("name", f"Node {raw_node_id}")),
                "nearest_named_site_name": str(primary.get("name", f"Node {raw_node_id}")),
                "nearest_named_site_category": str(primary.get("category", "unknown")),
                "distance_to_named_site_km": 0.0,
            }

        nearest_distance_km = float("inf")
        nearest_site = None
        for site in self.named_sites:
            site_lat = float(site.get("wgs84_lat", 0.0))
            site_lon = float(site.get("wgs84_lon", 0.0))
            distance_km = self._haversine_km(lat, lon, site_lat, site_lon)
            if distance_km < nearest_distance_km:
                nearest_distance_km = distance_km
                nearest_site = site

        if nearest_site is None:
            return {
                "display_name": f"Node {raw_node_id}",
                "site_context_label": f"Node {raw_node_id}",
                "nearest_named_site_name": None,
                "nearest_named_site_category": None,
                "distance_to_named_site_km": None,
            }
        nearest_name = str(nearest_site.get("name", f"Node {raw_node_id}"))
        prefix = "Near" if nearest_distance_km > 0.05 else "At"
        return {
            "display_name": nearest_name,
            "site_context_label": f"{prefix} {nearest_name}",
            "nearest_named_site_name": nearest_name,
            "nearest_named_site_category": str(nearest_site.get("category", "unknown")),
            "distance_to_named_site_km": float(nearest_distance_km),
        }

    def _global_index_to_wgs84(self, global_idx: int) -> tuple[str, float, float]:
        raw_node_id = self.idx_to_node[int(global_idx)]
        node_data = self.graph_metric.nodes[self._resolve_graph_node_id(raw_node_id)]
        utm_x, utm_y = float(node_data["x"]), float(node_data["y"])
        lon, lat = self.metric_to_wgs84.transform(utm_x, utm_y)
        return str(raw_node_id), float(lat), float(lon)

    def _facility_business_context(self, global_idx: int) -> dict[str, Any]:
        safe_idx = int(global_idx)
        if safe_idx in self.facility_business_context_cache: return self.facility_business_context_cache[safe_idx]
        raw_node_id, lat, lon = self._global_index_to_wgs84(safe_idx)
        location_context = self._resolve_display_context(raw_node_id, lat, lon)
        sez_context = assess_point(lat, lon)
        infra_context = build_facility_business_context(lat, lon, bbox=self.run_context.resolved_bbox)
        payload = {"node_id": raw_node_id, "wgs84_lat": float(lat), "wgs84_lon": float(lon), **location_context, **sez_context, **infra_context}
        self.facility_business_context_cache[safe_idx] = payload
        return payload

    def _resolve_nearest_energy_gateway_node_id(self, lat: float, lon: float) -> str | None:
        energy_assets = [
            asset
            for asset in self.business_registry.get("energy_assets", [])
            if str(asset.get("asset_type", "")).strip().lower() == "energy_gateway"
        ]
        if not energy_assets:
            return None
        best_asset: dict[str, Any] | None = None
        best_distance = float("inf")
        for asset in energy_assets:
            asset_lat = float(asset.get("lat", 0.0) or 0.0)
            asset_lon = float(asset.get("lon", 0.0) or 0.0)
            distance_km = self._haversine_km(lat, lon, asset_lat, asset_lon)
            if distance_km < best_distance:
                best_distance = distance_km
                best_asset = asset
        if best_asset is None:
            return None
        metric_x, metric_y = self.wgs84_to_metric.transform(float(best_asset["lon"]), float(best_asset["lat"]))
        snapped = ox.nearest_nodes(self.graph_metric, X=[metric_x], Y=[metric_y])
        snapped_value = snapped[0] if isinstance(snapped, (list, tuple, np.ndarray)) else snapped
        return str(snapped_value)

    def _energy_heat_offset_pct(self, distance_km: float | None) -> float:
        if distance_km is None: return 0.0
        return float(0.35 * math.exp(-max(float(distance_km), 0.0) / 8.0))

    def _gateway_bonus_per_ton(self, distance_km: float | None) -> float:
        if distance_km is None: return 0.0
        return float(8.0 * math.exp(-max(float(distance_km), 0.0) / 12.0))

    def _prepare_agnostic_candidate_pool(self) -> None:
        node_feature_matrix = np.zeros((len(self.node_to_idx), 2), dtype=np.float32)
        for raw_node_id, value in self.poi_registry.get("parcel_nodes", {}).items():
            if raw_node_id in self.node_to_idx: node_feature_matrix[int(self.node_to_idx[raw_node_id]), 0] = float(value)
        for raw_node_id, value in self.poi_registry.get("secondary_nodes", {}).items():
            if raw_node_id in self.node_to_idx: node_feature_matrix[int(self.node_to_idx[raw_node_id]), 1] = float(value)
        total_site_vector = node_feature_matrix.sum(axis=1, dtype=np.float32)
        ports = {int(self.node_to_idx[str(n)]) for n in self.poi_registry.get("port_nodes", []) if str(n) in self.node_to_idx}
        self.port_indices_array = np.asarray(sorted(ports), dtype=np.int64)

        if self.distance_backend == "dense_legacy":
            self.distance_matrix = np.load(self.apsp_path, mmap_mode="r")
            self.candidate_pool_global = np.arange(len(self.node_to_idx), dtype=np.int64)
            primary_indices = [i for i, v in enumerate(node_feature_matrix[:, 0]) if v > 0]
            secondary_indices = [i for i, v in enumerate(node_feature_matrix[:, 1]) if v > 0]
            self.poi_site_indices = np.unique(primary_indices + secondary_indices).astype(np.int64)
            self.candidate_to_poi_matrix = np.asarray(self.distance_matrix[:, self.poi_site_indices], dtype=np.float32)
            self.candidate_to_hub_vector = np.asarray(self.distance_matrix[:, self.tda_seed_node], dtype=np.float32)
            if len(self.port_indices_array) > 0:
                self.hub_to_ports_vector = np.asarray(self.distance_matrix[self.tda_seed_node, self.port_indices_array], dtype=np.float32)
            else:
                self.hub_to_ports_vector = np.empty(0, dtype=np.float32)
        else:
            self.distance_bundle = load_distance_bundle(self.bundle_path)
            site_indices = np.concatenate([np.asarray(self.distance_bundle.primary_node_indices, dtype=np.int64), np.asarray(self.distance_bundle.secondary_node_indices, dtype=np.int64)])
            self.candidate_pool_global = self.distance_bundle.candidate_pool([int(self.tda_seed_node)])
            self.poi_site_indices = np.unique(site_indices)
            self.candidate_to_poi_matrix = np.asarray(self.distance_bundle.subset(self.candidate_pool_global, self.poi_site_indices), dtype=np.float32)
            self.candidate_to_hub_vector = np.asarray(self.distance_bundle.subset(self.candidate_pool_global, np.asarray([self.tda_seed_node], dtype=np.int64)).reshape(-1), dtype=np.float32)
            if len(self.port_indices_array) > 0:
                self.hub_to_ports_vector = np.asarray(self.distance_bundle.subset(np.asarray([self.tda_seed_node], dtype=np.int64), self.port_indices_array).reshape(-1), dtype=np.float32)
            else:
                self.hub_to_ports_vector = np.empty(0, dtype=np.float32)

        self.candidate_lookup = {int(global_idx): pos for pos, global_idx in enumerate(self.candidate_pool_global.tolist())}
        self.tda_seed_candidate_index = int(self.candidate_lookup[int(self.tda_seed_node)])
        self.candidate_scores = np.asarray(self.gnn_scores[self.candidate_pool_global], dtype=np.float32)
        self.poi_primary_vector = np.asarray(node_feature_matrix[self.poi_site_indices, 0], dtype=np.float32)
        self.poi_secondary_vector = np.asarray(node_feature_matrix[self.poi_site_indices, 1], dtype=np.float32)
        self.poi_total_site_vector = np.asarray(total_site_vector[self.poi_site_indices], dtype=np.float32)

    def _load_dependencies(self):
        logger.info("Loading mathematical models and financial structures...")
        with open(self.mapping_path, "r", encoding="utf-8") as file_obj:
            self.node_to_idx = {str(key): int(value) for key, value in json.load(file_obj).items()}
        self.idx_to_node = {value: key for key, value in self.node_to_idx.items()}
        self.graph_metric = ox.load_graphml(self.graph_path)
        self.poi_registry = load_poi_registry(self.poi_registry_path) if self.poi_registry_path.exists() else {}
        self.business_registry = read_json_file(self.business_registry_path, default={})
        self.pricing_context = dict(self.business_registry.get("pricing_context", {}))
        self.ci_defaults = dict(self.business_registry.get("ci_defaults", {}))
        self.named_sites = list(self.poi_registry.get("named_sites", []))
        self.tda_seed_node = self._resolve_anchor_seed()

        gnn_data = torch.load(self.gnn_path, weights_only=False)
        self.gnn_scores = gnn_data["financial_scores"].detach().cpu().numpy().astype(np.float32).flatten()
        self._prepare_agnostic_candidate_pool()

    def _normalize_candidate_phases(self, candidate_solution: list[int] | list[list[int]]) -> list[list[int]]:
        if not candidate_solution:
            return [[int(self.tda_seed_candidate_index)], [], []]

        first = candidate_solution[0]
        if isinstance(first, (list, tuple, np.ndarray)):
            candidate_phases = [list(phase) for phase in candidate_solution]  # type: ignore[arg-type]
        else:
            flat = [int(value) for value in candidate_solution]  # type: ignore[arg-type]
            non_hub = [value for value in flat if int(value) != int(self.tda_seed_candidate_index)]
            candidate_phases = [[int(self.tda_seed_candidate_index)], [], []]
            for idx, node in enumerate(non_hub):
                target_phase = min(2, 1 + (idx % 2))
                candidate_phases[target_phase].append(int(node))

        while len(candidate_phases) < 3:
            candidate_phases.append([])

        return candidate_phases

    def _objective_function(self, candidate_phases: list[list[int]]) -> tuple[float, dict]:
        """
        Evaluates Multi-Phase land deployment (2D matrix) using Net Present Value (NPV).
        Land carries no carbon economics: the objective weighs land-development return only
        (revenue, opex, servicing savings, gateway readiness) with no carbon-credit term.
        """
        hub_idx = int(self.tda_seed_candidate_index)
        
        candidate_phases = self._normalize_candidate_phases(candidate_phases)  # type: ignore[arg-type]

        # 1. Topology Normalization
        cleaned_phases = []
        seen = set()
        hub_found = False
        for p_idx, phase in enumerate(candidate_phases):
            clean_p = []
            for n in phase:
                n_int = int(n)
                if n_int == hub_idx and not hub_found:
                    hub_found = True
                    if p_idx == 0 and n_int not in seen:
                        clean_p.append(n_int)
                        seen.add(n_int)
                elif n_int != hub_idx and n_int not in seen:
                    clean_p.append(n_int)
                    seen.add(n_int)
            cleaned_phases.append(clean_p)
            
        if not hub_found or hub_idx not in cleaned_phases[0]:
            for p in cleaned_phases:
                if hub_idx in p: p.remove(hub_idx)
            cleaned_phases[0].insert(0, hub_idx)
            seen.add(hub_idx)

        capture_breakdown: list[dict[str, Any]] = []
        active_centers: list[int] = []

        npv_capex = 0.0
        npv_revenue = 0.0
        npv_opex = 0.0
        npv_heat_savings = 0.0
        npv_gateway_bonus = 0.0

        total_primary_acc = 0.0
        total_secondary_acc = 0.0
        spoke_transport_cost_acc = 0.0
        spoke_transport_ton_km_acc = 0.0

        dist_to_port_km = float(np.min(self.hub_to_ports_vector)) / 1000.0 if len(self.hub_to_ports_vector) > 0 else 50.0
        heat_price = float(self.pricing_context.get("heat_sales_price_eur_mwh", 18.0) or 18.0)
        base_tax_rate = float(self.pricing_context.get("corporate_tax_rate_pct", self.assumptions.get("fiscality", {}).get("base_corporate_tax_rate", 0.17)) or 0.17)
        sez_tax_rate = float(self.assumptions.get("fiscality", {}).get("sez_tax_rate", base_tax_rate) or base_tax_rate)
        optimal_mix = config.Hyperparameters.TARGET_C_N_RATIO / 100.0 if hasattr(config, "Hyperparameters") else 0.3
        hub_context = self._facility_business_context(int(self.candidate_pool_global[hub_idx]))
        pipeline_capex = 0.0
        huff_lambda = 2.0
        huff_cutoff_km = float(self.coverage_radius / 1000.0) * 1.5

        # 3. Dynamic Cash Flow & Carbon Discounting Loop
        for phase_idx, phase_nodes in enumerate(cleaned_phases):
            if not phase_nodes and not active_centers:
                continue
            
            year = self.PHASE_YEARS[phase_idx] if phase_idx < len(self.PHASE_YEARS) else self.PHASE_YEARS[-1]
            # Skip empty future phases when computing operational window so that the last
            # ACTIVE phase correctly receives credit through PROJECT_LIFESPAN, not just until
            # the next calendar phase slot.  Without this, Phase 2 with Phase 3 empty
            # only earns 2 years of revenue instead of 18, making Phase 3 look unattractive
            # and trapping the solver in a 2-phase local optimum.
            next_year = self.PROJECT_LIFESPAN
            for next_p in range(phase_idx + 1, len(cleaned_phases)):
                if cleaned_phases[next_p]:
                    next_year = self.PHASE_YEARS[next_p] if next_p < len(self.PHASE_YEARS) else self.PROJECT_LIFESPAN
                    break
            years_active = next_year - year
            if years_active <= 0: continue
            
            annuity_factor = (1 - (1 + self.WACC) ** -years_active) / self.WACC
            discount_factor = 1 / ((1 + self.WACC) ** year)
            
            phase_capex = 0.0

            for center_idx in phase_nodes:
                center_idx = int(center_idx)
                global_idx = int(self.candidate_pool_global[center_idx])
                f_ctx = self._facility_business_context(global_idx)
                if center_idx == hub_idx:
                    hub_context = f_ctx
                
                is_hub = center_idx == hub_idx
                # W7 — Variable CAPEX via supplier-tier resolver (feature-gated).
                # When `objective_toggles.use_variable_capex` is false (default),
                # the legacy master/satellite constants drive ALNS behaviour byte-
                # identically. When true, the resolver maps facility throughput
                # onto a tier from config/capex_supplier_tiers.json.
                gateway_distance_km = f_ctx.get("distance_to_energy_gateway_km")
                pipeline_capex_for_facility = 0.0
                if is_hub and gateway_distance_km is not None:
                    pipeline_capex_for_facility = float(gateway_distance_km) * self.TRENCHING_COST_PER_KM

                if use_variable_capex_enabled():
                    # Throughput proxy: use total asset context if available.
                    # Per-facility post-Huff throughput is not known yet at CAPEX
                    # assignment time, so we use a heuristic (master ~ hub capacity
                    # estimate, satellite ~ 25 % of master).
                    proxy_throughput = float(
                        f_ctx.get("local_site_scale_per_year", 0.0)
                        or (90_000 if is_hub else 25_000)
                    )
                    tier_detail = resolve_facility_capex(
                        facility_ctx=f_ctx,
                        throughput_annual=proxy_throughput,
                        is_hub=is_hub,
                        pipeline_capex_eur=pipeline_capex_for_facility,
                    )
                    facility_capex_eur = float(tier_detail["capex_eur"])
                    phase_capex += facility_capex_eur
                    # Stamp the tier choice onto f_ctx so the per-facility cash
                    # flow stage (W8) can read it back without re-running the
                    # resolver.
                    f_ctx["capex_tier_detail"] = tier_detail
                else:
                    if is_hub:
                        phase_capex += self.CAPEX_MASTER
                        if pipeline_capex_for_facility:
                            pipeline_capex = pipeline_capex_for_facility
                            phase_capex += pipeline_capex
                    else:
                        phase_capex += self.CAPEX_SATELLITE
                if center_idx not in active_centers:
                    active_centers.append(center_idx)
            
            npv_capex += phase_capex * discount_factor

            if not active_centers:
                continue

            active_center_array = np.asarray(active_centers, dtype=np.int64)
            distance_units = np.asarray(self.candidate_to_poi_matrix[active_center_array, :], dtype=np.float32)
            distance_km = np.clip(distance_units / 1000.0, 0.1, None)
            facility_type_bias = np.asarray(
                [1.2 if int(center_idx) == hub_idx else 1.0 for center_idx in active_centers],
                dtype=np.float32,
            )[:, None]
            gnn_score_bias = (
                1.0
                + 0.3 * np.clip(np.asarray(self.candidate_scores[active_center_array], dtype=np.float32), 0.0, 1.0)
            )[:, None]
            attractiveness = facility_type_bias * gnn_score_bias
            with np.errstate(divide="ignore", invalid="ignore"):
                weights = attractiveness / np.power(distance_km, huff_lambda)
            weights = np.where(distance_km <= huff_cutoff_km, weights, 0.0)
            weight_sum = weights.sum(axis=0, dtype=np.float32)
            shares = np.divide(
                weights,
                weight_sum,
                out=np.zeros_like(weights, dtype=np.float32),
                where=weight_sum > 0.0,
            )

            annual_revenue = 0.0
            annual_opex = 0.0
            annual_heat_sav = 0.0
            annual_gw_bonus = 0.0
            annual_transport_ton_km = 0.0
            annual_export_ton_km = 0.0
            annual_weighted_heat_offset = 0.0
            capture_breakdown = []
            total_primary_acc = 0.0
            total_secondary_acc = 0.0

            for position, center_idx in enumerate(active_centers):
                global_idx = int(self.candidate_pool_global[int(center_idx)])
                f_ctx = self._facility_business_context(global_idx)
                share_vector = shares[position]
                captured_primary = float(np.sum(share_vector * self.poi_primary_vector, dtype=np.float32))
                captured_secondary = float(np.sum(share_vector * self.poi_secondary_vector, dtype=np.float32))
                captured_total = captured_primary + captured_secondary
                capture_breakdown.append(
                    {
                        "center_idx": int(center_idx),
                        "captured_primary_value": captured_primary,
                        "captured_secondary_value": captured_secondary,
                        "captured_total_tons": captured_total,
                        "deployment_year": year,
                        "f_ctx": f_ctx,
                    }
                )
                if captured_total <= 0.0:
                    continue

                total_primary_acc += captured_primary
                total_secondary_acc += captured_secondary
                spoke_equivalent_ton_km = float(np.sum(share_vector * self.poi_total_site_vector * distance_km[position], dtype=np.float32))
                annual_transport_ton_km += spoke_equivalent_ton_km

                export_equivalent_ton_km = captured_total * dist_to_port_km
                if int(center_idx) != hub_idx:
                    export_equivalent_ton_km += captured_total * (float(self.candidate_to_hub_vector[int(center_idx)]) / 1000.0)
                annual_export_ton_km += export_equivalent_ton_km

                secondary_use_ratio_local = 0.0 if captured_total <= 0.0 else captured_secondary / captured_total
                yield_multiplier_local = 1.0 + 0.4 * math.exp(-0.5 * ((secondary_use_ratio_local - optimal_mix) / 0.15) ** 2)
                annual_revenue += captured_total * yield_multiplier_local * self.SITE_VALUE_REV_PER_TON
                annual_opex += (spoke_equivalent_ton_km + export_equivalent_ton_km) * self.TRANSPORT_COST_KM + (captured_total * 15.0)

                ho_pct = self._energy_heat_offset_pct(f_ctx.get("distance_to_waste_heat_km"))
                gw_bp = self._gateway_bonus_per_ton(f_ctx.get("distance_to_energy_gateway_km"))
                annual_weighted_heat_offset += captured_total * ho_pct
                annual_heat_sav += captured_total * 0.12 * heat_price * ho_pct
                annual_gw_bonus += captured_total * gw_bp

            total_site_value = total_primary_acc + total_secondary_acc
            spoke_transport_cost_acc = annual_transport_ton_km * self.TRANSPORT_COST_KM
            spoke_transport_ton_km_acc = annual_transport_ton_km
            if total_site_value > 0:
                npv_revenue += annual_revenue * annuity_factor * discount_factor
                npv_opex += annual_opex * annuity_factor * discount_factor
                npv_heat_savings += annual_heat_sav * annuity_factor * discount_factor
                npv_gateway_bonus += annual_gw_bonus * annuity_factor * discount_factor

        applied_tax_rate = sez_tax_rate if (hub_context and hub_context.get("is_inside_sez")) else base_tax_rate

        total_site_value_final = total_primary_acc + total_secondary_acc
        secondary_use_ratio_final = total_secondary_acc / total_site_value_final if total_site_value_final > 0 else 0.0
        mean_access_km_final = 0.0 if total_site_value_final <= 0.0 else spoke_transport_ton_km_acc / total_site_value_final

        metrics_payload = {
            "npv_capex": npv_capex,
            "npv_revenue": npv_revenue,
            "npv_opex": npv_opex,
            "npv_heat_savings": npv_heat_savings,
            "npv_gateway_bonus": npv_gateway_bonus,
            "applied_tax": applied_tax_rate,
            "w_roi": 0.7,
            "w_opex": 0.3,
            "terminal_site_value": total_site_value_final,
            "terminal_secondary_use_ratio": secondary_use_ratio_final,
        }

        # Vectorized evaluation returning the Risk-Adjusted Return (RAR)
        rar_score, stochastic_financials = self.risk_engine.evaluate_rar(metrics_payload)

        facility_financials = []
        weighted_heat_offset = 0.0
        for cap in capture_breakdown:
            c_tot = cap["captured_total_tons"]
            ho_pct = self._energy_heat_offset_pct(cap["f_ctx"].get("distance_to_waste_heat_km"))
            gw_bp = self._gateway_bonus_per_ton(cap["f_ctx"].get("distance_to_energy_gateway_km"))
            weighted_heat_offset += c_tot * ho_pct
            facility_financials.append({
                "captured_primary_value": cap["captured_primary_value"],
                "captured_secondary_value": cap["captured_secondary_value"],
                "captured_total_tons": c_tot,
                "heat_offset_pct": ho_pct,
                "heat_offset_savings_eur": c_tot * 0.12 * heat_price * ho_pct,
                "gateway_readiness_bonus_eur": c_tot * gw_bp,
            })
            
        projected_capex = float(stochastic_financials.get("npv_projected_capex_eur", npv_capex))
        projected_opex = float(stochastic_financials.get("npv_projected_opex_eur", npv_opex))
        projected_revenue = float(stochastic_financials.get("npv_projected_revenue_eur", npv_revenue))
        net_profit = float(stochastic_financials.get("npv_net_profit_eur", projected_revenue - projected_opex))
        roi_pct = float(stochastic_financials.get("npv_roi_pct", 0.0))
        post_tax_profit = float(stochastic_financials.get("npv_post_tax_profit_eur", net_profit))
        post_tax_roi = float(stochastic_financials.get("npv_post_tax_roi_pct", roi_pct))
        mean_heat_offset = 0.0 if total_site_value_final <= 0.0 else weighted_heat_offset / total_site_value_final
        yield_multiplier = 1.0 + 0.4 * math.exp(-0.5 * ((secondary_use_ratio_final - optimal_mix) / 0.15) ** 2) if total_site_value_final > 0.0 else 1.0
        terminal_incentive = estimate_development_incentive(
            ci_defaults=self.ci_defaults,
            assumptions=self.assumptions,
            site_scale=total_site_value_final,
            mean_access_km=float(mean_access_km_final),
            market_access_km=float(hub_context.get("distance_to_energy_gateway_km", 0.0) or 0.0),
            servicing_offset_pct=float(mean_heat_offset),
            secondary_use_ratio=float(secondary_use_ratio_final),
        )

        metrics = {
            "total_site_value": float(total_site_value_final),
            # Canonical scheme-size key consumed by the specialist agents
            # (Environmental / Community / Contract). Mirrors total_site_value:
            # the accumulated primary + secondary buildable-area scale.
            "total_buildable_area_sqm": float(total_site_value_final),
            "secondary_use_ratio": float(secondary_use_ratio_final),
            "yield_multiplier": float(yield_multiplier),
            "projected_capex_eur": projected_capex,
            "projected_opex_eur": projected_opex,
            "projected_revenue_eur": projected_revenue,
            "net_profit_eur": net_profit,
            "roi_pct": roi_pct,
            "post_tax_profit_eur": post_tax_profit,
            "post_tax_roi_pct": post_tax_roi,
            "heat_offset_pct": float(mean_heat_offset),
            "facility_financials": facility_financials,
            "projected_pipeline_capex_eur": float(pipeline_capex),
            "applied_tax_rate": float(applied_tax_rate),
            "mean_access_km": float(mean_access_km_final),
            "site_development_score": float(terminal_incentive["site_development_score"]),
            "marketability_band": str(terminal_incentive["marketability_band"]),
            "development_incentive_multiplier": float(terminal_incentive["incentive_multiplier"]),
            "site_development_breakdown": dict(terminal_incentive.get("breakdown", {})),
            "tax_arbitrage_projection": {
                "hub_inside_sez": bool(hub_context.get("is_inside_sez", False)),
                "roi_delta_if_shifted_into_sez_pct": 0.0 if bool(hub_context.get("is_inside_sez", False)) else max(0.0, (base_tax_rate - sez_tax_rate) * 100.0),
            },
            "stochastic_metrics": dict(stochastic_financials.get("stochastic_metrics", {})),
        }

        return float(rar_score), metrics

    def _select_top_gnn_indices(self, count: int) -> list[int]:
        if count <= 0: return []
        ordered = np.argsort(self.candidate_scores)
        top = []
        for node_idx in reversed(ordered):
            if int(node_idx) != self.tda_seed_candidate_index:
                top.append(int(node_idx))
                if len(top) == count: break
        return top

    def _alns_loop(self) -> dict:
        logger.info("Initializing Dynamic Multi-Period ALNS Optimizer...")

        current_solution = [[int(self.tda_seed_candidate_index)], [], []]
        top_gnn = self._select_top_gnn_indices(self.num_facilities - 1)
        for i, node in enumerate(top_gnn):
            current_solution[1 + (i % 2)].append(node)

        current_fitness, current_metrics = self._objective_function(current_solution)
        best_solution = deepcopy(current_solution)
        best_fitness = current_fitness
        best_metrics = current_metrics
        baseline_fitness = current_fitness

        temperature = 100.0
        cooling_rate = 0.95
        iterations = 150

        logger.info("Baseline Risk-Adjusted Return (RAR): %.2f", current_fitness)

        protected_hub = int(self.tda_seed_candidate_index)
        for _ in range(iterations):
            num_remove = random.randint(1, max(1, self.num_facilities // 2))
            destroyed = ALNSOperators.destroy_random(current_solution, num_remove, protected_hub=protected_hub)
            candidate = ALNSOperators.repair_with_gnn_roulette(destroyed, self.candidate_scores, num_remove)
            
            candidate_fitness, candidate_metrics = self._objective_function(candidate)

            if ALNSOperators.accept_simulated_annealing(candidate_fitness, current_fitness, temperature):
                current_solution = candidate
                current_fitness = candidate_fitness

                if candidate_fitness > best_fitness:
                    best_solution = deepcopy(candidate)
                    best_fitness = candidate_fitness
                    best_metrics = candidate_metrics

            temperature *= cooling_rate

        logger.info("Optimal Risk-Adjusted Portfolio Reached: %.2f", best_fitness)

        # Guarantee a fully populated 3-phase temporal roadmap (2026->2028->2030).
        # ALNS frequently converges with all facilities in Phase 0 because frontloading
        # maximises RAR — the guarantee redistributes the lowest-scoring satellites so
        # every phase contains at least one facility for the investor roadmap.
        hub_idx = int(self.tda_seed_candidate_index)
        if len(best_solution) >= 3:
            # Step 1: ensure Phase 1 (2028) has at least one non-hub satellite.
            if not best_solution[1]:
                non_hub_p0 = [n for n in best_solution[0] if n != hub_idx]
                if non_hub_p0:
                    lowest = min(non_hub_p0, key=lambda n: float(self.candidate_scores[n]))
                    best_solution[0].remove(lowest)
                    best_solution[1].append(lowest)
                    best_fitness, best_metrics = self._objective_function(best_solution)
                    logger.info(
                        "3-phase roadmap enforced: moved Phase-1 node (%s) to Phase 2 (2028). RAR: %.2f",
                        lowest, best_fitness,
                    )

            # Step 2: ensure Phase 2 (2030) has at least one non-hub satellite.
            if not best_solution[2]:
                # Prefer to pull from Phase 1 first; fall back to Phase 0 non-hub nodes.
                non_hub_p1 = [n for n in best_solution[1] if n != hub_idx]
                non_hub_p0 = [n for n in best_solution[0] if n != hub_idx]
                source = non_hub_p1 if non_hub_p1 else non_hub_p0
                source_phase = 1 if non_hub_p1 else 0
                if source:
                    lowest = min(source, key=lambda n: float(self.candidate_scores[n]))
                    best_solution[source_phase].remove(lowest)
                    best_solution[2].append(lowest)
                    best_fitness, best_metrics = self._objective_function(best_solution)
                    logger.info(
                        "3-phase roadmap enforced: moved Phase-%d node (%s) to Phase 3 (2030). RAR: %.2f",
                        source_phase + 1, lowest, best_fitness,
                    )

        return {
            "solution": best_solution,
            "metrics": best_metrics,
            "baseline_fitness": float(baseline_fitness),
            "optimal_fitness": float(best_fitness),
        }

    def _generate_temporal_roadmap(self, optimal_phases_global: list[list[int]]) -> list[dict]:
        roadmap = []
        master_hub_node_id = str(self.idx_to_node[int(self.tda_seed_node)]) if self.tda_seed_node is not None else None
        for phase_idx, phase_nodes in enumerate(optimal_phases_global):
            if not phase_nodes: continue
            year = 2026 + self.PHASE_YEARS[phase_idx] if phase_idx < len(self.PHASE_YEARS) else 2026 + self.PHASE_YEARS[-1]
            facilities_in_phase = [str(self.idx_to_node[n]) for n in phase_nodes]
            hub_node_id = master_hub_node_id or str(self.idx_to_node[phase_nodes[0]])
            if phase_idx == 0:
                desc = (
                    "Anchored Master Hub deployment & Core Pipeline (Debt Financed)."
                    if self.anchored_mode
                    else "Master Hub deployment & Core Pipeline (Debt Financed)."
                )
            else:
                desc = f"Expansion Phase adding {len(phase_nodes)} satellite(s) (Funded by Phase {phase_idx} cash flows)."
            roadmap.append({
                "phase": f"Phase {phase_idx + 1} ({year})",
                "description": desc,
                "hub_node_id": hub_node_id,
                "facilities_deployed": facilities_in_phase
            })
        return roadmap

    def execute(self):
        logger.info("Executing Dynamic Multi-Phase ALNS with Stochastic Convergence...")
        self._load_dependencies()
        result = self._alns_loop()

        optimal_phases_local = result["solution"]
        optimal_phases_global = []
        for phase in optimal_phases_local:
            optimal_phases_global.append([int(self.candidate_pool_global[int(val)]) for val in phase])
            
        metrics = result["metrics"]
        flat_global_indices = [node for phase in optimal_phases_global for node in phase]

        improvement_pct = None if float(result["baseline_fitness"]) == 0.0 else ((float(result["optimal_fitness"]) - float(result["baseline_fitness"])) / float(result["baseline_fitness"])) * 100.0
        business_case_context = {
            "assumption_model_version": self.assumptions.get("assumption_model_version"),
            "sez_boundary_mode": "admin_screening_or_fallback",
            "named_site_count": int(len(self.named_sites)),
            "transport_cost_eur_per_ton_km": float(self.TRANSPORT_COST_KM),
            "trenching_cost_eur_per_km": float(self.TRENCHING_COST_PER_KM),
            "capex_master_eur": float(self.CAPEX_MASTER),
            "capex_satellite_eur": float(self.CAPEX_SATELLITE),
            "pricing_context": self.pricing_context,
            "pipeline_routing": {},
        }
        if self.anchored_mode:
            business_case_context["fixed_hub"] = dict(self.anchor_metadata or {})
            if self.anchor_poi_id:
                business_case_context["fixed_hub"]["anchor_poi_id"] = self.anchor_poi_id
        master_plan = {
            "project": config.PROJECT_NAME,
            "phase": "Anchored Expansion PoC" if self.anchored_mode else "Macro-Region Hub & Spoke Optimization",
            "region": config.Spatial.REGION_NAME,
            "metric_crs": self.metric_crs,
            "base_crs": self.base_crs,
            "coverage_radius_m": self.coverage_radius,
            "execution_mode": "anchored_expansion" if self.anchored_mode else "macro_region_hub_spoke",
            "selected_site": business_case_context.get("fixed_hub"),
            "total_facilities": len(flat_global_indices),
            "total_facilities_recommended": len(flat_global_indices),
            "baseline_fitness": float(result["baseline_fitness"]),
            "optimal_fitness": float(result["optimal_fitness"]),
            "improvement_pct": improvement_pct,
            "financial_projection": metrics,
            "accelerator": self.execution_backend,
            "business_case_context": business_case_context,
            "tax_arbitrage_projection": dict(metrics.get("tax_arbitrage_projection", {})),
            "temporal_roadmap": self._generate_temporal_roadmap(optimal_phases_global),
            "facilities": [],
        }

        pareto_path = self.run_context.processed_dir / "sensitivity_pareto.json"
        with open(pareto_path, "w", encoding="utf-8") as file_obj:
            json.dump(metrics.get("stochastic_metrics", {}), file_obj, indent=4)
            
        hub_global_idx = int(self.tda_seed_node)
        try:
            from src.business_case.pipeline_router import LandPipelineRouter

            pipeline_router = LandPipelineRouter(self.graph_metric)
            _, hub_lat, hub_lon = self._global_index_to_wgs84(hub_global_idx)
            gateway_node_id = self._resolve_nearest_energy_gateway_node_id(hub_lat, hub_lon)
            if gateway_node_id:
                master_plan["business_case_context"]["pipeline_routing"] = pipeline_router.route_to_gateway(
                    str(self.idx_to_node[hub_global_idx]),
                    gateway_node_id,
                )
        except Exception as exc:  # pragma: no cover - defensive runtime bridge
            logger.warning("Pipeline routing skipped. Error: %s", exc)

        # Roadmap 1.3 (Step 11) — emit a gradient-profile summary so the
        # Decision Room / Investment Memo can answer "what terrain did
        # this route experience?" without re-reading the GraphML. The
        # block carries:
        #   • graph_grade_pct      — distribution across all edges
        #   • pipeline_grade_pct   — distribution along the hub→gateway route
        #   • multiplier_summary   — distribution of applied energy_multiplier
        #   • alpha_uphill / _downhill — config knobs used in this run
        #   • energy_multiplier_clamp  — applied clamp range
        # Defensive: any failure logs a warning and the block is omitted
        # rather than emitted with bogus values.
        try:
            from src.spatial_metric.gradient_profile import compute_gradient_profile

            gradient_profile = compute_gradient_profile(
                metric_graph=getattr(self, "graph_metric", None),
                pipeline_routing=master_plan["business_case_context"].get("pipeline_routing"),
            )
            master_plan["business_case_context"]["gradient_profile"] = gradient_profile.to_dict()
        except Exception as exc:  # pragma: no cover — defensive
            logger.warning("Gradient profile aggregation skipped: %s", exc)

        facility_financials = list(metrics.get("facility_financials", []))
        total_site_value = float(metrics.get("total_site_value", 0.0) or 0.0)
        
        for rank, node_index in enumerate(flat_global_indices, start=1):
            raw_node_id = self.idx_to_node[int(node_index)]
            node_data = self.graph_metric.nodes[self._resolve_graph_node_id(raw_node_id)]
            utm_x, utm_y = float(node_data["x"]), float(node_data["y"])
            lon, lat = self.metric_to_wgs84.transform(utm_x, utm_y)

            is_hub = bool(node_index == hub_global_idx)
            facility_capture = facility_financials[rank - 1] if rank - 1 < len(facility_financials) else {}
            location_context = self._resolve_display_context(str(raw_node_id), float(lat), float(lon))
            sez_context = assess_point(float(lat), float(lon))
            business_context = build_facility_business_context(
                float(lat),
                float(lon),
                bbox=self.run_context.resolved_bbox,
            )
            captured_total = float(facility_capture.get("captured_total_tons", 0.0) or 0.0)
            capture_share = 0.0 if total_site_value <= 0.0 else captured_total / total_site_value
            facility_capex = self.CAPEX_MASTER if is_hub else self.CAPEX_SATELLITE
            facility_post_tax_profit = float(metrics.get("post_tax_profit_eur", 0.0) or 0.0) * capture_share
            facility_post_tax_roi = 0.0 if facility_capex <= 0.0 else (facility_post_tax_profit / facility_capex) * 100.0

            master_plan["facilities"].append({
                "rank": rank,
                "facility_type": "Master Hub (PT + AD)" if is_hub else "Satellite (PT Only)",
                "node_id": str(raw_node_id),
                "utm_x": utm_x,
                "utm_y": utm_y,
                "wgs84_lat": float(lat),
                "wgs84_lon": float(lon),
                "is_tda_topological_anchor": is_hub,
                "display_name": location_context["display_name"],
                "site_context_label": location_context["site_context_label"],
                "nearest_named_site_name": location_context["nearest_named_site_name"],
                "nearest_named_site_category": location_context["nearest_named_site_category"],
                "distance_to_named_site_km": location_context["distance_to_named_site_km"],
                "is_inside_sez": bool(sez_context["is_inside_sez"]),
                "sez_zone_names": list(sez_context["sez_zone_names"]),
                "sez_boundary_mode": str(sez_context["sez_boundary_mode"]),
                "sez_boundary_source": str(sez_context["sez_boundary_source"]),
                "distance_to_sez_km": float(sez_context["distance_to_sez_km"]),
                "nearest_in_zone_candidate": {
                    "lat": sez_context["nearest_in_zone_lat"],
                    "lon": sez_context["nearest_in_zone_lon"],
                },
                "roi_delta_if_shifted_into_sez_pct": 0.0 if sez_context["is_inside_sez"] else float(master_plan["tax_arbitrage_projection"].get("roi_delta_if_shifted_into_sez_pct", 0.0)),
                "nearest_waste_heat_name": business_context["nearest_waste_heat_name"],
                "distance_to_waste_heat_km": business_context["distance_to_waste_heat_km"],
                "nearest_energy_gateway_name": business_context["nearest_energy_gateway_name"],
                "distance_to_energy_gateway_km": business_context["distance_to_energy_gateway_km"],
                "energy_context": {
                    "nearest_waste_heat_name": business_context["nearest_waste_heat_name"],
                    "distance_to_waste_heat_km": business_context["distance_to_waste_heat_km"],
                    "nearest_energy_gateway_name": business_context["nearest_energy_gateway_name"],
                    "distance_to_energy_gateway_km": business_context["distance_to_energy_gateway_km"],
                    "heat_offset_pct": float(facility_capture.get("heat_offset_pct", 0.0) or 0.0),
                    "heat_offset_savings_eur": float(facility_capture.get("heat_offset_savings_eur", 0.0) or 0.0),
                    "gateway_readiness_bonus_eur": float(facility_capture.get("gateway_readiness_bonus_eur", 0.0) or 0.0),
                },
                "sez_context": {
                    "is_inside_sez": bool(sez_context["is_inside_sez"]),
                    "sez_zone_names": list(sez_context["sez_zone_names"]),
                    "distance_to_sez_km": float(sez_context["distance_to_sez_km"]),
                    "nearest_in_zone_candidate": {
                        "lat": sez_context["nearest_in_zone_lat"],
                        "lon": sez_context["nearest_in_zone_lon"],
                    },
                },
                "asset_context": {
                    "captured_primary_value": float(facility_capture.get("captured_primary_value", 0.0)),
                    "captured_secondary_value": float(facility_capture.get("captured_secondary_value", 0.0)),
                    "captured_total_tons": captured_total,
                },
                "post_tax_profit_eur_share": float(facility_post_tax_profit),
                "post_tax_roi_pct": float(facility_post_tax_roi),
            })

        with open(self.output_path, "w", encoding="utf-8") as file_obj:
            json.dump(master_plan, file_obj, indent=4)

        logger.info("Multi-Phase Master Plan and Risk Frontier generated successfully.")

if __name__ == "__main__":
    selector = ALNSSiteSelector()
    selector.execute()
