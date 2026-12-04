"""Shared POI ingestion and snapping contract for Stage 1 and GNN stages."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import fiona
import geopandas as gpd
import osmnx as ox
import pandas as pd
from pyproj import Transformer

from src.agentic_layer.env_utils import configure_env_bool, configure_env_json
from src.agentic_layer.land_heuristics import normalize_land_plan
from src.config.cache_manager import StageCacheManager, fingerprint_file, safe_package_versions
from src.config.logger import get_logger
from src.config.runtime import RunContext, build_legacy_run_context
from src.config.settings import config
from src.spatial_metric.reference_inventory import DEFAULT_INVENTORY_PATH, load_reference_inventory, resolve_reference_inventory_path


def _strict_approved_registry_required() -> bool:
    """Whether the operator has opted into strict Phase-0-only discovery.

    When ``REOS_REQUIRE_APPROVED_REGISTRY`` is truthy, the registry builder
    refuses to fall back to the inline LandIntel path and raises a clear
    error pointing the operator at the new
    :class:`src.workflow.SpatialIntelligenceWorkflow` entrypoint. This is
    the safer default; we keep it off during the migration window so
    existing CLI runs and tests that don't yet pass an approved registry
    keep working with a one-time DeprecationWarning.
    """
    raw = os.getenv("REOS_REQUIRE_APPROVED_REGISTRY", "0").strip().lower()
    return raw in {"1", "true", "yes", "on", "enabled"}

fiona.drvsupport.supported_drivers["KML"] = "rw"

logger = get_logger("PoiRegistry")

CSV_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
# Keyword mask that classifies a client-KML POI into the secondary-parcel
# bucket (secondary_nodes). Retained legacy site-type terms so existing
# client KML layers keep classifying identically.
SECONDARY_SITE_KEYWORDS = ("farm", "chicken", "hen", "broiler")
PORT_KEYWORDS = ("port", "harbour", "harbor", "jetty", "terminal", "grid", "gas", "export", "reference")


def read_csv_with_fallback(path: Path) -> tuple[pd.DataFrame, str]:
    """Read client CSVs using a deterministic encoding fallback chain."""

    last_error: Exception | None = None
    for encoding in CSV_ENCODINGS:
        try:
            return pd.read_csv(path, encoding=encoding), encoding
        except UnicodeDecodeError as exc:
            last_error = exc
        except Exception as exc:
            last_error = exc
            break
    raise RuntimeError(f"Unable to parse CSV file {path} with supported encodings.") from last_error


def read_kml_layers(path: Path) -> tuple[gpd.GeoDataFrame, list[str]]:
    """Load and concatenate all KML layers from a client-supplied file."""

    layers = list(fiona.listlayers(path))
    if not layers:
        return gpd.GeoDataFrame(geometry=[], crs=config.Spatial.BASE_CRS), []

    frames: list[gpd.GeoDataFrame] = []
    for layer_name in layers:
        frame = gpd.read_file(path, driver="KML", layer=layer_name)
        if frame is None or frame.empty:
            continue
        frame = frame.copy()
        frame["__layer_name__"] = layer_name
        frames.append(frame)

    if not frames:
        return gpd.GeoDataFrame(geometry=[], crs=config.Spatial.BASE_CRS), layers

    merged = pd.concat(frames, ignore_index=True)
    return gpd.GeoDataFrame(merged, geometry="geometry", crs=frames[0].crs), layers


def build_poi_text_context(frame: pd.DataFrame) -> pd.Series:
    """Combine name/description/layer metadata for resilient POI classification."""

    columns = [column for column in ("Name", "description", "__layer_name__") if column in frame.columns]
    if not columns:
        return pd.Series([""] * len(frame), index=frame.index, dtype="string")
    combined = frame[columns].fillna("").astype(str).agg(" ".join, axis=1)
    return combined.astype("string")


def load_poi_registry(path: Path) -> dict[str, Any]:
    """Load a persisted POI registry from disk."""

    with open(path, "r", encoding="utf-8") as file_obj:
        payload = json.load(file_obj)
    payload["parcel_nodes"] = {str(key): float(value) for key, value in payload.get("parcel_nodes", {}).items()}
    payload["secondary_nodes"] = {str(key): float(value) for key, value in payload.get("secondary_nodes", {}).items()}
    payload["port_nodes"] = [str(value) for value in payload.get("port_nodes", [])]
    payload["poi_node_ids"] = [str(value) for value in payload.get("poi_node_ids", [])]
    payload["named_sites"] = [
        {
            **site,
            "node_id": str(site.get("node_id", "")),
            "name": str(site.get("name", "")).strip(),
            "category": str(site.get("category", "unknown")),
            "wgs84_lat": float(site.get("wgs84_lat", 0.0)),
            "wgs84_lon": float(site.get("wgs84_lon", 0.0)),
        }
        for site in payload.get("named_sites", [])
    ]
    return payload


class PoiRegistryBuilder:
    """Build and cache the canonical POI registry for the macro-region."""

    def __init__(self, run_context: RunContext | None = None, cache_manager: StageCacheManager | None = None):
        self.run_context = run_context or build_legacy_run_context()
        self.cache_manager = cache_manager or StageCacheManager(policy=self.run_context.cache_policy)
        self.metric_graph_path = self.run_context.interim_dir / "metric_topology.graphml"
        self.output_path = self.run_context.interim_dir / "poi_registry.json"
        self.compat_output_path = self.run_context.interim_dir / "snapped_client_features.json"
        self.default_uml_csv_path = config.Paths.CLIENT_ASSET_INPUTS / "0c. UML-Jan-2026.csv"
        static_kml_override = os.getenv("REOS_STATIC_REFERENCE_KML_PATH", "").strip()
        self.default_kml_path = Path(static_kml_override).resolve() if static_kml_override else config.Paths.CLIENT_ASSET_INPUTS / "static_reference_sources.kml"
        self.uml_csv_path = self.default_uml_csv_path
        self.kml_path = self.default_kml_path
        self.reference_inventory_path = resolve_reference_inventory_path(DEFAULT_INVENTORY_PATH)
        self.anchor_site = getattr(self.run_context, "anchor_site", None)
        self.anchor_radius_km = float(getattr(self.run_context, "anchor_radius_km", config.Spatial.ANCHORED_TARGET_RADIUS_KM))
        self.anchor_poi_id = getattr(self.run_context, "anchor_poi_id", None)
        provider_overrides = getattr(self.run_context, "provider_overrides", {}) or {}
        operating_profile = dict(provider_overrides.get("operatingProfile", {})) if isinstance(provider_overrides.get("operatingProfile", {}), dict) else {}
        self.allow_inventory_fallback = configure_env_bool(
            "REOS_ALLOW_INVENTORY_FALLBACK",
            bool(operating_profile.get("supportsInventoryFallback", False)),
        )
        env_plan = configure_env_json("REOS_HEURISTIC_LAND_PLAN_JSON", default={})
        self.heuristic_land_plan = normalize_land_plan(
            provider_overrides.get("discoveryPlan") if isinstance(provider_overrides.get("discoveryPlan"), dict) else env_plan,
            anchor_site=self.anchor_site,
            radius_km=self.anchor_radius_km,
        )
        registry_override = os.getenv("REOS_MAPS_CANDIDATE_REGISTRY", "").strip()
        self.maps_candidate_registry_path = Path(registry_override).resolve() if registry_override else None
        self.metric_crs = self.run_context.metric_crs
        self.cache_key: str | None = None
        self.cache_hit = False
        self.poi_count = 0
        self.port_count = 0
        self.dynamic_poi_output_path = self.run_context.interim_dir / "dynamic_poi_registry.json"

    def _cache_inputs(self) -> dict[str, Any]:
        return {
            "metric_graph": fingerprint_file(self.metric_graph_path),
            "uml_csv": fingerprint_file(self.uml_csv_path),
            "kml_path": fingerprint_file(self.kml_path),
            "reference_inventory": fingerprint_file(self.reference_inventory_path) if self.allow_inventory_fallback else None,
            "metric_crs": self.metric_crs,
            "anchor_site": {
                "lat": float(self.anchor_site[0]),
                "lon": float(self.anchor_site[1]),
            } if self.anchor_site else None,
            "anchor_radius_km": self.anchor_radius_km,
            "anchor_poi_id": self.anchor_poi_id,
            "maps_candidate_registry": fingerprint_file(self.maps_candidate_registry_path) if self.maps_candidate_registry_path and self.maps_candidate_registry_path.exists() else None,
            "heuristic_land_plan": self.heuristic_land_plan,
            "land_intel_strategy_version": "anchored_google_places_v1",
            "packages": safe_package_versions(["pandas", "geopandas", "osmnx", "fiona"]),
        }

    @staticmethod
    def _build_keyword_mask(series: pd.Series, keywords: tuple[str, ...]) -> pd.Series:
        lowered = series.fillna("").astype(str).str.lower()
        mask = pd.Series(False, index=lowered.index, dtype=bool)
        for keyword in keywords:
            mask = mask | lowered.str.contains(keyword, na=False)
        return mask

    @staticmethod
    def _merge_query_tags(existing_site: dict[str, Any], discovered_site: dict[str, Any]) -> None:
        existing_queries = [str(value) for value in existing_site.get("land_intel_queries", [])]
        for query in discovered_site.get("matched_queries", []):
            safe_query = str(query)
            if safe_query not in existing_queries:
                existing_queries.append(safe_query)
        if existing_queries:
            existing_site["land_intel_queries"] = existing_queries

    def _run_land_intel_discovery(
        self,
        *,
        graph,
        named_sites: list[dict[str, Any]],
        parcel_nodes: dict[str, float],
        secondary_nodes: dict[str, float],
        parsing: dict[str, Any],
        allow_inventory_fallback: bool,
    ) -> dict[str, Any]:
        """Inline LandIntel fallback path (DEPRECATED).

        In the new architecture this should never run: Phase 0 of the
        :class:`src.workflow.SpatialIntelligenceWorkflow` produces the
        approved candidate registry and ``PoiRegistryBuilder`` simply
        consumes it. The fallback below is retained for one release cycle
        and is gated by ``REOS_REQUIRE_APPROVED_REGISTRY``:

          * If the flag is truthy, this method raises a clear
            :class:`RuntimeError` pointing operators at Phase 0.
          * Otherwise, it delegates to
            :func:`src.spatial_metric.legacy.landintel_inline_fallback.run_land_intel_discovery_legacy`
            and emits a one-time :class:`DeprecationWarning`.

        The legacy module will be removed in the next major release.
        """
        if _strict_approved_registry_required():
            raise RuntimeError(
                "PoiRegistryBuilder.REOS_REQUIRE_APPROVED_REGISTRY is set but no "
                "approved candidate registry was supplied via "
                "REOS_MAPS_CANDIDATE_REGISTRY. Run Phase 0 (LandIntel discovery) "
                "first, approve at least one candidate, and re-invoke through "
                "src.workflow.SpatialIntelligenceWorkflow (CLI: "
                "`python -m src.pipeline_orchestrator ... --approval-mode "
                "auto_approve_all`)."
            )

        from src.spatial_metric.legacy.landintel_inline_fallback import (
            run_land_intel_discovery_legacy,
        )

        return run_land_intel_discovery_legacy(
            graph=graph,
            named_sites=named_sites,
            parcel_nodes=parcel_nodes,
            secondary_nodes=secondary_nodes,
            parsing=parsing,
            allow_inventory_fallback=allow_inventory_fallback,
            anchor_site=self.anchor_site,
            anchor_radius_km=self.anchor_radius_km,
            heuristic_land_plan=self.heuristic_land_plan,
            reference_inventory_path=self.reference_inventory_path,
            metric_crs=self.metric_crs,
        )

    def _merge_approved_maps_candidates(
        self,
        *,
        graph,
        named_sites: list[dict[str, Any]],
        parcel_nodes: dict[str, float],
        secondary_nodes: dict[str, float],
        parsing: dict[str, Any],
    ) -> dict[str, Any]:
        if self.maps_candidate_registry_path is None:
            parsing["maps_candidate_registry"] = {"mode": "not_enabled"}
            return {"status": "not_enabled", "approved_candidates_used": 0, "supplemental_candidates": []}
        if not self.maps_candidate_registry_path.exists():
            parsing["maps_candidate_registry"] = {
                "mode": "missing",
                "path": str(self.maps_candidate_registry_path),
            }
            return {"status": "missing", "approved_candidates_used": 0, "supplemental_candidates": []}

        try:
            payload = json.loads(self.maps_candidate_registry_path.read_text(encoding="utf-8"))
        except Exception as exc:
            parsing["maps_candidate_registry"] = {
                "mode": "error",
                "path": str(self.maps_candidate_registry_path),
                "reason": str(exc),
            }
            return {"status": "error", "approved_candidates_used": 0, "supplemental_candidates": []}

        candidates = [
            candidate
            for candidate in payload.get("candidates", [])
            if isinstance(candidate, dict)
            and str(candidate.get("approval_state", "")).strip().lower() == "approved"
            and bool(candidate.get("promote_to_optimizer", True))
        ]
        if not candidates:
            parsing["maps_candidate_registry"] = {
                "mode": "loaded",
                "path": str(self.maps_candidate_registry_path),
                "approved_candidates": 0,
            }
            return {"status": "loaded", "approved_candidates_used": 0, "supplemental_candidates": []}

        named_sites_by_signature = {
            (
                str(site.get("name", "")).strip().lower(),
                str(site.get("category", "")).strip().lower(),
            ): site
            for site in named_sites
            if str(site.get("name", "")).strip()
        }
        transformer = Transformer.from_crs(config.Spatial.BASE_CRS, self.metric_crs, always_xy=True)
        approved_candidates_used = 0
        supplemental_candidates: list[dict[str, Any]] = []

        # W19 — anchor-exclusivity flag (operator review note #1a): operator can
        # require that only the anchor parcel's primary asset class enters the
        # optimizer, leaving surrounding primary parcels out of the supply.
        import os
        exclude_non_anchor_primary = os.getenv(
            "REOS_EXCLUDE_NON_ANCHOR_ASSET", ""
        ).strip().lower() in {"1", "true", "yes"}
        anchor_id_for_excl = getattr(self.run_context, "anchor_poi_id", None)

        for candidate in candidates:
            category = str(candidate.get("optimizer_category") or candidate.get("category", "unknown")).strip().lower() or "unknown"
            name = str(candidate.get("company_name", candidate.get("name", ""))).strip() or "Approved candidate"
            # W19 enforcement: skip non-anchor primary-parcel rows
            if (
                exclude_non_anchor_primary
                and category == "primary"
                and anchor_id_for_excl
                and str(candidate.get("candidate_id", "")) != str(anchor_id_for_excl)
            ):
                supplemental_candidates.append({
                    "candidate_id": str(candidate.get("candidate_id", "")),
                    "name": name,
                    "category": category,
                    "reason": "excluded_by_anchor_exclusivity_flag",
                })
                continue
            signature = (name.lower(), category)
            existing_site = named_sites_by_signature.get(signature)
            if existing_site is not None:
                existing_site["maps_candidate_promoted"] = True
                existing_site["maps_candidate_id"] = str(candidate.get("candidate_id", ""))
                continue

            # NOTE: the approved-candidate ``optimizer_category``/``category``
            # values are produced upstream by the LandIntel discovery +
            # qualification path. The primary-parcel bucket maps to
            # ``parcel_nodes`` and the secondary-parcel bucket to
            # ``secondary_nodes``, matching the static-inventory categories.
            # Other asset classes (mixed_development_land / transit_oriented_land,
            # W10 + W11) are supplemental-but-trackable; they don't contribute to
            # parcel_nodes/secondary_nodes (W11/W10 introduces their own
            # registries downstream), but we keep them in the registry
            # for downstream consumers (supplemental scoring, basin solver).
            if category not in {"primary", "secondary"}:
                supplemental_candidates.append(
                    {
                        "candidate_id": str(candidate.get("candidate_id", "")),
                        "name": name,
                        "category": category,
                        "location_label": str(candidate.get("location_label", "")),
                        "lat": candidate.get("lat"),
                        "lon": candidate.get("lon"),
                        "optimizer_category": candidate.get("optimizer_category"),
                        "asset_role": candidate.get("asset_role"),
                        "priority_score": candidate.get("priority_score"),
                        "estimated_gdv": candidate.get("estimated_gdv"),
                        "annual_thermal_mwh": candidate.get("annual_thermal_mwh"),
                        "peak_demand_kw": candidate.get("peak_demand_kw"),
                    }
                )
                continue

            lat = candidate.get("lat")
            lon = candidate.get("lon")
            if lat in (None, "") or lon in (None, ""):
                supplemental_candidates.append(
                    {
                        "candidate_id": str(candidate.get("candidate_id", "")),
                        "name": name,
                        "category": category,
                        "location_label": str(candidate.get("location_label", "")),
                        "reason": "missing_coordinates",
                    }
                )
                continue

            metric_x, metric_y = transformer.transform(float(lon), float(lat))
            snapped = ox.nearest_nodes(graph, X=[metric_x], Y=[metric_y])
            snapped_value = snapped[0] if hasattr(snapped, "__len__") and not isinstance(snapped, str) else snapped
            safe_node = str(snapped_value)
            monthly_tons = float(candidate.get("estimated_gdv", 0.0) or 0.0)
            annualized_capacity = monthly_tons * 12.0 / 365.0 if monthly_tons > 0 else 0.0
            if annualized_capacity <= 0:
                annualized_capacity = 150.0 if category == "secondary" else 500.0
            if category == "primary":
                parcel_nodes[safe_node] = parcel_nodes.get(safe_node, 0.0) + annualized_capacity
            else:
                secondary_nodes[safe_node] = secondary_nodes.get(safe_node, 0.0) + annualized_capacity

            appended_site = {
                "node_id": safe_node,
                "source_id": str(candidate.get("candidate_id", "")),
                "name": name,
                "category": category,
                "wgs84_lat": float(lat),
                "wgs84_lon": float(lon),
                "capacity": annualized_capacity,
                "source_file": self.maps_candidate_registry_path.name,
                "maps_candidate_promoted": True,
                "maps_candidate_id": str(candidate.get("candidate_id", "")),
                "maps_candidate_provider": str(candidate.get("provider", "")),
                "asset_role": str(candidate.get("asset_role", "")),
                "matched_target_id": str(candidate.get("matched_target_id", "")),
            }
            # W6 — propagate the anchor flag so SiteSelector can short-circuit
            # display-name collisions and snap inconsistencies. The flag may
            # have been set upstream (Approval Gate) or it may match the
            # operator-supplied anchor_poi_id.
            anchor_id = getattr(self.run_context, "anchor_poi_id", None)
            candidate_id = str(candidate.get("candidate_id", ""))
            if bool(candidate.get("is_anchor")) or (anchor_id and candidate_id == anchor_id):
                appended_site["is_anchor"] = True
            named_sites.append(appended_site)
            named_sites_by_signature[signature] = appended_site
            approved_candidates_used += 1

        parsing["maps_candidate_registry"] = {
            "mode": "loaded",
            "path": str(self.maps_candidate_registry_path),
            "approved_candidates": len(candidates),
            "approved_candidates_used": approved_candidates_used,
            "supplemental_candidates": len(supplemental_candidates),
        }
        return {
            "status": "loaded",
            "approved_candidates_used": approved_candidates_used,
            "supplemental_candidates": supplemental_candidates,
        }

    def _parse_client_data(self, graph) -> dict[str, Any]:
        parcel_nodes: dict[str, float] = {}
        secondary_nodes: dict[str, float] = {}
        port_nodes: list[str] = []
        named_sites: list[dict[str, Any]] = []
        parsing: dict[str, Any] = {"uml_encoding": None, "uml_records": 0, "kml_records": 0, "kml_layers": []}
        bbox = self.run_context.resolved_bbox

        if self.uml_csv_path.exists():
            try:
                df_uml, encoding = read_csv_with_fallback(self.uml_csv_path)
                parsing["uml_encoding"] = encoding
                parsing["uml_records"] = int(len(df_uml))
                lat_col = next(col for col in df_uml.columns if "lat" in str(col).lower())
                lon_col = next(col for col in df_uml.columns if "lon" in str(col).lower())
                df_uml = df_uml.copy()
                df_uml[lat_col] = pd.to_numeric(df_uml[lat_col], errors="coerce")
                df_uml[lon_col] = pd.to_numeric(df_uml[lon_col], errors="coerce")
                valid_coord_mask = df_uml[lat_col].notna() & df_uml[lon_col].notna()
                in_bbox_mask = (
                    valid_coord_mask
                    & df_uml[lat_col].between(bbox["south"], bbox["north"])
                    & df_uml[lon_col].between(bbox["west"], bbox["east"])
                )
                dropped_records = int((~valid_coord_mask).sum())
                dropped_out_of_bbox = int((valid_coord_mask & ~in_bbox_mask).sum())
                parsing["uml_valid_records"] = int(valid_coord_mask.sum())
                parsing["uml_dropped_null_coordinates"] = dropped_records
                parsing["uml_in_bbox_records"] = int(in_bbox_mask.sum())
                parsing["uml_dropped_out_of_bbox"] = dropped_out_of_bbox
                if dropped_records > 0:
                    logger.warning(
                        "Dropping %s UML rows with null or invalid coordinates before snapping.",
                        dropped_records,
                    )
                if dropped_out_of_bbox > 0:
                    logger.info(
                        "Ignoring %s UML rows outside the macro-region bbox before snapping.",
                        dropped_out_of_bbox,
                    )
                df_uml_valid = df_uml.loc[in_bbox_mask].reset_index(drop=True)
                if df_uml_valid.empty:
                    logger.warning(
                        "No UML rows are inside the resolved bbox; continuing with dynamic LandIntel and approved maps candidates only."
                    )
                else:
                    name_col = next(
                        (
                            col
                            for col in df_uml_valid.columns
                            if any(token in str(col).lower() for token in ("name", "mill", "facility", "site"))
                        ),
                        None,
                    )
                    gdf_uml = gpd.GeoDataFrame(
                        df_uml_valid,
                        geometry=gpd.points_from_xy(df_uml_valid[lon_col], df_uml_valid[lat_col]),
                        crs=config.Spatial.BASE_CRS,
                    ).to_crs(self.metric_crs)
                    nearest_nodes = ox.nearest_nodes(graph, X=gdf_uml.geometry.x, Y=gdf_uml.geometry.y)
                    for idx, node in enumerate(nearest_nodes):
                        capacity = float(df_uml_valid.iloc[idx].get("Capacity", 500.0))
                        safe_node = str(node)
                        parcel_nodes[safe_node] = parcel_nodes.get(safe_node, 0.0) + capacity
                        site_name = (
                            str(df_uml_valid.iloc[idx].get(name_col, "")).strip()
                            if name_col is not None
                            else ""
                        )
                        named_sites.append(
                            {
                                "node_id": safe_node,
                                "name": site_name or f"Primary Parcel {idx + 1}",
                                "category": "primary",
                                "wgs84_lat": float(df_uml_valid.iloc[idx][lat_col]),
                                "wgs84_lon": float(df_uml_valid.iloc[idx][lon_col]),
                                "capacity": capacity,
                                "source_file": self.uml_csv_path.name,
                            }
                        )
            except Exception as exc:
                logger.error("Failed to parse UML CSV for POI registry. Error: %s", exc)
        else:
            logger.warning("UML CSV not found at %s.", self.uml_csv_path)

        if self.kml_path.exists():
            try:
                gdf_kml, layers = read_kml_layers(self.kml_path)
                parsing["kml_layers"] = layers
                parsing["kml_records"] = int(len(gdf_kml))
                if not gdf_kml.empty:
                    gdf_kml_wgs84 = gdf_kml.to_crs(config.Spatial.BASE_CRS) if gdf_kml.crs else gdf_kml.set_crs(config.Spatial.BASE_CRS)
                    gdf_kml_wgs84 = gdf_kml_wgs84.copy()
                    in_bbox_mask = (
                        gdf_kml_wgs84.geometry.notna()
                        & gdf_kml_wgs84.geometry.x.between(bbox["west"], bbox["east"])
                        & gdf_kml_wgs84.geometry.y.between(bbox["south"], bbox["north"])
                    )
                    parsing["kml_in_bbox_records"] = int(in_bbox_mask.sum())
                    parsing["kml_dropped_out_of_bbox"] = int((~in_bbox_mask).sum())
                    if not in_bbox_mask.any():
                        logger.warning("No KML POIs are inside the resolved bbox; skipping static KML snapping.")
                        gdf_kml_wgs84 = gdf_kml_wgs84.iloc[0:0]
                    else:
                        gdf_kml_wgs84 = gdf_kml_wgs84.loc[in_bbox_mask].copy()
                    gdf_kml_wgs84["__wgs84_lon__"] = gdf_kml_wgs84.geometry.x
                    gdf_kml_wgs84["__wgs84_lat__"] = gdf_kml_wgs84.geometry.y
                    projected = gdf_kml_wgs84.to_crs(self.metric_crs)
                    context_series = build_poi_text_context(projected)
                    farm_mask = self._build_keyword_mask(context_series, SECONDARY_SITE_KEYWORDS)
                    port_mask = self._build_keyword_mask(context_series, PORT_KEYWORDS) & ~farm_mask

                    gdf_farms = projected[farm_mask]
                    gdf_ports = projected[port_mask]

                    if not gdf_farms.empty:
                        nearest_farms = ox.nearest_nodes(graph, X=gdf_farms.geometry.x, Y=gdf_farms.geometry.y)
                        for row_idx, node in zip(gdf_farms.index, nearest_farms):
                            safe_node = str(node)
                            secondary_nodes[safe_node] = secondary_nodes.get(safe_node, 0.0) + 150.0
                            site_name = str(gdf_farms.at[row_idx, "Name"]).strip() if "Name" in gdf_farms.columns else ""
                            named_sites.append(
                                {
                                    "node_id": safe_node,
                                    "name": site_name or f"Secondary Parcel {len(named_sites) + 1}",
                                    "category": "secondary",
                                    "wgs84_lat": float(gdf_farms.at[row_idx, "__wgs84_lat__"]),
                                    "wgs84_lon": float(gdf_farms.at[row_idx, "__wgs84_lon__"]),
                                    "capacity": 150.0,
                                    "source_file": self.kml_path.name,
                                }
                            )

                    if not gdf_ports.empty:
                        nearest_ports = ox.nearest_nodes(graph, X=gdf_ports.geometry.x, Y=gdf_ports.geometry.y)
                        deduped_ports: list[str] = []
                        seen_ports: set[str] = set()
                        for row_idx, node in zip(gdf_ports.index, nearest_ports):
                            safe_node = str(node)
                            if safe_node in seen_ports:
                                continue
                            deduped_ports.append(safe_node)
                            seen_ports.add(safe_node)
                            site_name = str(gdf_ports.at[row_idx, "Name"]).strip() if "Name" in gdf_ports.columns else ""
                            named_sites.append(
                                {
                                    "node_id": safe_node,
                                    "name": site_name or f"Export Gateway {len(deduped_ports)}",
                                    "category": "port",
                                    "wgs84_lat": float(gdf_ports.at[row_idx, "__wgs84_lat__"]),
                                    "wgs84_lon": float(gdf_ports.at[row_idx, "__wgs84_lon__"]),
                                    "source_file": self.kml_path.name,
                                }
                            )
                        port_nodes = deduped_ports
            except Exception as exc:
                logger.error("Failed to parse KML layers for POI registry. Error: %s", exc)
        else:
            logger.warning("KML file not found at %s.", self.kml_path)

        should_merge_reference_inventory = (
            self.allow_inventory_fallback
            and
            self.reference_inventory_path.exists()
            and self.uml_csv_path.name == self.default_uml_csv_path.name
            and self.kml_path.name == self.default_kml_path.name
        )
        if should_merge_reference_inventory:
            try:
                inventory = load_reference_inventory(self.reference_inventory_path)
                transformer = Transformer.from_crs(config.Spatial.BASE_CRS, self.metric_crs, always_xy=True)
                parcel_nodes = {}
                secondary_nodes = {}
                named_sites = [
                    site
                    for site in named_sites
                    if str(site.get("category", "")).strip().lower() not in {"primary", "secondary"}
                ]

                def snap_source(source: dict[str, Any]) -> str:
                    metric_x, metric_y = transformer.transform(float(source["lon"]), float(source["lat"]))
                    snapped = ox.nearest_nodes(graph, X=[metric_x], Y=[metric_y])
                    snapped_value = snapped[0] if hasattr(snapped, "__len__") and not isinstance(snapped, str) else snapped
                    return str(snapped_value)

                def source_in_bbox(source: dict[str, Any]) -> bool:
                    lat = float(source.get("lat", 0.0) or 0.0)
                    lon = float(source.get("lon", 0.0) or 0.0)
                    return bool(bbox["south"] <= lat <= bbox["north"] and bbox["west"] <= lon <= bbox["east"])

                anchor_id = getattr(self.run_context, "anchor_poi_id", None)
                for source in inventory.get("primary_sources", []):
                    if not source_in_bbox(source):
                        continue
                    safe_node = snap_source(source)
                    capacity = float(source.get("volume_gdv", 0.0) or 0.0)
                    parcel_nodes[safe_node] = parcel_nodes.get(safe_node, 0.0) + capacity
                    primary_site = {
                        "node_id": safe_node,
                        "source_id": source.get("source_id"),
                        "name": source.get("name") or f"Primary Parcel {len(named_sites) + 1}",
                        "category": "primary",
                        "wgs84_lat": float(source.get("lat", 0.0) or 0.0),
                        "wgs84_lon": float(source.get("lon", 0.0) or 0.0),
                        "capacity": capacity,
                        "asset_class": source.get("asset_class", "Primary land parcel"),
                        "group": source.get("group"),
                        "source_file": self.reference_inventory_path.name,
                    }
                    # W6 — flag the anchor row when it comes from the UML inventory
                    if anchor_id and str(source.get("source_id", "")) == str(anchor_id):
                        primary_site["is_anchor"] = True
                    named_sites.append(primary_site)

                for source in inventory.get("secondary_sources", []):
                    if not source_in_bbox(source):
                        continue
                    safe_node = snap_source(source)
                    capacity = float(source.get("volume_gdv", 0.0) or 0.0)
                    secondary_nodes[safe_node] = secondary_nodes.get(safe_node, 0.0) + capacity
                    named_sites.append(
                        {
                            "node_id": safe_node,
                            "source_id": source.get("source_id"),
                            "name": source.get("name") or f"Secondary Parcel {len(named_sites) + 1}",
                            "category": "secondary",
                            "wgs84_lat": float(source.get("lat", 0.0) or 0.0),
                            "wgs84_lon": float(source.get("lon", 0.0) or 0.0),
                            "capacity": capacity,
                            "asset_class": source.get("asset_class", "Secondary land parcel"),
                            "source_file": self.reference_inventory_path.name,
                        }
                    )

                parsing["reference_inventory"] = {
                    "source_file": self.reference_inventory_path.name,
                    "primary_sources": int(len(inventory.get("primary_sources", []))),
                    "secondary_sources": int(len(inventory.get("secondary_sources", []))),
                    "tertiary_sources": int(len(inventory.get("tertiary_sources", []))),
                    "other_sources": int(len(inventory.get("other_sources", []))),
                    "mode": "ground_truth_override_for_primary_and_secondary",
                }
                logger.info(
                    "Reference ground-truth inventory loaded into POI registry: %s primary sources, %s secondary sources.",
                    parsing["reference_inventory"]["primary_sources"],
                    parsing["reference_inventory"]["secondary_sources"],
                )
            except Exception as exc:
                logger.error("Failed to merge reference inventory into POI registry. Error: %s", exc)
        else:
            parsing["reference_inventory"] = {"mode": "not_found", "source_file": self.reference_inventory_path.name}

        if (
            _strict_approved_registry_required()
            and self.maps_candidate_registry_path is not None
            and self.maps_candidate_registry_path.exists()
        ):
            land_intel_discovery = {
                "status": "delegated_to_phase0_approved_registry",
                "query_summaries": [],
                "sites": [],
                "supplemental_sites": [],
                "counts": {"sites": 0, "supplemental_sites": 0},
            }
        else:
            land_intel_discovery = self._run_land_intel_discovery(
                graph=graph,
                named_sites=named_sites,
                parcel_nodes=parcel_nodes,
                secondary_nodes=secondary_nodes,
                parsing=parsing,
                allow_inventory_fallback=should_merge_reference_inventory,
            )
        approved_maps_candidates = self._merge_approved_maps_candidates(
            graph=graph,
            named_sites=named_sites,
            parcel_nodes=parcel_nodes,
            secondary_nodes=secondary_nodes,
            parsing=parsing,
        )

        poi_node_ids = sorted(set(parcel_nodes) | set(secondary_nodes) | set(port_nodes))
        payload = {
            "parcel_nodes": parcel_nodes,
            "secondary_nodes": secondary_nodes,
            "port_nodes": port_nodes,
            "poi_node_ids": poi_node_ids,
            "named_sites": named_sites,
            "counts": {
                "primary": int(len(parcel_nodes)),
                "secondary": int(len(secondary_nodes)),
                "ports": int(len(port_nodes)),
                "pois": int(len(poi_node_ids)),
                "primary_sources": int(
                    parsing.get("reference_inventory", {}).get("primary_sources", len(parcel_nodes))
                ),
                "secondary_sources": int(
                    parsing.get("reference_inventory", {}).get("secondary_sources", len(secondary_nodes))
                ),
            },
            "parsing": parsing,
            "land_intel_discovery": land_intel_discovery,
            "approved_maps_candidates": approved_maps_candidates,
        }
        dynamic_poi_payload = {
            "anchor_site": {
                "lat": float(self.anchor_site[0]),
                "lon": float(self.anchor_site[1]),
                "radius_km": self.anchor_radius_km,
            } if self.anchor_site else None,
            "provider_overrides": getattr(self.run_context, "provider_overrides", {}) or {},
            "discovery_plan": self.heuristic_land_plan,
            "query_summaries": land_intel_discovery.get("query_summaries", []),
            "sites": land_intel_discovery.get("sites", []),
            "supplemental_sites": land_intel_discovery.get("supplemental_sites", []),
            "counts": land_intel_discovery.get("counts", {}),
            "approved_maps_candidates": approved_maps_candidates,
        }
        self.poi_count = int(len(poi_node_ids))
        self.port_count = int(len(port_nodes))
        self._write_payload(dynamic_poi_payload, self.dynamic_poi_output_path)
        return payload

    def _write_payload(self, payload: dict[str, Any], target_path: Path) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with open(target_path, "w", encoding="utf-8") as file_obj:
            json.dump(payload, file_obj, indent=2)

    def execute(self, graph=None) -> dict[str, Any]:
        """Build or load the canonical POI registry.

        In the new Phase-0-first architecture, callers should pass an
        approved candidate registry via ``REOS_MAPS_CANDIDATE_REGISTRY``.
        When ``REOS_REQUIRE_APPROVED_REGISTRY=1`` we enforce that strictly
        before doing any expensive work; otherwise we delegate to the
        legacy inline fallback (with a one-time DeprecationWarning).
        """

        if _strict_approved_registry_required():
            if self.maps_candidate_registry_path is None:
                raise RuntimeError(
                    "PoiRegistryBuilder requires REOS_MAPS_CANDIDATE_REGISTRY to "
                    "be set when REOS_REQUIRE_APPROVED_REGISTRY=1. Run Phase 0 "
                    "(LandIntel discovery) before invoking this stage. If you "
                    "are running from the CLI, prefer "
                    "`python -m src.pipeline_orchestrator --approval-mode "
                    "auto_approve_all` which executes Phase 0 + approval gate "
                    "automatically."
                )
            if not self.maps_candidate_registry_path.exists():
                raise FileNotFoundError(
                    f"Approved candidate registry not found at "
                    f"{self.maps_candidate_registry_path}. The path is set but "
                    "the file does not exist. Re-run Phase 0 or correct the "
                    "REOS_MAPS_CANDIDATE_REGISTRY value."
                )

        if graph is None:
            graph = ox.load_graphml(self.metric_graph_path)
        cache_inputs = self._cache_inputs()
        cache_entry = self.cache_manager.entry("poi_registry", cache_inputs)
        self.cache_key = cache_entry.cache_key

        if self.cache_manager.is_hit(cache_entry, ["poi_registry.json"]):
            self.cache_hit = True
            self.cache_manager.materialize_into_run(cache_entry, files={"poi_registry.json": self.output_path})
            payload = load_poi_registry(self.output_path)
            self._write_payload(payload, self.compat_output_path)
            self.poi_count = int(len(payload.get("poi_node_ids", [])))
            self.port_count = int(len(payload.get("port_nodes", [])))
            return payload

        payload = self._parse_client_data(graph)
        self._write_payload(payload, self.output_path)
        self._write_payload(payload, self.compat_output_path)

        cache_entry.directory.mkdir(parents=True, exist_ok=True)
        self._write_payload(payload, cache_entry.artifact_path("poi_registry.json"))
        self.cache_manager.write_manifest(
            cache_entry,
            cache_inputs=cache_inputs,
            artifacts={"poi_registry.json": cache_entry.artifact_path("poi_registry.json")},
        )
        return payload
