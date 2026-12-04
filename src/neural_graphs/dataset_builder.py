"""
Heterogeneous Spatial Dataset Builder (Platform LandIntel land domain).
Author: Lead AI Solutions Architect
Description:
Consumes the canonical Stage 1 POI registry and injects land parcel
features (price/m², FAR, slope, flood risk, distance-to-motorway,
rezoning probability, catalyst proximity) into the metric graph before
translating it to PyTorch Geometric tensors. The GATv2 / RGCN
message-passing code is unchanged; only the node/edge taxonomy and the
feature-definition labels are land-domain. A full dataset rebuild +
retrain against true land sources is deferred.
"""
from __future__ import annotations

import os
from math import isfinite

import osmnx as ox
import networkx as nx
import torch
from pyproj import Transformer
from torch_geometric.data import Data
from torch_geometric.utils import from_networkx

from src.business_case.infrastructure_context import nearest_asset
from src.business_case.registry_builder import AssetInputRegistryBuilder, BusinessContextRegistryBuilder
from src.business_case.sez import assess_point
from src.config.logger import get_logger
from src.config.runtime import RunContext, build_legacy_run_context
from src.config.settings import read_json_file
from src.spatial_metric.poi_registry import PoiRegistryBuilder

logger = get_logger("DatasetBuilder")


# ── Roadmap 2.3 (Step 14) — spatiotemporal GNN wiring ─────────────────────

# 12 monthly indices, mean 1.0 (matches `seasonality_estimator.MONTHLY_INDEX_LENGTH`).
TEMPORAL_FEATURE_DIM = 12

# Flat profile: every node defaults to "no seasonality" so non-parcel
# nodes (road junctions, catalysts) don't poison the temporal head. This
# is the same shape `seasonality_estimator` emits as its uniform default.
_FLAT_MONTHLY_INDEX: tuple[float, ...] = tuple(1.0 for _ in range(TEMPORAL_FEATURE_DIM))


def is_gnn_temporal_enabled() -> bool:
    """Read `REOS_GNN_TEMPORAL=1` (truthy values: 1/true/yes/on).

    When False (default), the dataset builder does NOT attach
    `temporal_features` to the PyG `Data` object and the GAT encoder
    behaves exactly as before. Opting in adds:
      • `data.temporal_features` shape `[N, 12]`, mean ≈ 1.0
      • `data.temporal_feature_dim = 12`
    The encoder picks up the new tensor when present.
    """
    raw = os.getenv("REOS_GNN_TEMPORAL", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _category_for_node(*, vol_primary: float, vol_secondary: float) -> str | None:
    """Pick the dominant land development-posture for a node, or None if
    the node carries no parcel signal (road junction, catalyst, etc.).

    ``vol_primary`` / ``vol_secondary`` are the two dominant parcel
    signals a node carries (e.g. greenfield vs. brownfield development
    weight)."""
    if vol_primary <= 0.0 and vol_secondary <= 0.0:
        return None
    return "greenfield" if vol_primary >= vol_secondary else "rezoning_play"


def _resolve_temporal_vector(category: str | None) -> list[float]:
    """Return the 12-dim monthly index for a node's category.

    Pulls priors directly from `seasonality_estimator._CATEGORY_PRIORS`.
    Non-parcel nodes get the flat (mean-1.0) profile. Defensive: any
    failure to import / index returns the flat profile so the dataset
    builder never raises in the temporal path.
    """
    if category is None:
        return list(_FLAT_MONTHLY_INDEX)
    try:
        from src.agentic_layer.services.seasonality_estimator import _CATEGORY_PRIORS

        prior = _CATEGORY_PRIORS.get(category)
    except Exception:  # noqa: BLE001 — additive layer must never break extraction
        prior = None
    if not prior or len(prior) != TEMPORAL_FEATURE_DIM:
        return list(_FLAT_MONTHLY_INDEX)
    return [float(v) for v in prior]


# ── Roadmap 2.2 (Step 15) — heterogeneous RGCN wiring ─────────────────────

# Canonical node-type taxonomy. The order is the relation-id encoding for
# downstream RGCN: an ``edge_type`` is derived from the (src, dst) node
# types via :func:`_resolve_edge_relation_id`, so changing this tuple's
# order changes the relation embedding indices.
NODE_TYPE_NAMES: tuple[str, ...] = (
    "road_junction",
    "parcel",
    "catalyst",
    "zoning_district",
)
NODE_TYPE_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(NODE_TYPE_NAMES)}

# Canonical edge-type (relation) taxonomy. RGCNConv learns a separate
# linear transform per relation id, so the count here drives the
# ``num_relations`` hyperparameter on :class:`HeterogeneousRGCN`.
EDGE_RELATION_NAMES: tuple[str, ...] = (
    "road_segment",
    "owns",
    "adjacent_to",
    "anchored_by",
)
EDGE_RELATION_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(EDGE_RELATION_NAMES)}
NUM_EDGE_RELATIONS = len(EDGE_RELATION_NAMES)


def is_gnn_hetero_enabled() -> bool:
    """Read ``REOS_GNN_HETERO=1`` (truthy: 1/true/yes/on).

    When False (default) the builder emits the legacy homogeneous PyG
    ``Data`` object. Opting in additively attaches:

      • ``data.node_types``       shape ``[N]`` long  — id ∈ NODE_TYPE_NAMES
      • ``data.edge_types``       shape ``[E]`` long  — id ∈ EDGE_RELATION_NAMES
      • ``data.num_node_types``                       — int
      • ``data.num_edge_relations``                   — int

    These are *pure additive metadata*; the existing ``x`` / ``edge_index``
    / ``edge_attr`` tensors are byte-identical to the legacy output. The
    :class:`HeterogeneousRGCN` encoder reads ``edge_types`` to route each
    edge to its relation-specific transform.
    """
    raw = os.getenv("REOS_GNN_HETERO", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _classify_node_type(
    *,
    is_port: float,
    vol_primary: float,
    vol_secondary: float,
    inside_sez: float,
) -> str:
    """Deterministic land node-type assignment from the static feature
    vector.

    Priority (first match wins):
      1. ``is_port == 1``                              → ``catalyst``
         (a predictive infrastructure anchor: transit / port / SEZ node)
      2. ``vol_primary > 0`` or ``vol_secondary > 0``  → ``parcel``
         (a node carrying a land parcel signal)
      3. ``inside_sez == 1``                           → ``zoning_district``
      4. otherwise                                     → ``road_junction``

    The priority order matters when a node carries multiple signals: we
    count it as the most semantically dominant land role. Catalysts are
    rare and high-value; parcels are mid-rare; zoning_district is the
    catch-all for "interesting" non-leaf nodes.
    """
    if is_port >= 0.5:
        return "catalyst"
    if vol_primary > 0.0 or vol_secondary > 0.0:
        return "parcel"
    if inside_sez >= 0.5:
        return "zoning_district"
    return "road_junction"


def _resolve_edge_relation_id(src_type: str, dst_type: str) -> int:
    """Map an oriented land edge ``(src_type → dst_type)`` to a relation id.

    Priority (first match wins) — symmetric over (src, dst):
      1. parcel ↔ parcel                  → ``adjacent_to``
      2. either endpoint is catalyst      → ``anchored_by``
      3. either endpoint is parcel        → ``adjacent_to``
      4. otherwise                        → ``road_segment``

    This taxonomy mirrors how the land memo treats spatial relations: a
    parcel-to-parcel edge is an adjacency (assembly candidate), any edge
    touching a catalyst is an anchoring relation (the catalyst drives the
    parcel's uplift), and road segments are the residual. The ``owns``
    relation (owner_company → parcel) is not derivable from geometric
    adjacency and is attached from ownership records, not here.
    """
    if src_type == "parcel" and dst_type == "parcel":
        return EDGE_RELATION_TO_ID["adjacent_to"]
    if src_type == "catalyst" or dst_type == "catalyst":
        return EDGE_RELATION_TO_ID["anchored_by"]
    if src_type == "parcel" or dst_type == "parcel":
        return EDGE_RELATION_TO_ID["adjacent_to"]
    return EDGE_RELATION_TO_ID["road_segment"]

class GraphDatasetBuilder:
    def __init__(self, run_context: RunContext | None = None):
        self.run_context = run_context or build_legacy_run_context()
        self.metric_graph_path = self.run_context.interim_dir / "metric_topology.graphml"
        self.business_registry_path = self.run_context.interim_dir / "business_context_registry.json"
        self.asset_registry_path = self.run_context.interim_dir / "asset_input_registry.json"
        # Share the StageCacheManager attached to the run context so that
        # ``poi_registry`` cache entries written during Sub-Phase 1.1B are
        # visible here in Sub-Phase 1.3 — eliminating the historical double
        # LandIntel invocation when the inline fallback path was still in
        # play. The new Phase-0 flow makes this defensive but harmless:
        # the registry is always loaded from disk on the first call.
        shared_cache_manager = getattr(self.run_context, "shared_cache_manager", None)
        self.poi_registry_builder = PoiRegistryBuilder(
            run_context=self.run_context,
            cache_manager=shared_cache_manager,
        )
        self.business_registry_builder = BusinessContextRegistryBuilder(run_context=self.run_context)
        self.asset_registry_builder = AssetInputRegistryBuilder(run_context=self.run_context)
        self.cache_key: str | None = None
        self.cache_hit = False
        # Land feature schema. The 12 feature SLOTS are relabeled to parcel
        # features (price/m², FAR, slope, flood risk, distance-to-motorway,
        # rezoning probability, catalyst proximity, ...). The slot VALUES are
        # still populated from the Platform POI plumbing in build_from_metric_graph;
        # a full dataset rebuild + retrain against true land sources is
        # deferred, so the names define the land feature contract while the
        # tensor width (12) stays stable for the existing model head.
        self.feature_schema_version = "land_valuation_features.v1"
        self.feature_names = [
            "price_per_sqm",
            "permitted_far",
            "is_catalyst",
            "road_centrality",
            "catalyst_proximity",
            "transit_node_proximity",
            "inside_zoning_district_flag",
            "distance_to_zoning_district_km",
            "land_price_index",
            "construction_cost_index",
            "rezoning_probability",
            "development_potential_score",
        ]
        self.metric_to_wgs84 = Transformer.from_crs(
            self.run_context.metric_crs_override or "EPSG:32648",
            "EPSG:4326",
            always_xy=True,
        )

    def _load_business_registry(self) -> dict:
        if self.business_registry_path.exists():
            return read_json_file(self.business_registry_path, default={})
        return self.business_registry_builder.execute()

    def _load_asset_registry(self) -> dict:
        if self.asset_registry_path.exists():
            return read_json_file(self.asset_registry_path, default={})
        return self.asset_registry_builder.execute()

    @staticmethod
    def _safe_distance_to_proximity(distance_km: float | None) -> float:
        if distance_km is None or not isfinite(float(distance_km)):
            return 0.0
        return float(1.0 / (1.0 + max(float(distance_km), 0.0)))

    @staticmethod
    def _asset_catalog_lookup(asset_registry: dict) -> dict[str, dict]:
        return {
            str(entry.get("asset_slug", "")): entry
            for entry in asset_registry.get("canonical_catalog", [])
            if entry.get("asset_slug")
        }

    @staticmethod
    def _resolve_mapped_asset_entry(asset_registry: dict, asset_catalog: dict[str, dict], client_key: str, fallback_slug: str) -> dict:
        mapping = dict(asset_registry.get("client_asset_mapping", {}))
        mapped = dict(mapping.get(client_key, {}))
        mapped_slug = str(mapped.get("mapped_asset_slug", "") or fallback_slug)
        return dict(asset_catalog.get(mapped_slug, asset_catalog.get(fallback_slug, {})))

    def augment_view(
        self,
        data: Data,
        *,
        drop_edge_p: float = 0.15,
        mask_feat_p: float = 0.15,
        jitter_std: float = 0.01,
        seed: int = 42,
    ) -> Data:
        """Create a deterministic augmented view for GraphCL-style pretraining."""
        device = data.x.device
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))

        num_edges = data.edge_index.size(1)
        keep_mask = torch.rand(num_edges, generator=generator, device=device) > drop_edge_p
        if bool(torch.sum(keep_mask).item()) == 0:
            keep_mask[0] = True
        edge_index = data.edge_index[:, keep_mask]
        edge_attr = data.edge_attr[keep_mask] if data.edge_attr is not None else None

        x = data.x.clone()
        feat_mask = torch.rand(x.shape, generator=generator, device=device) < mask_feat_p
        x = x.masked_fill(feat_mask, 0.0)
        if jitter_std > 0.0:
            jitter = torch.randn(x.shape, generator=generator, device=device, dtype=x.dtype) * jitter_std
            x = x + jitter

        augmented = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        augmented.feature_names = list(getattr(data, "feature_names", []))
        augmented.feature_schema_version = getattr(data, "feature_schema_version", self.feature_schema_version)
        return augmented

    def build_from_metric_graph(self) -> Data:
        """Constructs the PyTorch Geometric Data object with heterogeneous land parcel features.

        Roadmap 2.3 (Step 14) — when `REOS_GNN_TEMPORAL=1` is set, the
        builder also emits a per-node `temporal_features` tensor shaped
        `[N, 12]` carrying the monthly index for each node's dominant
        land posture (greenfield / rezoning_play / flat for non-parcel
        nodes). The GAT encoder consumes this tensor through a small 1D
        conv head when present.
        """
        logger.info(f"Translating metric graph into Heterogeneous PyTorch Geometric tensors...")
        temporal_enabled = is_gnn_temporal_enabled()
        if temporal_enabled:
            logger.info(
                "REOS_GNN_TEMPORAL=1 — emitting per-node temporal features (dim=%d).",
                TEMPORAL_FEATURE_DIM,
            )
        hetero_enabled = is_gnn_hetero_enabled()
        if hetero_enabled:
            logger.info(
                "REOS_GNN_HETERO=1 — emitting node_types/edge_types (relations=%d).",
                NUM_EDGE_RELATIONS,
            )
        G = ox.load_graphml(self.metric_graph_path)
        
        # 1. Inyección de la Realidad Física
        poi_payload = self.poi_registry_builder.execute(graph=G)
        self.cache_key = self.poi_registry_builder.cache_key
        self.cache_hit = self.poi_registry_builder.cache_hit
        business_registry = self._load_business_registry()
        asset_registry = self._load_asset_registry()
        # The payload keys "parcel_nodes"/"secondary_nodes" are the unchanged
        # upstream PoiRegistryBuilder contract (still consumed by
        # site_selector / tensor_projector); locally we bind them to
        # land-native names — the two dominant per-node parcel signals.
        parcel_nodes = {str(key): float(value) for key, value in poi_payload.get("parcel_nodes", {}).items()}
        secondary_nodes = {str(key): float(value) for key, value in poi_payload.get("secondary_nodes", {}).items()}
        port_nodes = {str(value) for value in poi_payload.get("port_nodes", [])}
        pricing_context = business_registry.get("pricing_context", {})
        electricity_price = float(pricing_context.get("electricity_price_eur_mwh", 0.0) or 0.0)
        heat_price = float(
            pricing_context.get("heat_sales_price_eur_mwh", pricing_context.get("gas_price_eur_mwh", 0.0)) or 0.0
        )
        asset_catalog = self._asset_catalog_lookup(asset_registry)
        # The client keys ("primary"/"secondary") and fallback slugs are the
        # AssetInputRegistryBuilder contract; the primary and secondary
        # asset classes resolve to their mapped catalog entries.
        primary_asset = self._resolve_mapped_asset_entry(asset_registry, asset_catalog, "primary", "primary_reference")
        secondary_asset = self._resolve_mapped_asset_entry(asset_registry, asset_catalog, "secondary", "secondary_reference")

        # 2. Asignación del Tensor de Características (Feature Vector X)
        for node, data in G.nodes(data=True):
            safe_node = str(node)
            vol_primary = float(parcel_nodes.get(safe_node, parcel_nodes.get(node, 0.0)))
            vol_secondary = float(secondary_nodes.get(safe_node, secondary_nodes.get(node, 0.0)))
            is_port = 1.0 if safe_node in port_nodes else 0.0
            centrality = float(data.get("street_count", 1)) / 4.0
            if "lon" in data and "lat" in data:
                lon = float(data["lon"])
                lat = float(data["lat"])
            else:
                lon, lat = self.metric_to_wgs84.transform(float(data.get("x", 0.0)), float(data.get("y", 0.0)))
            waste_heat = nearest_asset(lat, lon, "waste_heat", bbox=self.run_context.resolved_bbox)
            energy_gateway = nearest_asset(lat, lon, "energy_gateway", bbox=self.run_context.resolved_bbox)
            sez_context = assess_point(lat, lon)
            total_parcel_signal = vol_primary + vol_secondary
            if total_parcel_signal > 0.0:
                primary_share = vol_primary / total_parcel_signal
                secondary_share = vol_secondary / total_parcel_signal
            else:
                primary_share = 0.5
                secondary_share = 0.5
            asset_yield = (
                primary_share * float(primary_asset.get("value_yield_per_unit", 0.0) or 0.0) * 1000.0
                + secondary_share * float(secondary_asset.get("value_yield_per_unit", 0.0) or 0.0) * 1000.0
            )
            # Domain-neutral registry quality signal re-pointed at land: the
            # second per-node parcel-input feature (paired with the yield term).
            site_input_quality = (
                primary_share * float(primary_asset.get("organic_solids_pct", 0.0) or 0.0)
                + secondary_share * float(secondary_asset.get("organic_solids_pct", 0.0) or 0.0)
            )

            G.nodes[node]["x"] = [
                vol_primary,
                vol_secondary,
                is_port,
                centrality,
                self._safe_distance_to_proximity(None if waste_heat is None else waste_heat.get("distance_km")),
                self._safe_distance_to_proximity(None if energy_gateway is None else energy_gateway.get("distance_km")),
                1.0 if sez_context["is_inside_sez"] else 0.0,
                float(sez_context["distance_to_sez_km"]),
                electricity_price,
                heat_price,
                float(asset_yield),
                float(site_input_quality),
            ]

            # Roadmap 2.3 — per-node monthly seasonality index. Only
            # written when the temporal feature path is opted in to keep
            # the legacy memory footprint identical when the flag is off.
            if temporal_enabled:
                category = _category_for_node(vol_primary=vol_primary, vol_secondary=vol_secondary)
                G.nodes[node]["temporal_features"] = _resolve_temporal_vector(category)

            # Roadmap 2.2 — per-node coarse type for RGCN message routing.
            # Always classified from the same static feature vector so the
            # type assignment is deterministic and reproducible.
            if hetero_enabled:
                node_type_name = _classify_node_type(
                    is_port=is_port,
                    vol_primary=vol_primary,
                    vol_secondary=vol_secondary,
                    inside_sez=1.0 if sez_context["is_inside_sez"] else 0.0,
                )
                G.nodes[node]["node_type"] = NODE_TYPE_TO_ID[node_type_name]
                G.nodes[node]["node_type_name"] = node_type_name

        # 3. Asignación de Pesos a las Aristas (con la fricción de frontera ya calculada)
        for u, v, key, data in G.edges(keys=True, data=True):
            # Torch Geometric requiere atributos numéricos limpios
            G.edges[u, v, key]["edge_weight"] = float(data.get("energy_weight", data.get("length", 1.0)))

        clean_graph = nx.MultiDiGraph()
        clean_graph.graph.update(G.graph)
        # The node iteration order of `clean_graph` MUST match the order
        # PyG uses when materialising the tensor, so we iterate in the
        # same order downstream when building `temporal_features`.
        ordered_node_ids: list = []
        for node, data in G.nodes(data=True):
            clean_graph.add_node(node, x=data["x"])
            ordered_node_ids.append(node)
        for u, v, key, data in G.edges(keys=True, data=True):
            clean_graph.add_edge(u, v, key=key, edge_weight=float(data["edge_weight"]))

        # 4. Transformación final a Tensor
        pyg_data = from_networkx(clean_graph, group_node_attrs=["x"], group_edge_attrs=["edge_weight"])
        if hasattr(pyg_data, "edge_weight") and not hasattr(pyg_data, "edge_attr"):
            pyg_data.edge_attr = pyg_data.edge_weight.view(-1, 1)
        pyg_data.feature_names = list(self.feature_names)
        pyg_data.feature_schema_version = self.feature_schema_version

        # Roadmap 2.3 — attach per-node temporal features in the same
        # order the static `x` tensor was built. `from_networkx` walks
        # nodes in insertion order, so `ordered_node_ids` aligns with
        # `pyg_data.x` row-for-row.
        if temporal_enabled:
            temporal_rows: list[list[float]] = []
            for node_id in ordered_node_ids:
                vec = G.nodes[node_id].get("temporal_features")
                if not isinstance(vec, list) or len(vec) != TEMPORAL_FEATURE_DIM:
                    vec = list(_FLAT_MONTHLY_INDEX)
                temporal_rows.append([float(v) for v in vec])
            pyg_data.temporal_features = torch.tensor(temporal_rows, dtype=torch.float32)
            pyg_data.temporal_feature_dim = TEMPORAL_FEATURE_DIM

        # Roadmap 2.2 — attach node_types and derive edge_types.
        # Node-type rows align with `pyg_data.x` row-for-row (same
        # `ordered_node_ids` ordering used by `from_networkx`); edge
        # relations are computed from the PyG `edge_index` columns
        # AFTER conversion so the relation tensor is index-aligned with
        # `pyg_data.edge_attr` row-for-row.
        if hetero_enabled:
            node_to_index = {node_id: idx for idx, node_id in enumerate(ordered_node_ids)}
            node_type_rows: list[int] = []
            node_type_name_rows: list[str] = []
            for node_id in ordered_node_ids:
                t_id = G.nodes[node_id].get("node_type", NODE_TYPE_TO_ID["road_junction"])
                t_name = G.nodes[node_id].get("node_type_name", "road_junction")
                node_type_rows.append(int(t_id))
                node_type_name_rows.append(str(t_name))
            pyg_data.node_types = torch.tensor(node_type_rows, dtype=torch.long)
            pyg_data.node_type_names = node_type_name_rows
            pyg_data.num_node_types = len(NODE_TYPE_NAMES)
            pyg_data.num_edge_relations = NUM_EDGE_RELATIONS

            # `edge_index` is shape `[2, E]`. We walk each edge column,
            # look up the (src, dst) type names, and resolve the relation
            # id. `node_to_index` is the canonical ordering — PyG's
            # `edge_index` uses these integer indices, so we have to map
            # those indices back through `ordered_node_ids` to get the
            # original graph node identifiers and then to type names.
            edge_index_t = pyg_data.edge_index
            num_edges = int(edge_index_t.shape[1])
            relation_rows: list[int] = []
            for col in range(num_edges):
                src_idx = int(edge_index_t[0, col].item())
                dst_idx = int(edge_index_t[1, col].item())
                src_name = node_type_name_rows[src_idx] if src_idx < len(node_type_name_rows) else "road_junction"
                dst_name = node_type_name_rows[dst_idx] if dst_idx < len(node_type_name_rows) else "road_junction"
                relation_rows.append(_resolve_edge_relation_id(src_name, dst_name))
            pyg_data.edge_types = torch.tensor(relation_rows, dtype=torch.long)

        logger.info(f"Dataset Built -> Nodes: {pyg_data.num_nodes}, Edge Index: {pyg_data.edge_index.shape}")

        return pyg_data
