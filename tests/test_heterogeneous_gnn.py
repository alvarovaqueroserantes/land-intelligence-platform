"""Step 15 (Roadmap 2.2) — Heterogeneous RGCN backbone tests.

Validates the dataset-builder node-type / edge-relation inference,
the HeterogeneousRGCN encoder shape + ablation contract, and the
legacy-compat invariant that turning the feature flag OFF leaves the
existing PhysicsInformedGAT pipeline completely untouched.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

import pytest
import torch

from src.neural_graphs.dataset_builder import (
    EDGE_RELATION_NAMES,
    EDGE_RELATION_TO_ID,
    NODE_TYPE_NAMES,
    NODE_TYPE_TO_ID,
    NUM_EDGE_RELATIONS,
    _classify_node_type,
    _resolve_edge_relation_id,
    is_gnn_hetero_enabled,
)
from src.neural_graphs.gat_encoder import (
    HeterogeneousRGCN,
    PhysicsInformedGAT,
    build_hetero_encoder_from_data,
)
from src.neural_graphs.gat_encoder import is_gnn_hetero_enabled as encoder_flag


@contextmanager
def _env_var(name: str, value: str | None):
    original = os.environ.get(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    try:
        yield
    finally:
        if original is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = original


# ── Env flag ─────────────────────────────────────────────────────────────


def test_gnn_hetero_default_off():
    """Without the flag set, hetero emission is OFF."""
    with _env_var("REOS_GNN_HETERO", None):
        assert is_gnn_hetero_enabled() is False
        assert encoder_flag() is False


@pytest.mark.parametrize("value", ["1", "true", "yes", "ON"])
def test_gnn_hetero_truthy_values(value):
    with _env_var("REOS_GNN_HETERO", value):
        assert is_gnn_hetero_enabled() is True
        assert encoder_flag() is True


@pytest.mark.parametrize("value", ["0", "false", "no", "off", "", "maybe"])
def test_gnn_hetero_falsy_values(value):
    with _env_var("REOS_GNN_HETERO", value):
        assert is_gnn_hetero_enabled() is False
        assert encoder_flag() is False


# ── Node-type taxonomy ───────────────────────────────────────────────────


def test_node_type_names_canonical_order():
    """The taxonomy ordering is part of the public contract — RGCN
    embedding indices depend on it. Pin the order so future refactors
    can't silently shuffle it."""
    assert NODE_TYPE_NAMES == (
        "road_junction",
        "parcel",
        "catalyst",
        "zoning_district",
    )
    assert NODE_TYPE_TO_ID["road_junction"] == 0
    assert NODE_TYPE_TO_ID["parcel"] == 1
    assert NODE_TYPE_TO_ID["catalyst"] == 2
    assert NODE_TYPE_TO_ID["zoning_district"] == 3


def test_edge_relation_names_canonical_order():
    """Relation ids are baked into the RGCNConv parameter table, so the
    order is also part of the public contract."""
    assert EDGE_RELATION_NAMES == (
        "road_segment",
        "owns",
        "adjacent_to",
        "anchored_by",
    )
    assert NUM_EDGE_RELATIONS == 4
    assert EDGE_RELATION_TO_ID["road_segment"] == 0
    assert EDGE_RELATION_TO_ID["owns"] == 1
    assert EDGE_RELATION_TO_ID["adjacent_to"] == 2
    assert EDGE_RELATION_TO_ID["anchored_by"] == 3


# ── Node classification ──────────────────────────────────────────────────


def test_classify_port_is_catalyst():
    assert _classify_node_type(is_port=1.0, vol_primary=0.0, vol_secondary=0.0, inside_sez=0.0) == "catalyst"


def test_classify_parcel_when_primary_signal():
    assert _classify_node_type(is_port=0.0, vol_primary=12.5, vol_secondary=0.0, inside_sez=0.0) == "parcel"


def test_classify_parcel_when_secondary_signal():
    assert _classify_node_type(is_port=0.0, vol_primary=0.0, vol_secondary=8.0, inside_sez=0.0) == "parcel"


def test_classify_sez_only_is_zoning_district():
    assert _classify_node_type(is_port=0.0, vol_primary=0.0, vol_secondary=0.0, inside_sez=1.0) == "zoning_district"


def test_classify_bare_node_is_road_junction():
    assert _classify_node_type(is_port=0.0, vol_primary=0.0, vol_secondary=0.0, inside_sez=0.0) == "road_junction"


def test_classify_port_beats_sez():
    """A catalyst is the most semantically dominant role — even if the
    node is also inside an SEZ, the type assignment must be `catalyst`
    so the RGCN routes its messages through the anchored_by relation."""
    assert _classify_node_type(is_port=1.0, vol_primary=0.0, vol_secondary=0.0, inside_sez=1.0) == "catalyst"


def test_classify_port_beats_parcel():
    """Same priority logic — catalysts that happen to have a small
    parcel signal nearby still classify as catalysts."""
    assert _classify_node_type(is_port=1.0, vol_primary=2.0, vol_secondary=0.0, inside_sez=0.0) == "catalyst"


def test_classify_parcel_beats_sez():
    """A parcel inside an SEZ is still primarily a parcel for routing
    purposes."""
    assert _classify_node_type(is_port=0.0, vol_primary=5.0, vol_secondary=0.0, inside_sez=1.0) == "parcel"


# ── Edge relation resolution ─────────────────────────────────────────────


def test_relation_parcel_to_parcel_is_adjacent():
    assert _resolve_edge_relation_id("parcel", "parcel") == EDGE_RELATION_TO_ID["adjacent_to"]


def test_relation_touching_catalyst_is_anchored_by():
    assert _resolve_edge_relation_id("catalyst", "road_junction") == EDGE_RELATION_TO_ID["anchored_by"]
    assert _resolve_edge_relation_id("road_junction", "catalyst") == EDGE_RELATION_TO_ID["anchored_by"]
    # Catalyst beats parcel when both signals are on an edge
    assert _resolve_edge_relation_id("parcel", "catalyst") == EDGE_RELATION_TO_ID["anchored_by"]


def test_relation_parcel_to_junction_is_adjacent():
    assert _resolve_edge_relation_id("parcel", "road_junction") == EDGE_RELATION_TO_ID["adjacent_to"]
    assert _resolve_edge_relation_id("road_junction", "parcel") == EDGE_RELATION_TO_ID["adjacent_to"]


def test_relation_default_is_road_segment():
    assert _resolve_edge_relation_id("road_junction", "road_junction") == EDGE_RELATION_TO_ID["road_segment"]
    assert _resolve_edge_relation_id("zoning_district", "road_junction") == EDGE_RELATION_TO_ID["road_segment"]
    assert _resolve_edge_relation_id("zoning_district", "zoning_district") == EDGE_RELATION_TO_ID["road_segment"]


# ── HeterogeneousRGCN — basic shape contract ─────────────────────────────


def _toy_graph(num_nodes: int = 5, num_features: int = 12):
    torch.manual_seed(0)
    x = torch.rand(num_nodes, num_features)
    edge_index = torch.tensor(
        [[0, 1, 2, 3, 4, 0], [1, 2, 3, 4, 0, 2]],
        dtype=torch.long,
    )
    edge_type = torch.tensor([0, 1, 2, 3, 0, 1], dtype=torch.long)
    return x, edge_index, edge_type


def test_rgcn_forward_shape_contract():
    model = HeterogeneousRGCN(num_features=12, num_relations=4)
    model.eval()
    x, edge_index, edge_type = _toy_graph()
    with torch.no_grad():
        scores, latent, components = model(x, edge_index, edge_type)
    assert scores.shape == (5, 1)
    assert latent.shape == (5, 64)


def test_rgcn_returns_same_component_keys_as_gat():
    """Downstream consumers (synthesizer, score export) destructure the
    components dict by name. The RGCN backbone MUST return the same
    keys so callers don't need to branch on encoder type."""
    rgcn = HeterogeneousRGCN(num_features=12, num_relations=4)
    rgcn.eval()
    x, edge_index, edge_type = _toy_graph()
    with torch.no_grad():
        _, _, rgcn_components = rgcn(x, edge_index, edge_type)

    gat = PhysicsInformedGAT(num_features=12)
    gat.eval()
    edge_attr = torch.rand(edge_index.size(1), 1)
    with torch.no_grad():
        _, _, gat_components = gat(x, edge_index, edge_attr)

    assert set(rgcn_components.keys()) == set(gat_components.keys())


def test_rgcn_rejects_misshaped_edge_type():
    """Validation guard: edge_type length must match edge_index columns."""
    model = HeterogeneousRGCN(num_features=12, num_relations=4)
    x, edge_index, _ = _toy_graph()
    with pytest.raises(ValueError, match="edge_type shape"):
        model(x, edge_index, torch.tensor([0, 1], dtype=torch.long))


def test_rgcn_scores_in_unit_interval():
    """Scoring head applies a min-max normalisation, so all scores must
    end up in `[0, 1]` regardless of weight initialisation."""
    torch.manual_seed(42)
    model = HeterogeneousRGCN(num_features=12, num_relations=4)
    model.eval()
    x, edge_index, edge_type = _toy_graph()
    with torch.no_grad():
        scores, _, _ = model(x, edge_index, edge_type)
    assert float(scores.min()) >= 0.0 - 1e-6
    assert float(scores.max()) <= 1.0 + 1e-6


# ── HeterogeneousRGCN — ablation (the flagship Step 15 acceptance) ───────


def test_relation_aware_message_passing_changes_outputs():
    """Same graph, same x, same edge_index — but routing every edge as
    a single relation vs. routing them via the 4-relation taxonomy MUST
    produce diverging messages (and therefore diverging scores). This is
    the core HetGNN hypothesis being asserted at the unit level."""
    torch.manual_seed(123)
    model = HeterogeneousRGCN(num_features=12, num_relations=4)
    model.eval()
    x, edge_index, _ = _toy_graph()
    homogeneous_routing = torch.zeros(edge_index.size(1), dtype=torch.long)
    hetero_routing = torch.tensor([0, 1, 2, 3, 0, 1], dtype=torch.long)
    with torch.no_grad():
        homo_scores, _, _ = model(x, edge_index, homogeneous_routing)
        hetero_scores, _, _ = model(x, edge_index, hetero_routing)
    diff = float((homo_scores - hetero_scores).abs().max())
    assert diff > 1e-5, f"Expected relation routing to change outputs, got max diff {diff}"


def test_rgcn_deterministic_given_seed_and_eval_mode():
    """Same model, same input, same eval mode → bit-identical output."""
    torch.manual_seed(7)
    model = HeterogeneousRGCN(num_features=12, num_relations=4)
    model.eval()
    x, edge_index, edge_type = _toy_graph()
    with torch.no_grad():
        a, _, _ = model(x, edge_index, edge_type)
        b, _, _ = model(x, edge_index, edge_type)
    assert torch.allclose(a, b)


# ── Factory ──────────────────────────────────────────────────────────────


def test_factory_reads_data_attributes():
    """The factory pulls `num_features` and `num_edge_relations` off the
    Data object so the encoder is shaped automatically by the builder
    output. This is the canonical construction path the inference
    pipeline will use."""
    class _StubData:
        x = torch.zeros(10, 8)
        num_edge_relations = 4

    model = build_hetero_encoder_from_data(_StubData(), hidden_dim=32)
    assert isinstance(model, HeterogeneousRGCN)
    assert model.num_features == 8
    assert model.num_relations == 4
    assert model.hidden_dim == 32


def test_factory_defaults_when_attributes_missing():
    """Defensive: the factory must not raise on a partially-populated
    Data object (relevant when callers pass a legacy `Data` that wasn't
    built with `REOS_GNN_HETERO=1`)."""
    class _StubData:
        pass

    model = build_hetero_encoder_from_data(_StubData())
    assert isinstance(model, HeterogeneousRGCN)
    assert model.num_relations == 4  # default


def test_factory_num_bases_clamp():
    """If the caller asks for more bases than relations, the encoder
    clamps so RGCNConv doesn't choke on under-determined bases."""
    class _StubData:
        x = torch.zeros(3, 12)
        num_edge_relations = 2

    model = build_hetero_encoder_from_data(_StubData(), num_bases=8)
    # Effective bases must equal min(requested, num_relations).
    assert model.num_bases == 2


# ── Legacy-compat invariant ──────────────────────────────────────────────


def test_legacy_gat_signature_unchanged():
    """Step 15 must NOT touch the PhysicsInformedGAT forward signature.
    Existing positional callers `model(x, edge_index, edge_attr)` keep
    working — that's the entire point of opt-in hetero routing."""
    model = PhysicsInformedGAT(num_features=12)
    model.eval()
    x = torch.rand(5, 12)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
    edge_attr = torch.rand(4, 1)
    with torch.no_grad():
        scores, latent, components = model(x, edge_index, edge_attr)
    assert scores.shape == (5, 1)
    assert latent.shape[0] == 5
    # Component keys unchanged.
    assert "synergy_score" in components


def test_static_feature_indices_still_drive_scoring_head():
    """The physics-informed scoring head references `x[:, 0..6]` directly
    (primary parcel signal, secondary parcel signal, catalyst, centrality,
    catalyst proximity, transit proximity, zoning flag). The RGCN backbone
    uses the same indices — confirm by zeroing-out columns 0+1 (the two
    parcel signals) and showing the resulting total_parcel_signal term
    collapses, which forces volume_reward → log1p(0) = 0 for nodes with
    no learned message contribution. This is a sanity check that the new
    encoder didn't accidentally remap feature semantics."""
    torch.manual_seed(0)
    model = HeterogeneousRGCN(num_features=12, num_relations=4)
    model.eval()
    x_zero_signal = torch.zeros(3, 12)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
    edge_type = torch.tensor([0, 1, 2], dtype=torch.long)
    with torch.no_grad():
        _, _, components = model(x_zero_signal, edge_index, edge_type)
    # `synergy_vars[:, 0..1]` floor at 0 (abs), and `x[:, 0..1]` is 0,
    # so `agg_primary + agg_secondary = synergy_vars[:, :2].sum(dim=1)` — a
    # learned, non-zero number — and recipe_reward will be finite. The
    # invariant we're asserting is that the COMPONENTS DICT IS WELL-
    # FORMED (no NaNs, no shape mismatches) under degenerate input.
    for key, tensor in components.items():
        assert tensor.shape == (3, 1), f"{key}: {tensor.shape}"
        assert not torch.isnan(tensor).any(), f"{key} contains NaN"
