"""Step 10 — H3 Hierarchical Spatial Indexing tests (Roadmap 1.1).

Covers:
  - Env-var resolution: `REOS_H3_RESOLUTIONS`, `REOS_H3_SCREENING_RESOLUTION`,
    `REOS_USE_H3_SCREENING`
  - H3 cell-key contract: deterministic, NaN/Inf-safe, invalid coords → None
  - **Resolution monotonicity**: a node's res-9 cell's parent at res-6
    equals the node's res-6 cell (the documented hierarchy invariant)
  - `attach_to_nodes` is idempotent + records telemetry
  - Graceful degradation when h3 is unavailable (lazy-import returns None)
  - `build_screening_graph` produces a coarse graph with one super-node
    per cell + edges between cells
  - **Screening node-count reduction**: a dense urban-density graph
    collapses to ≥ 10× fewer nodes at resolution 6
  - `attach_h3_indices` convenience preserves the graph-level summary
"""
from __future__ import annotations

import math
import random
from typing import Any

import networkx as nx
import pytest

from src.spatial_metric.h3_indexer import (
    DEFAULT_RESOLUTIONS,
    DEFAULT_SCREENING_RESOLUTION,
    H3_GRAPH_ATTRIBUTE,
    H3_NODE_ATTRIBUTE_PREFIX,
    H3AttachResult,
    H3Indexer,
    H3IndexerConfig,
    _parse_resolutions,
    attach_h3_indices,
    resolve_h3_resolutions,
    resolve_screening_resolution,
    screening_enabled,
)


h3 = pytest.importorskip("h3")  # h3>=4.0.0 is a Step-10 hard dependency


# ── Helpers ────────────────────────────────────────────────────────────────


def _build_dense_urban_graph(node_count: int = 200, *, seed: int = 42) -> nx.MultiDiGraph:
    """Synthetic graph mimicking urban OSMnx density — 5km radius cluster."""
    g = nx.MultiDiGraph()
    rng = random.Random(seed)
    center_lat, center_lon = 1.485, 103.768  # Region A / CountryC corridor
    for i in range(node_count):
        lat = center_lat + rng.uniform(-0.025, 0.025)
        lon = center_lon + rng.uniform(-0.025, 0.025)
        g.add_node(f"n{i}", y=lat, x=lon)
    for _ in range(node_count + node_count // 2):
        u, v = rng.choice(list(g.nodes())), rng.choice(list(g.nodes()))
        if u != v:
            g.add_edge(u, v, length=rng.uniform(50, 800))
    return g


def _build_macro_region_graph(node_count: int = 200, *, seed: int = 11) -> nx.MultiDiGraph:
    """Synthetic graph spread over a 4°×4° macro region — sparse, used for
    monotonicity checks where every node is likely in its own cell."""
    g = nx.MultiDiGraph()
    rng = random.Random(seed)
    for i in range(node_count):
        lat = -3.0 + rng.uniform(-1.5, 1.5)
        lon = 21.07366 + rng.uniform(-2.0, 2.0)
        g.add_node(f"n{i}", y=lat, x=lon)
    return g


# ── Env-var parsing ───────────────────────────────────────────────────────


def test_parse_resolutions_defaults_when_empty():
    assert _parse_resolutions("") == DEFAULT_RESOLUTIONS
    assert _parse_resolutions("   ") == DEFAULT_RESOLUTIONS


def test_parse_resolutions_drops_invalid_tokens():
    assert _parse_resolutions("6,abc,7,99,9") == (6, 7, 9)


def test_parse_resolutions_deduplicates_and_sorts():
    assert _parse_resolutions("9,6,9,7,7") == (6, 7, 9)


def test_parse_resolutions_clamps_to_valid_h3_range():
    # H3 resolutions are 0..15; 99 and -3 are rejected.
    assert _parse_resolutions("-3,7,99") == (7,)


def test_resolve_h3_resolutions_default(monkeypatch):
    monkeypatch.delenv("REOS_H3_RESOLUTIONS", raising=False)
    assert resolve_h3_resolutions() == DEFAULT_RESOLUTIONS


def test_resolve_h3_resolutions_honours_env(monkeypatch):
    monkeypatch.setenv("REOS_H3_RESOLUTIONS", "5,8,10")
    assert resolve_h3_resolutions() == (5, 8, 10)


def test_resolve_screening_resolution_default(monkeypatch):
    monkeypatch.delenv("REOS_H3_SCREENING_RESOLUTION", raising=False)
    assert resolve_screening_resolution() == DEFAULT_SCREENING_RESOLUTION


def test_resolve_screening_resolution_clamps(monkeypatch):
    monkeypatch.setenv("REOS_H3_SCREENING_RESOLUTION", "99")
    assert resolve_screening_resolution() == 15
    monkeypatch.setenv("REOS_H3_SCREENING_RESOLUTION", "-5")
    assert resolve_screening_resolution() == 0
    monkeypatch.setenv("REOS_H3_SCREENING_RESOLUTION", "garbage")
    assert resolve_screening_resolution() == DEFAULT_SCREENING_RESOLUTION


@pytest.mark.parametrize("value", ["1", "true", "yes", "On"])
def test_screening_enabled_truthy(monkeypatch, value):
    monkeypatch.setenv("REOS_USE_H3_SCREENING", value)
    assert screening_enabled() is True


@pytest.mark.parametrize("value", ["0", "false", "no", "off", "maybe", ""])
def test_screening_enabled_falsy(monkeypatch, value):
    monkeypatch.setenv("REOS_USE_H3_SCREENING", value)
    assert screening_enabled() is False


def test_screening_disabled_when_env_unset(monkeypatch):
    monkeypatch.delenv("REOS_USE_H3_SCREENING", raising=False)
    assert screening_enabled() is False


# ── H3Indexer.cell_key contract ────────────────────────────────────────────


def test_cell_key_is_deterministic():
    indexer = H3Indexer()
    a = indexer.cell_key(2.0, 21.07366, 9)
    b = indexer.cell_key(2.0, 21.07366, 9)
    assert a == b
    assert isinstance(a, str) and len(a) > 0


def test_cell_key_differs_across_resolutions():
    indexer = H3Indexer()
    r6 = indexer.cell_key(2.0, 21.07366, 6)
    r9 = indexer.cell_key(2.0, 21.07366, 9)
    assert r6 != r9


def test_cell_key_rejects_non_finite_coordinates():
    indexer = H3Indexer()
    assert indexer.cell_key(float("nan"), 21.07366, 6) is None
    assert indexer.cell_key(float("inf"), 21.07366, 6) is None
    assert indexer.cell_key(2.0, float("nan"), 6) is None


def test_cell_key_rejects_out_of_range_coordinates():
    indexer = H3Indexer()
    assert indexer.cell_key(95.0, 21.07366, 6) is None  # |lat| > 90
    assert indexer.cell_key(2.0, 200.0, 6) is None    # |lon| > 180


def test_cell_key_rejects_non_numeric_coordinates():
    indexer = H3Indexer()
    assert indexer.cell_key("not-a-number", 21.07366, 6) is None  # type: ignore[arg-type]
    assert indexer.cell_key(None, 21.07366, 6) is None  # type: ignore[arg-type]


# ── Resolution monotonicity (the documented hierarchy invariant) ──────────


def test_resolution_monotonicity_node_r9_parent_equals_r6():
    """For every node, parent(h3_r9, target=6) MUST equal h3_r6."""
    g = _build_macro_region_graph(node_count=80, seed=7)
    indexer = H3Indexer()
    indexer.attach_to_nodes(g)

    mismatched: list[Any] = []
    for node_id, attrs in g.nodes(data=True):
        r9 = attrs.get("h3_r9")
        r6 = attrs.get("h3_r6")
        if r9 is None or r6 is None:
            continue
        parent_r6 = h3.cell_to_parent(r9, 6)
        if parent_r6 != r6:
            mismatched.append((node_id, r9, r6, parent_r6))
    assert not mismatched, f"Monotonicity violated for: {mismatched[:5]}"


def test_resolution_monotonicity_r7_parent_equals_r6_for_dense_graph():
    g = _build_dense_urban_graph(node_count=100, seed=11)
    indexer = H3Indexer()
    indexer.attach_to_nodes(g)
    for _node_id, attrs in g.nodes(data=True):
        parent_r6 = h3.cell_to_parent(attrs["h3_r7"], 6)
        assert parent_r6 == attrs["h3_r6"]


def test_parent_of_returns_none_on_invalid_cell():
    indexer = H3Indexer()
    assert indexer.parent_of("", 6) is None
    assert indexer.parent_of("bogus-cell", 6) is None


# ── attach_to_nodes ────────────────────────────────────────────────────────


def test_attach_to_nodes_attaches_all_resolutions():
    g = _build_macro_region_graph(node_count=20)
    indexer = H3Indexer(config=H3IndexerConfig(resolutions=(6, 7, 9), screening_resolution=6))
    result = indexer.attach_to_nodes(g)
    assert result.nodes_seen == 20
    assert result.nodes_indexed == 20
    assert result.h3_available is True
    assert result.resolutions == (6, 7, 9)
    for _node_id, attrs in g.nodes(data=True):
        for res in (6, 7, 9):
            attr_key = f"{H3_NODE_ATTRIBUTE_PREFIX}{res}"
            assert attr_key in attrs


def test_attach_to_nodes_skips_nodes_missing_coordinates():
    g = nx.MultiDiGraph()
    g.add_node("good", y=2.0, x=21.07366)
    g.add_node("missing-y", x=21.07366)
    g.add_node("missing-x", y=2.0)
    indexer = H3Indexer()
    result = indexer.attach_to_nodes(g)
    assert result.nodes_seen == 3
    assert result.nodes_indexed == 1
    assert result.nodes_skipped_missing_coords == 2


def test_attach_to_nodes_is_idempotent():
    """Repeated calls produce the same cell IDs on every node."""
    g = _build_macro_region_graph(node_count=15)
    indexer = H3Indexer()
    indexer.attach_to_nodes(g)
    snapshot = {n: dict(a) for n, a in g.nodes(data=True)}
    indexer.attach_to_nodes(g)
    for n, attrs in g.nodes(data=True):
        for res in DEFAULT_RESOLUTIONS:
            attr_key = f"{H3_NODE_ATTRIBUTE_PREFIX}{res}"
            assert attrs[attr_key] == snapshot[n][attr_key]


def test_attach_to_nodes_writes_graph_level_summary():
    g = _build_macro_region_graph(node_count=10)
    indexer = H3Indexer()
    indexer.attach_to_nodes(g)
    summary = g.graph.get(H3_GRAPH_ATTRIBUTE)
    assert isinstance(summary, dict)
    assert summary["h3_available"] is True
    assert summary["nodes_indexed"] == 10
    assert "cell_counts" in summary


def test_attach_to_nodes_graceful_when_h3_unavailable(monkeypatch):
    """If `h3` cannot be imported, the pass records the degradation and
    leaves the graph untouched. Real production has h3 installed; this
    test simulates a minimal CI without it."""
    from src.spatial_metric import h3_indexer as mod

    monkeypatch.setattr(mod, "_h3_import", lambda: None)
    g = _build_macro_region_graph(node_count=5)
    indexer = mod.H3Indexer()
    result = indexer.attach_to_nodes(g)
    assert result.h3_available is False
    assert result.nodes_indexed == 0
    assert result.degradation is not None
    # Nodes did NOT gain any h3 attributes.
    for _n, attrs in g.nodes(data=True):
        for res in DEFAULT_RESOLUTIONS:
            assert f"{H3_NODE_ATTRIBUTE_PREFIX}{res}" not in attrs


# ── attach_h3_indices convenience ─────────────────────────────────────────


def test_attach_h3_indices_returns_telemetry():
    g = _build_macro_region_graph(node_count=8)
    result = attach_h3_indices(g)
    assert isinstance(result, H3AttachResult)
    assert result.nodes_indexed == 8
    serialised = result.to_dict()
    assert "cell_counts" in serialised
    assert set(serialised["resolutions"]) == set(DEFAULT_RESOLUTIONS)


# ── Screening graph ──────────────────────────────────────────────────────


def test_screening_graph_collapses_dense_urban_graph_at_resolution_6():
    """The flagship Step-10 promise: ≥ 10× node reduction on a dense
    urban graph at resolution 6."""
    g = _build_dense_urban_graph(node_count=400)
    indexer = H3Indexer()
    indexer.attach_to_nodes(g)
    screening = indexer.build_screening_graph(g, resolution=6)
    ratio = len(g.nodes) / max(1, len(screening.nodes))
    assert ratio >= 10.0, f"Expected ≥10x reduction at r6, got {ratio:.1f}x"


def test_screening_graph_progressively_increases_node_count_at_higher_resolutions():
    """r6 ≤ r7 ≤ r9 in distinct-cell count (finer resolution = more cells)."""
    g = _build_dense_urban_graph(node_count=200, seed=99)
    indexer = H3Indexer()
    indexer.attach_to_nodes(g)
    r6 = len(indexer.build_screening_graph(g, resolution=6).nodes)
    r7 = len(indexer.build_screening_graph(g, resolution=7).nodes)
    r9 = len(indexer.build_screening_graph(g, resolution=9).nodes)
    assert r6 <= r7 <= r9


def test_screening_graph_centroid_is_finite():
    """Every super-node carries a usable (lat, lon) centroid."""
    g = _build_dense_urban_graph(node_count=80)
    indexer = H3Indexer()
    indexer.attach_to_nodes(g)
    screening = indexer.build_screening_graph(g, resolution=6)
    for _node, attrs in screening.nodes(data=True):
        assert math.isfinite(attrs["y"])
        assert math.isfinite(attrs["x"])
        assert attrs["member_count"] >= 1
        assert attrs["h3_resolution"] == 6


def test_screening_graph_omits_intra_cell_edges():
    """Edges between two nodes in the same cell collapse into the super-node;
    only inter-cell edges should appear in the screening graph."""
    g = nx.MultiDiGraph()
    # Two nodes very close (same r9 cell)
    g.add_node("a", y=2.0, x=21.07366)
    g.add_node("b", y=2.00005, x=103.00005)
    # Third node in a different cell
    g.add_node("c", y=2.5, x=103.5)
    g.add_edge("a", "b", length=10)  # same cell — should be dropped at r9
    g.add_edge("a", "c", length=10000)  # cross-cell — should survive
    indexer = H3Indexer()
    indexer.attach_to_nodes(g)
    screening = indexer.build_screening_graph(g, resolution=9)
    # a and b should be the SAME super-node
    cell_a = g.nodes["a"]["h3_r9"]
    cell_b = g.nodes["b"]["h3_r9"]
    assert cell_a == cell_b
    # Edge survives only between cell_a and cell_c
    cell_c = g.nodes["c"]["h3_r9"]
    edges_out = list(screening.edges(cell_a))
    assert (cell_a, cell_c) in edges_out
    # Intra-cell edge "a→b" doesn't exist
    assert (cell_a, cell_a) not in edges_out


def test_screening_graph_falls_back_when_node_lacks_h3_attribute():
    """`build_screening_graph` computes the cell on the fly when a node
    is missing the pre-attached `h3_r6` attribute. This protects against
    callers that build a screening graph without first calling attach."""
    g = nx.MultiDiGraph()
    g.add_node("n1", y=2.0, x=21.07366)  # no h3_r6 attribute pre-set
    g.add_node("n2", y=2.5, x=103.5)
    g.add_edge("n1", "n2", length=50_000)
    indexer = H3Indexer()
    screening = indexer.build_screening_graph(g, resolution=6)
    assert len(screening.nodes) >= 1


def test_screening_node_count_matches_screening_graph_size():
    """Telemetry helper agrees with the materialised screening graph."""
    g = _build_dense_urban_graph(node_count=150)
    indexer = H3Indexer()
    indexer.attach_to_nodes(g)
    counted = indexer.screening_node_count(g, resolution=6)
    materialised = len(indexer.build_screening_graph(g, resolution=6).nodes)
    assert counted == materialised


# ── Edge length aggregation ───────────────────────────────────────────────


def test_screening_edges_sum_lengths():
    """When two raw edges run from cell_a to cell_b, the screening graph
    should carry a single edge whose `length` equals the sum, and whose
    `edge_count` is 2."""
    g = nx.MultiDiGraph()
    # Two raw nodes in cell_a
    g.add_node("a1", y=2.0, x=21.07366)
    g.add_node("a2", y=2.0001, x=103.0001)
    # One raw node in cell_b
    g.add_node("b1", y=2.5, x=103.5)
    g.add_edge("a1", "b1", length=1000.0)
    g.add_edge("a2", "b1", length=500.0)
    indexer = H3Indexer()
    indexer.attach_to_nodes(g)
    cell_a = g.nodes["a1"]["h3_r6"]
    cell_b = g.nodes["b1"]["h3_r6"]
    # a1 and a2 should land in the same r6 cell (~3.7km hex)
    assert g.nodes["a2"]["h3_r6"] == cell_a
    screening = indexer.build_screening_graph(g, resolution=6)
    edge_data = list(screening.get_edge_data(cell_a, cell_b).values())
    # MultiDiGraph stores per-key dicts; we expect ONE entry collapsing both
    assert len(edge_data) == 1
    assert edge_data[0]["length"] == pytest.approx(1500.0)
    assert edge_data[0]["edge_count"] == 2


# ── H3IndexerConfig.from_env ──────────────────────────────────────────────


def test_config_from_env_picks_up_overrides(monkeypatch):
    monkeypatch.setenv("REOS_H3_RESOLUTIONS", "5,8")
    monkeypatch.setenv("REOS_H3_SCREENING_RESOLUTION", "5")
    cfg = H3IndexerConfig.from_env()
    assert cfg.resolutions == (5, 8)
    assert cfg.screening_resolution == 5


def test_config_attribute_name_format():
    cfg = H3IndexerConfig()
    assert cfg.attribute_name(6) == "h3_r6"
    assert cfg.attribute_name(9) == "h3_r9"
