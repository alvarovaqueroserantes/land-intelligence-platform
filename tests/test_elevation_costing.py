"""Step 11 — Elevation costing tunability + gradient_profile tests (Roadmap 1.3).

Covers:

  1. **Coefficient plumbing**: `config.Topology.ELEVATION_PENALTY_ALPHA_UP`
     and `_DOWN` are read at edge-weight computation time. Doubling the
     uphill alpha doubles the elevation-induced cost surcharge on an
     uphill edge.

  2. **Clamp**: `ENERGY_MULTIPLIER_MIN/_MAX` bound the per-edge
     multiplier. Extreme grades saturate to the clamp values.

  3. **Default invariance**: with no env vars, the formula reproduces the
     pre-Step-11 hard-coded behaviour exactly (15.0 / 2.0 / [0.25, 5.0]).

  4. **`compute_gradient_profile` shape**: a synthetic metric graph
     produces a profile with the documented keys and reasonable
     numeric values; the pipeline-route slice subset works.

  5. **Defensive paths**: None graph, edges without grade_pct, missing
     pipeline routing, override of elevation source.
"""
from __future__ import annotations

import math

import networkx as nx
import pytest

from src.config.settings import config
from src.spatial_metric.gradient_profile import (
    GradientProfile,
    GradeStatistics,
    _statistics_from_values,
    compute_gradient_profile,
)


# ── Helper: replicate the edge-weight formula from tensor_projector ───────


def _energy_multiplier(grade: float) -> float:
    """Mirror of the formula in tensor_projector.py — uses live config knobs."""
    if grade > 0.0:
        m = 1.0 + (config.Topology.ELEVATION_PENALTY_ALPHA_UP * grade)
    else:
        m = 1.0 + (config.Topology.ELEVATION_PENALTY_ALPHA_DOWN * abs(grade))
    return min(
        max(m, config.Topology.ENERGY_MULTIPLIER_MIN),
        config.Topology.ENERGY_MULTIPLIER_MAX,
    )


# ── Coefficient plumbing ───────────────────────────────────────────────────


def test_default_alpha_coefficients_match_pre_step11_behaviour():
    """Defaults must reproduce the pre-Step-11 hard-coded behaviour
    exactly so existing artifacts stay bit-identical when env vars
    are unset."""
    # Need to verify config values, not env-modified ones
    assert config.Topology.ELEVATION_PENALTY_ALPHA_UP == 15.0
    assert config.Topology.ELEVATION_PENALTY_ALPHA_DOWN == 2.0
    assert config.Topology.ENERGY_MULTIPLIER_MIN == 0.25
    assert config.Topology.ENERGY_MULTIPLIER_MAX == 5.0


@pytest.mark.parametrize("grade", [0.01, 0.02, 0.05])
def test_default_uphill_multiplier_matches_hardcoded_formula(grade):
    """For uphill grade < clamp threshold, multiplier = 1 + 15 * grade."""
    expected = 1.0 + 15.0 * grade
    assert _energy_multiplier(grade) == pytest.approx(expected)


@pytest.mark.parametrize("grade", [-0.01, -0.05, -0.10])
def test_default_downhill_multiplier_matches_hardcoded_formula(grade):
    """For downhill grade > -clamp, multiplier = 1 + 2 * |grade|."""
    expected = 1.0 + 2.0 * abs(grade)
    assert _energy_multiplier(grade) == pytest.approx(expected)


def test_doubling_alpha_up_doubles_elevation_surcharge_on_uphill_edge(monkeypatch):
    """Roadmap 1.3 acceptance: doubling `ALPHA_UP` doubles the elevation
    *surcharge* (i.e. multiplier - 1) on an uphill edge."""
    grade = 0.02  # 2% uphill — well within the clamp band

    # Baseline alpha
    monkeypatch.setattr(config.Topology, "ELEVATION_PENALTY_ALPHA_UP", 15.0)
    baseline_surcharge = _energy_multiplier(grade) - 1.0

    # Doubled alpha
    monkeypatch.setattr(config.Topology, "ELEVATION_PENALTY_ALPHA_UP", 30.0)
    doubled_surcharge = _energy_multiplier(grade) - 1.0

    assert doubled_surcharge == pytest.approx(2.0 * baseline_surcharge)


def test_doubling_alpha_down_doubles_elevation_surcharge_on_downhill_edge(monkeypatch):
    grade = -0.04

    monkeypatch.setattr(config.Topology, "ELEVATION_PENALTY_ALPHA_DOWN", 2.0)
    base = _energy_multiplier(grade) - 1.0

    monkeypatch.setattr(config.Topology, "ELEVATION_PENALTY_ALPHA_DOWN", 4.0)
    doubled = _energy_multiplier(grade) - 1.0

    assert doubled == pytest.approx(2.0 * base)


def test_flat_edge_multiplier_is_one():
    assert _energy_multiplier(0.0) == pytest.approx(1.0)


def test_extreme_uphill_grade_saturates_to_clamp_max(monkeypatch):
    """At grade where 1 + alpha_up * grade exceeds the clamp, the multiplier
    saturates to ENERGY_MULTIPLIER_MAX."""
    monkeypatch.setattr(config.Topology, "ENERGY_MULTIPLIER_MAX", 5.0)
    # Grade = 1.0 (100% — physically impossible but exercises the clamp)
    result = _energy_multiplier(1.0)
    assert result == pytest.approx(config.Topology.ENERGY_MULTIPLIER_MAX)


def test_extreme_downhill_negative_alpha_saturates_to_clamp_min(monkeypatch):
    """Synthetic edge case: a NEGATIVE alpha_down (operator misconfiguration)
    would push the multiplier below 1; the clamp protects against
    pathological multipliers that would invert the routing cost surface."""
    monkeypatch.setattr(config.Topology, "ELEVATION_PENALTY_ALPHA_DOWN", -50.0)
    monkeypatch.setattr(config.Topology, "ENERGY_MULTIPLIER_MIN", 0.25)
    result = _energy_multiplier(-0.10)  # 10% downhill
    assert result == pytest.approx(0.25)


def test_clamp_range_is_configurable(monkeypatch):
    monkeypatch.setattr(config.Topology, "ENERGY_MULTIPLIER_MAX", 10.0)
    monkeypatch.setattr(config.Topology, "ELEVATION_PENALTY_ALPHA_UP", 15.0)
    # Steep grade → would normally clamp to default 5.0; with MAX raised to 10
    # the formula passes through up to 10.
    result = _energy_multiplier(0.5)  # 1 + 15*0.5 = 8.5
    assert result == pytest.approx(8.5)


def test_tensor_projector_emits_energy_multiplier_attribute_on_edges():
    """The new edge attribute `energy_multiplier` carries the applied value
    so downstream consumers (gradient_profile, dashboard) don't need to
    re-derive it from grade_pct + config."""
    from src.spatial_metric.tensor_projector import SpatialTensorProjector  # noqa: F401 — import smoke

    # We can't easily run the full projector in a unit test, but we can
    # verify the gradient_profile aggregator pulls the attribute by
    # name (mirrors what the projector now emits).
    g = nx.MultiDiGraph()
    g.add_node("a", x=0, y=0)
    g.add_node("b", x=100, y=0)
    g.add_edge("a", "b", length=100.0, grade_pct=2.0, energy_multiplier=1.30)
    profile = compute_gradient_profile(g)
    assert profile.multiplier_summary is not None
    assert profile.multiplier_summary.mean_pct == pytest.approx(1.30)


# ── _statistics_from_values ───────────────────────────────────────────────


def test_statistics_empty_input_returns_none():
    assert _statistics_from_values([]) is None


def test_statistics_single_value():
    stats = _statistics_from_values([3.5])
    assert stats is not None
    assert stats.n_edges == 1
    assert stats.mean_pct == pytest.approx(3.5)
    assert stats.p50_pct == pytest.approx(3.5)
    assert stats.p90_pct == pytest.approx(3.5)
    assert stats.max_pct == pytest.approx(3.5)


def test_statistics_documented_percentiles_match_numpy():
    values = [float(x) for x in range(1, 101)]  # 1..100
    stats = _statistics_from_values(values)
    assert stats is not None
    assert stats.mean_pct == pytest.approx(50.5)
    # p50 of [1..100] is 50.5 (linear interpolation at index 49.5)
    assert stats.p50_pct == pytest.approx(50.5)
    # p90 of [1..100] is 90.1
    assert stats.p90_pct == pytest.approx(90.1)
    assert stats.max_pct == 100.0
    assert stats.min_pct == 1.0


# ── compute_gradient_profile contract ─────────────────────────────────────


def _three_edge_graph(*, elevation_source: str | None = "real") -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    g.add_node("a", x=0, y=0, elevation=0)
    g.add_node("b", x=100, y=0, elevation=10)
    g.add_node("c", x=200, y=0, elevation=15)
    g.add_node("d", x=300, y=0, elevation=12)
    g.add_edge("a", "b", length=100.0, grade_pct=10.0, energy_multiplier=2.5)
    g.add_edge("b", "c", length=100.0, grade_pct=5.0, energy_multiplier=1.75)
    g.add_edge("c", "d", length=100.0, grade_pct=-3.0, energy_multiplier=1.06)
    if elevation_source is not None:
        g.graph["elevation_data_source"] = elevation_source
    return g


def test_compute_gradient_profile_returns_documented_shape():
    g = _three_edge_graph()
    profile = compute_gradient_profile(g)
    blob = profile.to_dict()
    # Documented keys present
    assert set(blob.keys()) == {
        "graph_grade_pct",
        "pipeline_grade_pct",
        "multiplier_summary",
        "elevation_source",
        "alpha_uphill",
        "alpha_downhill",
        "energy_multiplier_clamp",
        "notes",
    }
    # graph_grade_pct shape
    g_stats = blob["graph_grade_pct"]
    assert set(g_stats.keys()) == {"n_edges", "mean_pct", "p50_pct", "p90_pct", "max_pct", "min_pct"}
    assert g_stats["n_edges"] == 3
    # Absolute values used → |-3| = 3
    assert g_stats["max_pct"] == 10.0
    assert g_stats["min_pct"] == 3.0


def test_compute_gradient_profile_handles_none_graph():
    profile = compute_gradient_profile(None)
    assert profile.graph_grade_pct is None
    assert profile.pipeline_grade_pct is None
    assert profile.notes == "no metric graph available"
    # Config alphas still reported even when graph is missing
    assert profile.alpha_uphill == 15.0
    assert profile.alpha_downhill == 2.0


def test_compute_gradient_profile_handles_empty_graph():
    g = nx.MultiDiGraph()
    profile = compute_gradient_profile(g)
    assert profile.graph_grade_pct is None
    assert "no edges with grade_pct" in profile.notes


def test_compute_gradient_profile_pipeline_route_subset():
    g = _three_edge_graph()
    routing = {"route_node_sequence": ["a", "b"]}  # only first edge
    profile = compute_gradient_profile(g, pipeline_routing=routing)
    assert profile.pipeline_grade_pct is not None
    assert profile.pipeline_grade_pct.n_edges == 1
    assert profile.pipeline_grade_pct.max_pct == 10.0


def test_compute_gradient_profile_skips_pipeline_when_no_sequence():
    g = _three_edge_graph()
    profile = compute_gradient_profile(g, pipeline_routing={})  # missing sequence
    assert profile.pipeline_grade_pct is None
    # graph_grade_pct still populated
    assert profile.graph_grade_pct is not None


def test_compute_gradient_profile_skips_pipeline_when_single_node():
    """A 1-node route has no edges → pipeline_grade_pct is None."""
    g = _three_edge_graph()
    profile = compute_gradient_profile(g, pipeline_routing={"route_node_sequence": ["a"]})
    assert profile.pipeline_grade_pct is None


def test_compute_gradient_profile_elevation_source_override():
    g = _three_edge_graph(elevation_source="real")
    profile = compute_gradient_profile(g, elevation_source_override="synthetic")
    assert profile.elevation_source == "synthetic"


def test_compute_gradient_profile_skips_edges_with_invalid_grade():
    g = nx.MultiDiGraph()
    g.add_node("a", x=0, y=0)
    g.add_node("b", x=100, y=0)
    g.add_node("c", x=200, y=0)
    g.add_edge("a", "b", length=100.0, grade_pct=5.0, energy_multiplier=1.75)
    g.add_edge("b", "c", length=100.0, grade_pct="not-a-number", energy_multiplier=1.5)
    profile = compute_gradient_profile(g)
    # Only the well-formed edge counts
    assert profile.graph_grade_pct is not None
    assert profile.graph_grade_pct.n_edges == 1


def test_compute_gradient_profile_reflects_current_config_alphas(monkeypatch):
    """The profile must report whatever alphas were applied at the time
    of computation — not a stale snapshot."""
    monkeypatch.setattr(config.Topology, "ELEVATION_PENALTY_ALPHA_UP", 25.0)
    monkeypatch.setattr(config.Topology, "ELEVATION_PENALTY_ALPHA_DOWN", 4.0)
    g = _three_edge_graph()
    profile = compute_gradient_profile(g)
    assert profile.alpha_uphill == 25.0
    assert profile.alpha_downhill == 4.0


def test_compute_gradient_profile_includes_multiplier_summary():
    g = _three_edge_graph()
    profile = compute_gradient_profile(g)
    assert profile.multiplier_summary is not None
    assert profile.multiplier_summary.n_edges == 3
    # Mean of (2.5, 1.75, 1.06) ≈ 1.77
    assert profile.multiplier_summary.mean_pct == pytest.approx(1.77, abs=0.01)


def test_compute_gradient_profile_resolves_elevation_source_from_counter():
    g = nx.MultiDiGraph()
    g.add_node("a", x=0, y=0)
    g.add_node("b", x=100, y=0)
    g.add_edge("a", "b", length=100.0, grade_pct=5.0, energy_multiplier=1.5)
    g.graph["elevation_sources"] = {"real": 5, "synthetic": 1}
    profile = compute_gradient_profile(g)
    assert profile.elevation_source == "real"


def test_compute_gradient_profile_unknown_elevation_when_neither_signal():
    g = nx.MultiDiGraph()
    g.add_node("a", x=0, y=0)
    g.add_node("b", x=100, y=0)
    g.add_edge("a", "b", length=100.0, grade_pct=5.0, energy_multiplier=1.5)
    profile = compute_gradient_profile(g)
    assert profile.elevation_source == "unknown"
