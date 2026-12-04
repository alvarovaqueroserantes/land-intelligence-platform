"""P1.1 — Spatial Microstructure Agent tests.

Verifies the Hansen gravity accessibility surface, density seed generation,
and adaptive skip conditions.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.pipeline.spatial.accessibility_model import (
    AccessibilitySurface,
    CatalystPoint,
    compute_accessibility_surface,
)


class TestAccessibilitySurface:
    def test_single_catalyst_produces_decaying_surface(self):
        cat = CatalystPoint(name="Test Catalyst", lat=1.5, lon=103.7, capital_usd=1e9)
        surface = compute_accessibility_surface(
            [cat], centre_lat=1.5, centre_lon=103.7,
            asset_class="industrial_land", grid_m=500, half_side_km=10,
        )
        assert surface.values.size > 0
        assert surface.values.max() > 0
        # Centre cell should have the highest accessibility
        centre = surface.values[surface.n_rows // 2, surface.n_cols // 2]
        assert centre == pytest.approx(surface.values.max(), rel=0.01)

    def test_multiple_catalysts_sum_contributions(self):
        cats = [
            CatalystPoint(name="A", lat=1.5, lon=103.7, capital_usd=1e9),
            CatalystPoint(name="B", lat=1.6, lon=20.89279, capital_usd=5e8),
        ]
        surface = compute_accessibility_surface(
            cats, centre_lat=1.55, centre_lon=19.9901,
            asset_class="industrial_land", grid_m=500, half_side_km=10,
        )
        # Two catalysts should produce higher total accessibility
        assert surface.values.max() > 0

    def test_top_cells_returns_sorted_by_score(self):
        cats = [CatalystPoint(name="A", lat=1.5, lon=103.7, capital_usd=1e9)]
        surface = compute_accessibility_surface(
            cats, centre_lat=1.5, centre_lon=103.7,
            asset_class="industrial_land", grid_m=1000, half_side_km=15,
        )
        top = surface.top_cells(5)
        assert len(top) >= 1
        # Sorted descending
        scores = [c["accessibility"] for c in top]
        assert scores == sorted(scores, reverse=True)

    def test_zero_catalysts_returns_empty_surface(self):
        surface = compute_accessibility_surface(
            [], centre_lat=1.5, centre_lon=103.7,
            asset_class="industrial_land", grid_m=500, half_side_km=10,
        )
        assert surface.values.size == 0

    def test_beta_differs_by_asset_class(self):
        """Transit-oriented should have lower beta (slower decay) than agricultural."""
        cats = [CatalystPoint(name="A", lat=1.5, lon=103.7, capital_usd=1e9)]
        transit = compute_accessibility_surface(
            cats, centre_lat=1.5, centre_lon=103.7,
            asset_class="transit_oriented_land",
        )
        agri = compute_accessibility_surface(
            cats, centre_lat=1.5, centre_lon=103.7,
            asset_class="agricultural_land",
        )
        assert transit.beta < agri.beta

    def test_catalyst_weight_log_scales(self):
        small = CatalystPoint(name="Small", lat=1.5, lon=103.7, capital_usd=1e6)
        large = CatalystPoint(name="Large", lat=1.5, lon=103.7, capital_usd=1e10)
        # Weight ratio should be compressed by log scaling
        # (10,000x capital → ~15x weight, not 10,000x)
        ratio = large.weight / small.weight
        assert 1.0 < ratio < 20.0
        # Verify it's dramatically compressed vs raw capital ratio
        capital_ratio = large.capital_usd / max(small.capital_usd, 1)
        assert ratio < capital_ratio / 100

    def test_cell_center_returns_valid_coords(self):
        surface = AccessibilitySurface(
            origin_lat=1.5, origin_lon=103.7, grid_m=100, n_rows=5, n_cols=5,
            values=np.ones((5, 5)),
        )
        lat, lon = surface.cell_center(2, 2)
        assert abs(lat - 1.5) < 0.01
        assert abs(lon - 103.7) < 0.01


class TestSpatialMicrostructureAgent:
    def test_agent_loads_and_has_name(self):
        from src.agentic_layer.agents.spatial_microstructure import SpatialMicrostructureAgent

        agent = SpatialMicrostructureAgent()
        assert agent._agent_name == "spatial_microstructure"

    def test_skips_with_insufficient_catalysts(self):
        import asyncio
        from src.agentic_layer.agents.spatial_microstructure import SpatialMicrostructureAgent

        agent = SpatialMicrostructureAgent()
        result = asyncio.run(agent.execute({
            "country_iso2": "MY",
            "asset_class": "industrial_land",
            "catalyst_scout": [{"name": "Only one"}],
        }))
        assert result.get("skipped") is True
        assert "insufficient_catalysts" in str(result.get("reason", ""))

    def test_produces_surface_with_enough_catalysts(self):
        import asyncio
        from src.agentic_layer.agents.spatial_microstructure import SpatialMicrostructureAgent

        agent = SpatialMicrostructureAgent()
        catalysts = [
            {"name": "Port A", "lat": 1.5, "lon": 103.7, "announced_budget_usd": 1e9},
            {"name": "Highway B", "lat": 1.6, "lon": 20.89279, "announced_budget_usd": 5e8},
            {"name": "SEZ C", "lat": 1.4, "lon": 20.65958, "announced_budget_usd": 2e9},
        ]
        result = asyncio.run(agent.execute({
            "country_iso2": "MY",
            "asset_class": "industrial_land",
            "catalyst_scout": catalysts,
        }))
        assert result.get("skipped") is False
        assert "surface" in result
        assert result["surface"] is not None
        assert result["surface"]["max_accessibility"] > 0
        # Density seeds for TDA
        assert len(result.get("density_seeds", [])) > 0
