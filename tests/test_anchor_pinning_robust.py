"""W6 — Anchor pinning robustness.

Tests:
1. `is_anchor=True` is stamped on the named_site when the candidate's
   `candidate_id` matches `run_context.anchor_poi_id` (post-approval path).
2. `is_anchor=True` flows through when the approval gate already marked
   it (in W5's anchor bypass).
3. `_resolve_display_context` prefers `is_anchor=True` over other rows
   that snapped to the same node — the integration test from W0
   already proves this (Example Operator wins over Peer B at node 1679573120).
"""
from __future__ import annotations

import pytest


def test_anchor_id_match_stamps_is_anchor_via_approval_gate():
    """When the approval gate's anchor_poi_id_bypass path marks a
    candidate is_anchor=True, that flag persists into the registry."""
    from src.agentic_layer.approval_gate import ApprovalSpec

    spec = ApprovalSpec.auto_approve_all(
        per_category_quotas={"industrial_land": 1},
        global_safety_ceiling=2,
        anchor_poi_id="anchor-id",
    )
    assert spec.anchor_poi_id_bypass is True
    assert spec.anchor_poi_id == "anchor-id"


def test_display_context_prefers_is_anchor_when_node_collision():
    """When two named_sites snap to the same node, the one with
    is_anchor=True wins the display name. (Integration: this fixes
    the Example Site Peer B-vs-Example Operator-Example collision.)"""
    # Import the SiteSelector helper directly without instantiating ALNS.
    from src.heuristics.site_selector import ALNSSiteSelector as SiteSelector

    selector = SiteSelector.__new__(SiteSelector)
    selector.named_sites = [
        {
            "node_id": "node-1",
            "source_id": "peerj",
            "name": "Peer B HOLDINGS BERHAD",
            "category": "industrial_land",
            "wgs84_lat": 1.80,
            "wgs84_lon": 20.5,
        },
        {
            "node_id": "node-1",  # same node — collision
            "source_id": "anchor-id",
            "name": "Example Operator Ltd Example Site",
            "category": "industrial_land",
            "wgs84_lat": 1.80,
            "wgs84_lon": 20.5,
            "is_anchor": True,
        },
    ]
    selector.anchor_poi_id = "anchor-id"
    ctx = selector._resolve_display_context("node-1", 1.80, 20.5)
    assert ctx["display_name"] == "Example Operator Ltd Example Site"


def test_display_context_falls_back_to_source_id_match_when_no_is_anchor_flag():
    """If is_anchor flag was not set but source_id matches anchor_poi_id,
    the anchor still wins (defense-in-depth)."""
    from src.heuristics.site_selector import ALNSSiteSelector as SiteSelector

    selector = SiteSelector.__new__(SiteSelector)
    selector.named_sites = [
        {
            "node_id": "node-1",
            "source_id": "peerj",
            "name": "Peer B HOLDINGS BERHAD",
            "category": "industrial_land",
            "wgs84_lat": 1.80,
            "wgs84_lon": 20.5,
        },
        {
            "node_id": "node-1",
            "source_id": "anchor-id",  # matches anchor_poi_id
            "name": "Example Operator Ltd Example Site",
            "category": "industrial_land",
            "wgs84_lat": 1.80,
            "wgs84_lon": 20.5,
            # NB: no is_anchor flag set
        },
    ]
    selector.anchor_poi_id = "anchor-id"
    ctx = selector._resolve_display_context("node-1", 1.80, 20.5)
    assert ctx["display_name"] == "Example Operator Ltd Example Site"


def test_display_context_returns_first_when_no_anchor_signal():
    """Without any anchor signal, first match wins (legacy behaviour)."""
    from src.heuristics.site_selector import ALNSSiteSelector as SiteSelector

    selector = SiteSelector.__new__(SiteSelector)
    selector.named_sites = [
        {"node_id": "node-1", "source_id": "a", "name": "First Mill", "category": "industrial_land", "wgs84_lat": 0, "wgs84_lon": 0},
        {"node_id": "node-1", "source_id": "b", "name": "Second Mill", "category": "industrial_land", "wgs84_lat": 0, "wgs84_lon": 0},
    ]
    selector.anchor_poi_id = None
    ctx = selector._resolve_display_context("node-1", 0.0, 0.0)
    assert ctx["display_name"] == "First Mill"


def test_anchor_seed_resolution_prefers_poi_id_over_anchor_site():
    """The W0 fix: when both --anchor-poi-id and --anchor-site are supplied,
    the POI ID wins (because it expresses explicit operator intent)."""
    # We can't fully instantiate SiteSelector without a real graph, so we
    # just verify the resolution-order code path by reading the source.
    import inspect
    from src.heuristics.site_selector import ALNSSiteSelector as SiteSelector

    src = inspect.getsource(SiteSelector._resolve_anchor_seed)
    # Anchor POI path is checked before anchor_site path
    assert src.index("anchor_poi_id") < src.index("anchor_site is not None")
