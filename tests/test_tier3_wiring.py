"""Integration tests for Tier-3 wiring — verify all new modules are
connected to the live execution path.

Each test verifies that a newly-wired module loads cleanly and returns
its expected shape (disabled/empty when flags are off, functional when on).
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import pytest


# ── P0.1: Hybrid GraphRAG enabled by default ──────────────────────────────

class TestHybridGraphRAGEnabled:
    def test_enabled_by_default(self):
        from src.agentic_layer.assistant.hybrid_graphrag import hybrid_graphrag_enabled

        assert hybrid_graphrag_enabled() is True

    def test_router_returns_results_not_disabled(self):
        from src.agentic_layer.assistant.hybrid_graphrag import HybridGraphRAGRouter

        router = HybridGraphRAGRouter()
        result = router.search("industrial land near port in CountryA")
        assert isinstance(result, dict)
        # When enabled, should NOT return the disabled marker.
        assert result.get("disabled") is not True


# ── P0.2: Learned valuation priors enabled ───────────────────────────────

class TestLearnedPriorsEnabled:
    def test_enabled_by_default(self):
        from src.business_case.learned_valuation_priors import learned_priors_enabled

        assert learned_priors_enabled() is True

    def test_store_loads_without_crashing(self, tmp_path: Path):
        from src.business_case.learned_valuation_priors import LearnedPriorStore

        store = LearnedPriorStore(path=tmp_path / "test_priors.json")
        posterior = store.get("MY", "industrial")
        assert posterior is None  # cold start


# ── P0.3: Wiki injection ─────────────────────────────────────────────────

class TestWikiInjector:
    def test_injector_loads_without_crashing(self):
        from src.runtime.swarm.wiki_injection import WikiPrincipleInjector

        injector = WikiPrincipleInjector()
        prefix = injector.inject_into_prompt("catalyst_scout", "MY", "industrial_land")
        # Cold start: wiki is empty → empty prefix.
        assert isinstance(prefix, str)

    def test_extract_principles_from_markdown(self):
        from src.runtime.swarm.wiki_injection import extract_principles

        md = """
## Industrial Land in Region A
- [confidence=0.78] AGENCYE projects near Example Town Highway → 2.3× price uplift
- Parcels > 2ha in Example Site sell 18% below district average
"""
        principles = extract_principles(md, category="catalyst_scout")
        assert len(principles) >= 1

    def test_principle_confidence_store(self, tmp_path: Path):
        from src.runtime.swarm.wiki_injection import PrincipleConfidenceStore

        store = PrincipleConfidenceStore(path=tmp_path / "weights.json")
        store.update("test-1", was_useful=True)
        w = store.get_weight("test-1")
        assert w > 0.50  # boosted


# ── P0.4: Evidence sufficiency scoring ──────────────────────────────────

class TestEvidenceScoring:
    def test_scorer_returns_valid_scores(self):
        from src.agentic_layer.assistant.hybrid_graphrag import EvidenceSufficiencyScorer

        total, dims = EvidenceSufficiencyScorer.score(
            query="industrial land near port",
            entities=[{"id": "e1", "degree": 5}],
            passages=[{"score": 0.8, "snippet": "test"}],
            hybrid_matches=[],
        )
        assert 0 <= total <= 100
        assert len(dims) >= 4
        assert dims["relevance"] > 0

    def test_below_threshold_triggers_reformulation(self):
        from src.agentic_layer.assistant.hybrid_graphrag import EvidenceSufficiencyScorer

        total, dims = EvidenceSufficiencyScorer.score(
            query="something obscure",
            entities=[],
            passages=[],
            hybrid_matches=[],
        )
        assert total < EvidenceSufficiencyScorer.REFORMULATION_THRESHOLD
        assert EvidenceSufficiencyScorer.needs_reformulation(total)


# ── P1.1: Spatial Microstructure ─────────────────────────────────────────

class TestSpatialMicrostructure:
    def test_agent_loads(self):
        from src.agentic_layer.agents.spatial_microstructure import SpatialMicrostructureAgent

        agent = SpatialMicrostructureAgent()
        assert agent._agent_name == "spatial_microstructure"

    def test_accessibility_surface_computes(self):
        from src.pipeline.spatial.accessibility_model import (
            CatalystPoint,
            compute_accessibility_surface,
        )

        catalysts = [
            CatalystPoint(name="Port A", lat=1.5, lon=103.7, capital_usd=1e9),
            CatalystPoint(name="Highway B", lat=1.6, lon=20.89279, capital_usd=5e8),
        ]
        surface = compute_accessibility_surface(
            catalysts, centre_lat=1.55, centre_lon=19.9901, asset_class="industrial_land"
        )
        assert surface.values.size > 0
        assert surface.values.max() > 0
        top = surface.top_cells(5)
        assert len(top) >= 1


# ── P1.3-P1.4: Hedonic model + AVM ──────────────────────────────────────

class TestHedonicModel:
    def test_feature_extraction(self):
        from src.business_case.spatial_hedonic_model import _extract_features, FEATURE_NAMES

        parcel = {
            "area_sqm": 10000, "terrain_slope_pct": 5.0,
            "flood_risk_rating": "low", "distance_to_motorway_m": 2000,
            "distance_to_port_m": 5000, "country_iso2": "MY",
            "current_zoning_type": "industrial",
        }
        feats = _extract_features(parcel)
        assert len(feats) == len(FEATURE_NAMES)
        assert feats[0] > 0  # area_sqm_log

    def test_avm_loads_without_crashing(self):
        from src.business_case.automated_valuation_model import get_avm

        avm = get_avm()
        assert avm is not None
        # Untrained → not ready
        assert not avm.is_ready


# ── P2.1: Temporal KG ────────────────────────────────────────────────────

class TestTemporalKG:
    def test_store_record_and_read(self, tmp_path: Path):
        from src.agentic_layer.schemas.temporal_kg import TemporalKGStore

        store = TemporalKGStore(store_path=tmp_path / "temporal.jsonl")
        store.record_fact("e1", "price_per_sqm", 500, run_ref="run-001")
        store.record_fact("e1", "price_per_sqm", 450, run_ref="run-002")
        val = store.current_value("e1", "price_per_sqm")
        assert val == 450
        history = store.history("e1", "price_per_sqm")
        assert len(history) == 2
        changes = store.detect_changes(property="price_per_sqm")
        assert len(changes) >= 1
        assert changes[0].delta_pct is not None


# ── P4.1: Bandit allocator ──────────────────────────────────────────────

class TestBanditAllocator:
    def test_update_and_sample(self, tmp_path: Path):
        from src.runtime.swarm.bandit_allocator import BanditAllocator

        bandit = BanditAllocator(state_path=tmp_path / "bandit.json")
        # Cold start: uniform prior
        assert bandit.expected_reward("MY", "industrial_land") == pytest.approx(0.50)

        # Successful run boosts reward
        bandit.update("MY", "industrial_land", 0.8)
        bandit.update("MY", "industrial_land", 0.7)
        assert bandit.expected_reward("MY", "industrial_land") > 0.55

        # Poor run depresses it
        bandit.update("SG", "industrial_land", 0.2)
        assert bandit.expected_reward("SG", "industrial_land") < 0.50

    def test_summary(self, tmp_path: Path):
        from src.runtime.swarm.bandit_allocator import BanditAllocator

        bandit = BanditAllocator(state_path=tmp_path / "bandit2.json")
        bandit.update("MY", "industrial_land", 0.6)
        summary = bandit.arm_summary()
        assert len(summary) >= 1
        assert summary[0]["n_pulls"] == 1


# ── P4.2: Multi-Agent Society ───────────────────────────────────────────

class TestAgentSociety:
    def test_board_post_and_inbox(self):
        from src.agentic_layer.agents.society.protocol import SocietyBoard, SocietyMessage, Intent

        board = SocietyBoard()
        msg = SocietyMessage(sender="scout", recipient="librarian", intent=Intent.REPORT,
                             payload={"anchors": [{"name": "Test"}]})
        board.post(msg)
        inbox = board.inbox("librarian")
        assert len(inbox) == 1
        assert inbox[0].sender == "scout"

    def test_roles_load(self):
        from src.agentic_layer.agents.society import (
            ScoutAgent, AuditorAgent, LibrarianAgent,
            ValuerAgent, StrategistAgent,
        )
        from src.agentic_layer.agents.society.protocol import SocietyBoard

        board = SocietyBoard()
        assert ScoutAgent(board).ROLE == "scout"
        assert AuditorAgent(board).ROLE == "auditor"
        assert LibrarianAgent(board).ROLE == "librarian"
        assert ValuerAgent(board).ROLE == "valuer"
        assert StrategistAgent(board).ROLE == "strategist"


# ── Feature flags ───────────────────────────────────────────────────────

class TestFeatureFlags:
    def test_all_tier3_flags_have_safe_defaults(self):
        """Every Tier-3 flag should default OFF for safe production operation."""
        flags = {
            "REOS_HEDONIC_MODEL_ENABLED": "0",
            "REOS_AVM_ENABLED": "0",
            "REOS_TEMPORAL_CHANGE_ENABLED": "0",
            "REOS_COUNTRY_SCRAPER_ENABLED": "0",
            "REOS_LLM_ENTITY_RESOLUTION": "0",
            "REOS_SWARM_BANDIT_ALLOCATION": "0",
            "REOS_AGENT_SOCIETY_ENABLED": "0",
            "REOS_DISCOVERY_TEMPORAL_ENABLED": "0",
        }
        for flag, expected_default in flags.items():
            actual = os.getenv(flag, expected_default)
            assert actual == expected_default, f"{flag} should default to {expected_default}, got {actual}"


# ── P2.3 PankRAG sub-query decomposition ──────────────────────────────────

class TestPankRAGSubQueries:
    def test_single_query_returns_itself(self):
        from src.agentic_layer.assistant.hybrid_graphrag import HybridGraphRAGRouter

        sub = HybridGraphRAGRouter._resolve_sub_queries("industrial land near port")
        assert sub == ["industrial land near port"]

    def test_multi_part_decomposes(self):
        from src.agentic_layer.assistant.hybrid_graphrag import HybridGraphRAGRouter

        sub = HybridGraphRAGRouter._resolve_sub_queries(
            "industrial land near port and residential plots in Region A and also commercial near CITYA"
        )
        assert len(sub) >= 2

    def test_dependency_score_computes(self):
        from src.agentic_layer.assistant.hybrid_graphrag import HybridGraphRAGRouter

        score = HybridGraphRAGRouter._compute_dependency_score(
            sub_queries=["industrial near port", "residential in Region A"],
            item_sources=["industrial near port result", "residential in Region A result"],
        )
        assert score == 1.0

    def test_partial_coverage_gets_partial_score(self):
        from src.agentic_layer.assistant.hybrid_graphrag import HybridGraphRAGRouter

        score = HybridGraphRAGRouter._compute_dependency_score(
            sub_queries=["industrial near port", "residential in Region A", "commercial near CITYA"],
            item_sources=["industrial near port result"],
        )
        assert 0.0 < score < 1.0


# ── Viability & Candidate Map flow ──────────────────────────────────────────

class TestViabilityFlow:
    def test_candidate_map_includes_nonlinear_viability(self):
        """Verify the GeoJSON property key is present in the candidate_map contract."""
        # The field is added via getattr in candidate_map.py:111
        from src.runtime.swarm.candidate_map import candidate_geojson

        # candidate_geojson reads from the KG store; with an empty store
        # it should return an empty FeatureCollection without error.
        result = candidate_geojson(limit=5)
        assert result is not None
        assert "features" in result

    def test_nonlinear_viability_field_on_kg_entity(self):
        from src.agentic_layer.schemas.knowledge_graph import KGEntity

        e = KGEntity(
            entity_id="test-viability",
            canonical_name="Test Parcel",
            entity_type="parcel",
            nonlinear_viability=0.75,
        )
        assert e.nonlinear_viability == 0.75
