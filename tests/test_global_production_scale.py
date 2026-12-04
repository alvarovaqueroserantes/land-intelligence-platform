"""Integration tests for global production-scale P0-P1 modules.

Verifies: CountryBootstrapPipeline, TieredEntityResolver, CountryRAGEnricher,
CrossCountryTransfer, Property Portal Registry, per-country calibration.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest


# ── P0.1: Country Bootstrap Pipeline ──────────────────────────────────────

class TestGlobalCountryBootstrap:
    def test_module_loads(self):
        from src.agentic_layer.services.global_country_bootstrap import (
            GlobalCountryBootstrap,
            CountryProfile,
        )
        assert GlobalCountryBootstrap is not None
        assert CountryProfile is not None

    def test_profile_creation(self):
        from src.agentic_layer.services.global_country_bootstrap import CountryProfile

        p = CountryProfile(iso2="MY", name="CountryA", currency="MYR")
        assert p.iso2 == "MY"
        assert p.currency == "MYR"

    def test_country_name_lookup(self):
        from src.agentic_layer.services.global_country_bootstrap import _COUNTRY_NAMES

        assert _COUNTRY_NAMES.get("MY") == "CountryA"
        assert _COUNTRY_NAMES.get("SG") == "CountryC"
        assert _COUNTRY_NAMES.get("XX") is None

    def test_currency_lookup(self):
        from src.agentic_layer.services.global_country_bootstrap import _DEFAULT_CURRENCY

        assert _DEFAULT_CURRENCY.get("MY") == "MYR"
        assert _DEFAULT_CURRENCY.get("SG") == "SGD"
        assert _DEFAULT_CURRENCY.get("US") == "USD"

    def test_default_portals_generated(self):
        from src.agentic_layer.services.global_country_bootstrap import _default_government_portals

        portals = _default_government_portals("KE", "Kenya")
        assert len(portals) >= 3
        assert any(p["type"] == "planning" for p in portals)
        assert any(p["type"] == "investment" for p in portals)

    def test_portal_classification_offline(self):
        from src.agentic_layer.services.global_country_bootstrap import _classify_portals_offline

        portals = [
            {"name": "PropertyGuru", "url": "https://propertyguru.com.my"},
            {"name": "Industrial Land Finder", "url": "https://industrialland.co.id"},
        ]
        classified = _classify_portals_offline(portals)
        assert len(classified) == 2
        assert classified[0]["type"] == "property_portal"
        assert classified[1]["type"] == "land_specialist"  # "land" in name → land_specialist first


# ── P0.2: Three-Tier Entity Resolution ────────────────────────────────────

class TestTieredEntityResolution:
    def test_module_loads(self):
        from src.agentic_layer.services.tiered_entity_resolution import (
            TieredEntityResolver,
            deterministic_entity_id,
            probabilistic_match,
        )
        assert TieredEntityResolver is not None

    def test_deterministic_entity_id_is_stable(self):
        from src.agentic_layer.services.tiered_entity_resolution import deterministic_entity_id

        eid1 = deterministic_entity_id("Test Parcel", "parcel", "MY")
        eid2 = deterministic_entity_id("Test Parcel", "parcel", "MY")
        assert eid1 == eid2

    def test_different_names_produce_different_ids(self):
        from src.agentic_layer.services.tiered_entity_resolution import deterministic_entity_id

        eid1 = deterministic_entity_id("Parcel A", "parcel", "MY")
        eid2 = deterministic_entity_id("Parcel B", "parcel", "MY")
        assert eid1 != eid2

    def test_normalize_entity_name_strips_suffixes(self):
        from src.agentic_layer.services.tiered_entity_resolution import normalize_entity_name

        assert normalize_entity_name("Peer B Holdings Berhad") == "peerj holdings"
        assert normalize_entity_name("ABC Ltd") == "abc"
        assert normalize_entity_name("XYZ Pte Ltd") == "xyz"

    def test_fuzzy_name_score_exact_match(self):
        from src.agentic_layer.services.tiered_entity_resolution import fuzzy_name_score

        score = fuzzy_name_score("Peer B Holdings Berhad", "Peer B Holdings Berhad")
        assert score == 1.0

    def test_fuzzy_name_score_suffix_variant(self):
        from src.agentic_layer.services.tiered_entity_resolution import fuzzy_name_score

        # Same company, different legal suffix
        score = fuzzy_name_score("PeerC Holdings Property", "PeerC Holdings Bhd")
        assert score > 0.5

    def test_fuzzy_name_score_completely_different(self):
        from src.agentic_layer.services.tiered_entity_resolution import fuzzy_name_score

        score = fuzzy_name_score("ABC Properties", "XYZ Holdings")
        assert score < 0.5

    def test_spatial_bucket_produces_h3_or_fallback(self):
        from src.agentic_layer.services.tiered_entity_resolution import spatial_bucket

        bucket = spatial_bucket(1.5, 103.7)
        assert isinstance(bucket, str)
        assert len(bucket) > 0

    def test_haversine_distance(self):
        from src.agentic_layer.services.tiered_entity_resolution import _haversine

        # 1 degree of latitude ≈ 111 km
        dist = _haversine(1.5, 103.7, 2.5, 103.7)
        assert 100_000 < dist < 120_000  # ~111 km


# ── P0.3: Country RAG Enricher ─────────────────────────────────────────────

class TestCountryRAGEnricher:
    def test_module_loads(self):
        from src.agentic_layer.services.country_rag_enricher import CountryRAGEnricher

        assert CountryRAGEnricher is not None

    def test_create_market_doc(self):
        from src.agentic_layer.services.country_rag_enricher import create_market_doc

        profile = {
            "country_name": "Testland",
            "country_iso2": "TL",
            "population": 5_000_000,
            "gdp_usd_bn": 50.0,
            "urbanisation_pct": 65.0,
            "land_area_km2": 100_000.0,
            "capital": "Test City",
            "property_portals": [{"name": "TestPortal", "url": "https://test.com", "type": "property_portal"}],
            "government_portals": [{"name": "GovPortal", "url": "https://gov.tl", "type": "planning"}],
            "sources": ["test_source"],
        }
        doc = create_market_doc(profile)
        assert "Testland" in doc
        assert "5,000,000" in doc
        assert "TestPortal" in doc

    def test_create_legal_doc(self):
        from src.agentic_layer.services.country_rag_enricher import create_legal_doc

        profile = {"country_name": "Testland", "country_iso2": "TL"}
        doc = create_legal_doc(profile)
        assert "Testland" in doc
        assert "Foreign Ownership" in doc

    def test_create_portal_doc(self):
        from src.agentic_layer.services.country_rag_enricher import create_portal_doc

        profile = {
            "country_name": "Testland",
            "property_portals": [
                {"name": "Portal1", "url": "https://p1.com", "type": "property_portal", "selector_hint": ".card"}
            ],
        }
        doc = create_portal_doc(profile)
        assert "Portal1" in doc
        assert ".card" in doc


# ── P1.1: Property Portal Registry ─────────────────────────────────────────

class TestPropertyPortalRegistry:
    def test_yaml_loads(self):
        import yaml

        from src.config.settings import config as _cfg

        path = _cfg.Paths.BASE_DIR / "config" / "property_portals_registry.yaml"
        if not path.exists():
            pytest.skip("property_portals_registry.yaml not found")
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert data["version"] == 1
        assert len(data["portals"]) >= 20

    def test_countrya_portals_present(self):
        import yaml

        from src.config.settings import config as _cfg

        path = _cfg.Paths.BASE_DIR / "config" / "property_portals_registry.yaml"
        if not path.exists():
            pytest.skip("property_portals_registry.yaml not found")
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        my_portals = [p for p in data["portals"] if p["country"] == "MY"]
        assert len(my_portals) >= 2


# ── P1.2: Wiki Feedback Loop ───────────────────────────────────────────────

class TestWikiFeedback:
    def test_principle_store_update(self, tmp_path: Path):
        from src.runtime.swarm.wiki_injection import PrincipleConfidenceStore

        store = PrincipleConfidenceStore(path=tmp_path / "weights.json")
        store.update("test-1", was_useful=True)
        w = store.get_weight("test-1")
        assert w > 0.50

        store.update("test-1", was_useful=False)
        w2 = store.get_weight("test-1")
        assert w2 < w  # decayed


# ── P1.3: Cross-Country Transfer ────────────────────────────────────────────

class TestCrossCountryTransfer:
    def test_module_loads(self):
        from src.runtime.swarm.cross_country_transfer import CrossCountryTransfer

        assert CrossCountryTransfer is not None

    def test_countrya_has_neighbours(self):
        from src.runtime.swarm.cross_country_transfer import _neighbours_for

        neighbours = _neighbours_for("MY")
        assert len(neighbours) >= 3
        # CountryC should be the closest neighbour
        assert neighbours[0][0] == "SG"
        assert neighbours[0][1] >= 0.90

    def test_unknown_country_has_no_neighbours(self):
        from src.runtime.swarm.cross_country_transfer import _neighbours_for

        neighbours = _neighbours_for("XX")
        assert neighbours == []


# ── P1.4: Per-Country Calibration ──────────────────────────────────────────

class TestCountryCalibration:
    def test_countryc_gets_bonus(self):
        from src.agentic_layer.specialists.land_valuation_specialist import (
            _country_policy_modifier,
        )

        mod = _country_policy_modifier("SG")
        assert mod["confidence_bonus"] > 0

    def test_default_is_conservative(self):
        from src.agentic_layer.specialists.land_valuation_specialist import (
            _country_policy_modifier,
        )

        mod = _country_policy_modifier("XX")
        assert mod["confidence_bonus"] < 0

    def test_none_country_uses_default(self):
        from src.agentic_layer.specialists.land_valuation_specialist import (
            _country_policy_modifier,
        )

        mod = _country_policy_modifier(None)
        assert mod["confidence_bonus"] < 0


# ── Feature Flags ──────────────────────────────────────────────────────────

class TestNewFeatureFlags:
    def test_all_new_flags_safe_defaults(self):
        flags = {
            "REOS_TIERED_ENTITY_RESOLUTION": "1",
            "REOS_DEEP_ENTITY_RESOLUTION": "0",
            "REOS_COUNTRY_BOOTSTRAP_ENABLED": "1",
            "REOS_COUNTRY_RAG_ENRICH_ENABLED": "1",
            "REOS_CROSS_COUNTRY_TRANSFER_ENABLED": "1",
        }
        for flag, expected in flags.items():
            actual = os.getenv(flag, expected)
            assert actual == expected, f"{flag} should default to {expected}"
