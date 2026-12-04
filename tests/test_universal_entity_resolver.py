"""S2 — UniversalEntityResolver cascade tests.

These tests mock the three enricher classes so they don't hit live
endpoints. They verify:
  - The feature flag gates the cascade (default off).
  - Cache hits short-circuit the network call.
  - Missing OC API key produces `opencorporates_no_api_key` warning.
  - The cascade aggregates IDs across multiple sources.
  - Empty canonical name is rejected fast.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from src.agentic_layer.services.universal_entity_resolver import (
    UniversalEntityResolver,
    UniversalIdSet,
    reset_universal_entity_resolver,
    universal_ids_enabled,
)


@pytest.fixture(autouse=True)
def _isolate_cache(tmp_path, monkeypatch):
    """Point the resolver's on-disk cache at a temp directory so tests
    don't share state."""
    monkeypatch.setenv("REOS_UNIVERSAL_IDS_CACHE_DIR", str(tmp_path / "cache"))
    reset_universal_entity_resolver()
    yield
    reset_universal_entity_resolver()


@pytest.fixture
def enabled(monkeypatch):
    """Enable the resolver."""
    monkeypatch.setenv("REOS_USE_UNIVERSAL_IDS", "true")
    yield


@pytest.fixture
def disabled(monkeypatch):
    monkeypatch.setenv("REOS_USE_UNIVERSAL_IDS", "false")
    yield


# ── Feature flag ───────────────────────────────────────────────────────────


def test_disabled_by_default_returns_empty(disabled):
    r = UniversalEntityResolver()
    result = r.resolve(canonical_name="PeerC", country_iso2="MY")
    assert result.is_empty()
    assert "disabled_by_feature_flag" in result.warnings


def test_feature_flag_can_be_true(enabled):
    assert universal_ids_enabled() is True


# ── Empty / bad inputs ─────────────────────────────────────────────────────


def test_empty_canonical_name(enabled):
    r = UniversalEntityResolver()
    result = r.resolve(canonical_name="", country_iso2="MY")
    assert result.is_empty()
    assert "empty_canonical_name" in result.warnings


def test_whitespace_canonical_name(enabled):
    r = UniversalEntityResolver()
    result = r.resolve(canonical_name="   ", country_iso2="MY")
    assert result.is_empty()


# ── Wikidata path (mocked) ─────────────────────────────────────────────────


def test_wikidata_returns_qid(enabled):
    r = UniversalEntityResolver()
    with patch(
        "src.agentic_layer.specialists.enrichers.wikidata_enricher.WikidataEnricher.resolve_qid",
        return_value="Q1684141",
    ), patch(
        "src.agentic_layer.specialists.enrichers.opencorporates_enricher.OpenCorporatesEnricher.is_configured",
        return_value=False,
    ), patch(
        "src.agentic_layer.specialists.enrichers.gleif_enricher.GleifEnricher.resolve_lei",
        return_value=None,
    ):
        result = r.resolve(canonical_name="PeerC", country_iso2="MY")
    assert result.wikidata_qid == "Q1684141"
    assert "wikidata" in result.sources_consulted


def test_wikidata_caches_result(enabled):
    r = UniversalEntityResolver()
    with patch(
        "src.agentic_layer.specialists.enrichers.wikidata_enricher.WikidataEnricher.resolve_qid",
        return_value="Q1684141",
    ) as mock_wd, patch(
        "src.agentic_layer.specialists.enrichers.opencorporates_enricher.OpenCorporatesEnricher.is_configured",
        return_value=False,
    ), patch(
        "src.agentic_layer.specialists.enrichers.gleif_enricher.GleifEnricher.resolve_lei",
        return_value=None,
    ):
        r.resolve(canonical_name="PeerC", country_iso2="MY")
        # Second call: cache hit, no fresh resolve_qid invocation.
        result2 = r.resolve(canonical_name="PeerC", country_iso2="MY")
    assert mock_wd.call_count == 1   # only one network call
    assert result2.wikidata_qid == "Q1684141"
    assert "wikidata" in result2.cache_hits


# ── OpenCorporates path (mocked) ───────────────────────────────────────────


def test_opencorporates_missing_api_key_no_op(enabled):
    r = UniversalEntityResolver()
    with patch(
        "src.agentic_layer.specialists.enrichers.wikidata_enricher.WikidataEnricher.resolve_qid",
        return_value=None,
    ), patch(
        "src.agentic_layer.specialists.enrichers.opencorporates_enricher.OpenCorporatesEnricher.is_configured",
        return_value=False,
    ), patch(
        "src.agentic_layer.specialists.enrichers.gleif_enricher.GleifEnricher.resolve_lei",
        return_value=None,
    ):
        result = r.resolve(canonical_name="x", country_iso2="MY")
    assert result.opencorporates_id is None
    assert "opencorporates_no_api_key" in result.warnings


def test_opencorporates_returns_id_when_configured(enabled):
    r = UniversalEntityResolver()
    with patch(
        "src.agentic_layer.specialists.enrichers.wikidata_enricher.WikidataEnricher.resolve_qid",
        return_value=None,
    ), patch(
        "src.agentic_layer.specialists.enrichers.opencorporates_enricher.OpenCorporatesEnricher.is_configured",
        return_value=True,
    ), patch(
        "src.agentic_layer.specialists.enrichers.opencorporates_enricher.OpenCorporatesEnricher.resolve_company_id",
        return_value="my/197801006236",
    ), patch(
        "src.agentic_layer.specialists.enrichers.gleif_enricher.GleifEnricher.resolve_lei",
        return_value=None,
    ):
        result = r.resolve(canonical_name="PeerC", country_iso2="MY")
    assert result.opencorporates_id == "my/197801006236"


# ── GLEIF path (mocked) ────────────────────────────────────────────────────


def test_gleif_returns_lei(enabled):
    r = UniversalEntityResolver()
    with patch(
        "src.agentic_layer.specialists.enrichers.wikidata_enricher.WikidataEnricher.resolve_qid",
        return_value=None,
    ), patch(
        "src.agentic_layer.specialists.enrichers.opencorporates_enricher.OpenCorporatesEnricher.is_configured",
        return_value=False,
    ), patch(
        "src.agentic_layer.specialists.enrichers.gleif_enricher.GleifEnricher.resolve_lei",
        return_value="549300T9Y4QH4FHWVB68",
    ):
        result = r.resolve(canonical_name="PeerC", country_iso2="MY")
    assert result.gleif_lei == "549300T9Y4QH4FHWVB68"


# ── Cascade across all sources ─────────────────────────────────────────────


def test_cascade_collects_all_three_ids(enabled):
    r = UniversalEntityResolver()
    with patch(
        "src.agentic_layer.specialists.enrichers.wikidata_enricher.WikidataEnricher.resolve_qid",
        return_value="Q1684141",
    ), patch(
        "src.agentic_layer.specialists.enrichers.opencorporates_enricher.OpenCorporatesEnricher.is_configured",
        return_value=True,
    ), patch(
        "src.agentic_layer.specialists.enrichers.opencorporates_enricher.OpenCorporatesEnricher.resolve_company_id",
        return_value="my/197801006236",
    ), patch(
        "src.agentic_layer.specialists.enrichers.gleif_enricher.GleifEnricher.resolve_lei",
        return_value="549300T9Y4QH4FHWVB68",
    ):
        result = r.resolve(canonical_name="PeerC", country_iso2="MY")
    assert result.wikidata_qid == "Q1684141"
    assert result.opencorporates_id == "my/197801006236"
    assert result.gleif_lei == "549300T9Y4QH4FHWVB68"
    assert set(result.sources_consulted) >= {"wikidata", "opencorporates", "gleif"}


# ── UniversalIdSet behavior ───────────────────────────────────────────────


def test_idset_is_empty_when_all_none():
    s = UniversalIdSet()
    assert s.is_empty()


def test_idset_to_audit_dict_round_trips():
    s = UniversalIdSet(wikidata_qid="Q1")
    d = s.to_audit_dict()
    assert d["wikidata_qid"] == "Q1"
    assert d["gleif_lei"] is None


# ── Network failure handled gracefully ─────────────────────────────────────


def test_network_failure_returns_empty_without_raising(enabled):
    r = UniversalEntityResolver()
    with patch(
        "src.agentic_layer.specialists.enrichers.wikidata_enricher.WikidataEnricher.resolve_qid",
        side_effect=RuntimeError("network down"),
    ), patch(
        "src.agentic_layer.specialists.enrichers.opencorporates_enricher.OpenCorporatesEnricher.is_configured",
        return_value=False,
    ), patch(
        "src.agentic_layer.specialists.enrichers.gleif_enricher.GleifEnricher.resolve_lei",
        return_value=None,
    ):
        result = r.resolve(canonical_name="op", country_iso2="MY")
    assert result.wikidata_qid is None  # graceful no-op
