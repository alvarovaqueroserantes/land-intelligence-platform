"""S2 — Smoke tests for the three universal-ID enrichers.

These tests do NOT hit live APIs. They verify:
  - Instantiation works without dependencies that might not be installed.
  - `is_configured()` / API-key gating behaves correctly.
  - Empty / invalid inputs return None gracefully.
  - The `lookup(candidate)` contract returns the expected dict shape
    when the underlying SPARQL/REST returns a valid hit (mocked).
"""
from __future__ import annotations

from unittest.mock import patch

from src.agentic_layer.specialists.enrichers.gleif_enricher import GleifEnricher
from src.agentic_layer.specialists.enrichers.opencorporates_enricher import (
    OpenCorporatesEnricher,
)
from src.agentic_layer.specialists.enrichers.wikidata_enricher import (
    QID_REGEX,
    WikidataEnricher,
)


# ── Wikidata ───────────────────────────────────────────────────────────────


def test_wikidata_empty_name_returns_none():
    e = WikidataEnricher()
    assert e.resolve_qid(canonical_name="") is None
    assert e.resolve_qid(canonical_name="   ") is None


def test_wikidata_lookup_returns_none_on_empty_candidate():
    e = WikidataEnricher()
    assert e.lookup({}) is None


def test_wikidata_qid_regex_validates_format():
    assert QID_REGEX.match("Q1684141")
    assert QID_REGEX.match("Q1")
    assert not QID_REGEX.match("Q1684141X")
    assert not QID_REGEX.match("1684141")
    assert not QID_REGEX.match("P1684141")


def test_wikidata_lookup_with_mocked_qid():
    e = WikidataEnricher()
    with patch.object(WikidataEnricher, "resolve_qid", return_value="Q1684141"):
        result = e.lookup({
            "company_name": "PeerC Plantations",
            "country_iso2": "MY",
        })
    assert result is not None
    assert result["wikidata_qid"] == "Q1684141"
    assert result["wikidata_url"] == "https://www.wikidata.org/wiki/Q1684141"
    assert result["match_method"] == "wikidata_sparql"


def test_wikidata_from_registry_spec_returns_default_instance():
    """The `from_registry_spec(spec)` shim ignores the spec for Wikidata."""
    e = WikidataEnricher.from_registry_spec(spec=None)
    assert isinstance(e, WikidataEnricher)


# ── OpenCorporates ─────────────────────────────────────────────────────────


def test_opencorporates_unconfigured_by_default(monkeypatch):
    monkeypatch.delenv("OPENCORPORATES_API_KEY", raising=False)
    e = OpenCorporatesEnricher()
    assert e.is_configured() is False


def test_opencorporates_configured_when_key_present(monkeypatch):
    monkeypatch.setenv("OPENCORPORATES_API_KEY", "fake_token_for_test")
    e = OpenCorporatesEnricher()
    assert e.is_configured() is True


def test_opencorporates_resolve_returns_none_without_key(monkeypatch):
    monkeypatch.delenv("OPENCORPORATES_API_KEY", raising=False)
    e = OpenCorporatesEnricher()
    assert e.resolve_company_id(canonical_name="PeerC") is None


def test_opencorporates_lookup_returns_none_without_key(monkeypatch):
    monkeypatch.delenv("OPENCORPORATES_API_KEY", raising=False)
    e = OpenCorporatesEnricher()
    assert e.lookup({"company_name": "PeerC"}) is None


def test_opencorporates_lookup_returns_dict_when_match(monkeypatch):
    monkeypatch.setenv("OPENCORPORATES_API_KEY", "fake_token")
    e = OpenCorporatesEnricher()
    with patch.object(
        OpenCorporatesEnricher, "resolve_company_id", return_value="my/197801006236",
    ):
        result = e.lookup({"company_name": "PeerC", "country_iso2": "MY"})
    assert result is not None
    assert result["opencorporates_id"] == "my/197801006236"
    assert "opencorporates.com" in result["opencorporates_url"]


# ── GLEIF ──────────────────────────────────────────────────────────────────


def test_gleif_empty_name_returns_none():
    e = GleifEnricher()
    assert e.resolve_lei(canonical_name="") is None


def test_gleif_lookup_with_mocked_lei():
    e = GleifEnricher()
    with patch.object(
        GleifEnricher, "resolve_lei", return_value="549300T9Y4QH4FHWVB68",
    ):
        result = e.lookup({
            "company_name": "PeerC Plantations",
            "country_iso2": "MY",
        })
    assert result is not None
    assert result["gleif_lei"] == "549300T9Y4QH4FHWVB68"
    assert "gleif.org" in result["gleif_url"]


def test_gleif_from_registry_spec_returns_default_instance():
    e = GleifEnricher.from_registry_spec(spec=None)
    assert isinstance(e, GleifEnricher)


# ── All three are PublicRegistryEnricher subclasses ────────────────────────


def test_enrichers_inherit_public_registry_enricher():
    from src.agentic_layer.specialists.enrichers._base import PublicRegistryEnricher
    assert isinstance(WikidataEnricher(), PublicRegistryEnricher)
    assert isinstance(OpenCorporatesEnricher(), PublicRegistryEnricher)
    assert isinstance(GleifEnricher(), PublicRegistryEnricher)
