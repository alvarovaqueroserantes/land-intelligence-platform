"""Unit coverage for the Tier-1 pure helpers extracted from ``LandIntelAgent``
(TD-006 / D-011, Phase 1).

These functions were moved verbatim out of the 5.6k-LOC god object; the agent
keeps thin delegating wrappers. This locks their behaviour directly (previously
only exercised indirectly) and guards the extraction against drift.
"""
from __future__ import annotations

import pytest

from src.agentic_layer.services import landintel_helpers as h
from src.agentic_layer.land_intel_agent import LandIntelAgent


def test_haversine_km_zero_and_known_distance() -> None:
    assert h.haversine_km(1.8, 20.65958, 1.8, 20.65958) == 0.0
    # One degree of longitude at the equator ≈ 111.2 km.
    assert h.haversine_km(0.0, 0.0, 0.0, 1.0) == pytest.approx(111.195, abs=0.5)


def test_candidate_id_format_and_none_coords() -> None:
    assert (
        h.candidate_id("Acme Industrial Park", 10.53820, 20.65958, "maps", "google")
        == "google:maps:acme-industrial-park:10.53820:20.65958"
    )
    assert h.candidate_id("", None, None, "inv", "overpass") == "overpass:inv:candidate:na:na"


def test_query_tokens_lowercases_and_drops_short() -> None:
    assert h.query_tokens("Industrial Land Plot") == ["industrial", "land", "plot"]
    assert h.query_tokens("a bc DEFG") == ["defg"]


def test_resolve_query_categories() -> None:
    # Land asset-class routing: query tokens map to land classes.
    assert "industrial_land" in h.resolve_query_categories("logistics warehouse plot")
    assert "residential_land" in h.resolve_query_categories("condominium housing")
    assert "agricultural_land" in h.resolve_query_categories("plantation ladang")
    # No keyword → default land asset-class set.
    assert h.resolve_query_categories("") == {
        "industrial_land",
        "residential_land",
        "commercial_land",
        "mixed_development_land",
    }


def test_query_category_from_text() -> None:
    assert h.query_category_from_text("residential housing") == "residential_land"
    assert h.query_category_from_text("retail office") == "commercial_land"
    assert h.query_category_from_text("farm plantation") == "agricultural_land"
    assert h.query_category_from_text("transit mrt station") == "transit_oriented_land"
    assert h.query_category_from_text("mixed township") == "mixed_development_land"
    # No specific keyword → industrial_land is the default land class.
    assert h.query_category_from_text("logistics warehouse") == "industrial_land"


def test_source_search_text_flattens_and_lowercases() -> None:
    text = h.source_search_text({"name": "Acme", "details": {"k": "Industrial"}, "district": "Example Site"})
    assert "acme" in text and "industrial" in text and "example_site" in text


def test_discovery_dedupe_key_variants() -> None:
    assert h.discovery_dedupe_key({"source_id": "ABC"}) == ("source_id", "abc", "")
    assert h.discovery_dedupe_key({"name": "Acme"}) == ("name", "acme", "")
    assert h.discovery_dedupe_key({"name": "Acme", "lat": 10.53820, "lon": 20.65958}) == (
        "name_coords",
        "acme",
        "10.5382:20.6596",
    )


def test_is_cognitive_failure_signals() -> None:
    assert h.is_cognitive_failure(RuntimeError("Invalid API key provided")) is True
    assert h.is_cognitive_failure(RuntimeError("quota exceeded")) is True
    assert h.is_cognitive_failure(RuntimeError("transient network glitch")) is False


def test_is_transient_tpm_failure_requires_429() -> None:
    assert h.is_transient_tpm_failure(RuntimeError("429 rate limit reached, tokens per min")) is True
    assert h.is_transient_tpm_failure(RuntimeError("too many requests")) is False  # no 429
    assert h.is_transient_tpm_failure(RuntimeError("500 internal error")) is False


def test_should_use_deterministic_scoring() -> None:
    assert h.should_use_deterministic_scoring(source_type="inventory_grounded", llm_scored_count=0, llm_score_limit=10) is True
    assert h.should_use_deterministic_scoring(source_type="maps", llm_scored_count=5, llm_score_limit=5) is True
    assert h.should_use_deterministic_scoring(source_type="maps", llm_scored_count=2, llm_score_limit=5) is False
    assert h.should_use_deterministic_scoring(source_type="maps", llm_scored_count=9, llm_score_limit=-1) is False


def test_resolve_strict_zero_quota_default_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REOS_QUOTA_STRATEGY", raising=False)
    monkeypatch.delenv("REOS_PER_CATEGORY_QUOTAS_JSON", raising=False)
    assert h.resolve_strict_zero_quota_categories() == set()


def test_resolve_strict_zero_quota_strict(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_QUOTA_STRATEGY", "strict")
    monkeypatch.setenv(
        "REOS_PER_CATEGORY_QUOTAS_JSON",
        '{"industrial_land": 0, "residential_land": 3, "commercial_land": 0}',
    )
    assert h.resolve_strict_zero_quota_categories() == {"industrial_land", "commercial_land"}


def test_filter_strict_zero_quota_passthrough_and_category_drop() -> None:
    rows = [("id1", "ctxA", {"optimizer_category": "industrial_land", "company_name": "X"}, "ctxB")]
    # No zero-cats → everything kept.
    kept, dropped = h.filter_strict_zero_quota(rows, zero_cats=set())
    assert kept == rows and dropped == 0
    # industrial_land at quota 0 → dropped on the category-field pass (no specialist call).
    kept, dropped = h.filter_strict_zero_quota(rows, zero_cats={"industrial_land"})
    assert kept == [] and dropped == 1


def test_agent_wrappers_delegate_to_helpers() -> None:
    """The thin agent wrappers must remain reachable and equal the helper output
    (guards the public attribute surface the wiring/characterization tests rely on)."""
    assert LandIntelAgent._haversine_km(0.0, 0.0, 0.0, 1.0) == h.haversine_km(0.0, 0.0, 0.0, 1.0)
    assert LandIntelAgent._is_cognitive_failure(RuntimeError("unauthorized")) is True
    assert LandIntelAgent._is_transient_tpm_failure(RuntimeError("429 tpm")) is True
    assert LandIntelAgent._candidate_id("A", None, None, "s", "p") == h.candidate_id("A", None, None, "s", "p")
