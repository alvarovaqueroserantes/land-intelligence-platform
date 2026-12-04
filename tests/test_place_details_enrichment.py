"""Tests for P3 — Google Place Details enrichment (reviews → Tier-1 evidence).

Hermetic: no network. The HTTP path is exercised with a fake ``httpx.Client``;
everything else is pure or uses an ``__new__``-constructed agent so the heavy
``LandIntelAgent.__init__`` never runs.
"""

from __future__ import annotations

from typing import Any

import pytest

from src.agentic_layer.maps_provider import GooglePlaceDetailsProvider
from src.agentic_layer.services.place_evidence import (
    review_volume_signal,
    reviews_to_evidence_items,
)

# ── adapter ───────────────────────────────────────────────────────────────────


def test_reviews_to_evidence_items_shape_and_drops_empty():
    reviews = [
        {"text": "We process 40 t/day of residential_land litter.", "rating": 5, "author": "A"},
        {"text": "   ", "rating": 1, "author": "B"},  # dropped
    ]
    items = reviews_to_evidence_items(reviews, place_url="https://maps/x")
    assert len(items) == 1
    item = items[0]
    assert item["source"] == "google_place_details"
    assert item["snippet"].startswith("We process 40")
    assert item["url"] == "https://maps/x"


def test_review_volume_signal_matches_specialist_scan():
    # "40 t/day" → 40 * 30 = 1200 t/month (uses the specialists' own scanner)
    tpm, citation = review_volume_signal(
        [{"text": "they handle 40 t/day here", "rating": 4}], place_url="https://maps/x"
    )
    assert tpm == 1200.0
    assert citation == "https://maps/x"
    # shorthand
    tpm2, _ = review_volume_signal([{"text": "about 5 tpd", "rating": 4}])
    assert tpm2 == 150.0
    # no explicit volume → no signal
    assert review_volume_signal([{"text": "lovely place", "rating": 5}]) == (None, None)
    assert review_volume_signal([]) == (None, None)


# ── provider ───────────────────────────────────────────────────────────────────


def test_provider_off_by_default(monkeypatch):
    monkeypatch.delenv("REOS_GOOGLE_PLACE_DETAILS_ENABLED", raising=False)
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", "k")
    provider = GooglePlaceDetailsProvider()
    assert provider.availability().status == "degraded"  # disabled
    assert provider.enrich_places(places=[{"place_id": "p1"}]) == {}  # no-op, no spend


def test_provider_enabled_but_no_key(monkeypatch):
    monkeypatch.setenv("REOS_GOOGLE_PLACE_DETAILS_ENABLED", "1")
    monkeypatch.delenv("GOOGLE_PLACES_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_MAPS_API_KEY", raising=False)
    assert GooglePlaceDetailsProvider().availability().status == "degraded"


def test_normalize_details_shape():
    raw = {
        "rating": 4.2,
        "userRatingCount": 12,
        "formattedAddress": "1 Main St",
        "nationalPhoneNumber": "+60 1",
        "websiteUri": "https://acme",
        "regularOpeningHours": {"weekdayDescriptions": ["Mon: 9-5", "Tue: 9-5"]},
        "reviews": [
            {
                "text": {"text": "we handle 5 tpd"},
                "rating": 5,
                "authorAttribution": {"displayName": "B"},
            }
        ],
    }
    norm = GooglePlaceDetailsProvider._normalize_details(raw, max_reviews=5)
    assert norm["rating"] == 4.2
    assert norm["reviews_count"] == 12
    assert norm["formatted_address"] == "1 Main St"
    assert norm["hours_text"] == "Mon: 9-5; Tue: 9-5"
    assert norm["reviews"][0]["text"] == "we handle 5 tpd"
    assert norm["reviews"][0]["author"] == "B"


def test_get_place_details_http_path(monkeypatch):
    """Happy path with a fake httpx.Client — validates request + parsing."""
    monkeypatch.setenv("REOS_GOOGLE_PLACE_DETAILS_ENABLED", "1")
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", "k")
    captured: dict[str, Any] = {}

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"id": "p1", "rating": 4.0, "reviews": []}

    class _FakeClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url, headers=None):
            captured["url"] = url
            captured["headers"] = headers
            return _Resp()

    import src.agentic_layer.maps_provider as mp

    monkeypatch.setattr(mp.httpx, "Client", _FakeClient)
    result = GooglePlaceDetailsProvider().get_place_details("p1")
    assert result["status"] == "ok"
    assert result["details"]["id"] == "p1"
    assert captured["url"].endswith("/v1/places/p1")
    assert captured["headers"]["X-Goog-Api-Key"] == "k"
    assert "reviews" in captured["headers"]["X-Goog-FieldMask"]


# ── land_intel hook (isolated via __new__, no heavy __init__) ────────────────────


class _StubStep:
    def set_metrics(self, *_a, **_k):
        pass

    def set_status(self, *_a, **_k):
        pass

    def set_error(self, *_a, **_k):
        pass


class _StubTelemetry:
    def begin(self, _name):
        return _StubStep()

    def commit(self, _step):
        pass


class _StubProvider:
    def __init__(self, *, ready: bool, enriched: dict | None = None):
        self._ready = ready
        self._enriched = enriched or {}

    def availability(self):
        from src.agentic_layer.maps_provider import ProviderAvailability

        return ProviderAvailability(
            provider="google_place_details",
            configured=self._ready,
            status="ready" if self._ready else "degraded",
            message="",
        )

    def enrich_places(self, *, places):
        return self._enriched


def _agent_with(provider):
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    agent = LandIntelAgent.__new__(LandIntelAgent)  # bypass heavy __init__
    agent.google_place_details_provider = provider
    agent._step_telemetry = _StubTelemetry()
    return agent


def test_hook_noop_when_provider_off():
    agent = _agent_with(_StubProvider(ready=False))
    cands = [{"source_id": "p1"}]
    agent._apply_google_place_details_enrichment(cands)
    assert cands == [{"source_id": "p1"}]  # untouched


def test_hook_attaches_evidence_and_backfills_nondestructively():
    enriched = {
        "p1": {
            "reviews": [{"text": "we process 40 t/day of litter", "rating": 5, "author": "X"}],
            "phone": "+60 123",
            "website": "https://acme",
            "formatted_address": "1 Main St",
            "rating": 4.5,
        }
    }
    agent = _agent_with(_StubProvider(ready=True, enriched=enriched))
    cands = [{"source_id": "p1", "evidence_link": "https://maps/p1", "phone": "EXISTING"}]
    agent._apply_google_place_details_enrichment(cands)
    cand = cands[0]
    assert cand["google_review_evidence"][0]["source"] == "google_place_details"
    assert cand["google_review_volume_gdv"] == 1200.0
    assert cand["google_review_volume_citation"]
    assert cand["place_details_source"] == "google_place_details"
    # backfill only when absent — existing phone preserved, address filled
    assert cand["phone"] == "EXISTING"
    assert cand["formatted_address"] == "1 Main St"


def test_hook_handles_candidate_without_place_id():
    agent = _agent_with(_StubProvider(ready=True, enriched={}))
    cands = [{"company_name": "no id"}]
    agent._apply_google_place_details_enrichment(cands)
    assert "google_review_evidence" not in cands[0]


# ── KGEntity foundation ─────────────────────────────────────────────────────────


def test_kgentity_has_geocode_dedup_fields():
    from src.agentic_layer.schemas.knowledge_graph import KGEntity

    e = KGEntity(entity_id="id1", canonical_name="Acme", entity_type="company")
    assert e.formatted_address is None and e.place_id is None  # default
    e2 = KGEntity(
        entity_id="id2",
        canonical_name="Acme",
        entity_type="company",
        formatted_address="1 Main St",
        place_id="ChIJxxxx",
    )
    assert e2.formatted_address == "1 Main St"
    assert e2.place_id == "ChIJxxxx"


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-v"]))
