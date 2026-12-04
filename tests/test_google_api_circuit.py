"""Phase-0 hardening — shared Google-API circuit breaker.

The coordinate-enrichment geocoder (`agents/coordinate_enricher.py`) is a raw
httpx caller that now shares the `services.google_apis` circuit breaker so a
dead/misconfigured geocoding key fast-fails (permanent 403/401 disable) or a
run of transient failures trips a bounded cooldown, instead of burning the
geocode budget every desk cycle. These tests lock that behaviour.
"""
from __future__ import annotations

import math

import pytest

from src.agentic_layer.services.google_apis import (
    circuit_open,
    circuit_record,
    is_permanent_http_error,
    reset_google_api_circuits,
)

_TOKEN = "google_geocoding"


@pytest.fixture(autouse=True)
def _clean_circuits():
    reset_google_api_circuits()
    yield
    reset_google_api_circuits()


def test_fresh_token_is_closed():
    assert circuit_open(_TOKEN) is False


def test_permanent_error_hard_disables_for_process():
    circuit_record(_TOKEN, ok=False, permanent=True)
    assert circuit_open(_TOKEN) is True  # 403/401 → won't self-resolve in-process


def test_success_resets_after_failures():
    circuit_record(_TOKEN, ok=False)
    circuit_record(_TOKEN, ok=True)
    assert circuit_open(_TOKEN) is False


def test_consecutive_transient_failures_trip_cooldown(monkeypatch):
    monkeypatch.setenv("REOS_GOOGLE_API_CB_THRESHOLD", "3")
    # Below threshold → still closed.
    circuit_record(_TOKEN, ok=False)
    circuit_record(_TOKEN, ok=False)
    assert circuit_open(_TOKEN) is False
    # Hitting the threshold trips the cooldown.
    circuit_record(_TOKEN, ok=False)
    assert circuit_open(_TOKEN) is True


def test_permanent_classification():
    assert is_permanent_http_error(403) is True
    assert is_permanent_http_error(401) is True
    assert is_permanent_http_error(500) is False
    assert is_permanent_http_error(200) is False
    assert is_permanent_http_error(None) is False


def test_coordinate_enricher_uses_the_shared_token():
    # The enricher must key its breaker on the shared token so a 403 there is
    # visible to (and shared with) the rest of the Google-API health surface.
    from src.agentic_layer.agents.coordinate_enricher import CoordinateEnrichmentAgent

    assert CoordinateEnrichmentAgent._HEALTH_TOKEN == _TOKEN
    circuit_record(_TOKEN, ok=False, permanent=True)
    assert circuit_open(CoordinateEnrichmentAgent._HEALTH_TOKEN) is True
