"""Step 9 — End-to-end FacilityVerifier integration with cassette mode.

Verifies the new env-driven wiring:
  - `REOS_SENTINEL_CASSETTE_DIR` activates the cached fetcher in cassette mode
  - `REOS_VLM_CASSETTE_DIR` activates the cassette VLM detector
  - The combined pair produces a complete `verification` block with the
    documented `verification_method=satellite_vlm` discriminator

This is a CONTRACT test: it asserts the verifier's output shape under the
new wiring exactly matches the documented Pydantic shape that
`test_facility_verifier.py` exercises.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.agentic_layer.services.facility_verifier import (
    FacilityVerifier,
    SATELLITE_MATCH_ABSENT,
    SATELLITE_MATCH_LIKELY_PRESENT,
    SATELLITE_MATCH_UNCERTAIN,
    VERIFICATION_METHOD_OFFLINE_DEFAULT,
    VERIFICATION_METHOD_SATELLITE_VLM,
)


_FIXTURES = Path(__file__).parent / "fixtures"
_SENTINEL_FIXTURES = _FIXTURES / "sentinel"
_VLM_FIXTURES = _FIXTURES / "vlm"


def _cityk_candidate(idx: int = 0) -> dict:
    return {
        "candidate_id": f"cityk-{idx}",
        "name": "Surya Palm Mill",
        "category": "industrial_land",
        "lat": -6.2088,
        "lon": 106.8456,
        "priority_score": 0.9,
    }


def _cityf_candidate(idx: int = 0) -> dict:
    return {
        "candidate_id": f"cityf-{idx}",
        "name": "Pekan Residential Co",
        "category": "residential_land",
        "lat": -7.2575,
        "lon": 112.7521,
        "priority_score": 0.8,
    }


def test_cassette_path_produces_satellite_vlm_block_for_likely_present(monkeypatch):
    monkeypatch.setenv("REOS_SENTINEL_CASSETTE_DIR", str(_SENTINEL_FIXTURES))
    monkeypatch.setenv("REOS_VLM_CASSETTE_DIR", str(_VLM_FIXTURES))
    verifier = FacilityVerifier(enabled=True, default_top_n=5)
    candidates = [_cityk_candidate()]
    out = verifier.verify_top_n(candidates)
    assert len(out) == 1
    block = out[0]["verification"]
    # The Sentinel-2 cassette + VLM cassette both fire → method = satellite_vlm
    assert block["verification_method"] == VERIFICATION_METHOD_SATELLITE_VLM
    assert block["satellite_match"] == SATELLITE_MATCH_LIKELY_PRESENT
    assert block["detected_footprint_m2"] == 18500.0
    assert block["image_id"].startswith("S2A_MSIL2A_")
    assert block["thumbnail_url"].endswith(".jpg")
    assert "captured_at" in block


def test_cassette_path_produces_satellite_vlm_block_for_absent(monkeypatch):
    monkeypatch.setenv("REOS_SENTINEL_CASSETTE_DIR", str(_SENTINEL_FIXTURES))
    monkeypatch.setenv("REOS_VLM_CASSETTE_DIR", str(_VLM_FIXTURES))
    verifier = FacilityVerifier(enabled=True, default_top_n=5)
    out = verifier.verify_top_n([_cityf_candidate()])
    block = out[0]["verification"]
    assert block["verification_method"] == VERIFICATION_METHOD_SATELLITE_VLM
    assert block["satellite_match"] == SATELLITE_MATCH_ABSENT
    assert block["detected_footprint_m2"] is None


def test_offline_default_still_works_when_no_env_flags(monkeypatch):
    """Smoke: the default path (no cassette, no visual flag) still produces
    an `offline_default` block — verifying we didn't break the legacy
    behaviour."""
    for key in (
        "REOS_SENTINEL_CASSETTE_DIR",
        "REOS_VLM_CASSETTE_DIR",
        "REOS_FACILITY_VERIFIER_VISUAL",
        "REOS_FACILITY_VERIFIER_FETCHER",
    ):
        monkeypatch.delenv(key, raising=False)
    from src.agentic_layer.services.facility_verifier import _OfflineSatelliteImageFetcher

    # Force the offline fetcher so we don't actually hit the network even
    # when pystac_client is installed in this dev environment.
    verifier = FacilityVerifier(
        fetcher=_OfflineSatelliteImageFetcher(),
        enabled=True,
        default_top_n=3,
    )
    out = verifier.verify_top_n([_cityk_candidate()])
    block = out[0]["verification"]
    assert block["verification_method"] == VERIFICATION_METHOD_OFFLINE_DEFAULT
    assert block["satellite_match"] == SATELLITE_MATCH_UNCERTAIN


def test_verifier_telemetry_tallies_likely_present_under_cassette(monkeypatch):
    monkeypatch.setenv("REOS_SENTINEL_CASSETTE_DIR", str(_SENTINEL_FIXTURES))
    monkeypatch.setenv("REOS_VLM_CASSETTE_DIR", str(_VLM_FIXTURES))
    verifier = FacilityVerifier(enabled=True, default_top_n=5)
    verifier.verify_top_n([_cityk_candidate(), _cityf_candidate()])
    tele = verifier.telemetry.to_dict()
    assert tele["candidates_with_block"] == 2
    assert tele["likely_present_count"] == 1
    assert tele["absent_count"] == 1


def test_cassette_path_uses_cassette_fetcher_name(monkeypatch):
    """Telemetry should reflect the cassette fetcher name so operators
    reading the registry know the run was run against fixtures."""
    monkeypatch.setenv("REOS_SENTINEL_CASSETTE_DIR", str(_SENTINEL_FIXTURES))
    monkeypatch.setenv("REOS_VLM_CASSETTE_DIR", str(_VLM_FIXTURES))
    verifier = FacilityVerifier(enabled=True, default_top_n=5)
    tele_dict = verifier.telemetry.to_dict()
    assert tele_dict["fetcher"] == "sentinel2_cached"
    assert tele_dict["detector"] == "claude_vision_cassette"
