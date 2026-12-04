"""Phase 1 (G-01) — LocationIdentity schema unit tests.

Locks the per-candidate identity contract: every field's presence, range
validation, and the completeness-gate behavior. Failure of any test here is
a contract regression — Phase 1+ refactors that legitimately change the schema
must update both this file AND the §15 Registry Changelog row.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-01 / §10.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.agentic_layer.schemas.location_identity import (
    GEOCODE_METHODS,
    GEOCODE_SOURCES,
    LocationIdentity,
    completeness_gate_passes,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ident(**overrides: object) -> dict[str, object]:
    """Return a valid LocationIdentity payload, optionally overridden per test."""
    base: dict[str, object] = {
        "company_name": "Acme Land Development Ltd",
        "legal_name": "Acme Land Development Ltd",
        "industry_label": "Real estate development",
        "industry_code": "68.10",
        "asset_class": "industrial_land",
        "asset_role": "greenfield",
        "address_line": "Lot 42, Jalan Example Site-Example Town",
        "locality": "Example Site",
        "region": "Region A",
        "country_iso2": "MY",
        "postal_code": "81000",
        "latitude": 10.16001,
        "longitude": 20.55711,
        "geocode_confidence": 0.92,
        "geocode_source": "brightdata_dataset",
        "geocode_method": "provider_native",
        "bbox_membership": "JKK",
        "duplicate_of": None,
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Construction & required fields
# ---------------------------------------------------------------------------


def test_minimum_valid_identity_constructs_cleanly() -> None:
    identity = LocationIdentity(**_ident())  # type: ignore[arg-type]
    assert identity.company_name == "Acme Land Development Ltd"
    assert identity.asset_class == "industrial_land"
    assert identity.country_iso2 == "MY"
    assert identity.has_provider_native_geometry() is True


def test_optional_fields_can_be_omitted() -> None:
    payload = _ident()
    payload.pop("legal_name")
    payload.pop("postal_code")
    payload.pop("duplicate_of")
    identity = LocationIdentity(**payload)  # type: ignore[arg-type]
    assert identity.legal_name is None
    assert identity.postal_code is None
    assert identity.duplicate_of is None


@pytest.mark.parametrize(
    "missing_field",
    [
        "company_name",
        "industry_label",
        "industry_code",
        "asset_class",
        "asset_role",
        "address_line",
        "locality",
        "region",
        "country_iso2",
        "latitude",
        "longitude",
        "geocode_confidence",
        "geocode_source",
        "geocode_method",
        "bbox_membership",
    ],
)
def test_required_fields_must_be_present(missing_field: str) -> None:
    payload = _ident()
    payload.pop(missing_field)
    with pytest.raises(ValidationError):
        LocationIdentity(**payload)  # type: ignore[arg-type]


def test_extra_fields_are_forbidden() -> None:
    """`extra='forbid'` keeps the schema closed — Phase 1+ additions must come
    via an explicit field, not a quietly-accepted dict key."""
    payload = _ident(unexpected_field="oops")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        LocationIdentity(**payload)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Field validators
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_country", ["MYS", "M", "12", "us-CA", ""])
def test_country_iso2_must_be_two_letters(bad_country: str) -> None:
    with pytest.raises(ValidationError):
        LocationIdentity(**_ident(country_iso2=bad_country))  # type: ignore[arg-type]


def test_country_iso2_is_uppercased() -> None:
    identity = LocationIdentity(**_ident(country_iso2="my"))  # type: ignore[arg-type]
    assert identity.country_iso2 == "MY"


@pytest.mark.parametrize("bad_lat", [-91.0, 90.5, 1000.0])
def test_latitude_range(bad_lat: float) -> None:
    with pytest.raises(ValidationError):
        LocationIdentity(**_ident(latitude=bad_lat))  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_lon", [-181.0, 180.5, 5000.0])
def test_longitude_range(bad_lon: float) -> None:
    with pytest.raises(ValidationError):
        LocationIdentity(**_ident(longitude=bad_lon))  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_conf", [-0.1, 1.1, 99.0])
def test_geocode_confidence_range(bad_conf: float) -> None:
    with pytest.raises(ValidationError):
        LocationIdentity(**_ident(geocode_confidence=bad_conf))  # type: ignore[arg-type]


def test_geocode_source_must_be_in_allowlist() -> None:
    with pytest.raises(ValidationError):
        LocationIdentity(**_ident(geocode_source="some_unknown_provider"))  # type: ignore[arg-type]


def test_geocode_method_must_be_in_allowlist() -> None:
    with pytest.raises(ValidationError):
        LocationIdentity(**_ident(geocode_method="hand_drawn_on_napkin"))  # type: ignore[arg-type]


def test_geocode_source_is_lowercased() -> None:
    identity = LocationIdentity(**_ident(geocode_source="BRIGHTDATA_DATASET"))  # type: ignore[arg-type]
    assert identity.geocode_source == "brightdata_dataset"


def test_brightdata_is_recognized_as_a_geocode_source() -> None:
    """Operational decision (project lead, 2026-05-09): BrightData is the
    primary maps provider; the schema must list both BrightData variants
    among the recognized sources."""
    assert "brightdata_dataset" in GEOCODE_SOURCES
    assert "brightdata_google_maps" in GEOCODE_SOURCES


def test_brightdata_geocode_methods_are_present() -> None:
    """The BrightData-primary cascade adds two geocoding methods (Tier 1 / Tier 2)
    that the schema must accept. Phases 12 (cost-aware router) and 8 (active
    learning) seed priors against these names."""
    assert "brightdata_dataset_lookup" in GEOCODE_METHODS
    assert "brightdata_serp_lookup" in GEOCODE_METHODS


# ---------------------------------------------------------------------------
# Completeness gate
# ---------------------------------------------------------------------------


def test_provider_native_always_passes_gate() -> None:
    """Provider-native geometry passes the gate even with very low confidence
    (defensive: in practice provider-native is always ~1.0)."""
    identity = LocationIdentity(
        **_ident(geocode_method="provider_native", geocode_confidence=0.05)
    )  # type: ignore[arg-type]
    assert completeness_gate_passes(identity) is True


def test_inferred_with_high_confidence_passes() -> None:
    identity = LocationIdentity(
        **_ident(geocode_method="brightdata_dataset_lookup", geocode_confidence=0.85)
    )  # type: ignore[arg-type]
    assert completeness_gate_passes(identity) is True


def test_inferred_below_threshold_fails() -> None:
    identity = LocationIdentity(
        **_ident(geocode_method="llm_inferred", geocode_confidence=0.30)
    )  # type: ignore[arg-type]
    assert completeness_gate_passes(identity) is False


def test_gate_threshold_is_configurable() -> None:
    identity = LocationIdentity(
        **_ident(geocode_method="overpass_lookup", geocode_confidence=0.50)
    )  # type: ignore[arg-type]
    assert completeness_gate_passes(identity, min_confidence=0.40) is True
    assert completeness_gate_passes(identity, min_confidence=0.60) is False


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def test_to_serializable_round_trips() -> None:
    """The serialized dict must round-trip cleanly so it can be persisted into
    `maps_candidate_registry.json` and consumed by the Decision Room."""
    original = LocationIdentity(**_ident())  # type: ignore[arg-type]
    payload = original.to_serializable()
    reconstructed = LocationIdentity(**payload)
    assert reconstructed == original


def test_to_serializable_excludes_no_required_fields() -> None:
    identity = LocationIdentity(**_ident())  # type: ignore[arg-type]
    payload = identity.to_serializable()
    required_keys = {
        "company_name",
        "industry_label",
        "industry_code",
        "asset_class",
        "asset_role",
        "address_line",
        "locality",
        "region",
        "country_iso2",
        "latitude",
        "longitude",
        "geocode_confidence",
        "geocode_source",
        "geocode_method",
        "bbox_membership",
    }
    assert required_keys.issubset(payload.keys())
