"""Phase 1 (G-01) — LocationIdentity builder unit tests.

Locks the translation contract from the agent's listing-dict shape into the
`LocationIdentity` schema. Pure functional tests — no agent invocation, no
network.
"""
from __future__ import annotations

from typing import Any

from src.agentic_layer.schemas.location_identity import completeness_gate_passes
from src.agentic_layer.services.location_identity_builder import (
    _ASSET_CLASS_TO_NACE,
    _DEFAULT_NACE,
    build_location_identity_from_listing,
)


def _listing(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "source_id": "PLACE-1",
        "name": "Acme Industrial Land Parcel",
        "address": "Lot 42, Jalan Example Site-Example Town",
        "district": "Example Site",
        "province": "Region A",
        "lat": 10.16001,
        "lon": 20.55711,
        "provider": "brightdata_dataset",
        "asset_role": "greenfield",
        "matched_target_id": "JKK-LAND-001",
    }
    base.update(overrides)
    return base


def test_builder_succeeds_for_brightdata_native_listing() -> None:
    identity = build_location_identity_from_listing(
        listing=_listing(),
        qualified_company_name="Acme Industrial Land Parcel",
        asset_class="industrial_land",
        asset_role="greenfield",
        matched_target_id="JKK-LAND-001",
        provider_name="brightdata_dataset",
        country_iso2="MY",
    )
    assert identity is not None
    assert identity.geocode_source == "brightdata_dataset"
    assert identity.geocode_method == "provider_native"
    assert identity.geocode_confidence == 1.0
    assert identity.asset_class == "industrial_land"
    # A NACE pair is always resolved (see _ASSET_CLASS_TO_NACE / fallback).
    assert identity.industry_code
    assert identity.industry_label
    assert identity.country_iso2 == "MY"
    assert completeness_gate_passes(identity) is True


def test_builder_returns_none_when_no_coordinates() -> None:
    identity = build_location_identity_from_listing(
        listing=_listing(lat=None, lon=None),
        qualified_company_name="Acme",
        asset_class="industrial_land",
        asset_role="greenfield",
        matched_target_id="JKK-LAND-001",
        provider_name="brightdata_dataset",
        country_iso2="MY",
    )
    assert identity is None


def test_builder_returns_none_when_coordinates_unparseable() -> None:
    identity = build_location_identity_from_listing(
        listing=_listing(lat="bogus", lon=""),
        qualified_company_name="Acme",
        asset_class="industrial_land",
        asset_role="greenfield",
        matched_target_id="JKK-LAND-001",
        provider_name="brightdata_dataset",
        country_iso2="MY",
    )
    assert identity is None


def test_builder_resolves_nace_for_each_documented_category() -> None:
    """Every category documented in the builder's NACE table must map to a
    non-empty (code, label) pair."""
    for category, (code, label) in _ASSET_CLASS_TO_NACE.items():
        identity = build_location_identity_from_listing(
            listing=_listing(),
            qualified_company_name="Test",
            asset_class=category,
            asset_role="greenfield",
            matched_target_id="T-001",
            provider_name="brightdata_dataset",
            country_iso2="MY",
        )
        assert identity is not None
        assert identity.industry_code == code
        assert identity.industry_label == label


def test_unknown_category_falls_back_to_real_estate() -> None:
    identity = build_location_identity_from_listing(
        listing=_listing(),
        qualified_company_name="Test",
        asset_class="unrecognized_category",
        asset_role="greenfield",
        matched_target_id="T-001",
        provider_name="brightdata_dataset",
        country_iso2="MY",
    )
    assert identity is not None
    # Unrecognised asset class → generic real-estate NACE 68.10.
    assert identity.industry_code == _DEFAULT_NACE[0]


def test_invalid_country_falls_back_to_xx_sentinel() -> None:
    identity = build_location_identity_from_listing(
        listing=_listing(),
        qualified_company_name="Test",
        asset_class="industrial_land",
        asset_role="greenfield",
        matched_target_id="JKK-LAND-001",
        provider_name="brightdata_dataset",
        country_iso2="MYS",  # bad code
    )
    assert identity is not None
    assert identity.country_iso2 == "XX"  # sentinel, gate still passes (provider_native)


def test_brave_search_provider_maps_to_brave_search_source() -> None:
    identity = build_location_identity_from_listing(
        listing=_listing(provider="brave_search"),
        qualified_company_name="Acme",
        asset_class="industrial_land",
        asset_role="greenfield",
        matched_target_id="T-001",
        provider_name="brave_search",
        country_iso2="MY",
    )
    assert identity is not None
    assert identity.geocode_source == "brave_search"


def test_explicit_geocode_method_and_confidence_are_respected() -> None:
    identity = build_location_identity_from_listing(
        listing=_listing(),
        qualified_company_name="Acme",
        asset_class="industrial_land",
        asset_role="greenfield",
        matched_target_id="T-001",
        provider_name="brightdata_dataset",
        country_iso2="MY",
        geocode_method="brightdata_dataset_lookup",
        geocode_confidence=0.83,
    )
    assert identity is not None
    assert identity.geocode_method == "brightdata_dataset_lookup"
    assert identity.geocode_confidence == 0.83


def test_unknown_geocode_method_falls_back_to_provider_native() -> None:
    identity = build_location_identity_from_listing(
        listing=_listing(),
        qualified_company_name="Acme",
        asset_class="industrial_land",
        asset_role="greenfield",
        matched_target_id="T-001",
        provider_name="brightdata_dataset",
        country_iso2="MY",
        geocode_method="not_in_allowlist",
    )
    assert identity is not None
    assert identity.geocode_method == "provider_native"
