"""Scenario and preset registry for operator-facing orchestration."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import asin, cos, radians, sin, sqrt
from typing import Any

from src.config.settings import config, slugify_city_name


@dataclass(frozen=True)
class ScenarioDefinition:
    scenario_id: str
    label: str
    description: str
    city_name: str
    mode: str
    default_search_radius_km: float
    default_anchor_site: dict[str, float] | None = None
    default_anchor_label: str | None = None
    default_map_center: dict[str, float] | None = None
    allowed_asset_classes: tuple[str, ...] = (
        "industrial_land", "residential_land", "commercial_land", "mixed_development_land",
    )
    provider_defaults: dict[str, Any] = field(default_factory=dict)
    site_operating_profile: dict[str, Any] = field(default_factory=dict)
    is_poc: bool = False

    @property
    def city_slug(self) -> str:
        return slugify_city_name(self.city_name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenarioId": self.scenario_id,
            "label": self.label,
            "description": self.description,
            "cityName": self.city_name,
            "citySlug": self.city_slug,
            "mode": self.mode,
            "defaultSearchRadiusKm": float(self.default_search_radius_km),
            "defaultAnchorSite": dict(self.default_anchor_site) if self.default_anchor_site else None,
            "defaultAnchorLabel": self.default_anchor_label,
            "defaultMapCenter": dict(self.default_map_center) if self.default_map_center else None,
            "allowedAssetClasses": list(self.allowed_asset_classes),
            "providerDefaults": dict(self.provider_defaults),
            "siteOperatingProfile": dict(self.site_operating_profile),
            "isPoc": self.is_poc,
        }


REFERENCE_SINGLE_SITE_POC_ID = "reference_single_site_poc"
MACRO_DISCOVERY_ID = "region_a_macro_discovery"

_SCENARIO_REGISTRY: dict[str, ScenarioDefinition] = {
    REFERENCE_SINGLE_SITE_POC_ID: ScenarioDefinition(
        scenario_id=REFERENCE_SINGLE_SITE_POC_ID,
        label="Reference Single-Site PoC",
        description="Anchored single-site land assessment around the selected industrial location.",
        city_name=config.Spatial.REGION_NAME,
        mode="anchored_single_site",
        default_search_radius_km=config.Spatial.ANCHORED_TARGET_RADIUS_KM,
        default_anchor_site={
            "lat": 10.16001,
            "lon": 20.55711,
        },
        default_anchor_label="Example Site Mas reference site",
        default_map_center={
            "lat": 10.16001,
            "lon": 20.55711,
        },
        provider_defaults={
            "mapsProvider": "google_places",
            "webEvidenceProvider": "brave_search",
            "inventoryFallback": "reference_inventory",
            "candidateMapsProvider": "brightdata_google_maps",
        },
        site_operating_profile={
            "profileId": "region_a_reference",
            "label": "Region A reference profile",
            "knowledgeMode": "regional_ground_truth",
            "supportsInventoryFallback": True,
            "commercialSupport": "strong",
            "syntheticMarketContextPath": "data/04_external/synthetic_contexts/countrya_region_a_business_context.json",
        },
        is_poc=True,
    ),
    MACRO_DISCOVERY_ID: ScenarioDefinition(
        scenario_id=MACRO_DISCOVERY_ID,
        label="Region A-CountryC Macro Discovery",
        description="Macro-regional exploration mode using the existing Region A-CountryC bounding box.",
        city_name=config.Spatial.REGION_NAME,
        mode="macro_discovery",
        default_search_radius_km=config.Spatial.ANCHORED_TARGET_RADIUS_KM,
        default_map_center={
            "lat": 1.925,
            "lon": 20.32998,
        },
        provider_defaults={
            "mapsProvider": "google_places",
            "webEvidenceProvider": "brave_search",
        },
        site_operating_profile={
            "profileId": "macro_regional_reference",
            "label": "Region A macro reference profile",
            "knowledgeMode": "regional_ground_truth",
            "supportsInventoryFallback": True,
            "commercialSupport": "strong",
        },
        is_poc=False,
    ),
}

GLOBAL_DEFAULT_OPERATING_PROFILE: dict[str, Any] = {
    "profileId": "global_default_profile",
    "label": "Global default anchored profile",
    "knowledgeMode": "transferred_knowledge",
    "supportsInventoryFallback": False,
    "commercialSupport": "degraded",
    "genericAssetCategories": ["industrial_land", "residential_land", "commercial_land", "mixed_development_land"],
    "commercialDefaults": {
        "electricity_price_eur_mwh": 175.0,
        "co2_price_eur_ton": 85.0,
        "heat_price_eur_mwh": 35.0,
        "corporate_tax_rate_pct": 0.24,
        "primary_servicing_cost_eur_sqm": 0.0,
        "secondary_servicing_cost_eur_sqm": 0.0,
    },
}


def _haversine_km(lat_a: float, lon_a: float, lat_b: float, lon_b: float) -> float:
    radius_km = 6371.0088
    d_lat = radians(lat_b - lat_a)
    d_lon = radians(lon_b - lon_a)
    term = sin(d_lat / 2.0) ** 2 + cos(radians(lat_a)) * cos(radians(lat_b)) * sin(d_lon / 2.0) ** 2
    return float(2.0 * radius_km * asin(sqrt(term)))


def resolve_site_operating_profile(
    scenario_id: str | None,
    anchor_site: dict[str, float] | None,
    *,
    support_radius_km: float = 250.0,
) -> dict[str, Any]:
    scenario = get_scenario_definition(scenario_id)
    profile = dict(scenario.site_operating_profile or {})
    default_anchor = scenario.default_anchor_site or {}
    if not anchor_site or not default_anchor:
        return dict(profile or GLOBAL_DEFAULT_OPERATING_PROFILE)
    try:
        distance_km = _haversine_km(
            float(anchor_site["lat"]),
            float(anchor_site["lon"]),
            float(default_anchor["lat"]),
            float(default_anchor["lon"]),
        )
    except Exception:
        return dict(GLOBAL_DEFAULT_OPERATING_PROFILE)
    if distance_km <= support_radius_km:
        return {
            **dict(GLOBAL_DEFAULT_OPERATING_PROFILE),
            **profile,
            "distanceFromReferenceKm": distance_km,
            "supportRadiusKm": support_radius_km,
        }
    return {
        **dict(GLOBAL_DEFAULT_OPERATING_PROFILE),
        "distanceFromReferenceKm": distance_km,
        "supportRadiusKm": support_radius_km,
    }


def list_scenarios() -> list[dict[str, Any]]:
    return [item.to_dict() for item in _SCENARIO_REGISTRY.values()]


def get_scenario_definition(scenario_id: str | None) -> ScenarioDefinition:
    normalized = str(scenario_id or REFERENCE_SINGLE_SITE_POC_ID).strip()
    return _SCENARIO_REGISTRY.get(normalized, _SCENARIO_REGISTRY[REFERENCE_SINGLE_SITE_POC_ID])
