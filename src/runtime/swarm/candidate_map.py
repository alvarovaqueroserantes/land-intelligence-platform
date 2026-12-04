"""Flow-1 candidate map (B) — KG entities → GeoJSON for the cockpit world map.

Turns the cross-run Knowledge Graph (everything the autonomous swarm + the
operator runs have discovered) into a GeoJSON ``FeatureCollection`` the maplibre
"Swarm Map" page renders: one point per geocoded entity, with asset class,
country, known valuation signal, and run provenance as feature properties.
Read-only and defensive — a missing/empty KG yields an empty collection.
"""

from __future__ import annotations

from typing import Any, Protocol


class _EntitySource(Protocol):
    def all_entities(self) -> list[Any]: ...


def _default_kg_store() -> _EntitySource | None:
    """Resolve the KG backend — Neo4j first when credentials exist, else JSON."""
    # Ensure .env is loaded before Neo4j init
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass
    # Prefer Neo4j when available (hosts all the enriched data)
    try:
        from src.agentic_layer.services.kg_store_neo4j import Neo4jKGStore
        store = Neo4jKGStore()
        if store.is_ready():
            return store
    except Exception:
        pass
    # Fall back to the platform default (JSON/Postgres)
    try:
        from src.agentic_layer.services.kg_store import get_default_kg_store
        return get_default_kg_store()
    except Exception:
        return None


def candidate_geojson(
    *,
    kg_store: _EntitySource | None = None,
    asset_class: str | None = None,
    country_iso2: str | None = None,
    limit: int = 5000,
) -> dict[str, Any]:
    """A GeoJSON FeatureCollection of geocoded KG entities, optionally filtered
    by asset class and/or country. Includes a compact ``summary`` (counts
    by asset class + country) so the map can render facets without a second
    call."""
    store = kg_store if kg_store is not None else _default_kg_store()
    entities = store.all_entities() if store is not None else []

    asset = (asset_class or "").strip().lower() or None
    country = (country_iso2 or "").strip().upper() or None

    features: list[dict[str, Any]] = []
    by_asset_class: dict[str, int] = {}
    by_country: dict[str, int] = {}
    for entity in entities:
        lat = getattr(entity, "latitude", None)
        lon = getattr(entity, "longitude", None)
        if lat is None or lon is None:
            continue
        # Only show Platform LandIntel entities — skip legacy + generic nodes
        cat = getattr(entity, "asset_class", None) or ""
        has_land_data = (
            getattr(entity, "price_per_sqm", None) or
            getattr(entity, "area_sqm", None) or
            getattr(entity, "current_zoning_type", None) or
            getattr(entity, "assessment_summary", None)
        )
        is_land_class = str(cat).lower() in (
            "industrial_land", "residential_land", "commercial_land",
            "agricultural_land", "mixed_development_land", "transit_oriented_land"
        )
        if not is_land_class and not has_land_data:
            continue  # skip legacy entities, generic nodes, empty parcels
        iso2 = getattr(entity, "country_iso2", None)
        if asset and (cat or "").lower() != asset:
            continue
        if country and (iso2 or "").upper() != country:
            continue
        # Skip H3 cell references — geometry artifacts, not real data
        name = getattr(entity, "canonical_name", None) or ""
        if str(name).startswith("asia/"):
            continue
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [float(lon), float(lat)]},
                "properties": {
                    "entityId": getattr(entity, "entity_id", None),
                    "name": name,
                    "entityType": getattr(entity, "entity_type", None) or "parcel",
                    "assetClass": cat,
                    "countryIso2": iso2,
                    "latitude": float(lat),
                    "longitude": float(lon),
                    "locality": getattr(entity, "locality", None),
                    "region": getattr(entity, "region", None),
                    "formattedAddress": getattr(entity, "formatted_address", None),
                    "evidenceUrl": getattr(entity, "evidence_url", None),
                    "website": getattr(entity, "website", None),
                    "phone": getattr(entity, "phone", None),
                    "confidenceScore": getattr(entity, "confidence_score", None),
                    "assessmentSummary": getattr(entity, "assessment_summary", None),
                    "geocodeSource": getattr(entity, "geocode_source", None),
                    # Geo-context (M6 enrichment)
                    "elevationM": getattr(entity, "elevation_m", None),
                    "airQualityAqi": getattr(entity, "air_quality_aqi", None),
                    "solarYearlyKwh": getattr(entity, "solar_yearly_kwh", None),
                    # LandIntel parcel economics
                    "areaSqm": getattr(entity, "area_sqm", None),
                    "pricePerSqm": getattr(entity, "price_per_sqm", None),
                    "totalAskingPrice": getattr(entity, "total_asking_price", None),
                    "currency": getattr(entity, "currency", None),
                    "currentZoningType": getattr(entity, "current_zoning_type", None),
                    "terrainSlopePct": getattr(entity, "terrain_slope_pct", None),
                    "floodRiskRating": getattr(entity, "flood_risk_rating", None),
                    "distanceToMotorwayM": getattr(entity, "distance_to_motorway_m", None),
                    "distanceToPortM": getattr(entity, "distance_to_port_m", None),
                    "ownerName": getattr(entity, "owner_name", None),
                    "rezoningProbability": getattr(entity, "rezoning_probability", None),
                    "investmentScore": getattr(entity, "investment_score", None),
                    "gdv": getattr(entity, "gdv", None),
                    "viability": getattr(entity, "viability", None),
                    "nonlinearViability": getattr(entity, "nonlinear_viability", None),
                    "firstSeenRun": getattr(entity, "first_seen_run_ref", None),
                    "lastSeenRun": getattr(entity, "last_seen_run_ref", None),
                    # SpatialArbitrageAgent (stage 20)
                    "arbitrageTier": getattr(entity, "arbitrage_tier", None),
                    "arbitrageSpreadEur": getattr(entity, "arbitrage_spread_eur", None),
                    "arbitrageZScore": getattr(entity, "arbitrage_z_score", None),
                    # RegulatoryZoningFastTrackAgent (stage 15)
                    "fastTrackEligible": getattr(entity, "fast_track_eligible", None),
                    "fastTrackProgram": getattr(entity, "fast_track_program", None),
                    "fastTrackTimelineMonths": getattr(entity, "fast_track_timeline_months", None),
                    "fastTrackTimeSavingMonths": getattr(entity, "fast_track_time_saving_months", None),
                    "fastTrackGfaBonusPct": getattr(entity, "fast_track_gfa_bonus_pct", None),
                    # UtilityInfrastructureAgent (stage 16)
                    "utilityPower": getattr(entity, "utility_power", None),
                    "utilityWater": getattr(entity, "utility_water", None),
                    "utilitySewage": getattr(entity, "utility_sewage", None),
                    "utilityTelecom": getattr(entity, "utility_telecom", None),
                    "utilityConnectionCostEur": getattr(entity, "utility_connection_cost_eur", None),
                    # TitleAndEncumbranceAgent (stage 14)
                    "titleType": getattr(entity, "title_type", None),
                    "titleClean": getattr(entity, "title_clean", None),
                    "titleTenureYearsRemaining": getattr(entity, "title_tenure_years_remaining", None),
                    "titleModularBankable": getattr(entity, "title_modular_bankable", None),
                    # TODPremiumAnalystAgent (stage 10)
                    "todPremiumFactor": getattr(entity, "tod_premium_factor", None),
                    "todNearestStation": getattr(entity, "tod_nearest_station", None),
                    "todWalkTimeMinutes": getattr(entity, "tod_walk_time_minutes", None),
                    # StreetViewAuditAgent (stage 12)
                    "streetViewScore": getattr(entity, "street_view_score", None),
                    "streetViewTruckAccess": getattr(entity, "street_view_truck_access", None),
                    # CompetitorSiteAgent (stage 19)
                    "moatScore": getattr(entity, "moat_score", None),
                    "competitorDensityScore": getattr(entity, "competitor_density_score", None),
                    # ModularClusteringAgent (stage 18)
                    "clusterId": getattr(entity, "cluster_id", None),
                    "clusterParcelCount": getattr(entity, "cluster_parcel_count", None),
                    # FinancingStructureAgent (stage 22)
                    "equityIrrPct": getattr(entity, "equity_irr_pct", None),
                    "waccPct": getattr(entity, "wacc_pct", None),
                    "dscr": getattr(entity, "dscr", None),
                    "grantCaptureEur": getattr(entity, "grant_capture_eur", None),
                    # MacroRegimeAgent (stage 1)
                    "macroRegimeDemand": getattr(entity, "macro_regime_demand", None),
                    "macroFeasible": getattr(entity, "macro_feasible", None),
                },
            }
        )
        by_asset_class[cat or "unknown"] = by_asset_class.get(cat or "unknown", 0) + 1
        by_country[iso2 or "??"] = by_country.get(iso2 or "??", 0) + 1
        if len(features) >= max(1, int(limit)):
            break

    return {
        "type": "FeatureCollection",
        "features": features,
        "summary": {
            "total": len(features),
            "byAssetClass": dict(
                sorted(by_asset_class.items(), key=lambda kv: kv[1], reverse=True)
            ),
            "byCountry": dict(sorted(by_country.items(), key=lambda kv: kv[1], reverse=True)),
        },
    }


__all__ = ["candidate_geojson"]
