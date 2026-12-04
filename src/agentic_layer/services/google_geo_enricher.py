"""GoogleGeoEnricher — make the M6 Google APIs actually used in the live loop.

M6 shipped five Google Cloud provider classes; this service composes the four
*per-coordinate* ones (Elevation, Air Quality, Solar, Address Validation) into a
single enrichment of a KG entity, writing the results onto the entity's geo
fields (`elevation_m`, `air_quality_aqi`, `solar_yearly_kwh`,
`validated_address`) so they persist to the KG (JSON + Neo4j). The fifth,
Routes, is point-to-point (portfolio routing) rather than per-entity, so it
stays available via its provider for that consumer and is not invoked here.

Everything is flag- + key-gated at the provider level: with no flags/keys the
enricher reports `available()=False` and `enrich_entity` is a no-op, so the
offline/default path is untouched. Each provider call carries a `cost_units`
figure; `max_cost_units` lets the caller (the swarm conductor) budget-gate the
pass before spending.

Reference: docs/operations/api-strategy.md §3, docs/operations/swarm-runbook.md.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from src.agentic_layer.schemas.knowledge_graph import KGEntity

logger = logging.getLogger(__name__)


@dataclass
class GeoEnrichment:
    """The geo-context produced for one coordinate, plus the units it cost."""

    elevation_m: float | None = None
    air_quality_aqi: int | None = None
    solar_yearly_kwh: float | None = None
    validated_address: str | None = None
    cost_units: float = 0.0

    def applied(self) -> bool:
        return any(
            v is not None
            for v in (
                self.elevation_m,
                self.air_quality_aqi,
                self.solar_yearly_kwh,
                self.validated_address,
            )
        )


class GoogleGeoEnricher:
    """Compose the four per-coordinate Google providers into one enrichment."""

    def __init__(
        self,
        *,
        elevation: Any | None = None,
        air_quality: Any | None = None,
        solar: Any | None = None,
        address_validation: Any | None = None,
    ) -> None:
        from src.agentic_layer.services.google_apis import (
            GoogleAddressValidationProvider,
            GoogleAirQualityProvider,
            GoogleElevationProvider,
            GoogleSolarProvider,
        )

        self._elevation = elevation or GoogleElevationProvider()
        self._air_quality = air_quality or GoogleAirQualityProvider()
        self._solar = solar or GoogleSolarProvider()
        self._address = address_validation or GoogleAddressValidationProvider()

    def _providers(self) -> list[Any]:
        return [self._elevation, self._air_quality, self._solar, self._address]

    def available(self) -> bool:
        return any(p.available() for p in self._providers())

    @property
    def max_cost_units(self) -> float:
        """Upper bound on the units one `enrich` call can spend (for budgeting)."""
        return sum(p.cost_units for p in self._providers() if p.available())

    def enrich(
        self,
        *,
        lat: float,
        lon: float,
        address_lines: list[str] | None = None,
        region_code: str | None = None,
    ) -> GeoEnrichment:
        out = GeoEnrichment()
        if self._elevation.available():
            value = self._elevation.elevation_m(lat, lon)
            if value is not None:
                out.elevation_m = float(value)
                out.cost_units += self._elevation.cost_units
        if self._air_quality.available():
            aq = self._air_quality.current(lat, lon)
            if aq and aq.get("aqi") is not None:
                try:
                    out.air_quality_aqi = int(aq["aqi"])
                except (TypeError, ValueError):
                    pass
                out.cost_units += self._air_quality.cost_units
        if self._solar.available():
            solar = self._solar.building_insights(lat, lon)
            if solar and solar.get("yearlyEnergyDcKwh") is not None:
                try:
                    out.solar_yearly_kwh = float(solar["yearlyEnergyDcKwh"])
                except (TypeError, ValueError):
                    pass
                out.cost_units += self._solar.cost_units
        if address_lines and self._address.available():
            validated = self._address.validate(address_lines, region_code=region_code)
            if validated and validated.get("formattedAddress"):
                out.validated_address = str(validated["formattedAddress"])
                out.cost_units += self._address.cost_units
        return out

    def enrich_entity(self, entity: KGEntity) -> KGEntity | None:
        """Return a copy of `entity` with geo fields filled, or None when the
        entity has no coordinates or nothing was produced."""
        if entity.latitude is None or entity.longitude is None:
            return None
        address_lines = [entity.address_line] if entity.address_line else None
        result = self.enrich(
            lat=float(entity.latitude),
            lon=float(entity.longitude),
            address_lines=address_lines,
            region_code=entity.country_iso2,
        )
        if not result.applied():
            return None
        update: dict[str, Any] = {}
        if result.elevation_m is not None:
            update["elevation_m"] = result.elevation_m
        if result.air_quality_aqi is not None:
            update["air_quality_aqi"] = result.air_quality_aqi
        if result.solar_yearly_kwh is not None:
            update["solar_yearly_kwh"] = result.solar_yearly_kwh
        if result.validated_address is not None:
            update["validated_address"] = result.validated_address
        return entity.model_copy(update=update)


_ENRICHER: GoogleGeoEnricher | None = None


def get_google_geo_enricher() -> GoogleGeoEnricher:
    global _ENRICHER
    if _ENRICHER is None:
        _ENRICHER = GoogleGeoEnricher()
    return _ENRICHER


def reset_google_geo_enricher() -> None:
    """Drop the singleton (tests / config reload)."""
    global _ENRICHER
    _ENRICHER = None


__all__ = [
    "GeoEnrichment",
    "GoogleGeoEnricher",
    "get_google_geo_enricher",
    "reset_google_geo_enricher",
]
