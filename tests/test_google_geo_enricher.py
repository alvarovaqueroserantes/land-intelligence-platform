"""Tests — GoogleGeoEnricher + the conductor's budget-gated geo-enrich pass."""

from __future__ import annotations

from dataclasses import replace

from src.agentic_layer.schemas.knowledge_graph import KGEntity
from src.agentic_layer.services import google_geo_enricher as gge
from src.agentic_layer.services.google_geo_enricher import GoogleGeoEnricher
from src.runtime.swarm.conductor import SwarmConductor
from src.runtime.swarm.config import SwarmConfig, SwarmMode


# ── fake providers ──────────────────────────────────────────────────────────
class _FakeElevation:
    cost_units = 1.0

    def __init__(self, available=True, value=27.5):
        self._a, self._v = available, value

    def available(self):
        return self._a

    def elevation_m(self, lat, lon):
        return self._v


class _FakeAirQuality:
    cost_units = 1.0

    def __init__(self, available=True, aqi=42):
        self._a, self._aqi = available, aqi

    def available(self):
        return self._a

    def current(self, lat, lon):
        return {"aqi": self._aqi, "category": "Good"}


class _FakeSolar:
    cost_units = 1.0

    def __init__(self, available=True, kwh=4200.0):
        self._a, self._kwh = available, kwh

    def available(self):
        return self._a

    def building_insights(self, lat, lon):
        return {"yearlyEnergyDcKwh": self._kwh}


class _FakeAddress:
    cost_units = 1.0

    def __init__(self, available=True, addr="1 Jln Ayam, Region A, MY"):
        self._a, self._addr = available, addr

    def available(self):
        return self._a

    def validate(self, lines, *, region_code=None):
        return {"formattedAddress": self._addr}


def _enricher(**overrides) -> GoogleGeoEnricher:
    base = dict(
        elevation=_FakeElevation(),
        air_quality=_FakeAirQuality(),
        solar=_FakeSolar(),
        address_validation=_FakeAddress(),
    )
    base.update(overrides)
    return GoogleGeoEnricher(**base)


def _entity(**kw) -> KGEntity:
    base = dict(
        entity_id="e1",
        canonical_name="Acme Foods",
        entity_type="company",
        country_iso2="MY",
        latitude=1.49,
        longitude=21.07951,
        address_line="1 Jln Ayam",
    )
    base.update(kw)
    return KGEntity(**base)


# ── enricher ─────────────────────────────────────────────────────────────────
def test_enrich_assembles_all_fields_and_cost():
    out = _enricher().enrich(lat=1.49, lon=21.07951, address_lines=["1 Jln Ayam"], region_code="MY")
    assert out.elevation_m == 27.5
    assert out.air_quality_aqi == 42
    assert out.solar_yearly_kwh == 4200.0
    assert out.validated_address == "1 Jln Ayam, Region A, MY"
    assert out.cost_units == 4.0  # 4 providers × 1 unit
    assert out.applied() is True


def test_available_and_max_cost_units():
    assert _enricher().available() is True
    assert _enricher().max_cost_units == 4.0
    none_avail = _enricher(
        elevation=_FakeElevation(available=False),
        air_quality=_FakeAirQuality(available=False),
        solar=_FakeSolar(available=False),
        address_validation=_FakeAddress(available=False),
    )
    assert none_avail.available() is False
    assert none_avail.max_cost_units == 0.0


def test_enrich_entity_fills_geo_fields():
    updated = _enricher().enrich_entity(_entity())
    assert updated is not None
    assert updated.elevation_m == 27.5
    assert updated.air_quality_aqi == 42
    assert updated.solar_yearly_kwh == 4200.0
    assert updated.validated_address == "1 Jln Ayam, Region A, MY"
    assert updated.entity_id == "e1"  # identity preserved


def test_enrich_entity_none_without_coords():
    assert _enricher().enrich_entity(_entity(latitude=None, longitude=None)) is None


def test_enrich_entity_none_when_nothing_applies():
    enr = _enricher(
        elevation=_FakeElevation(available=False),
        air_quality=_FakeAirQuality(available=False),
        solar=_FakeSolar(available=False),
        address_validation=_FakeAddress(available=False),
    )
    assert enr.enrich_entity(_entity()) is None


# ── conductor budget-gated pass ───────────────────────────────────────────────
class _StubStore:
    def __init__(self, entities):
        self._entities = entities
        self.upserted: list[KGEntity] = []

    def all_entities(self):
        return list(self._entities)

    def upsert_entity(self, entity, *, run_ref):
        self.upserted.append(entity)
        return entity

    def get_hints_for_geography(self, *, country_iso2=None, asset_class=None):
        return []


def _conductor(tmp_path, store, **cfg):
    base = SwarmConfig(
        enabled=True,
        mode=SwarmMode.SHADOW,
        asset_classes=("industrial_land",),
        country_iso2="MY",
        runtime_dir=tmp_path,
        daily_budget_units=1000.0,
    )
    return SwarmConductor(replace(base, **cfg), kg_store=store)


def test_geo_pass_enriches_geocoded_entities(tmp_path, monkeypatch):
    store = _StubStore(
        [
            _entity(entity_id="geo", latitude=1.4, longitude=103.7),
            _entity(entity_id="nocoord", latitude=None, longitude=None),
        ]
    )
    monkeypatch.setattr(gge, "get_google_geo_enricher", lambda: _enricher())
    conductor = _conductor(tmp_path, store, geo_enrich=True, geo_enrich_max=25)
    n = conductor._geo_enrich_pass()
    assert n == 1  # only the geocoded entity
    assert store.upserted and store.upserted[0].entity_id == "geo"
    assert store.upserted[0].elevation_m == 27.5
    assert conductor._budget.spent_today() == 4.0  # max_cost_units recorded


def test_geo_pass_off_by_default(tmp_path, monkeypatch):
    store = _StubStore([_entity(entity_id="geo")])
    monkeypatch.setattr(gge, "get_google_geo_enricher", lambda: _enricher())
    conductor = _conductor(tmp_path, store, geo_enrich=False)
    assert conductor._geo_enrich_pass() == 0
    assert store.upserted == []


def test_geo_pass_stops_when_budget_exhausted(tmp_path, monkeypatch):
    store = _StubStore([_entity(entity_id="geo")])
    monkeypatch.setattr(gge, "get_google_geo_enricher", lambda: _enricher())
    # ceiling below the per-entity estimate (4 units) → can't spend → no enrichment
    conductor = _conductor(tmp_path, store, geo_enrich=True, daily_budget_units=1.0)
    assert conductor._geo_enrich_pass() == 0
    assert store.upserted == []


def test_geo_pass_respects_max(tmp_path, monkeypatch):
    store = _StubStore(
        [_entity(entity_id=f"e{i}", latitude=1.0 + i, longitude=21.07366) for i in range(5)]
    )
    monkeypatch.setattr(gge, "get_google_geo_enricher", lambda: _enricher())
    conductor = _conductor(tmp_path, store, geo_enrich=True, geo_enrich_max=2)
    assert conductor._geo_enrich_pass() == 2
