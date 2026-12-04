"""M6 tests — Google Cloud API providers (mocked HTTP + flag-off no-op)."""

from __future__ import annotations

import pytest

from src.agentic_layer.services import google_apis as ga


class _FakeResp:
    status_code = 200

    def __init__(self, body):
        self._body = body

    def json(self):
        return self._body

    def raise_for_status(self):
        return None


class _FakeClient:
    def __init__(self, body, capture):
        self._body = body
        self._cap = capture

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get(self, url, params=None):
        self._cap.update(method="GET", url=url, params=params)
        return _FakeResp(self._body)

    def post(self, url, json=None, headers=None):
        self._cap.update(method="POST", url=url, json=json, headers=headers)
        return _FakeResp(self._body)


def _install(monkeypatch, body):
    cap: dict = {}
    monkeypatch.setattr(ga.httpx, "Client", lambda *a, **k: _FakeClient(body, cap))
    return cap


@pytest.fixture
def _key(monkeypatch):
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", "sk-google-test")


# ── flag gating (shared behaviour) ───────────────────────────────────────────
PROVIDERS = [
    (ga.GoogleAddressValidationProvider, "REOS_GOOGLE_ADDRESS_VALIDATION_ENABLED"),
    (ga.GoogleAirQualityProvider, "REOS_GOOGLE_AIR_QUALITY_ENABLED"),
    (ga.GoogleSolarProvider, "REOS_GOOGLE_SOLAR_ENABLED"),
    (ga.GoogleElevationProvider, "REOS_GOOGLE_ELEVATION_ENABLED"),
    (ga.GoogleRoutesProvider, "REOS_GOOGLE_ROUTES_ENABLED"),
]


@pytest.mark.parametrize("cls,flag", PROVIDERS)
def test_unavailable_without_flag_even_with_key(cls, flag, monkeypatch, _key):
    monkeypatch.delenv(flag, raising=False)  # flag off (default)
    assert cls().available() is False


@pytest.mark.parametrize("cls,flag", PROVIDERS)
def test_unavailable_without_key(cls, flag, monkeypatch):
    # Clear the provider-specific key_env (checked first) AND the shared
    # Places/Maps keys, so the test is hermetic regardless of an autoloaded .env.
    for key in (*cls.key_env, "GOOGLE_PLACES_API_KEY", "GOOGLE_MAPS_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(flag, "1")  # flag on but no key
    assert cls().available() is False


@pytest.mark.parametrize("cls,flag", PROVIDERS)
def test_available_with_flag_and_key(cls, flag, monkeypatch, _key):
    monkeypatch.setenv(flag, "1")
    assert cls().available() is True


# ── flag-off no-op: no HTTP issued ───────────────────────────────────────────
def test_flag_off_no_http(monkeypatch, _key):
    cap = _install(monkeypatch, {})
    monkeypatch.delenv("REOS_GOOGLE_ELEVATION_ENABLED", raising=False)
    assert ga.GoogleElevationProvider().elevation_m(1.0, 21.07366) is None
    assert cap == {}  # never touched the network


# ── per-provider parse ───────────────────────────────────────────────────────
def test_address_validation_parses(monkeypatch, _key):
    monkeypatch.setenv("REOS_GOOGLE_ADDRESS_VALIDATION_ENABLED", "1")
    cap = _install(
        monkeypatch,
        {
            "result": {
                "verdict": {"addressComplete": True, "validationGranularity": "PREMISE"},
                "address": {"formattedAddress": "1 Jln Ayam, Region A, MY"},
            }
        },
    )
    out = ga.GoogleAddressValidationProvider().validate(["1 Jln Ayam"], region_code="MY")
    assert out == {
        "formattedAddress": "1 Jln Ayam, Region A, MY",
        "addressComplete": True,
        "validationGranularity": "PREMISE",
    }
    assert cap["method"] == "POST" and "validateAddress" in cap["url"]
    assert cap["json"]["address"]["regionCode"] == "MY"


def test_air_quality_parses(monkeypatch, _key):
    monkeypatch.setenv("REOS_GOOGLE_AIR_QUALITY_ENABLED", "1")
    _install(
        monkeypatch,
        {"indexes": [{"aqi": 42, "category": "Good air quality", "dominantPollutant": "pm25"}]},
    )
    out = ga.GoogleAirQualityProvider().current(1.49, 21.07951)
    assert out == {"aqi": 42, "category": "Good air quality", "dominantPollutant": "pm25"}


def test_solar_parses(monkeypatch, _key):
    monkeypatch.setenv("REOS_GOOGLE_SOLAR_ENABLED", "1")
    _install(
        monkeypatch,
        {
            "solarPotential": {
                "maxArrayPanelsCount": 120,
                "maxArrayAreaMeters2": 200.0,
                "solarPanelConfigs": [{"yearlyEnergyDcKwh": 1000.0}, {"yearlyEnergyDcKwh": 4200.0}],
            }
        },
    )
    out = ga.GoogleSolarProvider().building_insights(1.49, 21.07951)
    assert out["maxArrayPanelsCount"] == 120
    assert out["yearlyEnergyDcKwh"] == 4200.0  # last config


def test_elevation_parses(monkeypatch, _key):
    monkeypatch.setenv("REOS_GOOGLE_ELEVATION_ENABLED", "1")
    cap = _install(monkeypatch, {"status": "OK", "results": [{"elevation": 27.5}]})
    assert ga.GoogleElevationProvider().elevation_m(1.49, 21.07951) == 27.5
    assert cap["params"]["locations"] == "1.49,21.07951"


def test_elevation_non_ok_returns_none(monkeypatch, _key):
    monkeypatch.setenv("REOS_GOOGLE_ELEVATION_ENABLED", "1")
    _install(monkeypatch, {"status": "ZERO_RESULTS", "results": []})
    assert ga.GoogleElevationProvider().elevation_m(0.0, 0.0) is None


def test_routes_parses_duration_seconds(monkeypatch, _key):
    monkeypatch.setenv("REOS_GOOGLE_ROUTES_ENABLED", "1")
    cap = _install(monkeypatch, {"routes": [{"distanceMeters": 15400, "duration": "1320s"}]})
    out = ga.GoogleRoutesProvider().route(origin=(1.4, 103.7), destination=(1.5, 20.89279))
    assert out == {"distanceMeters": 15400, "durationSeconds": 1320.0}
    # field mask + api key go in headers (Routes API contract)
    assert "X-Goog-FieldMask" in cap["headers"]
    assert cap["headers"]["X-Goog-Api-Key"] == "sk-google-test"


def test_http_error_degrades_to_none(monkeypatch, _key):
    monkeypatch.setenv("REOS_GOOGLE_AIR_QUALITY_ENABLED", "1")

    class _Boom:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, *a, **k):
            raise RuntimeError("network down")

    monkeypatch.setattr(ga.httpx, "Client", lambda *a, **k: _Boom())
    assert ga.GoogleAirQualityProvider().current(1.0, 1.0) is None
