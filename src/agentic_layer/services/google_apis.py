"""Google Cloud API providers (M6) — incremental, each behind its own flag.

The platform already ships Google Places (New), Place Details, and the reverse
geocoder. M6 adds the next tranche of Google Maps Platform APIs as small,
self-contained provider classes that mirror that pattern exactly: key-gated
(`GOOGLE_*_API_KEY` → `GOOGLE_PLACES_API_KEY` → `GOOGLE_MAPS_API_KEY`),
flag-gated (each OFF by default), `tls_verify()` HTTP, defensive (any error or a
disabled flag → `None`/`available()=False`), and carrying a `cost_units` figure
for the `BudgetGovernor`.

Providers + platform need they serve (see docs/operations/api-strategy.md §3):
- `GoogleAddressValidationProvider` — canonical address + verdict → KG dedup blocking key.
- `GoogleAirQualityProvider` — ambient AQI → Environmental specialist hard rule.
- `GoogleSolarProvider` — rooftop solar potential → ESG optionality in the DCF.
- `GoogleElevationProvider` — real DEM metres → gradient costing (replaces synthetic).
- `GoogleRoutesProvider` — real distance/time → portfolio multi-site routing.

All are constructed cheaply and only touch the network inside their fetch
method, so importing this module is free on the offline default path.
"""

from __future__ import annotations

import math
import os
import threading
import time
from typing import Any

import httpx

from src.config.logger import get_logger
from src.runtime.net import tls_verify

logger = get_logger("Google.APIs")


def _clean_env(*keys: str) -> str | None:
    for key in keys:
        value = os.getenv(key, "").strip().strip('"').strip("'")
        if value:
            return value
    return None


def _flag_enabled(name: str) -> bool:
    return os.getenv(name, "0").strip().lower() in {"1", "true", "yes", "on"}


# ── Per-provider fast-fail circuit ──────────────────────────────────────────
# Rationale (audit finding): a disabled/unbilled Google API returns a
# deterministic, permanent HTTP 403 on *every* call. With no breaker, the swarm
# geo-enrich pass hammered Solar/Air-Quality 40×/min for hours (5,510 calls / 0
# successes observed) — pure cost + log noise. A 403/401 is a config/auth error
# that will NOT self-resolve within the process, so we hard-disable that provider
# for the remainder of the process on the first occurrence. Transient errors
# (5xx / timeout / network) instead trip a bounded cooldown after N consecutive
# failures, and any success resets the state.
_CIRCUIT_LOCK = threading.RLock()
_CIRCUIT: dict[str, dict[str, Any]] = {}


def _cb_threshold() -> int:
    try:
        return max(1, int(os.getenv("REOS_GOOGLE_API_CB_THRESHOLD", "5")))
    except (TypeError, ValueError):
        return 5


def _cb_cooldown_seconds() -> float:
    try:
        return max(1.0, float(os.getenv("REOS_GOOGLE_API_CB_COOLDOWN_SECONDS", "300")))
    except (TypeError, ValueError):
        return 300.0


def reset_google_api_circuits() -> None:
    """Test helper — drop all per-provider circuit state."""
    with _CIRCUIT_LOCK:
        _CIRCUIT.clear()


# ── Shared circuit-breaker primitives (usable by any Google-API caller) ──────
# The coordinate-enrichment geocoder (`agents/coordinate_enricher.py`) is a raw
# httpx caller rather than a `_GoogleApiProvider` subclass, but it must share the
# same 403/401-permanent-disable + N-consecutive-failure cooldown + provider-health
# emission so a dead geocoding key fast-fails instead of burning the geocode budget
# every cycle. These free functions expose the exact machinery the class uses.

def circuit_open(token: str) -> bool:
    """True when ``token`` is hard-disabled (403/401) or inside a cooldown."""
    with _CIRCUIT_LOCK:
        st = _CIRCUIT.get(token)
        if not st:
            return False
        return time.monotonic() < float(st.get("disabled_until", 0.0))


def circuit_record(token: str, *, ok: bool, permanent: bool = False) -> None:
    """Record an outcome for ``token`` (reset on success; permanent 403/401 disable;
    else increment consecutive failures and cool down past the threshold)."""
    with _CIRCUIT_LOCK:
        st = _CIRCUIT.setdefault(token, {"disabled_until": 0.0, "consecutive": 0})
        if ok:
            st["consecutive"] = 0
            st["disabled_until"] = 0.0
            return
        if permanent:
            st["disabled_until"] = math.inf
            return
        st["consecutive"] = int(st.get("consecutive", 0)) + 1
        if st["consecutive"] >= _cb_threshold():
            st["disabled_until"] = time.monotonic() + _cb_cooldown_seconds()


def emit_provider_health(token: str, *, ok: bool) -> None:
    """Emit a success/failure to the provider-health emitter (never raises)."""
    try:
        from src.runtime.provider_health_emitter import get_provider_health_emitter

        emitter = get_provider_health_emitter()
        (emitter.record_success if ok else emitter.record_failure)(token)
    except Exception:  # noqa: BLE001 — health telemetry must never break a call
        pass


def is_permanent_http_error(status_code: int | None) -> bool:
    """A 401/403 is a config/auth error that will not self-resolve in-process."""
    return status_code in (401, 403)


class _GoogleApiProvider:
    """Shared key/flag/TLS plumbing for a single Google API."""

    flag_env: str = ""
    cost_units: float = 1.0
    #: extra key env vars checked before the shared Places/Maps keys.
    key_env: tuple[str, ...] = ()

    def __init__(self, *, api_key: str | None = None, timeout_seconds: float | None = None) -> None:
        self.api_key = api_key or _clean_env(
            *self.key_env, "GOOGLE_PLACES_API_KEY", "GOOGLE_MAPS_API_KEY"
        )
        self.timeout_seconds = float(
            timeout_seconds
            if timeout_seconds is not None
            else os.getenv("REOS_GOOGLE_PLACES_TIMEOUT_SECONDS", "30")
        )

    def flag_on(self) -> bool:
        return _flag_enabled(self.flag_env) if self.flag_env else True

    def available(self) -> bool:
        """True only when a key is configured AND the provider's flag is on."""
        return bool(self.api_key) and self.flag_on()

    # ── Per-provider circuit ──────────────────────────────────────────
    #: rolling-health token (also the circuit key). Overridable per provider.
    @property
    def health_token(self) -> str:
        return f"google_{type(self).__name__.replace('Google', '').replace('Provider', '').lower()}"

    def _circuit_open(self) -> bool:
        """True when this provider is short-circuited (hard-disabled after a
        403/401, or inside a transient cooldown). Callers skip the HTTP round-trip."""
        return circuit_open(self.health_token)

    def _circuit_record(self, *, ok: bool, permanent: bool = False) -> None:
        circuit_record(self.health_token, ok=ok, permanent=permanent)

    def _emit_health(self, *, ok: bool) -> None:
        emit_provider_health(self.health_token, ok=ok)

    @staticmethod
    def _is_permanent_error(exc: Exception) -> bool:
        """A 401/403 is a config/auth error that will not self-resolve in-process."""
        return (
            isinstance(exc, httpx.HTTPStatusError)
            and exc.response is not None
            and is_permanent_http_error(exc.response.status_code)
        )

    def _on_failure(self, exc: Exception, *, verb: str) -> None:
        permanent = self._is_permanent_error(exc)
        self._circuit_record(ok=False, permanent=permanent)
        self._emit_health(ok=False)
        if permanent:
            logger.warning(
                "%s %s failed with %s — provider disabled for this process "
                "(config/auth error; enable the API + billing on the key to re-arm).",
                type(self).__name__, verb, exc,
            )
        else:
            logger.warning("%s %s failed: %s", type(self).__name__, verb, exc)

    # ── HTTP helpers (defensive; never raise) ─────────────────────────

    def _get(self, url: str, *, params: dict[str, Any]) -> dict[str, Any] | None:
        if self._circuit_open():
            return None
        try:
            with httpx.Client(timeout=self.timeout_seconds, verify=tls_verify()) as client:
                resp = client.get(url, params=params)
            resp.raise_for_status()
            self._circuit_record(ok=True)
            self._emit_health(ok=True)
            return resp.json()
        except Exception as exc:  # noqa: BLE001 — transient → degrade to None
            self._on_failure(exc, verb="GET")
            return None

    def _post(
        self, url: str, *, json_body: dict[str, Any], headers: dict[str, str] | None = None
    ) -> dict[str, Any] | None:
        if self._circuit_open():
            return None
        try:
            with httpx.Client(timeout=self.timeout_seconds, verify=tls_verify()) as client:
                resp = client.post(url, json=json_body, headers=headers or {})
            resp.raise_for_status()
            self._circuit_record(ok=True)
            self._emit_health(ok=True)
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            self._on_failure(exc, verb="POST")
            return None


class GoogleAddressValidationProvider(_GoogleApiProvider):
    """Address Validation API → canonical address + completeness verdict.

    Feeds the KG dedup blocking key (P3b): a stable `formattedAddress` lets two
    runs that found the same site under different raw addresses merge."""

    flag_env = "REOS_GOOGLE_ADDRESS_VALIDATION_ENABLED"
    cost_units = 1.0
    key_env = ("GOOGLE_ADDRESS_VALIDATION_API_KEY",)
    endpoint = "https://addressvalidation.googleapis.com/v1:validateAddress"

    def validate(
        self, address_lines: list[str], *, region_code: str | None = None
    ) -> dict[str, Any] | None:
        if not self.available() or not address_lines:
            return None
        address: dict[str, Any] = {"addressLines": list(address_lines)}
        if region_code:
            address["regionCode"] = region_code
        body = self._post(f"{self.endpoint}?key={self.api_key}", json_body={"address": address})
        if not body:
            return None
        result = body.get("result", {}) if isinstance(body, dict) else {}
        verdict = result.get("verdict", {}) or {}
        addr = result.get("address", {}) or {}
        return {
            "formattedAddress": addr.get("formattedAddress"),
            "addressComplete": bool(verdict.get("addressComplete", False)),
            "validationGranularity": verdict.get("validationGranularity"),
        }


class GoogleAirQualityProvider(_GoogleApiProvider):
    """Air Quality API → current AQI at a coordinate (Environmental rule)."""

    flag_env = "REOS_GOOGLE_AIR_QUALITY_ENABLED"
    cost_units = 1.0
    key_env = ("GOOGLE_AIR_QUALITY_API_KEY",)
    endpoint = "https://airquality.googleapis.com/v1/currentConditions:lookup"

    def current(self, lat: float, lon: float) -> dict[str, Any] | None:
        if not self.available():
            return None
        body = self._post(
            f"{self.endpoint}?key={self.api_key}",
            json_body={"location": {"latitude": lat, "longitude": lon}},
        )
        if not body:
            return None
        indexes = body.get("indexes", []) if isinstance(body, dict) else []
        if not indexes:
            return None
        idx = indexes[0]
        return {
            "aqi": idx.get("aqi"),
            "category": idx.get("category"),
            "dominantPollutant": idx.get("dominantPollutant"),
        }


class GoogleSolarProvider(_GoogleApiProvider):
    """Solar API → rooftop solar potential (ESG optionality in the DCF)."""

    flag_env = "REOS_GOOGLE_SOLAR_ENABLED"
    cost_units = 1.0
    key_env = ("GOOGLE_SOLAR_API_KEY",)
    endpoint = "https://solar.googleapis.com/v1/buildingInsights:findClosest"

    def building_insights(self, lat: float, lon: float) -> dict[str, Any] | None:
        if not self.available():
            return None
        body = self._get(
            self.endpoint,
            params={
                "location.latitude": lat,
                "location.longitude": lon,
                "key": self.api_key or "",
            },
        )
        if not body:
            return None
        potential = body.get("solarPotential", {}) if isinstance(body, dict) else {}
        return {
            "maxArrayPanelsCount": potential.get("maxArrayPanelsCount"),
            "maxArrayAreaMeters2": potential.get("maxArrayAreaMeters2"),
            "yearlyEnergyDcKwh": (potential.get("solarPanelConfigs") or [{}])[-1].get(
                "yearlyEnergyDcKwh"
            )
            if potential.get("solarPanelConfigs")
            else None,
        }


class GoogleElevationProvider(_GoogleApiProvider):
    """Elevation API → real DEM metres (replaces synthetic gradient costing)."""

    flag_env = "REOS_GOOGLE_ELEVATION_ENABLED"
    cost_units = 1.0
    key_env = ("GOOGLE_ELEVATION_API_KEY",)
    endpoint = "https://maps.googleapis.com/maps/api/elevation/json"

    def elevation_m(self, lat: float, lon: float) -> float | None:
        if not self.available():
            return None
        body = self._get(
            self.endpoint, params={"locations": f"{lat},{lon}", "key": self.api_key or ""}
        )
        if not body or body.get("status") != "OK":
            return None
        results = body.get("results", []) or []
        if not results:
            return None
        try:
            return float(results[0].get("elevation"))
        except (TypeError, ValueError):
            return None


class GoogleRoutesProvider(_GoogleApiProvider):
    """Routes API → real distance/time between two coordinates (portfolio routing)."""

    flag_env = "REOS_GOOGLE_ROUTES_ENABLED"
    cost_units = 1.0
    key_env = ("GOOGLE_ROUTES_API_KEY",)
    endpoint = "https://routes.googleapis.com/directions/v2:computeRoutes"

    def route(
        self,
        *,
        origin: tuple[float, float],
        destination: tuple[float, float],
        travel_mode: str = "DRIVE",
    ) -> dict[str, Any] | None:
        if not self.available():
            return None
        body = self._post(
            self.endpoint,
            json_body={
                "origin": {"location": {"latLng": {"latitude": origin[0], "longitude": origin[1]}}},
                "destination": {
                    "location": {
                        "latLng": {"latitude": destination[0], "longitude": destination[1]}
                    }
                },
                "travelMode": travel_mode,
            },
            headers={
                "X-Goog-Api-Key": self.api_key or "",
                "X-Goog-FieldMask": "routes.distanceMeters,routes.duration",
                "Content-Type": "application/json",
            },
        )
        if not body:
            return None
        routes = body.get("routes", []) if isinstance(body, dict) else []
        if not routes:
            return None
        route = routes[0]
        duration = route.get("duration", "")  # e.g. "1234s"
        seconds: float | None
        try:
            seconds = float(str(duration).rstrip("s")) if duration else None
        except (TypeError, ValueError):
            seconds = None
        return {"distanceMeters": route.get("distanceMeters"), "durationSeconds": seconds}


__all__ = [
    "GoogleAddressValidationProvider",
    "GoogleAirQualityProvider",
    "GoogleSolarProvider",
    "GoogleElevationProvider",
    "GoogleRoutesProvider",
]
