"""Cadastre adapter base: the normalized parcel model + the adapter ABC.

Every adapter returns a :class:`CadastreParcel` (or ``None`` on miss/error) — a
country-agnostic normalization of "the authoritative parcel at this point". The
ABC provides a defensive HTTP fetch (``_fetch_text`` / ``_fetch_json``) that
reuses the shared Google-API circuit-breaker + provider-health so a dead cadastre
endpoint hard-fails once and then short-circuits (never raises, never blocks).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import httpx

from src.agentic_layer.services.google_apis import (
    circuit_open,
    circuit_record,
    emit_provider_health,
    is_permanent_http_error,
)
from src.config.logger import get_logger
from src.runtime.net import tls_verify

logger = get_logger("Cadastre")


@dataclass
class CadastreParcel:
    """Authoritative land-parcel record, normalized across every country/protocol.

    Only the open/authoritative layer is populated by default (geometry, area,
    land-use, reference); ``owner_name`` / ``encumbrances`` are filled ONLY when
    the country pack declares ``capabilities.ownership`` true and the source
    exposes them — never fabricated. ``attributes`` carries country-specific
    extras without schema churn.
    """

    cadastral_reference: str | None = None
    boundary_geojson: str | None = None  # GeoJSON geometry string (parcel polygon)
    latitude: float | None = None  # authoritative parcel centroid
    longitude: float | None = None
    area_sqm: float | None = None  # officially registered surface area
    land_use: str | None = None  # official statutory land-use / zoning designation
    tenure: str | None = None  # freehold / leasehold / … (where published)
    legal_status: str | None = None  # registered / pending / disputed (where published)
    owner_name: str | None = None  # only when capabilities.ownership is true
    encumbrances: str | None = None  # charges / liens / caveats (best-effort)
    source_authority: str | None = None  # the registry that produced this record
    attributes: dict[str, Any] = field(default_factory=dict)

    def is_specific(self) -> bool:
        """True when this is an authoritative, specifically-located parcel: it
        carries a cadastral reference AND a real coordinate or boundary. Used to
        decide whether it can serve as an accurate geocode (``geocode_source =
        "cadastre"``) for the strict-location gate."""
        has_point = self.latitude is not None and self.longitude is not None
        return bool(self.cadastral_reference) and (has_point or bool(self.boundary_geojson))


class CadastreAdapter(ABC):
    """Config-driven adapter for one cadastre protocol.

    Concrete subclasses set :attr:`protocol` and implement :meth:`resolve_parcel`.
    All wiring (endpoint / layer / field-map / capabilities / SRS) is injected
    from the country pack, so the same adapter class serves every country that
    speaks its protocol.
    """

    protocol: str = ""

    def __init__(
        self,
        *,
        endpoint: str,
        field_map: dict[str, str] | None = None,
        capabilities: dict[str, bool] | None = None,
        srs: str = "EPSG:4326",
        layer: str | None = None,
        authority: str | None = None,
        timeout_seconds: float = 20.0,
        params: dict[str, Any] | None = None,
    ) -> None:
        self.endpoint = str(endpoint or "").strip()
        self.field_map = dict(field_map or {})
        self._capabilities = {str(k): bool(v) for k, v in (capabilities or {}).items()}
        self.srs = srs or "EPSG:4326"
        self.layer = layer
        self.authority = authority
        self.timeout_seconds = float(timeout_seconds)
        self.params = dict(params or {})

    # ── contract ────────────────────────────────────────────────────────────
    @abstractmethod
    def resolve_parcel(self, latitude: float, longitude: float) -> CadastreParcel | None:
        """Return the authoritative parcel at (lat, lon), or ``None`` on miss/error."""

    def capabilities(self) -> dict[str, bool]:
        """What this country's cadastre exposes (geometry/area/land_use/ownership…).
        Adapters/enrichers read this to know which fields are trustworthy — the
        'general, not hardcoded' contract: reason over what's declared available."""
        return dict(self._capabilities)

    def available(self) -> bool:
        return bool(self.endpoint)

    # ── shared defensive HTTP (never raises; circuit-broken) ──────────────────
    @property
    def health_token(self) -> str:
        return f"cadastre_{self.protocol or type(self).__name__.lower()}"

    def _circuit_open(self) -> bool:
        return circuit_open(self.health_token)

    def _record(self, *, ok: bool, exc: Exception | None = None) -> None:
        permanent = bool(
            exc is not None
            and isinstance(exc, httpx.HTTPStatusError)
            and exc.response is not None
            and is_permanent_http_error(exc.response.status_code)
        )
        circuit_record(self.health_token, ok=ok, permanent=permanent)
        emit_provider_health(self.health_token, ok=ok)
        if not ok and exc is not None:
            logger.warning("%s fetch failed (%s): %s", type(self).__name__, self.health_token, exc)

    def _fetch(self, url: str, *, params: dict[str, Any] | None = None) -> httpx.Response | None:
        if self._circuit_open():
            return None
        try:
            with httpx.Client(timeout=self.timeout_seconds, verify=tls_verify()) as client:
                resp = client.get(url, params=params or None)
            resp.raise_for_status()
            self._record(ok=True)
            return resp
        except Exception as exc:  # noqa: BLE001 — transient → degrade to None
            self._record(ok=False, exc=exc)
            return None

    def _fetch_text(self, url: str, *, params: dict[str, Any] | None = None) -> str | None:
        resp = self._fetch(url, params=params)
        return resp.text if resp is not None else None

    def _fetch_json(self, url: str, *, params: dict[str, Any] | None = None) -> Any | None:
        resp = self._fetch(url, params=params)
        if resp is None:
            return None
        try:
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            self._record(ok=False, exc=exc)
            return None


__all__ = ["CadastreAdapter", "CadastreParcel"]
