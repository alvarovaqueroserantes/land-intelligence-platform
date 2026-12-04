"""Cadastre adapter registry — protocol → adapter, built from the country pack.

``adapter_for_country(pack)`` is the single entry point: it reads the pack's
``cadastre`` block (``{protocol, endpoint, layer, srs, field_map, capabilities,
authority, params}``) and returns the matching adapter, or ``None`` when the
country has no cadastre configured or an unknown protocol — so discovery is never
blocked (the 'general & graceful' contract). Adding a country = a pack entry;
adding a protocol = one adapter class registered here.
"""
from __future__ import annotations

import os
from typing import Any

from src.agentic_layer.services.cadastre.base import CadastreAdapter
from src.agentic_layer.services.cadastre.inspire_wfs import InspireWfsAdapter
from src.agentic_layer.services.cadastre.national_rest import NationalRestAdapter
from src.agentic_layer.services.cadastre.ogc_api_features import OgcApiFeaturesAdapter
from src.agentic_layer.services.cadastre.overpass import (
    OverpassCadastreAdapter,
    build_universal_osm_adapter,
)
from src.config.logger import get_logger

logger = get_logger("Cadastre.Registry")

CADASTRE_PROTOCOLS: dict[str, type[CadastreAdapter]] = {
    InspireWfsAdapter.protocol: InspireWfsAdapter,
    OgcApiFeaturesAdapter.protocol: OgcApiFeaturesAdapter,
    NationalRestAdapter.protocol: NationalRestAdapter,
    OverpassCadastreAdapter.protocol: OverpassCadastreAdapter,
}


def _universal_osm_enabled() -> bool:
    """The OSM baseline is on by default (the 'same for all countries' layer); set
    ``REOS_CADASTRE_UNIVERSAL_OSM=0`` to require an explicit authoritative config."""
    return os.getenv("REOS_CADASTRE_UNIVERSAL_OSM", "1").strip() not in {"0", "false", "False"}


def _pack_iso2(pack: Any) -> str | None:
    iso = getattr(pack, "country_iso2", None)
    if not iso and isinstance(pack, dict):
        iso = pack.get("country_iso2")
    return str(iso).strip().upper() if iso else None


def _cadastre_config(pack: Any) -> dict[str, Any] | None:
    """Resolve a country's cadastre config: an inline pack ``cadastre:`` block
    wins; otherwise the central ``config/cadastre_registry.yaml`` keyed by ISO-2."""
    raw = getattr(pack, "raw", None)
    cfg = raw.get("cadastre") if isinstance(raw, dict) else (
        pack.get("cadastre") if isinstance(pack, dict) else None
    )
    if isinstance(cfg, dict):
        return cfg
    from src.agentic_layer.services.cadastre.country_config import cadastre_config_for

    return cadastre_config_for(_pack_iso2(pack))


def adapter_from_config(cfg: dict[str, Any]) -> CadastreAdapter | None:
    protocol = str(cfg.get("protocol") or "").strip()
    cls = CADASTRE_PROTOCOLS.get(protocol)
    if cls is None:
        if protocol:
            logger.info(
                "Cadastre: unknown protocol %r — no adapter built (discovery unaffected).",
                protocol,
            )
        return None
    endpoint = str(cfg.get("endpoint") or "").strip()
    if not endpoint:
        return None
    try:
        return cls(
            endpoint=endpoint,
            field_map=cfg.get("field_map") or {},
            capabilities=cfg.get("capabilities") or {},
            srs=cfg.get("srs") or "EPSG:4326",
            layer=cfg.get("layer"),
            authority=cfg.get("authority"),
            timeout_seconds=float(cfg.get("timeout_seconds", 20.0)),
            params=cfg.get("params") or {},
        )
    except Exception as exc:  # noqa: BLE001 — a bad pack entry must not break discovery
        logger.warning("Cadastre: failed to build %s adapter: %s", protocol, exc)
        return None


def adapter_for_country(pack: Any) -> CadastreAdapter | None:
    """The cadastre adapter for a country: an authoritative national source when
    one is configured/discovered, otherwise the universal OSM baseline (unless
    disabled). Returns ``None`` only when both are unavailable — discovery is
    never blocked either way."""
    cfg = _cadastre_config(pack)
    adapter = adapter_from_config(cfg) if cfg else None
    if adapter is not None:
        return adapter
    if _universal_osm_enabled():
        # Zero-config baseline: the same normalized parcel for every country.
        return build_universal_osm_adapter()
    return None


__all__ = ["CADASTRE_PROTOCOLS", "adapter_for_country", "adapter_from_config"]
