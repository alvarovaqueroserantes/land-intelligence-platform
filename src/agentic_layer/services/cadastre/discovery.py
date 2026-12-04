"""Self-sustaining cadastre auto-discovery — find a country's authoritative
land-registry endpoint automatically, with zero hardcoded per-country knowledge.

The strategy is standards-based, so it generalises to every country without code
branches:

1. **Search** (best-effort, Brave) for candidate open-data cadastre service URLs.
2. **Probe** each candidate against open geospatial *standards* and let the
   service's own capabilities document tell us what it is:
     • OGC **WFS** ``GetCapabilities`` → a ``FeatureType`` whose name looks like
       cadastral parcels  ⇒ ``inspire_wfs`` + that layer.
     • **OGC API - Features** ``/collections`` → a collection whose id/title looks
       like parcels                              ⇒ ``ogc_api_features`` + that layer.
   Detection is by *meaning* (localname / id contains parcel/cadastr…), never by a
   country-specific string, so it works the same everywhere.
3. **Draft** the verified config to ``config/cadastre_registry_drafts/<ISO2>.yaml``
   for operator review — never written live automatically (mirrors the country-pack
   bootstrap's draft-approval safety model).

Everything is fail-soft: no network, no key, or an unrecognisable service simply
yields ``None`` and leaves the universal OSM baseline in charge.
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import httpx
import yaml

from src.config.logger import get_logger
from src.runtime.net import tls_verify

logger = get_logger("Cadastre.Discovery")

#: Substrings (lower-cased, language-neutral geospatial vocabulary) that mark a
#: layer/collection as cadastral parcels. Matched by *containment* so localised
#: names still hit (e.g. "CP.CadastralParcel", "parcelle", "cadastral_parcels").
_PARCEL_TOKENS = ("cadastralparcel", "cadastral", "cadastre", "parcel", "parcelle", "parzel")


def _looks_like_parcels(name: str | None) -> bool:
    low = (name or "").lower().replace("_", "").replace(" ", "").replace(".", "")
    return any(tok.replace("_", "") in low for tok in _PARCEL_TOKENS)


def _localname(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


# ── standards probes (pure — unit-testable without network) ──────────────────
def probe_wfs_capabilities(xml_text: str) -> dict[str, Any] | None:
    """Parse a WFS ``GetCapabilities`` document; return an ``inspire_wfs`` config
    fragment for the first cadastral-parcel ``FeatureType``, or ``None``."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    for ft in (el for el in root.iter() if _localname(el.tag) == "FeatureType"):
        name = title = None
        for child in ft:
            ln = _localname(child.tag)
            if ln == "Name":
                name = (child.text or "").strip()
            elif ln == "Title":
                title = (child.text or "").strip()
        if _looks_like_parcels(name) or _looks_like_parcels(title):
            return {
                "protocol": "inspire_wfs",
                "layer": name or title,
                "capabilities": {"geometry": True, "area": True},
            }
    return None


def probe_ogc_collections(payload: Any) -> dict[str, Any] | None:
    """Parse an OGC API - Features ``/collections`` document; return an
    ``ogc_api_features`` config fragment for the first parcel collection."""
    if not isinstance(payload, dict):
        return None
    for coll in payload.get("collections") or []:
        if not isinstance(coll, dict):
            continue
        cid = coll.get("id") or coll.get("name")
        if _looks_like_parcels(cid) or _looks_like_parcels(coll.get("title")):
            return {
                "protocol": "ogc_api_features",
                "layer": cid,
                "capabilities": {"geometry": True},
            }
    return None


class CadastreDiscoveryAgent:
    """Discovers + drafts an authoritative cadastre config for any country."""

    def __init__(self, *, timeout_seconds: float = 20.0) -> None:
        self.timeout_seconds = float(timeout_seconds)

    # ── HTTP (fail-soft) ─────────────────────────────────────────────────────
    def _get_text(self, url: str, params: dict[str, Any] | None = None) -> str | None:
        try:
            with httpx.Client(timeout=self.timeout_seconds, verify=tls_verify()) as client:
                resp = client.get(url, params=params or None)
            resp.raise_for_status()
            return resp.text
        except Exception as exc:  # noqa: BLE001 — discovery must never raise
            logger.debug("probe GET failed for %s: %s", url, exc)
            return None

    def _get_json(self, url: str, params: dict[str, Any] | None = None) -> Any | None:
        try:
            with httpx.Client(timeout=self.timeout_seconds, verify=tls_verify()) as client:
                resp = client.get(url, params=params or None)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            logger.debug("probe GET(json) failed for %s: %s", url, exc)
            return None

    # ── verify one candidate endpoint against the standards ──────────────────
    def probe_endpoint(self, url: str) -> dict[str, Any] | None:
        """Confirm a URL is a live cadastre service and detect its protocol/layer.

        Returns a config fragment (``{protocol, endpoint, layer, capabilities}``)
        or ``None``. A URL only becomes a draft if its *own* capabilities document
        proves it serves cadastral parcels — no guessing."""
        base = (url or "").strip()
        if not base:
            return None
        base = base.split("?", 1)[0].rstrip("/")

        # 1) OGC WFS GetCapabilities
        caps = self._get_text(
            base, {"service": "WFS", "request": "GetCapabilities", "version": "2.0.0"}
        )
        if caps and (frag := probe_wfs_capabilities(caps)):
            frag["endpoint"] = base
            frag["discovered_via"] = "wfs_get_capabilities"
            return frag

        # 2) OGC API - Features /collections
        for suffix in ("/collections", "collections"):
            coll_url = base if base.endswith("collections") else f"{base}/{suffix.lstrip('/')}"
            payload = self._get_json(coll_url, {"f": "json"})
            if payload and (frag := probe_ogc_collections(payload)):
                frag["endpoint"] = base
                frag["discovered_via"] = "ogc_api_collections"
                return frag
            if base.endswith("collections"):
                break
        return None

    # ── candidate search (best-effort, Brave) ────────────────────────────────
    def search_candidates(self, country_name: str, country_iso2: str) -> list[str]:
        api_key = os.getenv("BRAVE_SEARCH_API_KEY", "").strip()
        if not api_key:
            logger.info("No BRAVE_SEARCH_API_KEY — cadastre endpoint search skipped for %s.", country_iso2)
            return []
        queries = [
            f"{country_name} cadastral parcels INSPIRE WFS GetCapabilities open data",
            f"{country_name} cadastre OGC API Features collections open data",
        ]
        urls: list[str] = []
        seen: set[str] = set()
        for q in queries:
            try:
                with httpx.Client(timeout=15, verify=tls_verify()) as client:
                    resp = client.get(
                        "https://api.search.brave.com/res/v1/web/search",
                        params={"q": q, "count": 8, "country": country_iso2},
                        headers={"Accept": "application/json", "X-Subscription-Token": api_key},
                    )
                resp.raise_for_status()
                for r in resp.json().get("web", {}).get("results", []):
                    u = r.get("url", "")
                    if u and u not in seen:
                        seen.add(u)
                        urls.append(u)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Brave cadastre search failed (%s): %s", country_iso2, exc)
                continue
        return urls

    # ── orchestration ────────────────────────────────────────────────────────
    def discover(
        self,
        country_iso2: str,
        country_name: str,
        *,
        candidate_urls: list[str] | None = None,
    ) -> dict[str, Any] | None:
        """Search + probe → a verified authoritative cadastre config, or ``None``.

        ``candidate_urls`` may be supplied directly (e.g. from a country pack's
        ``government_portals``) to probe without a web search."""
        candidates = list(candidate_urls or [])
        candidates += self.search_candidates(country_name, country_iso2)
        for url in candidates:
            frag = self.probe_endpoint(url)
            if frag is not None:
                frag.update(
                    {
                        "authority": f"{country_name} cadastre (auto-discovered)",
                        "srs": "EPSG:4326",
                        "_discovery": {
                            "country_iso2": country_iso2.upper(),
                            "source_url": url,
                            "status": "unverified_draft",
                        },
                    }
                )
                logger.info(
                    "Cadastre discovery: %s → %s via %s (%s)",
                    country_iso2,
                    frag["protocol"],
                    frag["endpoint"],
                    frag.get("discovered_via"),
                )
                return frag
        logger.info("Cadastre discovery: no authoritative endpoint verified for %s.", country_iso2)
        return None

    # ── draft (operator review — never live) ─────────────────────────────────
    @staticmethod
    def draft_dir() -> Path:
        override = os.getenv("REOS_CADASTRE_DRAFT_DIR", "").strip()
        if override:
            return Path(override)
        return Path("config/cadastre_registry_drafts")

    def write_draft(self, country_iso2: str, config: dict[str, Any]) -> Path:
        """Persist a discovered config as a DRAFT for operator review. Promotion to
        the live ``config/cadastre_registry.yaml`` is a deliberate manual step."""
        iso2 = country_iso2.strip().upper()
        out_dir = self.draft_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{iso2}.yaml"
        header = (
            f"# DRAFT auto-discovered cadastre config for {iso2}.\n"
            "# Review the endpoint/layer, then move this block under the ISO-2 key in\n"
            "# config/cadastre_registry.yaml to activate it. Until then the universal\n"
            "# OpenStreetMap baseline serves this country.\n"
        )
        path.write_text(header + yaml.safe_dump({iso2: config}, sort_keys=False), encoding="utf-8")
        logger.info("Cadastre discovery: wrote draft %s", path)
        return path

    def discover_and_draft(self, country_iso2: str, country_name: str, **kw: Any) -> Path | None:
        config = self.discover(country_iso2, country_name, **kw)
        return self.write_draft(country_iso2, config) if config else None


__all__ = [
    "CadastreDiscoveryAgent",
    "probe_ogc_collections",
    "probe_wfs_capabilities",
]
