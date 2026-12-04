"""Country-agnostic cadastre / land-registry adapter framework.

Resolves an approximate coordinate to the authoritative government land parcel
(boundary, officially-registered area, statutory land-use/zoning, cadastral
reference) so discovery results are *verifiable* and *accurately located* — the
enrich-and-verify layer over lower-quality listing data.

Design goal (operator constraint): **general & scalable, not hardcoded**. Coverage
is layered so every country works the same way:

1. **Universal OSM baseline** (``overpass.py``) — zero-config; resolves the land
   polygon at any coordinate in any country from OpenStreetMap. Always available.
2. **Authoritative national upgrade** (INSPIRE-WFS / OGC-API / national-REST) —
   config-driven; endpoint / layer / field-map / capabilities come from the pack
   (``pack.raw["cadastre"]``) or the central ``config/cadastre_registry.yaml``.
3. **Self-sustaining discovery** (``discovery.py``) — standards-based probing that
   auto-finds a country's authoritative endpoint and drafts it for operator review,
   so authoritative coverage grows without hand-curation.

Adding a country is data (a pack entry / an approved draft), never code. Every
network call reuses the shared circuit-breaker + provider-health + TLS plumbing so
a dead or misconfigured endpoint fast-fails and never blocks or over-spends a run.
"""
from __future__ import annotations

from src.agentic_layer.services.cadastre.base import CadastreAdapter, CadastreParcel
from src.agentic_layer.services.cadastre.discovery import CadastreDiscoveryAgent
from src.agentic_layer.services.cadastre.overpass import (
    OverpassCadastreAdapter,
    build_universal_osm_adapter,
)
from src.agentic_layer.services.cadastre.registry import (
    CADASTRE_PROTOCOLS,
    adapter_for_country,
)

__all__ = [
    "CADASTRE_PROTOCOLS",
    "CadastreAdapter",
    "CadastreDiscoveryAgent",
    "CadastreParcel",
    "OverpassCadastreAdapter",
    "adapter_for_country",
    "build_universal_osm_adapter",
]
