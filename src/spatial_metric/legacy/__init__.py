"""Legacy modules retained for one release cycle during the
PoiRegistry -> SpatialIntelligenceWorkflow migration (D4).

The inline LandIntel fallback used to live in
``poi_registry.PoiRegistryBuilder._run_land_intel_discovery``. It has been
moved to :mod:`src.spatial_metric.legacy.landintel_inline_fallback` and is
only reachable when ``REOS_REQUIRE_APPROVED_REGISTRY`` is unset (or set to
``0``). Setting the flag to ``1`` makes the new strict mode the law of the
land and removes the legacy path from the call chain entirely.

This package will be deleted in the v2.x cycle.
"""

from __future__ import annotations
