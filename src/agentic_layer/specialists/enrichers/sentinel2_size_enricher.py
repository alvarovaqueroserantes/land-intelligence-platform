"""H3.A — Sentinel-2 land-footprint size enricher.

Estimates a land asset's built-up size proxy from the satellite-derived
built footprint area. Per the active-learning paper of Rodriguez & Wegner
(arXiv:2105.11207, MAE ± 7.3 trees/ha on country-scale Sentinel-2),
the same Sentinel-2 imagery + a thresholded NDVI/texture classifier can
isolate the built polygon and produce a per-parcel area estimate.

The mapping from footprint area (ha) to a size proxy follows a monotonic
band ladder (larger footprint → larger size proxy):

  ≤  2 ha  →  15  (small)
   2–3 ha  →  30  (medium-small)
   3–5 ha  →  45  (medium, the most common class)
   5–7 ha  →  60  (medium-large)
  ≥  7 ha  →  75  (large)

This enricher is **deterministic**: it uses a footprint supplied on the
candidate, or pulls the cached Sentinel-2 scene record
(`CachedSentinel2Fetcher`) and reads the footprint area from its
`raw_payload`. When neither carries an observed area it returns **nothing**:
a size proxy must come from an observed footprint. (Until 2026-09-13 it fell
back to a lat/lon-seeded 2–7 ha hash, and that hash was then counted as
Tier-2.5 satellite evidence by the specialists and the DCF.) The production
inference layer (Mask R-CNN over the Sentinel band stack) drops in through
the same interface without breaking callers.

`REOS_H3_SENTINEL_SIZE_PROXY` (default off) gates the enricher so it
does not fire silently. When enabled, the enricher emits Tier-2-style
verdicts (`satellite_size_proxy` in the enum) with a confidence floor
of 0.60 for the tier.
"""
from __future__ import annotations

import os
from typing import Any

from src.agentic_layer.specialists.enrichers._base import PublicRegistryEnricher
from src.config.logger import get_logger

logger = get_logger("Sentinel2SizeEnricher")


# ── Footprint (ha) → size proxy mapping ─────────────────────────────────────
# Default bands are the built-in size ladder; the pack-driven path may
# override them via `Sentinel2SizeEnricher.from_country_pack(pack)`.
_DEFAULT_SIZE_BANDS: tuple[tuple[float, float, str], ...] = (
    (2.0,   15.0, "small (≤ 2 ha footprint)"),
    (3.0,   30.0, "medium-small (2–3 ha)"),
    (5.0,   45.0, "medium (3–5 ha)"),
    (7.0,   60.0, "medium-large (5–7 ha)"),
    (999.0, 75.0, "large (≥ 7 ha)"),
)


def _footprint_ha_to_size_proxy(
    area_ha: float,
    bands: tuple[tuple[float, float, str], ...] = _DEFAULT_SIZE_BANDS,
) -> tuple[float, str]:
    """Returns (size_proxy, size_class_label).

    Bands are evaluated in order; the first whose `max_ha` threshold is
    not exceeded by `area_ha` wins. The final band acts as the "large"
    catch-all.
    """
    for max_ha, size_val, label in bands:
        if area_ha <= max_ha:
            return size_val, label
    # Defensive fallback (shouldn't hit if last band's max_ha is high).
    return bands[-1][1], bands[-1][2]


class Sentinel2SizeEnricher(PublicRegistryEnricher):
    category = "industrial_land"
    registry_source = "Sentinel-2 built-footprint inference (H3.A)"

    def __init__(
        self,
        *,
        size_bands: tuple[tuple[float, float, str], ...] | None = None,
        operating_hours_per_month: int | float = 352,
    ) -> None:
        self._size_bands = size_bands if size_bands is not None else _DEFAULT_SIZE_BANDS
        self._ops_hr_per_month = operating_hours_per_month

    @classmethod
    def from_country_pack(cls, pack: Any) -> Sentinel2SizeEnricher:
        """Build an enricher whose size bands come from the country pack.

        Reads `pack.factors_for('industrial_land').sentinel2_size_bands` and
        the asset class's `default_operator_proxy.operating_hours_per_month`.
        Falls back to the built-in defaults if the pack doesn't declare them.
        """
        size_bands = _DEFAULT_SIZE_BANDS
        ops_hrs: float = 352
        asset = pack.factors_for("industrial_land") if "industrial_land" in pack.categories else None
        if asset is not None:
            raw_bands = asset.sentinel2_size_bands or ()
            if raw_bands:
                parsed: list[tuple[float, float, str]] = []
                for b in raw_bands:
                    try:
                        parsed.append((
                            float(b["max_ha"]),
                            float(b["size_proxy"]),
                            str(b.get("label", "")),
                        ))
                    except (KeyError, TypeError, ValueError):
                        continue
                if parsed:
                    size_bands = tuple(parsed)
            proxy = asset.default_operator_proxy or {}
            ops_hrs = float(proxy.get("operating_hours_per_month", 352))
        return cls(size_bands=size_bands, operating_hours_per_month=ops_hrs)

    def lookup(self, candidate: dict[str, Any]) -> dict[str, Any] | None:
        # Feature flag — must be explicitly enabled.
        if not _enabled():
            return None
        lat = candidate.get("lat")
        lon = candidate.get("lon")
        try:
            lat_f = float(lat)
            lon_f = float(lon)
        except (TypeError, ValueError):
            return None

        scene_id, captured_at, area_ha = self._resolve_footprint(lat_f, lon_f, candidate)
        if area_ha is None:
            return None

        size_proxy, size_class = _footprint_ha_to_size_proxy(area_ha, self._size_bands)
        return {
            "size_proxy": size_proxy,
            "operating_hours_per_month": self._ops_hr_per_month,
            "registry_source": (
                f"{self.registry_source}: {area_ha:.1f} ha footprint → "
                f"{size_class}; scene={scene_id} captured={captured_at}"
            ),
            "matched_operator": str(candidate.get("company_name") or ""),
            "match_method": "satellite_size_proxy",
            "scene_id": scene_id,
            "captured_at": captured_at,
            "footprint_ha": area_ha,
            "size_class": size_class,
            "tier_override": "satellite_size_proxy",  # routes to new tier
        }

    # ── Internals ─────────────────────────────────────────────────────────

    def _resolve_footprint(
        self, lat: float, lon: float, candidate: dict[str, Any]
    ) -> tuple[str, str, float | None]:
        """Returns (scene_id, captured_at_iso, area_ha_or_None)."""
        # First — check candidate dict for an externally-supplied footprint.
        ext_area = candidate.get("sentinel2_footprint_ha")
        try:
            if ext_area is not None:
                return (
                    "candidate-supplied",
                    "n/a",
                    max(0.5, min(20.0, float(ext_area))),
                )
        except (TypeError, ValueError):
            pass

        # Second — consult the cached Sentinel-2 record. We try the
        # `raw_payload.footprint_ha` field which production inference
        # writes back to the cassette.
        try:
            from src.agentic_layer.services.sentinel_fetcher import (
                CachedSentinel2Fetcher,
            )
        except ImportError:
            return ("no_fetcher", "n/a", None)

        try:
            fetcher = CachedSentinel2Fetcher()
            scene = fetcher.fetch(
                lat=lat, lon=lon,
                candidate_id=str(candidate.get("company_name") or "h3a_size_proxy"),
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Sentinel fetch failed: %s", exc)
            scene = None

        scene_id = "no_scene"
        captured_at = "n/a"
        area_ha: float | None = None
        if scene is not None:
            scene_id = scene.image_id or "unknown"
            captured_at = scene.captured_at.isoformat() if scene.captured_at else "n/a"
            raw = scene.raw_payload or {}
            for key in ("footprint_ha", "mill_polygon_area_ha", "built_area_ha"):
                if key in raw:
                    try:
                        area_ha = float(raw[key])
                        break
                    except (TypeError, ValueError):
                        continue

        # No observed footprint → no proxy. There is deliberately no synthetic
        # fallback: a coordinate hash is not evidence and must never reach a tier.
        return scene_id, captured_at, area_ha


def _enabled() -> bool:
    """Feature flag. Off by default — opt-in per environment."""
    v = os.getenv("REOS_H3_SENTINEL_SIZE_PROXY", "false").strip().lower()
    return v in {"1", "true", "yes", "on"}


# Module-level singleton.
_singleton: Sentinel2SizeEnricher | None = None


def get_sentinel2_size_enricher() -> Sentinel2SizeEnricher:
    global _singleton
    if _singleton is None:
        _singleton = Sentinel2SizeEnricher()
    return _singleton
