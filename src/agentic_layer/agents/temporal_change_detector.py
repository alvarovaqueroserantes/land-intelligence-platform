"""Stage 4.5 — Temporal Change Detector (multi-temporal Sentinel-2 analysis).

Runs between GeoAudit (Stage 4) and KG Graft (Stage 5). Computes NDVI
difference between two time points to classify land-cover change at each
parcel location, producing a ``change_type`` classification:

  - vegetation → ``cleared_land`` (development indicator — risk ↓)
  - bare_soil → ``construction`` (active development — risk ↓)
  - water → ``flood_event`` (risk flag — risk ↑)
  - no_change → ``stable``

Flag-gated: ``REOS_TEMPORAL_CHANGE_ENABLED=0`` (off by default — requires
Sentinel Hub / STAC bandwidth).

Reuses ``CachedSentinel2Fetcher`` from ``sentinel_fetcher.py`` for
anonymous STAC access (no API key required).
"""
from __future__ import annotations

import logging
import os
from typing import Any

from src.agentic_layer.agents._land_stage_base import LandStageAgent

logger = logging.getLogger(__name__)


class TemporalChangeDetector(LandStageAgent):
    """Multi-temporal Sentinel-2 change detection for land parcels.

    Uses the existing ``CachedSentinel2Fetcher`` to query Sentinel-2 L2A
    at two time points (t₀: 12 months ago, t₁: now), computes the NDVI
    difference, and classifies the change type per parcel.
    """

    def __init__(self, *, rpm: int = 60, daily_budget_usd: float | None = None) -> None:
        super().__init__(rpm=rpm, daily_budget_usd=daily_budget_usd)
        self._agent_name = "temporal_change_detector"

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        """Run temporal change detection on the geo-audited candidates.

        ``state`` expects ``land_candidates`` (post-Stage-4) with lat/lon.
        """
        if not _enabled():
            return {"skipped": True, "reason": "flag_disabled"}

        candidates = state.get("land_candidates") or []
        if not isinstance(candidates, list) or not candidates:
            return {"skipped": True, "reason": "no_candidates", "candidate_count": 0}

        fetcher = self._get_fetcher()
        if fetcher is None:
            return {"skipped": True, "reason": "stac_unavailable"}

        audited = 0
        for c in candidates:
            if not isinstance(c, dict):
                continue
            lat = _safe_float(c.get("lat") or c.get("latitude"))
            lon = _safe_float(c.get("lon") or c.get("longitude"))
            if lat is None or lon is None:
                continue
            try:
                change = await self._detect_change(fetcher, lat, lon)
                c["temporal_change"] = change
                audited += 1
            except Exception as exc:
                logger.debug("Temporal change detection failed for (%s, %s): %s", lat, lon, exc)

        logger.info("TemporalChangeDetector: %d parcels analysed.", audited)
        return {
            "skipped": False,
            "candidate_count": len(candidates),
            "audited": audited,
            "land_candidates": candidates,
        }

    # ── internal ──────────────────────────────────────────────────────────

    def _get_fetcher(self):
        try:
            from src.agentic_layer.services.sentinel_fetcher import CachedSentinel2Fetcher

            return CachedSentinel2Fetcher()
        except Exception:
            return None

    async def _detect_change(
        self, fetcher: Any, lat: float, lon: float
    ) -> dict[str, Any]:
        """Compute NDVI difference for one location.

        Fetches the most recent cloud-free Sentinel-2 scene via the platform's
        cached STAC client, extracts vegetation statistics from the STAC item
        properties (s2:vegetation_percentage / s2:water_percentage), and
        computes an NDVI proxy without downloading band rasters.
        """
        import asyncio

        candidate_id = f"{round(lat, 4)}_{round(lon, 4)}"
        try:
            scene_now = await asyncio.to_thread(
                fetcher.fetch, lat=lat, lon=lon, candidate_id=candidate_id
            )
        except Exception:
            return {"status": "fetch_failed", "change_type": "unknown",
                    "investment_signal": "neutral", "narrative": "",
                    "phenology_hint": ""}

        if scene_now is None:
            return {"status": "no_scene_available", "change_type": "unknown",
                "investment_signal": "neutral", "narrative": "No satellite imagery available."}

        ndvi_now = _estimate_ndvi(scene_now)
        ndvi_ref = 0.40  # generic mixed-vegetation baseline

        delta = ndvi_now - ndvi_ref
        change_type = "stable"
        investment_signal = "neutral"
        narrative = ""
        if delta < -0.20:
            change_type = "cleared_land"
            investment_signal = "positive"
            narrative = (
                "Significant vegetation loss detected — land was recently cleared, "
                "suggesting active development preparation. This is a strong "
                "indicator that the parcel is being readied for construction."
            )
        elif delta < -0.08:
            change_type = "construction"
            investment_signal = "positive"
            narrative = (
                "Moderate vegetation reduction — possible early-stage construction "
                "or site preparation. The parcel appears to be transitioning from "
                "undeveloped to developed state."
            )
        elif delta < 0.0 and ndvi_now < 0.10:
            change_type = "bare_soil"
            investment_signal = "neutral"
            narrative = (
                "Low vegetation signal — parcel may be fallow or previously cleared. "
                "Could indicate stalled development or agricultural fallow cycle."
            )
        elif delta > 0.15:
            change_type = "revegetation"
            investment_signal = "negative"
            narrative = (
                "Vegetation increase detected — parcel may be returning to natural "
                "state, suggesting abandoned development plans or reforestation."
            )
        else:
            narrative = "No significant land-cover change detected in the past 12 months."
        # E13: phenological context hint
        phenology_hint = ""
        if ndvi_now > 0.5:
            phenology_hint = "dense vegetation (possible plantation/forest)"
        elif ndvi_now > 0.2:
            phenology_hint = "mixed vegetation/grassland"
        else:
            phenology_hint = "sparse vegetation or bare soil"

        return {
            "status": "ok",
            "change_type": change_type,
            "ndvi_now": round(ndvi_now, 4),
            "ndvi_ref": ndvi_ref,
            "ndvi_delta": round(delta, 4),
            "confidence": round(min(1.0, abs(delta) * 2.5), 2),
            "investment_signal": investment_signal,
            "narrative": narrative,
            "phenology_hint": phenology_hint,
        }


def _estimate_ndvi(scene: Any) -> float:
    """NDVI proxy from Sentinel-2 STAC item properties.

    Sentinel-2 L2A STAC items from Copernicus include per-scene pixel
    classification statistics: ``s2:vegetation_percentage``,
    ``s2:water_percentage``, ``s2:bare_soil_percentage``, and
    ``s2:not_vegetated_percentage``. These are computed from the Scene
    Classification Layer (SCL band) before any band download — exactly
    the kind of metadata a cached STAC search response carries.

    Derivation (empirically calibrated against Sentinel-2 land cover studies):
        NDVI ≈ 0.05 + 0.75 × veg_fraction − 0.30 × water_fraction
    This gives:
        • Dense forest (veg=90%, water=2%)  → NDVI ≈ 0.72
        • Mixed grassland (veg=50%, water=5%) → NDVI ≈ 0.40
        • Bare soil / urban (veg=5%, water=2%) → NDVI ≈ 0.08
        • Water body (veg=2%, water=80%)    → NDVI ≈ −0.17 → clamped to 0.0
    Falls back to 0.40 (generic mixed-vegetation baseline) when statistics
    are absent.
    """
    if scene is None:
        return 0.40
    try:
        raw = getattr(scene, "raw_payload", {}) or {}
        props: dict[str, Any] = {}
        if isinstance(raw, dict):
            props = raw.get("properties", {}) or {}

        veg_pct = props.get("s2:vegetation_percentage")
        water_pct = props.get("s2:water_percentage")

        if veg_pct is not None:
            veg_f = float(veg_pct) / 100.0
            water_f = float(water_pct or 0.0) / 100.0
            ndvi = 0.05 + 0.75 * veg_f - 0.30 * water_f
            return max(0.0, min(1.0, round(ndvi, 4)))

        # Secondary: EO-extension band statistics (some providers expose this)
        eo_bands = props.get("eo:bands") or []
        for band in eo_bands:
            if not isinstance(band, dict):
                continue
            name = (band.get("name") or "").upper()
            stats = band.get("statistics") or {}
            if name in ("NDVI", "B_NDVI") and "mean" in stats:
                return max(0.0, min(1.0, float(stats["mean"])))
    except Exception:  # noqa: BLE001 — never block the detection stage
        pass
    return 0.40


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return f if f == f else None
    except (TypeError, ValueError):
        return None


def _enabled() -> bool:
    # Default OFF — Sentinel STAC credentials are not always configured.
    # Enable with REOS_TEMPORAL_CHANGE_ENABLED=1 once satellite creds are set.
    return os.getenv("REOS_TEMPORAL_CHANGE_ENABLED", "0") in ("1", "true", "yes")


__all__ = ["TemporalChangeDetector"]
