"""Phase 14 (G-21) — Satellite / VLM facility verification.

Top-N qualified candidates per anchored run carry a `verification` block
that captures whether a satellite image confirms the facility exists at
the candidate coordinates and (when the VLM detector returns one) the
detected footprint area.

This module is intentionally **offline-by-default**. Sentinel-2 access
and VLM credentials are operations decisions; the production fetchers
plug in behind the documented Protocols (`SatelliteImageFetcher`,
`VLMDetector`) without touching this module's interface. Until those
adapters land, every verification produces `verification.satellite_match
== "uncertain"` and `verification.verification_method == "offline_default"`
so operators see — at a glance — that the verification layer is a
no-op in this environment, not a silent acceptance.

Phase-0 Cognitive Circuit Breaker invariant preserved: every failure
path returns the candidate list unchanged (no `verification` block) and
emits a warning. The canonical registry is never poisoned by a verifier
exception.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-21,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §17,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-18_research-roadmap.md §4.1.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Documented label set
# ---------------------------------------------------------------------------

# G-21 acceptance: `verification.satellite_match` ∈
#   `{"likely_present", "uncertain", "absent"}`.
SATELLITE_MATCH_LIKELY_PRESENT: Literal["likely_present"] = "likely_present"
SATELLITE_MATCH_UNCERTAIN: Literal["uncertain"] = "uncertain"
SATELLITE_MATCH_ABSENT: Literal["absent"] = "absent"

ALL_SATELLITE_MATCH_LABELS: tuple[str, ...] = (
    SATELLITE_MATCH_LIKELY_PRESENT,
    SATELLITE_MATCH_UNCERTAIN,
    SATELLITE_MATCH_ABSENT,
)


# Documented `verification_method` discriminator. The block always carries
# this so operators can distinguish a real Sentinel-2 + VLM verification
# from the offline default that fires when the run lacks credentials.
VERIFICATION_METHOD_SATELLITE_VLM: Literal["satellite_vlm"] = "satellite_vlm"
VERIFICATION_METHOD_OFFLINE_DEFAULT: Literal["offline_default"] = "offline_default"
VERIFICATION_METHOD_DEGRADED: Literal["degraded"] = "degraded"


# ---------------------------------------------------------------------------
# Protocol contracts (Sentinel-2 / VLM adapters plug in behind these)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SatelliteImage:
    """Outcome of a satellite-image fetch.

    `image_id` is required because the documented `verification.image_id`
    field is part of the registry contract. `captured_at` is the imaging
    timestamp; falling back to the fetch time is permitted but discouraged
    (the field documents the *image*, not the run).
    """

    image_id: str
    captured_at: datetime
    thumbnail_url: str | None = None  # populated when fetcher exposes a public URL
    raw_payload: dict[str, Any] | None = None  # opaque adapter-specific data


@dataclass(frozen=True)
class VLMDetection:
    """Outcome of running a VLM/SAM detector against a satellite image."""

    satellite_match: str  # one of ALL_SATELLITE_MATCH_LABELS
    detected_footprint_m2: float | None
    confidence: float | None = None
    notes: str | None = None


@runtime_checkable
class SatelliteImageFetcher(Protocol):
    """Adapter contract for fetching one image per (lat, lon) point.

    Production implementations: SentinelHub, Planet, Maxar.
    Default implementation: `_OfflineSatelliteImageFetcher` returns
    `None` for every fetch, so the verification layer degrades safely
    until credentials are wired.
    """

    name: str

    def fetch(
        self, *, lat: float, lon: float, candidate_id: str
    ) -> SatelliteImage | None: ...


@runtime_checkable
class VLMDetector(Protocol):
    """Adapter contract for inferring facility presence from one image."""

    name: str

    def detect(self, *, image: SatelliteImage, candidate: dict[str, Any]) -> VLMDetection: ...


# ---------------------------------------------------------------------------
# Offline default adapters
# ---------------------------------------------------------------------------


class _OfflineSatelliteImageFetcher:
    """Returns `None` for every fetch.

    The verifier interprets `None` as "no image available" and emits a
    `verification.satellite_match == "uncertain"` block with
    `verification_method == "offline_default"`.
    """

    name = "offline_default"
    # Phase 17.5 — class-level flag so the diagnostic warning fires once
    # per process, not once per candidate (would spam 75+ identical lines).
    _warning_emitted: bool = False

    def fetch(
        self, *, lat: float, lon: float, candidate_id: str
    ) -> SatelliteImage | None:
        # Phase 17.5 — surface the failure mode so operators know WHY all
        # candidates ended `offline_default` (run 20260511T133008Z had
        # 20/20 with no diagnostic). One-shot WARNING per process.
        if not _OfflineSatelliteImageFetcher._warning_emitted:
            logger.warning(
                "facility_verifier using offline default — no SatelliteImageFetcher "
                "is wired. Optical verification will return 'uncertain' for every "
                "candidate. Set REOS_FACILITY_VERIFIER_FETCHER=sentinel2_stac to "
                "enable free Sentinel-2 fetches (no API key required), or "
                "REOS_FACILITY_VERIFIER_FETCHER=<planet|maxar> with credentials "
                "for premium imagery."
            )
            _OfflineSatelliteImageFetcher._warning_emitted = True
        return None


# ---------------------------------------------------------------------------
# Phase 17.9-B — Sentinel-2 STAC fetcher (free, no API key)
# ---------------------------------------------------------------------------


class _Sentinel2STACFetcher:
    """Optical satellite fetcher backed by AWS Earth Search STAC (Sentinel-2 L2A).

    Same pattern as `sar_verifier._PySTACFetcher` — anonymous public
    access, no API key required. The Element84 Earth Search endpoint
    indexes free Sentinel-2 imagery at 10-60 m resolution, refreshed
    every ~5 days globally. For each candidate we:

      1. Open a temporal window around `now` (default 60 days back)
      2. Search for L2A scenes whose footprint contains the lat/lon
      3. Pick the lowest cloud-cover scene
      4. Return the `visual` (true-color RGB) asset URL as the
         `thumbnail_url` so the VLM detector can run on a sensible image

    Falls back gracefully when `pystac_client` isn't importable. Logs
    failures at WARNING so production runs that haven't installed the
    package see the install hint in their logs.
    """

    name = "sentinel2_stac"

    DEFAULT_STAC_ENDPOINT = "https://earth-search.aws.element84.com/v1"
    DEFAULT_COLLECTION = "sentinel-2-l2a"
    DEFAULT_TEMPORAL_WINDOW_DAYS = 60
    DEFAULT_BBOX_HALF_EDGE_DEG = 0.005  # ~500 m at the equator — facility scale
    DEFAULT_MAX_CLOUD_COVER = 30.0  # %  — Sentinel-2 cloud quality metric

    def __init__(
        self,
        *,
        endpoint: str | None = None,
        collection: str | None = None,
        temporal_window_days: int | None = None,
        bbox_half_edge_deg: float | None = None,
        max_cloud_cover: float | None = None,
    ) -> None:
        import os

        def _env_str(key: str, default: str) -> str:
            v = os.getenv(key)
            return v if (v is not None and v != "") else default

        def _env_int(key: str, default: int) -> int:
            v = os.getenv(key)
            try:
                return int(v) if (v is not None and v != "") else default
            except (TypeError, ValueError):
                return default

        def _env_float(key: str, default: float) -> float:
            v = os.getenv(key)
            try:
                return float(v) if (v is not None and v != "") else default
            except (TypeError, ValueError):
                return default

        self._endpoint = endpoint or _env_str("REOS_SENTINEL2_STAC_ENDPOINT", self.DEFAULT_STAC_ENDPOINT)
        self._collection = collection or _env_str("REOS_SENTINEL2_STAC_COLLECTION", self.DEFAULT_COLLECTION)
        self._temporal_window_days = int(
            temporal_window_days
            if temporal_window_days is not None
            else _env_int("REOS_SENTINEL2_TEMPORAL_WINDOW_DAYS", self.DEFAULT_TEMPORAL_WINDOW_DAYS)
        )
        self._bbox_half_edge_deg = float(
            bbox_half_edge_deg
            if bbox_half_edge_deg is not None
            else _env_float("REOS_SENTINEL2_BBOX_HALF_EDGE_DEG", self.DEFAULT_BBOX_HALF_EDGE_DEG)
        )
        self._max_cloud_cover = float(
            max_cloud_cover
            if max_cloud_cover is not None
            else _env_float("REOS_SENTINEL2_MAX_CLOUD_COVER", self.DEFAULT_MAX_CLOUD_COVER)
        )
        self._client: Any | None = None
        self._init_error: str | None = None

    def _ensure_client(self) -> Any | None:
        if self._client is not None or self._init_error is not None:
            return self._client
        try:
            from pystac_client import Client  # type: ignore[import-not-found]

            self._client = Client.open(self._endpoint)
        except Exception as exc:  # noqa: BLE001
            self._init_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "Sentinel-2 fetcher disabled: pystac_client init failed (%s). "
                "Endpoint=%s collection=%s. Run `pip install pystac-client` to "
                "enable, or set REOS_FACILITY_VERIFIER_FETCHER=offline_default to silence.",
                self._init_error, self._endpoint, self._collection,
            )
        return self._client

    def fetch(
        self, *, lat: float, lon: float, candidate_id: str
    ) -> SatelliteImage | None:
        from datetime import timedelta

        client = self._ensure_client()
        if client is None:
            return None
        now = datetime.now(timezone.utc)
        window_start = now - timedelta(days=self._temporal_window_days)
        bbox = (
            float(lon) - self._bbox_half_edge_deg,
            float(lat) - self._bbox_half_edge_deg,
            float(lon) + self._bbox_half_edge_deg,
            float(lat) + self._bbox_half_edge_deg,
        )
        try:
            search = client.search(
                collections=[self._collection],
                bbox=bbox,
                datetime=f"{window_start.isoformat()}/{now.isoformat()}",
                max_items=20,
                query={"eo:cloud_cover": {"lt": self._max_cloud_cover}},
            )
            items = list(search.items())
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Sentinel-2 STAC search failed for %s (endpoint=%s, collection=%s): %s",
                candidate_id, self._endpoint, self._collection, exc,
            )
            return None
        if not items:
            logger.warning(
                "Sentinel-2 STAC returned 0 scenes for %s (collection=%s, "
                "window=%dd, cloud<%.0f%%, bbox=±%.3f° around %.4f,%.4f). "
                "Widen REOS_SENTINEL2_TEMPORAL_WINDOW_DAYS or REOS_SENTINEL2_MAX_CLOUD_COVER.",
                candidate_id, self._collection, self._temporal_window_days,
                self._max_cloud_cover, self._bbox_half_edge_deg, lat, lon,
            )
            return None
        # Pick the scene with the LOWEST cloud cover from the candidates.
        def _cloud_pct(it: Any) -> float:
            props = getattr(it, "properties", {}) or {}
            cc = props.get("eo:cloud_cover")
            try:
                return float(cc) if cc is not None else 100.0
            except (TypeError, ValueError):
                return 100.0

        best = min(items, key=_cloud_pct)
        image_id = str(getattr(best, "id", "") or "")
        properties = getattr(best, "properties", {}) or {}
        captured_raw = properties.get("datetime") or properties.get("start_datetime")
        try:
            captured_at = (
                datetime.fromisoformat(str(captured_raw).replace("Z", "+00:00"))
                if captured_raw
                else now
            )
        except ValueError:
            captured_at = now
        # Prefer the `visual` (true-color RGB JPEG) asset for VLM input.
        # Falls through to `thumbnail` / `overview` for older catalog versions.
        assets = getattr(best, "assets", {}) or {}
        thumbnail_url: str | None = None
        for asset_key in ("visual", "rendered_preview", "thumbnail", "overview", "tci"):
            asset = assets.get(asset_key)
            if asset is None:
                continue
            href = getattr(asset, "href", None) or (
                asset.get("href") if isinstance(asset, dict) else None
            )
            if href:
                thumbnail_url = str(href)
                break
        return SatelliteImage(
            image_id=image_id,
            captured_at=captured_at,
            thumbnail_url=thumbnail_url,
            raw_payload={
                "properties": properties,
                "collection": self._collection,
                "cloud_cover": _cloud_pct(best),
            },
        )


def build_default_satellite_fetcher() -> SatelliteImageFetcher:
    """Pick the satellite fetcher based on env config (Phase 17.9-B + Step 9).

    Resolution rules:
      • `REOS_FACILITY_VERIFIER_FETCHER=sentinel2_cached` → Step-9 cached
        wrapper around the STAC fetcher (cassette-aware; this is the
        recommended path)
      • `REOS_FACILITY_VERIFIER_FETCHER=sentinel2_stac` → Sentinel-2 STAC
        (raw, no caching)
      • `REOS_FACILITY_VERIFIER_FETCHER=offline_default` → no-op
      • `REOS_SENTINEL_CASSETTE_DIR` set → forces cached wrapper regardless
        of the explicit choice (CI deterministic mode wins)
      • Unset + `pystac_client` importable → Sentinel-2 STAC wrapped in
        the cache layer (auto-enable when the dep is present)
      • Unset + `pystac_client` missing → offline_default

    ``pip install pystac-client`` is the ONLY action needed to unlock
    real optical verification; the cache wrapper sits on top automatically.
    """
    import os
    choice = (os.getenv("REOS_FACILITY_VERIFIER_FETCHER") or "").strip().lower()
    cassette_active = bool((os.getenv("REOS_SENTINEL_CASSETTE_DIR") or "").strip())

    # Cassette mode forces the cached wrapper (the cassette logic lives there).
    if cassette_active:
        from src.agentic_layer.services.sentinel_fetcher import CachedSentinel2Fetcher
        return CachedSentinel2Fetcher(upstream=_OfflineSatelliteImageFetcher())

    if choice == "sentinel2_cached":
        from src.agentic_layer.services.sentinel_fetcher import CachedSentinel2Fetcher
        return CachedSentinel2Fetcher()
    if choice == "sentinel2_stac":
        return _Sentinel2STACFetcher()
    if choice == "offline_default":
        return _OfflineSatelliteImageFetcher()
    if choice:
        logger.warning(
            "Unknown REOS_FACILITY_VERIFIER_FETCHER=%r — falling back to offline_default.",
            choice,
        )
        return _OfflineSatelliteImageFetcher()
    # No explicit choice — auto-detect pystac_client and wrap in cache.
    try:
        import pystac_client  # noqa: F401
        from src.agentic_layer.services.sentinel_fetcher import CachedSentinel2Fetcher
        logger.info(
            "facility_verifier auto-enabled cached Sentinel-2 STAC fetcher "
            "(pystac_client present)."
        )
        return CachedSentinel2Fetcher()
    except ImportError:
        return _OfflineSatelliteImageFetcher()


class _OfflineVLMDetector:
    """Returns `uncertain` for every detection.

    Only ever invoked when a fetcher returns a real image but no real
    detector is wired (e.g. test fixtures). In that case the run still
    gets a useful `verification` block, just one that doesn't claim to
    have run a real model.
    """

    name = "offline_default"

    def detect(self, *, image: SatelliteImage, candidate: dict[str, Any]) -> VLMDetection:
        return VLMDetection(
            satellite_match=SATELLITE_MATCH_UNCERTAIN,
            detected_footprint_m2=None,
            confidence=None,
            notes="offline_default detector — no VLM credentials wired",
        )


# ---------------------------------------------------------------------------
# Top-N selection
# ---------------------------------------------------------------------------


# Phase 3 (G-05) wired `priority_score` per candidate. Phase 14 selects
# the top N by descending priority — same dial the Decision Room sorts
# on, so the candidates the operator sees first are the ones with
# verification blocks.
DEFAULT_TOP_N: int = 20


def _candidate_priority(candidate: dict[str, Any]) -> float:
    """Return the candidate's `priority_score` for top-N selection.

    Defensive on the path: anything that isn't a number falls back to 0.0
    so missing scores sink to the bottom of the ranking instead of
    crashing the verifier.
    """
    if not isinstance(candidate, dict):
        return 0.0
    raw = candidate.get("priority_score")
    if raw is None:
        return 0.0
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.0


def select_top_n_indices(
    candidates: list[dict[str, Any]], *, top_n: int
) -> list[int]:
    """Stable: ties broken by original list order, so the same input
    always selects the same top-N set. The returned indices are sorted
    ascending so the verifier can iterate the original list and emit
    blocks deterministically."""
    if top_n <= 0:
        return []
    indexed = [(idx, _candidate_priority(c)) for idx, c in enumerate(candidates)]
    indexed.sort(key=lambda pair: (-pair[1], pair[0]))
    chosen = sorted(idx for idx, _ in indexed[:top_n])
    return chosen


# ---------------------------------------------------------------------------
# VerificationBlock — the documented Pydantic-shaped contract
# ---------------------------------------------------------------------------


def _coerce_lat_lon(candidate: dict[str, Any]) -> tuple[float, float] | None:
    lat = candidate.get("lat")
    lon = candidate.get("lon")
    if lat is None or lon is None:
        return None
    try:
        return float(lat), float(lon)
    except (TypeError, ValueError):
        return None


def _build_offline_block() -> dict[str, Any]:
    """Block emitted when the satellite fetcher returns None (no image)
    or the run is offline-by-default. Documented `satellite_match` =
    `uncertain`."""
    return {
        "satellite_match": SATELLITE_MATCH_UNCERTAIN,
        "detected_footprint_m2": None,
        "image_id": "",
        "captured_at": None,
        "thumbnail_url": None,
        "verification_method": VERIFICATION_METHOD_OFFLINE_DEFAULT,
        "notes": "no satellite image available — offline default",
    }


def _build_degraded_block(*, exc: Exception) -> dict[str, Any]:
    """Block emitted when the verifier raised. `satellite_match` stays at
    `uncertain` — the verifier never *manufactures* a likely_present /
    absent label on failure (that would silently corrupt downstream
    decisions)."""
    return {
        "satellite_match": SATELLITE_MATCH_UNCERTAIN,
        "detected_footprint_m2": None,
        "image_id": "",
        "captured_at": None,
        "thumbnail_url": None,
        "verification_method": VERIFICATION_METHOD_DEGRADED,
        "notes": f"verification failed: {type(exc).__name__}: {exc}",
    }


def _build_block_from(
    *, image: SatelliteImage, detection: VLMDetection
) -> dict[str, Any]:
    """Block emitted when both the fetcher *and* the detector returned
    real outputs. The documented Pydantic shape is honored exactly."""
    captured_at_iso = (
        image.captured_at.astimezone(timezone.utc).isoformat()
        if isinstance(image.captured_at, datetime)
        else None
    )
    return {
        "satellite_match": str(detection.satellite_match),
        "detected_footprint_m2": (
            float(detection.detected_footprint_m2)
            if detection.detected_footprint_m2 is not None
            else None
        ),
        "image_id": str(image.image_id),
        "captured_at": captured_at_iso,
        "thumbnail_url": image.thumbnail_url,
        "verification_method": VERIFICATION_METHOD_SATELLITE_VLM,
        "notes": detection.notes,
    }


# ---------------------------------------------------------------------------
# FacilityVerifier
# ---------------------------------------------------------------------------


@dataclass
class VerifierTelemetry:
    """Per-run telemetry surfaced into `landintel_health` (Phase-6 surface).

    Operators reading the registry can answer at a glance: "did the
    verification layer run? How many candidates did it look at? How many
    actually produced a satellite-confirmed match?"
    """

    enabled: bool = True
    fetcher_name: str = ""
    detector_name: str = ""
    top_n: int = 0
    candidates_attempted: int = 0
    candidates_with_block: int = 0
    likely_present_count: int = 0
    uncertain_count: int = 0
    absent_count: int = 0
    degraded_count: int = 0
    offline_default_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "fetcher": self.fetcher_name,
            "detector": self.detector_name,
            "top_n": self.top_n,
            "candidates_attempted": self.candidates_attempted,
            "candidates_with_block": self.candidates_with_block,
            "likely_present_count": self.likely_present_count,
            "uncertain_count": self.uncertain_count,
            "absent_count": self.absent_count,
            "degraded_count": self.degraded_count,
            "offline_default_count": self.offline_default_count,
        }


class FacilityVerifier:
    """Phase 14 (G-21) — top-N candidate verification facade.

    Pluggable adapters: a `SatelliteImageFetcher` and a `VLMDetector`.
    Default to the offline-default pair so `FacilityVerifier()` works
    out of the box for tests and for environments without Sentinel-2
    credentials.

    The contract:

      • `verify_top_n(candidates, *, top_n=20)` returns a *new* list of
        candidates. The top-N (by descending `priority_score`) gain a
        `verification` block; the rest are passed through unchanged.
      • The returned list preserves input order so downstream consumers
        (registry builder, streaming writer, dedup) see the same
        sequence they would have seen pre-Phase-14.
      • `telemetry` exposes the per-run counters; the agent attaches
        them to the registry under `verification_telemetry`.
    """

    def __init__(
        self,
        *,
        fetcher: SatelliteImageFetcher | None = None,
        detector: VLMDetector | None = None,
        enabled: bool = True,
        default_top_n: int = DEFAULT_TOP_N,
    ) -> None:
        # Phase 17.9-B — auto-detect Sentinel-2 STAC if `pystac_client`
        # is installed and no explicit fetcher was injected. Falls back
        # to the documented offline default when nothing is wired.
        self._fetcher = fetcher or build_default_satellite_fetcher()
        # Step 9 (roadmap 4.1) — visual detector resolution:
        #   1. Explicit detector injection wins (test path).
        #   2. `REOS_VLM_CASSETTE_DIR` set → cassette detector (CI mode).
        #   3. `REOS_FACILITY_VERIFIER_VISUAL=1` → live Claude Vision.
        #   4. Otherwise → offline default (uncertain everywhere).
        if detector is None:
            try:
                from src.agentic_layer.services.vlm_detector import build_default_vlm_detector
                detector = build_default_vlm_detector()
            except Exception as exc:  # noqa: BLE001 — defensive
                logger.warning(
                    "build_default_vlm_detector failed (%s); using offline default.",
                    exc,
                )
                detector = None
        self._detector = detector or _OfflineVLMDetector()
        self._enabled = bool(enabled)
        self._default_top_n = max(0, int(default_top_n))
        self._telemetry = VerifierTelemetry(
            enabled=self._enabled,
            fetcher_name=str(getattr(self._fetcher, "name", "unknown")),
            detector_name=str(getattr(self._detector, "name", "unknown")),
        )

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def telemetry(self) -> VerifierTelemetry:
        return self._telemetry

    @property
    def fetcher(self) -> SatelliteImageFetcher:
        return self._fetcher

    @property
    def detector(self) -> VLMDetector:
        return self._detector

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def verify_top_n(
        self,
        candidates: list[dict[str, Any]],
        *,
        top_n: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return a new candidates list with `verification` blocks on the
        top-N entries by descending `priority_score`.

        Defensive on every path: a fetcher / detector raise yields a
        `degraded` block, never a propagated exception. The candidate
        list is preserved in input order; an empty input returns an
        empty list; `top_n=0` returns the input unchanged."""
        if not isinstance(candidates, list):
            return candidates
        effective_top_n = self._default_top_n if top_n is None else max(0, int(top_n))
        if not self._enabled or effective_top_n == 0 or not candidates:
            self._telemetry.top_n = effective_top_n
            return [dict(c) if isinstance(c, dict) else c for c in candidates]

        chosen_indices = set(select_top_n_indices(candidates, top_n=effective_top_n))
        self._telemetry.top_n = effective_top_n

        out: list[dict[str, Any]] = []
        for idx, candidate in enumerate(candidates):
            if not isinstance(candidate, dict):
                out.append(candidate)
                continue
            if idx not in chosen_indices:
                out.append(dict(candidate))
                continue
            out.append(self._verify_one(candidate))
        return out

    # ------------------------------------------------------------------
    # Single-candidate path
    # ------------------------------------------------------------------

    def _verify_one(self, candidate: dict[str, Any]) -> dict[str, Any]:
        self._telemetry.candidates_attempted += 1
        decorated = dict(candidate)
        try:
            block = self._verify_one_inner(candidate)
        except Exception as exc:  # noqa: BLE001 — defensive
            logger.warning(
                "FacilityVerifier failed for candidate=%s: %s",
                candidate.get("candidate_id", "<no-id>"),
                exc,
            )
            block = _build_degraded_block(exc=exc)
        decorated["verification"] = block
        self._telemetry.candidates_with_block += 1
        self._tally(block)
        return decorated

    def _verify_one_inner(self, candidate: dict[str, Any]) -> dict[str, Any]:
        coords = _coerce_lat_lon(candidate)
        if coords is None:
            return _build_offline_block() | {
                "notes": "candidate has no resolvable lat/lon",
            }
        lat, lon = coords
        candidate_id = str(candidate.get("candidate_id") or candidate.get("source_id") or "")
        image = self._fetcher.fetch(lat=lat, lon=lon, candidate_id=candidate_id)
        if image is None:
            return _build_offline_block()
        detection = self._detector.detect(image=image, candidate=candidate)
        if detection.satellite_match not in ALL_SATELLITE_MATCH_LABELS:
            # Defensive — coerce unknown labels to `uncertain` so the
            # registry contract is never violated.
            detection = VLMDetection(
                satellite_match=SATELLITE_MATCH_UNCERTAIN,
                detected_footprint_m2=detection.detected_footprint_m2,
                confidence=detection.confidence,
                notes=(
                    (detection.notes or "")
                    + f" | label coerced from {detection.satellite_match!r} to uncertain"
                ).strip(" |"),
            )
        return _build_block_from(image=image, detection=detection)

    def _tally(self, block: dict[str, Any]) -> None:
        method = str(block.get("verification_method", ""))
        match = str(block.get("satellite_match", ""))
        if method == VERIFICATION_METHOD_OFFLINE_DEFAULT:
            self._telemetry.offline_default_count += 1
        if method == VERIFICATION_METHOD_DEGRADED:
            self._telemetry.degraded_count += 1
        if match == SATELLITE_MATCH_LIKELY_PRESENT:
            self._telemetry.likely_present_count += 1
        elif match == SATELLITE_MATCH_ABSENT:
            self._telemetry.absent_count += 1
        else:
            self._telemetry.uncertain_count += 1


__all__ = (
    "ALL_SATELLITE_MATCH_LABELS",
    "DEFAULT_TOP_N",
    "FacilityVerifier",
    "SATELLITE_MATCH_ABSENT",
    "SATELLITE_MATCH_LIKELY_PRESENT",
    "SATELLITE_MATCH_UNCERTAIN",
    "SatelliteImage",
    "SatelliteImageFetcher",
    "VERIFICATION_METHOD_DEGRADED",
    "VERIFICATION_METHOD_OFFLINE_DEFAULT",
    "VERIFICATION_METHOD_SATELLITE_VLM",
    "VLMDetection",
    "VLMDetector",
    "VerifierTelemetry",
    "select_top_n_indices",
)
