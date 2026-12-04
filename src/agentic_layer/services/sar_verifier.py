"""SAR Sentinel-1 facility verifier.

Phase 14 (G-21) lands optical Sentinel-2 + VLM verification. Optical
imagery is blocked by clouds — in tropical regions (Region A, RegionI,
Mindanao, the Amazon basin) cloud cover routinely sits above 80%
through the wet season, leaving the optical verifier returning
`offline_default` for the very candidates that matter most. Synthetic
Aperture Radar (Sentinel-1 GRD) sees through clouds — backscatter from
metallic roofs and large built structures is a hard, cloud-immune
signal for whether a parcel is developed or vacant.

This module:

  1. Queries the AWS Earth Search STAC API
     (`https://earth-search.aws.element84.com/v1`) anonymously for the
     `sentinel-1-grd` collection, picks the most recent scene
     intersecting the candidate's (lat, lon) within the documented
     temporal window.
  2. Asks the Vision LLM (`build_vlm_model`) to inspect the image with
     a SAR-specific prompt — "look for high-backscatter (bright white)
     clusters indicating metallic roofs or large built structures."
  3. Returns a `sar_verification` block parallel to Phase-14's optical
     `verification`, with the documented labels
     `{likely_present, uncertain, absent}`.

Defensive-by-default: missing `pystac_client`, unreachable STAC
endpoint, no scenes in window, no VLM credentials — every failure
yields a documented `degraded` / `offline_default` block. Phase-0
Cognitive Circuit Breaker invariant preserved.

Reference: post-completion enhancement #2.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Documented constants
# ---------------------------------------------------------------------------

SAR_MATCH_LIKELY_PRESENT: Literal["likely_present"] = "likely_present"
SAR_MATCH_UNCERTAIN: Literal["uncertain"] = "uncertain"
SAR_MATCH_ABSENT: Literal["absent"] = "absent"

ALL_SAR_MATCH_LABELS: tuple[str, ...] = (
    SAR_MATCH_LIKELY_PRESENT,
    SAR_MATCH_UNCERTAIN,
    SAR_MATCH_ABSENT,
)


SAR_METHOD_STAC_VLM: Literal["stac_vlm"] = "stac_vlm"
SAR_METHOD_OFFLINE_DEFAULT: Literal["offline_default"] = "offline_default"
SAR_METHOD_DEGRADED: Literal["degraded"] = "degraded"

ALL_SAR_METHODS: tuple[str, ...] = (
    SAR_METHOD_STAC_VLM,
    SAR_METHOD_OFFLINE_DEFAULT,
    SAR_METHOD_DEGRADED,
)


DEFAULT_STAC_ENDPOINT: str = "https://earth-search.aws.element84.com/v1"
DEFAULT_STAC_COLLECTION: str = "sentinel-1-grd"
# 90-day lookback. Sentinel-1 revisit is ~6–12 days at equator, so 90
# days is generous enough that even partially failed orbits don't
# starve the verifier.
DEFAULT_TEMPORAL_WINDOW_DAYS: int = 90
# Bounding box half-edge (degrees) around the candidate coordinates
# used for the STAC intersects query. 0.005° ≈ 550 m at the equator —
# tight enough to pick scenes that actually cover the candidate.
DEFAULT_BBOX_HALF_EDGE_DEG: float = 0.01


# The exact SAR prompt — matches the post-completion spec verbatim so
# operators can grep for it.
SAR_VLM_PROMPT: str = (
    "This is a Sentinel-1 SAR image. Cloud cover is irrelevant. Look for "
    "high-backscatter (bright white) clusters indicating metallic "
    "roofs or large built structures at the center coordinates. "
    "Verify presence: likely_present, uncertain, or absent.\n\n"
    "Return STRICT JSON ONLY in this exact shape:\n"
    '{"sar_match": "<likely_present|uncertain|absent>", '
    '"confidence": <0.0-1.0>, '
    '"notes": "<≤ 240 chars describing the backscatter pattern>"}'
)


# ---------------------------------------------------------------------------
# Result + telemetry shapes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SARScene:
    """One Sentinel-1 GRD scene intersecting a candidate's coordinates."""

    image_id: str
    captured_at: datetime
    asset_url: str | None
    raw_payload: dict[str, Any] | None = None


@dataclass
class SARTelemetry:
    enabled: bool = True
    candidates_attempted: int = 0
    candidates_with_block: int = 0
    likely_present_count: int = 0
    uncertain_count: int = 0
    absent_count: int = 0
    degraded_count: int = 0
    offline_default_count: int = 0
    method_counts: dict[str, int] = field(
        default_factory=lambda: {m: 0 for m in ALL_SAR_METHODS}
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "candidates_attempted": self.candidates_attempted,
            "candidates_with_block": self.candidates_with_block,
            "likely_present_count": self.likely_present_count,
            "uncertain_count": self.uncertain_count,
            "absent_count": self.absent_count,
            "degraded_count": self.degraded_count,
            "offline_default_count": self.offline_default_count,
            "method_counts": dict(self.method_counts),
        }


# ---------------------------------------------------------------------------
# Adapter Protocols (production swap behind these)
# ---------------------------------------------------------------------------


@runtime_checkable
class STACFetcher(Protocol):
    """Anonymous STAC client for Sentinel-1 GRD scene lookup."""

    name: str

    def fetch_latest(
        self, *, lat: float, lon: float, candidate_id: str
    ) -> SARScene | None: ...


@runtime_checkable
class SARVisionLLM(Protocol):
    """LLM with image-input support — production is `build_vlm_model()`."""

    name: str

    def classify(
        self, *, scene: SARScene, candidate: dict[str, Any]
    ) -> dict[str, Any]: ...


# ---------------------------------------------------------------------------
# pystac-backed default fetcher (graceful when pystac is absent)
# ---------------------------------------------------------------------------


class _PySTACFetcher:
    """Default fetcher backed by `pystac_client`.

    Anonymous public access — STAC APIs for Sentinel-1 GRD on AWS
    Earth Search do not require API keys. Falls back gracefully when
    `pystac_client` isn't importable (e.g. minimal CI environment).
    """

    name = "pystac_earth_search"

    def __init__(
        self,
        *,
        endpoint: str = DEFAULT_STAC_ENDPOINT,
        collection: str = DEFAULT_STAC_COLLECTION,
        temporal_window_days: int = DEFAULT_TEMPORAL_WINDOW_DAYS,
        bbox_half_edge_deg: float = DEFAULT_BBOX_HALF_EDGE_DEG,
    ) -> None:
        self._endpoint = endpoint
        self._collection = collection
        self._temporal_window_days = int(temporal_window_days)
        self._bbox_half_edge_deg = float(bbox_half_edge_deg)
        self._client = None
        self._init_error: str | None = None

    def _ensure_client(self) -> Any | None:
        if self._client is not None or self._init_error is not None:
            return self._client
        try:
            from pystac_client import Client  # type: ignore[import-not-found]

            self._client = Client.open(self._endpoint)
        except Exception as exc:  # noqa: BLE001
            self._init_error = f"{type(exc).__name__}: {exc}"
            # Phase 17.5 — bump from INFO to WARNING so the failure mode is
            # visible at the production log level. Run 20260511T133008Z showed
            # every SAR attempt returning `offline_default` with no clue why.
            logger.warning(
                "SAR verifier disabled: pystac_client init failed (%s). "
                "Endpoint=%s collection=%s. Install pystac-client or set "
                "REOS_SAR_VERIFIER_ENABLED=false to silence.",
                self._init_error, self._endpoint, self._collection,
            )
        return self._client

    def fetch_latest(
        self, *, lat: float, lon: float, candidate_id: str
    ) -> SARScene | None:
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
                max_items=10,
                sortby=[{"field": "properties.datetime", "direction": "desc"}],
            )
            items = list(search.items())
        except Exception as exc:  # noqa: BLE001
            # Phase 17.5 — bump network/HTTP failures from INFO to WARNING so
            # we see them in the run log without grep -i'ing for offline.
            logger.warning(
                "SAR STAC search failed for %s (endpoint=%s, collection=%s): %s",
                candidate_id, self._endpoint, self._collection, exc,
            )
            return None
        if not items:
            # Phase 17.5 — empty result was previously silent. Surface it so
            # operators can see whether the right collection / window is
            # being queried for the anchor's geography.
            logger.warning(
                "SAR STAC returned 0 scenes for %s (collection=%s, "
                "window=%dd, bbox=±%.3f° around %.4f,%.4f). "
                "Widen REOS_SAR_TEMPORAL_WINDOW_DAYS or check collection.",
                candidate_id, self._collection, self._temporal_window_days,
                self._bbox_half_edge_deg, lat, lon,
            )
            return None
        latest = items[0]
        image_id = str(getattr(latest, "id", "") or "")
        properties = getattr(latest, "properties", {}) or {}
        captured_raw = properties.get("datetime") or properties.get("start_datetime")
        try:
            captured_at = (
                datetime.fromisoformat(str(captured_raw).replace("Z", "+00:00"))
                if captured_raw
                else now
            )
        except ValueError:
            captured_at = now
        asset_url: str | None = None
        assets = getattr(latest, "assets", {}) or {}
        # Prefer the GRD visualization / thumbnail / preview asset for the
        # VLM input. Different STAC catalogs name these slightly
        # differently — scan the documented names in order.
        for asset_key in ("thumbnail", "preview", "rendered_preview", "vv", "vh"):
            asset = assets.get(asset_key)
            if asset is not None:
                href = getattr(asset, "href", None) or (
                    asset.get("href") if isinstance(asset, dict) else None
                )
                if href:
                    asset_url = str(href)
                    break
        return SARScene(
            image_id=image_id,
            captured_at=captured_at,
            asset_url=asset_url,
            raw_payload={"properties": properties},
        )


class _OfflineSTACFetcher:
    """Returns None for every fetch. Used in tests + offline runs."""

    name = "offline_default"

    def fetch_latest(
        self, *, lat: float, lon: float, candidate_id: str
    ) -> SARScene | None:
        return None


# ---------------------------------------------------------------------------
# VLM adapters
# ---------------------------------------------------------------------------


class _BuiltInVLMDetector:
    """Production VLM detector — wraps `build_vlm_model()` from
    `claude_provider`. Returns a structured JSON parse of the model's
    response. Defensive: on any exception or non-JSON content,
    returns `{"sar_match": "uncertain", ...}` so the verifier's
    contract holds."""

    name = "build_vlm_model"

    def __init__(self) -> None:
        self._llm: Any | None = None
        self._init_error: str | None = None

    def _ensure_llm(self) -> Any | None:
        if self._llm is not None or self._init_error is not None:
            return self._llm
        try:
            from src.agentic_layer.claude_provider import build_vlm_model

            self._llm = build_vlm_model(temperature=0.0)
        except Exception as exc:  # noqa: BLE001
            self._init_error = f"{type(exc).__name__}: {exc}"
            logger.info("build_vlm_model unavailable (%s); SAR VLM offline.", self._init_error)
        return self._llm

    def classify(
        self, *, scene: SARScene, candidate: dict[str, Any]
    ) -> dict[str, Any]:
        llm = self._ensure_llm()
        if llm is None or not scene.asset_url:
            return {
                "sar_match": SAR_MATCH_UNCERTAIN,
                "confidence": 0.0,
                "notes": "VLM unavailable or no image URL",
            }
        try:
            # The VLM input format: cached system rubric + user message
            # with the image. SAR_VLM_PROMPT is constant across every
            # candidate, so wrapping it in a cached system message means
            # only the image bytes are re-billed on each call.
            from langchain_core.messages import HumanMessage
            from src.agentic_layer.claude_provider import cached_system_message

            messages = [
                cached_system_message(SAR_VLM_PROMPT),
                HumanMessage(content=[
                    {
                        "type": "image_url",
                        "image_url": {"url": scene.asset_url},
                    },
                ]),
            ]
            response = llm.invoke(messages)
            content = getattr(response, "content", str(response))
        except Exception as exc:  # noqa: BLE001
            logger.debug("VLM invoke failed: %s", exc)
            return {
                "sar_match": SAR_MATCH_UNCERTAIN,
                "confidence": 0.0,
                "notes": f"VLM error: {type(exc).__name__}: {exc}",
            }
        # Parse the documented JSON response shape (observable on failure, D-022).
        from src.runtime.llm_json import loud_extract_json

        payload = loud_extract_json(content, expect=dict, context="sar_verifier") or {}
        label = str(payload.get("sar_match", "")).strip().lower()
        if label not in ALL_SAR_MATCH_LABELS:
            label = SAR_MATCH_UNCERTAIN
        try:
            confidence = float(payload.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = max(0.0, min(1.0, confidence))
        notes = str(payload.get("notes", "") or "")[:240]
        return {"sar_match": label, "confidence": confidence, "notes": notes}


class _OfflineVLMDetector:
    name = "offline_default"

    def classify(
        self, *, scene: SARScene, candidate: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            "sar_match": SAR_MATCH_UNCERTAIN,
            "confidence": 0.0,
            "notes": "offline default — no VLM credentials wired",
        }


# ---------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------


def _build_offline_block() -> dict[str, Any]:
    return {
        "sar_match": SAR_MATCH_UNCERTAIN,
        "image_id": "",
        "captured_at": None,
        "verification_method": SAR_METHOD_OFFLINE_DEFAULT,
        "confidence": 0.0,
        "notes": "no SAR scene available — offline default",
    }


def _build_degraded_block(*, exc: Exception) -> dict[str, Any]:
    return {
        "sar_match": SAR_MATCH_UNCERTAIN,
        "image_id": "",
        "captured_at": None,
        "verification_method": SAR_METHOD_DEGRADED,
        "confidence": 0.0,
        "notes": f"SAR verification failed: {type(exc).__name__}: {exc}",
    }


def _build_classified_block(
    *, scene: SARScene, classification: dict[str, Any]
) -> dict[str, Any]:
    label = str(classification.get("sar_match", SAR_MATCH_UNCERTAIN)).lower()
    if label not in ALL_SAR_MATCH_LABELS:
        label = SAR_MATCH_UNCERTAIN
    captured_iso = (
        scene.captured_at.astimezone(timezone.utc).isoformat()
        if isinstance(scene.captured_at, datetime)
        else None
    )
    return {
        "sar_match": label,
        "image_id": scene.image_id,
        "captured_at": captured_iso,
        "verification_method": SAR_METHOD_STAC_VLM,
        "confidence": float(classification.get("confidence", 0.5) or 0.5),
        "notes": str(classification.get("notes", "") or "")[:240],
        "asset_url": scene.asset_url,
    }


class SARSentinel1Verifier:
    """Phase-14-style SAR Sentinel-1 verifier.

    Mirrors the `FacilityVerifier` interface (`verify_top_n` /
    `apply_to_top_n`) so the agent's wiring is symmetric. Annotates
    each top-N candidate with a `sar_verification` block alongside
    the existing optical `verification` block.

    Anonymous STAC, anonymous VLM-via-`build_vlm_model`. Schema
    stays at 3.0.0 — the SAR block is additive and optional.
    """

    def __init__(
        self,
        *,
        fetcher: STACFetcher | None = None,
        vlm: SARVisionLLM | None = None,
        enabled: bool = True,
    ) -> None:
        # Prefer the pystac-backed fetcher; fall back to offline if the
        # dep isn't installed. Tests can inject a stub.
        if fetcher is not None:
            self._fetcher: STACFetcher = fetcher
        else:
            self._fetcher = _PySTACFetcher()
        # Default VLM wraps build_vlm_model() with graceful fallback.
        self._vlm: SARVisionLLM = vlm or _BuiltInVLMDetector()
        self._enabled = bool(enabled)
        self._telemetry = SARTelemetry(enabled=self._enabled)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def telemetry(self) -> SARTelemetry:
        return self._telemetry

    @property
    def fetcher(self) -> STACFetcher:
        return self._fetcher

    @property
    def vlm(self) -> SARVisionLLM:
        return self._vlm

    # ------------------------------------------------------------------
    # Public API — mirrors FacilityVerifier shape so the agent can call
    # one after the other with no boilerplate
    # ------------------------------------------------------------------

    def verify_candidate(
        self, *, lat: float, lon: float, candidate: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Verify one (lat, lon). Returns a `sar_verification`-shaped
        dict. Never raises."""
        if not self._enabled:
            return _build_offline_block()
        try:
            return self._verify_inner(lat=float(lat), lon=float(lon), candidate=candidate or {})
        except Exception as exc:  # noqa: BLE001
            logger.warning("SAR verify_candidate failed: %s", exc)
            return _build_degraded_block(exc=exc)

    def _verify_inner(
        self, *, lat: float, lon: float, candidate: dict[str, Any]
    ) -> dict[str, Any]:
        candidate_id = str(candidate.get("candidate_id") or candidate.get("source_id") or "")
        scene = self._fetcher.fetch_latest(lat=lat, lon=lon, candidate_id=candidate_id)
        if scene is None:
            return _build_offline_block()
        classification = self._vlm.classify(scene=scene, candidate=candidate)
        return _build_classified_block(scene=scene, classification=classification)

    def verify_top_n(
        self,
        candidates: list[dict[str, Any]],
        *,
        top_n: int = 20,
    ) -> list[dict[str, Any]]:
        """Annotate the top-N candidates (by descending `priority_score`)
        with a `sar_verification` block, alongside any existing optical
        `verification`. Schema additive; never mutates the candidates'
        existing keys.

        Top-N selection delegates to the same helper the optical
        verifier uses so the two layers always look at the *same*
        candidates — operators can compare per-candidate."""
        if not isinstance(candidates, list) or not candidates or not self._enabled:
            self._telemetry.candidates_attempted += 0
            return candidates if isinstance(candidates, list) else candidates

        from src.agentic_layer.services.facility_verifier import (
            select_top_n_indices,
        )

        chosen = set(select_top_n_indices(candidates, top_n=top_n))
        for idx, candidate in enumerate(candidates):
            if not isinstance(candidate, dict) or idx not in chosen:
                continue
            self._telemetry.candidates_attempted += 1
            try:
                block = self._verify_inner(
                    lat=float(candidate.get("lat") or 0.0),
                    lon=float(candidate.get("lon") or 0.0),
                    candidate=candidate,
                )
            except Exception as exc:  # noqa: BLE001
                block = _build_degraded_block(exc=exc)
            candidate["sar_verification"] = block
            self._telemetry.candidates_with_block += 1
            self._tally(block)
        return candidates

    def _tally(self, block: dict[str, Any]) -> None:
        method = str(block.get("verification_method", ""))
        match = str(block.get("sar_match", ""))
        self._telemetry.method_counts[method] = (
            self._telemetry.method_counts.get(method, 0) + 1
        )
        if method == SAR_METHOD_OFFLINE_DEFAULT:
            self._telemetry.offline_default_count += 1
        if method == SAR_METHOD_DEGRADED:
            self._telemetry.degraded_count += 1
        if match == SAR_MATCH_LIKELY_PRESENT:
            self._telemetry.likely_present_count += 1
        elif match == SAR_MATCH_ABSENT:
            self._telemetry.absent_count += 1
        else:
            self._telemetry.uncertain_count += 1


__all__ = (
    "ALL_SAR_MATCH_LABELS",
    "ALL_SAR_METHODS",
    "DEFAULT_BBOX_HALF_EDGE_DEG",
    "DEFAULT_STAC_COLLECTION",
    "DEFAULT_STAC_ENDPOINT",
    "DEFAULT_TEMPORAL_WINDOW_DAYS",
    "SAR_MATCH_ABSENT",
    "SAR_MATCH_LIKELY_PRESENT",
    "SAR_MATCH_UNCERTAIN",
    "SAR_METHOD_DEGRADED",
    "SAR_METHOD_OFFLINE_DEFAULT",
    "SAR_METHOD_STAC_VLM",
    "SAR_VLM_PROMPT",
    "SARScene",
    "SARSentinel1Verifier",
    "SARTelemetry",
    "STACFetcher",
    "SARVisionLLM",
)
