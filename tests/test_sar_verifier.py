"""SAR Sentinel-1 verifier unit tests."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pytest

from src.agentic_layer.services.sar_verifier import (
    ALL_SAR_MATCH_LABELS,
    ALL_SAR_METHODS,
    DEFAULT_STAC_COLLECTION,
    DEFAULT_STAC_ENDPOINT,
    SAR_MATCH_ABSENT,
    SAR_MATCH_LIKELY_PRESENT,
    SAR_MATCH_UNCERTAIN,
    SAR_METHOD_DEGRADED,
    SAR_METHOD_OFFLINE_DEFAULT,
    SAR_METHOD_STAC_VLM,
    SAR_VLM_PROMPT,
    SARScene,
    SARSentinel1Verifier,
    _OfflineSTACFetcher,
    _OfflineVLMDetector,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


def test_documented_stac_endpoint_is_aws_earth_search() -> None:
    assert DEFAULT_STAC_ENDPOINT == "https://earth-search.aws.element84.com/v1"
    assert DEFAULT_STAC_COLLECTION == "sentinel-1-grd"


def test_documented_labels() -> None:
    assert set(ALL_SAR_MATCH_LABELS) == {"likely_present", "uncertain", "absent"}
    assert set(ALL_SAR_METHODS) == {"stac_vlm", "offline_default", "degraded"}


def test_sar_vlm_prompt_contains_documented_instructions() -> None:
    assert "Sentinel-1 SAR" in SAR_VLM_PROMPT
    assert "Cloud cover is irrelevant" in SAR_VLM_PROMPT
    assert "high-backscatter" in SAR_VLM_PROMPT
    assert "likely_present" in SAR_VLM_PROMPT
    assert "uncertain" in SAR_VLM_PROMPT
    assert "absent" in SAR_VLM_PROMPT


# ---------------------------------------------------------------------------
# Offline default behaviour — production-safe fallback
# ---------------------------------------------------------------------------


def test_offline_default_emits_uncertain_block() -> None:
    v = SARSentinel1Verifier(fetcher=_OfflineSTACFetcher(), vlm=_OfflineVLMDetector())
    out = v.verify_candidate(lat=1.5, lon=103.7, candidate={"candidate_id": "c1"})
    assert out["sar_match"] == SAR_MATCH_UNCERTAIN
    assert out["verification_method"] == SAR_METHOD_OFFLINE_DEFAULT
    assert out["image_id"] == ""
    assert out["captured_at"] is None


def test_disabled_verifier_returns_offline_block() -> None:
    v = SARSentinel1Verifier(enabled=False)
    out = v.verify_candidate(lat=1.5, lon=103.7)
    assert out["verification_method"] == SAR_METHOD_OFFLINE_DEFAULT


# ---------------------------------------------------------------------------
# Real fetcher + real VLM round-trip
# ---------------------------------------------------------------------------


class _StubFetcher:
    name = "stub"

    def __init__(self, *, scene: SARScene | None) -> None:
        self._scene = scene
        self.calls: list[tuple[float, float, str]] = []

    def fetch_latest(self, *, lat: float, lon: float, candidate_id: str) -> SARScene | None:
        self.calls.append((lat, lon, candidate_id))
        return self._scene


class _StubVLM:
    name = "stub_vlm"

    def __init__(self, *, classification: dict[str, Any]) -> None:
        self._classification = classification

    def classify(self, *, scene: SARScene, candidate: dict[str, Any]) -> dict[str, Any]:
        return self._classification


def _scene() -> SARScene:
    return SARScene(
        image_id="S1A_IW_GRDH_1SDV_20260501T215439_…",
        captured_at=datetime(2026, 5, 1, 21, 54, 39, tzinfo=timezone.utc),
        asset_url="https://sentinel-cogs.s3.us-west-2.amazonaws.com/.../preview.jpg",
    )


def test_likely_present_round_trip() -> None:
    fetcher = _StubFetcher(scene=_scene())
    vlm = _StubVLM(
        classification={
            "sar_match": SAR_MATCH_LIKELY_PRESENT,
            "confidence": 0.78,
            "notes": "Bright cluster matching large built-structure footprint",
        }
    )
    v = SARSentinel1Verifier(fetcher=fetcher, vlm=vlm)
    out = v.verify_candidate(lat=1.5, lon=103.7, candidate={"candidate_id": "c1"})
    assert out["sar_match"] == SAR_MATCH_LIKELY_PRESENT
    assert out["verification_method"] == SAR_METHOD_STAC_VLM
    assert out["image_id"].startswith("S1A_IW_GRDH")
    assert out["captured_at"] == "2026-05-01T21:54:39+00:00"
    assert out["confidence"] == 0.78
    assert "built-structure" in out["notes"]


def test_unknown_label_coerced_to_uncertain() -> None:
    fetcher = _StubFetcher(scene=_scene())
    vlm = _StubVLM(
        classification={"sar_match": "something_invented", "confidence": 0.9}
    )
    v = SARSentinel1Verifier(fetcher=fetcher, vlm=vlm)
    out = v.verify_candidate(lat=1.5, lon=103.7)
    assert out["sar_match"] == SAR_MATCH_UNCERTAIN


def test_fetcher_failure_yields_degraded_block() -> None:
    class _BoomFetcher:
        name = "boom"

        def fetch_latest(self, **kw):
            raise RuntimeError("STAC unreachable")

    v = SARSentinel1Verifier(fetcher=_BoomFetcher())
    out = v.verify_candidate(lat=1.5, lon=103.7)
    assert out["verification_method"] == SAR_METHOD_DEGRADED
    # Defensive: degraded never claims a positive label.
    assert out["sar_match"] == SAR_MATCH_UNCERTAIN
    assert "STAC unreachable" in out["notes"]


# ---------------------------------------------------------------------------
# Top-N verification — mirrors the optical verifier's behavior
# ---------------------------------------------------------------------------


def test_top_n_only_decorates_chosen_candidates() -> None:
    fetcher = _StubFetcher(scene=_scene())
    vlm = _StubVLM(
        classification={"sar_match": SAR_MATCH_LIKELY_PRESENT, "confidence": 0.7}
    )
    v = SARSentinel1Verifier(fetcher=fetcher, vlm=vlm)
    candidates = [
        {"candidate_id": f"c{i}", "priority_score": 0.9 - i * 0.1, "lat": 1.5, "lon": 103.7}
        for i in range(5)
    ]
    v.verify_top_n(candidates, top_n=2)
    decorated = [bool(c.get("sar_verification")) for c in candidates]
    assert decorated == [True, True, False, False, False]


def test_top_n_input_order_preserved() -> None:
    fetcher = _StubFetcher(scene=_scene())
    vlm = _StubVLM(
        classification={"sar_match": SAR_MATCH_LIKELY_PRESENT, "confidence": 0.7}
    )
    v = SARSentinel1Verifier(fetcher=fetcher, vlm=vlm)
    candidates = [
        {"candidate_id": "low", "priority_score": 0.1, "lat": 1, "lon": 2},
        {"candidate_id": "high", "priority_score": 0.9, "lat": 1, "lon": 2},
    ]
    v.verify_top_n(candidates, top_n=1)
    assert [c["candidate_id"] for c in candidates] == ["low", "high"]
    # "high" is the priority winner → gets the SAR block.
    assert "sar_verification" in candidates[1]
    assert "sar_verification" not in candidates[0]


def test_sar_block_is_additive_does_not_touch_optical() -> None:
    """Rule of engagement: schema is append-only. The existing optical
    `verification` block must be preserved byte-for-byte."""
    fetcher = _StubFetcher(scene=_scene())
    vlm = _StubVLM(
        classification={"sar_match": SAR_MATCH_LIKELY_PRESENT, "confidence": 0.6}
    )
    v = SARSentinel1Verifier(fetcher=fetcher, vlm=vlm)
    optical_block = {
        "satellite_match": "uncertain",
        "verification_method": "offline_default",
    }
    candidate = {
        "candidate_id": "c1",
        "priority_score": 0.9,
        "lat": 1,
        "lon": 2,
        "verification": dict(optical_block),
    }
    v.verify_top_n([candidate], top_n=1)
    assert candidate["verification"] == optical_block  # untouched
    assert "sar_verification" in candidate


# ---------------------------------------------------------------------------
# Telemetry surface
# ---------------------------------------------------------------------------


def test_telemetry_counts_match_outcome() -> None:
    fetcher = _StubFetcher(scene=_scene())
    vlm = _StubVLM(
        classification={"sar_match": SAR_MATCH_LIKELY_PRESENT, "confidence": 0.7}
    )
    v = SARSentinel1Verifier(fetcher=fetcher, vlm=vlm)
    v.verify_top_n(
        [
            {"candidate_id": "c1", "priority_score": 0.9, "lat": 1, "lon": 2},
            {"candidate_id": "c2", "priority_score": 0.8, "lat": 1, "lon": 2},
        ],
        top_n=2,
    )
    snap = v.telemetry.to_dict()
    assert snap["candidates_attempted"] == 2
    assert snap["candidates_with_block"] == 2
    assert snap["likely_present_count"] == 2
    assert snap["method_counts"]["stac_vlm"] == 2


def test_telemetry_handles_mix_of_offline_and_real() -> None:
    fetcher = _StubFetcher(scene=None)  # always offline
    v = SARSentinel1Verifier(fetcher=fetcher)
    v.verify_top_n(
        [{"candidate_id": "c1", "priority_score": 0.9, "lat": 1, "lon": 2}],
        top_n=1,
    )
    snap = v.telemetry.to_dict()
    assert snap["offline_default_count"] == 1
    assert snap["uncertain_count"] == 1


def test_built_in_vlm_smoke_when_no_credentials() -> None:
    """The default VLM adapter must gracefully degrade when
    `build_vlm_model` isn't constructible (no API keys)."""
    from src.agentic_layer.services.sar_verifier import _BuiltInVLMDetector

    detector = _BuiltInVLMDetector()
    out = detector.classify(
        scene=_scene(),
        candidate={"candidate_id": "c1"},
    )
    # Either it worked or it returned the documented uncertain
    # fallback — neither path should raise.
    assert out["sar_match"] in ALL_SAR_MATCH_LABELS
