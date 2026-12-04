"""Phase 14 (G-21) — FacilityVerifier unit tests.

Locks the documented `verification` block shape (`satellite_match`,
`detected_footprint_m2`, `image_id`, `captured_at`, plus the Phase-14
extensions `thumbnail_url`, `verification_method`, `notes`), the top-N
selection contract (descending `priority_score`, stable on ties), the
offline-default behaviour (no Sentinel-2 / VLM creds → `uncertain`
blocks with `verification_method == "offline_default"`), and the
defensive paths (fetcher/detector raise → `degraded` block; missing
lat/lon → offline block).

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-21,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §17.4.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pytest

from src.agentic_layer.services.facility_verifier import (
    ALL_SATELLITE_MATCH_LABELS,
    DEFAULT_TOP_N,
    SATELLITE_MATCH_ABSENT,
    SATELLITE_MATCH_LIKELY_PRESENT,
    SATELLITE_MATCH_UNCERTAIN,
    VERIFICATION_METHOD_DEGRADED,
    VERIFICATION_METHOD_OFFLINE_DEFAULT,
    VERIFICATION_METHOD_SATELLITE_VLM,
    FacilityVerifier,
    SatelliteImage,
    VLMDetection,
    _OfflineSatelliteImageFetcher,
    select_top_n_indices,
)


# ---------------------------------------------------------------------------
# Documented label set
# ---------------------------------------------------------------------------


def test_all_satellite_match_labels_documented() -> None:
    """G-21 acceptance: `satellite_match` ∈ {likely_present, uncertain, absent}."""
    assert set(ALL_SATELLITE_MATCH_LABELS) == {
        "likely_present",
        "uncertain",
        "absent",
    }


def test_default_top_n_is_documented_value() -> None:
    """Phase doc §17.3: 'configurable, default N=20'."""
    assert DEFAULT_TOP_N == 20


# ---------------------------------------------------------------------------
# Top-N selection
# ---------------------------------------------------------------------------


def test_select_top_n_indices_descending_by_priority_score() -> None:
    candidates = [
        {"candidate_id": "a", "priority_score": 0.30},
        {"candidate_id": "b", "priority_score": 0.90},
        {"candidate_id": "c", "priority_score": 0.50},
    ]
    chosen = select_top_n_indices(candidates, top_n=2)
    assert chosen == [1, 2]  # b (0.90) and c (0.50)


def test_select_top_n_indices_stable_on_ties() -> None:
    """Ties broken by original list order so the same input yields the
    same chosen set across runs."""
    candidates = [
        {"candidate_id": f"c{i}", "priority_score": 0.5} for i in range(5)
    ]
    chosen = select_top_n_indices(candidates, top_n=3)
    assert chosen == [0, 1, 2]


def test_select_top_n_indices_handles_missing_priority() -> None:
    """A missing/non-numeric priority_score sinks to 0.0 — never raises."""
    candidates = [
        {"candidate_id": "a"},  # no priority_score
        {"candidate_id": "b", "priority_score": "not-a-number"},
        {"candidate_id": "c", "priority_score": 0.7},
    ]
    chosen = select_top_n_indices(candidates, top_n=1)
    assert chosen == [2]


def test_select_top_n_indices_zero_returns_empty() -> None:
    assert select_top_n_indices([{"priority_score": 0.5}], top_n=0) == []


# ---------------------------------------------------------------------------
# Offline-default behaviour
# ---------------------------------------------------------------------------


def test_offline_default_emits_uncertain_block() -> None:
    """Explicit offline fetcher wiring → uncertain block with
    `offline_default` method. Operators can tell at a glance that the
    verification layer didn't actually run a model.

    Phase 17.9-B — `FacilityVerifier()` with no args now auto-detects
    `pystac_client` and auto-enables the Sentinel-2 STAC fetcher when
    the dependency is present. To test the offline path explicitly, we
    inject `_OfflineSatelliteImageFetcher()` directly.
    """
    verifier = FacilityVerifier(fetcher=_OfflineSatelliteImageFetcher())
    out = verifier.verify_top_n(
        [{"candidate_id": "c1", "priority_score": 0.9, "lat": 1.5, "lon": 103.7}],
        top_n=1,
    )
    block = out[0]["verification"]
    assert block["satellite_match"] == SATELLITE_MATCH_UNCERTAIN
    assert block["verification_method"] == VERIFICATION_METHOD_OFFLINE_DEFAULT
    assert block["image_id"] == ""
    assert block["captured_at"] is None
    assert block["detected_footprint_m2"] is None


def test_disabled_verifier_passes_candidates_through() -> None:
    verifier = FacilityVerifier(enabled=False)
    candidates = [{"candidate_id": "c1", "priority_score": 0.9, "lat": 1.0, "lon": 2.0}]
    out = verifier.verify_top_n(candidates, top_n=5)
    assert "verification" not in out[0]


def test_top_n_zero_passes_candidates_through() -> None:
    verifier = FacilityVerifier()
    candidates = [{"candidate_id": "c1", "priority_score": 0.9}]
    out = verifier.verify_top_n(candidates, top_n=0)
    assert "verification" not in out[0]


# ---------------------------------------------------------------------------
# Real-fetcher + real-detector path
# ---------------------------------------------------------------------------


class _StubFetcher:
    name = "stub_sentinel"

    def __init__(self, *, image: SatelliteImage | None) -> None:
        self.calls: list[tuple[float, float, str]] = []
        self._image = image

    def fetch(self, *, lat: float, lon: float, candidate_id: str) -> SatelliteImage | None:
        self.calls.append((lat, lon, candidate_id))
        return self._image


class _StubDetector:
    name = "stub_vlm"

    def __init__(self, *, detection: VLMDetection) -> None:
        self.calls: list[dict[str, Any]] = []
        self._detection = detection

    def detect(self, *, image: SatelliteImage, candidate: dict[str, Any]) -> VLMDetection:
        self.calls.append({"image_id": image.image_id, "candidate_id": candidate.get("candidate_id")})
        return self._detection


def _real_image() -> SatelliteImage:
    return SatelliteImage(
        image_id="S2-20260510-T31UCT-001",
        captured_at=datetime(2026, 5, 8, 10, 30, tzinfo=timezone.utc),
        thumbnail_url="https://sentinel.example/preview/S2-20260510-T31UCT-001.jpg",
        raw_payload={"cloud_pct": 4.2},
    )


def test_likely_present_block_contains_documented_fields() -> None:
    """The four documented G-21 fields must round-trip from adapter to
    block: satellite_match, detected_footprint_m2, image_id, captured_at."""
    fetcher = _StubFetcher(image=_real_image())
    detector = _StubDetector(
        detection=VLMDetection(
            satellite_match=SATELLITE_MATCH_LIKELY_PRESENT,
            detected_footprint_m2=4_500.0,
            confidence=0.83,
            notes="rectangular roof with adjacent silo",
        )
    )
    verifier = FacilityVerifier(fetcher=fetcher, detector=detector)
    out = verifier.verify_top_n(
        [{"candidate_id": "c1", "priority_score": 0.9, "lat": 1.5, "lon": 103.7}],
        top_n=1,
    )
    block = out[0]["verification"]
    assert block["satellite_match"] == SATELLITE_MATCH_LIKELY_PRESENT
    assert block["detected_footprint_m2"] == 4_500.0
    assert block["image_id"] == "S2-20260510-T31UCT-001"
    assert block["captured_at"] == "2026-05-08T10:30:00+00:00"
    assert block["thumbnail_url"] == "https://sentinel.example/preview/S2-20260510-T31UCT-001.jpg"
    assert block["verification_method"] == VERIFICATION_METHOD_SATELLITE_VLM


def test_unknown_satellite_match_label_coerced_to_uncertain() -> None:
    fetcher = _StubFetcher(image=_real_image())
    detector = _StubDetector(
        detection=VLMDetection(
            satellite_match="something_made_up",
            detected_footprint_m2=100.0,
            notes=None,
        )
    )
    verifier = FacilityVerifier(fetcher=fetcher, detector=detector)
    out = verifier.verify_top_n(
        [{"candidate_id": "c1", "priority_score": 0.9, "lat": 1.0, "lon": 2.0}],
        top_n=1,
    )
    block = out[0]["verification"]
    assert block["satellite_match"] == SATELLITE_MATCH_UNCERTAIN
    assert "coerced from" in (block.get("notes") or "")


# ---------------------------------------------------------------------------
# Defensive paths
# ---------------------------------------------------------------------------


def test_fetcher_failure_yields_degraded_block() -> None:
    class _BoomFetcher:
        name = "boom"

        def fetch(self, **kw):
            raise RuntimeError("Sentinel-2 token expired")

    verifier = FacilityVerifier(fetcher=_BoomFetcher())
    out = verifier.verify_top_n(
        [{"candidate_id": "c1", "priority_score": 0.9, "lat": 1.0, "lon": 2.0}],
        top_n=1,
    )
    block = out[0]["verification"]
    assert block["verification_method"] == VERIFICATION_METHOD_DEGRADED
    # Defensive: degraded never claims a positive label.
    assert block["satellite_match"] == SATELLITE_MATCH_UNCERTAIN
    assert "Sentinel-2 token expired" in block["notes"]


def test_detector_failure_yields_degraded_block() -> None:
    fetcher = _StubFetcher(image=_real_image())

    class _BoomDetector:
        name = "boom"

        def detect(self, **kw):
            raise ValueError("VLM context overflow")

    verifier = FacilityVerifier(fetcher=fetcher, detector=_BoomDetector())
    out = verifier.verify_top_n(
        [{"candidate_id": "c1", "priority_score": 0.9, "lat": 1.0, "lon": 2.0}],
        top_n=1,
    )
    block = out[0]["verification"]
    assert block["verification_method"] == VERIFICATION_METHOD_DEGRADED
    assert "VLM context overflow" in block["notes"]


def test_missing_lat_lon_yields_offline_block() -> None:
    fetcher = _StubFetcher(image=_real_image())
    verifier = FacilityVerifier(fetcher=fetcher)
    out = verifier.verify_top_n(
        [{"candidate_id": "c1", "priority_score": 0.9}],  # no lat/lon
        top_n=1,
    )
    block = out[0]["verification"]
    assert block["verification_method"] == VERIFICATION_METHOD_OFFLINE_DEFAULT
    assert "lat/lon" in block["notes"]
    # Fetcher must not have been called.
    assert fetcher.calls == []


def test_only_top_n_get_blocks_rest_are_unchanged() -> None:
    candidates = [
        {"candidate_id": f"c{i}", "priority_score": 1.0 - i * 0.1, "lat": 1.0, "lon": 2.0}
        for i in range(5)
    ]
    verifier = FacilityVerifier()
    out = verifier.verify_top_n(candidates, top_n=2)
    # Top 2 (c0, c1) get blocks; c2-c4 do not.
    blocks_present = [bool(c.get("verification")) for c in out]
    assert blocks_present == [True, True, False, False, False]


def test_input_order_preserved() -> None:
    """The verifier must not reorder the candidates — downstream
    consumers (registry builder, dedup) depend on the original order."""
    candidates = [
        {"candidate_id": "low", "priority_score": 0.1, "lat": 1.0, "lon": 2.0},
        {"candidate_id": "high", "priority_score": 0.9, "lat": 1.0, "lon": 2.0},
        {"candidate_id": "mid", "priority_score": 0.5, "lat": 1.0, "lon": 2.0},
    ]
    out = FacilityVerifier().verify_top_n(candidates, top_n=2)
    assert [c["candidate_id"] for c in out] == ["low", "high", "mid"]
    # Top 2 by priority_score are "high" and "mid".
    assert out[0].get("verification") is None  # "low" not in top-2
    assert out[1].get("verification") is not None  # "high"
    assert out[2].get("verification") is not None  # "mid"


def test_does_not_mutate_input_dicts() -> None:
    """`verify_top_n` must return new dicts — the input list reference
    must not be mutated. Locked because downstream Phase-7 KG upsert
    inspects its own copy."""
    original = [
        {"candidate_id": "c1", "priority_score": 0.9, "lat": 1.0, "lon": 2.0}
    ]
    out = FacilityVerifier().verify_top_n(original, top_n=1)
    assert "verification" in out[0]
    assert "verification" not in original[0]


# ---------------------------------------------------------------------------
# Telemetry surface
# ---------------------------------------------------------------------------


def test_telemetry_counts_verified_candidates() -> None:
    fetcher = _StubFetcher(image=_real_image())
    detector = _StubDetector(
        detection=VLMDetection(
            satellite_match=SATELLITE_MATCH_LIKELY_PRESENT,
            detected_footprint_m2=2_000.0,
        )
    )
    verifier = FacilityVerifier(fetcher=fetcher, detector=detector)
    candidates = [
        {"candidate_id": "c1", "priority_score": 0.9, "lat": 1.0, "lon": 2.0},
        {"candidate_id": "c2", "priority_score": 0.8, "lat": 1.0, "lon": 2.0},
    ]
    verifier.verify_top_n(candidates, top_n=2)
    telem = verifier.telemetry.to_dict()
    assert telem["enabled"] is True
    assert telem["fetcher"] == "stub_sentinel"
    assert telem["detector"] == "stub_vlm"
    assert telem["top_n"] == 2
    assert telem["candidates_attempted"] == 2
    assert telem["candidates_with_block"] == 2
    assert telem["likely_present_count"] == 2
    assert telem["uncertain_count"] == 0


def test_telemetry_offline_default_count() -> None:
    """Offline default → `offline_default_count` increments and
    `uncertain_count` increments (the block carries `uncertain`)."""
    verifier = FacilityVerifier()
    candidates = [
        {"candidate_id": "c1", "priority_score": 0.9, "lat": 1.0, "lon": 2.0},
    ]
    verifier.verify_top_n(candidates, top_n=1)
    telem = verifier.telemetry.to_dict()
    assert telem["offline_default_count"] == 1
    assert telem["uncertain_count"] == 1
    assert telem["likely_present_count"] == 0


def test_empty_input_returns_empty_list() -> None:
    out = FacilityVerifier().verify_top_n([], top_n=20)
    assert out == []


def test_non_list_input_returned_unchanged() -> None:
    """Defensive — never crash on a non-list payload."""
    out = FacilityVerifier().verify_top_n("not a list", top_n=20)  # type: ignore[arg-type]
    assert out == "not a list"


# ---------------------------------------------------------------------------
# Documented Pydantic-shape parity (§17.3)
# ---------------------------------------------------------------------------


def test_block_carries_documented_pydantic_keys() -> None:
    """Phase doc §17.3 names the four documented fields. Phase 14 adds
    three operational extensions (`thumbnail_url`, `verification_method`,
    `notes`) on top — they must not displace the original four."""
    verifier = FacilityVerifier()
    out = verifier.verify_top_n(
        [{"candidate_id": "c1", "priority_score": 0.9, "lat": 1.0, "lon": 2.0}],
        top_n=1,
    )
    block = out[0]["verification"]
    for required_key in ("satellite_match", "detected_footprint_m2", "image_id", "captured_at"):
        assert required_key in block, f"VerificationBlock missing key: {required_key}"
    # Phase-14 extensions
    for extension_key in ("thumbnail_url", "verification_method", "notes"):
        assert extension_key in block
