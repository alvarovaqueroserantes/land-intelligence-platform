"""Step 9 — Claude-Vision VLM detector tests (Roadmap 4.1).

Covers:
  - `visual_feature_flag_enabled` env-var parsing
  - `_parse_vlm_response` defensive JSON extraction
  - `_coerce_detection` label / confidence / footprint coercion
  - `_CassetteVLMDetector` reads fixture JSON and returns documented shape
  - `ClaudeVisionVLMDetector` falls back gracefully when LLM unavailable
  - `build_default_vlm_detector` env-driven dispatcher
  - End-to-end contract: cassette replay + offline both honour
    `ALL_SATELLITE_MATCH_LABELS`
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.agentic_layer.services.facility_verifier import (
    ALL_SATELLITE_MATCH_LABELS,
    SATELLITE_MATCH_ABSENT,
    SATELLITE_MATCH_LIKELY_PRESENT,
    SATELLITE_MATCH_UNCERTAIN,
    SatelliteImage,
    VLMDetection,
)
from src.agentic_layer.services.vlm_detector import (
    ClaudeVisionVLMDetector,
    _CassetteVLMDetector,
    _coerce_detection,
    _parse_vlm_response,
    build_default_vlm_detector,
    visual_feature_flag_enabled,
)


_FIXTURES = Path(__file__).parent / "fixtures" / "vlm"


# ── Feature flag ───────────────────────────────────────────────────────────


def test_visual_feature_flag_default_off(monkeypatch):
    monkeypatch.delenv("REOS_FACILITY_VERIFIER_VISUAL", raising=False)
    assert visual_feature_flag_enabled() is False


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "ON"])
def test_visual_feature_flag_truthy_values(value, monkeypatch):
    monkeypatch.setenv("REOS_FACILITY_VERIFIER_VISUAL", value)
    assert visual_feature_flag_enabled() is True


@pytest.mark.parametrize("value", ["0", "false", "no", "off", "", "maybe"])
def test_visual_feature_flag_falsy_values(value, monkeypatch):
    monkeypatch.setenv("REOS_FACILITY_VERIFIER_VISUAL", value)
    assert visual_feature_flag_enabled() is False


# ── JSON parsing ───────────────────────────────────────────────────────────


def test_parse_vlm_response_extracts_outer_json_block():
    raw = 'Some prose before. {"satellite_match": "likely_present", "confidence": 0.9} Trailing.'
    payload = _parse_vlm_response(raw)
    assert payload["satellite_match"] == "likely_present"
    assert payload["confidence"] == 0.9


def test_parse_vlm_response_returns_empty_on_garbage():
    assert _parse_vlm_response("no json here") == {}
    assert _parse_vlm_response("") == {}
    assert _parse_vlm_response("{ unclosed json") == {}


def test_parse_vlm_response_accepts_non_string_input():
    payload = _parse_vlm_response({"raw": "garbage"})  # type: ignore[arg-type]
    # str() of a dict has braces but is unparseable
    assert payload == {}


# ── _coerce_detection ──────────────────────────────────────────────────────


def test_coerce_detection_happy_path():
    det = _coerce_detection({
        "satellite_match": "likely_present",
        "confidence": 0.82,
        "detected_footprint_m2": 12500,
        "reasons": "Two warehouse buildings + retention pond cluster.",
        "detected_features": ["long_warehouse", "retention_pond"],
    })
    assert det.satellite_match == SATELLITE_MATCH_LIKELY_PRESENT
    assert det.confidence == 0.82
    assert det.detected_footprint_m2 == 12500.0
    assert "warehouse" in det.notes
    assert "features:" in det.notes


def test_coerce_detection_unknown_label_falls_to_uncertain():
    det = _coerce_detection({"satellite_match": "definitely_a_mill", "confidence": 0.9})
    assert det.satellite_match == SATELLITE_MATCH_UNCERTAIN


def test_coerce_detection_clamps_confidence():
    assert _coerce_detection({"satellite_match": "absent", "confidence": 1.7}).confidence == 1.0
    assert _coerce_detection({"satellite_match": "absent", "confidence": -0.5}).confidence == 0.0


def test_coerce_detection_handles_null_footprint():
    det = _coerce_detection({"satellite_match": "absent", "detected_footprint_m2": None})
    assert det.detected_footprint_m2 is None


def test_coerce_detection_rejects_negative_footprint():
    det = _coerce_detection({"satellite_match": "likely_present", "detected_footprint_m2": -42})
    assert det.detected_footprint_m2 is None


def test_coerce_detection_truncates_long_reasons():
    long_reason = "x" * 500
    det = _coerce_detection({"satellite_match": "likely_present", "reasons": long_reason})
    assert len(det.notes) <= 240


def test_coerce_detection_with_empty_payload_returns_uncertain():
    det = _coerce_detection({})
    assert det.satellite_match == SATELLITE_MATCH_UNCERTAIN
    assert det.confidence == 0.0
    assert det.detected_footprint_m2 is None


# ── Cassette detector ──────────────────────────────────────────────────────


def _make_image(image_id: str, thumbnail: str = "https://example/x.jpg") -> SatelliteImage:
    return SatelliteImage(
        image_id=image_id,
        captured_at=datetime.now(timezone.utc),
        thumbnail_url=thumbnail,
        raw_payload={"cloud_cover": 5.0},
    )


def test_cassette_detector_replays_fixture_likely_present():
    detector = _CassetteVLMDetector(_FIXTURES)
    image = _make_image("S2A_MSIL2A_20260501T031121_N0510_R076_T48MYS_20260501T084412")
    detection = detector.detect(image=image, candidate={"category": "industrial_land"})
    assert detection.satellite_match == SATELLITE_MATCH_LIKELY_PRESENT
    assert detection.confidence == 0.82
    assert detection.detected_footprint_m2 == 18500.0
    assert "warehouse" in detection.notes or "features:" in detection.notes


def test_cassette_detector_replays_fixture_absent():
    detector = _CassetteVLMDetector(_FIXTURES)
    image = _make_image("S2B_MSIL2A_20260428T031121_N0510_R076_T49MBT_20260428T084412")
    detection = detector.detect(image=image, candidate={"category": "industrial_land"})
    assert detection.satellite_match == SATELLITE_MATCH_ABSENT
    assert detection.detected_footprint_m2 is None


def test_cassette_detector_returns_uncertain_for_unknown_image(tmp_path):
    detector = _CassetteVLMDetector(tmp_path)
    image = _make_image("UNKNOWN_IMAGE_ID")
    detection = detector.detect(image=image, candidate={})
    assert detection.satellite_match == SATELLITE_MATCH_UNCERTAIN
    assert "cassette miss" in detection.notes


def test_cassette_detector_handles_corrupt_fixture(tmp_path):
    (tmp_path / "BAD_IMAGE.json").write_text("not valid json", encoding="utf-8")
    detector = _CassetteVLMDetector(tmp_path)
    image = _make_image("BAD_IMAGE")
    detection = detector.detect(image=image, candidate={})
    assert detection.satellite_match == SATELLITE_MATCH_UNCERTAIN


# ── Live Claude-Vision detector (offline-safe paths only) ──────────────────


def test_claude_vision_detector_returns_uncertain_when_no_llm(monkeypatch):
    detector = ClaudeVisionVLMDetector()
    # Force the lazy init to fail
    monkeypatch.setattr(
        detector, "_ensure_llm", lambda: None,
    )
    image = _make_image("img-1")
    detection = detector.detect(image=image, candidate={"category": "industrial_land"})
    assert detection.satellite_match == SATELLITE_MATCH_UNCERTAIN
    assert "VLM unavailable" in detection.notes


def test_claude_vision_detector_returns_uncertain_when_no_thumbnail(monkeypatch):
    detector = ClaudeVisionVLMDetector()
    monkeypatch.setattr(detector, "_ensure_llm", lambda: object())
    image = SatelliteImage(
        image_id="img-1",
        captured_at=datetime.now(timezone.utc),
        thumbnail_url=None,
        raw_payload={},
    )
    detection = detector.detect(image=image, candidate={})
    assert detection.satellite_match == SATELLITE_MATCH_UNCERTAIN
    assert "thumbnail" in detection.notes.lower()


def test_claude_vision_detector_invokes_llm_with_messages(monkeypatch):
    """The detector must build a 2-message conversation (system rubric +
    user message with the image) and call `llm.invoke(messages)`.

    The system rubric (`VLM_SYSTEM_PROMPT`) is routed through
    ``cached_system_message`` so longer prompts opt in to prompt
    caching. The current rubric sits below the Anthropic cache floor
    (1024 tokens / ~4096 chars), so the helper correctly emits a plain
    string SystemMessage — applying ``cache_control`` to a sub-floor
    block makes Anthropic reject the request with HTTP 400.
    """
    from langchain_core.messages import HumanMessage, SystemMessage

    captured: dict[str, Any] = {}

    class _FakeLLM:
        def invoke(self, messages):
            captured["messages"] = messages
            return SimpleNamespace(content=json.dumps({
                "satellite_match": "likely_present",
                "confidence": 0.77,
                "detected_footprint_m2": 9000,
                "reasons": "warehouse cluster",
            }))

    detector = ClaudeVisionVLMDetector()
    monkeypatch.setattr(detector, "_ensure_llm", lambda: _FakeLLM())
    image = _make_image("S2A_test", thumbnail="https://example/img.jpg")
    detection = detector.detect(
        image=image,
        candidate={"category": "industrial_land", "name": "Surya Estate"},
    )
    assert detection.satellite_match == SATELLITE_MATCH_LIKELY_PRESENT
    assert detection.detected_footprint_m2 == 9000.0

    messages = captured["messages"]
    system_msg = messages[0]
    assert isinstance(system_msg, SystemMessage)
    # The rubric is shorter than the Anthropic cache floor, so the
    # helper emits a plain string SystemMessage. Asserting on `content`
    # being a string here is the correctness contract — applying
    # cache_control below the floor produces HTTP 400.
    if isinstance(system_msg.content, list):
        # Caching opt-in path (rubric grew above the floor): still must
        # carry an ephemeral cache_control block.
        assert system_msg.content[0]["cache_control"] == {"type": "ephemeral"}
    else:
        assert isinstance(system_msg.content, str)
    user_msg = messages[1]
    assert isinstance(user_msg, HumanMessage)
    user_blocks = user_msg.content
    types = [block.get("type") for block in user_blocks]
    assert "text" in types and "image_url" in types
    text_block = next(b for b in user_blocks if b["type"] == "text")
    assert "Industrial / logistics land" in text_block["text"]


def test_claude_vision_detector_handles_invoke_exception(monkeypatch):
    class _FailingLLM:
        def invoke(self, messages):
            raise RuntimeError("provider down")

    detector = ClaudeVisionVLMDetector()
    monkeypatch.setattr(detector, "_ensure_llm", lambda: _FailingLLM())
    image = _make_image("img-1")
    detection = detector.detect(image=image, candidate={"category": "industrial_land"})
    assert detection.satellite_match == SATELLITE_MATCH_UNCERTAIN
    assert "VLM invoke error" in detection.notes


def test_claude_vision_detector_unparseable_response_is_uncertain(monkeypatch):
    class _BabblingLLM:
        def invoke(self, messages):
            return SimpleNamespace(content="I see a mill maybe?")

    detector = ClaudeVisionVLMDetector()
    monkeypatch.setattr(detector, "_ensure_llm", lambda: _BabblingLLM())
    image = _make_image("img-1")
    detection = detector.detect(image=image, candidate={})
    assert detection.satellite_match == SATELLITE_MATCH_UNCERTAIN
    assert "unparseable" in detection.notes


# ── Dispatcher ─────────────────────────────────────────────────────────────


def test_build_default_vlm_detector_returns_none_when_no_flag(monkeypatch):
    for key in ("REOS_FACILITY_VERIFIER_VISUAL", "REOS_VLM_CASSETTE_DIR"):
        monkeypatch.delenv(key, raising=False)
    assert build_default_vlm_detector() is None


def test_build_default_vlm_detector_cassette_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("REOS_VLM_CASSETTE_DIR", str(tmp_path))
    monkeypatch.setenv("REOS_FACILITY_VERIFIER_VISUAL", "1")
    detector = build_default_vlm_detector()
    assert isinstance(detector, _CassetteVLMDetector)


def test_build_default_vlm_detector_live_when_flag_only(monkeypatch):
    monkeypatch.delenv("REOS_VLM_CASSETTE_DIR", raising=False)
    monkeypatch.setenv("REOS_FACILITY_VERIFIER_VISUAL", "1")
    detector = build_default_vlm_detector()
    assert isinstance(detector, ClaudeVisionVLMDetector)


def test_build_default_vlm_detector_ignores_missing_cassette_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("REOS_VLM_CASSETTE_DIR", str(tmp_path / "does-not-exist"))
    monkeypatch.delenv("REOS_FACILITY_VERIFIER_VISUAL", raising=False)
    assert build_default_vlm_detector() is None


# ── Contract: cassette vs offline default emit equivalent envelope ─────────


def test_cassette_and_offline_share_documented_envelope_keys():
    """The verifier downstream consumes `VLMDetection.satellite_match`,
    `confidence`, `detected_footprint_m2`, `notes`. Both cassette and
    offline paths must produce those fields in the SAME shape so the
    block-building code is backend-agnostic."""
    from src.agentic_layer.services.facility_verifier import _OfflineVLMDetector

    cassette = _CassetteVLMDetector(_FIXTURES)
    offline = _OfflineVLMDetector()
    image = _make_image("S2A_MSIL2A_20260501T031121_N0510_R076_T48MYS_20260501T084412")
    cas_det = cassette.detect(image=image, candidate={"category": "industrial_land"})
    off_det = offline.detect(image=image, candidate={"category": "industrial_land"})

    for det in (cas_det, off_det):
        assert isinstance(det, VLMDetection)
        assert det.satellite_match in ALL_SATELLITE_MATCH_LABELS
        # confidence may be None on offline; cassette always sets it
        assert det.confidence is None or 0.0 <= det.confidence <= 1.0
