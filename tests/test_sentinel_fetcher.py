"""Step 9 — Sentinel-2 cached fetcher tests (Roadmap 4.1).

Verifies the cache-key contract, the disk-cache TTL, the cassette-mode
short-circuit, and the upstream delegation. No network access required —
tests inject a stub upstream fetcher.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from src.agentic_layer.services.facility_verifier import SatelliteImage
from src.agentic_layer.services.sentinel_fetcher import (
    CachedSentinel2Fetcher,
    CachedSentinelRecord,
    DEFAULT_CACHE_TTL_DAYS,
    _cache_key,
    _resolve_cache_dir,
    _resolve_cache_ttl_days,
    _resolve_cassette_dir,
)


_FIXTURES = Path(__file__).parent / "fixtures" / "sentinel"


# ── Helpers ────────────────────────────────────────────────────────────────


class _StubUpstream:
    """Stand-in for the STAC fetcher. Returns whatever was queued."""

    name = "stub_upstream"

    def __init__(self) -> None:
        self.calls: list[tuple[float, float, str]] = []
        self._queue: list[SatelliteImage | None] = []

    def queue(self, image: SatelliteImage | None) -> None:
        self._queue.append(image)

    def fetch(self, *, lat: float, lon: float, candidate_id: str):
        self.calls.append((lat, lon, candidate_id))
        if not self._queue:
            return None
        return self._queue.pop(0)


def _fresh_image(image_id: str = "S2A_smoke") -> SatelliteImage:
    return SatelliteImage(
        image_id=image_id,
        captured_at=datetime.now(timezone.utc),
        thumbnail_url=f"https://example.test/{image_id}.jpg",
        raw_payload={"cloud_cover": 5.0},
    )


# ── _cache_key contract ───────────────────────────────────────────────────


def test_cache_key_is_deterministic():
    a = _cache_key(2.0001, 103.0001)
    b = _cache_key(2.0001, 103.0001)
    assert a == b


def test_cache_key_quantises_to_4_decimal_grid():
    """Two points within ~11m share the same cache key."""
    a = _cache_key(2.0001, 103.0001)
    b = _cache_key(2.00009, 103.00009)
    assert a == b


def test_cache_key_diverges_outside_grid():
    a = _cache_key(2.0001, 103.0001)
    b = _cache_key(2.001, 103.001)
    assert a != b


def test_cache_key_handles_invalid_coordinates_safely():
    key = _cache_key("not-a-number", None)  # type: ignore[arg-type]
    assert key.startswith("0.0000_0.0000_")


# ── _resolve helpers ───────────────────────────────────────────────────────


def test_resolve_cache_ttl_days_default(monkeypatch):
    monkeypatch.delenv("REOS_SENTINEL_CACHE_TTL_DAYS", raising=False)
    assert _resolve_cache_ttl_days() == DEFAULT_CACHE_TTL_DAYS


def test_resolve_cache_ttl_days_honours_env(monkeypatch):
    monkeypatch.setenv("REOS_SENTINEL_CACHE_TTL_DAYS", "14")
    assert _resolve_cache_ttl_days() == 14
    monkeypatch.setenv("REOS_SENTINEL_CACHE_TTL_DAYS", "garbage")
    assert _resolve_cache_ttl_days() == DEFAULT_CACHE_TTL_DAYS


def test_resolve_cache_dir_honours_env(monkeypatch, tmp_path):
    monkeypatch.setenv("REOS_SENTINEL_CACHE_DIR", str(tmp_path / "custom_cache"))
    assert _resolve_cache_dir() == (tmp_path / "custom_cache")


def test_resolve_cassette_dir_returns_none_when_unset(monkeypatch):
    monkeypatch.delenv("REOS_SENTINEL_CASSETTE_DIR", raising=False)
    assert _resolve_cassette_dir() is None


def test_resolve_cassette_dir_returns_path_when_exists(monkeypatch, tmp_path):
    monkeypatch.setenv("REOS_SENTINEL_CASSETTE_DIR", str(tmp_path))
    assert _resolve_cassette_dir() == tmp_path


def test_resolve_cassette_dir_returns_none_when_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("REOS_SENTINEL_CASSETTE_DIR", str(tmp_path / "nope"))
    assert _resolve_cassette_dir() is None


# ── CachedSentinelRecord roundtrip ─────────────────────────────────────────


def test_record_roundtrips_through_dict_form():
    record = CachedSentinelRecord(
        image_id="x-1",
        captured_at_iso="2026-05-01T03:11:21+00:00",
        thumbnail_url="https://example/x.jpg",
        raw_payload={"cloud_cover": 4.1},
        cached_at_iso="2026-05-18T10:00:00+00:00",
    )
    blob = record.to_dict()
    decoded = CachedSentinelRecord.from_dict(blob)
    assert decoded == record


def test_record_to_satellite_image_parses_timestamp():
    record = CachedSentinelRecord(
        image_id="x-1",
        captured_at_iso="2026-05-01T03:11:21+00:00",
        thumbnail_url="https://example/x.jpg",
        raw_payload={},
        cached_at_iso="2026-05-18T10:00:00+00:00",
    )
    img = record.to_satellite_image()
    assert img.image_id == "x-1"
    assert img.captured_at.tzinfo is not None
    assert img.thumbnail_url == "https://example/x.jpg"


# ── Cache miss → upstream delegation + persist ─────────────────────────────


def test_cache_miss_delegates_to_upstream(tmp_path, monkeypatch):
    monkeypatch.delenv("REOS_SENTINEL_CASSETTE_DIR", raising=False)
    upstream = _StubUpstream()
    upstream.queue(_fresh_image("S2A_xyz"))
    fetcher = CachedSentinel2Fetcher(upstream=upstream, cache_dir=tmp_path)
    img = fetcher.fetch(lat=2.0, lon=21.07366, candidate_id="c-1")
    assert img is not None
    assert img.image_id == "S2A_xyz"
    assert len(upstream.calls) == 1


def test_cache_miss_persists_response_to_disk(tmp_path, monkeypatch):
    monkeypatch.delenv("REOS_SENTINEL_CASSETTE_DIR", raising=False)
    upstream = _StubUpstream()
    upstream.queue(_fresh_image("S2A_xyz"))
    fetcher = CachedSentinel2Fetcher(upstream=upstream, cache_dir=tmp_path)
    fetcher.fetch(lat=2.0, lon=21.07366, candidate_id="c-1")
    key = _cache_key(2.0, 21.07366)
    cache_file = tmp_path / f"{key}.json"
    assert cache_file.exists()
    payload = json.loads(cache_file.read_text(encoding="utf-8"))
    assert payload["image_id"] == "S2A_xyz"
    assert payload["thumbnail_url"].endswith(".jpg")
    assert "cached_at" in payload


def test_cache_hit_skips_upstream_within_ttl(tmp_path, monkeypatch):
    monkeypatch.delenv("REOS_SENTINEL_CASSETTE_DIR", raising=False)
    upstream = _StubUpstream()
    upstream.queue(_fresh_image("S2A_xyz"))
    fetcher = CachedSentinel2Fetcher(upstream=upstream, cache_dir=tmp_path, ttl_days=7)
    fetcher.fetch(lat=2.0, lon=21.07366, candidate_id="c-1")
    # Second call: upstream should NOT be invoked again.
    img = fetcher.fetch(lat=2.0, lon=21.07366, candidate_id="c-1-again")
    assert img is not None
    assert img.image_id == "S2A_xyz"
    assert len(upstream.calls) == 1  # only the first call hit upstream


def test_expired_cache_falls_through_to_upstream(tmp_path, monkeypatch):
    monkeypatch.delenv("REOS_SENTINEL_CASSETTE_DIR", raising=False)
    upstream = _StubUpstream()
    upstream.queue(_fresh_image("first"))
    upstream.queue(_fresh_image("second"))
    fetcher = CachedSentinel2Fetcher(upstream=upstream, cache_dir=tmp_path, ttl_days=7)
    fetcher.fetch(lat=2.0, lon=21.07366, candidate_id="c-1")
    # Forcibly age the cached record beyond the TTL
    key = _cache_key(2.0, 21.07366)
    cache_file = tmp_path / f"{key}.json"
    payload = json.loads(cache_file.read_text(encoding="utf-8"))
    payload["cached_at"] = (datetime.now(timezone.utc) - timedelta(days=14)).isoformat()
    cache_file.write_text(json.dumps(payload), encoding="utf-8")

    img = fetcher.fetch(lat=2.0, lon=21.07366, candidate_id="c-1-again")
    assert img is not None
    assert img.image_id == "second"
    assert len(upstream.calls) == 2


def test_upstream_none_response_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.delenv("REOS_SENTINEL_CASSETTE_DIR", raising=False)
    upstream = _StubUpstream()  # nothing queued → upstream returns None
    fetcher = CachedSentinel2Fetcher(upstream=upstream, cache_dir=tmp_path)
    img = fetcher.fetch(lat=2.0, lon=21.07366, candidate_id="c-1")
    assert img is None
    key = _cache_key(2.0, 21.07366)
    cache_file = tmp_path / f"{key}.json"
    assert not cache_file.exists()


# ── Cassette-replay mode ───────────────────────────────────────────────────


def test_cassette_mode_replays_from_fixture(monkeypatch):
    """Fixture file matches the cache key for (-6.2088, 106.8456)."""
    monkeypatch.setenv("REOS_SENTINEL_CASSETTE_DIR", str(_FIXTURES))
    upstream = _StubUpstream()
    upstream.queue(_fresh_image("SHOULD_NOT_BE_USED"))
    fetcher = CachedSentinel2Fetcher(upstream=upstream, cache_dir=Path("/tmp/never"))
    img = fetcher.fetch(lat=-6.2088, lon=106.8456, candidate_id="cityk-1")
    assert img is not None
    # Comes from the fixture, NOT from the upstream queue
    assert img.image_id.startswith("S2A_MSIL2A_")
    assert len(upstream.calls) == 0
    assert fetcher.cassette_mode is True


def test_cassette_miss_returns_none_without_calling_upstream(monkeypatch, tmp_path):
    """An empty cassette directory: cassette miss → returns None, never falls
    back to the network."""
    monkeypatch.setenv("REOS_SENTINEL_CASSETTE_DIR", str(tmp_path))
    upstream = _StubUpstream()
    upstream.queue(_fresh_image("SHOULD_NOT_BE_USED"))
    fetcher = CachedSentinel2Fetcher(upstream=upstream)
    img = fetcher.fetch(lat=10.0, lon=20.0, candidate_id="nope")
    assert img is None
    assert len(upstream.calls) == 0


def test_cassette_corrupt_file_returns_none(monkeypatch, tmp_path):
    monkeypatch.setenv("REOS_SENTINEL_CASSETTE_DIR", str(tmp_path))
    upstream = _StubUpstream()
    fetcher = CachedSentinel2Fetcher(upstream=upstream)
    # Drop a malformed JSON at the key the fetcher would compute
    key = _cache_key(2.0, 21.07366)
    (tmp_path / f"{key}.json").write_text("not valid json {", encoding="utf-8")
    img = fetcher.fetch(lat=2.0, lon=21.07366, candidate_id="c-1")
    assert img is None
    assert len(upstream.calls) == 0


# ── Fetcher name + cassette_mode property ──────────────────────────────────


def test_fetcher_exposes_required_protocol_attributes(monkeypatch, tmp_path):
    monkeypatch.delenv("REOS_SENTINEL_CASSETTE_DIR", raising=False)
    fetcher = CachedSentinel2Fetcher(upstream=_StubUpstream(), cache_dir=tmp_path)
    assert fetcher.name == "sentinel2_cached"
    assert hasattr(fetcher, "fetch")
    assert fetcher.cassette_mode is False
