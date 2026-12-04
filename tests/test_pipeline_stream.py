"""Step 16 (Roadmap 5.1) — pipeline status SSE stream tests.

Validates that the new `GET /api/v1/pipeline/stream` endpoint:
  • Emits a `status` event on connect with the current snapshot.
  • Emits a fresh `status` event when the (state, stage, progress)
    triple changes.
  • De-dupes consecutive identical snapshots.
  • Closes the stream after a terminal state ("idle" / "completed" /
    "failed" / "cancelled"), preceded by a `complete` sentinel event.
  • Leaves the legacy polling endpoint untouched.
"""
from __future__ import annotations

import json
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from src.api import app as api_app_module


client = TestClient(api_app_module.app)


def _parse_sse_stream(raw: bytes | str) -> list[dict[str, str]]:
    """Parse a captured SSE payload into a list of ``{event, data}`` dicts.

    `sse-starlette` separates frames with ``\\r\\n\\r\\n`` and writes the
    event name on its own ``event:`` line, the JSON body on a ``data:``
    line. We tolerate either CRLF or LF separators because some httpx
    versions normalise line endings.
    """
    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    text = text.replace("\r\n", "\n")
    frames: list[dict[str, str]] = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        record: dict[str, str] = {}
        for line in block.split("\n"):
            if line.startswith("event:"):
                record["event"] = line[len("event:") :].strip()
            elif line.startswith("data:"):
                record["data"] = line[len("data:") :].strip()
        if record:
            frames.append(record)
    return frames


@pytest.fixture
def fast_stream_timing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tighten the poll interval so the test completes in milliseconds.

    The production default is 1.0s — fine for a real dashboard but
    pathological for a unit test. We also shrink the heartbeat cadence
    so we can observe heartbeat emission inside a short window.
    """
    monkeypatch.setattr(api_app_module, "_PIPELINE_STREAM_POLL_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(api_app_module, "_PIPELINE_STREAM_HEARTBEAT_EVERY", 1000)  # disable heartbeats during fast tests
    monkeypatch.setattr(api_app_module, "_PIPELINE_STREAM_MAX_DURATION_SECONDS", 5.0)


def test_pipeline_stream_emits_initial_snapshot_then_completes(
    monkeypatch: pytest.MonkeyPatch, fast_stream_timing: None,
) -> None:
    """A pipeline that is already in a terminal state on connect must
    emit one ``status`` event (the initial snapshot) followed by the
    ``complete`` sentinel, then close."""
    monkeypatch.setattr(
        api_app_module,
        "get_pipeline_status",
        lambda city_slug: {"state": "completed", "stage": "Done", "progress": 100},
    )

    with client.stream("GET", "/api/v1/pipeline/stream") as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        body = resp.read()

    frames = _parse_sse_stream(body)
    event_names = [f.get("event") for f in frames]
    assert event_names[0] == "status", f"first frame was {event_names[0]!r}"
    assert "complete" in event_names

    status_frame = next(f for f in frames if f.get("event") == "status")
    payload = json.loads(status_frame["data"])
    assert payload == {"state": "completed", "stage": "Done", "progress": 100}


def test_pipeline_stream_emits_on_state_change(
    monkeypatch: pytest.MonkeyPatch, fast_stream_timing: None,
) -> None:
    """When the underlying status changes mid-stream, the endpoint must
    emit a new ``status`` event. Use a stateful fake that flips after
    a few polls."""
    states: Iterator[dict[str, object]] = iter(
        [
            {"state": "running", "stage": "Stage A", "progress": 10},
            {"state": "running", "stage": "Stage A", "progress": 10},  # dedup
            {"state": "running", "stage": "Stage B", "progress": 40},  # change
            {"state": "completed", "stage": "Done", "progress": 100},   # terminal
        ]
    )
    fallback = {"state": "completed", "stage": "Done", "progress": 100}

    def fake_status(city_slug: str) -> dict[str, object]:
        try:
            return next(states)
        except StopIteration:
            return fallback

    monkeypatch.setattr(api_app_module, "get_pipeline_status", fake_status)

    with client.stream("GET", "/api/v1/pipeline/stream") as resp:
        assert resp.status_code == 200
        body = resp.read()

    frames = _parse_sse_stream(body)
    status_payloads = [json.loads(f["data"]) for f in frames if f.get("event") == "status"]
    stages = [p.get("stage") for p in status_payloads]

    # Initial snapshot (Stage A) → de-dup → Stage B → Done; the duplicate
    # "Stage A" poll must NOT emit a second event.
    assert stages.count("Stage A") == 1, f"de-dup failed: {stages}"
    assert "Stage B" in stages
    assert "Done" in stages
    # And the stream must terminate with a `complete` sentinel.
    assert any(f.get("event") == "complete" for f in frames)


def test_pipeline_stream_recovers_from_disk_errors(
    monkeypatch: pytest.MonkeyPatch, fast_stream_timing: None,
) -> None:
    """If `get_pipeline_status` throws (e.g. transient I/O error), the
    endpoint must not crash — it should emit an error-state frame and
    keep going. The next successful poll then drives normal events.

    Because the error frame has state="error" (not a terminal state),
    the stream stays open until the next successful poll returns a
    terminal state."""
    poll_counter = {"n": 0}

    def fake_status(city_slug: str) -> dict[str, object]:
        poll_counter["n"] += 1
        if poll_counter["n"] == 1:
            raise OSError("transient disk read failure")
        return {"state": "completed", "stage": "Done", "progress": 100}

    monkeypatch.setattr(api_app_module, "get_pipeline_status", fake_status)

    with client.stream("GET", "/api/v1/pipeline/stream") as resp:
        assert resp.status_code == 200
        body = resp.read()

    frames = _parse_sse_stream(body)
    status_payloads = [json.loads(f["data"]) for f in frames if f.get("event") == "status"]
    states = [p.get("state") for p in status_payloads]
    assert "error" in states, f"expected error snapshot, got {states}"
    assert "completed" in states, f"expected recovery snapshot, got {states}"


def test_pipeline_status_endpoint_still_works(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression guard: Step 16 is pure-additive. The legacy polling
    endpoint must keep responding so older clients and the polling
    fallback path keep working."""
    monkeypatch.setattr(
        api_app_module,
        "get_pipeline_status",
        lambda city_slug: {"state": "running", "stage": "ALNS Optimisation", "progress": 55},
    )

    resp = client.get("/api/v1/pipeline/status")
    assert resp.status_code == 200
    body = resp.json()
    assert body["state"] == "running"
    assert body["stage"] == "ALNS Optimisation"
    assert body["progress"] == 55


def test_snapshot_dedup_key_excludes_irrelevant_fields() -> None:
    """The de-dup tuple must only consider (state, stage, progress).
    Other future fields tacked onto the status payload must not cause
    spurious re-emits."""
    a = {"state": "running", "stage": "X", "progress": 25, "extra": "noise"}
    b = {"state": "running", "stage": "X", "progress": 25, "extra": "different"}
    c = {"state": "running", "stage": "X", "progress": 30, "extra": "noise"}
    assert api_app_module._pipeline_snapshot_key(a) == api_app_module._pipeline_snapshot_key(b)
    assert api_app_module._pipeline_snapshot_key(a) != api_app_module._pipeline_snapshot_key(c)


def test_terminal_states_match_documented_set() -> None:
    """Public contract: the stream closes on idle / completed / failed
    / cancelled. The documented frontend hook also keys off these
    strings, so they have to stay synchronised."""
    assert api_app_module._PIPELINE_TERMINAL_STATES == {
        "idle",
        "completed",
        "failed",
        "cancelled",
    }
