"""Phase 9 (G-15) — StreamingWriter unit tests + Phase-0 Cognitive Circuit
Breaker preservation test.

The Phase-9 contract:
  • NDJSON sidecar at `04_agentic/maps_candidate_registry.ndjson`
  • Append-only, thread-safe, never raises on append failure.
  • Terminal `stream_finalized` event with `count` + `status`.
  • The canonical `maps_candidate_registry.json` is unaffected by streaming;
    the Cognitive Circuit Breaker still gates ALNS on the canonical file's
    `status: "completed"` sentinel.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-15.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from src.agentic_layer.services.streaming_writer import (
    ALL_EVENT_TYPES,
    EVENT_CANDIDATE,
    EVENT_FINALIZED,
    EVENT_OPEN,
    StreamingWriter,
    candidate_events,
    is_finalized,
    read_ndjson_events,
)


def _writer(tmp_path: Path) -> StreamingWriter:
    return StreamingWriter(
        path=tmp_path / "04_agentic" / "maps_candidate_registry.ndjson",
        run_ref="test-run",
    )


def _candidate(idx: int = 0) -> dict[str, Any]:
    return {
        "candidate_id": f"C{idx}",
        "company_name": f"Test {idx}",
        "lat": 1.8 + idx * 0.001,
        "lon": 20.65958 + idx * 0.001,
        "category": "industrial_land",
        "priority_score": 0.7,
    }


# ---------------------------------------------------------------------------
# Construction + lifecycle
# ---------------------------------------------------------------------------


def test_writer_creates_directory_and_emits_open_event(tmp_path: Path) -> None:
    writer = _writer(tmp_path)
    assert writer.path.exists()
    assert writer.path.parent.is_dir()
    events = read_ndjson_events(writer.path)
    assert events[0]["event"] == EVENT_OPEN
    assert events[0]["run_ref"] == "test-run"
    writer.finalize()


def test_writer_appends_one_candidate_per_call(tmp_path: Path) -> None:
    writer = _writer(tmp_path)
    writer.append_candidate(_candidate(0))
    writer.append_candidate(_candidate(1))
    writer.append_candidate(_candidate(2))
    writer.finalize()
    events = candidate_events(writer.path)
    assert len(events) == 3
    assert [ev["candidate"]["candidate_id"] for ev in events] == ["C0", "C1", "C2"]
    assert [ev["sequence"] for ev in events] == [0, 1, 2]


def test_writer_finalize_emits_terminal_event(tmp_path: Path) -> None:
    writer = _writer(tmp_path)
    writer.append_candidate(_candidate(0))
    writer.finalize(status="completed")
    assert is_finalized(writer.path) is True
    events = read_ndjson_events(writer.path)
    terminal = events[-1]
    assert terminal["event"] == EVENT_FINALIZED
    assert terminal["status"] == "completed"
    assert terminal["count"] == 1


def test_writer_finalize_is_idempotent(tmp_path: Path) -> None:
    writer = _writer(tmp_path)
    writer.finalize()
    # Second finalize should be a no-op, not raise.
    writer.finalize()
    assert writer.closed is True


def test_writer_append_after_close_is_a_noop(tmp_path: Path) -> None:
    writer = _writer(tmp_path)
    writer.finalize()
    writer.append_candidate(_candidate(0))  # must not raise
    # No additional candidate event landed.
    assert not candidate_events(writer.path)


def test_writer_emit_error_records_event(tmp_path: Path) -> None:
    writer = _writer(tmp_path)
    writer.emit_error(reason="provider_timeout")
    writer.finalize()
    events = read_ndjson_events(writer.path)
    error_events = [ev for ev in events if ev.get("event") == "stream_error"]
    assert len(error_events) == 1
    assert "provider_timeout" in error_events[0].get("reason", "")


# ---------------------------------------------------------------------------
# Defensive paths
# ---------------------------------------------------------------------------


def test_writer_truncates_partial_file_from_prior_run(tmp_path: Path) -> None:
    """The NDJSON is per-sweep, never accumulated. A prior partial file from
    an aborted run must be truncated, not appended to."""
    sidecar = tmp_path / "04_agentic" / "maps_candidate_registry.ndjson"
    sidecar.parent.mkdir(parents=True)
    sidecar.write_text('{"event": "stale-from-prior-run"}\n', encoding="utf-8")

    writer = _writer(tmp_path)
    writer.finalize()
    events = read_ndjson_events(writer.path)
    assert all(ev.get("event") != "stale-from-prior-run" for ev in events)


def test_read_ndjson_events_handles_missing_file(tmp_path: Path) -> None:
    assert read_ndjson_events(tmp_path / "nope.ndjson") == []


def test_read_ndjson_events_recovers_from_corrupt_lines(tmp_path: Path) -> None:
    sidecar = tmp_path / "corrupt.ndjson"
    sidecar.write_text(
        '{"event": "stream_open"}\n'
        "not-json\n"
        '{"event": "candidate", "sequence": 0, "candidate": {}}\n',
        encoding="utf-8",
    )
    events = read_ndjson_events(sidecar)
    assert len(events) == 3
    assert events[1]["event"] == "stream_error"


def test_writer_handles_unserializable_field_via_default_str(tmp_path: Path) -> None:
    """`datetime` and other non-JSON-native types must round-trip via `default=str`."""
    from datetime import datetime, UTC as _UTC

    writer = _writer(tmp_path)
    writer.append_candidate(
        {
            "candidate_id": "C-time",
            "company_name": "Foo",
            "captured_at": datetime.now(_UTC),
        }
    )
    writer.finalize()
    events = candidate_events(writer.path)
    assert events[0]["candidate"]["candidate_id"] == "C-time"
    assert isinstance(events[0]["candidate"]["captured_at"], str)


# ---------------------------------------------------------------------------
# Thread safety
# ---------------------------------------------------------------------------


def test_writer_is_thread_safe(tmp_path: Path) -> None:
    writer = _writer(tmp_path)
    n_threads = 8
    candidates_per_thread = 20

    def _produce(start: int) -> None:
        for i in range(candidates_per_thread):
            writer.append_candidate(_candidate(start * 100 + i))

    threads = [threading.Thread(target=_produce, args=(t,)) for t in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    writer.finalize()

    events = candidate_events(writer.path)
    assert len(events) == n_threads * candidates_per_thread
    # Sequence numbers form a contiguous 0..N-1 range (no holes, no duplicates).
    sequences = sorted(ev["sequence"] for ev in events)
    assert sequences == list(range(n_threads * candidates_per_thread))


# ---------------------------------------------------------------------------
# All documented event types are exported
# ---------------------------------------------------------------------------


def test_all_documented_event_types_exported() -> None:
    assert set(ALL_EVENT_TYPES) == {
        "stream_open",
        "candidate",
        "stream_finalized",
        "stream_error",
    }


# ---------------------------------------------------------------------------
# RegistryBuilder facade integration
# ---------------------------------------------------------------------------


def test_registry_builder_open_close_round_trip(tmp_path: Path) -> None:
    from src.agentic_layer.services.registry_builder import RegistryBuilder

    class _FakeAgent:
        pass

    builder = RegistryBuilder(agent=_FakeAgent())
    writer = builder.open_stream(run_dir=tmp_path, run_ref="rb-test")
    assert writer is builder.current_stream
    builder.stream_candidate(_candidate(0))
    builder.stream_candidate(_candidate(1))
    count = builder.finalize_stream(status="completed")
    assert count == 2

    events = RegistryBuilder.read_stream_events(tmp_path)
    assert any(ev.get("event") == "stream_finalized" for ev in events)
    assert RegistryBuilder.stream_is_finalized(tmp_path) is True
    assert len(RegistryBuilder.stream_candidate_events(tmp_path)) == 2


def test_registry_builder_reopen_aborts_previous_stream(tmp_path: Path) -> None:
    """Defensive: opening a second stream while one is live aborts the first."""
    from src.agentic_layer.services.registry_builder import RegistryBuilder

    class _FakeAgent:
        pass

    builder = RegistryBuilder(agent=_FakeAgent())
    builder.open_stream(run_dir=tmp_path, run_ref="rb-1")
    builder.stream_candidate(_candidate(0))
    # Simulate restart — open a fresh stream at the same path.
    builder.open_stream(run_dir=tmp_path, run_ref="rb-2")
    builder.stream_candidate(_candidate(0))
    builder.finalize_stream()
    # Fresh stream truncated the file; only the second run's open event
    # plus its candidate + finalize remain.
    events = RegistryBuilder.read_stream_events(tmp_path)
    open_events = [ev for ev in events if ev.get("event") == "stream_open"]
    assert len(open_events) == 1
    assert open_events[0]["run_ref"] == "rb-2"


def test_registry_builder_stream_noop_when_no_stream_open(tmp_path: Path) -> None:
    """Defensive: `stream_candidate` before `open_stream` is a no-op."""
    from src.agentic_layer.services.registry_builder import RegistryBuilder

    class _FakeAgent:
        pass

    builder = RegistryBuilder(agent=_FakeAgent())
    # Should NOT raise.
    builder.stream_candidate(_candidate(0))
    assert builder.finalize_stream() == 0


# ---------------------------------------------------------------------------
# Cognitive Circuit Breaker preservation
# ---------------------------------------------------------------------------


def test_streaming_does_not_modify_canonical_registry(tmp_path: Path) -> None:
    """Phase-0 invariant: the streaming writer must NEVER touch
    `maps_candidate_registry.json`. ALNS gates on the canonical file's
    `status: "completed"` sentinel — a partial sidecar must not look
    'completed' to the breaker."""
    canonical = tmp_path / "04_agentic" / "maps_candidate_registry.json"
    canonical.parent.mkdir(parents=True)
    canonical.write_text(
        json.dumps({"status": "completed", "schema_version": "2.1.2", "candidates": []}),
        encoding="utf-8",
    )
    pre_bytes = canonical.read_bytes()

    writer = _writer(tmp_path)
    writer.append_candidate(_candidate(0))
    writer.append_candidate(_candidate(1))
    writer.finalize(status="completed")

    post_bytes = canonical.read_bytes()
    assert pre_bytes == post_bytes  # sidecar didn't touch the canonical file


def test_breaker_predicate_unchanged_with_streaming_present(tmp_path: Path) -> None:
    """Even with a fully-finalized streaming sidecar, the Cognitive Circuit
    Breaker continues to evaluate its predicate against the canonical file
    only — Phase-0 contract."""
    from src.agentic_layer.services.registry_builder import RegistryBuilder

    class _FakeAgent:
        pass

    builder = RegistryBuilder(agent=_FakeAgent())
    builder.open_stream(run_dir=tmp_path, run_ref="breaker-test")
    builder.stream_candidate(_candidate(0))
    builder.finalize_stream()

    # Plant a Phase-0-style FAILED canonical registry.
    canonical = tmp_path / "04_agentic" / "maps_candidate_registry.json"
    canonical.write_text(
        json.dumps(
            {
                "status": "failed",
                "cognitive_failure": True,
                "error": "COGNITIVE_API_UNAVAILABLE",
                "candidates": [],
            }
        ),
        encoding="utf-8",
    )

    payload = json.loads(canonical.read_text(encoding="utf-8"))
    # The breaker MUST trip on the canonical, regardless of the sidecar's "finalized" status.
    assert RegistryBuilder.is_failed(payload) is True
    assert RegistryBuilder.stream_is_finalized(tmp_path) is True  # sidecar intact
    # The two facts coexist: sidecar is "finalized" (sweep emitted events),
    # but the canonical says failed → ALNS halts.
