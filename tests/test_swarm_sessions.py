"""Autonomous Land Swarm — run-session ledger (Monitor · History).

Locks the append-only start/stop ledger + the read-time outcome derivation
(status, duration, in-window cycle aggregation, cumulative-USD delta, KG
candidate delta). Uses a stub config pointing at a temp runtime dir so nothing
touches the real `data/runtime/swarm`.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.runtime.swarm import sessions as S


class _Cfg:
    """Minimal SwarmConfig stand-in (only the attrs the module reads)."""

    def __init__(self, runtime_dir: Path) -> None:
        self.runtime_dir = runtime_dir
        self.telemetry_path = runtime_dir / "swarm.jsonl"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def _write_budget(runtime_dir: Path, day: str, spent_usd: float) -> None:
    bdir = runtime_dir / "budget"
    bdir.mkdir(parents=True, exist_ok=True)
    (bdir / f"budget_{day}.json").write_text(
        json.dumps({"day": day, "spent_usd": spent_usd}), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Reader — outcome derivation
# ---------------------------------------------------------------------------


def test_swarm_sessions_derives_stopped_outcome(tmp_path: Path) -> None:
    cfg = _Cfg(tmp_path)
    _write_jsonl(
        cfg.runtime_dir / S.SESSIONS_FILENAME,
        [
            {
                "event": "start", "sessionId": "20260601T100000Z",
                "startedAt": "2026-06-01T10:00:00+00:00",
                "countries": ["MY", "TH"], "provider": "deepseek", "mode": "live",
                "maxHours": 12.0, "daemonPid": 111, "regionsReset": 6,
                "usdAtStart": 10.0, "kgEntitiesAtStart": 1900,
            },
            {
                "event": "stop", "sessionId": "20260601T100000Z",
                "stoppedAt": "2026-06-01T12:00:00+00:00",
                "signalledPids": [111], "usdAtStop": 30.0, "kgEntitiesAtStop": 1950,
            },
        ],
    )
    # Two cycles in-window, one before the run (excluded).
    _write_jsonl(
        cfg.telemetry_path,
        [
            {"startedAt": "2026-06-01T09:00:00+00:00", "desksRun": 9, "cellsTotal": 9},  # before
            {"startedAt": "2026-06-01T10:30:00+00:00", "desksRun": 3, "cellsTotal": 4, "geoEnriched": 2},
            {"startedAt": "2026-06-01T11:30:00+00:00", "desksRun": 2, "cellsTotal": 3, "geoEnriched": 1},
        ],
    )

    out = S.swarm_sessions(config=cfg, daemon_alive=False)
    assert out["count"] == 1
    s = out["sessions"][0]
    assert s["status"] == "stopped"
    assert s["durationSeconds"] == 2 * 3600
    assert s["countries"] == ["MY", "TH"]
    assert s["provider"] == "deepseek"
    assert s["cycles"] == 2  # the 09:00 cycle is outside the window
    assert s["desksRun"] == 5
    assert s["regionsCovered"] == 7
    assert s["geoEnriched"] == 3
    assert s["usdSpent"] == 20.0
    assert s["candidatesDiscovered"] == 50


def test_open_session_running_only_when_daemon_alive(tmp_path: Path) -> None:
    cfg = _Cfg(tmp_path)
    _write_jsonl(
        cfg.runtime_dir / S.SESSIONS_FILENAME,
        [
            {
                "event": "start", "sessionId": "20260601T100000Z",
                "startedAt": "2026-06-01T10:00:00+00:00",
                "countries": ["SG"], "provider": "claude", "mode": "shadow",
                "usdAtStart": 0.0, "kgEntitiesAtStart": 5,
            }
        ],
    )
    _write_jsonl(cfg.telemetry_path, [])
    # No budget files → current cumulative is 0 → usdSpent 0; KG snapshot at read
    # time is best-effort and may be None → candidatesDiscovered None.
    alive = S.swarm_sessions(config=cfg, daemon_alive=True)["sessions"][0]
    assert alive["status"] == "running"
    dead = S.swarm_sessions(config=cfg, daemon_alive=False)["sessions"][0]
    assert dead["status"] == "ended"


def test_swarm_sessions_newest_first_and_limit(tmp_path: Path) -> None:
    cfg = _Cfg(tmp_path)
    rows = []
    for i in range(3):
        rows.append(
            {
                "event": "start", "sessionId": f"s{i}",
                "startedAt": f"2026-06-0{i + 1}T10:00:00+00:00",
                "countries": ["MY"], "provider": "claude", "mode": "live",
                "usdAtStart": 0.0,
            }
        )
        rows.append({"event": "stop", "sessionId": f"s{i}", "stoppedAt": f"2026-06-0{i + 1}T11:00:00+00:00"})
    _write_jsonl(cfg.runtime_dir / S.SESSIONS_FILENAME, rows)
    _write_jsonl(cfg.telemetry_path, [])
    out = S.swarm_sessions(config=cfg, limit=2)
    assert [s["sessionId"] for s in out["sessions"]] == ["s2", "s1"]  # newest first, capped at 2


def test_swarm_sessions_empty_is_safe(tmp_path: Path) -> None:
    out = S.swarm_sessions(config=_Cfg(tmp_path))
    assert out == {"sessions": [], "count": 0}


# ---------------------------------------------------------------------------
# Writer round-trip + open-session resolution
# ---------------------------------------------------------------------------


def test_record_start_stop_roundtrip(tmp_path: Path, monkeypatch) -> None:
    cfg = _Cfg(tmp_path)
    _write_budget(cfg.runtime_dir, "2026-06-01", 10.0)

    monkeypatch.setattr(S, "_kg_entity_count", lambda: 1900)
    S.record_session_start(
        "sessA", countries=["MY"], provider="deepseek", mode="live", hours=6.0,
        daemon_pid=222, regions_reset=3, started_at="2026-06-01T10:00:00+00:00", config=cfg,
    )
    assert S.latest_open_session_id(cfg) == "sessA"

    # Spend grows, KG grows, then stop.
    _write_budget(cfg.runtime_dir, "2026-06-01", 25.0)
    monkeypatch.setattr(S, "_kg_entity_count", lambda: 1937)
    S.record_session_stop("sessA", signalled_pids=[222], stopped_at="2026-06-01T11:00:00+00:00", config=cfg)
    assert S.latest_open_session_id(cfg) is None  # closed

    s = S.swarm_sessions(config=cfg)["sessions"][0]
    assert s["status"] == "stopped"
    assert s["usdSpent"] == 15.0
    assert s["candidatesDiscovered"] == 37
    assert s["maxHours"] == 6.0
    assert s["regionsReset"] == 3
