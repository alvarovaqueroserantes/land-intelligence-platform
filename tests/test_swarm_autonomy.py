"""Autonomy controls — max-time / unlimited / stop-when-exhausted.

Hermetic (no network, no spend). Guards the Map-tab "run duration" feature end to
end at the backend contract level:
  * `stop_when_exhausted` stops the daemon cleanly after N consecutive cycles that
    found no new cells/candidates (the "run until no more data" mode).
  * a max-time guardrail still fires independently (whichever comes first).
  * `_compose_env` threads the choice into the daemon env, and `hours=0` composes
    an unbounded run.
"""
from __future__ import annotations

from types import SimpleNamespace

from src.runtime.swarm.conductor import _cycle_found_nothing, run_daemon


def _cycle(*, cells: int, candidates: int = 0):
    """A minimal SwarmCycleReport-shaped stub for the daemon loop."""
    reports = [SimpleNamespace(candidates_discovered=candidates)] if cells else []
    return SimpleNamespace(cells_total=cells, reports=reports)


class _StubConductor:
    """Yields a scripted sequence of cycles; records how many were run."""

    def __init__(self, cycles):
        self._cycles = list(cycles)
        self.runs = 0

    def run_cycle(self):
        c = self._cycles[min(self.runs, len(self._cycles) - 1)]
        self.runs += 1
        return c


# ── exhaustion signal ─────────────────────────────────────────────────────────
def test_cycle_found_nothing_signal() -> None:
    assert _cycle_found_nothing(_cycle(cells=0)) is True                    # walk exhausted
    assert _cycle_found_nothing(_cycle(cells=4, candidates=0)) is True      # ran, found nothing
    assert _cycle_found_nothing(_cycle(cells=4, candidates=7)) is False     # productive


# ── stop_when_exhausted ─────────────────────────────────────────────────────────
def test_daemon_stops_after_consecutive_empty_cycles(monkeypatch) -> None:
    import src.runtime.swarm.conductor as cond

    monkeypatch.setattr(cond, "_emit_session_heartbeat", lambda *_: None)
    monkeypatch.setattr(cond, "_format_summary", lambda c: "cycle")
    # productive, then two empty → should stop after the 2nd empty (patience=2).
    stub = _StubConductor([_cycle(cells=4, candidates=5), _cycle(cells=0), _cycle(cells=0), _cycle(cells=0)])
    rc = run_daemon(
        stub, interval_seconds=0.0, stop_when_exhausted=True, max_empty_cycles=2,
        sleep_fn=lambda *_: None,
    )
    assert rc == 0
    assert stub.runs == 3  # cycle1 (productive) + 2 empty → stop; never reaches cycle4


def test_empty_streak_resets_on_productive_cycle(monkeypatch) -> None:
    import src.runtime.swarm.conductor as cond

    monkeypatch.setattr(cond, "_emit_session_heartbeat", lambda *_: None)
    monkeypatch.setattr(cond, "_format_summary", lambda c: "cycle")
    # empty, productive (resets streak), empty, empty → stop on the 4th.
    stub = _StubConductor([_cycle(cells=0), _cycle(cells=4, candidates=3), _cycle(cells=0), _cycle(cells=0), _cycle(cells=0)])
    run_daemon(
        stub, interval_seconds=0.0, stop_when_exhausted=True, max_empty_cycles=2,
        sleep_fn=lambda *_: None,
    )
    assert stub.runs == 4  # empty(1) → productive(reset) → empty(1) → empty(2) → stop


def test_daemon_does_not_stop_on_empty_when_flag_off(monkeypatch) -> None:
    import src.runtime.swarm.conductor as cond

    monkeypatch.setattr(cond, "_emit_session_heartbeat", lambda *_: None)
    monkeypatch.setattr(cond, "_format_summary", lambda c: "cycle")
    # All empty, but stop_when_exhausted=False → only max_cycles stops it.
    stub = _StubConductor([_cycle(cells=0)])
    run_daemon(
        stub, interval_seconds=0.0, stop_when_exhausted=False, max_cycles=5,
        sleep_fn=lambda *_: None,
    )
    assert stub.runs == 5  # ran to max_cycles, ignored exhaustion


def test_max_time_still_wins_independently(monkeypatch) -> None:
    import src.runtime.swarm.conductor as cond

    monkeypatch.setattr(cond, "_emit_session_heartbeat", lambda *_: None)
    monkeypatch.setattr(cond, "_format_summary", lambda c: "cycle")
    # A fake clock that jumps past the runtime cap on the 2nd check.
    ticks = iter([0.0, 0.0, 100.0, 100.0, 100.0])
    stub = _StubConductor([_cycle(cells=4, candidates=9)])  # always productive
    run_daemon(
        stub, interval_seconds=0.0, max_runtime_seconds=50.0, stop_when_exhausted=True,
        sleep_fn=lambda *_: None, clock=lambda: next(ticks),
    )
    assert stub.runs == 1  # time cap fired before exhaustion despite productive cycles


# ── env composition ─────────────────────────────────────────────────────────
def test_compose_env_threads_autonomy(monkeypatch, tmp_path) -> None:
    from src.api import swarm_service as svc

    monkeypatch.setattr(svc, "_shared_env", lambda **_: {})
    env = svc._compose_env(
        countries=["MY", "SG"], provider="deepseek", geo_provider="google",
        web_search_providers=["serper", "brave"], mode="live", hours=0,
        stop_when_exhausted=True,
    )
    assert env["REOS_SWARM_STOP_WHEN_EXHAUSTED"] == "1"
    assert env["REOS_SWARM_MAX_RUNTIME_HOURS"] == "0"  # 0 = unlimited
    assert env["REOS_LANDINTEL_LLM_PROVIDER"] == "deepseek"
    assert env["REOS_SWARM_LAND_FILTER"] == "google"


def test_compose_env_exhaustion_off_by_default(monkeypatch) -> None:
    from src.api import swarm_service as svc

    monkeypatch.setattr(svc, "_shared_env", lambda **_: {})
    env = svc._compose_env(
        countries=["MY"], provider="deepseek", geo_provider="free",
        web_search_providers=["serper"], mode="live", hours=12,
    )
    assert env["REOS_SWARM_STOP_WHEN_EXHAUSTED"] == "0"


# ── depth (resolution) + money-fuse controls (PR-A) ───────────────────────────
def test_compose_env_threads_depth_and_cap(monkeypatch) -> None:
    from src.api import swarm_service as svc

    monkeypatch.setattr(svc, "_shared_env", lambda **_: {})
    env = svc._compose_env(
        countries=["MY", "SG"], provider="deepseek", geo_provider="google",
        web_search_providers=["serper", "brave"], mode="live", hours=0,
        region_resolution=4, usd_ceiling=100.0,
    )
    assert env["REOS_SWARM_REGION_RESOLUTION"] == "4"    # Deep
    assert env["REOS_SWARM_DAILY_USD_CEILING"] == "100.0"  # money fuse


def test_compose_env_depth_and_cap_defaults(monkeypatch) -> None:
    from src.api import swarm_service as svc

    monkeypatch.setattr(svc, "_shared_env", lambda **_: {})
    env = svc._compose_env(
        countries=["MY"], provider="deepseek", geo_provider="free",
        web_search_providers=["serper"], mode="live", hours=12,
    )
    assert env["REOS_SWARM_REGION_RESOLUTION"] == "2"     # coarse default
    assert env["REOS_SWARM_DAILY_USD_CEILING"] == "50.0"  # protective default fuse
