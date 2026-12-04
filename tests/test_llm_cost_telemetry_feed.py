"""Phase 3 — LLM cost telemetry is fed by the OpenAI/DeepSeek discovery path.

Hermetic (no network). Guards the fix that makes the swarm budget's
``provider="llm"`` ledger carry real dollars. The budget already read
``llm_telemetry.get_llm_metrics_snapshot()["totals"]["cost_usd"]`` each cycle, but
that snapshot stayed ~0 on live runs: structured-output calls (used pervasively by
discovery on DeepSeek) returned a parsed Pydantic model with no usage metadata, so
the higher wrapper's ``extract_usage`` yielded (0,0). Telemetry is now recorded at
the ``_OpenAIChatAdapter._request`` HTTP choke point from the real payload usage,
capturing structured + non-structured calls alike.
"""
from __future__ import annotations

import pytest
from pydantic import BaseModel

import src.agentic_layer.claude_provider as cp
from src.runtime.llm_telemetry import get_llm_metrics_snapshot, reset_llm_metrics


class _Out(BaseModel):
    answer: str


class _Resp:
    status_code = 200

    def json(self) -> dict:
        return {
            "choices": [{"message": {"content": '{"answer": "hi"}'}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
        }


class _Client:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def post(self, *a, **k):
        return _Resp()


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    reset_llm_metrics()
    monkeypatch.setattr(cp, "is_testing_mode", lambda: False)  # use the real HTTP path
    monkeypatch.setattr(cp.httpx, "Client", lambda *a, **k: _Client())
    yield
    reset_llm_metrics()


def _adapter():
    return cp._OpenAIChatAdapter(
        model="deepseek-v4-flash", temperature=0.1, role="extract",
        api_key="x", provider="deepseek",
    )


def test_structured_deepseek_call_records_real_tokens_and_cost() -> None:
    structured = _adapter().with_structured_output(_Out)
    out = structured.invoke([{"role": "user", "content": "hello"}])
    assert out.answer == "hi"

    snap = get_llm_metrics_snapshot()
    assert snap["totals"]["calls"] >= 1
    assert snap["totals"]["input_tokens"] >= 1000
    assert snap["totals"]["output_tokens"] >= 200
    assert snap["totals"]["cost_usd"] > 0  # the budget's provider="llm" now gets real $


def test_non_structured_call_also_records() -> None:
    out = _adapter().invoke([{"role": "user", "content": "hello"}])
    assert "hi" in out.content  # raw content is the JSON string
    assert get_llm_metrics_snapshot()["totals"]["input_tokens"] >= 1000


def test_budget_llm_sync_reflects_recorded_cost(tmp_path) -> None:
    """End-to-end: a recorded LLM cost flows into the budget's usd_by_provider['llm']
    via the conductor's spend-sync path (the ledger the kill-switch reads)."""
    from types import SimpleNamespace

    from src.runtime.swarm.conductor import SwarmConductor
    from src.runtime.swarm.config import SwarmConfig, SwarmMode

    # Hermetic budget ledger; construct FIRST (the conductor snapshots the LLM $
    # baseline at construction), then record cost so the sync sees a positive delta.
    cfg = SwarmConfig(enabled=True, mode=SwarmMode.SHADOW, country_iso2="MY", runtime_dir=tmp_path)
    conductor = SwarmConductor(cfg, kg_store=SimpleNamespace())

    _adapter().with_structured_output(_Out).invoke([{"role": "user", "content": "x"}])
    recorded = get_llm_metrics_snapshot()["totals"]["cost_usd"]
    assert recorded > 0

    conductor._sync_spend_to_budget()
    by_provider = conductor._budget.spent_usd_by_provider()
    assert by_provider.get("llm", 0.0) >= recorded


# ── session heartbeat wiring (run_daemon actually writes heartbeats) ──────────
def test_run_daemon_writes_session_heartbeats(tmp_path, monkeypatch) -> None:
    """The heartbeat mechanism existed but was never called by the daemon loop
    (same dead-wire pattern as the bandit). run_daemon now emits one per cycle."""
    from types import SimpleNamespace

    from src.runtime.swarm import conductor as cond
    from src.runtime.swarm import sessions

    # Point the session ledger at a tmp runtime dir + a known session id.
    cfg = SimpleNamespace(runtime_dir=tmp_path, telemetry_path=tmp_path / "swarm.jsonl")
    monkeypatch.setenv("REOS_SWARM_SESSION_ID", "sess-hb")
    sessions.record_session_start(
        "sess-hb", countries=["MY"], provider="deepseek", mode="live", hours=1.0,
        daemon_pid=1234, regions_reset=0, config=cfg,
    )

    # _emit_session_heartbeat imports record_session_heartbeat from the sessions
    # module at call time, so capturing it there proves the daemon loop fires it.
    captured: list[tuple[str, int]] = []

    def _fake_hb(sid, *, cycle_count=0, config=None):
        captured.append((sid, cycle_count))

    monkeypatch.setattr(sessions, "record_session_heartbeat", _fake_hb)

    # Drive two cycles through run_daemon with a stub conductor + injected sleep.
    stub = SimpleNamespace(run_cycle=lambda: SimpleNamespace())
    monkeypatch.setattr(cond, "_format_summary", lambda c: "cycle")

    cond.run_daemon(stub, interval_seconds=0.0, max_cycles=2, sleep_fn=lambda *_: None)

    # Two cycles → two heartbeats, under the env-provided session id.
    assert captured == [("sess-hb", 1), ("sess-hb", 2)]
