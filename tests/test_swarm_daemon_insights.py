"""P5 daemon + learning-loop telemetry + P4 insights reader.

Hermetic: no real sleep (injected `sleep_fn`), no network, no spend; all state
under `tmp_path`.
"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

from src.runtime.swarm.conductor import SwarmConductor, run_daemon
from src.runtime.swarm.config import SwarmConfig, SwarmMode
from src.runtime.swarm.insights import read_recent_cycles, swarm_insights


class _StubKG:
    def get_hints_for_geography(self, *, country_iso2=None, asset_class=None):
        return [SimpleNamespace(canonical_name="Known Entity")]


def _cfg(tmp_path, **overrides) -> SwarmConfig:
    base = SwarmConfig(
        enabled=True,
        mode=SwarmMode.SHADOW,
        asset_classes=("industrial_land",),
        country_iso2="MY",
        languages=("en",),
        daily_budget_units=0.0,
        runtime_dir=tmp_path,
    )
    return replace(base, **overrides)


# ── daemon loop ─────────────────────────────────────────────────────────────


def test_run_daemon_loops_n_cycles_without_real_sleep(tmp_path):
    cfg = _cfg(tmp_path)
    conductor = SwarmConductor(cfg, kg_store=_StubKG())
    sleeps: list[float] = []
    rc = run_daemon(
        conductor, interval_seconds=0.0, max_cycles=3, sleep_fn=lambda s: sleeps.append(s)
    )
    assert rc == 0
    assert len(sleeps) == 2  # sleeps BETWEEN cycles, not after the last
    lines = cfg.telemetry_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3  # one telemetry line per cycle


# ── learning-loop telemetry ─────────────────────────────────────────────────


def test_cycle_surfaces_lessons_count(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.agentic_layer.services.reflexion_writeback.lessons_for_country",
        lambda iso: [{"x": 1}, {"x": 2}, {"x": 3}],
    )
    conductor = SwarmConductor(_cfg(tmp_path, ingest_lessons=True), kg_store=_StubKG())
    assert conductor.run_cycle().lessons_ingested == 3


def test_cycle_lessons_disabled(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.agentic_layer.services.reflexion_writeback.lessons_for_country",
        lambda iso: [{"x": 1}],
    )
    conductor = SwarmConductor(_cfg(tmp_path, ingest_lessons=False), kg_store=_StubKG())
    assert conductor.run_cycle().lessons_ingested == 0


def test_cycle_gatv2_version_default_none_and_resilient(tmp_path):
    # No model registry on disk → None, never crashes.
    conductor = SwarmConductor(_cfg(tmp_path), kg_store=_StubKG())
    assert conductor.run_cycle().active_gatv2_version is None


def test_cycle_surfaces_gatv2_version_when_present(tmp_path, monkeypatch):
    conductor = SwarmConductor(_cfg(tmp_path), kg_store=_StubKG())
    monkeypatch.setattr(conductor, "_active_gatv2_version", lambda: "v_20260604T000000Z")
    assert conductor.run_cycle().active_gatv2_version == "v_20260604T000000Z"


# ── P4 insights reader ─────────────────────────────────────────────────────────


def test_read_recent_cycles_newest_first_limit_and_resilience(tmp_path):
    path = tmp_path / "swarm.jsonl"
    path.write_text(
        "\n".join(json.dumps({"cycleId": f"c{i}"}) for i in range(5)) + "\n", encoding="utf-8"
    )
    rows = read_recent_cycles(path, limit=3)
    assert [r["cycleId"] for r in rows] == ["c4", "c3", "c2"]  # newest first, capped
    # missing file
    assert read_recent_cycles(tmp_path / "missing.jsonl") == []
    # corrupt line is skipped, not fatal
    path.write_text('{"cycleId":"ok"}\nNOT JSON\n', encoding="utf-8")
    assert [r["cycleId"] for r in read_recent_cycles(path)] == ["ok"]


def test_swarm_insights_payload_shape_when_empty(tmp_path):
    cfg = _cfg(tmp_path, enabled=False, asset_classes=("industrial_land", "commercial_land"))
    out = swarm_insights(config=cfg)
    assert out["enabled"] is False
    assert out["mode"] == "shadow"
    assert out["assetClasses"] == ["industrial_land", "commercial_land"]
    assert out["cycles"] == []
    assert out["latest"] is None
    assert out["cycleCount"] == 0


def test_swarm_insights_reads_cycles_after_run(tmp_path):
    cfg = _cfg(tmp_path, asset_classes=("industrial_land",))
    SwarmConductor(cfg, kg_store=_StubKG()).run_cycle()
    out = swarm_insights(config=cfg)
    assert out["cycleCount"] == 1
    assert out["latest"]["reports"][0]["assetClass"] == "industrial_land"
    assert "lessonsIngested" in out["latest"]
