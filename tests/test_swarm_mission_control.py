"""M5 tests — Mission Control telemetry aggregator + endpoint."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from src.runtime.llm_telemetry import record_llm_call, reset_llm_metrics
from src.runtime.swarm.budget import BudgetGovernor
from src.runtime.swarm.config import SwarmConfig, SwarmMode
from src.runtime.swarm.mission_control import swarm_telemetry


@pytest.fixture(autouse=True)
def _clean():
    reset_llm_metrics()
    yield
    reset_llm_metrics()


def _cfg(tmp_path: Path, **overrides) -> SwarmConfig:
    base = SwarmConfig(
        enabled=True,
        mode=SwarmMode.SHADOW,
        asset_classes=("industrial_land", "commercial_land"),
        country_iso2="MY",
        runtime_dir=tmp_path,
        daily_budget_units=10.0,
        daily_budget_usd=5.0,
    )
    return replace(base, **overrides)


def _write_cycle(cfg: SwarmConfig, cycle: dict) -> None:
    path = cfg.telemetry_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(cycle) + "\n")


def test_telemetry_empty_sources_are_zeroed(tmp_path):
    payload = swarm_telemetry(config=_cfg(tmp_path))
    assert set(payload) >= {
        "posture",
        "spend",
        "modelMix",
        "byRole",
        "byRegion",
        "throughput",
        "agentTree",
    }
    assert payload["posture"]["mode"] == "shadow"
    assert payload["spend"]["units"]["ceiling"] == 10.0
    assert payload["spend"]["usd"]["ceiling"] == 5.0
    assert payload["modelMix"] == []
    assert payload["throughput"]["cycleCount"] == 0
    assert payload["agentTree"]["regions"] == []


def test_model_mix_from_llm_telemetry(tmp_path):
    record_llm_call(
        provider="deepseek",
        model="deepseek-chat",
        role="qualify",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        latency_ms=10.0,
        ok=True,
    )
    record_llm_call(
        provider="claude",
        model="claude-opus-4-8",
        role="debate",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        latency_ms=10.0,
        ok=True,
    )
    payload = swarm_telemetry(config=_cfg(tmp_path))
    mix = {m["provider"]: m for m in payload["modelMix"]}
    assert set(mix) == {"deepseek", "claude"}
    # claude is far costlier → sorted first + larger cost share
    assert payload["modelMix"][0]["provider"] == "claude"
    assert mix["claude"]["costUsd"] > mix["deepseek"]["costUsd"]
    assert 0.0 < mix["deepseek"]["callShare"] <= 1.0
    assert "qualify" in payload["byRole"]


def test_agent_tree_shapes_latest_cycle(tmp_path):
    cfg = _cfg(tmp_path)
    _write_cycle(
        cfg,
        {
            "cycleId": "c1",
            "mode": "shadow",
            "startedAt": "2026-06-05T00:00:00Z",
            "reports": [
                {
                    "regionLabel": "asia/8a1",
                    "assetClass": "industrial_land",
                    "action": "planned",
                    "specialist": "LandValuationSpecialist",
                    "estimatedCostUnits": 4.0,
                    "subAgents": [{"role": "discover", "provider": "deepseek"}],
                },
                {
                    "regionLabel": "asia/8a1",
                    "assetClass": "commercial_land",
                    "action": "planned",
                    "subAgents": [],
                },
                {"regionLabel": "europe/8b2", "assetClass": "industrial_land", "action": "planned"},
            ],
        },
    )
    payload = swarm_telemetry(config=cfg)
    tree = payload["agentTree"]
    assert tree["cycleId"] == "c1"
    regions = {r["regionLabel"]: r for r in tree["regions"]}
    assert set(regions) == {"asia/8a1", "europe/8b2"}
    assert len(regions["asia/8a1"]["desks"]) == 2
    assert regions["asia/8a1"]["desks"][0]["subAgents"][0]["role"] == "discover"
    # throughput derived from the cycle
    tp = payload["throughput"]
    assert tp["cycleCount"] == 1
    assert tp["regionsCovered"] == 2
    assert set(tp["continentsCovered"]) == {"asia", "europe"}
    assert tp["desksRun"] == 3


def test_kill_switch_surfaced(tmp_path):
    cfg = _cfg(tmp_path, daily_budget_usd=1.0)
    budget = BudgetGovernor(
        daily_ceiling_units=cfg.daily_budget_units,
        state_dir=cfg.budget_dir,
        daily_usd_ceiling=1.0,
    )
    budget.record_usd(1.5, provider="google")  # over the $1 ceiling
    payload = swarm_telemetry(config=cfg)
    assert payload["spend"]["killSwitchTripped"] is True
    assert payload["spend"]["usd"]["spent"] >= 1.5


def test_endpoint_returns_payload():
    from fastapi.testclient import TestClient

    from src.api.app import app

    client = TestClient(app)
    resp = client.get("/api/v1/swarm/telemetry")
    assert resp.status_code == 200
    body = resp.json()
    assert {"posture", "spend", "modelMix", "throughput", "agentTree"} <= set(body)
