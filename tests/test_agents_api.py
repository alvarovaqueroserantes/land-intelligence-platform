"""PR3 — developer Agent Console API (`/api/v1/assistant/agents`).

Locks: the hierarchy + per-agent prompt/tools/models are exposed; pinning a model
persists + reflects in the effective model; 'auto' / DELETE clear it; invalid
agent/model are rejected; the models endpoint excludes Fable.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.agent_registry_service import (
    agents_overview,
    clear_agent_model,
    set_agent_model,
)


@pytest.fixture(autouse=True)
def iso_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("REOS_AGENT_OVERRIDES_PATH", str(tmp_path / "ov.json"))


@pytest.fixture
def client():
    from src.api.app import app

    return TestClient(app)


# ── service ──────────────────────────────────────────────────────────────────
def test_overview_exposes_hierarchy_prompts_tools() -> None:
    ov = agents_overview()
    assert ov["master"]["systemPrompt"]
    assert {w["name"] for w in ov["workflows"]} == {
        "knowledge_discovery", "market_research", "techno_economic", "synthesis_reporting",
    }
    agent = next(a for w in ov["workflows"] for a in w["agents"] if a["name"] == "kg_search_analyst")
    assert agent["systemPrompt"] and agent["tools"] and agent["effectiveModel"] == "deepseek-v4-pro"
    assert "claude-fable-5" not in ov["availableModels"]


def test_set_model_persists_and_reflects() -> None:
    res = set_agent_model("kg_search_analyst", "claude-opus-4-8")
    assert res["ok"] and res["agent"]["override"] == "claude-opus-4-8"
    assert res["agent"]["effectiveModel"] == "claude-opus-4-8"
    # reflected in the overview
    agent = next(a for w in agents_overview()["workflows"] for a in w["agents"] if a["name"] == "kg_search_analyst")
    assert agent["override"] == "claude-opus-4-8"


def test_auto_and_clear_reset_to_dynamic() -> None:
    set_agent_model("financial_analyst", "claude-opus-4-8")
    assert set_agent_model("financial_analyst", "auto")["agent"]["override"] is None
    set_agent_model("financial_analyst", "claude-opus-4-8")
    assert clear_agent_model("financial_analyst")["agent"]["override"] is None


def test_invalid_agent_and_model_rejected() -> None:
    assert set_agent_model("nope", "claude-opus-4-8")["ok"] is False
    assert set_agent_model("kg_search_analyst", "gpt-4")["ok"] is False


# ── routes ───────────────────────────────────────────────────────────────────
def test_routes_overview_models_patch_delete(client) -> None:
    r = client.get("/api/v1/assistant/agents")
    assert r.status_code == 200 and len(r.json()["workflows"]) == 4

    m = client.get("/api/v1/assistant/agents/models")
    assert m.status_code == 200 and "deepseek-v4-pro" in m.json()["models"]

    patch = client.patch("/api/v1/assistant/agents/report_writer", json={"model": "deepseek-v4-pro"})
    assert patch.status_code == 200 and patch.json()["agent"]["override"] == "deepseek-v4-pro"

    bad = client.patch("/api/v1/assistant/agents/report_writer", json={"model": "gpt-4"})
    assert bad.status_code == 400

    deleted = client.delete("/api/v1/assistant/agents/report_writer")
    assert deleted.status_code == 200 and deleted.json()["agent"]["override"] is None


def test_status_exposes_swarm_summary(client) -> None:
    cap = client.get("/api/v1/assistant/status").json()["capabilities"]
    assert cap["swarm"]["agentCount"] == 12
    assert len(cap["swarm"]["workflows"]) == 4
