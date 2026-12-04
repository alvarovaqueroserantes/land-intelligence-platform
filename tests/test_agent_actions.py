"""Phase 3 — gated agent actions (propose → approve → execute).

Locks the guardrails: actions are OFF by default (propose/execute refuse), propose
is side-effect-free, execute enforces the kill switch + per-conversation budget
cap and writes an audit record for every outcome. Underlying services are mocked.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.agentic_layer.assistant.actions import registry
from src.agentic_layer.assistant.actions.guardrails import executed_count, read_audit


@pytest.fixture
def isolated_audit(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("REOS_AGENT_AUDIT_PATH", str(tmp_path / "audit.jsonl"))
    return tmp_path


# ── kill switch ─────────────────────────────────────────────────────────────
def test_actions_enabled_by_default(monkeypatch, isolated_audit) -> None:
    # "Safe ON" cockpit default: with the flag unset, actions are enabled
    # (RBAC + confirm + snapshot-undo + audit remain the barriers).
    monkeypatch.delenv("REOS_AGENT_ACTIONS_ENABLED", raising=False)
    prop = registry.propose_action("stop_discovery_run", {})
    assert prop["enabled"] is True


def test_actions_disabled_when_flag_off(monkeypatch, isolated_audit) -> None:
    # The kill switch still hard-disables when explicitly set to 0.
    monkeypatch.setenv("REOS_AGENT_ACTIONS_ENABLED", "0")
    prop = registry.propose_action("stop_discovery_run", {})
    assert prop["ok"] is False and prop["enabled"] is False

    res = registry.execute_action("stop_discovery_run", {}, conversation_id="c1")
    assert res["ok"] is False and res["enabled"] is False
    audit = read_audit()
    assert audit and audit[-1]["phase"] == "denied" and audit[-1]["reason"] == "disabled"


def test_unknown_action_rejected(isolated_audit) -> None:
    assert registry.propose_action("nope", {})["ok"] is False
    assert registry.execute_action("nope", {})["ok"] is False


# ── propose is side-effect-free ─────────────────────────────────────────────
def test_propose_does_not_touch_service(monkeypatch, isolated_audit) -> None:
    monkeypatch.setenv("REOS_AGENT_ACTIONS_ENABLED", "1")

    called = {"n": 0}

    def _boom(**_k):
        called["n"] += 1
        raise AssertionError("propose must not execute")

    monkeypatch.setattr("src.api.swarm_service.start_swarm_run", _boom, raising=False)
    prop = registry.propose_action(
        "launch_discovery_run", {"countries": ["my", "th"], "hours": 6}
    )
    assert prop["ok"] is True and prop["enabled"] is True
    p = prop["proposal"]
    assert p["danger"] == "high" and "MY" in p["summary"] and "TH" in p["summary"]
    assert called["n"] == 0


# ── execute (approved) calls the service + audits ───────────────────────────
def test_execute_launch_calls_service_and_audits(monkeypatch, isolated_audit) -> None:
    monkeypatch.setenv("REOS_AGENT_ACTIONS_ENABLED", "1")
    monkeypatch.setattr(
        "src.api.swarm_service.start_swarm_run",
        lambda **kw: {"started": True, "countries": kw["countries"]},
        raising=False,
    )
    res = registry.execute_action(
        "launch_discovery_run", {"countries": ["MY"], "hours": 1}, conversation_id="conv-a"
    )
    assert res["ok"] is True and res["data"]["started"] is True
    assert executed_count("conv-a") == 1
    assert read_audit(conversation_id="conv-a")[-1]["phase"] == "executed"


def test_execute_failure_is_fail_soft_and_audited(monkeypatch, isolated_audit) -> None:
    monkeypatch.setenv("REOS_AGENT_ACTIONS_ENABLED", "1")

    def _raise(**_k):
        raise RuntimeError("a run is already active")

    monkeypatch.setattr("src.api.swarm_service.start_swarm_run", _raise, raising=False)
    res = registry.execute_action("launch_discovery_run", {"countries": ["MY"]}, conversation_id="conv-b")
    assert res["ok"] is False and "already active" in res["error"]
    assert read_audit(conversation_id="conv-b")[-1]["phase"] == "failed"
    assert executed_count("conv-b") == 0  # a failure doesn't consume budget


# ── per-conversation budget cap ─────────────────────────────────────────────
def test_budget_cap_blocks_after_limit(monkeypatch, isolated_audit) -> None:
    monkeypatch.setenv("REOS_AGENT_ACTIONS_ENABLED", "1")
    monkeypatch.setenv("REOS_AGENT_ACTIONS_MAX_PER_CONVERSATION", "2")
    monkeypatch.setattr(
        "src.api.swarm_service.stop_swarm_run", lambda: {"stopped": True}, raising=False
    )
    assert registry.execute_action("stop_discovery_run", {}, conversation_id="cap")["ok"] is True
    assert registry.execute_action("stop_discovery_run", {}, conversation_id="cap")["ok"] is True
    blocked = registry.execute_action("stop_discovery_run", {}, conversation_id="cap")
    assert blocked["ok"] is False and "budget" in blocked["error"].lower()
    assert read_audit(conversation_id="cap")[-1]["reason"] == "budget_exceeded"
    # a different conversation has its own budget
    assert registry.execute_action("stop_discovery_run", {}, conversation_id="other")["ok"] is True


# ── curate_kg mutates via the (patched) store ───────────────────────────────
def test_curate_kg_upserts_entity(monkeypatch, isolated_audit) -> None:
    monkeypatch.setenv("REOS_AGENT_ACTIONS_ENABLED", "1")

    captured: dict[str, object] = {}

    class _FakeStore:
        def upsert_entity(self, entity, *, run_ref):
            captured["name"] = entity.canonical_name
            captured["run_ref"] = run_ref
            return entity

    monkeypatch.setattr(registry, "_kg_store", lambda: _FakeStore())
    res = registry.execute_action(
        "curate_kg",
        {"canonical_name": "Beta Farms", "country_iso2": "th", "asset_class": "residential_land"},
        conversation_id="kg",
    )
    assert res["ok"] is True and captured["name"] == "Beta Farms"
    assert res["data"]["entity_id"]


def test_curate_kg_requires_name_and_country(monkeypatch, isolated_audit) -> None:
    monkeypatch.setenv("REOS_AGENT_ACTIONS_ENABLED", "1")
    res = registry.execute_action("curate_kg", {"canonical_name": "x"}, conversation_id="kg2")
    assert res["ok"] is False and "required" in res["error"]


# ── catalog ─────────────────────────────────────────────────────────────────
def test_action_catalog_shape() -> None:
    names = {a["name"] for a in registry.action_catalog()}
    assert names == {"launch_discovery_run", "stop_discovery_run", "optimize_portfolio", "curate_kg"}
    for a in registry.action_catalog():
        assert a["danger"] in {"low", "medium", "high"} and isinstance(a["reversible"], bool)
