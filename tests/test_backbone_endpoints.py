"""Phase A — cockpit Backbone read-endpoints.

Locks the shapes of the three read-only observability surfaces + the
agents-overview governance block. Pure reads (no LLM, no keys, no mutation).
"""
from __future__ import annotations

import pytest

from src.api.providers_service import provider_health_live, routing_matrix
from src.api.system_service import system_flags
from src.runtime.backbone_flags import GROUPS, all_flags, backbone_flag_enabled


# ── routing matrix ─────────────────────────────────────────────────────────────
def test_routing_matrix_shape() -> None:
    m = routing_matrix()
    assert set(m) >= {"cascadeEnabled", "defaultTier", "roles", "providerLayer"}
    assert isinstance(m["roles"], list) and m["roles"]
    row = m["roles"][0]
    assert set(row) >= {"role", "tier", "candidates"}
    cand = row["candidates"][0]
    assert set(cand) >= {"provider", "id", "inPerMtok", "outPerMtok", "rpm", "keyPresent", "order"}
    # provider_layer v2 block is surfaced verbatim
    assert "providers" in m["providerLayer"] and "tiers" in m["providerLayer"]


def test_routing_key_presence_reflects_env(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.delenv("CLAUDE_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    m = routing_matrix()
    seen: dict[str, bool] = {}
    for row in m["roles"]:
        for c in row["candidates"]:
            seen[c["provider"]] = c["keyPresent"]
    assert seen.get("deepseek") is True
    assert seen.get("claude") is False


# ── provider health-live ────────────────────────────────────────────────────────
def test_provider_health_live_shape() -> None:
    h = provider_health_live()
    assert "windowSize" in h and isinstance(h["providers"], list)
    assert h["providers"], "tracked providers must always be reported"
    row = h["providers"][0]
    assert set(row) >= {"provider", "successes", "failures", "total", "failureRate"}
    # de-duped: brave/sentinel appear in >1 group but only once here
    provs = [r["provider"] for r in h["providers"]]
    assert len(provs) == len(set(provs))


# ── system flags ────────────────────────────────────────────────────────────────
def test_system_flags_matrix() -> None:
    sf = system_flags()
    assert sf["groups"] == list(GROUPS)
    keys = {f["key"] for f in sf["flags"]}
    assert {
        "REOS_CATALOG_GOVERNS_ASSISTANT",
        "REOS_CHANGESET_ENGINE",
        "REOS_AGENT_ACTIONS_ENABLED",
        "REOS_TRIBUNAL_PROVIDER_LAYER",
        "REOS_ASSISTANT_NATIVE_TOOLS",
    } <= keys
    for f in sf["flags"]:
        assert set(f) >= {"key", "label", "group", "default", "value", "needsKeys", "scope", "toggleable"}


def test_safe_flags_default_on_gated_flags_default_off() -> None:
    by_key = {f["key"]: f for f in all_flags()}
    # Operator decision "Safe ON": governance + change-set default ON.
    for k in (
        "REOS_CATALOG_GOVERNS_ASSISTANT",
        "REOS_CATALOG_GOVERNS_TRIBUNAL",
        "REOS_CATALOG_GOVERNS_DISCOVERY",
        "REOS_CHANGESET_ENGINE",
        "REOS_AGENT_ACTIONS_ENABLED",
    ):
        assert by_key[k]["default"] is True
        assert by_key[k]["needsKeys"] is False
    # Provider-layer flags default-ON: the unified provider layer is the single
    # LLM path platform-wide (honours REOS_AI_PROVIDER → DeepSeek). Still flagged
    # as needing keys.
    for k in (
        "REOS_TRIBUNAL_PROVIDER_LAYER",
        "REOS_SWARM_PROVIDER_LAYER",
        "REOS_LANDINTEL_PROVIDER_LAYER",
        "REOS_ASSISTANT_SSE_PROVIDER_LAYER",
    ):
        assert by_key[k]["default"] is True
        assert by_key[k]["needsKeys"] is True
    # These LLM-path flags stay operator-gated (SSE shape / cascade behaviour).
    for k in (
        "REOS_MODEL_ROUTER_CASCADE",
        "REOS_ASSISTANT_NATIVE_TOOLS",
    ):
        assert by_key[k]["default"] is False
        assert by_key[k]["needsKeys"] is True


def test_backbone_flag_enabled_honours_default_and_override(monkeypatch) -> None:
    monkeypatch.delenv("REOS_CHANGESET_ENGINE", raising=False)
    assert backbone_flag_enabled("REOS_CHANGESET_ENGINE") is True  # default ON
    monkeypatch.setenv("REOS_CHANGESET_ENGINE", "0")
    assert backbone_flag_enabled("REOS_CHANGESET_ENGINE") is False  # explicit off
    monkeypatch.delenv("REOS_TRIBUNAL_PROVIDER_LAYER", raising=False)
    assert backbone_flag_enabled("REOS_TRIBUNAL_PROVIDER_LAYER") is True  # default ON (unified layer)
    monkeypatch.setenv("REOS_TRIBUNAL_PROVIDER_LAYER", "0")
    assert backbone_flag_enabled("REOS_TRIBUNAL_PROVIDER_LAYER") is False  # explicit off → legacy
    monkeypatch.delenv("REOS_MODEL_ROUTER_CASCADE", raising=False)
    assert backbone_flag_enabled("REOS_MODEL_ROUTER_CASCADE") is False  # gated flag default OFF
    assert backbone_flag_enabled("REOS_UNKNOWN_FLAG_XYZ") is False  # unknown → conservative


# ── agents-overview governance block ───────────────────────────────────────────
def test_agents_overview_exposes_governance_tools_stages(monkeypatch) -> None:
    monkeypatch.setenv("REOS_CATALOG_GOVERNS_ASSISTANT", "1")
    monkeypatch.delenv("REOS_CATALOG_GOVERNS_TRIBUNAL", raising=False)
    from src.api.agent_registry_service import agents_overview, governance_state

    ov = agents_overview()
    assert set(ov["governance"]) == {"assistant", "tribunal", "discovery"}
    assert ov["governance"]["assistant"] is True
    assert isinstance(ov["availableTools"], list) and ov["availableTools"]
    assert isinstance(ov["stages"], list) and ov["stages"]
    # governance_state() is the same source the console banner reads
    assert governance_state()["assistant"] is True
