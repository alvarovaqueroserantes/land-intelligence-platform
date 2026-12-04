"""Phase 2 — Unified Agent-Definitions Library.

Locks the catalog contract:

* the loader (``load_stage_agents`` only returns staged defs; tier reconciliation),
* the override store (precedence, legacy fold, TTL bust, fail-soft),
* the Console validation + prompt-injection guardrails,
* per-system reads with governance flags ON,
* the determinism guard (``{d.stage} == set(_STAGES)``), and
* **byte-stability** — flag-OFF (and the seed flag-ON) resolves the SAME model id
  + SAME system prompt as the legacy code paths for a sample assistant / tribunal
  / discovery agent.

No live API calls — resolution asserts on ids / prompt strings, never builds a
model against a key.
"""
from __future__ import annotations

import pytest

from src.agentic_layer.assistant.swarm import registry as R
from src.agentic_layer.catalog import catalog_overrides
from src.agentic_layer.catalog.definitions import AgentDefinition
from src.agentic_layer.catalog.tier_map import canonical_tier
from src.agentic_layer.land_discovery_orchestrator import _STAGES


@pytest.fixture(autouse=True)
def iso(monkeypatch, tmp_path):
    """Isolate override files + clear all catalog caches per test."""
    monkeypatch.setenv("REOS_AGENT_CATALOG_OVERRIDES_PATH", str(tmp_path / "cat.json"))
    monkeypatch.setenv("REOS_AGENT_OVERRIDES_PATH", str(tmp_path / "legacy.json"))
    # ensure every governance flag starts OFF
    for flag in (
        "REOS_CATALOG_GOVERNS_ASSISTANT",
        "REOS_CATALOG_GOVERNS_TRIBUNAL",
        "REOS_CATALOG_GOVERNS_DISCOVERY",
    ):
        monkeypatch.delenv(flag, raising=False)
    catalog_overrides._bust_cache()
    R.reload_registry()
    yield
    catalog_overrides._bust_cache()
    R.reload_registry()


# ── tier reconciliation ───────────────────────────────────────────────────────
def test_tier_reconciliation_across_vocabularies() -> None:
    # (1) model_router.yaml tier names
    assert canonical_tier("t1_extract") == "low"
    assert canonical_tier("t2_reason") == "medium"
    assert canonical_tier("t3_premium") == "high"
    # (2) assistant/model_tiers.py
    assert canonical_tier("planner") == "medium"
    assert canonical_tier("reason") == "medium"
    assert canonical_tier("fast") == "low"
    assert canonical_tier("synthesis") == "high"
    assert canonical_tier("high") == "high"
    # (3) assistant complexity
    assert canonical_tier("normal") == "medium"
    # canonical passthrough + default
    assert canonical_tier("low") == "low"
    assert canonical_tier("") == "medium"
    assert canonical_tier("nonsense-role") == "medium"


# ── loader ─────────────────────────────────────────────────────────────────────
def test_catalog_covers_three_systems() -> None:
    systems = {d.system for d in R.get_catalog()}
    assert systems == {"assistant", "discovery", "tribunal"}
    assert len(R.by_system("tribunal")) == 12
    assert {d.name for d in R.by_system("tribunal")} >= {"cfo", "risk", "supervisor", "synthesizer"}


def test_load_stage_agents_only_returns_staged_defs() -> None:
    staged = R.load_stage_agents()
    # exactly the discovery stages — never the land_specialist (stage is None)
    assert set(staged) == set(_STAGES)
    assert "discovery.land_specialist" not in staged
    # seed carries empty role + null prompt (byte-stable)
    tier, role, prompt = staged["market_sweep"]
    assert tier == "low" and role == "" and prompt is None


def test_stage_definitions_all_have_stage() -> None:
    defs = R.stage_definitions()
    assert all(d.stage for d in defs)
    assert {d.stage for d in defs} == set(_STAGES)


# ── determinism guard ─────────────────────────────────────────────────────────
def test_determinism_guard_stages_match_STAGES() -> None:
    # The catalog can never reorder or drop a scheduler stage.
    assert {d.stage for d in R.stage_definitions()} == set(_STAGES)
    # _STAGES itself is the deterministic order the orchestrator iterates.
    assert isinstance(_STAGES, tuple) and len(_STAGES) == len(set(_STAGES))


# ── override store ────────────────────────────────────────────────────────────
def test_override_precedence_and_legacy_fold(tmp_path) -> None:
    import json

    # legacy model-only file → folded in as {"model": ...}
    (tmp_path / "legacy.json").write_text(json.dumps({"cfo": "claude-opus-4-8"}), encoding="utf-8")
    catalog_overrides._bust_cache()
    assert catalog_overrides.get_override("cfo") == {"model": "claude-opus-4-8"}

    # new file wins on the same field; other fields merge
    catalog_overrides.set_override("cfo", {"model": "claude-sonnet-4-6", "tier": "medium"})
    patch = catalog_overrides.get_override("cfo")
    assert patch["model"] == "claude-sonnet-4-6" and patch["tier"] == "medium"

    # clear one field vs the whole patch
    assert catalog_overrides.clear_field("cfo", "model") is True
    assert catalog_overrides.get_override("cfo") == {"tier": "medium"}
    assert catalog_overrides.clear_override("cfo") is True
    assert catalog_overrides.get_override("cfo") is None


def test_override_ttl_cache_and_write_bust() -> None:
    catalog_overrides.set_override("risk", {"tier": "high"})
    assert catalog_overrides.get_override("risk") == {"tier": "high"}
    # A direct file write is NOT seen within the TTL window (cached)…
    path = catalog_overrides.overrides_path()
    import json

    path.write_text(json.dumps({"risk": {"tier": "low"}}), encoding="utf-8")
    assert catalog_overrides.get_override("risk") == {"tier": "high"}  # stale-but-fast
    # …until the cache is busted (a write via the API always busts it).
    catalog_overrides._bust_cache()
    assert catalog_overrides.get_override("risk") == {"tier": "low"}


def test_override_fail_soft_on_bad_json() -> None:
    catalog_overrides.overrides_path().write_text("{not json", encoding="utf-8")
    catalog_overrides._bust_cache()
    assert catalog_overrides.get_all_overrides() == {}  # never raises


def test_legacy_agent_overrides_wrapper_still_works() -> None:
    from src.agentic_layer.assistant.swarm import agent_overrides

    assert agent_overrides.set_override("kg_search_analyst", "claude-opus-4-8") is True
    assert agent_overrides.get_override("kg_search_analyst") == "claude-opus-4-8"
    assert agent_overrides.get_overrides()["kg_search_analyst"] == "claude-opus-4-8"
    assert agent_overrides.clear_override("kg_search_analyst") is True
    assert agent_overrides.get_override("kg_search_analyst") is None


# ── Console validation + injection guardrails ─────────────────────────────────
def test_update_agent_validation() -> None:
    from src.api.agent_registry_service import update_agent

    assert update_agent("does_not_exist", {"tier": "low"})["ok"] is False
    assert update_agent("cfo", {"tier": "galaxy"})["ok"] is False
    assert update_agent("cfo", {"model": "gpt-9"})["ok"] is False
    assert update_agent("cfo", {"kind": "orchestrator"})["ok"] is False  # not editable
    assert update_agent("kg_search_analyst", {"tools": ["not_a_tool"]})["ok"] is False
    assert update_agent("market_sweep", {"stage": "no_such_stage"})["ok"] is False
    # valid edits persist + reflect
    res = update_agent("cfo", {"tier": "medium", "role": "Be extra conservative."})
    assert res["ok"] is True
    rd = R.resolved_definition("cfo")
    assert rd.tier == "medium" and rd.role == "Be extra conservative."


def test_update_agent_prompt_injection_guardrails() -> None:
    from src.api.agent_registry_service import update_agent

    # control chars are stripped
    res = update_agent("cfo", {"role": "safe\x00te\x07xt"})
    assert res["ok"] is True
    assert R.resolved_definition("cfo").role == "safetext"
    # oversized prompt is rejected
    big = update_agent("cfo", {"system_prompt": "x" * 9000})
    assert big["ok"] is False and "cap" in big["error"]


def test_valid_tool_edit_subset() -> None:
    from src.api.agent_registry_service import update_agent

    res = update_agent("kg_search_analyst", {"tools": ["kg_search", "kg_stats"]})
    assert res["ok"] is True
    assert set(R.resolved_definition("kg_search_analyst").tools) == {"kg_search", "kg_stats"}


# ── per-system governance (flags ON) ──────────────────────────────────────────
def test_assistant_governance_flag_on(monkeypatch) -> None:
    from src.agentic_layer.assistant.swarm.model_policy import (
        effective_model_id,
        effective_system_prompt,
    )

    agent = R.get_registry().agent("kg_search_analyst")
    monkeypatch.setenv("REOS_CATALOG_GOVERNS_ASSISTANT", "1")
    catalog_overrides.set_override("kg_search_analyst", {"role": "PREPENDED."})
    prompt = effective_system_prompt(agent)
    assert prompt.startswith("PREPENDED.\n\n")
    assert agent.system_prompt in prompt
    # a tier edit changes the resolved model (deepseek high tier convention)
    catalog_overrides.set_override("kg_search_analyst", {"tier": "high"})
    assert effective_model_id(agent) == "claude-opus-4-8"


def test_tribunal_governance_flag_on(monkeypatch) -> None:
    from src.agentic_layer.graph.agents.cfo_agent import CFO_SYSTEM_PROMPT
    from src.agentic_layer.graph.tools.llm_factory import catalog_prompt

    monkeypatch.setenv("REOS_CATALOG_GOVERNS_TRIBUNAL", "1")
    catalog_overrides.set_override("cfo", {"role": "ROLE."})
    out = catalog_prompt("cfo", CFO_SYSTEM_PROMPT)
    assert out == f"ROLE.\n\n{CFO_SYSTEM_PROMPT}"


def test_discovery_governance_flag_on(monkeypatch) -> None:
    monkeypatch.setenv("REOS_CATALOG_GOVERNS_DISCOVERY", "1")
    catalog_overrides.set_override("market_sweep", {"role": "DISCOVERY-ROLE.", "tier": "medium"})
    from src.agentic_layer.land_discovery_orchestrator import LandDiscoveryOrchestrator

    orch = LandDiscoveryOrchestrator()
    ms = orch._agents["market_sweep"]
    assert ms._catalog_tier == "medium"
    assert ms._with_role("BASE") == "DISCOVERY-ROLE.\n\nBASE"


# ── byte-stability (the hard contract) ────────────────────────────────────────
def test_byte_stability_assistant(monkeypatch) -> None:
    from src.agentic_layer.assistant.swarm.model_policy import (
        effective_model_id,
        effective_system_prompt,
    )

    agent = R.get_registry().agent("kg_search_analyst")
    # flag OFF → legacy model + registry prompt
    assert effective_model_id(agent) == "deepseek-v4-pro"
    assert effective_system_prompt(agent) == agent.system_prompt
    # flag ON with the untouched seed → identical (no override present)
    monkeypatch.setenv("REOS_CATALOG_GOVERNS_ASSISTANT", "1")
    assert effective_model_id(agent) == "deepseek-v4-pro"
    assert effective_system_prompt(agent) == agent.system_prompt
    # a 'high' complexity agent escalates identically both ways
    reporter = R.get_registry().agent("report_writer")
    monkeypatch.delenv("REOS_CATALOG_GOVERNS_ASSISTANT", raising=False)
    legacy_high = effective_model_id(reporter, reporter.complexity_default)
    monkeypatch.setenv("REOS_CATALOG_GOVERNS_ASSISTANT", "1")
    assert effective_model_id(reporter, reporter.complexity_default) == legacy_high


def test_byte_stability_tribunal(monkeypatch) -> None:
    from src.agentic_layer.graph.agents.cfo_agent import CFO_SYSTEM_PROMPT
    from src.agentic_layer.graph.tools.llm_factory import catalog_prompt

    # flag OFF → code default verbatim
    assert catalog_prompt("cfo", CFO_SYSTEM_PROMPT) == CFO_SYSTEM_PROMPT
    # flag ON with the untouched seed (role="" / prompt=null) → verbatim
    monkeypatch.setenv("REOS_CATALOG_GOVERNS_TRIBUNAL", "1")
    assert catalog_prompt("cfo", CFO_SYSTEM_PROMPT) == CFO_SYSTEM_PROMPT


def test_byte_stability_discovery(monkeypatch) -> None:
    from src.agentic_layer.agents.market_sweep import MarketSweepAgent

    # Hermetic: with no provider key the flag-ON tier resolution can't build a
    # provider, so it must degrade to the legacy builder — the deterministic
    # graceful-degradation contract (independent of the CI machine's keys).
    for key in ("ANTHROPIC_API_KEY", "CLAUDE_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    ms = MarketSweepAgent()
    # flag OFF → base prompt + legacy builder
    assert ms._with_role("BASE") == "BASE"
    assert ms._resolve_llm(lambda: "LEGACY") == "LEGACY"
    # flag ON + inject the seed def (role="" / prompt=null) → base prompt unchanged
    # (the hard byte-stability contract); LLM degrades to the legacy builder.
    monkeypatch.setenv("REOS_CATALOG_GOVERNS_DISCOVERY", "1")
    ms.apply_catalog_definition("low", "", None)
    assert ms._with_role("BASE") == "BASE"
    assert ms._resolve_llm(lambda: "LEGACY") == "LEGACY"


# ── seed byte-stability (regenerating reproduces the committed file) ───────────
def test_seed_is_regeneration_stable() -> None:
    import scripts.generate_agent_catalog as gen

    committed = gen._CATALOG_PATH.read_text(encoding="utf-8")
    assert gen.render_yaml() == committed, "config/agent_catalog.yaml is stale — regenerate it."


def test_definition_schema_is_frozen() -> None:
    d = AgentDefinition(name="x", system="assistant")
    with pytest.raises(Exception):
        d.name = "y"  # type: ignore[misc]
    # with_overrides only honours the operator-editable fields
    patched = d.with_overrides({"tier": "high", "kind": "orchestrator"})
    assert patched.tier == "high" and patched.kind == "subagent"
