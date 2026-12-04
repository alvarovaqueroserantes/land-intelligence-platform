"""Phase 1A — unified provider config + the legacy-vocabulary alias table.

Hermetic. Verifies every one of the four legacy role vocabularies resolves to a
canonical low|medium|high tier, that per-provider model ids come from the v2
block, and that the module tolerates a v1-only config (falls back to built-ins)
while the existing v1 ModelRouter still loads the shared YAML.
"""

from __future__ import annotations

import pytest

from src.agentic_layer.providers import config as C

# The four legacy vocabularies → expected canonical tier.
_ROUTER = {
    "t1_extract": "low", "t2_reason": "medium", "t3_premium": "high",
    "type_detection": "low", "qualify": "low", "evidence_parse": "low",
    "enrich": "low", "discover": "low", "resolve": "medium", "estimate": "medium",
    "expert_draft": "medium", "narrative": "medium", "debate": "high", "critic": "high",
}
_MODEL_TIERS = {"planner": "medium", "reason": "medium", "fast": "low", "high": "high", "synthesis": "high"}
_CLAUDE = {"model": "medium", "reasoning": "medium", "supervisor": "medium", "vlm": "medium", "utility": "low"}
_LANDINTEL = {
    "triage": "low", "qualify": "low", "graphrag": "low", "polyglot": "low",
    "scout": "medium", "specialist_reasoning": "medium", "reasoning": "medium",
}


@pytest.mark.parametrize("vocab", [_ROUTER, _MODEL_TIERS, _CLAUDE, _LANDINTEL])
def test_alias_table_maps_all_four_vocabularies(vocab):
    for role, expected in vocab.items():
        assert C.resolve_role_to_tier(role) == expected, role


def test_canonical_tiers_pass_through():
    for tier in ("low", "medium", "high"):
        assert C.resolve_role_to_tier(tier) == tier


def test_unmapped_role_falls_back_to_default_tier():
    assert C.resolve_role_to_tier("totally_unknown") == C.default_tier()
    assert C.resolve_role_to_tier(None) == C.default_tier()


def test_default_tier_is_medium():
    assert C.default_tier() == "medium"


@pytest.mark.parametrize(
    "provider,tier,expected",
    [
        ("anthropic", "low", "claude-haiku-4-5"),
        ("anthropic", "medium", "claude-sonnet-4-6"),
        ("anthropic", "high", "claude-opus-4-8"),
        ("deepseek", "low", "deepseek-v4-flash"),
        ("deepseek", "medium", "deepseek-v4-pro"),
        ("openai", "medium", "gpt-4.1-mini"),
        ("ollama", "low", "llama3.1"),
    ],
)
def test_models_for(provider, tier, expected):
    assert C.models_for(provider, tier) == expected


def test_models_for_accepts_v1_tier_alias():
    # a v1 tier name passed where a canonical tier is expected is coerced
    assert C.models_for("anthropic", "t1_extract") == "claude-haiku-4-5"
    assert C.models_for("anthropic", "t3_premium") == "claude-opus-4-8"


def test_models_for_unknown_provider_raises():
    with pytest.raises(KeyError):
        C.models_for("nope", "low")


def test_available_providers():
    assert set(C.available_providers()) >= {"anthropic", "openai", "deepseek", "ollama"}


# ── v1 tolerance ──────────────────────────────────────────────────────────────
def test_v1_only_config_falls_back_to_builtins():
    v1_cfg = {
        "version": 1,
        "tiers": {"t1_extract": {"candidates": [{"provider": "deepseek", "id": "x"}]}},
        "roles": {"qualify": "t1_extract"},
        "default_tier": "t1_extract",
    }
    # No provider_layer block → built-in providers + alias table are used.
    providers = C._providers_map(v1_cfg)
    assert providers["anthropic"]["low"] == "claude-haiku-4-5"
    roles = C._role_tiers(v1_cfg)
    assert roles["qualify"] == "low"
    assert C._v2_block(v1_cfg) == {}


def test_top_level_v2_block_detected():
    v2_cfg = {"version": 2, "providers": {"anthropic": {"low": "custom-low"}}}
    block = C._v2_block(v2_cfg)
    assert block is v2_cfg
    providers = C._providers_map(v2_cfg)
    assert providers["anthropic"]["low"] == "custom-low"  # override applied
    assert providers["anthropic"]["high"] == "claude-opus-4-8"  # builtin gap-fill


def test_v1_model_router_still_loads_shared_yaml():
    # The existing ModelRouter must be unaffected by the additive provider_layer block.
    from src.agentic_layer.model_router import ModelRouter

    router = ModelRouter()
    assert router.tier_for_role("qualify") == "t1_extract"
    assert router.for_role("debate").id == "claude-opus-4-8"
