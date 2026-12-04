"""Coverage guard: every Claude consumer must opt in to prompt caching.

Anthropic's `prompt-caching-2024-07-31` beta cuts input-token cost by
50–90% on repeated prompts when system messages are marked with
``cache_control: {"type": "ephemeral"}``. The provider already sends
the beta header globally (see :mod:`src.agentic_layer.claude_provider`),
so the only thing a Claude call-site needs to do is wrap its system
prompt with the cache breakpoint.

This test scans every file in the agentic layer that builds a Claude
chat model and asserts each one ALSO contains at least one cache
breakpoint reference. The catch covers both the canonical helper
(``cached_system_message`` / ``cached_text_block``) and the literal
``cache_control`` block, since some legacy call-sites still use the
inline form.

When a new Claude consumer slips in without caching, this test fails
in CI with a clear list of offending files — preventing regressions.
"""
from __future__ import annotations

from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
AGENTIC_DIR = PROJECT_ROOT / "src" / "agentic_layer"

# Files that BUILD a Claude chat model OR import one, but are pure
# orchestrators / pass-through routers — they don't make direct
# ``llm.invoke`` calls and therefore don't need their own cache
# breakpoints. Add new orchestrators here ONLY if you're sure they
# don't construct their own SystemMessage instances.
EXEMPT_FILES: set[str] = {
    # Provider module itself — defines the helper, doesn't invoke.
    "claude_provider.py",
    # Pure orchestrators / utilities.
    "graph/agents/debate_orchestrator.py",
    "graph/agents/tribunal_consensus.py",
    "graph/agents/auditors.py",
    "graph/agents/pre_flight.py",
    "graph/agents/__init__.py",
    "graph/state.py",
    "services/tribunal_critic.py",
    "services/constitutional_critic.py",
    "services/tribunal_label_generator.py",
    "services/landintel_llm_clients.py",
    # LLM-factory pass-through — emits clients, doesn't invoke them.
    "graph/tools/llm_factory.py",
    # Assistant package __init__ — the builder token only appears in the module
    # docstring prose; the package re-exports classes and neither builds nor
    # invokes a Claude model.
    "assistant/__init__.py",
    # Assistant model-tier factory (mirrors model_router.py / llm_factory.py) —
    # a provider-agnostic factory that builds per-tier clients and authors no
    # system prompts; callers (assistant/agent.py) own their cacheable prompts.
    "assistant/model_tiers.py",
    # Model Router (M1) — provider-agnostic factory; builds models per role,
    # authors no system prompts (callers own their cacheable prompts).
    "model_router.py",
    # Dynamic expert factory (A3) — builds a utility model and invokes it with a
    # per-call generated prompt string; no stable cacheable system context.
    "specialists/dynamic_factory.py",
    # OpenAI budget guard / env utils / status helpers — no Claude path.
    "services/openai_budget_guard.py",
    "env_utils.py",
    "land_heuristics.py",
}

# Tokens that mark a Claude-model construction site. A file matching
# ANY of these is required to ALSO match ``CACHE_TOKENS`` somewhere.
CLAUDE_BUILDER_TOKENS: tuple[str, ...] = (
    "build_claude_chat_model",
    "build_reasoning_model",
    "build_supervisor_model",
    "build_debate_model",
    "build_narrative_model",
    "build_vlm_model",
    "build_utility_model",
)

# Tokens that mark a cache breakpoint. Either form is accepted: the
# canonical helper (preferred for new code) or the inline literal
# (legacy but functionally identical).
CACHE_TOKENS: tuple[str, ...] = (
    "cached_system_message",
    "cached_text_block",
    "cache_control",
)


def _iter_agentic_python_files() -> list[Path]:
    return sorted(
        path
        for path in AGENTIC_DIR.rglob("*.py")
        if "__pycache__" not in path.parts
    )


def _relative(path: Path) -> str:
    return str(path.relative_to(AGENTIC_DIR))


def _file_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _matches_any(text: str, tokens: tuple[str, ...]) -> bool:
    return any(token in text for token in tokens)


def test_every_claude_consumer_opts_in_to_prompt_caching():
    """Find every agentic-layer file that constructs a Claude model
    and assert it has at least one cache breakpoint reference.

    A file failing this assertion either:
      1. Is a new Claude consumer that forgot to mark its prompts as
         cacheable (fix: import ``cached_system_message`` from
         ``claude_provider`` and use it for the system prompt), or
      2. Is a legitimate pass-through that doesn't invoke Claude
         (fix: add the file to ``EXEMPT_FILES`` above with a comment
         explaining why).
    """
    offenders: list[str] = []
    inspected: list[str] = []

    for path in _iter_agentic_python_files():
        rel = _relative(path)
        if rel in EXEMPT_FILES:
            continue

        text = _file_text(path)
        if not _matches_any(text, CLAUDE_BUILDER_TOKENS):
            # File doesn't build a Claude model — irrelevant to this guard.
            continue

        inspected.append(rel)
        if not _matches_any(text, CACHE_TOKENS):
            offenders.append(rel)

    assert inspected, (
        "Coverage test failed to find ANY Claude consumer — token list may "
        "be stale. Re-check CLAUDE_BUILDER_TOKENS."
    )
    assert not offenders, (
        "The following Claude consumers do NOT mark any prompts as cacheable. "
        "Either wrap their system prompts with `cached_system_message(...)` from "
        "`src.agentic_layer.claude_provider`, or add them to EXEMPT_FILES with a "
        f"justification:\n  - " + "\n  - ".join(offenders)
    )


def test_helper_exports_present():
    """Sanity guard: the canonical helpers must remain exportable from
    ``claude_provider``. If a refactor accidentally drops them, every
    cache call-site goes uncached and Claude bills full price."""
    from src.agentic_layer import claude_provider

    assert hasattr(claude_provider, "cached_system_message"), (
        "claude_provider must export `cached_system_message`."
    )
    assert hasattr(claude_provider, "cached_text_block"), (
        "claude_provider must export `cached_text_block`."
    )

    # Use a prompt LONG enough to clear the per-model cache floor —
    # Anthropic returns HTTP 400 if `cache_control` is applied below the
    # 1024-token (Sonnet/Opus) or 2048-token (Haiku) minimum. The helper
    # therefore only emits a `cache_control` block when the text is at
    # least `REOS_CACHE_CONTROL_MIN_CHARS` characters long (default 8192).
    long_rubric = "Test rubric. " * 800  # ~10400 chars
    msg = claude_provider.cached_system_message(long_rubric)
    assert isinstance(msg.content, list), (
        "cached_system_message must produce a content-block list for "
        "prompts that clear the cache-control floor."
    )
    assert msg.content[0].get("cache_control") == {"type": "ephemeral"}, (
        "Cached message must carry cache_control: {'type': 'ephemeral'}."
    )


def test_helper_passes_through_empty_input():
    """Defensive: empty or whitespace prompts must NOT generate a
    cache_control block — Anthropic rejects cache on empty text."""
    from src.agentic_layer.claude_provider import cached_system_message

    msg_empty = cached_system_message("")
    msg_whitespace = cached_system_message("   \n  \t")
    msg_none_like = cached_system_message(None)  # type: ignore[arg-type]

    for msg in (msg_empty, msg_whitespace, msg_none_like):
        # Plain string content (or empty string) — no list, no cache block.
        assert isinstance(msg.content, str), (
            "Empty/whitespace prompts must return a plain SystemMessage "
            "with string content, not a cache-controlled block list."
        )


def test_short_prompts_skip_cache_control_to_avoid_400():
    """Regression: prompts shorter than the per-model cache floor MUST
    fall back to a plain text content block. Anthropic returns HTTP 400
    when `cache_control` is applied to a block below 1024 tokens
    (Sonnet/Opus) or 2048 tokens (Haiku). Before this guard was added
    every RAG financial-parameter lookup 400'd and silently degraded to
    config defaults."""
    from src.agentic_layer.claude_provider import (
        cached_system_message,
        cached_text_block,
    )

    short_rubric = "You are an industrial data extraction agent."
    msg = cached_system_message(short_rubric)
    assert isinstance(msg.content, str), (
        "Short system prompts must return plain string content — "
        "applying cache_control below the model's cache floor causes 400."
    )
    assert msg.content == short_rubric

    block = cached_text_block(short_rubric)
    assert block["type"] == "text"
    assert "cache_control" not in block, (
        "Short text blocks must NOT carry cache_control — Anthropic "
        "rejects the request with HTTP 400 below the cache floor."
    )
