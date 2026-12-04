"""Claude-first LLM factory for the cognitive-board agents.

Phase 1B (agent-backbone): each role builder can route through the unified
provider layer (`build_provider(role=...).as_chat_model()`) when
``REOS_TRIBUNAL_PROVIDER_LAYER=1``. Default OFF → byte-identical legacy behaviour
(the direct ``claude_provider.build_*_model`` builders). The compat shim exposes
the same ``.invoke(...).content`` / ``.with_structured_output(...)`` surface the
graph agents already use, so no agent node changes. On any provider-layer error
we fall back to the legacy builder — the migration can never harden a working
tribunal into a broken one.
"""
from __future__ import annotations

from src.agentic_layer.claude_provider import (
    build_debate_model,
    build_narrative_model,
    build_reasoning_model,
    build_supervisor_model,
    build_utility_model,
    has_llm_provider_keys,
)
from src.config.logger import get_logger

_logger = get_logger("LLMFactory")


def is_llm_available() -> bool:
    return has_llm_provider_keys()


def _use_provider_layer() -> bool:
    # Default-ON: the Tribunal runs on the unified provider layer (honours
    # REOS_AI_PROVIDER → DeepSeek by default). Set REOS_TRIBUNAL_PROVIDER_LAYER=0
    # to fall back to the legacy Claude-only builders.
    from src.runtime.backbone_flags import backbone_flag_enabled

    return backbone_flag_enabled("REOS_TRIBUNAL_PROVIDER_LAYER")


def _catalog_governs_tribunal() -> bool:
    from src.runtime.backbone_flags import backbone_flag_enabled

    return backbone_flag_enabled("REOS_CATALOG_GOVERNS_TRIBUNAL")


def catalog_prompt(node: str, code_default: str) -> str:
    """Resolve a tribunal node's system prompt through the unified catalog.

    Phase 2 (agent-backbone). LAYERS ON TOP of the 1B provider routing — it never
    touches model construction, only the prompt text — so each cognitive-board
    node can wrap its module-constant ``*_SYSTEM_PROMPT`` in one line::

        SystemMessage(content=[{"type": "text",
                                "text": catalog_prompt("cfo", CFO_SYSTEM_PROMPT), ...}])

    Behaviour:

    * ``REOS_CATALOG_GOVERNS_TRIBUNAL`` OFF (default) → returns ``code_default``
      unchanged (byte-identical).
    * ON → prepends the definition's additive ``role`` and/or applies a full
      ``system_prompt`` override. The seed carries ``role=""`` +
      ``system_prompt=null``, so flag-ON is byte-identical until an operator edits
      the node's definition.

    Fail-soft: any catalog error returns ``code_default`` — a governance hiccup
    can never harden a working tribunal into a broken one."""
    if not _catalog_governs_tribunal():
        return code_default
    try:
        from src.agentic_layer.assistant.swarm.registry import resolved_definition

        rd = resolved_definition(node)
        if rd is None:
            return code_default
        base = rd.system_prompt if rd.system_prompt is not None else code_default
        return f"{rd.role}\n\n{base}" if rd.role else base
    except Exception as exc:  # noqa: BLE001 — never break the tribunal on a governance error
        _logger.warning("catalog_prompt failed for node=%s (%s); using code default", node, exc)
        return code_default


def _provider_layer_model(role: str, *, temperature: float):
    """Return a compat chat-model from the unified provider layer, or None to
    signal the caller to fall back to the legacy builder."""
    try:
        from src.agentic_layer.providers.factory import build_provider

        return build_provider(role=role, temperature=temperature).as_chat_model()
    except Exception as exc:  # noqa: BLE001 — never break the tribunal on a routing error
        _logger.warning("provider-layer build failed for role=%s (%s); using legacy builder", role, exc)
        return None


def _no_provider_error(role: str) -> None:
    _logger.error(
        "LLM PROVIDER UNAVAILABLE: no valid API keys found for role=%s. "
        "Set ANTHROPIC_API_KEY (or OPENAI_API_KEY with REOS_LLM_FALLBACK_ENABLED=1). "
        "All cognitive agents will be disabled until credentials are restored.",
        role,
    )


def get_reasoning_llm():
    if not is_llm_available():
        _no_provider_error("reasoning")
        return None
    if _use_provider_layer():
        m = _provider_layer_model("reasoning", temperature=0.1)
        if m is not None:
            return m
    return build_reasoning_model(temperature=0.1)


def get_supervisor_llm():
    if not is_llm_available():
        _no_provider_error("supervisor")
        return None
    if _use_provider_layer():
        m = _provider_layer_model("supervisor", temperature=0.0)
        if m is not None:
            return m
    return build_supervisor_model(temperature=0.0)


def get_narrative_llm():
    if not is_llm_available():
        _no_provider_error("narrative")
        return None
    if _use_provider_layer():
        m = _provider_layer_model("narrative", temperature=0.2)
        if m is not None:
            return m
    return build_narrative_model(temperature=0.2)


DEFAULT_DEBATE_TEMPERATURE = 0.15


def get_debate_llm(*, temperature: float | None = None):
    """Build the debate-role LLM.

    Parameters
    ----------
    temperature : float | None
        Optional per-call temperature override (clamped to [0.0, 1.0]).
        Used by the tribunal ensemble (roadmap 3.2) to vary sampling
        between independent runs without coupling the orchestrator to the
        Claude provider. Falls back to `DEFAULT_DEBATE_TEMPERATURE` when
        None — preserving legacy single-run behaviour.
    """
    if not is_llm_available():
        _no_provider_error("debate")
        return None
    if temperature is None:
        resolved = DEFAULT_DEBATE_TEMPERATURE
    else:
        try:
            resolved = max(0.0, min(1.0, float(temperature)))
        except (TypeError, ValueError):
            resolved = DEFAULT_DEBATE_TEMPERATURE
    if _use_provider_layer():
        m = _provider_layer_model("debate", temperature=resolved)
        if m is not None:
            return m
    return build_debate_model(temperature=resolved)


def get_utility_llm():
    if not is_llm_available():
        _no_provider_error("utility")
        return None
    if _use_provider_layer():
        m = _provider_layer_model("utility", temperature=0.0)
        if m is not None:
            return m
    return build_utility_model(temperature=0.0)
