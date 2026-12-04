# Prompt Caching (Anthropic Ephemeral)

**Last Updated:** 2026-05-21
**Source files:** [src/agentic_layer/claude_provider.py](../../src/agentic_layer/claude_provider.py) (`cached_system_message`, `cached_text_block`, lines ~880–972), [tests/test_prompt_caching_coverage.py](../../tests/test_prompt_caching_coverage.py).

## Why

The platform's LLM calls have a high "static prefix" ratio. Every supervisor turn, every specialist agent, every tribunal round, and every LandIntel qualification batch starts with a multi-thousand-character system prompt that does not change between invocations.

Anthropic's ephemeral prompt-caching beta lets us mark those static prefixes as cacheable. Cache hits incur drastically reduced input-token billing and skip re-processing the prefix.

The pattern is implemented centrally in `claude_provider.py`, so any agent that uses the shared model factories gets caching by construction.

## API contract

Cached blocks are wrapped in a content-block list with `cache_control: {"type": "ephemeral"}`:

```python
SystemMessage(content=[
    {"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}
])
```

Two helpers:

- `cached_system_message(text: str) -> SystemMessage` — single-block system message.
- `cached_text_block(text: str) -> dict` — for multi-block messages where only specific blocks should be cached.

## Per-model cache floor

Anthropic rejects `cache_control` on blocks below a minimum token count with HTTP 400. The floor varies by model family:

| Model family | Min tokens | Approx chars |
|---|---|---|
| Claude Sonnet 4.x | 1024 | ~4096 |
| Claude Opus 4.x | 1024 | ~4096 |
| Claude Haiku 4.x | 2048 | ~8192 |

The helpers compute the approximate char count and **silently fall back to a plain `SystemMessage`** when the prefix is below the floor. This makes the helpers safe to call unconditionally — short prompts simply do not get a cache directive.

## Configuration

| Variable | Default | Effect |
|---|---|---|
| `REOS_CACHE_CONTROL_MIN_CHARS` | `4096` | Floor in characters. Raise to `8192` when working primarily with Haiku. |

## Where it's applied

The factory functions in `claude_provider.py` build prompt-cached system messages by default:

- `build_claude_chat_model()` — general-purpose RAG / VLM.
- `build_reasoning_model()` — deep-reasoning tasks (tribunal / critic).
- `build_supervisor_model()` — LangGraph supervisor.
- `build_debate_model()` — CFO + Risk turns.
- `build_narrative_model()` — investment memo synthesis.
- `build_vlm_model()` — Sentinel-2 / Claude Vision.
- `build_utility_model()` — triage / qualification (Haiku).

Higher-level wrappers (e.g. `land_intel_agent.py` for batch qualification, `debate_orchestrator.py` for tribunal) consume these and inherit caching automatically.

## Coverage test

[tests/test_prompt_caching_coverage.py](../../tests/test_prompt_caching_coverage.py) greps for `cached_system_message` (and `cached_text_block`) calls across the agentic layer. The test enforces that every long-running agent path uses the helper rather than constructing a raw `SystemMessage`. Adding a new agent without the helper will fail this test.

## Provider fallback considerations

The OpenAI fallback path (`REOS_LLM_FALLBACK_ENABLED=1`) does not honour `cache_control`. The fallback adapter strips cache directives and re-emits a plain `SystemMessage`. This means OpenAI failover sees higher latency and cost than the Claude path — by design — and surfaces as such in `data/.llm_provider_status.json`.

## Observability

Anthropic returns `usage.cache_creation_input_tokens` and `usage.cache_read_input_tokens` in the response. The provider wrapper records both on the step-telemetry record so per-agent cache hit ratios can be inspected post-run:

```text
<run>/04_agentic/step_telemetry.jsonl
```

Each row carries `cache_creation_input_tokens` and `cache_read_input_tokens`. A high cache-read ratio across N tribunal runs is the operator-visible signal that the prompt-caching strategy is working.

## Gotchas

- **Floor varies by model.** Switching `REOS_CLAUDE_MODEL` from Sonnet to Haiku without raising `REOS_CACHE_CONTROL_MIN_CHARS` may quietly drop caching on previously-cached prompts. The helper does the right thing automatically, but the operator should adjust the floor knob to keep coverage.
- **Beta header.** The provider wrapper sends `anthropic-beta: prompt-caching-2024-07-31`. If the Anthropic SDK upgrade silently drops the beta header, caching will degrade. The provider status JSON now records `prompt_caching_beta_active: true/false`.
- **TTL.** Ephemeral caches expire after 5 minutes of inactivity. Long-running tribunal ensembles benefit from running their N independent debates back-to-back rather than serialised across hours.

## See Also

- [Agentic Intelligence](agentic-intelligence.md)
- Tribunal Ensemble — the N-run aggregator is the canonical beneficiary of prompt caching.
- Capabilities §1.6 — Prompt Caching (docs-vault record, 2026-07-06)
- [Anthropic prompt-caching docs](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching) (external)
