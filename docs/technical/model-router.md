# Model Router

**Last Updated:** 2026-07-23
**Audience:** engineers wiring LLM calls; operators budgeting model spend / swapping providers.
**Source files:** [config/model_router.yaml](../../config/model_router.yaml), [src/agentic_layer/providers/factory.py](../../src/agentic_layer/providers/factory.py) (`build_provider`, `default_provider`, `DEFAULT_PROVIDER`), [src/agentic_layer/providers/config.py](../../src/agentic_layer/providers/config.py) (`models_for`), [src/agentic_layer/model_router.py](../../src/agentic_layer/model_router.py), [src/runtime/backbone_flags.py](../../src/runtime/backbone_flags.py).

> **TL;DR** — A provider-agnostic, **tiered** layer. Each agent *role* maps to a canonical *tier* (`low`/`medium`/`high`); each provider has one model id per tier in `config/model_router.yaml` (`provider_layer:` block) — **code never hardcodes a model id**. **DeepSeek is the platform default and most-used family everywhere** (discovery, Tribunal, assistant, swarm) via the unified provider layer, which is **default-ON**. Swapping the whole platform to Claude/OpenAI/Gemini is **one knob** — `REOS_AI_PROVIDER` — with every role keeping its tier (only the model id changes), so behaviour is identical. A missing key for the chosen family degrades gracefully to the next available one.

## Platform default + provider swap (2026-07-23)

- **One knob:** `REOS_AI_PROVIDER` (default **`deepseek`**, resolved by `factory.default_provider()`). Set `anthropic` to run the whole platform on Claude, `openai`/`gemini` likewise, or `auto` for key-presence order (deepseek → anthropic → openai → gemini).
- **DeepSeek tiers:** `low = deepseek-v4-flash` (cheap, high-concurrency extraction — catalyst-scout/qualify/triage), `medium`/`high` = `deepseek-v4-pro` (reasoning + Tribunal debate/critic). Flash on the cheap tier keeps the dozens of concurrent catalyst calls under the per-call timeout (running `-pro` there tripped the discovery breaker).
- **Unified layer is default-ON:** `REOS_TRIBUNAL_PROVIDER_LAYER`, `REOS_SWARM_PROVIDER_LAYER`, `REOS_LANDINTEL_PROVIDER_LAYER`, `REOS_ASSISTANT_SSE_PROVIDER_LAYER` all default `1`. Set any to `0` to fall back to that surface's legacy per-provider builder.
- **Discovery override:** `REOS_LANDINTEL_LLM_PROVIDER` (empty → inherits `REOS_AI_PROVIDER`); only `claude`/`anthropic` route discovery to Claude, everything else → DeepSeek.

---

## Why

The autonomous swarm runs a high volume of cheap extraction calls (qualify / type-detect / evidence-parse) and a small number of expensive reasoning calls (the Tribunal). Paying premium per-token prices for extraction is wasteful; the cost driver should be Google API calls, not the LLM. The Model Router is the FrugalGPT-style answer: route each role to the cheapest capable model, and — optionally — cascade up only when a cheap model's answer is rejected.

## Config (`config/model_router.yaml`)

```yaml
tiers:
  t1_extract:    # qualify / type-detect / evidence-parse / enrich
    candidates:
      - {provider: deepseek, id: deepseek-chat,    in_per_mtok: 0.28, out_per_mtok: 0.42, rpm: 60}
      - {provider: claude,   id: claude-haiku-4-5, in_per_mtok: 1.00, out_per_mtok: 5.00, rpm: 50}
  t2_reason:     # expert-draft / tonnage-brief / resolution / narrative
    candidates:
      - {provider: deepseek, id: deepseek-reasoner, ...}
      - {provider: claude,   id: claude-sonnet-4-6, ...}
  t3_premium:    # Tribunal debate + constitutional critic ONLY
    candidates:
      - {provider: claude, id: claude-opus-4-8, ...}
roles:           # role → tier
  qualify: t1_extract
  debate:  t3_premium
default_tier: t1_extract
```

Model ids, USD/1M-token prices, and RPM all live in YAML — **code never hardcodes a model id**. Adding a provider (e.g. Gemini) is a YAML candidate + one branch in `ModelRouter._build_candidate`.

## Resolution + degradation

| Call | Behaviour |
|---|---|
| `router.for_role(role)` | `ModelSpec` of the tier's primary (cheapest) candidate |
| `router.chain_for_role(role)` | full cheap→premium candidate list |
| `router.build_for_role(role)` | builds the **first buildable** candidate — if `DEEPSEEK_API_KEY` is missing it degrades to the next (Claude) candidate, so a missing key never breaks a run |
| `router.build_for_role(role, cascade=True)` | wraps every buildable candidate in a `CascadingChatModel` that escalates cheap→premium on a rejected response |

The cascade-acceptance predicate defaults to "non-empty text"; callers needing confidence/validity-based escalation pass their own (`build_for_role(..., accept=fn)`).

## DeepSeek seam

DeepSeek speaks the OpenAI chat-completions protocol, so it reuses `_OpenAIChatAdapter` with a DeepSeek `base_url` + key (`build_deepseek_model`). `_OpenAIChatAdapter` gained `base_url` / `api_key` / `provider` params (default behaviour unchanged) — any OpenAI-compatible endpoint now works through the same code path. `OpenAICompatChatModel` wraps the adapter with the shared telemetry (`_observe_invoke`) + the per-role circuit breaker.

## Token isolation / rate limits

`RoleRateLimiter` is a thread-safe sliding-window RPM limiter keyed per `provider:model` (`rpm: 0` → unlimited). The `CascadingChatModel` acquires it per candidate, giving backpressure without one role starving another. Per-role $ budgets and the daily kill-switch land in M2 (BudgetGovernor).

## Flags

| Env | Default | Effect |
|---|---|---|
| `REOS_MODEL_ROUTER` | `0` | Opt-in router for swarm sub-agents (pipeline unaffected) |
| `REOS_MODEL_ROUTER_CASCADE` | `0` | Escalate cheap→premium on a rejected response |
| `DEEPSEEK_API_KEY` | unset | Enables the DeepSeek candidates; absent → routes degrade to Claude |
| `REOS_DEEPSEEK_MODEL` | `deepseek-chat` | Default DeepSeek model id |
| `REOS_DEEPSEEK_BASE_URL` | `https://api.deepseek.com/v1` | DeepSeek (OpenAI-compatible) endpoint |

## Assistant specialist model selection (`build_specialist_model`)

The conversational assistant's specialist sub-agents choose their model through `src/agentic_layer/assistant/specialists.py::build_specialist_model`, which maps each role to a tier defined in `src/agentic_layer/assistant/model_tiers.py`:

| Role | Tier |
| --- | --- |
| KG Analyst, Research, Financial specialists | `reason` |
| Supervisor (orchestrator), Report specialist | `planner` |
| Synthesis | `synthesis` |

The `deepseek` provider toggle puts every role on the `reason` tier.

`build_tier_model` resolves a tier through the unified provider layer when `REOS_SWARM_PROVIDER_LAYER` is on (the default) and the tier has no model pin: `planner` and `reason` map to `medium`, `synthesis` to `high`, on the `REOS_AI_PROVIDER` family (DeepSeek by default, so `deepseek-v4-pro` for all three). With a pin (`REOS_ASSISTANT_REASON_MODEL`, `REOS_ASSISTANT_PLANNER_MODEL`, `REOS_ASSISTANT_SYNTHESIS_MODEL`, `REOS_ASSISTANT_FAST_MODEL`, `REOS_ASSISTANT_HIGH_MODEL`) or with the provider layer off, the tier uses the pinned id or its table default (`planner`/`reason` `deepseek-v4-pro`, `fast` `deepseek-v4-flash`, `high`/`synthesis` `claude-opus-4-8`); a DeepSeek id that cannot be built (for example, no `DEEPSEEK_API_KEY`) degrades to `claude-opus-4-8`.

**Opus 4.8 temperature constraint** — `claude-opus-4-8` (and `4-7`, `4-6`, `4-5`) are listed in `_NO_TEMPERATURE_MODELS` in `claude_provider.py`. Passing `temperature` to these models raises an API error. `build_claude_chat_model` skips the `temperature` kwarg for any model in that set. All callers that use Claude Opus 4.8 (supervisor at 0.0, synthesis at 0.3, premium specialist at 0.0) go through `build_claude_chat_model`, so the temperature is silently dropped rather than causing a failure.

**`REOS_ASSISTANT_ORCHESTRATOR`** — `1` (default) activates the multi-agent `ConversationOrchestrator`; `0` forces the single-agent `PlatformAssistant` (fast / single-model mode, no specialist routing).

## See Also

- [Swarm Multi-Agent Architecture](swarm-multiagent-architecture.md) — where the router fits in the agent tree and the assistant specialist architecture.
- [Agentic Intelligence](agentic-intelligence.md) — the Claude role model.
- [Prompt Caching](prompt-caching.md), [API & Provider Strategy](../operations/api-strategy.md).
