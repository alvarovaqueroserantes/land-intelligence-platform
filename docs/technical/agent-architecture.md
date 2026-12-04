# Platform LandIntel — Agent Architecture (canonical)

**Last Updated:** 2026-07-18
**Status:** the single canonical description of the Platform agent subsystem, reconciled to the code on `dev` + the `feature/agent-backbone` consolidation. Supersedes the scattered agent docs for the *as-built* picture; the external reference that seeded the backbone patterns is Agent Architecture — Agentic Frameworks Calculator (docs-vault record, 2026-07-17; a different product — do not treat its file paths as Platform). Adoption plan + progress: Agent Backbone Roadmap (docs-vault record, 2026-07-17).

> **Code is the source of truth.** Anything not verifiable from the repo is marked `not confirmed`.

## Platform invariants
1. **No AI calculates money.** LLMs propose *inputs*; the deterministic engine (`src/business_case/land_valuation.py`, `land_valuation_specialist.py`) computes GDV/value. Change-set valuation deltas are computed server-side by that engine; the cockpit renders, never computes.
2. **Provider-agnostic tiers.** Agents reference an abstract tier (`low|medium|high`) or role, never a model id; `build_provider()` resolves it at call time.
3. **Human confirms effects.** Agent-initiated writes are *proposed*; nothing is applied without explicit confirmation (approval card / change-set confirm).
4. **Additive + flag-gated migrations.** Every consolidation step defaults OFF and is byte-identical until flipped, so `dev` stays releasable.

## The three agent systems (as-built)
| System | Where | Pattern | Output |
|---|---|---|---|
| **A. Discovery Swarm** | `src/runtime/swarm/` + `src/agentic_layer/land_discovery_orchestrator.py` | Deterministic fan-out scheduler (SwarmConductor → RegionPlanner → AssetClassDesk) → a 9-stage discovery DAG (`_STAGES`: catalyst_scout → spatial_microstructure → topology_void → market_sweep → listing_deep_extract → coordinate_enrichment → geo_audit_vision → temporal_change_detector → relational_kg_graft) | scored land candidates → Neo4j KG |
| **B. LangGraph Tribunal (V6 Cognitive Board)** | `src/agentic_layer/graph/` | Real LangGraph hub-and-spoke: supervisor → specialists (data/logistics/chemistry/regulatory/environmental/community/contract) + CFO⇄Risk adversarial debate + constitutional critic + ensemble → synthesizer | `InvestmentVerdict` |
| **C. Conversational Assistant** | `src/agentic_layer/assistant/` | 4 runtimes (single ReAct / multi supervisor+specialists / swarm planner-tree / graph LangGraph); tool-use today via structured-output planning, migrating to native | SSE chat + gated actions |

## The four backbone layers
These are the consolidation this architecture adopts (see the roadmap for phase status).

### 1. Provider layer — `src/agentic_layer/providers/` ✅ shipped (Phase 1A)
- `AIProvider` ABC (`base.py`) with a **single middleware envelope** — circuit breaker (`runtime/llm_circuit_breaker`) → rate limit (`RoleRateLimiter`) → jittered retry (`runtime/llm_retry`) → telemetry (`runtime/llm_telemetry`) → cassette (`runtime/llm_cassette`) — wired **once** for every provider (vs the old per-wrapper duplication).
- Neutral tool primitives (`tooling.py`): `ToolSpec/ToolCall/ToolResult/AssistantTurn` + transcript; **native tool-use** for Anthropic/OpenAI/DeepSeek (`tool_choice="auto"` always).
- `build_provider(*, role|tier, temperature, max_tokens)` (`factory.py`) over `config/model_router.yaml` v2 (`provider_layer:`), with an alias table reconciling the 4 legacy tier vocabularies → `low|medium|high`. Auto-selection anthropic→openai→deepseek by key presence; Gemini is a drop-in extension point.
- `run_agent` (`agent_loop.py`): shared native tool-loop (parallel dispatch, budgets, DeepSeek repeat-guard) with automatic **structured-output fallback**.
- `LangChainCompat` (`compat.py`): `.invoke/.with_structured_output/.stream` shim — the migration bridge (async→sync via the loop-aware `_run`).
- **Adoption:** Tribunal routes through it behind `REOS_TRIBUNAL_PROVIDER_LAYER` (Phase 1B ✅). Swarm/assistant native-tool-use migration + real SSE + Gemini are Phase 1C–1F (deferred to a keyed session for cassette byte-parity).

### 2. Agent-definitions library — `src/agentic_layer/catalog/` + `config/agent_catalog.yaml` ✅ shipped (Phase 2)
- One editable catalog of `AgentDefinition{system, kind, autonomy, tier, stage, role(additive), system_prompt, tools, ...}` governing **all three** systems (39 defs: 17 assistant + 10 discovery + 12 tribunal).
- YAML seed + JSON override (`catalog_overrides.py`, legacy model-pin fold; lru_cache seed-only + 5s-TTL fresh override reads). `scripts/generate_agent_catalog.py` keeps the seed byte-stable (`--check`).
- Drives **model (tier) + prompt (additive role) only** — never topology (a guard test asserts `{d.stage} == set(_STAGES)`). Flag-gated per system: `REOS_CATALOG_GOVERNS_{ASSISTANT,TRIBUNAL,DISCOVERY}` (default OFF).
- Cockpit editing of tier/role/prompt/tools/stage via `agent_registry_service.update_agent` (enum + stage + tools validation + prompt-injection guardrails + audit) → `PATCH /assistant/agents/{name}` → `InspectorAgents.tsx`.

### 3. Change-set safe-mutation engine — `src/agentic_layer/changeset/` ✅ shipped (Phase 3)
- `ChangeOp/ChangeSet` → `dry_run` (always rolls back, flags first failing op) → per-field **diff** with server-side deterministic valuation delta → confirm (typed-confirm for deletes) → **atomic apply** → **snapshot-undo** + `agent_action` audit.
- `MutationBackend` abstraction over heterogeneous stores (JSON KG / Neo4j / Postgres / registries; snapshot = rollback for non-transactional stores; single-backend-per-changeset in v1). Reconciles with `ApprovalGate` (shared registry schema).
- Cockpit `ChangeList/DiffCard/ConfirmBar` extends `ActionsPanel`; API `POST /api/v1/assistant/changeset/{dry-run,apply,undo}`. Dark-launched behind `REOS_CHANGESET_ENGINE` (+ `REOS_AGENT_ACTIONS_ENABLED`), both default OFF.

### 4. Tool-loop + protocols — MCP + AG-UI
- MCP host (`assistant/mcp_host.py`, in-memory FastMCP + `config/mcp_servers.yaml`) supplies `ToolSpec`s to the provider tool-loop; AG-UI (`assistant/protocol/agui.py`) maps internal events to the standard for streaming + human-in-the-loop. These align with the 2026 protocol stack (MCP=tools, AG-UI=agent↔UI, router pattern for model selection).

## Cockpit backbone surface (2026-07-18)

The `/swarm` cockpit now surfaces the backbone in four places, all flag-gated and composing existing `ui-v2` primitives + `--platform-*` tokens. No new top-level tabs were added; all new views are segmented sub-views within existing tabs.

### Default-ON surfaces (deterministic/keyless)

| Cockpit location | New sub-view | What it shows |
|---|---|---|
| Monitor → **Backbone** segment | `BackbonePanel` | `ProviderHealthPanel` (StatusPill ready/warming/down per provider via `GET /api/v1/providers/health-live`), `RoutingMatrixPanel` (DataTable role→tier→candidates + $/Mtok + keyPresent via `GET /api/v1/providers/routing`), `CostAttributionPanel` (byProvider/byRole/byRegion from already-fetched telemetry — no new poll). |
| Report → **Decision** segment | `TribunalPanel` + `VerdictCard` + `DebateTranscript` | Tribunal `InvestmentVerdict` + CFO/Risk debate, previously written to `04_agentic/investment_verdict.json` but unreachable from the cockpit. Activates the previously-dead `verdict-*` `StatusPill` variants. Scoped to the latest run. |
| Assistant → **Agent Console** | `InspectorAgents` + `agentconsole/{SystemPromptEditor, ToolsMultiSelect, StageSelect, GovernanceBanner}` | System-prompt / tools / stage are real editors (backend validation via `PATCH /api/v1/assistant/agents/{name}`). `GovernanceBanner` warns when `REOS_CATALOG_GOVERNS_*` is `false` (edits inert). Provider + $/Mtok cost badge mapped from the routing matrix. |
| Settings → **Backbone** segment | `BackboneFlagsPanel` | Grouped flag matrix (governance / safe-mutation / provider-layer / native-tools / observability) with a `needsKeys` cue cross-referenced from `/providers/health`. |

### Change-set curation (default-ON; RBAC + confirm + snapshot-undo remain the barriers)

A reusable `useChangeSet` hook + `ChangeSetReview` component implements dry-run → diff → confirm → atomic apply → snapshot-undo toast. Mounted in two locations:

- **Graph node card** (`CurateEntitySheet.tsx`) -- curate a KG entity directly from the knowledge-graph view.
- **Report / Decision row action** -- curate the KG entity referenced by a tribunal verdict row.

Both paths call `POST /api/v1/assistant/changeset/{dry-run,apply,undo}`. The server-side deterministic valuation delta is rendered in the diff card; the cockpit never computes money (Platform Invariant 1). `ActionsPanel` is refactored onto `ChangeSetReview` (no divergent copy).

### Flag split

| Group | Flags | Default | Rationale |
|---|---|---|---|
| governance | `REOS_CATALOG_GOVERNS_{ASSISTANT,TRIBUNAL,DISCOVERY}` | **ON** | Byte-stable seed ⇒ behaviour-equivalent; deterministic/reversible; no keys. |
| safe-mutation | `REOS_CHANGESET_ENGINE`, `REOS_AGENT_ACTIONS_ENABLED` | **ON** | RBAC + confirm + snapshot-undo + audit remain the barriers; kill switch still hard-disables at explicit `0`. |
| provider-layer | `REOS_TRIBUNAL_PROVIDER_LAYER`, `REOS_SWARM_PROVIDER_LAYER`, `REOS_LANDINTEL_PROVIDER_LAYER`, `REOS_ASSISTANT_SSE_PROVIDER_LAYER`, `REOS_MODEL_ROUTER_CASCADE` | OFF (`needsKeys`) | Routes live LLM calls; requires provider keys + keyed cassette parity. |
| native-tools | `REOS_ASSISTANT_NATIVE_TOOLS` | OFF (`needsKeys`) | SSE shape change; requires correlation fix + parity. |
| observability | `REOS_TRACE_ENABLED` | OFF | Operator discretion (perf-sensitive). |

All defaults are canonical in `src/runtime/backbone_flags.py` (`backbone_flag_enabled(key)`). Gate call-sites + `guardrails.actions_enabled` + `changeset.flags.changeset_engine_enabled` all route through that function — the flag matrix and the gates never drift.

### Native tool-use `tool_use_id` correlation (back-compat)

`REOS_ASSISTANT_NATIVE_TOOLS` remains operator-gated, but the SSE protocol is back-compat regardless: `tool_call` / `tool_result` events now carry an optional `id` field. The cockpit (`useAssistantChat` + `swarmTree`) match by id first, name-match fallback. The backend native `_dispatch` emits `id=call.id`; the AG-UI mapper echoes `toolCallId`.

## Human-in-the-loop gates
- **Discovery ApprovalGate** (`approval_gate.py`) — batch candidate approval between Phase 0 and Phase 1 (auto / manifest / interactive-CLI / API-callback).
- **Cognitive CircuitBreaker** (`runtime/circuit_breaker.py`) — automatic gate before ALNS on cognitive/RAG/LLM failure.
- **Change-set confirm** — per-agent-action approval with diff + typed-confirm + snapshot-undo (Phase 3).

## See Also
- [Swarm Multi-Agent Architecture](swarm-multiagent-architecture.md) · [Agentic Intelligence](agentic-intelligence.md)
- Dated records in docs-vault: Agent Backbone Roadmap (2026-07-17) · Agent Platform (2026-07-06) · Agents Overview (2026-07-06) · Production Readiness (2026-07-17)
