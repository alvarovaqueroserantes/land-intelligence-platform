# Flow 1 — Multi-Agent AI Architecture

**Last Updated:** 2026-07-06

> **Status (2026-06-16): SHIPPED.** This document began as the target design (2026-06-05); all eight milestones (M1 Model Router → M8 SE-Asia profiles) landed between 2026-06-05 and 2026-06-16. The cockpit `/swarm` surface has since been extended with the **Graph tab** (WebGL KG view), the consolidated **Monitor tab** (Live + History with the run-session ledger), and the **Assistant tab** (agentic chat over the KG) — see §8 Cockpit Surface below and the Frontend — Swarm Surface record (docs-vault, 2026-07-18). It now reads as both the design rationale and the as-built reference. See the Current State §June 2026 record (docs-vault, 2026-07-13) and [Autonomous Land Swarm](autonomous-land-swarm.md) for the shipped surface, and [Model Router](model-router.md) for the routing layer.

**Research basis (2025–2026):** hierarchical orchestrator-worker + planner-executor MAS; cascade/route model selection (FrugalGPT, RouteLLM, cascade-routing, SCOPE); June-2026 model leaderboards; Google Maps Platform 2026 catalogue. (Citations in §11.)

> **TL;DR** — Flow 1 becomes a **3-layer tree**: a **Swarm Master** (global orchestrator) → **Region Planners** (one per active region, run in parallel) → **Specialist Desks** (one per asset class; each fans out **independent, parallel sub-agents**: Discover, Enrich, Estimate, Resolve). Every LLM call goes through a **Model Router** that picks the cheapest model that clears a confidence bar and **cascades up** only when needed — **DeepSeek/Gemini-Flash-Lite do the high-frequency extraction; Claude Opus 4.8 / GPT-5 are reserved for the Tribunal**. Each agent role has its **own LLM client + token budget + rate-limit pool**, so no agent can starve another. A **Mission Control** surface streams every step, token, and dollar by agent + model. Humans only steer (set regions, budgets, model tiers, approve generated experts) — **maximum agent output, minimum human/token input.**

---

## 1. Principles (the non-negotiables)

1. **Human-out-of-the-loop, human-on-the-loop.** No human in the execution path; humans only *steer/adapt* (regions, budgets, model tiers, approve auto-generated experts, halt). Min human + token input → max agent output.
2. **Build on what exists.** The shipped A1–A4 + B + P1–P5 components are the substrate; this design *re-labels and extends* them into the tree, it does not replace them.
3. **Parallel by default, lean orchestration.** Regions run in parallel; within a region, desks run in parallel; within a desk, sub-agents run in parallel. The orchestrator stays thin (research: independent MAS ≈ +58% tokens, centralized ≈ +285% — so push work to leaf executors, keep coordination cheap). [§11]
4. **Cheapest-capable model per task, cascade up only on doubt.** Route + cascade. [§11]
5. **Token isolation.** Every agent role has its own model client, its own per-minute token/RPM pool, and its own budget envelope, so one busy role can't exhaust another's quota.
6. **Everything observable via API keys.** Per-call token + cost telemetry, per agent + model + region, streamed to a Mission Control view (closes the known gap D-021: "no per-call LLM token/cost telemetry").
7. **Safe by default.** Shadow/off, hard budget ceilings, constitutional bounds on every generated number, generated experts drafted for one-click approval. (All already true today.)

---

## 2. The agent tree (target topology)

A **hierarchical orchestrator-worker** tree with a **planner-executor** core and **map-reduce parallel fan-out** at each level (LangGraph `Send`). [§11]

```
                          ┌──────────────────────────────────────────────┐
                          │ SWARM MASTER  (global orchestrator)           │
   steer (regions,        │  • region scheduler (A1 RegionSampler)         │
   budgets, model tiers,  │  • global BudgetGovernor + ModelRouter policy  │
   approvals) ──────────► │  • Mission Control telemetry bus               │
                          │  • map-reduce fan-out over N regions (parallel)│
                          └───────────────┬──────────────────────────────┘
            ┌─────────────────────────────┼─────────────────────────────┐   (parallel regions)
            ▼                             ▼                             ▼
   ┌──────────────────┐         ┌──────────────────┐         ┌──────────────────┐
   │ REGION PLANNER R1 │         │ REGION PLANNER R2 │   …     │ REGION PLANNER Rk │
   │ • land+country(A4)│         │  (one per active  │         │                  │
   │ • type detect (A2)│         │   H3 region)      │         │                  │
   │ • expert gap→A3   │         │                  │         │                  │
   │ • desk fan-out    │         │                  │         │                  │
   └────────┬─────────┘         └──────────────────┘         └──────────────────┘
            │ map-reduce over the region's detected asset classes (parallel desks)
   ┌────────┼───────────────┬───────────────────┐
   ▼        ▼               ▼                   ▼
 ┌────────────┐ ┌────────────┐ ┌────────────┐ ┌────────────┐
 │ INDUSTRIAL │ │RESIDENTIAL │ │ <generated │ │  …         │   SPECIALIST DESKS
 │ DESK       │ │ DESK       │ │  expert>   │ │            │   (one per asset class)
 └─────┬──────┘ └─────┬──────┘ └─────┬──────┘ └────────────┘
       │ each desk fans out independent sub-agents (parallel, own LLM client+budget):
       ├── DiscoverAgent   → tools: Google Places (Text/Nearby), Overpass, Brave
       ├── EnrichAgent     → tools: Google Place Details (reviews/photos/hours), Air Quality, Solar, Weather
       ├── ResolveAgent    → tools: Geocoding/Address Validation, Wikidata/GLEIF/OpenCorporates/ROR, KG blocking
       ├── EstimateAgent   → tools: specialist valuation model + registry enrichers + satellite size
       └── writes → SHARED KNOWLEDGE GRAPH (entities + edges, provenance)  ──► Mission Control

```

**Mapping to shipped code (so this is an *extension*, not a rewrite):**

| Tree node | Today (shipped) | Becomes / adds |
|---|---|---|
| Swarm Master | `SwarmConductor` (region loop + budget + telemetry) | + map-reduce region fan-out (parallel), global ModelRouter policy, Mission Control bus |
| Region Planner | the per-region branch of `_global_watchlist` + `RegionAssetClassDetector` (A2) + `GoogleReverseGeocoder` (A4) + `ExpertFactory` gap-fill (A3) | promote to a first-class **planner agent** that owns one region end-to-end and fans out desks in parallel |
| Specialist Desk | `AssetClassDesk` (binds a specialist, plans, gates budget) | fan out **4 independent sub-agents** instead of one monolithic discovery call |
| Discover / Enrich / Resolve / Estimate sub-agents | today these are *stages inside* `LandIntelAgent.build_maps_candidate_registry` | split into independently-scheduled, independently-budgeted agents (parallel) |
| Tools | `maps_provider`, `place_evidence`, `google_geocode`, enrichers, `kg_store` | + the remaining Google APIs (§7) |

---

## 3. Parallel execution model (per region)

Three nested fan-outs, all `asyncio`/worker-pool parallel, bounded by semaphores:

1. **Region fan-out** — Swarm Master runs up to `REOS_SWARM_REGION_CONCURRENCY` regions at once (map-reduce; each region is independent).
2. **Desk fan-out** — a Region Planner runs its detected asset classes' desks concurrently (`REOS_SWARM_DESK_CONCURRENCY`).
3. **Sub-agent fan-out** — within a desk, Discover/Enrich/Resolve/Estimate run as a small DAG: Discover → (Enrich ∥ Resolve) → Estimate; the independent branches run in parallel.

**Why this shape (research):** the planner-executor pattern decouples reasoning (planners) from high-throughput execution (desks/sub-agents) and scales the two layers independently; map-reduce fan-out is the standard parallel primitive (LangGraph `Send`). Keep the planner's own reasoning calls few and cheap; the *volume* is in the leaf executors, which are the cheap tier. [§11]

**Backpressure & isolation:** a global concurrency cap + per-provider rate limiters (Google, Brave, Overpass) + per-model-tier token-bucket limiters. A slow Google quota throttles only the Discover/Enrich tools, not the planners.

---

## 4. Token isolation (so nothing runs out of tokens)

Each **agent role** gets its own **`ModelClient`** instance carrying: a model selection, an API key (or key from a per-provider pool), a **dedicated token/RPM rate-limiter**, and a **role token budget** (per cycle/day). Independence is the point:

| Role | Own client? | Rate-limit pool | Budget envelope |
|---|---|---|---|
| Region Planner (type detect, gap reasoning) | yes | "planner" pool | small (few calls/region) |
| Discover sub-agent (query expand / qualify) | yes | "extract" pool (highest RPM) | bulk of LLM budget |
| Enrich sub-agent (review→evidence parse) | yes | "extract" pool | medium |
| Estimate sub-agent (valuation brief) | yes | "reason-mid" pool | medium |
| Tribunal (debate/critic) | yes | "reason-premium" pool | capped, high-value only |

A role that hits its limiter **queues** (or sheds to a cheaper model) instead of borrowing another role's quota. Multiple keys per provider can be pooled and round-robined to raise aggregate RPM. This generalizes the existing per-role Claude config (`REOS_CLAUDE_{REASONING,SUPERVISOR,DEBATE,…}_MODEL`) into a provider-agnostic, budgeted client registry.

---

## 5. Model Router — task → model (June 2026), with cascade

A central **ModelRouter** maps each *task* to a **tier**, picks the current best model in that tier from a **config matrix** (swappable as benchmarks move — never hardcode a model name in logic), and **cascades up** when a task's confidence/format check fails. "All models from all companies are usable" → the matrix is multi-provider.

| Task (where) | Frequency | Tier | June-2026 pick (primary → fallback) | Why |
|---|---|---|---|---|
| Candidate **qualification** (Discover) | very high | **T1 extract** | **DeepSeek V3.2** | cheapest capable; structured yes/no + category |
| Region **type detection** (A2 planner) | high (per region, cached/country) | **T1 extract** | DeepSeek V3.2 | short structured list |
| **Review→evidence** parse (Enrich) | high | **T1 extract** | DeepSeek V3.2 | extract pricing/area evidence |
| **Expert drafting** (A3) | low (novel types) | **T2 reason-mid** | DeepSeek V3 → Claude Haiku-class | needs keyword/bounds judgement |
| Specialist **valuation brief** (Estimate) | medium | **T2 reason-mid** | DeepSeek V3 | numerate reasoning + narrative |
| Entity **resolution** disambiguation | medium | **T2 reason-mid** | DeepSeek V3 | which records are the same entity |
| **Tribunal specialists** (logistics/chem/reg/env/community/contract) | low (high-value sites) | **T2/T3** | Claude Sonnet-class | domain reasoning |
| **CFO⇄Risk debate + Constitutional critic** | low | **T3 reason-premium** | **Claude Opus 4.8** → GPT-5 | adversarial, high-stakes verdict |
| **Narrative dossier** | low | **T2/T3** | Claude Sonnet | long-form writing |
| Region sampling / geocode / discovery HTTP / regex Tier-1 / corpus | constant | **T0 free** | *no LLM* | deterministic / API |

**Cascade rule:** start at the task's tier; if the output fails a cheap validator (schema invalid, low self-reported confidence, constitutional clamp triggered, or ambiguous), escalate one tier and retry (capped at 1–2 escalations). This is FrugalGPT/cascade-routing applied to our tasks. [§11]

**Config, not code:** a `config/model_router.yaml` (tier → ordered model list + per-model `{provider, id, $in, $out, rpm}`) drives the router; swapping DeepSeek V3.2 → V4 is a one-line edit. The existing `claude_provider.FallbackChatModel` already does provider fallback — generalize it to a `ProviderRouter` over OpenAI/Anthropic/Google/DeepSeek/together-style endpoints.

---

## 6. Cost model (where the money actually goes)

**Insight:** with T1 extraction on DeepSeek V3.2 / Gemini Flash-Lite, **LLM cost is tiny; the cost drivers are Google API calls and the (rare) premium Tribunal.** Illustrative per-candidate budget (order-of-magnitude, *estimates* — validate in the June test run):

| Cost line | Per candidate (≈) | Notes |
|---|---|---|
| Qualification LLM (T1, ~3k in/0.5k out @ DeepSeek V3.2) | **~$0.001** | the bulk count, but pennies |
| Google Places Text/Nearby (amortized per candidate) | **~$0.01–0.03** | discovery; the real driver |
| Google Place Details (Top-N only, reviews) | **~$0.02** | enrichment, gated to Top-N |
| Geocoding/Address Validation (cached, 1×/cell) | **~$0.000–0.005** | cached forever per cell |
| Estimate brief LLM (T2, Top-N only) | **~$0.002** | only qualified candidates |
| **Per-candidate all-in (typical)** | **~$0.03–0.06** | dominated by Google APIs |
| Tribunal (T3) **per high-value site** | **~$0.20–0.60** | only top sites, rare |

Rough scale: a 100 km region (~50–300 candidates) ≈ $2–15; a country sweep ≈ tens of $; a continent ≈ low hundreds of $ — dominated by Google quota, not LLM. Google's **$200/mo free credit** absorbs early runs.

---

## 7. Google APIs — the complete useful set (MAX), mapped to agents

| Google API | Used by | Adds |
|---|---|---|
| **Places (Text/Nearby Search)** | Discover | primary candidate discovery (live) |
| **Place Details** (reviews/photos/hours) | Enrich | reviews → Tier-1 evidence (live, A-phase) |
| **Places Aggregate** | Region Planner (A2) | **POI density per type per region** → empirical "what's numerous here" |
| **Geocoding (reverse)** | Resolve / A4 | land + per-region country (live, A4) |
| **Address Validation** | Resolve | canonical address → KG dedup blocking key |
| **Routes / Route Optimization / Distance Matrix** | (Phase 1 DCF, Flow 2) | real parcel-to-hub access cost |
| **Elevation** | (Phase 1 DCF) | real DEM gradient costing |
| **Air Quality** | Enrich / Environmental specialist | ambient-AQ hard rule + ESG signal |
| **Solar** | Enrich / DCF overlay | rooftop-solar ESG optionality |
| **Weather** | Estimate (seasonality) | seasonal market-activity feature (feeds temporal GNN) |
| **Pollen** | (agro context, optional) | crop/agro seasonality hints |
| **Map Tiles — Photorealistic 3D / 2D / Street View** | Mission Control map (B) | richer map + a visual-verify input for the facility verifier |
| **Roads** | Resolve | snap candidate access points |
| **Datasets** | Mission Control | host the candidate layer for the map at scale |

All enable on the existing key via the Console; wire each behind the same provider+flag+cost-unit+`tls_verify` pattern we already use (Places, Place Details, reverse-Geocode are done). Sequence per ROI: **Places Aggregate (A2) → Address Validation (dedup) → Air Quality/Solar/Weather (signals) → Routes/Elevation (Flow-2 DCF) → 3D Tiles (map polish).**

---

## 8. Cockpit Surface — `/swarm` (five tabs, as-built)

The `/swarm` cockpit (`SwarmSurface.tsx`) was extended after M8 with three additional tabs. The full five-tab surface is:

| Tab | Component | Status |
|---|---|---|
| **Map** | `SwarmMap` + `SwarmRunControl` | Shipped M5/M8 — world map of KG candidates + run launcher |
| **Monitor** | `MonitorPanel` | **New** — consolidates former "Insights" + "Mission Control" into Live \| History |
| **Graph** | `SwarmGraphPanel` | **New** — WebGL force-graph of the cross-run KG |
| **Report** | `SwarmReportPanel` | Shipped M5 — operator run report |
| **Assistant** | `SwarmAssistantPanel` | **New** — streaming agentic chat over the KG |

### Monitor tab (consolidated)

The former separate "Insights" and "Mission Control" tabs are replaced by a single **Monitor** tab with a **Live | History** segmented control. This removes the need for operators to switch between two separate tabs to understand what the swarm is doing and what it has done.

- **Live** — hero status card (running/idle, posture, countries, provider, elapsed, PIDs, inline Stop); plain-language throughput strip (cycles, regions, desks, KG entities, LLM calls); simplified spend; latest cycle card; collapsible **Advanced** (model mix + agent tree hidden by default).
- **History** — sortable session table (newest first) backed by the **run-session ledger** (`src/runtime/swarm/sessions.py`). Each row expands to its in-window cycle cards. Falls back to the raw cycle feed when no sessions are recorded yet.

**Run-session ledger** (`data/runtime/swarm/sessions.jsonl`): append-only, two events per session (`start` + `stop`), folded by `sessionId`. Derived outcomes (duration, cycles, regionsCovered, usdSpent, candidatesDiscovered) are computed at read time. Exposed via `GET /api/v1/swarm/sessions`. The `record_session_start` / `record_session_stop` calls are inserted into `swarm_service.start_swarm_run` / `stop_swarm_run`.

### Graph tab

A WebGL force-graph (`react-force-graph-2d`, `ssr: false`) over the cross-run KG. Server-side filter knobs: asset class, country, predicates, min-confidence, grown-since-run, node-cap. Headline KPIs + growth sparkline (top-right). Node click → detail card with Google Maps deep-link. See [Knowledge Graph — KG Read API](knowledge-graph.md#kg-read-api-cockpit-graph-tab) for the backend.

### Assistant tab

A persistent, multi-agent conversational platform (`src/agentic_layer/assistant/`) over the KG + Corporate KB + swarm telemetry. The assistant was upgraded from a single-agent ReAct loop to a **supervisor + 4 specialist + synthesis** pipeline (PRs #98–#101, 2026-06-17).

**Architecture (PR #99 — `orchestrator.py` / `specialists.py`):**

- `ConversationOrchestrator` — supervisor (Claude Opus 4.8, structured-output, temperature 0.0) routes each turn to ONE specialist via `SupervisorDecision` (thought + next_agent + instruction). Up to `MAX_ROUNDS = 4` specialist runs per turn. Degrades to `PlatformAssistant` (single-agent) if the supervisor is unavailable.
- Four `SpecialistAgent` workers, each a focused ReAct loop (max 3 steps) over a restricted toolset:
  - `kg_analyst` (reason tier: DeepSeek / Claude Sonnet fallback) — KG search, subgraph, charts, map, Cypher.
  - `research` (reason tier) — `web_search` (DuckDuckGo), `rag_retrieve` (Corporate KB).
  - `financial` (reason tier) — entity comparison, KG stats, swarm status, web search.
  - `report` (premium tier: Claude Opus 4.8) — report composition, entity comparison, charts, map, KG search.
- After all specialist rounds, a premium synthesis (Claude Opus 4.8, temperature 0.3) writes the grounded prose answer from the combined specialist scratchpad.
- `agent_start {agent, label, model}` / `agent_end {agent}` SSE frames bracket each specialist run; the cockpit groups tool steps under the specialist with a model badge.

**Conversation persistence (PR #98 — `conversation_store.py`):**

- `ConversationStore` protocol with two backends: `JsonConversationStore` (one JSON file per conversation at `data/runtime/conversations/`; default / offline) and `RedisConversationStore` (hash per conversation + ZSET index; enabled when `REOS_REDIS_URL` + `REOS_CONVERSATION_STORE=redis`). Redis construction failure falls back to JSON so the chat path never breaks.
- A conversation is `{id, title, createdAt, updatedAt, pinned, provider, messages: [turn]}`. Title is auto-derived from the first user message (max 80 chars). Ordered pinned-first, then most-recently-updated.
- `assistant_service.stream_assistant` emits a `conversation {id, title}` SSE frame first, creates or resumes the conversation, and appends the turn (user + assistant) after the stream completes.
- CRUD + search routes: `GET/POST /api/v1/assistant/conversations`, `GET /api/v1/assistant/conversations/search`, `GET/PATCH/DELETE /api/v1/assistant/conversations/{id}`. Delete is `RBAC_OPERATOR`-gated; all others `RBAC_ANALYST`.

**Conversation UX (PR #100 — `SwarmAssistantPanel.tsx` + `ConversationSidebar.tsx`):**

- Active conversation id persisted to URL `?c=<id>` via `nuqs`. Reload resumes the thread automatically.
- `ConversationSidebar`: resumable thread list, search, rename (Radix Dialog), pin toggle, delete (ConfirmDialog).
- Agent-orchestration timeline groups tool steps under their specialist with a model badge.
- Provider toggle gained **Auto** (recommended) in addition to Claude / DeepSeek.

**Artifact renderers + export (PR #101):**

- New: `MapArtifactCard` (MapLibre mini-map; PNG/PDF via GL canvas), `TableArtifactCard` (sortable DataTable; CSV export), `CodeArtifactCard` (syntax-highlighted via `react-syntax-highlighter`, lazy), `ImageArtifactCard` (forward-ready).
- Whole-conversation export: Markdown (pure assembler, unit-testable) + PDF (paginated `jspdf`).

Model: the KG Analyst, Research and Financial specialists run on the `reason` tier, the supervisor and the Report specialist on `planner`, synthesis on `synthesis`. By default every tier resolves through the provider layer to DeepSeek `deepseek-v4-pro`; `REOS_ASSISTANT_REASON_MODEL` and its per-tier siblings pin a model id (see [Model Router](model-router.md)). `REOS_ASSISTANT_ORCHESTRATOR=0` forces single-agent mode.

The cockpit interaction model as of 2026-07-18 is in Frontend — Assistant tab (docs-vault record); [API Reference §10d](../api/api-reference.md) lists the endpoints.

---

## 9. Mission Control — the monitoring surface (original M5 design)

Everything is observable; the operator watches, doesn't drive.

- **Per-call telemetry:** every LLM call emits `{agent_role, region, model, provider, tokens_in, tokens_out, $cost, latency, cascade_level, outcome}`; every API call emits `{api, units, $cost}`. Streamed to a `swarm_telemetry.jsonl` bus + aggregated.
- **Live views (cockpit, extends the `/swarm` Insights + Map tabs):**
  - **Spend** — $ by provider (Google vs each LLM tier), today vs budget, burn rate, projected day-end; per-region $ and per-asset-class $.
  - **Throughput** — regions/hour, candidates/hour, KG growth rate (new entities/edges per hour), per-continent coverage %.
  - **Agent tree live** — which planners/desks/sub-agents are active, queued, throttled, or errored (the tree in §2, lit up).
  - **Model mix** — call counts + $ by model + cascade-escalation rate (how often T1 had to escalate — a quality signal).
  - **Map (B)** — candidates filling in by region/asset_class/tier.
- **Steering controls (human-on-the-loop):** set region scope/order, daily $ ceiling + per-provider caps, model-tier matrix, pause/resume, approve generated experts. All via config + cockpit; all via API keys.

This is the "Intelligence State Report" generator the PO sprint needs (July 10–20): it already has the numbers — discovered count, cost, model mix, accuracy proxy (evidence-tier distribution).

---

## 10. How it maps onto the current code (incremental, keep everything)

The tree is a **re-organization + extension** of shipped components — no throwaway:

- **Swarm Master** = `SwarmConductor` + a new async region fan-out (`asyncio.gather` over `RegionSampler.next_regions(N)`), the `ModelRouter` policy object, and the telemetry bus.
- **Region Planner** = extract the per-region body of `_global_watchlist` into a `RegionPlanner` that owns A4 (country) → A2 (types) → A3 (gap-fill) → desk fan-out for one region.
- **Specialist Desk** = `AssetClassDesk`, but its single discovery call becomes a 4-sub-agent DAG (Discover/Enrich/Resolve/Estimate), each with its own `ModelClient`.
- **Sub-agents** = thin wrappers around the *existing* logic in `LandIntelAgent` (discovery cascade, qualify, Place-Details enrich, specialist valuation, KG persist) — refactored from inline stages into independently-callable, independently-budgeted units. The real pipeline still does the work (consistency preserved).
- **ModelRouter / ModelClient** = generalize `claude_provider.FallbackChatModel` into a provider-agnostic router driven by `config/model_router.yaml`; keep the 7 Claude roles as the premium-tier defaults.
- **BudgetGovernor** = extend to per-provider $ envelopes + daily kill-switch.
- **Tribunal** = `graph/workflow.py` unchanged; just pinned to the T3 tier and gated to high-value candidates.

Nothing about A1–A4 + B changes behaviorally; they get *promoted into roles* and *parallelized*.

---

## 11. Phasing (M1-M8 shipped; as-built summary)

All milestones shipped 2026-06-05 → 2026-06-16:

1. **M1 — ModelRouter + per-role ModelClient registry** — `config/model_router.yaml`, provider-agnostic router, per-role budgets + rate-limiters; DeepSeek wired alongside Claude.
2. **M2 — Per-call cost/token telemetry** — `swarm_telemetry.jsonl` bus; closes D-021.
3. **M3 — RegionPlanner + async fan-out** — parallel regions + desks with concurrency + backpressure knobs.
4. **M4 — Desk sub-agent DAG** — Discover/Enrich/Resolve/Estimate split, parallel branches.
5. **M5 — Mission Control cockpit** — spend/throughput/agent-tree/model-mix views on `/swarm`.
6. **M6 — Google API expansion** — Address Validation, Air Quality, Solar, Elevation, Routes providers.
7. **M7 — Extended SE-Asia autonomous run** — measured quality, KG growth, cost numbers.
8. **M8 — SE-Asia swarm profiles** — `config/swarm_profiles/se_asia*.yaml` with cost levers.

Post-M8 cockpit additions (Monitor consolidation + Graph tab + Assistant tab): see §8 above.

---

## 12. Research basis (2025–2026)

- **Orchestration patterns:** [LLM Agent Architectures in 2026](https://futureagi.com/blog/llm-agent-architectures-core-components/) (orchestrator-worker ≈70% of prod; supervisor/hierarchical; swarm); [Multi-Agent Systems Explained — 2026 Patterns](https://decodethefuture.org/en/multi-agent-systems-explained/); [Planner–Executor for high-throughput screening](https://arxiv.org/abs/2604.07681) (central planner + parallel executor swarm over shared MCP); token-overhead figures (~58% independent / ~285% centralized) from the same body of work. LangGraph map-reduce (`Send`) for parallel sub-graphs.
- **Self-organizing / dynamic-agent:** [AgentNet](https://arxiv.org/pdf/2504.00587), [ReSo](https://aclanthology.org/2025.emnlp-main.808.pdf), [AutoAgents](https://arxiv.org/html/2309.17288v3) (dynamic expert generation — our A3).
- **Model routing / cascading:** [Dynamic Model Routing and Cascading survey (2026)](https://arxiv.org/abs/2603.04445), [A Unified Approach to Routing and Cascading](https://openreview.net/forum?id=AAl89VNNy1), [UCCI cascade routing](https://arxiv.org/html/2605.18796), [FrugalGPT](https://arxiv.org/abs/2305.05176), [xRouter (RL cost-aware orchestration)](https://arxiv.org/html/2510.08439v1).
- **KG construction/provenance:** [GraphRAG production 2025](https://medium.com/@claudiubranzan/from-llms-to-knowledge-graphs-building-production-ready-graph-systems-in-2025-2b4aff1ec99a), [large-scale KG construction](https://arxiv.org/html/2507.03226v2), [KG-Agent](https://arxiv.org/pdf/2402.11163).
- **Models (June 2026):** [Artificial Analysis leaderboard](https://artificialanalysis.ai/leaderboards/models), [pricepertoken](https://pricepertoken.com/), [BenchLM pricing](https://benchlm.ai/llm-pricing) — Claude Opus 4.8 (#1), GPT-5, Gemini 3.1 Pro, Grok 4, DeepSeek V3.2, GLM-5; cheap workhorses DeepSeek V3.2 / Gemini 3.1 Flash-Lite / DeepSeek V3.
- **Google Maps Platform (2026):** [APIs by platform](https://developers.google.com/maps/apis-by-platform), [Environment APIs](https://blog.google/products/maps/google-maps-apis-environment-sustainability/), [pricing/SKU guide](https://nicolalazzari.ai/articles/understanding-google-maps-apis-a-comprehensive-guide-to-uses-and-costs).
