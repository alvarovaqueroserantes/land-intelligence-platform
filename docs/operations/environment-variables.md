# Environment Variables: Complete Technical Reference

**Last Updated:** 2026-07-18
**Scope:** All Platform LandIntel platform environment variables for exhaustive feature activation.

This is the **definitive reference** for configuring the platform to unlock all technical and agentic capabilities. Every variable documented here controls a specific platform behavior, model selection, provider routing, acceleration, or operational mode.

## Research-Roadmap Feature Flags (Quick Reference)

| Variable | Default | Effect | Deep dive |
|---|---|---|---|
| `REOS_USE_H3_SCREENING` | `0` | Enable H3 multi-resolution screening graph (Step 10) | [H3 Spatial Screening](../technical/spatial-intelligence-workflow.md) |
| `REOS_H3_SCREENING_RESOLUTION` | `6` | Coarse cell resolution (~36 km2) | -- |
| `REOS_ELEVATION_PENALTY_ALPHA_UP` | `1.0` | Uphill elevation cost knob (Step 11) | Pipeline Stages section 1.1A (docs-vault record, 2026-07-06) |
| `REOS_ELEVATION_PENALTY_ALPHA_DOWN` | `0.7` | Downhill elevation cost knob | -- |
| `REOS_ROAD_NETWORK_REFRESH_DAYS` | `7` | OSRM tile TTL in days (Step 12) | -- |
| `REOS_GNN_TEMPORAL` | `0` | 12-dim temporal encoder (Step 14) | GNN Training |
| `REOS_GNN_HETERO` | `0` | RGCN heterogeneous backbone (Step 15) | -- |
| `REOS_GATV2_LOAD_LATEST` | `0` | Load latest fine-tuned GATv2 weights (Step 13) | -- |
| `REOS_TRIBUNAL_ENSEMBLE_RUNS` | `1` | N-run tribunal consensus (Step 8.4) | [Tribunal Ensemble](../technical/agentic-intelligence.md) |
| `REOS_TRIBUNAL_CRITIC_ENABLED` | `1` | TR1-TR4 hard-rule enforcement (Step 8.3) | -- |
| `REOS_FACILITY_VERIFIER_VISUAL` | `0` | Sentinel-2 + Claude Vision + SAR verifier (Step 9) | Facility Verifier |
| `REOS_VECTOR_STORE` | unset (`faiss`) | `pgvector` swaps RAG to Postgres (Step 7) | [Persistence Layer](../technical/persistence-layer.md) |
| `REOS_KG_STORE` | unset (JSON) | KG backend: `postgres` -> `PostgresKGStore`; `neo4j` -> `Neo4jKGStore` (native graph DB, B0) | [Knowledge Graph](../technical/knowledge-graph.md) |
| `NEO4J_URI` | unset | Neo4j connection URI when `REOS_KG_STORE=neo4j` (AuraDB: `neo4j+s://...`) | [Knowledge Graph](../technical/knowledge-graph.md) |
| `NEO4J_USERNAME` | unset | Neo4j username (alias `NEO4J_USER`) | -- |
| `NEO4J_PASSWORD` | unset | Neo4j password | -- |
| `NEO4J_DATABASE` | `neo4j` | Neo4j database name | -- |
| `REOS_MEMORY_BACKEND` | `sqlite` | `postgres` swaps agentic memory to Postgres | -- |
| `REOS_MODEL_ROUTER` | `0` | Opt-in tiered Model Router for swarm sub-agents (M1) | [Model Router](../technical/model-router.md) |
| `REOS_MODEL_ROUTER_CASCADE` | `0` | Escalate cheap->premium on a rejected response (M1) | [Model Router](../technical/model-router.md) |
| `DEEPSEEK_API_KEY` | unset | Enables DeepSeek (OpenAI-compatible) extraction tiers; absent -> routes degrade to Claude | [Model Router](../technical/model-router.md) |
| `REOS_DEEPSEEK_MODEL` | `deepseek-chat` | Default DeepSeek model id | -- |
| `REOS_DEEPSEEK_BASE_URL` | `https://api.deepseek.com/v1` | DeepSeek endpoint (OpenAI-compatible) | -- |
| `REOS_CACHE_CONTROL_MIN_CHARS` | `4096` | Prompt-caching floor; raise to `8192` for Haiku | [Prompt Caching](../technical/prompt-caching.md) |
| `REOS_LANDINTEL_TIER_SCHEDULE_KM` | `25,50,75` | Discovery tier radii (today / sweet-spot / full-power) | -- |
| `REOS_TENANT_ID`, `REOS_WORKSPACE_ID`, `REOS_PROJECT_ID` | `default` | Multi-tenant scope across persistence layers | -- |

For the full reference of all variables, see the categorised sections below.

---

## Table of Contents

1. [Essential API Keys](#1-essential-api-keys)
2. [LLM Model Selection and Routing](#2-llm-model-selection--routing)
3. [Maps and Discovery Providers](#3-maps--discovery-providers)
4. [Agentic and Reasoning Configuration](#4-agentic--reasoning-configuration)
5. [GPU and Acceleration](#5-gpu--acceleration)
6. [Pipeline Optimization and Heuristics](#6-pipeline-optimization--heuristics)
7. [OSM/Network Graph Configuration](#7-osmnetwork-graph-configuration)
8. [RAG and Knowledge Base](#8-rag--knowledge-base)
9. [Topology and Spatial Modes](#9-topology--spatial-modes)
10. [Execution Backend and Deployment](#10-execution-backend--deployment)
11. [Runtime and Memory Management](#11-runtime--memory-management)
12. [Feature Flags and Testing](#12-feature-flags--testing)
13. [Frontend Configuration](#13-frontend-configuration)
14. [Advanced Debugging and Observability](#14-advanced-debugging--observability)
15. [Autonomous Land Scouting Swarm](#15-autonomous-land-scouting-swarm-experimental)
16. [Google Place Details Enrichment](#16-google-place-details-enrichment-experimental-p3)

---

## 1. Essential API Keys

These variables are **required** to unlock core agentic and discovery capabilities.

### `CLAUDE_API_KEY` (Required for Full Platform)
- **Type:** String (API key)
- **Provider:** Anthropic
- **Purpose:** Enable Claude models for all agentic reasoning, tribunal, chat, and LandIntel discovery
- **Default:** None (required)
- **Usage:** `export CLAUDE_API_KEY="sk-ant-..."`
- **Impact:** Without this, cloud LLM features fail closed by default. OpenAI is used only when `REOS_LLM_FALLBACK_ENABLED=1`.
- **Aliases:** `ANTHROPIC_API_KEY` (legacy)

### `OPENAI_API_KEY` (Optional Fallback Provider)
- **Type:** String (API key)
- **Provider:** OpenAI
- **Purpose:** Optional fallback LLM provider when Claude unavailable; used for chat and discovery scoring only when fallback is explicitly enabled
- **Default:** None (optional)
- **Usage:** `export OPENAI_API_KEY="sk-proj-..."`
- **Impact:** Has no runtime effect unless `REOS_LLM_FALLBACK_ENABLED=1`
- **Aliases:** `OPEN_AI_API_KEY` (legacy)

### `REOS_LLM_FALLBACK_ENABLED` (OpenAI Failover Control)
- **Type:** Boolean (`0` | `1`, `false` | `true`)
- **Default:** `0`
- **Purpose:** Explicitly opt in to OpenAI failover when Claude is missing or errors
- **Usage:** `export REOS_LLM_FALLBACK_ENABLED="1"`
- **Impact:** When unset or false, Claude errors are surfaced to the operator and OpenAI keys are not propagated to spawned tribunal processes.

### `REOS_API_KEY` (Platform Authentication)
- **Type:** String (API key)
- **Purpose:** Future production authentication for FastAPI routes
- **Default:** None (validation disabled in PoC)
- **Usage:** `export REOS_API_KEY="..."`
- **Impact:** Currently not enforced; future RBAC integration point

---

## 2. LLM Model Selection and Routing

Control which specific Claude/OpenAI models are used for different reasoning tasks.

### `REOS_CLAUDE_MODEL` (Primary Reasoning Model)
- **Type:** String (model identifier)
- **Default:** `claude-sonnet-4-6`
- **Options:** `claude-opus-4-7`, `claude-sonnet-4-6`, `claude-haiku-4-5-20251001`
- **Purpose:** Default Claude model for most agentic tasks
- **Usage:** `export REOS_CLAUDE_MODEL="claude-opus-4-7"`
- **Impact:** Controls cost/quality trade-off for tribunal, LandIntel, and synthesis agents
- **Recommendation:** Use Opus for high-quality investment analysis; Sonnet for speed/cost balance

### `REOS_CLAUDE_REASONING_MODEL` (Deep Analysis)
- **Type:** String (model identifier)
- **Default:** Same as `REOS_CLAUDE_MODEL`
- **Purpose:** Specialized model for extended reasoning on complex spatial/financial decisions
- **Usage:** `export REOS_CLAUDE_REASONING_MODEL="claude-opus-4-7"`
- **Impact:** Powers debate orchestrator and financial risk analysis
- **Recommendation:** Set to Opus for production investment decisions

### `REOS_CLAUDE_SUPERVISOR_MODEL` (Workflow Orchestration)
- **Type:** String (model identifier)
- **Default:** Same as `REOS_CLAUDE_MODEL`
- **Purpose:** LangGraph supervisor node that routes to specialist agents
- **Impact:** Cost control point; can use Haiku for lightweight routing if needed

### `REOS_CLAUDE_DEBATE_MODEL` (Multi-Agent Consensus)
- **Type:** String (model identifier)
- **Default:** Same as `REOS_CLAUDE_MODEL`
- **Purpose:** Model used in debate rounds when agents disagree on investment viability
- **Impact:** Determines quality of conflict resolution in tribunal

### `REOS_CLAUDE_VLM_MODEL` (Vision Tasks)
- **Type:** String (model identifier)
- **Default:** Same as `REOS_CLAUDE_MODEL`
- **Purpose:** Vision-language model for document analysis (PDFs, maps, screenshots)
- **Impact:** Powers RAG document understanding and satellite image analysis
- **Recommendation:** Use Opus for high-fidelity document parsing

### `REOS_CLAUDE_NARRATIVE_MODEL` (Report Generation)
- **Type:** String (model identifier)
- **Default:** `claude-sonnet-4-20250514`
- **Purpose:** Specialized model for investment memo generation and narrative synthesis
- **Impact:** Quality of investment memo writing and explanation quality
- **Recommendation:** Opus for premium memos; Sonnet for rapid generation

### `REOS_CLAUDE_UTILITY_MODEL` (Lightweight Tasks)
- **Type:** String (model identifier)
- **Default:** `claude-haiku-4-5-20251001`
- **Purpose:** Cost-optimized model for simple tasks: parsing, classification, formatting
- **Impact:** Direct cost savings on high-volume classification tasks
- **Recommendation:** Keep as Haiku for cost optimization

### `REOS_CLAUDE_FAST_MODEL` (Rapid Response)
- **Type:** String (model identifier)
- **Default:** Same as `REOS_CLAUDE_REASONING_MODEL`
- **Purpose:** Fast-inference model for interactive what-if queries
- **Impact:** Chat response latency and cost per what-if calculation
- **Recommendation:** Use Sonnet or Haiku for sub-second response targets

### `REOS_OPENAI_MODEL` (OpenAI Fallback)
- **Type:** String (model identifier)
- **Default:** `gpt-4o-mini`
- **Options:** `gpt-4o`, `gpt-4-turbo`, `gpt-4o-mini`, `gpt-3.5-turbo`
- **Purpose:** Fallback model when Claude APIs unavailable and `REOS_LLM_FALLBACK_ENABLED=1`
- **Impact:** Determines fallback inference cost and quality
- **Recommendation:** Use `gpt-4o-mini` for cost-effective fallback

### `REOS_EMBEDDING_MODEL` (Vector Embeddings)
- **Type:** String (Hugging Face model identifier)
- **Default:** `sentence-transformers/all-MiniLM-L6-v2`
- **Options:** `sentence-transformers/all-mpnet-base-v2` (better), `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (multilingual)
- **Purpose:** Embedding model for RAG document indexing and semantic search
- **Impact:** RAG retrieval quality and memory footprint
- **Recommendation:** Use `all-mpnet-base-v2` for production RAG (better quality)

### `REOS_LLM_ROUTING_MODE` (Provider Selection Strategy)
- **Type:** String (`balanced` | `cost` | `quality` | `latency`)
- **Default:** `balanced`
- **Purpose:** Records high-level LLM routing intent. It does not override fail-closed provider policy.
- **Usage Options:**
  - `balanced`: Use Claude by default; OpenAI fallback still requires `REOS_LLM_FALLBACK_ENABLED=1`
  - `cost`: Prefer OpenAI unless Claude required for reasoning depth
  - `quality`: Always prefer Claude (highest quality)
  - `latency`: Prefer fastest provider per model family
- **Impact:** Total inference cost and response latency
- **Recommendation:** `balanced` for production; `quality` for investment decisions

### `REOS_LLM_TIMEOUT_SECONDS` (Claude Request Timeout)
- **Type:** Float (seconds)
- **Default:** `35`
- **Range:** `10-300`
- **Purpose:** Maximum wait time for Claude API responses
- **Impact:** Prevents hung requests; too low causes false timeouts
- **Recommendation:** `40` for normal load; `60` for complex reasoning

### `REOS_OPENAI_TIMEOUT_SECONDS` (OpenAI Request Timeout)
- **Type:** Float (seconds)
- **Default:** `45`
- **Range:** `10-300`
- **Impact:** OpenAI fallback timeout independent from Claude when fallback is enabled
- **Recommendation:** Slightly higher than Claude timeout for consistency

### `REOS_LLM_MAX_RETRIES` (Retry Policy)
- **Type:** Integer
- **Default:** `1`
- **Range:** `0-5`
- **Purpose:** Number of retry attempts for failed LLM calls
- **Impact:** Resilience vs. latency trade-off
- **Recommendation:** `2` for production; `0` for testing

### `REOS_ASSISTANT_ORCHESTRATOR` (Assistant Multi-Agent Mode)
- **Type:** Boolean (`1`/`0`)
- **Default:** `1`
- **Purpose:** When on, the cockpit Assistant runs the multi-agent **orchestrator** (supervisor -> KG/research/financial/report specialists). Set `0` for the single-agent "fast" path.
- **Source:** `src/api/assistant_service.py`, `src/agentic_layer/assistant/orchestrator.py`

### `REOS_ASSISTANT_REASON_MODEL` (Assistant Reasoning Tier)
- **Type:** String
- **Default:** unset -> the tier resolves through the provider layer (`REOS_SWARM_PROVIDER_LAYER`, default on; DeepSeek `deepseek-v4-pro` under the default `REOS_AI_PROVIDER`); with the provider layer off, `deepseek-v4-pro`
- **Purpose:** Pins the model id for the Assistant specialists' `reason` tier. Siblings: `REOS_ASSISTANT_PLANNER_MODEL`, `REOS_ASSISTANT_FAST_MODEL`, `REOS_ASSISTANT_HIGH_MODEL`, `REOS_ASSISTANT_SYNTHESIS_MODEL`.
- **Source:** `src/agentic_layer/assistant/model_tiers.py`

### `REOS_CONVERSATION_STORE` (Assistant Persistence Backend)
- **Type:** String (`json` | `redis`)
- **Default:** `json`
- **Purpose:** Backend for resumable Assistant conversations. `redis` requires `REOS_REDIS_URL` (else it falls back to JSON-on-disk at `data/runtime/conversations/`).
- **Source:** `src/agentic_layer/assistant/conversation_store.py`

### Unified Agent Catalog (Phase 2 — agent-backbone)

The `config/agent_catalog.yaml` seed + `data/runtime/agent_catalog_overrides.json` override layer govern each agent's model **tier** and additive **role** prompt across all three systems.

**Governance flags (default ON as of 2026-07-18).** The catalog seed carries `role: ""` + `system_prompt: null`, so flag-on with an unedited catalog is byte-identical to the legacy code paths — behaviour-equivalent, reversible, and keyless. The canonical defaults live in `src/runtime/backbone_flags.py`; all gate call-sites read `backbone_flag_enabled(key)` from that registry.

- **`REOS_CATALOG_GOVERNS_ASSISTANT`** — `0`/`1` (**default `1`**). When on, `model_policy.resolve_model` + `effective_system_prompt` + `assistant/specialists.py` resolve model/tier + prepend the additive role from the catalog. Source: `src/agentic_layer/assistant/swarm/model_policy.py`.
- **`REOS_CATALOG_GOVERNS_TRIBUNAL`** — `0`/`1` (**default `1`**). When on, `llm_factory.catalog_prompt(node, code_default)` prepends each cognitive-board node's additive role / applies a full prompt override. Layers **on top of** `REOS_TRIBUNAL_PROVIDER_LAYER` (1B) — prompt-only, never touches its model routing. Source: `src/agentic_layer/graph/tools/llm_factory.py`.
- **`REOS_CATALOG_GOVERNS_DISCOVERY`** — `0`/`1` (**default `1`**). When on, the orchestrator injects each stage's `(tier, role, system_prompt)` and `_land_stage_base._resolve_llm()/_with_role()` honour them (one `discovery.land_specialist` template governs the per-asset-class specialists). Source: `src/agentic_layer/agents/_land_stage_base.py`.
- **`REOS_AGENT_CATALOG_OVERRIDES_PATH`** — path override for the JSON override store (default `data/runtime/agent_catalog_overrides.json`; falls back beside `REOS_AGENT_OVERRIDES_PATH` when only the legacy path is set).
- **`REOS_AGENT_OVERRIDES_PATH`** — legacy model-only override file (`data/runtime/agent_model_overrides.json`), folded in on read and migrated into the new file on first write. Source: `src/agentic_layer/catalog/catalog_overrides.py`.

### Change-set engine + agent actions (safe-mutation group — default ON as of 2026-07-18)

- **`REOS_CHANGESET_ENGINE`** — `0`/`1` (**default `1`**). Enables the dry-run → diff → confirm → atomic apply → snapshot-undo pipeline for agent state writes. RBAC + confirm + undo remain the barriers; setting `0` hard-disables agent writes at the gate. Source: `src/agentic_layer/changeset/flags.py::changeset_engine_enabled`.
- **`REOS_AGENT_ACTIONS_ENABLED`** — `0`/`1` (**default `1`**). Master kill switch for agent-initiated action proposals. Setting `0` makes the backend refuse all propose/apply requests regardless of other flags. Source: `src/agentic_layer/assistant/actions/guardrails.py::actions_enabled`.

### Provider-layer flags (operator-gated — `needsKeys: true`)

These flags route live LLM calls through the unified provider layer (circuit breaker / retry / telemetry / cassette). They must **not** be flipped without provider keys + keyed cassette parity (offline CI breaks otherwise). All default `0`.

- **`REOS_TRIBUNAL_PROVIDER_LAYER`** — routes Tribunal LLM builders through the provider layer (Phase 1B).
- **`REOS_SWARM_PROVIDER_LAYER`** — routes discovery-swarm tier resolution.
- **`REOS_LANDINTEL_PROVIDER_LAYER`** — routes LandIntel per-role clients.
- **`REOS_ASSISTANT_SSE_PROVIDER_LAYER`** — routes the `/api/v1/chat` SSE bypass.
- **`REOS_MODEL_ROUTER_CASCADE`** — escalate cheap→premium on a rejected response. See [Model Router](../technical/model-router.md).

### Native tool-use (operator-gated — `needsKeys: true`)

- **`REOS_ASSISTANT_NATIVE_TOOLS`** — `0`/`1` (default `0`). Use provider-native tool-calling for the assistant instead of structured-output ReAct. SSE shape changes on enable; the back-compat `tool_use_id` correlation (optional `id` on `tool_call`/`tool_result` frames) is present regardless.

### Backbone observability

- **`REOS_TRACE_ENABLED`** — `0`/`1` (default `0`). Emit verbose per-step agent traces (perf-sensitive; operator discretion). Flag matrix surfaced via `GET /api/v1/system/flags`.

> The complete backbone-flag registry with canonical defaults and group membership is `src/runtime/backbone_flags.py`. Reading that file is the authoritative source; this section documents the defaults and intent.

---

## 3. Maps and Discovery Providers

Control which external mapping and POI discovery services are used.

### `REOS_LANDINTEL_MAPS_PROVIDER` (Discovery Provider Strategy)
- **Type:** String (`auto` | `google_places` | `overpass`)
- **Default:** `auto`
- **Purpose:** Primary maps provider for POI discovery
- **Strategy Details:**
  - `auto`: Google Places -> Overpass fallback (recommended)
  - `google_places`: Exclusive use of Google Places API
  - `overpass`: Zero-cost OSM fallback (slower but free)
- **Usage:** `export REOS_LANDINTEL_MAPS_PROVIDER="auto"`
- **Impact:** Discovery speed, cost, and data freshness
- **Recommendation:** `auto` for production; `overpass` for cost-constrained operations

### `GOOGLE_MAPS_API_KEY` (Google Places Discovery)
- **Type:** String (API key)
- **Provider:** Google Cloud
- **Purpose:** Enable Google Places API for land parcel discovery
- **Default:** None (optional)
- **Usage:** `export GOOGLE_MAPS_API_KEY="AIza..."`
- **Impact:** Discovery quality and speed (fastest provider)
- **Cost:** $7 per 1000 requests
- **Recommendation:** Essential for production discovery speed

### `GOOGLE_PLACES_API_KEY` (Google Places Discovery, preferred key name)
- **Type:** String (API key)
- **Provider:** Google Cloud
- **Purpose:** Preferred key name for Google Places; falls back to `GOOGLE_MAPS_API_KEY`
- **Default:** None (optional)
- **Recommendation:** Use this as the canonical key name for all Google Cloud APIs

### `REOS_GOOGLE_PLACES_TIMEOUT_SECONDS` (Google Timeout)
- **Type:** Float (seconds)
- **Default:** `30`
- **Impact:** Prevents hanging requests during discovery
- **Recommendation:** `30-40` for typical network conditions

### `BRAVE_SEARCH_API_KEY` (Market Intelligence)
- **Type:** String (API key)
- **Provider:** Brave Search
- **Purpose:** Enable web search for parcel evidence and market context
- **Default:** None (optional)
- **Usage:** `export BRAVE_SEARCH_API_KEY="..."`
- **Impact:** Powers LandIntel evidence collection for parcel validation
- **Cost:** $1 per 1000 requests
- **Recommendation:** Recommended for complete discovery context

### `REOS_BRAVE_SEARCH_BASE_URL` (Brave Endpoint)
- **Type:** String (URL)
- **Default:** `https://api.search.brave.com/res/v1`
- **Purpose:** Override Brave Search endpoint
- **Impact:** Endpoint customization for proxies
- **Recommendation:** Leave default

### `REOS_BRAVE_SEARCH_TIMEOUT_SECONDS` (Brave Timeout)
- **Type:** Float (seconds)
- **Default:** `20`
- **Impact:** Evidence search timeout
- **Recommendation:** `15-25` for responsive search

### `REOS_OVERPASS_ENDPOINT` (OSM/Overpass API)
- **Type:** String (URL)
- **Default:** `https://overpass-api.de/api/interpreter`
- **Purpose:** Endpoint for Overpass API (OpenStreetMap query service)
- **Impact:** Zero-cost maps provider for spatial data
- **Fallback URLs:** `https://overpass.kumi.systems/api/interpreter`, `https://maps.mail.ru/osm/tools/overpass/api/interpreter`
- **Recommendation:** Keep default; use fallbacks if primary is rate-limited

### `REOS_OVERPASS_FALLBACK_ENDPOINTS` (Overpass Redundancy)
- **Type:** String (comma-separated URLs)
- **Default:** None
- **Purpose:** Additional Overpass endpoints for fallback when primary fails
- **Usage:** `export REOS_OVERPASS_FALLBACK_ENDPOINTS="https://overpass.kumi.systems/api/interpreter,https://maps.mail.ru/osm/tools/overpass/api/interpreter"`
- **Impact:** Resilience to Overpass API rate-limiting
- **Recommendation:** Configure for production to avoid discovery failures

### `REOS_OVERPASS_TIMEOUT_SECONDS` (Overpass Timeout)
- **Type:** Float (seconds)
- **Default:** `60`
- **Impact:** Graph extraction timeout
- **Recommendation:** `60-90` (Overpass is slower than commercial APIs)

### `REOS_OVERPASS_HTTP_RETRY_COUNT` (Overpass Retry)
- **Type:** Integer
- **Default:** From config (typically 3)
- **Impact:** Resilience to temporary Overpass failures
- **Recommendation:** `3-5` for production

### `REOS_OVERPASS_HTTP_BACKOFF_SECONDS` (Overpass Backoff)
- **Type:** Float (seconds)
- **Default:** From config
- **Purpose:** Delay between Overpass retries
- **Impact:** Rate-limit compliance
- **Recommendation:** `1-2` seconds

### `REOS_OVERPASS_HTTP_USER_AGENT` (Overpass Identity)
- **Type:** String
- **Purpose:** HTTP User-Agent header for Overpass requests
- **Impact:** Helps Overpass identify and prioritize traffic
- **Recommendation:** Set to identify your application: `Platform-LandIntel/1.0`

### `REOS_LANDINTEL_ALLOW_INVENTORY_FALLBACK` (Fallback Strategy)
- **Type:** Boolean (`true` | `false` | `1` | `0`)
- **Default:** Enabled (true)
- **Purpose:** Allow fallback to curated inventory when all providers fail
- **Impact:** Ensures discovery completes even without external APIs
- **Recommendation:** Enable for reliability; disable to enforce API-only discovery

### `REOS_LANDINTEL_ALLOW_LLM_QUERY_GENERATION` (LLM-Guided Discovery)
- **Type:** Boolean
- **Default:** Enabled
- **Purpose:** Enable Claude to generate discovery queries based on land parcel profiles
- **Impact:** Discovery quality and cost (adds LLM calls)
- **Recommendation:** Enable for targeted discovery; disable to reduce costs

### `REOS_LANDINTEL_ALLOW_LLM_SCORING` (LLM Candidate Scoring)
- **Type:** Boolean
- **Default:** Enabled
- **Purpose:** Use Claude to score candidate parcels against development viability targets
- **Impact:** Ranking quality vs. cost per candidate
- **Recommendation:** Enable for quality; disable to reduce LLM usage

### `REOS_LANDINTEL_LLM_SCORE_LIMIT` (Candidate Scoring Budget)
- **Type:** Integer
- **Default:** No limit
- **Purpose:** Cap number of candidates scored by LLM (to control cost)
- **Impact:** Direct LLM cost control
- **Recommendation:** `50-100` for cost-controlled discovery

### `REOS_LANDINTEL_MAX_CANDIDATES` (Discovery Output Size)
- **Type:** Integer
- **Default:** Depends on mode
- **Purpose:** Maximum candidates to return from LandIntel
- **Impact:** Discovery output volume and subsequent optimization complexity
- **Recommendation:** `100-500` for typical anchored analysis

---

## 4. Agentic and Reasoning Configuration

Control the agentic layer behavior, tribunal execution, and multi-agent reasoning.

### `REOS_TESTING_MODE` (Agentic Testing)
- **Type:** Boolean (`true` | `false` | `1` | `0`)
- **Default:** `false`
- **Purpose:** Enable testing mode: use Overpass for maps, optionally use Ollama, reduce API calls
- **Impact:** Zero-cost operation when combined with `REOS_OLLAMA_MODEL`
- **Usage:** `export REOS_TESTING_MODE="true"`
- **Recommendation:** Enable in development; disable for production

### `REOS_VALUATION_KNOWLEDGE_MODE` (Valuation Reasoning)
- **Type:** String (`regional_ground_truth` | `global_standard` | `learned`)
- **Default:** `regional_ground_truth`
- **Purpose:** Strategy for land valuation assumptions
- **Impact:** Valuation agent recommendations and parcel viability scoring
- **Recommendation:** `regional_ground_truth` for target market; `learned` for ML-driven profiles

---

## 5. GPU and Acceleration

Control tensor acceleration, memory management, and GPU utilization.

### `REOS_ACCELERATION_MODE` (GPU Strategy)
- **Type:** String (`auto` | `cuda` | `mps` | `cpu`)
- **Default:** `auto`
- **Purpose:** Force specific accelerator: NVIDIA GPU, Apple MPS, or CPU-only
- **Impact:** Pipeline performance and memory overhead
- **Recommendation:** `auto` for auto-detection; `cuda` for NVIDIA GPUs

### `REOS_ENABLE_AMP` (Automatic Mixed Precision)
- **Type:** Boolean (`true` | `false` | `1` | `0`)
- **Default:** `true` (if CUDA available)
- **Purpose:** Use lower-precision floats (fp16/bfloat16) for faster computation
- **Impact:** 1.5-2x speedup with minor accuracy loss
- **Recommendation:** Enable for GPU; disable for CPU

### `REOS_ALLOW_TF32` (TF32 Compute)
- **Type:** Boolean
- **Default:** `true` (if CUDA sm >= 8.0)
- **Purpose:** Enable TensorFloat32 for NVIDIA Ampere+ GPUs
- **Impact:** 2-5x speedup on matrix ops with maintained precision
- **Recommendation:** Enable for modern NVIDIA GPUs; automatic on RTX 5070

### `REOS_ENABLE_TORCH_COMPILE` (PyTorch Compilation)
- **Type:** Boolean
- **Default:** `true`
- **Purpose:** Use PyTorch 2.0 compilation for graph optimization
- **Impact:** 5-10% speedup on GNN forward passes
- **Recommendation:** Enable for production; disable for debugging

### `REOS_GPU_MEMORY_RESERVE_MB` (Reserved VRAM)
- **Type:** Integer (megabytes)
- **Default:** `1024` (1 GB)
- **Purpose:** Reserve VRAM for OS/system to prevent OOM
- **Impact:** Effective usable VRAM = total - reserve
- **Recommendation:** `1024-2048` for 24GB+ cards; adjust based on OS overhead

### `REOS_GPU_MEMORY_RESERVE_RATIO` (Dynamic Reserve)
- **Type:** Float (0.0-1.0)
- **Default:** `0.05` (5%)
- **Purpose:** Reserve percentage of total VRAM
- **Impact:** Scales reserve with GPU size
- **Recommendation:** `0.05-0.10` for flexibility

### `REOS_GPU_CHUNK_TARGET_MB` (Batch Processing)
- **Type:** Integer (megabytes)
- **Default:** `512`
- **Purpose:** Target chunk size for graph processing
- **Impact:** Memory efficiency and kernel launch frequency
- **Recommendation:** `256-1024` depending on VRAM

### `REOS_APSP_MEMORY_RESERVE_GB` (Distance Matrix Reserve)
- **Type:** Float (gigabytes)
- **Default:** `2.0`
- **Purpose:** Reserved memory for APSP (all-pairs shortest path) computation
- **Impact:** APSP performance; prevents OOM on large graphs
- **Recommendation:** `2-4` for 24GB VRAM

### `REOS_APSP_BLOCK_TARGET_MB` (Distance Chunking)
- **Type:** Integer (megabytes)
- **Default:** `512`
- **Purpose:** Block size for distance matrix computation
- **Impact:** Cache efficiency and parallelism
- **Recommendation:** `512-1024` for modern GPUs

### `REOS_MIN_FREE_VRAM_GB` (VRAM Threshold)
- **Type:** Float (gigabytes)
- **Default:** `2.0`
- **Purpose:** Minimum free VRAM before skipping GPU offload
- **Impact:** Falls back to CPU if VRAM below threshold
- **Recommendation:** `2-4` depending on workload

### `REOS_MIN_FREE_RAM_GB` (System RAM Threshold)
- **Type:** Float (gigabytes)
- **Default:** `1.0`
- **Purpose:** Minimum free system RAM
- **Impact:** Triggers spill to disk if below threshold
- **Recommendation:** `1-2`

### `REOS_MIN_PAGEFILE_GB` (Swap Space)
- **Type:** Float (gigabytes)
- **Default:** `4.0`
- **Purpose:** Minimum paging file size on Windows
- **Impact:** Large graph processing safety
- **Recommendation:** `4-8` for 50M+ node graphs

### `REOS_MIN_SCRATCH_FREE_GB` (Disk Space)
- **Type:** Float (gigabytes)
- **Default:** `10.0`
- **Purpose:** Minimum free disk space
- **Impact:** Prevents disk-full errors during large runs
- **Recommendation:** `10-50` depending on cache policy

---

## 6. Pipeline Optimization and Heuristics

Control ALNS optimization behavior and search intensity.

### `REOS_ENABLE_MONTE_CARLO` (Stochastic Risk Analysis)
- **Type:** Boolean (`true` | `false` | `1` | `0`)
- **Default:** `false`
- **Purpose:** Enable Monte Carlo simulation for financial sensitivity analysis
- **Impact:** Generates confidence bands around NPV/IRR; adds 2-5 min execution
- **Usage:** `export REOS_ENABLE_MONTE_CARLO="true"`
- **Recommendation:** Enable for investment decisions; disable for rapid prototyping

### `REOS_MONTE_CARLO_SIMULATIONS` (MC Sample Size)
- **Type:** Integer
- **Default:** `1000`
- **Range:** `100-10000`
- **Purpose:** Number of Monte Carlo iterations
- **Impact:** Confidence level (more iterations = narrower bands)
- **Recommendation:** `1000` for production; `100` for testing

### `REOS_ALNS_RAR_ALPHA` (ALNS Decay)
- **Type:** Float (0.0-1.0)
- **Default:** `0.8`
- **Purpose:** Reactive Adaptive Large Neighborhood Search decay factor
- **Impact:** Controls how quickly ALNS "forgets" recent moves
- **Recommendation:** `0.8-0.95` (higher = more persistent adaptation)

### `REOS_ALNS_RAR_SAMPLES` (ALNS Sample Size)
- **Type:** Integer
- **Default:** From config (typically 1000)
- **Purpose:** Samples per ALNS iteration
- **Impact:** Solution quality vs. iteration time
- **Recommendation:** `500-2000` depending on site count

---

## 7. OSM/Network Graph Configuration

Control OpenStreetMap data fetching and graph construction.

### `REOS_OSMNX_USE_CACHE` (Graph Caching)
- **Type:** Boolean
- **Default:** `true`
- **Purpose:** Cache downloaded OSM graphs locally
- **Impact:** Speeds up re-runs of same region
- **Recommendation:** Enable for production

### `REOS_CACHE_POLICY` (Cache Mode)
- **Type:** String (`reuse` | `force_refresh` | `clear_first`)
- **Default:** `reuse`
- **Purpose:** How to handle cached graphs
- **Usage:** `export REOS_CACHE_POLICY="reuse"`
- **Recommendation:** `reuse` for production; `force_refresh` for latest OSM data

### `REOS_OSMNX_TIMEOUT_SECONDS` (OSM Fetch Timeout)
- **Type:** Float (seconds)
- **Default:** From config
- **Purpose:** Timeout for OSM graph downloads
- **Impact:** Network resilience
- **Recommendation:** `60-120` for typical bandwidth

### `REOS_OSMNX_MAX_QUERY_AREA_SQ_M` (Max Graph Size)
- **Type:** Float (square meters)
- **Default:** From config
- **Purpose:** Maximum area for single OSM query
- **Impact:** Prevents huge downloads; forces tile-based fetching
- **Recommendation:** Auto-tuned; override only if needed

### `REOS_OSMNX_MEMORY_BYTES` (Memory Limit)
- **Type:** Integer (bytes)
- **Default:** From config
- **Purpose:** Memory budget for OSM graph construction
- **Impact:** Falls back to sparse mode if exceeded
- **Recommendation:** Auto-detect; override for tight environments

### `REOS_OSMNX_RATE_LIMIT` (Request Rate)
- **Type:** Float (seconds/request)
- **Default:** From config
- **Purpose:** Rate limit for OSM API requests
- **Impact:** Compliance with OSM ToS
- **Recommendation:** Leave default; do not over-hammer OSM

### `REOS_OSMNX_LOG_CONSOLE` (OSM Debug Logging)
- **Type:** Boolean
- **Default:** `false`
- **Purpose:** Enable verbose OSM/NetworkX logging
- **Impact:** Debug verbosity for graph issues
- **Recommendation:** Enable only for troubleshooting

---

## 8. RAG and Knowledge Base

Control document ingestion and semantic search.

### `REOS_ENABLE_RAG` (Knowledge Base)
- **Type:** Boolean (`true` | `false` | `1` | `0`)
- **Default:** `false`
- **Purpose:** Enable FAISS-based RAG for document-driven discovery planning
- **Impact:** Enables LLM to learn from client-provided context documents
- **Usage:** `export REOS_ENABLE_RAG="true"`
- **Recommendation:** Enable when client documents available; disable for zero-config operation

### `REOS_POPPLER_PATH` (PDF Engine)
- **Type:** String (filesystem path)
- **Default:** None (auto-detect from system)
- **Purpose:** Path to Poppler binary (required for PDF parsing)
- **Platform Notes:**
  - **macOS:** `/opt/homebrew/bin` (via Homebrew)
  - **Windows:** `C:\Program Files\poppler\bin` (standalone installer)
  - **Linux:** `/usr/bin` (system package)
- **Impact:** Enables multimodal document understanding
- **Recommendation:** Install Poppler; set `REOS_POPPLER_PATH` explicitly for reproducibility

### `HF_TOKEN` (Hugging Face Access)
- **Type:** String (API token)
- **Provider:** Hugging Face Hub
- **Purpose:** Authenticate for downloading embedding models
- **Default:** None
- **Impact:** Required for non-cached embedding model downloads
- **Recommendation:** Set if downloading new embedding models; cached models work offline

---

## 9. Topology and Spatial Modes

Control topological analysis and spatial mode selection.

### `REOS_TOPOLOGY_MODE` (Topology Strategy)
- **Type:** String (`sparse` | `dense`)
- **Default:** `sparse`
- **Purpose:** Use sparse landmark-witness topology (fast) or dense witness complex (accurate)
- **Impact:** Execution speed (sparse 10x faster) vs. topological precision
- **Recommendation:** `sparse` for production; `dense` for research

### `REOS_LANDMARK_FRACTION` (Landmark Sampling)
- **Type:** Float (0.0-1.0)
- **Default:** `0.1`
- **Purpose:** Fraction of nodes to use as landmarks in sparse topology
- **Impact:** Memory/speed trade-off; lower fraction = faster
- **Recommendation:** `0.05-0.20` depending on graph size

### `REOS_LANDMARK_MIN` (Minimum Landmarks)
- **Type:** Integer
- **Default:** `10`
- **Purpose:** Minimum number of landmarks to ensure
- **Impact:** Quality floor for sparse topology
- **Recommendation:** `10-50`

### `REOS_LANDMARK_MAX` (Maximum Landmarks)
- **Type:** Integer
- **Default:** `1000`
- **Purpose:** Maximum landmarks cap
- **Impact:** Memory ceiling for sparse topology
- **Recommendation:** `500-2000` depending on VRAM

### `REOS_TOPOLOGY_LEGACY_MAX_NODES` (Dense Mode Limit)
- **Type:** Integer
- **Default:** `50000`
- **Purpose:** Node count threshold for switching to sparse mode
- **Impact:** Auto-fallback to sparse if graph exceeds threshold
- **Recommendation:** Auto-tuned; override only if needed

### `REOS_DISTANCE_BACKEND` (Distance Computation)
- **Type:** String (`sparse_bundle` | `apsp`)
- **Default:** `sparse_bundle`
- **Purpose:** Use sparse distance bundle (memory-efficient) or APSP (complete matrix)
- **Impact:** Memory usage (sparse << dense); query time (dense faster)
- **Recommendation:** `sparse_bundle` for large graphs

---

## 10. Execution Backend and Deployment

Control how pipeline and agentic jobs are executed.

### `REOS_EXECUTION_BACKEND` (Job Execution Mode)
- **Type:** String (`local_subprocess` | `academy`)
- **Default:** `local_subprocess`
- **Purpose:** Execute jobs as local subprocesses or queue to Academy job bus
- **Impact:** Single-machine vs. distributed execution
- **Usage:** `export REOS_EXECUTION_BACKEND="academy"`
- **Requirement:** `academy` mode requires `REOS_ACADEMY_BUS` and `REOS_REDIS_URL` configured
- **Recommendation:** `local_subprocess` for PoC; `academy` for production

### `REOS_ACADEMY_BUS` (Job Bus Type)
- **Type:** String (`local_json` | `redis`)
- **Default:** `local_json`
- **Purpose:** Backend for Academy job bus (local file or Redis)
- **Impact:** Job persistence and distribution
- **Recommendation:** `local_json` for development; `redis` for production

### `REOS_REDIS_URL` (Redis Connection)
- **Type:** String (connection URI)
- **Default:** None
- **Example:** `redis://localhost:6379/0`
- **Purpose:** Redis connection for distributed job queue
- **Impact:** Required for Academy mode with multiple workers
- **Recommendation:** Configure for production deployment

### `FASTAPI_BASE_URL` (Backend URL)
- **Type:** String (URL)
- **Default:** `http://127.0.0.1:8000`
- **Purpose:** FastAPI backend URL for Next.js frontend
- **Impact:** Frontend-to-backend routing
- **Recommendation:** Set to internal network address for production

### `REOS_FASTAPI_HEALTH_TIMEOUT_MS` (Health Check)
- **Type:** Integer (milliseconds)
- **Default:** `1500`
- **Purpose:** Timeout for FastAPI health checks
- **Impact:** Startup detection speed
- **Recommendation:** `1000-2000`

### `REOS_FASTAPI_BOOT_TIMEOUT_MS` (Startup Timeout)
- **Type:** Integer (milliseconds)
- **Default:** `20000`
- **Purpose:** Maximum time to wait for FastAPI startup
- **Impact:** Process startup timeout
- **Recommendation:** `20000-30000`

### `REOS_AUTOSTART_FASTAPI` (Auto-Launch)
- **Type:** Boolean
- **Default:** `true`
- **Purpose:** Automatically launch FastAPI if not running
- **Impact:** Convenience for local dev vs. external service
- **Recommendation:** `true` for dev; `false` when running separate FastAPI

---

## 11. Runtime and Memory Management

Control process-level behavior and resource usage.

### `REOS_SKIP_MACHINE_PREP` (Hardware Detection)
- **Type:** Boolean
- **Default:** `false`
- **Purpose:** Skip hardware capability detection (CUDA, memory, GPU)
- **Impact:** Faster startup but assumes hardware is compatible
- **Recommendation:** `false` for safety; `true` for known environments

### `REOS_THREAD_PROFILE` (Threading Strategy)
- **Type:** String (`auto` | `single_thread` | `multi_thread`)
- **Default:** `auto`
- **Purpose:** Control CPU parallelism in graph operations
- **Impact:** CPU utilization and GIL contention
- **Recommendation:** `auto` for auto-tuning; `single_thread` for debugging

### `REOS_SNAPSHOT_MODE` (Checkpoint Strategy)
- **Type:** String (`full` | `sparse` | `none`)
- **Default:** `full`
- **Purpose:** How much pipeline state to checkpoint
- **Impact:** Disk I/O and recovery capability
- **Recommendation:** `full` for production; `sparse` for speed

### `REOS_REGION_NAME` (Geographic Context)
- **Type:** String (region code)
- **Default:** `CITY_A_MACRO_REGION`
- **Purpose:** Human-readable region identifier for logging
- **Impact:** Manifest and log metadata
- **Recommendation:** Set to match geographic scope

### `REOS_SYNTHETIC_MARKET_CONTEXT` (Business Context File)
- **Type:** String (filesystem path)
- **Default:** From config defaults
- **Purpose:** Override default business assumptions with custom JSON
- **Example:** `data/04_external/synthetic_contexts/country_a_city_a_business_context.json`
- **Impact:** Commercial viability assumptions
- **Recommendation:** Use defaults; override for region-specific analysis

### `REOS_HEURISTIC_LAND_PLAN_JSON` (Heuristic Plan)
- **Type:** String (filesystem path or JSON)
- **Purpose:** Override discovered land plan with explicit heuristic
- **Impact:** LandIntel discovery targets
- **Recommendation:** Leave default for auto-discovery

### `REOS_MAPS_CANDIDATE_REGISTRY` (Candidate Promotion)
- **Type:** String (filesystem path)
- **Purpose:** Path to staged candidate registry for promotion into next run
- **Impact:** Enables workflow where operator-approved candidates feed next optimization
- **Recommendation:** Managed by UI; rarely set manually

### `DATA_ROOT` (Artifact Directory)
- **Type:** String (filesystem path)
- **Default:** `data/` (relative to project root)
- **Purpose:** Root directory for all scenario runs and artifacts
- **Impact:** Where all outputs are persisted
- **Recommendation:** Keep default; set to mounted volume for Docker deployments

### `REOS_LOCAL_ELEVATION_JSON` (Elevation Override)
- **Type:** String (filesystem path)
- **Purpose:** Override elevation source with local GeoJSON
- **Impact:** Terrain analysis without external queries
- **Recommendation:** Leave default; use only for offline testing

---

## 12. Feature Flags and Testing

Control experimental features and test modes.

### `REOS_OLLAMA_MODEL` (Local LLM)
- **Type:** String (model name)
- **Default:** `llama3.1`
- **Options:** `llama3.1`, `llama2`, `mistral`, `neural-chat`, etc.
- **Purpose:** Local Ollama model for zero-cost inference
- **Impact:** No cloud API costs; slower inference
- **Usage:** `export REOS_OLLAMA_MODEL="llama3.1"`
- **Requirement:** Ollama installed and running (`ollama serve`)
- **Recommendation:** Enable in zero-cost mode for cost-constrained operations

### `REOS_OLLAMA_BASE_URL` (Ollama Endpoint)
- **Type:** String (URL)
- **Default:** `http://localhost:11434/v1`
- **Purpose:** Ollama API endpoint
- **Impact:** Remote Ollama support
- **Recommendation:** Keep default for local; set to remote for distributed setup

### `REOS_OLLAMA_AUTOSTART` (Auto-Launch Ollama)
- **Type:** Boolean
- **Default:** `true`
- **Purpose:** Automatically start Ollama if not running
- **Impact:** Convenience for local dev
- **Recommendation:** `true` for dev; `false` for managed Ollama

### `REOS_OLLAMA_START_TIMEOUT_SECONDS` (Ollama Startup)
- **Type:** Float (seconds)
- **Default:** `8`
- **Purpose:** Wait time for Ollama startup
- **Impact:** Initialization speed
- **Recommendation:** `8-15` depending on model size

### `REOS_OLLAMA_LOG_PATH` (Ollama Logs)
- **Type:** String (filesystem path)
- **Default:** `data/.ollama_server.log`
- **Purpose:** Path to Ollama server log file
- **Impact:** Troubleshooting Ollama issues
- **Recommendation:** Keep default

### `REOS_DISABLE_TERMINAL_PROGRESS` (UI Feedback)
- **Type:** Boolean
- **Default:** `false`
- **Purpose:** Disable terminal progress bars
- **Impact:** Reduces output verbosity
- **Recommendation:** `false` for interactive; `true` for CI/CD logs

### `REOS_FORCE_TERMINAL_PROGRESS` (Force Progress)
- **Type:** Boolean
- **Default:** `false`
- **Purpose:** Force progress bars even in non-interactive mode
- **Impact:** Terminal output formatting
- **Recommendation:** `false` for automated runs

---

## 13. Frontend Configuration

Frontend-specific environment variables (Next.js).

### `NODE_ENV` (Build Mode)
- **Type:** String (`development` | `production`)
- **Default:** `development`
- **Impact:** TypeScript checking, console logging, optimization
- **Recommendation:** `development` for local; `production` for builds

### `REOS_CLAUDE_MODEL` (Frontend Model)
- **Type:** String (model identifier)
- **Default:** `claude-sonnet-4-6`
- **Purpose:** Claude model for frontend chat endpoint
- **Impact:** Chat response quality and cost
- **Recommendation:** Match backend model for consistency

### `REOS_OPENAI_MODEL` (Frontend Fallback)
- **Type:** String (model identifier)
- **Default:** `gpt-4o-mini`
- **Purpose:** OpenAI model for frontend chat fallback
- **Impact:** Fallback chat quality
- **Recommendation:** Same as backend

### `FASTAPI_BASE_URL` (API Target)
- **Type:** String (URL)
- **Default:** `http://127.0.0.1:8000`
- **Purpose:** FastAPI backend for frontend BFF routes
- **Impact:** Frontend-to-backend routing

---

## 14. Advanced Debugging and Observability

Deep debugging and telemetry configuration.

### `LOG_LEVEL` (Log Verbosity)
- **Type:** String (`DEBUG` | `INFO` | `WARNING` | `ERROR`)
- **Default:** `INFO`
- **Purpose:** Global logging level
- **Impact:** Output verbosity
- **Recommendation:** `INFO` for production; `DEBUG` for troubleshooting

### `LANGCHAIN_TRACING_V2` (LangChain Tracing)
- **Type:** Boolean
- **Default:** `false`
- **Purpose:** Enable LangChain tracing (if LangSmith API key configured)
- **Impact:** Agentic execution observability
- **Recommendation:** `true` for debugging agentic layer

### `REOS_VERIFY_SSL` (SSL Verification)
- **Type:** Boolean
- **Default:** `true`
- **Purpose:** Verify SSL certificates for external API calls
- **Impact:** Security vs. local development convenience
- **Recommendation:** `true` for production; `false` only for local testing with proxies

### `REOS_PREFLIGHT_POLICY` (Launch Checks)
- **Type:** String (`strict` | `warn` | `permissive`)
- **Default:** `strict`
- **Purpose:** Enforcement level for pre-flight policy checks
- **Impact:** Prevents invalid runs (strict) vs. allows with warnings
- **Recommendation:** `strict` for production

### `REOS_SKIP_OVERWRITE_VALIDATION` (Overwrite Safety)
- **Type:** Boolean
- **Default:** `false`
- **Purpose:** Skip validation when overwriting existing runs
- **Impact:** Safety guard
- **Recommendation:** `false` for safety

---

## 15. Autonomous Land Scouting Swarm (Experimental)

The 24/7 self-supervised discovery loop ([technical/autonomous-land-swarm.md](../technical/autonomous-land-swarm.md)). All OFF / shadow / budget-0 by default -- the swarm spends nothing and submits no jobs unless an operator explicitly opts in. Read in one place by `src/runtime/swarm/config.py::SwarmConfig.from_env`.

| Variable | Type | Default | Purpose |
| --- | --- | --- | --- |
| `REOS_SWARM_ENABLED` | Boolean | `0` | Master switch. Off -> every cell reports `skipped_disabled`. |
| `REOS_SWARM_MODE` | Enum | `shadow` | `shadow` (plan only, zero spend) or `live` (enqueue jobs, consume budget). |
| `REOS_SWARM_ASSET_CLASSES` | CSV | `industrial` | Specialist categories the swarm owns (one desk each): `industrial`, `commercial`, `agricultural`, `land_bank`, `infill`, `residential`. Unknown values dropped with a warning. |
| `REOS_SWARM_COUNTRY` | ISO-2 | `MY` | Country for KG seed-back + keyword overrides. |
| `REOS_SWARM_LANGUAGES` | CSV | `en,ms,zh` | Languages for keyword expansion. |
| `REOS_SWARM_DAILY_BUDGET_UNITS` | Float | `0` | Hard per-UTC-day spend ceiling in CostAwareRouter units (google_places=2, brave=1, free=0). `0` = no paid spend ever authorised. |
| `REOS_SWARM_DAILY_USD_CEILING` | Float | `0` | Daily real-money ($) kill-switch -- the conductor feeds each cycle's LLM + provider $ into the ledger and pauses the swarm for the UTC day once it crosses this. `0` = inert. |
| `REOS_SWARM_USD_PER_COST_UNIT` | Float | `0.02` | $ per CostAwareRouter cost-unit (Google etc.), used to convert metered provider units into $ for the kill-switch ledger. |
| `REOS_SWARM_REGION_CONCURRENCY` | Int | `1` | M3 -- regions the Swarm Master runs concurrently. `1` = sequential sweep (unchanged); `>1` fans out regions under asyncio. |
| `REOS_SWARM_DESK_CONCURRENCY` | Int | `1` | M3 -- desks a Region Planner runs concurrently within one region. `1` = sequential. |
| `REOS_SWARM_SUBAGENT_DAG` | Boolean | `0` | M4 -- annotate each desk run with the Discover->Enrich||Resolve->Estimate sub-agent DAG (per-stage model/provider/tier) under `subAgents`. Additive; discovery path unchanged. |
| `REOS_SWARM_MAX_QUERIES` | Int | `24` | Query cap per desk cycle. |
| `REOS_SWARM_PER_DESK_QUOTA` | Int | `50` | (live) Per-category candidate quota for the enqueued discovery run. |
| `REOS_SWARM_INTERVAL_SECONDS` | Float | `1800` | Daemon loop interval (`--daemon`); an external scheduler can call once-per-tick instead. |
| `REOS_SWARM_INGEST_LESSONS` | Boolean | `1` | Read operator-correction lessons each cycle and surface the count (`lessonsIngested`). Read-only. |
| `REOS_SWARM_REGION_SOURCE` | Enum | `fixed` | `global` (A1) walks the planet's H3 land regions continent-by-continent, never repeating, vs the single default anchor. |
| `REOS_SWARM_REGION_RESOLUTION` | Int | `2` | H3 resolution for global regions (2 ~= 5,882 cells worldwide). |
| `REOS_SWARM_REGION_RADIUS_KM` | Float | `100` | Search radius per global region. |
| `REOS_SWARM_REGION_BATCH` | Int | `4` | Regions sampled per cycle (global). |
| `REOS_SWARM_CONTINENT_ORDER` | CSV | `asia,europe,africa,north_america,south_america,oceania` | Order continents are exhausted in. |
| `REOS_SWARM_LAND_FILTER` | Enum | `bbox` | A4 -- `google` reverse-geocodes each region for precise land-only sampling + per-region country (cached, key-gated; falls back to bbox without a key). Required when `REOS_SWARM_COUNTRY_ALLOWLIST` is set. |
| `REOS_SWARM_COUNTRY_ALLOWLIST` | CSV ISO-2 | `""` | Restrict the global walk to a sub-region (e.g. SE Asia `MY,ID,TH,VN,PH,SG,KH,LA,MM,BN,TL`). Empty = whole continent. **`from_env` errors at startup** if set without `REOS_SWARM_LAND_FILTER=google` (the allowlist needs the reverse-geocoder for per-cell country). |
| `GOOGLE_GEOCODING_API_KEY` | String | -- | Key for the A4 reverse geocoder (else reuses `GOOGLE_PLACES_API_KEY` / `GOOGLE_MAPS_API_KEY`). |
| `REOS_SWARM_TYPE_DETECTION` | Boolean | `0` | A2 -- run per-region land-use types (corpus priors, free) instead of the fixed list; novel types -> `unsupportedTypes` (A3 queue). |
| `REOS_SWARM_TYPE_DETECTION_LLM` | Boolean | `0` | Add the region-aware Claude tier (paid; surfaces land-use types not in the corpus). |
| `REOS_SWARM_TYPES_PER_REGION` | Int | `4` | Max land-use types detected per region. |
| `REOS_SWARM_AUTO_CREATE_EXPERTS` | Boolean | `0` | A3 -- generate a specialist for detected types that have none (writes a guardrailed pack to `config/discovery_keywords/_generated/`; next cycle runs it). |
| `REOS_SWARM_MAX_NEW_EXPERTS` | Int | `3` | Cap on experts created per cycle. |
| `REOS_SWARM_CITY_SLUG` | String | canonical | (live) City slug for the discovery run; blank -> executor's canonical default. |
| `REOS_SWARM_SCENARIO_ID` | String | canonical | (live) Scenario id for the discovery run; blank -> canonical scenario. |
| `REOS_SWARM_DEFAULT_REGION` | String | `City A` | Default territory label. |
| `REOS_SWARM_DEFAULT_LAT` / `_LON` / `_RADIUS_KM` | Float | `3.1390` / `101.6869` / `50` | Default territory anchor + sweep radius. |

Run one cycle: `python -m src.runtime.swarm` (cron-shaped; an external scheduler invokes it repeatedly).

### LandIntel discovery cost levers

Recover ~40-55% of a run's cost with no functionality loss ([api-strategy.md section 5](api-strategy.md#5-cost-optimisation-swarm-runs)). All default-off globally; the swarm profiles turn them on.

| Variable | Type | Default | Purpose |
| --- | --- | --- | --- |
| `REOS_LANDINTEL_LLM_PROVIDER` | Enum | `claude` | Lever 6 -- discovery LLM family: `claude` or `deepseek` (Google/Brave unaffected). A missing `DEEPSEEK_API_KEY` degrades back to Claude. The cockpit launcher sets this per run. |
| `REOS_LANDINTEL_TIER_SCHEDULE_KM` | CSV | `""` (->25,50,75) | Lever 2 -- sweep radii; profiles set `25,50` (~1/3 fewer Google calls). |
| `REOS_LANDINTEL_WEB_EVIDENCE_TOP_N` | Int | `0` | Lever 4 -- paid Brave evidence only for the Top-N priority candidates; `0` = all (tail uses the regional baseline). |
| `REOS_LANDINTEL_WEB_EVIDENCE_CACHE` | Boolean | `1` | Lever 4 -- in-process dedupe of identical Brave queries within a run (bypassed in testing mode). TTL: `REOS_LANDINTEL_WEB_EVIDENCE_CACHE_TTL_SECONDS` (`300`). |
| `REOS_LANDINTEL_MARKET_INTEL_CACHE` | Boolean | `1` | Lever 1 -- cross-process disk cache of a region's market-intel profile keyed by (locality, country), so per-asset-class subprocesses share one Sonnet extraction. TTL: `REOS_LANDINTEL_MARKET_INTEL_CACHE_TTL_SECONDS` (`86400`). |
| `REOS_LANDINTEL_REASONING_MODEL` | String | `""` | Lever 5 -- override the market-intel reasoning model (blank = Sonnet default). |
| `REOS_ANTHROPIC_PROMPT_CACHE_BETA` | Boolean | `0` | Lever 3 -- Anthropic ephemeral prompt cache (`cache_read>0`). |

### Cockpit run launcher

The `/swarm` Map tab can start a country-scoped, model-chosen run ([swarm deep dive section 7](../technical/autonomous-land-swarm.md)): `POST /api/v1/swarm/run` composes `se_asia_full` + the UI's `REOS_SWARM_COUNTRY_ALLOWLIST` (+ forced `REOS_SWARM_LAND_FILTER=google`) + `REOS_LANDINTEL_LLM_PROVIDER`, spawns the daemon + worker, and writes `logs/swarm.pid` + `logs/worker.pids`. `POST /api/v1/swarm/stop` and `GET /api/v1/swarm/run-status` manage + poll it.

---

## 16. Google Place Details Enrichment (Experimental, P3)

Opt-in enrichment of the Top-N candidates with reviews/photos/hours/rating ([autonomous-land-swarm.md section 6](../technical/autonomous-land-swarm.md)). OFF by default -- no Place Details quota is spent unless enabled. Uses the shared `GOOGLE_PLACES_API_KEY`.

| Variable | Type | Default | Purpose |
| --- | --- | --- | --- |
| `REOS_GOOGLE_PLACE_DETAILS_ENABLED` | Boolean | `0` | Master switch for Place Details enrichment. Off -> the enrichment hook is a no-op. |
| `REOS_GOOGLE_PLACE_DETAILS_MAX_REVIEWS` | Int | `5` | Max reviews fetched/parsed per place. |
| `REOS_GOOGLE_PLACES_TIMEOUT_SECONDS` | Float | `30` | Shared with the Places search provider; HTTP timeout. |

---

## Production Configuration Template

Here is a recommended `.env` for production deployment:

```bash
# Required API keys
CLAUDE_API_KEY="change-me"
OPENAI_API_KEY="change-me"
GOOGLE_PLACES_API_KEY="change-me"
BRAVE_SEARCH_API_KEY="change-me"
NEO4J_URI="neo4j+s://xxxx.databases.neo4j.io"
NEO4J_USERNAME="neo4j"
NEO4J_PASSWORD="change-me"

# === LLM MODELS (High Quality) ===
REOS_CLAUDE_MODEL="claude-opus-4-7"
REOS_CLAUDE_REASONING_MODEL="claude-opus-4-7"
REOS_CLAUDE_DEBATE_MODEL="claude-opus-4-7"
REOS_CLAUDE_VLM_MODEL="claude-opus-4-7"
REOS_CLAUDE_NARRATIVE_MODEL="claude-sonnet-4-20250514"
REOS_OPENAI_MODEL="gpt-4o"
REOS_EMBEDDING_MODEL="sentence-transformers/all-mpnet-base-v2"
REOS_LLM_ROUTING_MODE="quality"

# === DISCOVERY AND MAPS ===
REOS_LANDINTEL_MAPS_PROVIDER="auto"
REOS_LANDINTEL_MAX_CANDIDATES="200"
REOS_KG_STORE="neo4j"
REOS_OVERPASS_FALLBACK_ENDPOINTS="https://overpass.kumi.systems/api/interpreter,https://maps.mail.ru/osm/tools/overpass/api/interpreter"

# === OPTIMIZATION ===
REOS_ENABLE_MONTE_CARLO="true"
REOS_MONTE_CARLO_SIMULATIONS="1000"
REOS_TOPOLOGY_MODE="sparse"

# === GPU ACCELERATION ===
REOS_ACCELERATION_MODE="cuda"
REOS_ENABLE_AMP="true"
REOS_ENABLE_TORCH_COMPILE="true"
REOS_ALLOW_TF32="true"
REOS_GPU_MEMORY_RESERVE_MB="2048"

# === RUNTIME ===
REOS_EXECUTION_BACKEND="academy"
REOS_REDIS_URL="redis://redis:6379/0"
REOS_ACADEMY_BUS="redis"
FASTAPI_BASE_URL="http://backend:8000"

# === OBSERVABILITY ===
LOG_LEVEL="INFO"
REOS_VERIFY_SSL="true"
REOS_PREFLIGHT_POLICY="strict"
LANGCHAIN_TRACING_V2="true"

# === OPTIONAL FEATURES ===
REOS_ENABLE_RAG="true"
REOS_POPPLER_PATH="/usr/bin"
```

---

## Zero-Cost Configuration Template

For offline/cost-free operation:

```bash
# === NO EXTERNAL APIS ===
REOS_TESTING_MODE="true"
REOS_OLLAMA_MODEL="llama3.1"
REOS_OLLAMA_AUTOSTART="true"
REOS_LANDINTEL_MAPS_PROVIDER="overpass"
REOS_LANDINTEL_ALLOW_INVENTORY_FALLBACK="true"

# === LOCAL INFERENCE ===
REOS_CLAUDE_MODEL="ollama/llama3.1"
REOS_OPENAI_MODEL="ollama/llama3.1"

# === OPTIMIZATION ===
REOS_ENABLE_MONTE_CARLO="false"
REOS_TOPOLOGY_MODE="sparse"

# === GPU ACCELERATION ===
REOS_ACCELERATION_MODE="auto"
REOS_ENABLE_AMP="true"
REOS_ENABLE_TORCH_COMPILE="true"
```

---

## Quick Reference: Activation Checklist

To unlock **full platform potential**:

- [ ] `CLAUDE_API_KEY` -- Claude agentic layer
- [ ] `OPENAI_API_KEY` -- Fallback provider
- [ ] `GOOGLE_PLACES_API_KEY` -- Fast spatial discovery
- [ ] `REOS_ENABLE_MONTE_CARLO="true"` -- Financial confidence bands
- [ ] `REOS_ACCELERATION_MODE="cuda"` -- GPU acceleration (10x speedup)
- [ ] `REOS_CLAUDE_MODEL="claude-opus-4-7"` -- High-quality reasoning
- [ ] `REOS_TOPOLOGY_MODE="sparse"` -- Memory-efficient analysis
- [ ] `BRAVE_SEARCH_API_KEY` -- Evidence collection
- [ ] `REOS_ENABLE_RAG="true"` + `REOS_POPPLER_PATH` -- Document-driven discovery
- [ ] `REOS_EXECUTION_BACKEND="academy"` + `REOS_REDIS_URL` -- Distributed execution
- [ ] `LANGCHAIN_TRACING_V2="true"` -- Full observability
- [ ] `NEO4J_URI` + `NEO4J_USERNAME` + `NEO4J_PASSWORD` + `REOS_KG_STORE=neo4j` -- Production land KG

For **zero-cost operation** (offline PoC):

```bash
REOS_TESTING_MODE="true"
REOS_OLLAMA_MODEL="llama3.1"
REOS_LANDINTEL_MAPS_PROVIDER="overpass"
```

---

**Last Updated:** 2026-07-06
Related dated records (docs-vault): Technical and Visual Capabilities (2026-07-06) and Current State (2026-07-13).
