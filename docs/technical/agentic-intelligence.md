# Platform LandIntel -- Agentic Intelligence Layer

**Last Updated:** 2026-07-06
**Audience:** AI engineers, LLM application developers, technical architects.

Platform LandIntel's agentic intelligence layer combines a multi-provider cascade, a LangGraph V6 supervisor-routed cognitive board, a constitutional and ensemble tribunal, and an RLAIF learning loop -- all purpose-built for autonomous land-parcel discovery, catalyst detection, and valuation estimation.

Six typed **Specialists** + six **Enrichers** own per-asset-class valuation; the **Country-Pack Discovery Agent** bootstraps any new country via 5 free open-data tools; the **Universal Entity Resolver** cascades Wikidata -> OpenCorporates -> GLEIF -> ROR; the **Multilingual stack** (NLLB-200 + XLM-RoBERTa + transliteration-aware normalizer) handles non-Latin-script evidence; the **Country Prior Resolver** closes the thin-data gap for nascent markets. See [Land Valuation](land-valuation.md); dated records in docs-vault: LandIntel Discovery (2026-07-13), Catalyst Scout (2026-07-06), Zoning & FAR (2026-07-06).

This document is the deep-dive on the agentic stack: LandIntel, the Catalyst Scout, the LangGraph V6 Cognitive Board, the constitutional + ensemble tribunal, and the RLAIF learning loop. For higher-level orientation as of 2026-07-06, see the Agents Overview record (docs-vault). For how the agentic stack composes into the end-to-end workflow alongside the math pipeline, see [SpatialIntelligenceWorkflow](spatial-intelligence-workflow.md) -- the canonical orchestrator that wraps LandIntel (Phase 0) and the LangGraph tribunal (Phase 2) under a single `WorkflowSpec`.

---

## 1. LandIntel Discovery Agent

### Purpose

LandIntel is the autonomous land-parcel discovery agent. Given an anchor coordinate and an asset-class plan, it produces a ranked, evidence-bearing candidate registry under `<run>/04_agentic/land_candidate_registry.json`.

**Source:** [src/agentic_layer/land_intel_agent.py](../../src/agentic_layer/land_intel_agent.py) (~4,200 lines).
**Registry schema:** `LANDINTEL_REGISTRY_SCHEMA_VERSION = "3.0.0"` (Phase 14 freeze).

### Production envelope

| Tier | Radius | `REOS_LANDINTEL_VERIFY_TOP_N` | Use case |
|---|---|---|---|
| today | 25 km | 20 | Fast discovery for immediate decisions |
| sweet-spot | 50 km | 30 | Standard regional sourcing |
| full-power | 75-100 km | 40 | Exhaustive regional sweep |

Tier schedule is env-driven (`REOS_LANDINTEL_TIER_SCHEDULE_KM=25,50,75,100`).

### Execution architecture

```
1. Discovery plan
   ├── RAG-driven sector targeting (when REOS_ENABLE_RAG=1/auto)
   ├── Coordinate-scoped LLM plan (Haiku-class)
   └── Deterministic fallback (industrial + residential land)

2. Sweep tier controller
   ├── Progressive radii (25 -> 50 -> 75 -> 100 km)
   ├── Stop conditions: saturation, marginal_rate < epsilon, max_tier, budget
   └── Tier-batch provider cache: one sweep per tier, all keywords

3. Maps provider sweep (cascading)
   ├── Google Places -- structured, primary
   ├── Property portals (PropertyGuru, iProperty, etc. per config/property_portals_registry.yaml)
   ├── Brave Search -- web evidence, gov portal announcements, auction listings
   ├── WebSearchRouter -- Tavily fallback/enrichment
   └── Overpass / OSM -- zero-cost; 429 -> 120 s, 2x 5xx -> 60 s circuit breaker

4. Web evidence (Brave Search; DuckDuckGo fallback)
   ├── Polyglot Sourcing: native-language queries for non-English markets
   └── Chunked fetch with per-task timeouts

5. Catalyst Scout (Stage 1 -- concurrent with Market Sweep)
   ├── Infrastructure catalyst detection (6 typologies)
   ├── Multi-source corroboration (min 2 independent sources)
   └── Temporal change detection (Sentinel-2, optional)

6. Batch LLM qualification
   ├── 10-candidate batches -> Pydantic structured output
   ├── Concurrency: REOS_LANDINTEL_QUALIFY_WORKERS=6
   ├── Score clamping validator
   └── Constitutional Critic

7. Multimodal geo-audit
   ├── Sentinel-2 + Claude Vision optical parcel verification
   ├── Sentinel-1 SAR fallback (cloud-independent)
   ├── Google Elevation -- slope/suitability per parcel
   └── Google Address Validation -- canonicalised addresses

8. GraphRAG triplet extraction (dedicated LLM)
   ├── Subject-Predicate-Object triplets
   └── Merged into persistent KG with UUID5 dedup

9. Entity resolution
   ├── Level 0 -- operator override
   ├── Level 1 -- deterministic UUID5
   ├── Level 2 -- embedding cosine (>= 0.85)
   ├── Level 3 -- LLM disambiguation
   └── Level 4 -- fresh

10. Registry assembly + NDJSON streaming sidecar
    └── 04_agentic/land_candidate_registry.{json,ndjson}
```

See [knowledge-graph.md](knowledge-graph.md) for the resolver. Dated records in docs-vault: LandIntel Discovery (2026-07-13) for the discovery DAG, and the implementation phases (WTB original, 2026-05-09) for the G-01 ... G-25 ledger.

### Schema-version timeline

| Version | Phase | Additions |
|---|---|---|
| 2.0.0 | 1 | Baseline |
| 2.0.1 | 1 | `rag_status` + per-query `rag_citations` |
| 2.0.2 | 2 | `provenance_bundle`, `priority_score`, `dedup_cluster_id`, `duplicate_of` |
| 2.0.3 | 3 | `sweep_tiers` + `sweep_final_stop_reason` |
| 2.1.0 | 6 | `qualification_warning`, `landintel_health` |
| 2.1.1 | 7 | `kg_links` per candidate, `kg_hints` on discovery_plan |
| 2.1.2 | 9 | `streaming_artifact` (NDJSON sidecar) |
| 2.2.0 | 11 | Schema-version enforcement entry |
| 3.0.0 | 14 | Operator-grade metadata: industry_code, lat/lon, address, estimated_size_sqm, source_ids |

Schema-version drift is checked by `scripts/check-schema-version-changelog.py` against `docs/architecture/registry-schema-changelog.md`; the script is not a CI step.

### Land Heuristics (`land_heuristics.py`)

- Coordinate-bbox -> ISO-2 country code (30+ countries, deterministic fallback to `"GLOBAL"`)
- Asset-class priority table per country (e.g. MY: industrial_land, residential_land, commercial_land)
- Asset class -> query expansion (e.g. "industrial_land" -> ["industrial land", "factory site", "warehouse plot", "kilang", "kawasan perindustrian"])
- Dynamic override injection (`inject_dynamic_sector_priorities`) for runtime updates
- Cross-references `config/zoning_far_table.yaml` for per-category development potential

### Cognitive provider error handling

If all LLM providers are unavailable, LandIntel raises `CognitiveProviderError`. The pipeline orchestrator's **Cognitive Circuit Breaker** ([pipeline_orchestrator.py L334-355](../../src/pipeline_orchestrator.py)) catches this on the next pipeline pass and halts before ALNS executes. Principle: **fail loud, never run ALNS on hallucinated data.**

### Candidate qualification schema

```python
class QualifiedLandCandidate(BaseModel):
    parcel_name: str
    asset_class: str            # industrial_land | residential_land | commercial_land | agricultural_land | mixed_development_land | transit_oriented_land
    estimated_size_sqm: float | None
    asking_price_per_sqm: float | None  # nullable since Phase 17.4
    price_source: str           # extracted | inferred | no_info_extracted
    development_potential_score: float   # 0.0-1.0
    catalyst_proximity_score: float      # 0.0-1.0
    rezoning_probability: float | None   # 0.0-1.0
    confidence_score: float              # 0.0-1.0
    evidence_strength: float             # 0.0-1.0 (decoupled from confidence)
    reasoning: str
```

The score-clamping validator detects LLMs that emit `1-10` instead of `0-1` and rescales: `(1,10] / 10`, `(10,100] / 100`, clamp to `[0,1]`.

---

## 2. Catalyst Scout

### Purpose

The Catalyst Scout is the agent that discovers, classifies, and scores **predictive infrastructure catalysts** -- events that will change land values before the market prices them in. It runs as Stage 1 of LandIntel's discovery DAG and can also be invoked independently.

**Source:** [src/agentic_layer/agents/catalyst_scout.py](../../src/agentic_layer/agents/catalyst_scout.py), [src/agentic_layer/agents/temporal_change_detector.py](../../src/agentic_layer/agents/temporal_change_detector.py).

### Six catalyst typologies

| Typology | Data sources | Impact radius | Typical lead time |
|---|---|---|---|
| Highway/interchange | Government tender portals, news, contractor announcements | 5-15 km | 3-7 years |
| Transit line/station | Transit authority master plans, EIA filings, budget allocations | 0.5-3 km | 5-15 years |
| Port/airport expansion | Maritime/aviation authority announcements, contractor bids | 10-30 km | 5-10 years |
| SEZ/industrial park designation | Investment promotion board gazettes, parliamentary records | 2-10 km | 1-3 years |
| New township/master-planned development | Developer announcements, land-banking filings, master-plan submissions | 1-5 km | 3-8 years |
| Utility corridor (power, water, fibre) | Utility company CAPEX plans, regulatory filings | 0.2-2 km | 1-4 years |

Each catalyst requires **2 or more independent sources** before it is scored for the valuation engine. Single-source announcements are surfaced in the cockpit with `confidence=low` but not fed into financial projections.

### How it feeds LandIntel

The catalyst scoring produces a `catalyst_proximity_score` for every candidate parcel in the registry. The score combines typology weight, proximity decay (exponential by distance/radius), timeline urgency, and budget confidence. This score is a primary input to the LandValuationOracle and the ALNS site selector.

The specification as of 2026-07-06 is in the Catalyst Scout record (docs-vault).

---

## 3. LangGraph V6 Cognitive Board

The legacy V1 DAG was replaced by a supervisor-routed Plan-and-Solve graph (V6). The supervisor re-evaluates routing at every step, allowing flexible agent chaining and graceful degradation.

### Topology

```
START
  |
  v
supervisor --> data_agent --+
            |               |
            +-> pipeline_execution
            |               |
            +-> spatial_logistics_agent
            +-> land_valuation_specialist
            +-> regulatory_agent           (due-diligence)
            +-> environmental_agent        (due-diligence)
            +-> community_agent            (due-diligence)
            +-> contract_agent             (due-diligence)
            +-> debate_tribunal            (CFO vs Risk, constitutional critic)
            +-> narrative_agent --> END
```

Source: [src/agentic_layer/graph/workflow.py](../../src/agentic_layer/graph/workflow.py).

### Safety guarantees

- `MAX_ITERATIONS = 10` in the supervisor prevents infinite loops.
- Deterministic fallback (V1 pipeline) when no LLM is available.
- All routing decisions logged to the audit trail.

### Supervisor routing rules

The supervisor (`graph/agents/supervisor.py`) follows 7 rules:

1. **ALWAYS data_agent first** (if not yet completed) -- guarantees readiness audit.
2. **ALWAYS pipeline_execution before analytics** -- no debate without numbers.
3. **NEVER debate before spatial_logistics + land_valuation** -- base specialists first.
4. **Due-diligence specialists** (regulatory / environmental / community / contract) before tribunal.
5. **ALWAYS narrative last**.
6. **Force narrative + FINISH at iteration >= 10**.
7. **On blocked/failed**: narrative (memo describes blockage), then FINISH.

### State schema (`graph/state.py`)

```python
class GraphState(TypedDict):
    user_prompt: str
    scenario_city: str
    pipeline_request: PipelineRequest
    goal_profile: dict
    missing_data_flags: MissingDataFlags
    audits: dict
    agent_reports: dict[str, AgentReport]
    debate_transcript: list[DebateMessage]
    tool_execution_log: list
    errors: list[str]
    warnings: list[str]
    enrichment_actions: list[str]
    investment_verdict: InvestmentVerdict | None
    memo: str | None
```

Merge reducers (lines 22-42 of `state.py`):

- `merge_dicts()` -- update semantics for `audits`, `agent_reports`.
- `merge_string_lists()` -- append-only for `errors`, `warnings`, `enrichment_actions`.
- `merge_message_lists()` -- append-only for `debate_transcript`, `tool_execution_log`.

### Specialist nodes

| Node | Role | Key outputs |
|---|---|---|
| `data_agent` (~410 LOC) | RAG audit, missing-data detection, enrichment planning | `audits`, enrichment recommendations |
| `pipeline_execution` (~159 LOC) | Subprocess driver for the math backend (~66 s typical) | `PipelineRunResult` |
| `spatial_logistics_agent` (~229 LOC) | TDA cocycles, road-network routing, spatial gaps | Spatial findings + risk flags |
| `land_valuation_specialist` (~294 LOC) | 3-tier valuation ladder (web-cited / scaled / LLM) per asset class | Valuation findings + risk flags |
| `regulatory_agent` (~319 LOC) | Zoning permits, land-use compliance, title deed risk | Regulatory findings |
| `environmental_agent` (~374 LOC) | EIA-style review | Flood / contamination / slope risk |
| `community_agent` (~410 LOC) | Social-license-to-operate | Stakeholder engagement plan |
| `contract_agent` (~543 LOC) | Purchase agreement terms, title deed verification, counterparty concentration | Contract risk findings |
| `debate_tribunal` | Adversarial CFO vs Risk, constitutional critic, ensemble consensus | `investment_verdict` |
| `narrative_agent` (~856 LOC) | Investment memo + narrative dossier | `memo`, full audit appendices |

### Constitutional Critic (TR1-TR4)

[tribunal_critic.py](../../src/agentic_layer/services/tribunal_critic.py) enforces:

- **TR1** -- CFO arguments cite >= 1 financial metric with uncertainty bounds.
- **TR2** -- Risk HALT grounded in >= 1 `data_citations` + >= 1 `risk_flags`.
- **TR3** -- Competitor claims cite `regional_intelligence_context`.
- **TR4** -- Numeric figures traceable to structured data (advisory).

On violation: one-shot LLM revision; if still violated, pass-through with an audit tag.

A parallel `constitutional_critic.py` enforces analogous hard rules on **LandIntel candidates**.

### Ensemble consensus

When `REOS_TRIBUNAL_ENSEMBLE_RUNS=N` (N >= 2):

- N independent tribunal runs with varied temperatures (0.10 -> 1.00, step 0.15).
- Weighted majority: base 1.0 + 0.25 per internal-consensus run.
- Sticky-HALT tie-break when any run carries `P10_ROI_NEGATIVE` or `P10_LOSS_POSSIBLE`.
- `CONSENSUS_DISAGREEMENT_HIGH` flag for high inter-run variance.

See tribunal-ensemble.md for the full algorithm and flag set.

### Verdict resolution

```python
def _resolve_verdict(rounds, risk_flags, conditions):
    if any(flag in ("P10_ROI_NEGATIVE", "ZONING_CONFLICT_RISK") for flag in risk_flags):
        return "HALT"
    if "ROI_SPREAD_EXCESSIVE" in risk_flags:
        return "CONDITIONAL"
    if len(risk_flags) >= 2:
        return "CONDITIONAL"
    return "PROCEED"
```

### Narrative agent + dossier

The narrative agent (`graph/agents/synthesizer.py`, ~856 LOC) synthesises the final Investment Memo. Sections:

- Executive Summary
- Land Valuation Snapshot (GDV, buildable area, price-per-sqm bands)
- Due-Diligence Findings (per specialist)
- Risk Register (with consensus-disagreement annotation if applicable)
- Field Operations Action Plan
- Appendices: tribunal transcript(s), audit trails, full agent reports
- RAG dossier integration (memo templates per geography)

---

## 4. LLM Provider Strategy

All agents use the shared factory in [claude_provider.py](../../src/agentic_layer/claude_provider.py) (~990 LOC).

### Role-specific models

| Factory | Env knob | Default |
|---|---|---|
| `build_claude_chat_model()` | `REOS_CLAUDE_MODEL` | `claude-sonnet-4-6` |
| `build_reasoning_model()` | `REOS_CLAUDE_REASONING_MODEL` | inherits Claude model |
| `build_supervisor_model()` | `REOS_CLAUDE_SUPERVISOR_MODEL` | inherits |
| `build_debate_model()` | `REOS_CLAUDE_DEBATE_MODEL` | inherits |
| `build_narrative_model()` | `REOS_CLAUDE_NARRATIVE_MODEL` | inherits |
| `build_vlm_model()` | `REOS_CLAUDE_VLM_MODEL` | inherits |
| `build_utility_model()` | `REOS_CLAUDE_UTILITY_MODEL` | `claude-haiku-4-5` |

### Fallback ladder

1. **Claude (Anthropic)** -- primary, fail-closed by default.
2. **OpenAI** -- opt-in (`REOS_LLM_FALLBACK_ENABLED=1`). Fallback adapter strips Anthropic-specific features (cache control, beta headers).
3. **Ollama** -- deterministic local; auto-started when `REOS_TESTING_MODE=1`.

Every transition is logged to `data/.llm_provider_status.json` (active provider, fallback status, last error). The status is surfaced via `GET /api/v1/llm-status`.

### Prompt caching

`cached_system_message()` and `cached_text_block()` wrap prompts in `cache_control: {"type":"ephemeral"}`. Floor varies by model (1024 tokens for Sonnet/Opus, 2048 for Haiku). See [prompt-caching.md](prompt-caching.md).

### Cost-aware routing

- Haiku for triage / qualification / triplet extraction.
- Sonnet for reasoning, debate, narrative.
- Opus reserved for highest-stakes decisions when explicitly configured.
- DeepSeek available for extraction-tier tasks (`REOS_LANDINTEL_LLM_PROVIDER=deepseek`).
- Routing decisions logged via the `topaz` router (`src/runtime/topaz/router.py`).

---

## 5. Persistent Memory & Knowledge

### Agentic memory (LangGraph checkpoints)

- Default: SQLite (`langgraph-checkpoint-sqlite`).
- Optional Postgres adapter (`PostgresAgenticMemory`); see [persistence-layer.md](persistence-layer.md).
- API: `store_episode(state, verdict, memo)`, `recall_similar(city, keyword, top_k)`.

### Cross-run Knowledge Graph

- Default: JSON file at `cache/kg_store/v1.json`.
- Optional backends: Postgres (`REOS_KG_STORE=postgres`) or Neo4j (`REOS_KG_STORE=neo4j`) -- Neo4j is the recommended backbone for swarm runs.
- 5 Platform node types: `parcel`, `catalyst`, `zoning_district`, `owner_company`, `road_junction`.
- Deterministic UUID5 entity identity, 5-level entity resolution.
- Triplet extraction via dedicated GraphRAG LLM.
- Visualisation: `scripts/kg_visualize.py`.

See [knowledge-graph.md](knowledge-graph.md).

### Vector store (RAG)

- Default: FAISS in-process.
- Optional pgvector adapter; HNSW + cosine over 384-dim sentence-transformer embeddings.
- Multi-tenant via `REOS_TENANT_ID` / `REOS_WORKSPACE_ID` / `REOS_PROJECT_ID`.

### RAG knowledge base

- Multimodal: PDF (text + Claude Vision page extraction), PPTX, CSV.
- Scope inference: domain / asset-class / geography from file path tokens.
- Activation: `REOS_ENABLE_RAG=auto` (graceful degradation), `=1` (mandatory), `=0` (disabled).
- Poppler dependency for PDF rendering: `REOS_POPPLER_PATH`.

---

## 6. RLAIF Learning Loop

### Summary

1. Risk Agent emits `field_operations_tasks` when voting HALT / CONDITIONAL.
2. Field analysts submit outcomes via `POST /api/v1/field-feedback`.
3. Reward signals: +1.0 (confirmed), -0.8 (rejected), -0.4 (price overestimate), ...
4. Stored in the `field_feedback` SQLite table (Postgres adapter available).
5. Verdict-driven NDJSON labels are emitted at memo-sign time (idempotent).
6. Weekly cron (`ops/cron/finetune_gatv2.cron`) refits GATv2 when >= `MIN_LABELS` labels are present.
7. `scripts/finetune_gatv2.py` and `scripts/train_gatv2.py` orchestrate the training; `REOS_GATV2_LOAD_LATEST=1` deploys the latest version at pipeline time.

See gnn-training.md for the training-pipeline details.

---

## 7. Synthetic Market Context

When LandIntel discovers a new geography with no reference market data, it generates a `SyntheticMarketContext` via the LLM:

```python
class SyntheticMarketContext(BaseModel):
    country: str
    district: str
    industrial_land_price_per_sqm: float
    residential_land_price_per_sqm: float
    commercial_land_price_per_sqm: float
    agricultural_land_price_per_sqm: float
    construction_cost_per_sqm: float
    corporate_tax_rate_pct: float
    zoning_far_defaults: dict[str, float]
    title_deed_transfer_cost_pct: float
    foreign_ownership_allowed: bool
    market_insights: str
```

The LLM uses web search tools to research land prices, construction costs, tax rates, and zoning regulations for the target country / district. This enables financial projections for any geography without pre-loaded market assumptions.

---

## 8. MCP Server

`src/agentic_layer/mcp/server.py` exposes the Platform platform as Model Context Protocol tools (FastMCP, SSE + stdio). See [api/mcp-tools.md](../api/mcp-tools.md) for the tool catalogue.

Auth + rate-limit middleware on MCP routes (`src/api/app.py` L96).

---

## 9. Phase Index

| Phase | Topic | Sign-off |
|---|---|---|
| 00 | Characterization + replay harness | phase-00 |
| 01 | Schema 2.0.0 | phase-01 |
| 02 | Schema 2.0.1 (`rag_status`) | phase-02 |
| 03 | Schema 2.0.2 (provenance + dedup) | phase-03 |
| 04 | Schema 2.0.3 (sweep tiers) | phase-04 |
| 05 | TD-006 modularisation | phase-05 |
| 06 | Schema 2.1.0 (qualification warning + health) | phase-06 |
| 07 | Schema 2.1.1 (KG links + hints) | phase-07 |
| 08 | Active learning + ensemble consensus | phase-08 |
| 09 | Schema 2.1.2 (streaming sidecar) | phase-09 |
| 10 | Operational hardening | phase-10 |
| 11 | Schema 2.2.0 | phase-11 |
| 12 | Cost-aware routing + policy gate | phase-12 |
| 13 | Schema-version enforcement | phase-13 |
| 14 | Schema 3.0.0 | phase-14 |
| 15 | Entity resolution | phase-15 |
| 16 | Land seasonality | phase-16 |

---

## References

- [Land Valuation](land-valuation.md) -- LandValuationOracle + AVM + hedonic model
- Tribunal Ensemble
- [Knowledge Graph](knowledge-graph.md)
- [Persistence Layer](persistence-layer.md)
- [Prompt Caching](prompt-caching.md)
- GNN Training Pipeline
- [MCP Tools Reference](../api/mcp-tools.md)
- Dated records in docs-vault: Agents Overview (2026-07-06) · LandIntel Discovery (2026-07-13) · Catalyst Scout (2026-07-06) · Module Inventory (2026-07-13) · Implementation Phases (WTB original, 2026-05-09) · Research Roadmap (WTB original, 2026-05-18)
