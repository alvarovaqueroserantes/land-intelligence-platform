# Platform LandIntel — Documentation

**Last Updated:** 2026-09-13

`docs/` holds only the technical documentation that `scripts/check_doc_references.py` can verify: every path a doc quotes must be in git, every `REOS_*` variable it names must be read by the code, and every relative link must resolve. The gate is a blocking CI step; run it locally with `make docs-check`. Plans, reports, sign-offs, deliverables and other development records are dated records in `alvarovaqueroserantes/docs-vault` — the ones that used to live in this folder are indexed in docs/08-knowledge/re-os/README.md.

Code is the source of truth: when a doc and the code disagree, fix the doc (or remove the claim) in the same change.

---

## New here? Read this first

| Time | What |
|---|---|
| 5 min | [Onboarding overview](onboarding/README.md) |
| 10 min | [Quickstart](onboarding/quickstart.md) — install + run one workflow end-to-end |

For AI assistants (Claude Code / Codex / Cursor / …): **[AI-Assistant Instructions](contributing/ai-assistant-instructions.md)** is the operating contract.

## Where to Start (by goal)

| Goal | Start here |
|---|---|
| I want to run the system | [Quickstart](onboarding/quickstart.md) + [Runbook](operations/runbook.md) |
| I want to launch a budget-capped autonomous run (keys → preflight → run) | [Swarm Runbook](operations/swarm-runbook.md) |
| I want to configure environment variables | [Environment Variables](operations/environment-variables.md) |
| I want to understand the unified Phase 0 / 1 / 2 orchestrator | [SpatialIntelligenceWorkflow](technical/spatial-intelligence-workflow.md) |
| I want the as-built agent picture | [Agent Architecture (canonical)](technical/agent-architecture.md) |
| I want to understand the AI agents | [Agentic Intelligence](technical/agentic-intelligence.md) |
| I want to understand the algorithms | [Spatial Algorithms](technical/spatial-algorithms.md) |
| I want to understand land valuation | [Land Valuation](technical/land-valuation.md) |
| I want to run the platform 24/7 with per-asset-class agents | [Autonomous Land Swarm](technical/autonomous-land-swarm.md) |
| I want to understand the cross-run Knowledge Graph | [Knowledge Graph](technical/knowledge-graph.md) |
| I want to route LLM calls by cost/tier (DeepSeek ↔ Claude) | [Model Router](technical/model-router.md) |
| I want to understand the API | [API Reference](api/api-reference.md) + [MCP Tools Reference](api/mcp-tools.md) |
| I want to change code or docs in this repository | [Contributing](contributing/README.md) |

---

## Documentation Map

### Architecture Layer

| Document | Purpose |
|---|---|
| [Runtime & SaaS Transition Layer](architecture/runtime-saas-layer.md) | `src/runtime/` modules: Academy job bus, artifact store, Halo scheduler, Topaz router, policy engine, Graphectory, persistence, security |
| LandIntel Architecture | Mermaid diagrams whose legend anchors are checked by `scripts/ci_check_diagram_anchors.py` and `tests/test_diagram_anchors.py` |
| [Registry Schema-Version Changelog](architecture/registry-schema-changelog.md) | One row per registry `schema_version`; the table `scripts/check-schema-version-changelog.py` checks |

### Technical Deep Dives

| Document | Purpose |
|---|---|
| [SpatialIntelligenceWorkflow](technical/spatial-intelligence-workflow.md) | Phase 0 + Approval Gate + Phase 1 + circuit breaker + Phase 2 — canonical orchestrator |
| [Spatial Algorithms](technical/spatial-algorithms.md) | Road-network distances, MSSP, TDA, GATv2, ALNS, valuation models — algorithm-level |
| [Agentic Intelligence](technical/agentic-intelligence.md) | LandIntel discovery agent, catalyst scout, LangGraph cognitive board, LLM provider strategy, memory, RLAIF loop, MCP server |
| [Land Valuation](technical/land-valuation.md) | LandValuationOracle + AVM + spatial hedonic model + country prior resolver |
| [Property Portals](technical/property-portals.md) | Portal registry and the web-search router |
| **Agent Platform** | |
| [Agent Architecture (canonical)](technical/agent-architecture.md) | The as-built agent picture: the three agent systems over the backbone layers, plus invariants |
| [Autonomous Land Swarm](technical/autonomous-land-swarm.md) | Conductor + asset-class desks for 24/7 autonomous discovery (shadow by default) |
| [Flow-1 Multi-Agent Architecture](technical/swarm-multiagent-architecture.md) | Swarm agent tree, parallelism, token isolation, cockpit `/swarm` surface |
| **Shared Infrastructure** | |
| [Knowledge Graph](technical/knowledge-graph.md) | Cross-run entity accumulation, deterministic UUID5, JSON / Postgres / Neo4j backends |
| [Persistence Layer](technical/persistence-layer.md) | Vector store, cross-run KG and LangGraph checkpoint backends |
| [Prompt Caching](technical/prompt-caching.md) | Anthropic ephemeral cache helpers and their per-model floor |
| [Model Router](technical/model-router.md) | Provider-agnostic tiered routing; one knob swaps the provider family |

### API & Tools

| Document | Purpose |
|---|---|
| [API Reference](api/api-reference.md) | FastAPI control-plane routes and the Next.js BFF proxies |
| [MCP Tools Reference](api/mcp-tools.md) | MCP server tools, authentication and external MCP servers |

### Operational & Configuration

| Document | Purpose |
|---|---|
| [Environment Variables](operations/environment-variables.md) | `REOS_*` reference |
| [Runbook](operations/runbook.md) | Operator command reference |
| [API & Provider Strategy](operations/api-strategy.md) | External-API inventory, provider cascade, cost levers |
| [Swarm Runbook](operations/swarm-runbook.md) | Keys → preflight → shadow dry-run → live budget-capped run |
| [Security](operations/security.md) | Secrets, network egress, local file access, HTTP surface, data handling |
| [LLM Cassettes](operations/llm-cassettes.md) | Record/replay of LLM responses for deterministic offline runs |
| [Postgres Everywhere](operations/postgres-everywhere.md) | Postgres + pgvector setup and migration |
| [Windows Machine Prep](operations/windows-machine-prep.md) | Windows operations scripts |

### Onboarding & Contributing

| Document | Purpose |
|---|---|
| [Onboarding overview](onboarding/README.md) | First-time-reader path |
| [Quickstart](onboarding/quickstart.md) | Install + run one workflow |
| [AI-Assistant Instructions](contributing/ai-assistant-instructions.md) | Operating contract for AI assistants |
| [Contributing index](contributing/README.md) | Contributor rules, including this documentation policy |
| [Branching Model](contributing/branching-model.md) | `main` and `dev` only; `feature/*` / `fix/*` → PR into `dev` → fast-forward `main` |
| [Canonical Land Vocabulary](contributing/land-vocabulary.md) | Land lexicon and the WTB → land rename map |

### Frontend

| Document | Purpose |
|---|---|
| [Frontend README](../frontend/README.md) | Cockpit dev, build and test commands |
| [Cockpit e2e smoke tests](../frontend/tests/e2e/README.md) | Playwright specs with the BFF mocked |

### Reference data

| File | Purpose |
|---|---|
| `docs/improvements/baselines/landintel-baseline-20260504T091913Z.json` | LandIntel replay baseline written and compared by `scripts/replay-landintel.py` |

---

> Business context, decisions, audits and roadmap for this product live in\
> alvarovaqueroserantes/docs-vault → docs/04-products/RE-OS_LANDINTEL.md.\
> Do not add them here: this folder holds only what the doc-reference gate can verify.\
> Development records go there as dated records (docs/08-knowledge or docs/05-audits).
