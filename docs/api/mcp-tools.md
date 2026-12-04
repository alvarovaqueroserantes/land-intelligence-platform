# MCP Tool Reference

**Server:** Platform-Spatial-Intelligence-Cognitive-Board v7.0
**Protocol:** Model Context Protocol (FastMCP)
**Transports:** SSE (default, port 8001) - stdio

## Starting the Server

```bash
# SSE transport (for Claude Desktop, external copilots)
fastmcp run src/agentic_layer/mcp/server.py --transport sse --port 8001

# stdio transport (for CLI integrations)
fastmcp run src/agentic_layer/mcp/server.py --stdio
```

## Authentication

When `REOS_MCP_API_KEY` is set, all calls through the FastAPI MCP routes (`/api/v1/mcp/*`) require an `X-Api-Key` header matching that value. The MCP server process itself does not enforce auth; the FastAPI middleware does.

## Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `REOS_ACTIVE_RUN_REF` | (latest run) | Default run reference for all artifact-reading tools |
| `REOS_CITY_SLUG` | canonical scenario slug | City slug used to resolve run paths |
| `REOS_MCP_API_KEY` | (unset, no auth) | Require this key in `X-Api-Key` header |
| `REOS_API_BASE_URL` | `http://localhost:8000` | FastAPI base URL for `run_region_analysis` |
| `REOS_MCP_TOOLS_CACHE_TTL` | `30` | Seconds the MCP host caches the aggregated tool list (external stdio servers spawn a subprocess per connect; keeps the capabilities poll cheap). `0` disables. |

## External MCP servers (the platform as an MCP host)

The conversational assistant is itself an **MCP host** (`assistant/mcp_host.py`): it
always connects to the own FastMCP server **in-memory** (the domain tools below)
and, additionally, to any server declared in [`config/mcp_servers.yaml`](../../config/mcp_servers.yaml),
merging their tools into the assistant's surface (`GET /api/v1/assistant/status` →
`capabilities.mcpTools`). The host is **fail-soft**: a server that can't launch
(missing package/key) logs a warning and contributes no tools — chat never breaks.

Each entry is `url:` (Streamable-HTTP / SSE) or `command:`(+`args`/`env`) for a
stdio subprocess (built into a FastMCP MCPConfig — a bare command string is not a
valid target):

```yaml
servers:
  sequential-thinking:
    command: npx
    args: ["-y", "@modelcontextprotocol/server-sequential-thinking"]
  memory:
    command: npx
    args: ["-y", "@modelcontextprotocol/server-memory"]
    env: { MEMORY_FILE_PATH: "data/runtime/mcp_memory.json" }
```

**Shipped default (keyless, safe):** `sequential-thinking` (structured reasoning)
+ `memory` (persistent knowledge-graph memory) + `filesystem` (read/write **scoped
to `data/runtime/agent_workspace/`** — never the repo, `.env`, or run artifacts) —
the assistant exposes **40** tools (own 16 + 24 external). `git` / `fetch` / GitHub
/ remote servers are documented one-uncomment-away in the config (they need a key,
or `uv`/`uvx` — not on PATH here — or would expose the repo — a deliberate opt-in).

## Health Check

```
GET /api/v1/mcp/health
```

Returns server version, the full tool list, per-server health (`servers: [{server,
connected, toolCount}]` across the own + external servers), auth status, and
supported transports.

---

## Valuation Simulation Tools

### `simulate_land_valuation`

Run the Land Valuation Oracle automated valuation model (AVM) for a candidate parcel, blending spatial hedonic regression with comparable-sales triangulation.

| Parameter | Type | Description |
| --- | --- | --- |
| `area_sqm` | float | Parcel area in square metres |
| `zoning_class` | string | Zoning classification (commercial, industrial, residential, agricultural, mixed_use) |
| `proximity_transit_m` | float | Distance to nearest transit node in metres |

Returns: estimated market value (EUR/sqm), confidence interval (P10/P90), comparable count, hedonic R-squared, and blend weight.

---

### `calculate_spatial_accessibility`

Calculate drive-time accessibility metrics for a parcel to key infrastructure nodes using the elevation-aware router.

| Parameter | Type | Description |
| --- | --- | --- |
| `parcel_node_id` | string | Node ID of the candidate parcel |
| `infra_node_id` | string | Node ID of the infrastructure node (motorway junction, port, transit station) |

Returns: drive-time (minutes), road distance (km), elevation profile, and accessibility score (0-100).

---

### `project_viability_score`

Project the development viability score for a land parcel and classify its marketability tier.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `area_sqm` | float | -- | Parcel area |
| `slope_pct` | float | -- | Average terrain gradient percentage |
| `flood_risk` | string | `low` | Flood risk classification (low / moderate / high) |
| `zoning_class` | string | -- | Current zoning classification |
| `proximity_infra_km` | float | -- | Distance to nearest major infrastructure |
| `land_price_eur_sqm` | float | -- | Current asking or estimated land price |

Returns: `viability_score` (0-100), `marketability_tier` (prime / investment_grade / value_add / distressed), individual factor breakdowns.

---

### `estimate_development_economics`

Combines viability scoring with financial projection.

All parameters from `project_viability_score`, plus:

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `estimated_capex_eur` | float | 0.0 | Estimated development capital expenditure |
| `target_roi_pct` | float | 15.0 | Target return on investment percentage |
| `holding_period_years` | float | 5.0 | Expected holding period in years |

Returns: viability result plus `projected_npv_eur`, `projected_irr_pct`, `payback_years`, and `recommendation` (acquire / due_diligence / pass).

---

## Artifact Reader Tools

All artifact readers accept an optional `run_ref` string. When omitted they resolve to `REOS_ACTIVE_RUN_REF` or the latest run on disk.

### `read_master_plan`

Reads `03_processed/site_selection_master_plan.json` -- the ALNS-optimised parcel portfolio plan with financial projection, temporal roadmap, and selected site metadata.

### `read_business_projection`

Reads `03_processed/business_case_projection.json` -- valuation summary, pricing context, viability scoring, and Monte Carlo sensitivity Pareto frontier.

### `read_sensitivity_frontier`

Reads `03_processed/sensitivity_pareto.json` -- P10/P50/P90 bands for ROI, CAPEX, revenue, and land value appreciation across 1 000 Monte Carlo simulations.

### `read_topological_insights`

Reads `03_processed/topological_insights.json` -- TDA (Topological Data Analysis) features: Betti numbers, persistence diagrams, void radii, and network resilience scores.

---

## Tribunal and Intelligence Tools

### `get_field_operations`

Return the field due-diligence tasks generated by the Risk Agent for a run.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `run_ref` | string | `REOS_ACTIVE_RUN_REF` | Target run reference |

Returns:

```json
{
  "run_ref": "20260504T091913Z",
  "task_count": 2,
  "field_operations_tasks": [
    { "target": "Parcel B-12 City A Sentral", "coordinates": "3.12N, 101.7E", "action": "Verify zoning certificate" }
  ]
}
```

Tasks are populated when the tribunal verdict is HALT or CONDITIONAL and uncertainty flags (`ROI_SPREAD_EXCESSIVE`, `CAPEX_UNCERTAINTY_HIGH`, `ZONING_UNCERTAINTY`, `TITLE_IRREGULARITY`) are active. Empty list for PROCEED verdicts.

---

### `get_market_graph`

Return the GraphRAG competitive relational graph for a run.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `run_ref` | string | `REOS_ACTIVE_RUN_REF` | Target run reference |

Returns:

```json
{
  "triplet_count": 3,
  "triplets": [
    { "subject": "Developer Alpha", "predicate": "COMPETES_FOR_LAND_IN", "object": "Developer Beta", "raw": "..." }
  ],
  "raw_section": "..."
}
```

Valid predicates: `COMPETES_FOR_LAND_IN` - `SHARES_INFRASTRUCTURE_CORRIDOR_WITH` - `ADJACENT_TO` - `WITHIN_ZONING_DISTRICT`.

Empty when the LLM was unavailable during the LandIntel run or fewer than 2 candidates qualified.

---

### `get_debate_transcript`

Return a summarized tribunal debate transcript (arguments truncated to 400 characters).

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `run_ref` | string | `REOS_ACTIVE_RUN_REF` | Target run reference |

Returns rounds with: `round`, `role` (cfo/risk), `recommendation`, `argument_snippet`, `risk_flags`, `field_operations_tasks`.

---

### `get_investment_memo`

Return the full investment memo markdown for a run.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `run_ref` | string | `REOS_ACTIVE_RUN_REF` | Target run reference |

Returns: `{ run_ref, memo, char_count }`. The memo includes the executive summary, CFO position, Risk Agent objections, conditions, and the Field Operations table when tasks were generated.

---

### `get_run_status`

Return the execution status and tribunal verdict for a run.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `run_ref` | string | `REOS_ACTIVE_RUN_REF` | Target run reference |

Returns: `status`, `verdict` (PROCEED/CONDITIONAL/HALT), `consensus_reached`, `rounds_completed`, `risk_flags`, `conditions`.

---

### `run_region_analysis`

Submit a new region analysis job to the FastAPI backend (non-blocking).

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `city` | string | -- | City or locality label |
| `country` | string | -- | Country name |
| `radius_km` | float | 60.0 | Discovery search radius |

Returns: `{ job_id, status: "submitted", estimated_minutes: 8 }`. Requires `REOS_API_BASE_URL` and a running FastAPI instance.

---

## Market Research Tool

### `search_web_market_data`

Search the web for land market data (land prices, zoning changes, infrastructure announcements, transaction comparables) for a country using DDGS.

| Parameter | Type | Description |
| --- | --- | --- |
| `country` | string | Country name to research |

Returns up to 5 web results with titles, URLs, and snippets.
