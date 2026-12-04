# API Reference

**Last Updated:** 2026-07-18
**Verified Against:** [src/api/app.py](../../src/api/app.py), [src/api/kg_service.py](../../src/api/kg_service.py), [src/api/assistant_service.py](../../src/api/assistant_service.py), [src/api/conversation_service.py](../../src/api/conversation_service.py), [src/agentic_layer/assistant/conversation_store.py](../../src/agentic_layer/assistant/conversation_store.py), [src/api/site_service.py](../../src/api/site_service.py), [src/api/portfolio_service.py](../../src/api/portfolio_service.py), [src/api/service.py](../../src/api/service.py), [src/api/providers_service.py](../../src/api/providers_service.py), [src/api/system_service.py](../../src/api/system_service.py), [src/api/agent_registry_service.py](../../src/api/agent_registry_service.py), [src/runtime/backbone_flags.py](../../src/runtime/backbone_flags.py).

## Overview

There are two HTTP layers:

- **FastAPI control plane** at `src/api/app.py` -- the authoritative surface (all `/api/v1/*` routes).
- **Next.js BFF routes** at `frontend/src/app/api/*` -- thin proxies onto FastAPI (section 12).

**Conventions**

- Mutating routes are gated by `RBAC_OPERATOR` or `RBAC_ANALYST` dependencies (`src/runtime/security/auth.py`). Authentication is opt-in: when disabled, every caller is treated as OPERATOR.
- All scenario routes are scoped by `CITY_SLUG` (loaded from `src/api/service.py`).
- Pipeline-launch routes go through the Bounded-Agentic policy engine (`src/runtime/policy/engine.py`) and return `policyDecisions` in the response.
- **The canonical launch surface is `POST /api/v1/workflows`** ([section 1 below](#1-pipeline--real-time-status)). It composes Phase 0 + Approval Gate + Phase 1 + Phase 2 (opt-in). The legacy `POST /api/v1/pipeline` / `POST /api/v1/site/runs` routes remain available during the v1.x deprecation window for older integrations.

---

## 1. Pipeline and Real-Time Status

### `POST /api/v1/workflows` (canonical)

Run the full `SpatialIntelligenceWorkflow` (Phase 0 -> 1 -> 2) in a single call. Successor to the manual chain of `POST /api/v1/jobs jobType=landintel` -> `PUT /api/v1/runs/{ref}/candidates` -> `POST /api/v1/pipeline` -> `POST /api/v1/jobs jobType=tribunal`. See [SpatialIntelligenceWorkflow](../technical/spatial-intelligence-workflow.md) for the full lifecycle.

**Request body (`WorkflowRequest`):**

```json
{
  "citySlug": "city_a_macro_region",
  "scenarioId": null,
  "anchorSite": {"lat": 3.1390, "lon": 101.6869, "label": "City A Sentral"},
  "discovery": {
    "radiusKm": 100.0,
    "tierScheduleKm": [25.0, 50.0, 75.0, 100.0],
    "polyglotLanguages": ["en", "ms", "zh"],
    "maxCandidates": 200,
    "allowInventoryFallback": false,
    "allowLlmScoring": true,
    "countryCode": "MY"
  },
  "useExistingRegistry": null,
  "approval": {
    "mode": "auto_approve_all",
    "manifestPath": null,
    "callbackTimeoutSeconds": 1800,
    "minimumApproved": 1
  },
  "tribunal": {
    "specialists": ["regulatory", "environmental", "community", "contract"],
    "ensembleRuns": 5,
    "allowWebEnrichment": false
  },
  "pipelineMode": "anchored_single_site",
  "pipelineRadiusKm": 100.0,
  "skipMonteCarlo": false,
  "dryRun": false,
  "providerOverrides": {}
}
```

**Approval modes** (matches `ApprovalMode` enum):

- `auto_approve_all` (default) -- promote every Phase 0 candidate.
- `manifest` -- read approve/reject decisions from `manifestPath` JSON (`{"approved_ids":[...], "rejected_ids":[...]}`).
- `interactive_cli` -- terminal prompts (CLI only).
- `api_callback` -- wait (up to `callbackTimeoutSeconds`) for the cockpit to call `PUT /api/v1/runs/{ref}/candidates/finalize`.

**Optional sections:**

- `discovery` omitted **and** `useExistingRegistry` omitted -> workflow refuses (need a Phase 0 source).
- `discovery` omitted **and** `useExistingRegistry: "path/to/approved_candidate_registry.json"` -> resume mode, skip Phase 0.
- `tribunal` omitted -> Phase 2 is skipped (default).
- `dryRun: true` -> exit after Approval Gate; no Phase 1 or Phase 2 cost incurred.

**Response (synchronous, JSON):**

```json
{
  "runRef": "20260706T120000Z",
  "runDir": "data/scenarios/city_a_macro_region/runs/20260706T120000Z",
  "success": true,
  "dryRun": false,
  "totalSeconds": 1834.21,
  "discovery": {"totalCandidates": 200, "cognitiveFailure": false, "cacheHit": false, "...": "..."},
  "approval": {"approvedCount": 200, "rejectedCount": 0, "mode": "auto_approve_all", "...": "..."},
  "circuitBreaker": {"abort": false, "severity": "warning", "reasons": [], "detail": {}},
  "pipelineCompleted": true,
  "pipelineSummary": {"masterPlan": "...", "businessCaseProjection": "...", "...": "..."},
  "tribunal": null,
  "error": null,
  "policyDecisions": [{"rule": "anchor_coordinates_valid", "decision": "ALLOW", "...": "..."}]
}
```

Authentication: `RBAC_OPERATOR`. Policy engine: `evaluate_pipeline_launch` (anchor + radius validity, scenario whitelist).

### `PUT /api/v1/runs/{run_ref}/candidates/finalize`

Releases an `api_callback` Approval Gate. Drops a finalize marker that the gate's poll loop watches for. Idempotent.

**Body (optional):** `?notes=<free-form-text>` query param.

**Response:**

```json
{"finalised": true, "runRef": "20260706T120000Z", "markerPath": "data/.../approval_finalised.txt"}
```

### `POST /api/v1/pipeline` (legacy -- preserved during v1.x)

Launches the spatial pipeline with the canonical `ScenarioRequest`.

```json
{
  "mode": "anchored_single_site",
  "scenarioId": "kl_single_site_poc",
  "sourceRunRef": "20260420T171514Z",
  "anchorSite": {"lat": 3.1390, "lon": 101.6869, "label": "City A Sentral reference site"},
  "searchRadiusKm": 50,
  "providerOverrides": {}
}
```

Supported `mode` values: `macro_discovery`, `anchored_single_site`.

Behaviour:

- Defaults to `versioned` storage and `reuse` cache policy.
- Falls back to `DEFAULT_ANCHOR_SITE` when no anchor supplied in `anchored_single_site` mode.
- Promotes approved staged candidates when `sourceRunRef` points to a reviewed candidate registry.
- Returns `policyDecisions` (anchor coordinates, radius validity).
- **New integrations should adopt `POST /api/v1/workflows`** which supersedes the manual job chain.

### `GET /api/v1/pipeline/status`

Returns the active pipeline snapshot:

```json
{"state": "running" | "idle" | "completed" | "failed" | "cancelled" | "error", "stage": "...", "progress": 0..100}
```

### `GET /api/v1/pipeline/stream`

Roadmap 5.1 / Step 16 -- **Server-Sent Events** for pipeline status. Replaces the 3 s polling loop the dashboard previously ran against `/api/v1/pipeline/status`.

**Event contract**

- `event: status` -- emitted immediately on connect, then whenever the `(state, stage, progress)` triple changes. `data` is the same JSON shape as the polling endpoint.
- `event: heartbeat` -- emitted once every 10 polls (~10 s) so reverse proxies do not drop idle connections. `data: {"ts": <monotonic_time>}`.
- `event: complete` -- final snapshot when state is in {`idle`, `completed`, `failed`, `cancelled`}; the stream then closes.
- `event: timeout` -- emitted if the stream stays open longer than 30 min (`_PIPELINE_STREAM_MAX_DURATION_SECONDS`).

---

## 2. Site (Global Oracle) Surface

### `POST /api/v1/site/preview`

Returns a backend-native `SitePreviewResponse` before launching a real run. Useful to surface degradation warnings up-front.

Key sections returned: `site`, `coverage` (supportTier, physicalCoverage, discoveryCoverage, knowledgeCoverage, commercialCoverage, degradationCodes, warnings, operatingProfile), `discoveryPlan`, `providers`, `presetOptions`.

### `POST /api/v1/site/runs`

Canonical anchored-launch route. Requires the strict site contract:

```json
{
  "mode": "anchored_single_site",
  "scenarioId": "kl_single_site_poc",
  "site": {
    "label": "Arbitrary Regional Site",
    "lat": 3.1390,
    "lon": 101.6869,
    "source_type": "manual_coordinates",
    "source_value": "3.1390,101.6869"
  },
  "searchRadiusKm": 50,
  "providers": {"maps": true, "web": true, "rag": true, "llm": true},
  "options": {"runLandIntel": true, "runValuation": true, "runTribunal": true, "runMonteCarlo": true}
}
```

FastAPI persists `site`, `coverageAssessment`, `operatingProfile`, `discoveryPlan`, `source_type`, `source_value` on the run, runs the policy engine, and returns `policyDecisions`.

For a new site **without** `sourceRunRef`, this route starts a **discovery-preflight** run and does **not** launch the math pipeline. After candidate approval, call the same route with `sourceRunRef` to promote approved candidates.

### `GET /api/v1/site/runs/{run_ref}/dashboard`

Returns the backend-native `SiteDashboardResponse` consumed by `/site`. Sections include `site`, `coverage`, `providers`, `provenance` (with `externalMapsProvider`, `inventoryFallbackUsed`, `artifacts`, `knownDegradations`), `discovery` (with provider/qualification details), `map`, `optimizer`, `valuation`, `businessCase`, `tribunal`, `explainability` (executiveSummary, whyThisSite.{headline,bullets,parcelCards}, sensitivityNarratives, nextBestActions), `runTrace`, `whatIfCapabilities`.

Draft discovery runs are supported. Optimizer/business-case sections are empty until the math pipeline runs.

### `GET /api/v1/site/runs/{run_ref}`, `.../trace`, `.../logs`

Site-scoped aliases of the run summary/trace/log endpoints.

### `GET /api/v1/site/runs/{run_ref}/artifacts`

Returns the artifact catalog. Response now includes `catalog`, a `LocalArtifactStore` catalog (artifact ids, file URIs, media types, byte sizes, SHA-256 checksums).

### `POST /api/v1/site/runs/{run_ref}/what-if`

Runs a fast micro-simulation against the current anchored dashboard.

Supported deltas: `land_price_delta_eur_sqm`, `capex_delta_pct`, `interest_rate_delta_pct`, `occupancy_delta_pct`, free-form `prompt`.

**Deterministic** partial rerun over the current business-case state. It does **not** rebuild LandIntel, the graph, or ALNS.

### `GET /api/v1/site/runs/{run_ref}/land-intel/stream`

Server-Sent Events feed for live LandIntel candidate discovery. Emits candidates as they land in the NDJSON sidecar (`<run>/04_agentic/maps_candidate_registry.ndjson`).

---

## 3. Portfolio Optimisation

Roadmap 5.3 / Step 5.

### `POST /api/v1/portfolio/optimize`

Body (`PortfolioOptimizationRequest`):

```json
{
  "anchor_projections": [
    {"run_ref": "20260504T091913Z", "expected_roi_pct": 14.2, "roi_sigma_pct": 4.1, "capex_eur": 12500000, "label": "City A Sentral"}
  ],
  "budget_eur": 50000000,
  "risk_aversion": 0.5,
  "correlation_rho": 0.2,
  "solver": "mean_variance",
  "allow_partial": true,
  "persist_to_run": {"city_slug": "global_coordinate_anchor", "run_ref": "20260504T091913Z"}
}
```

Notes:

- Exactly one of `sweep_payload` (a full `land_intel_agent.sweep_multi_anchor` envelope) or `anchor_projections` must be supplied.
- `solver` in {`mean_variance`, `binary_greedy`}. Default mean-variance uses scipy SLSQP under the hood; failure paths fall back to greedy and report `solver_used` accordingly.
- `persist_to_run` writes the result to `<run_dir>/04_agentic/portfolio_optimization.json`.

Response includes the chosen weights, expected return, variance, `solver_used`, and (when persisted) the artifact URI.

### `POST /api/v1/portfolio/efficient-frontier`

Sweep over a log-spaced grid of `risk_aversion` values. Each point includes its own `solver_used` (so frontiers built from a mixed SLSQP / greedy run remain auditable).

---

## 4. Runs, Artifacts and Trace

### `GET /api/v1/runs`

Returns the run-list metadata (`runRef`, `status`, `createdAt`, `isLatest`, `scenarioId`, `mode`, `anchorLabel`, `anchorRadiusKm`).

### `GET /api/v1/runs/{run_ref}`

Single-run summary.

### `GET /api/v1/runs/{run_ref}/trace`

Structured trace: current state, current stage, progress, stage telemetry, tribunal status, candidate counts, resolved log paths.

### `GET /api/v1/runs/{run_ref}/logs?type=pipeline|landintel|tribunal&lines=200`

Tail output for any of the three log channels.

### `GET /api/v1/runs/{run_ref}/mailbox`

Mailbox messages for the run (currently local JSON under `data/runtime/academy/mailboxes`).

### `POST /api/v1/runs/{run_ref}/cancel`

Appends a cancellation request to the mailbox. Cancellation is cooperative; in-flight subprocesses are not forcibly killed yet.

### `GET /api/v1/runs/{run_ref}/semantic-audit`

Returns persisted Graphectory audit output when present. Otherwise FastAPI computes a best-effort audit from the run's tribunal artifacts.

### `DELETE /api/v1/runs?runRef=<run>`

Deletes the run directory and rewrites `city_manifest.json`.

### `GET /api/v1/runs/stage-history?limit=5`

Paginated stage execution history for the active scenario.

---

## 5. Academy Jobs

### `POST /api/v1/jobs`

Queues a job on the local JSON job bus (the Academy production-target shim).

```json
{
  "jobType": "pipeline" | "landintel" | "tribunal" | "what_if" | "meta_tool",
  "scenarioId": "kl_single_site_poc",
  "runRef": null,
  "sourceRunRef": null,
  "payload": {},
  "priority": "normal",
  "idempotencyKey": "site:lat:lon:radius:options"
}
```

Returns the queued job and its initial events.

### `GET /api/v1/jobs/{job_id}`

Job snapshot.

### `GET /api/v1/jobs/{job_id}/events`

`queued | running | completed | failed | cancelled` events.

### `GET /api/v1/jobs/{job_id}/stream`

Server-Sent Events feed of job events. Same fallback pattern as the pipeline stream.

### `POST /api/v1/jobs/{job_id}/cancel`

Cooperative cancellation flag (workers skip cancelled jobs before execution).

---

## 6. LandIntel Discovery

### `GET /api/v1/land-intel?runRef=<ref>`

Returns the staged `04_agentic/maps_candidate_registry.json` for the run. Includes `target_bbox`, the exact `discovery_plan`, explicit `inventory_fallback_used`, per-candidate `valuation_role`, `optimizer_category`, `matched_target_id`, KG links (`kg_links`), provenance bundle, priority score, dedup cluster id, and Phase 17.13-B operator-grade metadata (industry_code, lat/lon, address, area_sqm_known, source_ids).

### `POST /api/v1/land-intel`

Body: `LandIntelRequest`. Supported actions:

- `action: "maps_sweep"` -- creates/refreshes the candidate registry. Asynchronous: writes a `running` registry immediately, returns without blocking on full execution. Can launch from an existing `runRef` or directly from a new site (sends `site`, `searchRadiusKm`, optional `scenarioId`, provider toggles).
- `action: "update_reviews"` -- persists approval decisions (states: `pending_review`, `approved`, `rejected`, `needs_review`).

Staged-registry lifecycle: `running` -> `completed` | `degraded`.

### `POST /api/v1/land-intel/entity-override`, `GET .../entity-overrides`, `DELETE .../entity-override`

Operator-tier (Level 0) entity-resolver override. Establishes a canonical `entity_id` for `(country_iso2, canonical_name)` pairs across runs, taking priority over deterministic / embedding / LLM resolution levels. See [technical/knowledge-graph.md](../technical/knowledge-graph.md).

---

## 7. Tribunal and Memo

### `POST /api/v1/agentic`

Starts the LangGraph tribunal workflow on the selected run. When `runRef` is provided, tribunal output is written to `<run>/logs/tribunal.log`. Runs the Bounded-Agentic tribunal-start policy check and returns `policyDecisions` on success.

### `GET /api/v1/final-memo?runRef=<ref>`

Returns the signed investment memo for the run (markdown + verdict metadata).

### `POST /api/v1/field-feedback`

RLAIF label intake. Persists operator-verified outcomes into the `field_feedback` table for GATv2 fine-tuning.

---

## 8. Provider Health and LLM Status

### `GET /api/v1/providers/health`

Returns current provider readiness used by the site preview and the `/site` confidence strip.

### `GET /api/v1/llm-status`

Provider readiness payload: `activeProvider`, `claudeConfigured`, `openaiConfigured`, `openaiFallbackEnabled`, last provider event. Claude failures remain hard errors unless `REOS_LLM_FALLBACK_ENABLED=1`.

### `POST /api/v1/llm-status`

Persists a provider status event into `data/.llm_provider_status.json`.

---

## 8b. Backbone Observability Endpoints

Three read-only endpoints that surface the agent backbone to the cockpit. No keys required; no mutation; no LLM calls. All return immediately from in-process state or config.

Source files: `src/api/providers_service.py` (routing + health), `src/api/system_service.py` (flags), `src/runtime/backbone_flags.py` (flag registry).

### `GET /api/v1/providers/routing`

The tiered model route as a cockpit observability table. No authentication required.

**Response shape:**

```json
{
  "roles": [
    {
      "role": "tribunal_debate",
      "tier": "high",
      "candidates": [
        {
          "provider": "anthropic",
          "id": "claude-opus-4-8",
          "inPerMtok": 15.0,
          "outPerMtok": 75.0,
          "rpm": 500,
          "keyPresent": true
        }
      ]
    }
  ],
  "providerLayer": { "enabled": true, "version": 2 },
  "cascadeEnabled": false,
  "defaultTier": "medium"
}
```

- `roles` -- one entry per configured role; candidates are ordered (primary first). Prices and ids come directly from `config/model_router.yaml`; the service never hardcodes them.
- `keyPresent` -- resolved from the process environment at call time (checks the provider's key env var).
- `cascadeEnabled` -- reflects `REOS_MODEL_ROUTER_CASCADE` effective state.

### `GET /api/v1/providers/health-live`

Per-provider rolling-window health snapshot from `src/runtime/provider_health_emitter`. No authentication required.

**Response shape:**

```json
{
  "providers": {
    "anthropic": { "successes": 142, "failures": 3, "total": 145, "failureRate": 0.021, "windowSize": 200 },
    "deepseek":  { "successes": 0,   "failures": 0, "total": 0,   "failureRate": 0.0,  "windowSize": 200 },
    "google":    { "successes": 89,  "failures": 1, "total": 90,  "failureRate": 0.011, "windowSize": 200 }
  }
}
```

- `failureRate` -- rolling window over the last `windowSize` calls. The cockpit `ProviderHealthPanel` maps `<0.1` → `provider-ready`, `<0.5` → `warming`, `≥0.5` → `down`.
- Returns zeros for providers that have never been called in the current process.

### `GET /api/v1/system/flags`

The agent-backbone feature-flag matrix: ordered groups + flag descriptors with their current effective values. No authentication required.

**Response shape:**

```json
{
  "groups": ["governance", "safe-mutation", "provider-layer", "native-tools", "observability"],
  "flags": [
    {
      "key": "REOS_CATALOG_GOVERNS_ASSISTANT",
      "label": "Catalog governs — Assistant",
      "description": "...",
      "group": "governance",
      "default": true,
      "value": true,
      "needsKeys": false,
      "scope": "env",
      "toggleable": false
    }
  ]
}
```

- `value` -- the currently effective state (env override, else the canonical default from `src/runtime/backbone_flags.py`).
- `needsKeys` -- `true` for flags that route a live LLM call path; the cockpit cross-references `/providers/health` to show a "needs keys" cue.
- `toggleable: false` for all `env`-scoped flags: the matrix is a visibility surface; flags are set out-of-band via `.env` or deployment config.

### `GET /api/v1/assistant/agents` — `governance`, `availableTools`, `stages` additions

`agents_overview()` in `src/api/agent_registry_service.py` was extended with three new top-level fields consumed by the Agent Console:

| Field | Type | Description |
|---|---|---|
| `governance` | `{assistant: bool, tribunal: bool, discovery: bool}` | Current effective state of the three `REOS_CATALOG_GOVERNS_*` flags. Powers the `GovernanceBanner` (warns when edits are inert). |
| `availableTools` | `string[]` | Sorted allow-list of valid tool names for `ToolsMultiSelect`. |
| `stages` | `string[]` | Sorted set of valid discovery stage identifiers for `StageSelect`. |

---

## 9. Chat (Streaming)

### `POST /api/v1/chat`

Server-side streaming chat grounded in the selected run's dashboard (scenario, CAPEX, OPEX, revenue, ROI, verdict). It streams only when a Claude key is configured and fails closed unless `REOS_LLM_FALLBACK_ENABLED=1` enables the OpenAI fallback. With `REOS_ASSISTANT_SSE_PROVIDER_LAYER` on (the default) the stream goes through the unified provider layer.

No cockpit BFF route proxies this endpoint; the cockpit chat surface is the Assistant (`POST /api/assistant-chat` -> `POST /api/v1/assistant/chat`, section 10d).

---

## 10. Dashboard and Catalog

### `GET /api/v1/dashboard?runRef=<ref>`

Raw backend dashboard bundle for the latest or selected run. Returns `200 OK` with `{run_ref: null, status: "empty", message: "..."}` when no run exists.

Sections: `scenario`, `site`, `discovery`, `provenance`, `optimizer`, `tribunal`, `runTrace`.

### `GET /api/v1/dashboard/typed?runRef=<ref>`

Typed variant; the cockpit reads it through the `GET /api/dashboard` BFF route (section 12).

### `GET /api/v1/scenarios` and `GET /api/v1/presets`

```json
{
  "defaultScenarioId": "kl_single_site_poc",
  "scenarios": [
    {"scenarioId": "kl_single_site_poc", "label": "City A Single-Site PoC", "mode": "anchored_single_site"}
  ]
}
```

### `GET /api/v1/logs?type=pipeline|landintel|tribunal&lines=200&runRef=<ref>`

Tails top-level or run-specific logs depending on `runRef`.

---

## 10b. Autonomous Land Scouting Swarm

See [Autonomous Land Scouting Swarm](../technical/autonomous-land-swarm.md). Both endpoints are read-only and safe when the swarm has never run.

### `GET /api/v1/swarm/insights?limit=50`

Swarm posture + recent cycle reports (`{enabled, mode, assetClasses, countryIso2, dailyBudgetUnits, intervalSeconds, cycleCount, latest, cycles[]}`). Each cycle carries per-desk reports + `unsupportedTypes` / `createdExperts` (A2/A3) + `lessonsIngested` / `activeGatv2Version` (P5). Powers the cockpit `/swarm` Insights panel (P4).

### `GET /api/v1/swarm/telemetry?limit=50`

Mission Control (M5) aggregate for the cockpit: `{posture, spend, modelMix[], byRole, byRegion, throughput, agentTree, cycleCount}`. `spend` carries the cost-unit + USD ledgers (ceiling/spent/remaining), LLM $ from telemetry, per-provider $ envelopes, and `killSwitchTripped`; `modelMix` is per-provider call/cost share (DeepSeek vs Claude); `throughput` is cycles/regions/continents/desks + KG size; `agentTree` shapes the latest cycle as regions -> desks -> sub-agents. Read-only; zeros when the swarm has never run.

### `GET /api/v1/swarm/candidates?assetClass=<cat>&country=<ISO2>&limit=5000`

GeoJSON `FeatureCollection` of every geocoded KG entity (one `Point` per candidate; properties carry asset class, country, known area, run provenance) + a `summary` with counts by asset class + country. Optional server-side filters. Powers the Flow-1 world map (B).

### `POST /api/v1/swarm/run` (operator)

Start a country-scoped, model-chosen autonomous run. Body: `{countries: string[] (>=1 ISO-2), provider: "claude"|"deepseek", mode?: "shadow"|"live", workers?: int, hours?: float}`. Composes `se_asia_full` + `REOS_SWARM_COUNTRY_ALLOWLIST` (+ forced `REOS_SWARM_LAND_FILTER=google`) + `REOS_LANDINTEL_LLM_PROVIDER`, spawns the daemon + worker detached, and returns `{started, daemonPid, workerPids[], countries, provider, mode, maxHours, startedAt}`. **409** when a run is already active; **400** on invalid input. ([`swarm_service.start_swarm_run`](../../src/api/swarm_service.py))

### `POST /api/v1/swarm/stop` (operator)

SIGTERM the active daemon + worker by PID and clear the PID files. Budget + KG persist. Returns `{stopped, signalledPids[], stoppedAt}`.

### `GET /api/v1/swarm/run-status`

`{running, daemonPid, workerPids[], posture}` -- daemon/worker liveness + latest cycle posture. Read-only; safe when nothing has ever run.

### `GET /api/v1/swarm/sessions?limit=50`

Monitor tab -- History -- past and active run sessions, newest first. Response: `{sessions[], count}`.

Each session object: `{sessionId, status: "running"|"stopped"|"ended", startedAt, stoppedAt, durationSeconds, countries[], provider, mode, maxHours, daemonPid, regionsReset, cycles, desksRun, regionsCovered, geoEnriched, usdSpent, candidatesDiscovered}`.

- `status=running` only when the daemon is actually alive (passed by the route from the PID check) and the session has no stop event.
- `usdSpent` is the cumulative-USD delta between the start and stop snapshots (exact for single-run, cross-midnight safe).
- `candidatesDiscovered` is the KG entity-count delta (null when the KG was unavailable at snapshot time).

Source: `src/runtime/swarm/sessions.py::swarm_sessions`. Authentication: none (read-only).

---

## 10c. Knowledge Graph Read API (Graph tab)

See [Cross-Run Knowledge Graph](../technical/knowledge-graph.md) for the full KG design. Both endpoints are read-only and safe on an empty KG. Authentication: `RBAC_ANALYST` (pass-through when auth is disabled).

Source: `src/api/kg_service.py`.

### `GET /api/v1/kg/graph`

The cross-run KG as `{nodes, links}` for the cockpit Graph tab (`react-force-graph-2d`). All filters are optional and applied server-side before the node-cap ranking.

**Query parameters:**

| Parameter | Type | Default | Description |
|---|---|---|---|
| `country` | string | -- | ISO-2 filter (case-insensitive) |
| `assetClass` | string | -- | Asset class filter (case-insensitive) |
| `predicates` | string | -- | Comma-separated canonical predicate names to include |
| `min_confidence` | float | 0.0 | Edge confidence floor (0.0-1.0) |
| `since_run` | string | -- | Keep only entities first seen at/after this run ref (lexicographic) |
| `limit` | int | 1500 | Node cap (1-20000); nodes ranked by degree before truncation |

**Response shape:**

```json
{
  "nodes": [
    {
      "id": "<uuid5>",
      "label": "City A Sentral Parcel B-12",
      "assetClass": "commercial",
      "country": "MY",
      "entityType": "parcel",
      "degree": 4,
      "lat": 3.139,
      "lon": 101.687,
      "relevance": 0.91,
      "confidence": 0.87,
      "zoningLabel": "Commercial mixed-use",
      "areaSqm": 12500,
      "firstSeenRun": "20260612T080000Z",
      "lastSeenRun": "20260614T120000Z"
    }
  ],
  "links": [
    {
      "source": "<uuid5>",
      "target": "<uuid5>",
      "predicate": "SHARES_INFRASTRUCTURE_CORRIDOR_WITH",
      "confidence": 0.74,
      "evidenceRunRefs": ["20260612T080000Z"]
    }
  ],
  "total": {"nodes": 3200, "edges": 8100, "matchedNodes": 412},
  "truncated": false
}
```

The `{nodes, links}` shape mirrors `scripts/kg_visualize.py`. The `all_edges()` method added to `KGStoreInterface` (and all three backends) is used by this service to collect edges without entity-by-entity iteration.

### `GET /api/v1/kg/stats`

Headline KG statistics for the Graph tab control rail.

**Response shape:**

```json
{
  "entityCount": 3200,
  "edgeCount": 8100,
  "byAssetClass": {"industrial": 1200, "commercial": 900, "agricultural": 800, "land_bank": 300},
  "byCountry": {"MY": 2100, "ID": 600, "TH": 500},
  "byPredicate": {"SHARES_INFRASTRUCTURE_CORRIDOR_WITH": 4200, "ADJACENT_TO": 2100},
  "byEntityType": {"parcel": 2800, "company": 400},
  "growth": [
    {"runRef": "20260612T080000Z", "cumulativeNodes": 1200},
    {"runRef": "20260614T120000Z", "cumulativeNodes": 3200}
  ]
}
```

`growth` is derived from `first_seen_run_ref` across all entities, sorted ascending. It drives the cockpit's KG-growth sparkline.

---

## 10d. Platform Assistant API

Source: `src/agentic_layer/assistant/` (agent, orchestrator, specialists, tools, conversation_store), `src/api/assistant_service.py`, `src/api/conversation_service.py`. Authentication: `RBAC_ANALYST` (read/write) / `RBAC_OPERATOR` (delete).

The run-scoped `/api/v1/chat` endpoint (Decision Room chat) is **unchanged**.

### `POST /api/v1/assistant/chat` (SSE)

Multi-agent, KG + RAG-grounded platform assistant. A **supervisor** (Claude Opus 4.8, structured-output) routes each turn to ONE specialist sub-agent (KG Analyst / Research / Financial / Report); specialists run a focused ReAct tool loop (max 3 steps); a premium synthesis writes the grounded answer from all specialist observations. Streams typed SSE frames for the cockpit Assistant tab. The turn is persisted to the conversation store under `conversationId` (created if absent; echoed back via a `conversation` frame).

**Request body:**

```json
{
  "messages": [{"role": "user", "content": "Which countries have the most untapped industrial land?"}],
  "provider": "auto",
  "conversationId": "a3f1..."
}
```

- `messages` -- the full conversation turn list (role `user` or `assistant`). Min length 1.
- `provider` -- `"claude"` | `"deepseek"` | `"auto"` (default `"claude"`). `"auto"` tiers DeepSeek (cheap reasoning specialists) + Claude Opus (supervisor + synthesis + premium specialist). `"deepseek"` degrades gracefully to Claude when `DEEPSEEK_API_KEY` is absent.
- `conversationId` -- optional hex id of an existing conversation. When absent, a new conversation is created and its id returned via the first `conversation` frame.

**Response:** `StreamingResponse` with `Content-Type: text/event-stream`. Each frame is `data: {json}\n\n`.

**SSE event types:**

| Type | Payload fields | Description |
|---|---|---|
| `conversation` | `id`, `title` | Emitted first -- server-assigned conversation id + auto-derived title. The cockpit adopts this id and persists it to the URL (`?c=<id>`) for resume-on-reload. |
| `thought` | `text` | Supervisor or specialist one-sentence reasoning |
| `agent_start` | `agent`, `label`, `model` | A specialist began; groups all subsequent tool steps under this agent in the timeline UI. `model` is the human-readable model badge (e.g. `"DeepSeek (deepseek-reasoner)"`). |
| `agent_end` | `agent` | The specialist finished. |
| `tool_call` | `tool`, `input: {}` | Tool about to be executed |
| `tool_result` | `tool`, `summary` | First line of the tool observation |
| `artifact` | `artifact: {type, ...}` | Renderable output -- see artifact types below |
| `token` | `text` | Prose answer chunk (streamed from the synthesis step) |
| `citations` | `citations: [{type, id, label}]` | De-duplicated entity + passage citations |
| `done` | -- | Turn complete |
| `error` | `message` | Non-fatal (followed by `done`) |

**Artifact types:**

| `type` | Extra fields | Frontend renderer |
|---|---|---|
| `chart` | `chartKind: "bar"\|"line"`, `title`, `series: [{label, value}]` | CSS bars / SVG line (real KG counts, not LLM numbers) |
| `graph` | `title`, `nodes[]`, `links[]`, `truncated` | `KgForceGraph` mini-view (280 px) |
| `report` | `title`, `sections: [{heading, body}]` | `react-markdown` + copy button |
| `map` | `title`, `points: [{lat, lon, label, assetClass, country}]` | `MapArtifactCard` -- MapLibre mini-map; PNG/PDF export via GL canvas |
| `table` | `title`, `columns: [{key, label, align}]`, `rows[]` | `TableArtifactCard` -- sortable `DataTable`; CSV export |
| `code` | `title`, `language`, `source` | `CodeArtifactCard` -- syntax-highlighted (`react-syntax-highlighter` PrismLight, lazy); copy button |
| `image` | `title`, `src`, `caption` | `ImageArtifactCard` -- forward-ready; renders nothing when `src` is absent |

**Specialist sub-agents and their restricted toolsets:**

| Specialist | `agent` key | Tier | Tools |
| --- | --- | --- | --- |
| KG Analyst | `kg_analyst` | `reason` (DeepSeek / Sonnet fallback) | `kg_search`, `kg_stats`, `kg_subgraph`, `chart_kg_distribution`, `chart_kg_growth`, `entities_map`, `kg_query_artifact` |
| Research and RAG | `research` | `reason` | `web_search`, `rag_retrieve` |
| Financial and Simulation | `financial` | `reason` | `compare_entities`, `kg_stats`, `kg_search`, `swarm_status`, `chart_kg_distribution`, `web_search` |
| Report and Viz writer | `report` | `premium` (Claude Opus 4.8) | `compose_report`, `compare_entities`, `chart_kg_distribution`, `chart_kg_growth`, `entities_map`, `kg_search` |

**All available tools (across specialists):**

| Tool | Args | Artifact emitted |
|---|---|---|
| `kg_search` | `query, country?, assetClass?, limit?` | -- (observation text) |
| `kg_stats` | -- | -- |
| `kg_subgraph` | `country?, assetClass?, predicates?, min_confidence?, limit?` | `graph` |
| `chart_kg_distribution` | `dimension: "country"\|"assetClass"\|"predicate"\|"entityType"` | `chart` (bar) |
| `chart_kg_growth` | -- | `chart` (line) |
| `entities_map` | `country?, assetClass?, limit?` | `map` |
| `compare_entities` | `country?, assetClass?, limit?` | `table` |
| `kg_query_artifact` | `country?, assetClass?, predicates?` | `code` (Cypher) |
| `rag_retrieve` | `query, k?` | -- (passage citations) |
| `swarm_status` | -- | -- |
| `compose_report` | `title, sections[]` | `report` |
| `web_search` | `query, k?` | -- (web citations via DuckDuckGo) |

**Orchestration:** Supervisor (Claude Opus 4.8, temperature 0.0) routes up to `MAX_ROUNDS = 4` specialist runs. Degrades to the single-agent `PlatformAssistant` if the supervisor is unavailable. `REOS_ASSISTANT_ORCHESTRATOR=0` forces single-agent mode globally.

---

### Conversation CRUD / Search Routes

Source: `src/api/conversation_service.py`, `src/agentic_layer/assistant/conversation_store.py`.

Conversations are durable, resumable threads persisted as JSON on disk (default: `data/runtime/conversations/`) or in Redis when `REOS_CONVERSATION_STORE=redis` + `REOS_REDIS_URL` is set. A conversation record is `{id, title, createdAt, updatedAt, pinned, provider, messages: [turn]}` where each turn carries `{role, content, toolSteps, artifacts, citations, agentTrace}`.

**Summary list item** (returned by list/search): `{id, title, createdAt, updatedAt, pinned, provider, messageCount, preview}`. Ordered pinned-first, then most-recently-updated.

#### `GET /api/v1/assistant/conversations`

List conversation summaries. Authentication: `RBAC_ANALYST`.

Query params: `limit` (int, 1-500, default 100).

Response: `{"conversations": [<summary>...]}`.

#### `GET /api/v1/assistant/conversations/search`

Full-text substring search over titles + message bodies. Authentication: `RBAC_ANALYST`. Declared before `{id}` so `search` is not captured as an id.

Query params: `q` (required), `limit` (1-200, default 50).

Response: `{"conversations": [<summary>...], "query": "<q>"}`.

#### `GET /api/v1/assistant/conversations/{id}`

Full conversation (all turns with messages, artifacts, citations, agentTrace) for resume. Authentication: `RBAC_ANALYST`. Returns 404 when the id is unknown.

#### `PATCH /api/v1/assistant/conversations/{id}`

Rename and/or pin a conversation. Authentication: `RBAC_ANALYST`.

Request body: `{"title"?: "<string>", "pinned"?: true|false}`. Returns the updated full conversation record (404 when unknown).

#### `DELETE /api/v1/assistant/conversations/{id}`

Delete a conversation permanently. Authentication: `RBAC_OPERATOR`.

Response: `{"deleted": true|false}`.

---

## 11. MCP

### `GET /api/v1/mcp/health`

MCP server health (Model Context Protocol). The MCP surface itself is mounted via FastMCP at `src/agentic_layer/mcp/server.py` and exposes deterministic REOS land-intelligence tools. See [api/mcp-tools.md](mcp-tools.md).

---

## 12. Next.js BFF Routes

Browser-facing helpers live in `frontend/src/lib/api/*` and centralise error normalisation. Every route handler under `frontend/src/app/api/` is a proxy onto one FastAPI endpoint (through `frontend/src/lib/server/fastapi.ts`):

| BFF route | FastAPI endpoint |
|---|---|
| `GET /api/dashboard?runRef=<ref>` | `GET /api/v1/dashboard/typed` |
| `GET /api/kg-graph` | `GET /api/v1/kg/graph` (section 10c) |
| `GET /api/kg-stats` | `GET /api/v1/kg/stats` (section 10c) |
| `GET /api/providers-routing` | `GET /api/v1/providers/routing` (section 8b) |
| `GET /api/providers-health-live` | `GET /api/v1/providers/health-live` (section 8b) |
| `GET /api/providers-status` | `GET /api/v1/providers/status` |
| `GET /api/system-flags` | `GET /api/v1/system/flags` (section 8b) |
| `GET`, `POST /api/settings-keys` | `GET`, `POST /api/v1/settings/keys` |
| `GET /api/swarm-insights` | `GET /api/v1/swarm/insights` (section 10b) |
| `GET /api/swarm-telemetry` | `GET /api/v1/swarm/telemetry` (section 10b) |
| `GET /api/swarm-candidates` | `GET /api/v1/swarm/candidates` (section 10b) |
| `POST /api/swarm-run` | `POST /api/v1/swarm/run` (section 10b) |
| `POST /api/swarm-stop` | `POST /api/v1/swarm/stop` (section 10b) |
| `GET /api/swarm-run-status` | `GET /api/v1/swarm/run-status` (section 10b) |
| `GET /api/swarm-sessions` | `GET /api/v1/swarm/sessions` (section 10b) |
| `GET /api/swarm-voids` | `GET /api/v1/swarm/voids` |
| `GET /api/swarm-land-runs`, `/api/swarm-land-runs/latest` | `GET /api/v1/swarm/land-runs`, `/api/v1/swarm/land-runs/latest` |
| `GET /api/swarm-land-runs/[run_ref]` (+ `/candidates`, `/portfolio`) | `GET /api/v1/swarm/land-runs/{run_ref}` (+ `/candidates`, `/portfolio`) |
| `GET /api/swarm-wiki`, `GET /api/swarm-wiki-entry/[section]/[name]` | `GET /api/v1/swarm/wiki`, `GET /api/v1/swarm/wiki/{section}/{name}` |
| `POST /api/swarm-wiki-consolidate` | `POST /api/v1/swarm/wiki/consolidate` |
| `POST /api/assistant-chat` | `POST /api/v1/assistant/chat` (SSE; section 10d) |
| `GET /api/assistant-conversations` | `GET /api/v1/assistant/conversations`, or `/api/v1/assistant/conversations/search` when `?q=` is set |
| `GET /api/assistant-conversations/search` | `GET /api/v1/assistant/conversations/search` |
| `GET`, `PATCH`, `DELETE /api/assistant-conversations/[id]` | the same methods on `/api/v1/assistant/conversations/{id}` |
| `GET /api/assistant-agents` | `GET /api/v1/assistant/agents`, or `/api/v1/assistant/agents/models` when `?models=` is set |
| `PATCH`, `DELETE /api/assistant-agents/[name]` | the same methods on `/api/v1/assistant/agents/{agent_name}` |
| `GET`, `POST /api/assistant-memory`; `DELETE /api/assistant-memory/[id]` | `GET`, `POST /api/v1/assistant/memory`; `DELETE /api/v1/assistant/memory/{memory_id}` |
| `GET /api/assistant-status` | `GET /api/v1/assistant/status` |
| `GET /api/assistant-actions` | `GET /api/v1/assistant/actions` |
| `POST /api/assistant-actions/propose`, `/api/assistant-actions/execute` | `POST /api/v1/assistant/actions/propose`, `/api/v1/assistant/actions/execute` |
| `POST /api/assistant-actions/dry-run`, `/apply`, `/undo` | `POST /api/v1/assistant/changeset/dry-run`, `/apply`, `/undo` |
| `POST /api/assistant-artifact` | `POST /api/v1/assistant/artifact` |

`POST /api/assistant-chat` forwards the upstream SSE body unchanged (the BFF never parses the stream), so a new server-side event type reaches the client without a route change.

---

## 13. Agentic Subprocess Interfaces

Stable local invocation surfaces (unchanged):

- `python -m src.pipeline_orchestrator`
- `python -m src.agentic_layer.graph.workflow`
- `scripts/run-pipeline.ps1`, `scripts/run-agentic-workflow.ps1`
- `scripts/replay-landintel.py [--capture-baseline]`
- `scripts/finetune_gatv2.py --min-label-count 50` (cron entrypoint)
- `scripts/train_gatv2.py {synthetic|field_feedback|list|prune}`
- `scripts/kg_visualize.py`

---

## 14. Caveats and Known Gaps

- **Auth is opt-in.** RBAC scaffolding present; default deployment is still unauthenticated. See [operations/security.md](../operations/security.md).
- **FastAPI requires filesystem access.** All artefacts live under `data/scenarios/<slug>/runs/<ref>/`; this is shared between API + worker today.
- **The generic `/api/v1/dashboard` bundle still exists** for legacy frontend surfaces; new clients should prefer `/api/v1/site/runs/{ref}/dashboard`.
- **What-if is deterministic and partial.** It does not rebuild the spatial graph, LandIntel, ALNS, or the tribunal.
- **Cancellation is cooperative.** In-flight subprocesses are not forcibly killed.
- **SSE max duration.** The pipeline stream auto-closes after 30 min (`_PIPELINE_STREAM_MAX_DURATION_SECONDS`).

---

## 15. Endpoint Inventory

Routes declared on `src/api/app.py`; list every one with `grep -E "^@app\.(get|post|put|patch|delete)\(" src/api/app.py`. The table does not yet cover the assistant agents, memory, status, actions, artifact and change-set routes, `GET /api/v1/providers/status`, `GET`/`POST /api/v1/settings/keys`, or the swarm land-runs, traces, voids, web-search-status and wiki routes.

| Method | Path | RBAC | Purpose |
|---|---|---|---|
| POST | `/api/v1/workflows` | OPERATOR | **Canonical** -- run Phase 0 + Gate + Phase 1 + Phase 2 |
| POST | `/api/v1/pipeline` | OPERATOR | Legacy spatial-pipeline launch |
| POST | `/api/v1/site/runs` | OPERATOR | Site-scoped launch (Global Oracle, anchored) |
| POST | `/api/v1/site/preview` | ANALYST | Pre-run site preview + coverage |
| GET | `/api/v1/pipeline/status` | -- | Pipeline status snapshot |
| GET | `/api/v1/pipeline/stream` | -- | SSE pipeline status |
| GET | `/api/v1/jobs/{job_id}` | -- | Academy job snapshot |
| GET | `/api/v1/jobs/{job_id}/events` | -- | Job event log |
| GET | `/api/v1/jobs/{job_id}/stream` | -- | SSE job events |
| POST | `/api/v1/jobs` | OPERATOR | Queue Academy job |
| POST | `/api/v1/jobs/{job_id}/cancel` | OPERATOR | Cancel Academy job |
| GET | `/api/v1/swarm/insights` | -- | Swarm posture + recent cycles (P4) |
| GET | `/api/v1/swarm/telemetry` | -- | Mission Control: spend / model-mix / throughput / agent-tree (M5) |
| GET | `/api/v1/swarm/candidates` | -- | GeoJSON of KG candidates for the Flow-1 map (B) |
| POST | `/api/v1/swarm/run` | OPERATOR | Start a country-scoped, model-chosen run (409 if active) |
| POST | `/api/v1/swarm/stop` | OPERATOR | Stop the active run (SIGTERM daemon + worker) |
| GET | `/api/v1/swarm/run-status` | -- | Daemon/worker liveness + latest posture |
| GET | `/api/v1/swarm/sessions` | -- | Run-session ledger: past + active sessions with derived outcomes |
| GET | `/api/v1/kg/graph` | ANALYST | Cross-run KG as `{nodes,links}` for the cockpit Graph tab |
| GET | `/api/v1/kg/stats` | ANALYST | KG headline counts by asset class/country/predicate/type + growth |
| POST | `/api/v1/assistant/chat` | ANALYST | Multi-agent KG+RAG platform assistant (SSE); supervisor -> specialists -> synthesis; persists turn to conversation store |
| GET | `/api/v1/assistant/conversations` | ANALYST | List conversation summaries (pinned-first, most-recent) |
| GET | `/api/v1/assistant/conversations/search` | ANALYST | Full-text search over titles + message bodies |
| GET | `/api/v1/assistant/conversations/{id}` | ANALYST | Full conversation (all turns) for resume |
| PATCH | `/api/v1/assistant/conversations/{id}` | ANALYST | Rename and/or pin a conversation |
| DELETE | `/api/v1/assistant/conversations/{id}` | OPERATOR | Delete a conversation permanently |
| GET | `/api/v1/runs` | -- | List runs |
| GET | `/api/v1/runs/{run_ref}` | -- | Run summary |
| GET | `/api/v1/runs/{run_ref}/trace` | -- | Stage timeline |
| GET | `/api/v1/runs/{run_ref}/logs` | -- | Tailed logs |
| GET | `/api/v1/runs/{run_ref}/mailbox` | -- | Mailbox messages |
| GET | `/api/v1/runs/{run_ref}/semantic-audit` | -- | Graphectory audit |
| GET | `/api/v1/runs/stage-history` | -- | Paginated stage execution history |
| POST | `/api/v1/runs/{run_ref}/cancel` | OPERATOR | Cooperative cancel |
| PUT | `/api/v1/runs/{run_ref}/candidates/finalize` | OPERATOR | Release `api_callback` Approval Gate |
| DELETE | `/api/v1/runs` | OPERATOR | Delete run dir (`?runRef=`) |
| GET | `/api/v1/site/runs/{run_ref}` | -- | Site-scoped run summary |
| GET | `/api/v1/site/runs/{run_ref}/dashboard` | -- | Full `SiteDashboardResponse` |
| GET | `/api/v1/site/runs/{run_ref}/trace` | -- | Site-scoped trace |
| GET | `/api/v1/site/runs/{run_ref}/logs` | -- | Site-scoped logs |
| GET | `/api/v1/site/runs/{run_ref}/artifacts` | -- | Artifact catalog |
| POST | `/api/v1/site/runs/{run_ref}/what-if` | ANALYST | Deterministic delta rerun OR Academy full rerun (`fullRerun: true`) |
| GET | `/api/v1/site/runs/{run_ref}/land-intel/stream` | -- | SSE LandIntel live candidate feed |
| POST | `/api/v1/portfolio/optimize` | -- | Mean-variance / binary-greedy |
| POST | `/api/v1/portfolio/efficient-frontier` | -- | Frontier sweep |
| POST | `/api/v1/agentic` | OPERATOR | LangGraph tribunal (manual launch) |
| GET | `/api/v1/final-memo` | -- | Signed memo |
| GET | `/api/v1/land-intel` | -- | Staged registry for a run |
| POST | `/api/v1/land-intel` | OPERATOR | `maps_sweep` / `update_reviews` |
| POST | `/api/v1/land-intel/entity-override` | OPERATOR | Operator-tier KG entity override |
| GET | `/api/v1/land-intel/entity-overrides` | -- | List overrides |
| DELETE | `/api/v1/land-intel/entity-override` | OPERATOR | Remove override |
| POST | `/api/v1/field-feedback` | ANALYST | RLAIF label intake |
| GET | `/api/v1/providers/health` | -- | Provider readiness (maps, RAG) |
| GET | `/api/v1/providers/routing` | -- | Model routing matrix: role → tier → candidates + $/Mtok + keyPresent (section 8b) |
| GET | `/api/v1/providers/health-live` | -- | Rolling-window per-provider health snapshot (section 8b) |
| GET | `/api/v1/system/flags` | -- | Agent-backbone feature-flag matrix: grouped descriptors + effective state (section 8b) |
| GET | `/api/v1/llm-status` | -- | LLM provider + fallback status |
| POST | `/api/v1/llm-status` | ANALYST | Persist provider status event |
| GET | `/api/v1/scenarios` | -- | Scenario catalog |
| GET | `/api/v1/presets` | -- | Alias of `/scenarios` |
| GET | `/api/v1/dashboard` | -- | Raw run dashboard bundle |
| GET | `/api/v1/dashboard/typed` | -- | Typed variant |
| GET | `/api/v1/logs` | -- | Top-level log tail |
| GET | `/api/v1/mcp/health` | -- | MCP server health |
| POST | `/api/v1/chat` | ANALYST | Streamed chat |

---

**Related Reading**

- [SpatialIntelligenceWorkflow](../technical/spatial-intelligence-workflow.md) -- workflow surface internals
- [Knowledge Graph](../technical/knowledge-graph.md) -- Entity resolution + override priority
- [MCP Tools Reference](mcp-tools.md) -- MCP tools and auth
- [Environment Variables](../operations/environment-variables.md) -- Every feature flag
