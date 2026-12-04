# SpatialIntelligenceWorkflow -- Unified Three-Phase Orchestrator

**Last Updated:** 2026-07-06

## Purpose

`SpatialIntelligenceWorkflow` is the **single unified entry point** that composes:

1. **Phase 0** -- LandIntel Discovery (`DiscoveryOrchestrator`).
2. **Approval Gate** -- operator-driven candidate curation (`ApprovalGate`).
3. **Phase 1** -- the existing spatial-intelligence pipeline (`SpatialIntelligencePipeline`).
4. **Cognitive Circuit Breaker** -- between Sub-Phase 1.3 and Sub-Phase 1.4.
5. **Phase 2** -- Tribunal Deliberation (`TribunalOrchestrator`, opt-in).

Both the CLI (`python -m src.pipeline_orchestrator`) and the API (`POST /api/v1/workflows`, and the legacy `POST /api/v1/pipeline`) construct a `WorkflowSpec` and call `SpatialIntelligenceWorkflow.execute(spec)`. The legacy `SpatialIntelligencePipeline.main()` remains importable for callers that haven't migrated, but the canonical orchestration boundary now lives in `src/workflow.py`.

## Why this exists

Before the unified workflow, the three phases were stitched together case-by-case in:

- the CLI `main()`,
- the FastAPI launch routes,
- the LangGraph `PipelineRunner` tool,
- the agentic workflow.

That meant the **invariants** (LandIntel runs **at most once**, the approval gate **always** runs, the circuit breaker **always** gates ALNS, Phase 2 is **strictly opt-in**) had to be re-enforced everywhere. The unified workflow makes those invariants structural: any caller that uses `WorkflowSpec` + `execute()` gets them for free.

## Invariants

1. **LandIntel is invoked at most once per workflow execution.** The Approval Gate consumes that single registry. `PoiRegistryBuilder` consumes the curated subset via `REOS_MAPS_CANDIDATE_REGISTRY`.
2. **The same workflow can be re-entered to resume from a previous run** (`use_existing_registry=<path>`) without paying the discovery cost again -- for example when Overpass takes Phase 1 down mid-flight.
3. **Phase 2 (Tribunal) is opt-in.** Callers must explicitly pass a `TribunalSpec`. The default CLI flag is `--enable-tribunal` (off by default).
4. **`--dry-run` short-circuits after Phase 0 + Approval Gate** so cost-estimation flows work without launching ALNS or the tribunal.
5. **Unknown countries BLOCK the pipeline** (locked-in PO decision). If no approved country pack exists for the anchor's country, the workflow raises `CountryPackUnapprovedError` before Phase 0 begins. The Country Bootstrap Agent drafts a candidate; the operator approves via `scripts/approve_country_pack.py`; only then does the pipeline accept that anchor.

## Lifecycle (`execute()`)

```
1.  Build / reuse RunContext            (sets up data/scenarios/<slug>/runs/<ref>/)
2.  Phase 0 -- Discovery                (skippable via use_existing_registry)
3.  Approval Gate                       (always runs; promotes approved subset)
4.  IF dry_run: return                  (lifecycle short-circuit)
5.  Phase 1 -- Pipeline                 (1.1A -> 1.1B -> 1.2 -> 1.3 -> CB gate -> 1.4 -> 1.5 -> 1.6)
6.  Phase 2 -- Tribunal                 (only if TribunalSpec is set and Phase 1 completed)
```

Every step emits structured telemetry to `<run_dir>/logs/workflow.jsonl` via `WorkflowTelemetry`.

## `WorkflowSpec` (the typed input)

`WorkflowSpec` is a frozen `@dataclass` ([src/workflow.py L60](../../src/workflow.py)). The fields are deliberately verbose so every operator decision is auditable. Convenience builders:

- `build_workflow_spec_from_cli(args, discovery_plan=...)` -- constructs from `argparse.Namespace`.
- `WorkflowSpec.from_api_payload(...)` -- constructs from a Pydantic request DTO (when the API rewires onto the new contract; today the legacy route still builds a spec inline).

### Field summary

| Field | Type | Purpose |
|---|---|---|
| `city_slug` | str | Scenario slug for run-storage layout |
| `anchor_site` | `AnchorSite(lat, lon, label?)` | Anchor coordinates |
| `scenario_id` | str? | Optional scenario registry key |
| `discovery` | `DiscoverySpec?` | Phase 0 input (None to skip; required if `use_existing_registry` is None) |
| `use_existing_registry` | Path? | Skip Phase 0 and reuse a previously-emitted registry (resume mode) |
| `approval` | `ApprovalSpec` | Approval gate spec -- always required (default: auto-approve-all) |
| `pipeline_mode` | str | `anchored_single_site` (default) or `macro_discovery` |
| `pipeline_radius_km` | float | Search radius (default 50 km) |
| `provider_overrides` | dict? | Per-scenario provider knobs |
| `skip_monte_carlo` | bool | Temporarily disable Sub-Phase 1.6 |
| `tribunal` | `TribunalSpec?` | Phase 2 spec (opt-in) |
| `dry_run` | bool | Exit after Approval Gate |
| `storage_mode` | str | `versioned` (default) or `overwrite` |
| `run_id` | str? | Explicit run identifier for versioned mode |
| `metric_crs_override` | str? | e.g. `EPSG:32648` |
| `cache_policy` | str? | `reuse` / `refresh` / `off` |
| `topology_mode` | str? | `landmark_witness` / `dense_legacy` |
| `distance_backend` | str? | `mssp_sparse` / `dense_legacy` |
| `thread_profile` | str? | `auto` / `8` / `10` / `12` / `16` |
| `preflight_policy` | str? | `warn` / `strict` / `off` |
| `benchmark_output` | str? | Path for benchmark metrics JSON |
| `anchor_poi_id` | str? | Pre-resolved anchor POI identifier |

## Phase 0 -- Discovery (`DiscoveryOrchestrator`)

[src/phase0_discovery.py](../../src/phase0_discovery.py) wraps the lower-level [`LandIntelRunner`](../../src/agentic_layer/landintel_runner.py). It owns:

- START/END banner logging in the pipeline log.
- The cognitive-failure verdict (surfaced so the workflow can short-circuit the gate).
- Structured `phase.started` / `phase.completed` / `phase.failed` telemetry events.

### `DiscoverySpec`

Typed inputs ([landintel_runner.py L62](../../src/agentic_layer/landintel_runner.py)). Lazy `from_env(...)` lets test setUp/tearDown mutate env vars without leaking. Defaults:

| Field | Default | Env override |
|---|---|---|
| `anchor_lat`, `anchor_lon` | required | -- |
| `radius_km` | 50.0 | `REOS_LANDINTEL_RADIUS_KM` |
| `tier_schedule_km` | (25, 50, 75, 100) | `REOS_LANDINTEL_TIER_SCHEDULE_KM` |
| `country_code` | None (auto-detect) | `REOS_LANDINTEL_COUNTRY_CODE` |
| `polyglot_languages` | (en, ms, zh) | `REOS_LANDINTEL_POLYGLOT_LANGUAGES` |
| `max_candidates` | 100 | `REOS_LANDINTEL_MAX_CANDIDATES` |
| `allow_inventory_fallback` | False | `REOS_LANDINTEL_ALLOW_INVENTORY_FALLBACK` |
| `allow_llm_scoring` | True | `REOS_LANDINTEL_ALLOW_LLM_SCORING` |
| `discovery_plan` | {} | -- |

`DiscoverySpec.fingerprint()` is a SHA-1 over the spec -- used as the cache key for Phase 0 so identical inputs reuse the registry.

### `DiscoveryResult`

```
registry_path:           Path
total_candidates:        int
by_asset_class:          dict[str, int]
cognitive_failure:       bool
discovery_plan_status:   str
elapsed_seconds:         float
cache_hit:               bool
```

The registry is written to `<run>/04_agentic/land_candidate_registry.json` (canonical) and `<run>/04_agentic/land_candidate_registry.ndjson` (streaming sidecar).

## Approval Gate (`ApprovalGate`)

[src/agentic_layer/approval_gate.py](../../src/agentic_layer/approval_gate.py) -- materialises the curated subset that Phase 1 actually consumes. Output: `<run>/04_agentic/approved_candidate_registry.json`. Phase 1's `PoiRegistryBuilder` reads it via `REOS_MAPS_CANDIDATE_REGISTRY` env var.

### `ApprovalMode`

| Mode | Behaviour | CLI / API |
|---|---|---|
| `auto_approve_all` | Promote every candidate from the source registry | `--approval-mode auto_approve_all` (default) |
| `manifest` | Read approve/reject decisions from a JSON manifest file | `--approval-mode manifest --approval-manifest path/to/manifest.json` |
| `interactive_cli` | Prompt the operator from the terminal candidate-by-candidate | `--approval-mode interactive_cli` |
| `api_callback` | Wait (with timeout) for `PATCH /api/v1/runs/{ref}/approvals` from the cockpit | `--approval-mode api_callback --approval-callback-timeout 1800` |

### `ApprovalSpec`

| Field | Default | Notes |
|---|---|---|
| `mode` | `AUTO_APPROVE_ALL` | One of the four modes above |
| `manifest_path` | None | Required when `mode=manifest` |
| `callback_timeout_seconds` | 1800 | `api_callback` only |
| `callback_poll_interval_seconds` | 2.0 | `api_callback` only |
| `minimum_approved` | 1 | Gate fails if fewer than this many approved |
| `promote_to_optimizer_default` | True | When operator omits a decision, promote it |
| `refuse_on_cognitive_failure` | True | Refuse to approve anything if Phase 0 set `cognitive_failure: True`. **Safe default.** |

### `ApprovalResult`

```
approved_registry_path:    Path
source_registry_path:      Path
mode:                      ApprovalMode
approved_count:            int
rejected_count:            int
needs_review_count:        int
pending_review_count:      int
unknown_ids_in_manifest:   list[str]
elapsed_seconds:           float
```

## Cognitive Circuit Breaker (`CognitiveCircuitBreaker`)

[src/runtime/circuit_breaker.py](../../src/runtime/circuit_breaker.py) -- evaluated by the workflow between Sub-Phase 1.3 and Sub-Phase 1.4. The breaker reads the approved registry, the business-context registry, the POI registry, and the LLM-health log, and aborts the pipeline if upstream cognitive health is degraded.

### Checks

1. **`approved_registry.cognitive_failure`** -- Phase 0 emitted `cognitive_failure: True`.
2. **`approved_registry.status=failed`** -- Phase 0 wrote a failure marker.
3. **`market_context.rag_defaults_applied`** -- too many fields fell back to config defaults (threshold: `REOS_CIRCUIT_BREAKER_MAX_RAG_DEFAULTS=3`).
4. **`poi_registry.parsing.land_intel.mode=error`** -- the legacy inline fallback ran with an error (migration-window check).
5. **`llm_health_log`** -- both Anthropic AND OpenAI primary providers failed above the `REOS_CIRCUIT_BREAKER_MAX_LLM_FAILURE_RATE=0.5` threshold.

### `CircuitBreakerVerdict`

```
abort:     bool
severity:  "warning" | "critical"
reasons:   list[str]
detail:    dict[str, Any]
```

`abort=True` halts the workflow before ALNS. The verdict is persisted to the run manifest and surfaced via SSE.

### Tunables

| Variable | Default | Effect |
|---|---|---|
| `REOS_CIRCUIT_BREAKER_DISABLE` | `0` | Hard kill switch (development only) |
| `REOS_CIRCUIT_BREAKER_MAX_RAG_DEFAULTS` | `3` | Maximum RAG defaults before abort |
| `REOS_CIRCUIT_BREAKER_MAX_LLM_FAILURE_RATE` | `0.5` | Trigger threshold for dual-provider failure |

## Phase 2 -- Tribunal Deliberation (`TribunalOrchestrator`)

[src/phase2_tribunal.py](../../src/phase2_tribunal.py) -- thin adapter around the existing agentic-layer LangGraph workflow ([src/agentic_layer/graph/workflow.py](../../src/agentic_layer/graph/workflow.py) `run_agentic_workflow`). Output directory: `<run>/05_deliberation/`.

The underlying LangGraph chain is preserved verbatim:

```
Specialists (Regulatory / Environmental / Community / Contract)
   -> Constitutional Critic (CFO + Risk hard rules TR1-TR4)
   -> Tribunal Ensemble (N runs with sticky-HALT)
   -> Narrative Dossier writer
```

See [Agentic Intelligence](agentic-intelligence.md) and Tribunal Ensemble for the deep dive.

### `TribunalSpec`

| Field | Default | Notes |
|---|---|---|
| `specialists` | `("regulatory", "environmental", "community", "contract")` | Specialist chain |
| `critic_max_revisions` | 3 | One-shot LLM revisions per TR1-TR4 violation |
| `ensemble_runs` | 5 | N for weighted-majority voting |
| `ensemble_temperatures` | `(0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 1.00)` | Per-run temperatures (truncated to `ensemble_runs`) |
| `memo_template` | `"executive_dossier_v2"` | Narrative dossier template |
| `skip_specialists` / `skip_critic` / `skip_ensemble` / `skip_memo` | False | Per-step skip flags (dev iteration) |
| `allow_web_enrichment` | False | Allow narrative to pull live web context |
| `custom_prompt` | None | Override the default deliberation prompt |

### `TribunalResult`

```
verdict_path:             Path?
memo_path:                Path?
specialist_reports:       dict[str, Path]
ensemble_consensus_score: float
halt_triggered:           bool
workflow_mode:            str
elapsed_seconds:          float
error:                    str?
```

## Workflow Telemetry (`WorkflowTelemetry`)

[src/runtime/workflow_telemetry.py](../../src/runtime/workflow_telemetry.py) -- append-only structured event emitter.

**Sidecar:** `<run_dir>/logs/workflow.jsonl` (one JSON object per line).

**Event names emitted by the workflow:**

| Event | Payload (selected fields) |
|---|---|
| `workflow.started` | `city_slug`, `anchor`, `tribunal_enabled`, `dry_run` |
| `phase.started` | `phase`, plus phase-specific fingerprint |
| `phase.completed` | `phase`, `elapsed_seconds`, phase summary |
| `phase.failed` | `phase`, `elapsed_seconds`, `error` |
| `workflow.completed` | Full `WorkflowResult.to_summary()` |
| `workflow.failed` | `error`, `stage` |

The same one-line summary is mirrored into `pipeline.log` so operators browsing the text log still see the phase boundaries. `NullTelemetry` is the no-op used by tests and the legacy CLI path.

**Consumers:**

- `GET /api/v1/workflows/{run_ref}/stream` SSE endpoint (planned to tail this file).
- Grafana / Loki ingestors.
- Tests asserting event sequences deterministically.

## Resume Mode

A workflow can be resumed from an existing approved registry -- the canonical use case is "Phase 1 died because Overpass had a bad day, and Phase 0 was expensive; don't repeat Phase 0":

```bash
python -m src.pipeline_orchestrator \
    --anchor-site 10.02976,20.85758 \
    --anchor-label "Example Operator Example Site" \
    --city example_operator_example_example_site \
    --anchor-radius-km 100 \
    --approval-mode auto_approve_all \
    --use-approved-registry data/scenarios/example_operator_example_example_site/runs/<old_ref>/04_agentic/approved_candidate_registry.json
```

The workflow:

1. Reads `--use-approved-registry`.
2. Skips Phase 0 entirely (sets `discovery=None`).
3. Runs the Approval Gate against the existing registry (no-op when the registry is already curated).
4. Runs Phase 1 with the same approved set.

## CLI Flags Added For The Workflow

| Flag | Effect |
|---|---|
| `--anchor-site lat,lon` | Anchor coordinates |
| `--anchor-label "..."` | Human-readable anchor label |
| `--anchor-radius-km <km>` | Phase 0 sweep + Phase 1 search radius |
| `--anchor-poi-id <id>` | Pre-resolved anchor POI id (skips inline resolution) |
| `--approval-mode {auto_approve_all,manifest,interactive_cli,api_callback}` | Gate mode |
| `--approval-manifest <path>` | Required when `--approval-mode=manifest` |
| `--approval-callback-timeout <seconds>` | API-callback wait window |
| `--minimum-approved <n>` | Minimum approved to proceed |
| `--use-approved-registry <path>` | Resume mode -- skip Phase 0 |
| `--skip-discovery` | Skip Phase 0 even without a registry (only valid for tests) |
| `--enable-tribunal` | Opt into Phase 2 |
| `--tribunal-specialists r,e,c,co` | Override specialist chain |
| `--tribunal-ensemble-runs <n>` | N-run consensus |
| `--dry-run` | Exit after Approval Gate |
| `--deployment-manifest <path>` | Load `config/deployments/<region>.yaml` |
| `--objective-mode {asset_class_first,catalyst_first,balanced}` | Site-selector objective |
| `--per-asset-class-quota "industrial_land=60,residential_land=30,..."` | Approval-Gate per-asset-class quotas |
| `--legacy-pipeline-only` | DEPRECATED -- bypass the workflow and run only Phase 1 (one-release shim) |

## Deployment Manifests

The workflow can load a typed deployment manifest that pre-populates `WorkflowSpec` for a target region. Manifests live at `config/deployments/<region>.yaml` and validate against `config/schemas/deployment_manifest.schema.json`. Loader: `src/config/deployment_manifest.py`.

Manifest shape (sample -- Region A):

```yaml
schema_version: "1.0.0"
region_id: region_a
country: MY
anchor_radius_km: 100

anchor_pois:                # Operator-pinned anchors; the run selects one via --anchor-poi-id
  - id: "google_places:...:9.95927:20.85758"
    lat: 10.02976
    lon: 20.85758
    label: "Example Operator Example Site"
    city: "Example Operator Example Site"
    priority: 1
  - id: null  # set after operator audit
    lat: 10.03206
    lon: 19.91224
    label: "Peer P Example Town"
    priority: 2

languages:                  # Polyglot search-budget split
  - {lang: en, share: 0.40}
  - {lang: ms, share: 0.25}
  - {lang: zh, share: 0.25}
  - {lang: ta, share: 0.05}
  - {lang: hi, share: 0.05}

discovery:                  # Per-asset-class quotas
  asset_classes_enabled:
    - industrial_land
    - residential_land
    - commercial_land
    - agricultural_land
    - mixed_development_land
    - transit_oriented_land
  per_asset_class_quotas:
    industrial_land: 60
    residential_land: 30
    commercial_land: 40
    agricultural_land: 25
    mixed_development_land: 20
    transit_oriented_land: 25
  global_safety_ceiling: 200
  quota_strategy: fill_down
  tier_schedule_km: [25, 50, 75, 100]
  verify_top_n: 20

financing:
  financing_terms_ref: MY_region_a   # references config/financing_scenarios.json
```

**Override precedence** (highest to lowest): explicit CLI flag > deployment manifest value > argparse default.

See Deployment Manifests for the complete schema, validation rules, and operator workflow.

## Per-Asset-Class Quotas

The Approval Gate applies per-asset-class quotas before passing the curated set to Phase 1. Quotas come from (in order of precedence): `--per-asset-class-quota` CLI flag -> deployment-manifest `discovery.per_asset_class_quotas` -> no quota (auto-approve-all).

- **Anchor is always reserved.** The anchor POI is promoted regardless of asset-class quota.
- **Quota strategy**: `fill_down` (default) fills the quota top-down by priority score within each asset class; underfilled classes don't pull from others.
- **Global safety ceiling** (default 200, configurable in manifest) caps the total approved set even if asset-class quotas sum higher.

Tests: [tests/test_approval_gate_quotas.py](../../tests/test_approval_gate_quotas.py).

## Objective Modes

The site selector (`src/heuristics/site_selector.py`) supports three objective modes:

| Mode | Optimises for | Anchor choice |
|---|---|---|
| `asset_class_first` (legacy) | Density of land parcel candidates by asset class | Near highest parcel density centroid |
| `catalyst_first` (new) | Density + impact score of infrastructure catalysts | Near catalyst cluster centroid |
| `balanced` (default) | Weighted sum of parcel density + catalyst impact | Pareto frontier of both |

CLI: `--objective-mode {asset_class_first,catalyst_first,balanced}`. Manifest: `objective_mode: catalyst_first`.

## End-to-End Flow

```
WorkflowSpec(spec)
   |
   v
SpatialIntelligenceWorkflow.execute()
   |
   +-- workflow.started (telemetry)
   |
   +-- Phase 0: DiscoveryOrchestrator(spec.discovery)            (or skip if use_existing_registry)
   |     |
   |     +-- LandIntelRunner.execute(DiscoverySpec)
   |           +-- Catalyst Scout (Stage 1 -- infrastructure catalysts)
   |           +-- Polyglot keyword corpus (en/ms/zh)
   |           +-- Progressive tier sweep (25 -> 50 -> 75 -> 100 km)
   |           +-- Google Places -> Property Portals -> Overpass cascade
   |           +-- Brave Search web evidence
   |           +-- Batch LLM qualification + Constitutional Critic
   |           +-- Top-N geo-audit (Sentinel-2 + SAR, opt-in)
   |           +-- KG persistence (UUID5 entity resolution)
   |     -> 04_agentic/land_candidate_registry.json
   |     -> DiscoveryResult(cognitive_failure?, total_candidates, ...)
   |
   +-- Approval Gate: ApprovalGate.apply(spec.approval)
   |     +-- refuse_on_cognitive_failure check
   |     +-- Mode = auto / manifest / interactive_cli / api_callback
   |     +-- minimum_approved check
   |     +-- Materialise 04_agentic/approved_candidate_registry.json
   |     -> ApprovalResult(approved_count, rejected_count, ...)
   |
   +-- IF spec.dry_run: return                                    (exit early)
   |
   +-- Phase 1: SpatialIntelligencePipeline.run_pipeline()
   |     +-- 1.1A Topology Extraction (Overpass + OSRM + elevation)
   |     +-- 1.1B Metric Projection (+ H3 hierarchical screening)
   |     +-- 1.2 TDA / Witness Topology
   |     +-- 1.3 GATv2 / RGCN / Temporal GNN Scoring
   |     +-- Cognitive Circuit Breaker  -->  abort? halt; reasons logged
   |     +-- 1.4 ALNS Optimization
   |     +-- 1.5 Land Valuation (LandValuationOracle + AVM + hedonic model)
   |     +-- 1.6 Monte Carlo (optional)
   |     -> 03_processed/site_selection_master_plan.json
   |     -> 03_processed/land_valuation_projection.json
   |     -> 03_processed/dcf_analysis.json
   |     -> 03_processed/sensitivity_pareto.json
   |
   +-- Phase 2 (opt-in): TribunalOrchestrator.execute()
   |     +-- Regulatory + Environmental + Community + Contract specialists
   |     +-- Constitutional Critic (TR1-TR4)
   |     +-- Tribunal Ensemble (N runs, sticky-HALT)
   |     +-- Narrative Dossier (executive_dossier_v2 by default)
   |     -> 05_deliberation/tribunal_verdict.json
   |     -> 05_deliberation/narrative_dossier.md
   |
   +-- workflow.completed (telemetry) -- full WorkflowResult.to_summary()
```

## Tests

- [tests/workflow/test_phase0_discovery.py](../../tests/workflow/test_phase0_discovery.py) -- LandIntelRunner cache/fingerprint + DiscoveryOrchestrator phase-boundary logging.
- [tests/workflow/test_approval_gate.py](../../tests/workflow/test_approval_gate.py) -- all four modes + refuse-on-cognitive-failure.
- [tests/workflow/test_circuit_breaker.py](../../tests/workflow/test_circuit_breaker.py) -- per-check abort reasons + escape hatch.
- [tests/workflow/test_workflow_composition.py](../../tests/workflow/test_workflow_composition.py) -- phase order, dry-run short-circuit, resume from an existing registry, telemetry events.
- [tests/workflow/test_poi_registry_strict_mode.py](../../tests/workflow/test_poi_registry_strict_mode.py) -- `PoiRegistryBuilder` strict mode without `REOS_MAPS_CANDIDATE_REGISTRY`.

## See Also

- [Agentic Intelligence](agentic-intelligence.md) -- LandIntel + LangGraph internals.
- [Land Valuation](land-valuation.md) -- LandValuationOracle + AVM + hedonic model.
- Tribunal Ensemble -- N-run consensus, TR1-TR4.
- [Runbook](../operations/runbook.md) -- operator commands.
- Dated records in docs-vault: Pipeline Stages Deep Dive (2026-07-06) -- Sub-Phases 1.1A to 1.6 · LandIntel Discovery (2026-07-13) · Catalyst Scout (2026-07-06).
