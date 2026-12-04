# Runbook

**Last Updated:** 2026-07-06

This is the short operator reference. For architecture: Overview (docs-vault record, 2026-07-06). For the orchestrator: [SpatialIntelligenceWorkflow](../technical/spatial-intelligence-workflow.md).

## Run Backend Pipeline

The unified `SpatialIntelligenceWorkflow` is the canonical entry point. CLI and API both build a `WorkflowSpec`:

```bash
.venv/bin/python -m src.pipeline_orchestrator \
    --anchor-site 1.462,103.765 \
    --anchor-label "Region A Example Town CBD" \
    --city region_a_example_town_land \
    --anchor-radius-km 50 \
    --approval-mode auto_approve_all
```

### Workflow flags

```text
# Anchor + scope
--anchor-site lat,lon                 Required for anchored mode
--anchor-label "..."                  Human-readable label
--anchor-radius-km <km>               Discovery + pipeline search radius (default 50)

# Phase 0 — LandIntel Discovery
--skip-discovery                      Skip Phase 0 (only valid with --use-approved-registry)
--use-approved-registry <path>        Resume mode — reuse existing approved registry

# Approval Gate
--approval-mode {auto_approve_all,manifest,interactive_cli,api_callback}
--approval-manifest <path>            Required when --approval-mode=manifest
--minimum-approved <n>                Minimum to proceed (default 1)
--per-category-quota "industrial_land=30,residential_land=40,..."  # W5 quotas

# Phase 1 — Pipeline
--cache-policy reuse|refresh|off
--distance-backend mssp_sparse|dense_legacy
--thread-profile auto|8|10|12|16
--skip-monte-carlo
--deployment-manifest <path>          Load config/deployments/<region>.yaml
--objective-mode {feedstock_first,heat_first,balanced}  # W11

# Phase 2 — Tribunal (opt-in)
--enable-tribunal
--tribunal-ensemble-runs <n>          Default 5

# Lifecycle
--dry-run                             Exit after Approval Gate
--legacy-pipeline-only                Deprecated — bypass workflow
```

## Autonomous Land Swarm

### Start a shadow run (plan only, zero spend)

```bash
REOS_SWARM_ENABLED=1 \
REOS_SWARM_MODE=shadow \
REOS_SWARM_ASSET_CLASSES=industrial_land,residential_land \
.venv/bin/python -m src.runtime.swarm
```

### Start a live, budget-capped run

```bash
REOS_SWARM_ENABLED=1 \
REOS_SWARM_MODE=live \
REOS_SWARM_DAILY_BUDGET_UNITS=100 \
REOS_SWARM_DAILY_USD_CEILING=50 \
REOS_SWARM_ASSET_CLASSES=industrial_land,residential_land,commercial_land \
.venv/bin/python -m src.runtime.swarm --daemon
```

### Launch from cockpit

```
POST /api/v1/swarm/run
{
  "countries": ["MY", "SG", "TH"],
  "provider": "claude",
  "mode": "live",
  "workers": 2,
  "hours": 12
}
```

Stop: `POST /api/v1/swarm/stop`. Status: `GET /api/v1/swarm/run-status`.

See [Swarm Runbook](swarm-runbook.md) for the complete operator workflow.

## Country-Pack Approval

```bash
# Bootstrap + approve a new country
python scripts/approve_country_pack.py ID

# List pending drafts
python scripts/approve_country_pack.py --list

# Approve without re-drafting
python scripts/approve_country_pack.py ID --no-bootstrap
```

Packs live in `config/country_packs/` (schema: `config/country_packs/schema.json`); the bootstrap agent is `src/agentic_layer/agents/land_country_pack_bootstrap.py`. Module context: Module Inventory (docs-vault record, 2026-07-13).

## Preflight Smoke Test

Validates every provider + Neo4j + DeepSeek before a sweep:

```bash
python scripts/preflight_check.py      # or: make preflight
```

## KG → Neo4j Migration

```bash
python scripts/migrate_kg_to_neo4j.py           # dry-run
python scripts/migrate_kg_to_neo4j.py --apply   # perform migration
# or: make kg-neo4j-import
```

See [Knowledge Graph](../technical/knowledge-graph.md).

## KG Quality Passes

```bash
python scripts/dedup_kg.py                                 # collapse co-located duplicates
python scripts/complete_and_clean_kg.py --apply            # backfill thin candidates
python scripts/requalify_kg_candidates.py --apply          # re-assess without re-discovery
python scripts/apply_specialists_post_load.py <registry.json> --workers 4  # H1/H2/H3 post-load
```

## Run Frontend

```bash
cd frontend
npm install
npm run dev -- --port 3077
# Open: http://localhost:3077
```

## Run FastAPI

```bash
.venv/bin/python -m uvicorn src.api.app:app --reload --port 8000
```

## Run Tests

```bash
.venv/bin/python -m pytest                    # full suite (254 modules)
.venv/bin/python -m pytest tests/workflow/     # workflow-specific
make test-core                                 # security/auth/telemetry gate
```

Frontend:

```bash
cd frontend && npm test && npm run test:e2e
```

## Replay Harness

```bash
python scripts/replay-landintel.py
python scripts/replay-landintel.py --capture-baseline
```

## KG Visualisation

```bash
python scripts/kg_visualize.py \
    --country MY \
    --asset_class industrial_land \
    --min-degree 2
```

## Output Location

```
data/scenarios/<city_slug>/runs/<run_ref>/
  ├── 01_raw/  02_interim/  03_processed/
  ├── 04_agentic/        ← maps_candidate_registry, catalyst_registry, valuation_verdicts
  ├── 05_deliberation/   ← Phase 2 tribunal output
  ├── logs/workflow.jsonl ← structured telemetry
  └── manifests/         ← run_manifest, workflow_summary
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `CountryPackUnapprovedError` | Run `python scripts/approve_country_pack.py <ISO2>` |
| Missing `CLAUDE_API_KEY` | Set in `.env` or enable `REOS_LLM_FALLBACK_ENABLED=1` + `OPENAI_API_KEY` |
| Overpass timeouts | Pipeline auto-fails over mirrors; retry in 5-10 min |
| DeepSeek unavailable | Falls back to Claude gracefully; verify `DEEPSEEK_API_KEY` |
| Frontend can't reach FastAPI | Start `uvicorn` on port 8000 or set `FASTAPI_BASE_URL` |

## See Also

- [Quickstart](../onboarding/quickstart.md)
- [Swarm Runbook](swarm-runbook.md)
- Configuration (docs-vault record, 2026-07-06)
- [Environment Variables](environment-variables.md)
- Testing (docs-vault record, 2026-07-06)
