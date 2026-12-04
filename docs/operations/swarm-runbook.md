# Autonomous Land Scouting Swarm — Operator Runbook

**Last Updated:** 2026-07-06
**Audience:** the operator launching a budget-capped multi-hour autonomous run.
**Source files:** `scripts/preflight_check.py`, `scripts/run_swarm.sh`, `scripts/migrate_kg_to_neo4j.py`, `src/runtime/swarm/` (conductor, region_planner, budget, mission_control), `Makefile` (`preflight` / `swarm-run` / `kg-neo4j-import`).

> **TL;DR** — Everything is built and OFF by default. To run the swarm you only add credentials, then: **(1) `make preflight`** (live-smoke every API + Neo4j) → **(2) migrate the KG into Neo4j** → **(3) a SHADOW dry-run** (zero spend) → **(4) the budget-capped LIVE run** with the daily USD kill-switch armed, watched on the cockpit **Mission Control** tab.

---

## 0. What the operator provides (the only manual step)

Fill `.env` (template: `.env.example`). Required for a live run:

| Key | Purpose |
|---|---|
| `CLAUDE_API_KEY` / `ANTHROPIC_API_KEY` | Primary LLM (Tribunal + premium tier) |
| `GOOGLE_PLACES_API_KEY` | Primary discovery provider |
| `BRAVE_SEARCH_API_KEY` | Web evidence |
| `OPENAI_API_KEY` | Existing fallback (keep `REOS_LLM_FALLBACK_ENABLED=0` unless needed) |
| `DEEPSEEK_API_KEY` | Cheap extraction tier (router degrades to Claude if absent) |
| `NEO4J_URI` / `NEO4J_USERNAME` / `NEO4J_PASSWORD` | KG backbone (AuraDB) + `REOS_KG_STORE=neo4j` |
| `GOOGLE_GEOCODING_API_KEY` *(optional)* | Reverse-geocode land filter (`REOS_SWARM_LAND_FILTER=google`) |

Everything else has a safe default; the swarm degrades gracefully when an optional provider is absent.

## 1. Pre-flight (live-smoke every dependency)

```bash
make preflight              # human banner
make preflight JSON=1       # machine-readable {checks[], summary{}}
```

Pre-flight live-tests Google Places, Brave, OpenAI, Anthropic, Overpass **and (M7)** DeepSeek (`/chat/completions` canary), Neo4j (`RETURN 1`), and Google Geocoding (reverse-geocode canary → `MY`). Absent optional creds are warnings; a present-but-broken provider is a hard failure. Proceed only when it's green.

## 2. Migrate the KG into Neo4j

```bash
make kg-neo4j-import           # dry-run: prints counts + confirms connectivity
make kg-neo4j-import APPLY=1   # MERGE the JSON KG (~581 entities) into AuraDB
```

Idempotent. Verify in Neo4j Browser/Bloom, or re-run the dry-run (it prints `store_index_hash`).

Optionally clear old local demo runs first (KEEPS the seed KG you just migrated):

```bash
make clean-demo                # rm data/scenarios/* + data/runtime/swarm/*; keeps cache/kg_store/
```

## 3. Shadow dry-run (zero spend — prove the loop)

The **`se_asia` run profile** (`config/swarm_profiles/se_asia.yaml`) bundles every
knob for the validation walk — region_source=global, SE-Asia continent order,
type-detection, auto-create-experts, land_filter=google, parallel fan-out (3×2),
the sub-agent DAG, the model router, **every integrated Google API**
(Place Details + geo-enrichment: Elevation/AirQuality/Solar/Address/Routes), and
the budget caps + daily $ kill-switch — **SHADOW by default**:

```bash
SWARM_PROFILE=se_asia make swarm-run             # one shadow cycle
SWARM_PROFILE=se_asia make swarm-run ARGS=--json # + machine output
python -m src.runtime.swarm.profiles --show se_asia   # inspect the profile
```

Shadow mode plans regions → types → experts and reads KG priors, but spends
nothing and submits no jobs. Confirm the agent tree, model assignment, and
posture look right. (Profile values use `setdefault` — any env var you set wins.)

## 4. Live budget-capped run (the validation milestone)

**Recommended (unattended, no tmux):** one command starts the worker + daemon
under `nohup` with logs in `logs/` and `caffeinate` so macOS won't sleep:

```bash
make run-live        # → logs/worker_*.log + logs/swarm_*.log; stop with: make stop-live
```

Or run the two processes yourself. Same profile, flipped to live (the budget
caps + kill-switch stay armed):

```bash
SWARM_PROFILE=se_asia REOS_SWARM_MODE=live make swarm-run ARGS=--daemon
```

Equivalent explicit form (no profile):

```bash
REOS_SWARM_ENABLED=1 REOS_SWARM_MODE=live REOS_SWARM_REGION_SOURCE=global \
REOS_SWARM_CONTINENT_ORDER=asia REOS_SWARM_TYPE_DETECTION=1 \
REOS_SWARM_AUTO_CREATE_EXPERTS=1 REOS_SWARM_LAND_FILTER=google \
REOS_SWARM_REGION_CONCURRENCY=3 REOS_SWARM_DESK_CONCURRENCY=2 \
REOS_SWARM_DAILY_BUDGET_UNITS=200 REOS_SWARM_DAILY_USD_CEILING=25 \
REOS_MODEL_ROUTER=1 make swarm-run ARGS=--daemon
```

- The **daily USD kill-switch** (`REOS_SWARM_DAILY_USD_CEILING`) pauses the swarm for the UTC day once cumulative LLM + provider spend crosses it.
- The **cost-unit ceiling** (`REOS_SWARM_DAILY_BUDGET_UNITS`) hard-gates each paid provider call.
- Parallelism is bounded by the region/desk concurrency caps; per-`provider:model` RPM limiters give backpressure.

## 4b. Full-power, parallel, time-bounded (the maximum-coverage run)

`se_asia_full` runs **every specialist in every region** (`REOS_SWARM_ASSET_CLASS_UNION=1`
over all six verticals) **and** auto-creates experts for novel detected types
(A3), with **no money cap** and a **12-hour wall-clock stop**. Per cycle =
`region_batch(4) × 6 specialists = 24` discovery jobs.

The throughput lever is the number of **workers**. The default local JSON bus is
single-worker-safe (no atomic claim), so for parallel discovery use the Redis bus:

```bash
brew install redis && redis-server &           # or: brew services start redis
export REOS_ACADEMY_BUS=redis
export REOS_REDIS_URL=redis://localhost:6379/0
WORKERS=3 SWARM_PROFILE=se_asia_full REOS_SWARM_MODE=live make run-live
```

`run_live_12h.sh` starts `WORKERS` workers (each atomically leases a different job
on Redis → true parallel discovery) + the daemon + caffeinate; it **refuses** to
start >1 worker on the local bus (forces 1) to avoid double-processing. With one
local worker, omit `WORKERS`/Redis — the 24 jobs/cycle drain sequentially.

## 5. Watch it live

Start the cockpit and open the **Mission Control** tab on `/swarm`:

```bash
uvicorn src.api.app:app --port 8000
cd frontend && npm run dev -- --port 3077    # http://localhost:3077/swarm
```

Mission Control shows spend (units + USD vs ceiling + kill-switch), model mix (DeepSeek vs Claude), throughput (regions/continents/desks + KG growth), and the live agent tree. The world Map tab plots every geocoded KG entity.

**Alerts:** a bell + badge in the `/swarm` header surfaces problems as they happen — a CRITICAL banner when the daily $ kill-switch trips (swarm paused), an ERROR toast + feed entry per failed desk (`action=error`), a WARNING for paused cycles, and a banner if the telemetry backend is unreachable. So you don't have to stare at the tree to catch a failure.

**Logs:** structured per-cycle telemetry → `data/runtime/swarm/swarm.jsonl` (jq-friendly); each enqueued pipeline run logs under `data/scenarios/<city>/runs/<ref>/logs/`. Geocoded KG entities accrue Google geo-context (`elevation_m`, `air_quality_aqi`, `solar_yearly_kwh`, `validated_address`) when the geo-enrich flags + keys are set — visible in Neo4j Browser.

## 6. Safe-pause

Set `REOS_SWARM_ENABLED=0` (or stop the daemon process). The budget ledger + KG persist; the next run resumes the continent walk where it left off. The kill-switch auto-resets at UTC midnight.

## See Also

- [Autonomous Land Scouting Swarm](../technical/autonomous-land-swarm.md), [Swarm Multi-Agent Architecture](../technical/swarm-multiagent-architecture.md)
- [Model Router](../technical/model-router.md), [Knowledge Graph](../technical/knowledge-graph.md)
- [Environment Variables](environment-variables.md), [API & Provider Strategy](api-strategy.md)
