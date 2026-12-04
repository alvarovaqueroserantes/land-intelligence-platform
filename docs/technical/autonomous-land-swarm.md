# Autonomous Land Swarm

**Last Updated:** 2026-07-06
**Status:** Experimental -- **OFF / shadow by default**. Phase 1 (conductor + industrial-land desk, shadow) and Phase 2 (live discovery via the Academy bus, budget-gated) shipped on the autonomous-swarm branch; the cockpit run launcher (section 10) + cost levers (section 11) followed.
**Audience:** engineers and operators evaluating 24/7 self-supervised land-parcel discovery.
**Source files:** [`src/runtime/swarm/`](../../src/runtime/swarm/) -- `conductor.py`, `asset_class_desk.py`, `discovery.py`, `budget.py`, `config.py`, `region_sampler.py`, `schemas.py`, `__main__.py`. Launcher: [`src/api/swarm_service.py`](../../src/api/swarm_service.py). Seam: [`src/api/service.py`](../../src/api/service.py) `_quota_env_from_overrides`. Tests: [`tests/test_swarm_conductor.py`](../../tests/test_swarm_conductor.py), [`tests/test_swarm_cost_levers.py`](../../tests/test_swarm_cost_levers.py), [`tests/test_swarm_launch_api.py`](../../tests/test_swarm_launch_api.py).

> **TL;DR** -- The platform already had every building block for autonomous operation (per-asset-class specialists, a cross-run KG, the Academy job bus + worker, the RLAIF writeback loop, the cron-shaped training scheduler). What it lacked was a **conductor**: something that loops over `(asset_class x region)` territory and runs a *desk* per cell on a cadence. This subsystem adds that conductor plus the desk abstraction. Phase 1 is **shadow-only**: the loop runs end-to-end, reads KG priors, and plans discovery, but spends nothing and submits no jobs until an operator opts into live mode with a budget ceiling.

---

## 1. Concept

A **desk** is one autonomous agent that owns exactly one land asset class -- what the product owner described as "an AI agent that focuses only on industrial land" (`industrial_land`), another only on `residential_land`, and so on. The **conductor** schedules desks across territory and aggregates what they find.

```
            +------------------------------------------------+
            |  SwarmConductor   (conductor.py)               |
            |  - watchlist: (asset_class x region) cells     |
            |  - runs one desk per cell, priority-first      |
            |  - BudgetGovernor: hard per-day spend cap      |
            |  - swarm.jsonl telemetry sidecar               |
            +-------------------+----------------------------+
                                | one AssetClassDesk per asset class
     +--------------+----------+-----------+--------------+-------------+
     v              v          v           v              v
 +-----------+ +-----------+ +--------+ +-------------+ +-------------+
 | INDUSTRIAL| |RESIDENTIAL| |COMMERCIAL| |AGRICULTURAL| |TRANSIT      |  AssetClassDesk
 | _LAND     | |_LAND      | |_LAND     | |_LAND       | |_ORIENTED    |  (asset_class_desk.py)
 |           | |           | |          | |            | |             |
 +-----+-----+ +-----+-----+ +----+-----+ +-----+------+ +-----+-------+
       | per-cycle: seed-back to plan to gate to (act)             |
       v                                                            v
 +---------------------------------------------------------------------+
 | Cross-run KGStore -- desks READ priors (get_hints_for_geography);    |
 | live mode will WRITE discovered entities/edges back (later phase).   |
 +---------------------------------------------------------------------+
```

## 2. The desk cycle

Each `AssetClassDesk.run_cycle(cell)` runs four steps (see [`asset_class_desk.py`](../../src/runtime/swarm/asset_class_desk.py)):

1. **Seed-back** -- reads cross-run KG hints for `(country x asset_class)` via `KGStore.get_hints_for_geography`, so the desk knows which parcels prior runs already found. Read-only; a KG failure degrades to zero priors, never halts the desk.
2. **Plan** -- expands the desk's discovery keywords from the canonical [`config/discovery_keywords/<asset_class>.yaml`](../../config/discovery_keywords/) corpus across the cell's languages (via `keyword_corpus.get_queries`), de-duplicates, caps at `REOS_SWARM_MAX_QUERIES`, and estimates cost in `CostAwareRouter` units.
3. **Gate** -- asks the `BudgetGovernor` whether the plan's estimated spend fits under the day's ceiling.
4. **Act** -- the resulting `DeskCycleReport.action`:
   | action | when |
   |---|---|
   | `skipped_disabled` | `REOS_SWARM_ENABLED` is off |
   | `planned` | shadow mode, **or** live mode with no discovery wired -- plan built, nothing spent |
   | `skipped_budget` | live mode but the day's budget is exhausted |
   | `enqueued` | live mode, within budget -- discovery executed and spend recorded |
   | `error` | the injected discovery callable raised (isolated; the sweep continues) |

The desk binds its asset class's specialist (`get_specialist_for`, e.g. `IndustrialLandSpecialist`) so it carries the valuation-estimation brain; qualifying discovered candidates with that specialist is wired in a later phase. Discovery execution is **injected** (`discovery_fn`), never imported, so shadow runs and tests make zero external calls.

## 3. Safety model

- **Off by default.** `REOS_SWARM_ENABLED=0` to every cell reports `skipped_disabled`.
- **Shadow by default.** `REOS_SWARM_MODE=shadow` to plan + read priors only; no spend, no jobs.
- **Hard budget ceiling.** `BudgetGovernor` ([`budget.py`](../../src/runtime/swarm/budget.py)) tracks cost units spent **per UTC day** in a durable ledger and refuses spend past `REOS_SWARM_DAILY_BUDGET_UNITS` (default `0` = no spend ever authorised). A corrupt ledger is treated as fully spent (fail-closed).
- **Resilience.** A desk failure on one cell is caught and recorded as `error`; the conductor continues the sweep.
- **No experimental default flipped.** Consistent with the repo's "experimental flags OFF in `main`" rule.

## 4. Configuration

All flags are documented in [`config/feature_flags.yaml`](../../config/feature_flags.yaml) and templated in [`.env.example`](../../.env.example). The swarm reads its environment in exactly one place ([`config.py::SwarmConfig.from_env`](../../src/runtime/swarm/config.py)).

| Env var | Default | Meaning |
|---|---|---|
| `REOS_SWARM_ENABLED` | `0` | Master switch |
| `REOS_SWARM_MODE` | `shadow` | `shadow` \| `live` |
| `REOS_SWARM_ASSET_CLASSES` | `industrial_land` | CSV of specialist categories (one desk each) |
| `REOS_SWARM_COUNTRY` | `MY` | ISO-2 country |
| `REOS_SWARM_LANGUAGES` | `en,ms,zh` | Languages for keyword expansion |
| `REOS_SWARM_DAILY_BUDGET_UNITS` | `0` | Hard per-day spend ceiling (CostAwareRouter units) |
| `REOS_SWARM_MAX_QUERIES` | `24` | Query cap per desk cycle |
| `REOS_SWARM_DEFAULT_REGION` / `_LAT` / `_LON` / `_RADIUS_KM` | `Region A` / `1.4927` / `103.7414` / `50` | Default territory anchor |

`REOS_SWARM_ASSET_CLASSES` values must match a registered specialist category (`industrial_land`, `residential_land`, `commercial_land`, `agricultural_land`, `mixed_development_land`, `transit_oriented_land`); unknown values are dropped with a warning.

## 5. Running it

Run one cycle, or run continuously as a daemon (P5). Both are safe by default (shadow, zero spend).

```bash
# One shadow cycle, human summary (safe: spends nothing)
python -m src.runtime.swarm

# + machine-readable report
python -m src.runtime.swarm --json

# P5 -- run continuously every REOS_SWARM_INTERVAL_SECONDS (Ctrl-C to stop)
python -m src.runtime.swarm --daemon --interval-seconds 60

# Opt into the live path (still budget-gated; needs REOS_SWARM_DAILY_BUDGET_UNITS > 0)
REOS_SWARM_ENABLED=1 REOS_SWARM_MODE=live REOS_SWARM_DAILY_BUDGET_UNITS=200 python -m src.runtime.swarm
```

**Scheduling in production (P5).** The single-cycle CLI is cron-shaped (like [`training/scheduler.py`](../../src/agentic_layer/training/scheduler.py)); the `--daemon` flag is the in-process equivalent for hosts that prefer a long-lived worker.

```cron
# crontab -- one shadow cycle every 30 min
*/30 * * * * cd /srv/reos && /srv/reos/.venv/bin/python -m src.runtime.swarm >> /var/log/reos-swarm.log 2>&1
```

```yaml
# Google Cloud Scheduler to Cloud Run job (HTTP or job trigger), every 30 min
schedule: "*/30 * * * *"
timeZone: "UTC"
# target: a Cloud Run Job whose container entrypoint is
#   python -m src.runtime.swarm   (env: REOS_SWARM_* )
```

```ini
# systemd timer (alternative): reos-swarm.service + reos-swarm.timer
# ExecStart=/srv/reos/.venv/bin/python -m src.runtime.swarm
# OnUnitActiveSec=30min
```

Each cycle appends a `SwarmCycleReport` to `data/runtime/swarm/swarm.jsonl`, surfaced by the API + cockpit (next section).

## 5b. Cockpit "Swarm Insights" panel (P4)

The cockpit reads the swarm telemetry so you can *watch* what the desks do:

- **API:** `GET /api/v1/swarm/insights?limit=50` ([app.py](../../src/api/app.py)) to `{enabled, mode, asset_classes, dailyBudgetUnits, intervalSeconds, cycleCount, latest, cycles[]}` via [insights.py](../../src/runtime/swarm/insights.py). Safe when the swarm has never run (`cycles: []`).
- **Page:** `/swarm` in the Next.js cockpit (BFF route `app/api/swarm-insights` to the hook `useSwarmInsights` polls every approximately 5s to `SwarmInsightsPanel`). It shows the OFF/shadow posture banner, per-cycle cards, and each desk's action/queries/KG-priors/lessons/GATv2 version.

Each cycle appends one JSON line to `data/runtime/swarm/swarm.jsonl` (the `SwarmCycleReport`), structured for a future cockpit "Swarm Insights" panel and SSE surface.

## 6. Live discovery (Phase 2)

In LIVE mode and within budget, a desk hands its plan to `JobBusDiscovery` ([`discovery.py`](../../src/runtime/swarm/discovery.py)), which **does not reimplement discovery** -- it enqueues a real `pipeline`/`macro_discovery` `RunJob` onto the Academy `JobBus`, exactly like the cockpit. The existing `worker` to `executor.execute_job` to `service._start_pipeline_local` to `src.pipeline_orchestrator` then run:

- the real provider cascade (Google Places to Overpass + `CostAwareRouter`),
- the real per-asset-class specialists in the qualify path,
- **automatic** KG seed-back (`REOS_H2_KG_SEED_ON_LOAD`, default on) and write-back (`REOS_H2_KG_PERSIST`, default on),
- **automatic** `_overrides/<ISO2>.yaml` application (`load_country_pack` precedence).

The run is constrained to the desk's single asset class through `providerOverrides.perCategoryQuotas` + `quotaStrategy="strict"` -- the existing **W5 quota mechanism** (`_categories_to_emit`), bridged into the run env by `service._quota_env_from_overrides` (the one approximately 25-line seam P2 added to the existing codebase). So an industrial-land desk runs **industrial-land only**.

The swarm is therefore a **scheduler feeding the existing execution substrate**, not a parallel engine. Nothing runs until an operator sets `REOS_SWARM_ENABLED=1`, `REOS_SWARM_MODE=live`, and `REOS_SWARM_DAILY_BUDGET_UNITS>0`; the `BudgetGovernor` fences every enqueue (LIVE + budget-0 to `skipped_budget`, zero jobs submitted).

## 7. What exists vs. what's next

**Shipped (Phase 1 + 2):** the conductor loop, the `AssetClassDesk` abstraction, the industrial-land desk, KG seed-back (read) + automatic write-back (via the real run), the budget governor, the telemetry sidecar, the CLI, the live `JobBusDiscovery` executor + the single-asset-class quota seam, and a hermetic test suite.

**Shipped (Phase 3 -- Google enrichment):** an opt-in `GooglePlaceDetailsProvider` ([maps_provider.py](../../src/agentic_layer/maps_provider.py)) that, when `REOS_GOOGLE_PLACE_DETAILS_ENABLED=1`, enriches the Top-N with reviews/photos/hours/rating. A pure adapter ([place_evidence.py](../../src/agentic_layer/services/place_evidence.py)) turns reviews into evidence items and runs the specialists' **own** Tier-1 scanner -- a review citing parcel size or price becomes a `WEB_EVIDENCE_CITED` signal. Wired as a default-OFF, **non-destructive** hook (`_apply_google_place_details_enrichment`): it attaches `google_review_evidence` + the valuation signal and backfills missing contact/address fields, but never overwrites authoritative valuation. Geocoding foundation: `GeocodeResult.address_line` now captures Google `formattedAddress`, and `KGEntity` gained optional `formatted_address` + `place_id` fields for dedup.

**Shipped (Phase 4 -- cockpit):** `GET /api/v1/swarm/insights` + the `/swarm` cockpit page (panel + per-cycle cards + posture banner + empty state).

**Shipped (Phase 5 -- autonomy + learning telemetry):** the `--daemon` loop (`run_daemon`, `REOS_SWARM_INTERVAL_SECONDS`) + cron / Cloud Scheduler / systemd recipes; per-cycle **lessons ingestion** (`lessonsIngested`, `REOS_SWARM_INGEST_LESSONS`) reading operator corrections; and **GATv2 model surfacing** (`activeGatv2Version` from the registry's `latest` pointer, which live runs warm-start from).

**Shipped (A1 -- global region walk, Flow 1):** [`region_sampler.py`](../../src/runtime/swarm/region_sampler.py) tiles the planet with **Uber H3** equal-area cells, groups them by continent, filters to land (coarse bbox by default; precise via optional `global-land-mask` or the Google reverse-geocode filter), and `next_regions(n)` walks them **continent-by-continent, never repeating**, with a durable resumable visited-set. `REOS_SWARM_REGION_SOURCE=global` switches the conductor watchlist from the single anchor to these regions (each region x configured asset class). This is the "no location given -- analyse random regions across the world" core; per-region asset-class detection (A2) + dynamic expert creation (A3) build on it.

**Shipped (A2 -- region asset-class detector):** [`region_asset_class_detector.py`](../../src/runtime/swarm/region_asset_class_detector.py) ranks the asset classes that matter for a region -- a free **corpus tier** (country-adjusted `priority_weight`), an opt-in region-aware **LLM tier** (`REOS_SWARM_TYPE_DETECTION_LLM`, cached per country, surfaces asset classes *not* in the corpus), and an injectable **Places-Aggregate** seam. With `REOS_SWARM_TYPE_DETECTION=1` the conductor runs each region's detected *supported* types and records the rest in the cycle report's `unsupportedTypes` -- the work queue for A3. Types with a specialist run now; novel types (e.g. `data_center_land`, `logistics_hub` for emerging markets) await an expert.

**Shipped (A3 -- dynamic expert creation):** the platform **creates its own expert** for any detected type with no specialist. Because a specialist is data-driven, the [`ExpertFactory`](../../src/agentic_layer/specialists/dynamic_factory.py) drafts a guardrailed generated discovery-keyword pack (template tier = free; opt-in LLM tier = region-aware keywords/OSM-tags/valuation band) to `config/discovery_keywords/_generated/`, and [`GenericLandSpecialist`](../../src/agentic_layer/specialists/_generic_specialist.py) is the config-driven body that estimates valuation for it -- **no codegen, no hardcoded region/country**. `keyword_corpus` now loads `_generated/`, and `get_specialist_for` + `supported_asset_class_categories()` resolve generated experts. With `REOS_SWARM_AUTO_CREATE_EXPERTS=1` the conductor consumes the cycle's `unsupportedTypes` (capped by `REOS_SWARM_MAX_NEW_EXPERTS`), creates experts (`createdExperts`), and the **next cycle runs them** -- verified end-to-end: a region surfacing `data_center_land` to expert created to next cycle the swarm discovers it.

**Shipped (A4 -- land/country precision):** [`GoogleReverseGeocoder`](../../src/agentic_layer/services/google_geocode.py) (reverse geocode lat/lon to country ISO-2, key-gated, disk-cached one call/cell, `tls_verify` HTTP). `REOS_SWARM_LAND_FILTER=google` injects it as the sampler's land filter (offshore cells drop precisely) **and** `country_resolver` (each `Region.country_iso2` is real), so A2's per-region type detection + KG seeding use the actual country. Falls back to the offline bbox filter with no key.

**Shipped (B -- Flow-1 world map):** `GET /api/v1/swarm/candidates` ([candidate_map.py](../../src/runtime/swarm/candidate_map.py)) serves every geocoded KG entity as a GeoJSON `FeatureCollection` (+ facet `summary`), filterable by asset_class/country. The cockpit `/swarm` page is now a **tabbed surface** (`SwarmSurface` to **Map** + Insights): a clustered MapLibre world map (`SwarmMap`, lazy-loaded to stay under the route JS budget) with an asset-class legend, asset_class + country filters (server-side), and a click popup -- the operator watches the knowledge graph fill continent-by-continent. The earlier `/swarm` posture-strip bug was an operational stale-backend condition (BFF to 500 when the running backend predates the route); the panel was hardened (skeletons + an `UNAVAILABLE` state + a teaching error). A shared-`Button` `React.Fragment className` console warning (Radix `Slot` + `asChild`) was root-caused and fixed (with a regression test), clearing it across the whole cockpit.

**Flow 1 is functionally complete** (A1 walk to A2 detect to A3 create experts to A4 precise land/country to B visualize). Remaining polish:

**Other backlog:**

- **P3b** -- use `KGEntity.place_id` / `formatted_address` as an additional blocking key in `iter_entities_for_blocking`; promote the review valuation signal into the authoritative valuation tier.
- **P5+** -- push lessons into the discovery-plan *weights*; managed Cloud Run Job + Pub/Sub job bus.

## 8. Testing it yourself

All steps are **safe by default** (shadow, zero spend). Two backend test suites cover the logic:

```bash
# 1. Automated -- the swarm's own hermetic suites (no network, no spend)
.venv/bin/python -m pytest tests/test_swarm_conductor.py tests/test_swarm_daemon_insights.py \
  tests/test_place_details_enrichment.py -q

# 2. One shadow cycle -- should read real KG priors, plan, and spend nothing
REOS_SWARM_ENABLED=1 REOS_SWARM_ASSET_CLASSES="industrial_land,residential_land" python -m src.runtime.swarm --json
#   expect: action=planned, spendAllowed=false, kgPriorCount > 0

# 3. Daemon -- 3 quick cycles, then it writes 3 lines to the telemetry sidecar
REOS_SWARM_ENABLED=1 python -m src.runtime.swarm --daemon --interval-seconds 2 --max-cycles 3
wc -l data/runtime/swarm/swarm.jsonl        # to 3 (plus any prior runs)

# 4. The cockpit panel
uvicorn src.api.app:app --port 8000 &        # backend
cd frontend && npm run dev -- --port 3077    # cockpit to open http://localhost:3077/swarm
#   expect: OFF/shadow banner + the cycle cards from step 2/3 (empty state if none yet)

# 5. Provider verification (no spend -- just provider availability)
# Cascade should be [google_places, overpass]
```

To go **live** (real discovery, real Google spend): set `REOS_SWARM_ENABLED=1`, `REOS_SWARM_MODE=live`, `REOS_SWARM_DAILY_BUDGET_UNITS=200`, a `GOOGLE_PLACES_API_KEY`, and (for review evidence) `REOS_GOOGLE_PLACE_DETAILS_ENABLED=1`; start an Academy worker (`python -m src.runtime.academy.worker`) so the enqueued pipeline jobs execute. The budget governor still caps the day.

## 9. Cockpit surfaces (`/swarm`)

The cockpit reads the cross-run KG via `GET /api/v1/swarm/candidates`
([`candidate_map.py`](../../src/runtime/swarm/candidate_map.py)) and renders four tabs
([`SwarmSurface.tsx`](../../frontend/src/components/swarm/SwarmSurface.tsx)): **Map**,
**Insights**, **Mission Control**, and **Report**.

- **Enriched candidate cards** -- the map popup shows a **Google-Maps-linked name**,
  coordinates, a real **locality/region/address**, parcel area (sqm), relevance and
  confidence, contact (website/phone), a one-line assessment, and an evidence link.
- **Report tab** ([`SwarmReportPanel.tsx`](../../frontend/src/components/swarm/SwarmReportPanel.tsx))
  -- a sortable, selectable `DataTable` of every KG candidate with cascading
  **Country to Region to Asset Class** filters and **CSV export**
  ([`lib/exportCsv.ts`](../../frontend/src/lib/exportCsv.ts)) of the filtered/selected rows.

Powered by curated assessment fields on `KGEntity` (area_sqm, valuation, citation, website, phone,
evidence_url, relevance/confidence, assessment_summary, rating) filled by the cross-run
write-back ([`kg_candidate_writeback.py`](../../src/agentic_layer/services/kg_candidate_writeback.py),
`REOS_KG_CROSS_RUN_WRITEBACK`), plus a real locality/region/address from reverse geocoding
([`GoogleReverseGeocoder.resolve`](../../src/agentic_layer/services/google_geocode.py),
`REOS_KG_REVERSE_GEOCODE`). Repair the existing graph with
[`scripts/backfill_kg_enrichment.py`](../../scripts/backfill_kg_enrichment.py) (`--apply`).

## 10. Cockpit run launcher (country focus + model choice)

The operator can launch a scoped run from the `/swarm` **Map** tab -- a top control row
([`SwarmRunControl.tsx`](../../frontend/src/components/swarm/SwarmRunControl.tsx)) with two
pre-run choices; everything else on the tab (the map, the other tabs) is unchanged:

- **Country focus** -- a searchable checklist (SE-Asia first, with live discovered-count
  badges from `GET /api/v1/swarm/candidates`) backed by a curated ISO-3166 list, so
  undiscovered countries are selectable. The chosen ISO-2 codes become
  `REOS_SWARM_COUNTRY_ALLOWLIST` and the launcher forces `REOS_SWARM_LAND_FILTER=google`
  (the allowlist needs the reverse-geocoder for per-cell country).
- **Discovery model** -- a Claude | DeepSeek toggle to `REOS_LANDINTEL_LLM_PROVIDER`
  (Google Places / Brave unaffected; a missing DeepSeek key degrades back to Claude).

**Focus-aware region sizing** ([`country_geo.py`](../../src/runtime/swarm/country_geo.py)).
The global walk tiles the planet at one resolution (res-2 approximately 365 km) and keeps a cell only
if its *center* reverse-geocodes to an allowlisted country -- which fails for a country
outside the profile's `continent_order` (Australia is `oceania`, not `asia`) **and** for a
country smaller than one cell (Country C approximately 50 km). When a country focus is set and the codes
are known, the conductor instead generates cells **bounded to each country's bounding box at
a per-country resolution + search radius scaled to its size** (Country C to res-5 / approximately 15 km,
Australia to res-2 / 100 km), reverse-geocode-confirmed, grouped by continent, and injected
into the `RegionSampler`. The walk order is derived from the cells actually produced. This
makes any country (incl. city-states) yield regions, and bounds geocoding to the focus set
instead of the whole globe.

Start is confirmed (a live run spends) and disabled while a run is active; Stop halts the
daemon + worker. The three BFF routes
(`frontend/src/app/api/swarm-{run,stop,run-status}`) proxy FastAPI:

| Route | Service | Purpose |
|---|---|---|
| `POST /api/v1/swarm/run` | [`swarm_service.start_swarm_run`](../../src/api/swarm_service.py) | Compose env (`load_profile("se_asia_full")` + country/provider/mode/hours overrides via `_shared_env`), reset the region visited-set, spawn the daemon + worker detached, write `logs/swarm.pid` + `logs/worker.pids` |
| `POST /api/v1/swarm/stop` | `swarm_service.stop_swarm_run` | SIGTERM the daemon + worker by PID; budget + KG persist |
| `GET /api/v1/swarm/run-status` | `swarm_service.swarm_run_status` | Daemon/worker liveness + latest cycle posture |

The spawned processes read the composed env via `SwarmConfig.from_env()` / the LLM-client
factory, so the UI choices fully determine the run. PID files mirror
[`scripts/run_live_12h.sh`](../../scripts/run_live_12h.sh) /
[`scripts/stop_live.sh`](../../scripts/stop_live.sh), so the cockpit and CLI agree.

## 11. Cost levers + parallel-run safety

Swarm profiles enable six cost levers (approximately 40-55% recovery, no functionality loss) -- full
table in [API and Provider Strategy section 6](../operations/api-strategy.md). The load-bearing
parallel-run fixes live here:

- **Atomic budget** -- `BudgetGovernor.try_spend` ([`budget.py`](../../src/runtime/swarm/budget.py))
  gates **and** records under one lock; the desk's live spend routes through it, so
  concurrent desks can't both pass `can_spend` then overrun the daily ceiling.
- **Region visited-set lock** -- `RegionSampler` ([`region_sampler.py`](../../src/runtime/swarm/region_sampler.py))
  serialises the check-add-persist cycle, so concurrent regions never hand out the same cell.
- **Allowlist guard** -- `SwarmConfig.from_env` errors at startup if
  `REOS_SWARM_COUNTRY_ALLOWLIST` is set without `REOS_SWARM_LAND_FILTER=google` (it would
  otherwise silently no-op and walk the whole continent).

## See Also

- Specialists and Enrichers -- the per-asset-class valuation brains each desk binds.
- [Knowledge Graph](knowledge-graph.md) -- the cross-run KG the desks seed from.
- [SpatialIntelligenceWorkflow](spatial-intelligence-workflow.md) -- the per-run orchestrator a live desk will drive.
- [API and Provider Strategy](../operations/api-strategy.md) -- Google Cloud expansion (Place Details / Geocoding) + section 6 cost levers.
- LandIntel Discovery (docs-vault record, 2026-07-13) -- the discovery subsystem each desk invokes.
- [Land Valuation](land-valuation.md) -- the valuation models applied per discovered parcel.
