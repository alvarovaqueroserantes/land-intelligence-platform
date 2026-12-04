# API & Provider Strategy

**Last Updated:** 2026-07-06
**Audience:** operators and engineers wiring or budgeting external APIs.
**Platform:** Platform LandIntel — Real Estate Spatial Intelligence.
**Source files:** `.env.example`, `src/agentic_layer/agents/catalyst_scout.py`, `src/agentic_layer/agents/market_sweep.py`, `src/agentic_layer/agents/geo_audit_vision.py`, `src/agentic_layer/agents/relational_kg_graft.py`, `src/agentic_layer/claude_provider.py`, `src/runtime/circuit_breaker.py`, `scripts/preflight_check.py`.

> **TL;DR** — Claude is the primary LLM (7 task-scoped model roles). **Google Places (New) is the primary spatial discovery provider** for Stage 2 void detection; **Google Elevation + Routes** are the core Stage 4 physical-viability signals. **Brave Search** crawls government portals (Stage 1) and property listing aggregators (Stage 3). **Neo4j AuraDB** is the production land Knowledge Graph backend (Stage 5). DeepSeek is the recommended cheap-extraction tier for Stages 1 and 3 — it cuts LLM cost by ~40–55% with no quality loss on bulk filtering.

---

## 1. Provider Inventory

### 1.1 LLM Providers

| Provider | Role | Env Key(s) | Required? | Pipeline Stage(s) |
|---|---|---|---|---|
| **Anthropic Claude** | Primary LLM: extraction, qualification, Tribunal, VLM | `CLAUDE_API_KEY` + `REOS_CLAUDE_{MODEL,REASONING,SUPERVISOR,DEBATE,VLM,NARRATIVE,UTILITY,FAST}_MODEL` | **Yes** (fail-closed) | 1, 2, 3, 4, 5 |
| **DeepSeek** | Cheap extraction tier (Stage 1 anchor extraction, Stage 3 bulk listing filter) | `DEEPSEEK_API_KEY`, `REOS_DEEPSEEK_MODEL`, `REOS_DEEPSEEK_BASE_URL` | No (recommended) | 1, 3 |
| **OpenAI** | LLM fallback when Claude is unreachable | `OPENAI_API_KEY`, `REOS_LLM_FALLBACK_ENABLED` | No | All (fallback only) |

**Model cascade (cheap → premium):** DeepSeek V3/chat processes bulk noisy pages at fractional cost; only when DeepSeek identifies a spatial match (void intersection, anchor geocode) does the request escalate to Claude Sonnet/Opus for hard-data extraction. Missing `DEEPSEEK_API_KEY` degrades gracefully to Claude with a log warning. Controlled by `REOS_MODEL_ROUTER=1` + `REOS_LANDINTEL_LLM_PROVIDER=deepseek`.

### 1.2 Spatial / Discovery Providers

| Provider | Role | Env Key(s) | Required? | Pipeline Stage(s) |
|---|---|---|---|---|
| **Google Places (New)** | Urban density sweep → void detection | `GOOGLE_PLACES_API_KEY` or `GOOGLE_MAPS_API_KEY` | **Yes (BAU)** | 2 |
| **Google Elevation API** | Terrain gradient → slope discard (>30% earthworks kill ROI) | `GOOGLE_PLACES_API_KEY` (same key), `REOS_GOOGLE_ELEVATION_ENABLED` | Recommended | 4 |
| **Google Routes / Distance Matrix** | Real drive-time parcel → nearest motorway/port (primary value driver) | `GOOGLE_PLACES_API_KEY` (same key), `REOS_GOOGLE_ROUTES_ENABLED` | Recommended | 4 |
| **Google Geocoding API** | lat/lon ↔ address canonicalisation; land-filter reverse-geocoding | `GOOGLE_GEOCODING_API_KEY` (falls back to `GOOGLE_PLACES_API_KEY`) | Recommended | 1, 5 |
| **Google Place Details** | Reviews → Tier-1 evidence, photos, hours, rating on Top-N parcels | `GOOGLE_PLACES_API_KEY`, `REOS_GOOGLE_PLACE_DETAILS_ENABLED` | No (opt-in) | 2, 3 |
| **Google Address Validation** | Canonical `formattedAddress` → KG dedup blocking key | `GOOGLE_PLACES_API_KEY`, `REOS_GOOGLE_ADDRESS_VALIDATION_ENABLED` | No (opt-in) | 5 |
| **Google Air Quality API** | Ambient AQI → KG ESG enrichment | `GOOGLE_PLACES_API_KEY`, `REOS_GOOGLE_AIR_QUALITY_ENABLED` | No (opt-in) | 5 |
| **Google Solar API** | Rooftop solar potential → KG ESG optionality | `GOOGLE_PLACES_API_KEY`, `REOS_GOOGLE_SOLAR_ENABLED` | No (opt-in) | 5 |
| **Overpass / OpenStreetMap** | Free road network + land-use safety net | `REOS_OVERPASS_DIRECT_ENDPOINT` | Yes (zero-cost) | 2 |

All Google APIs above activate on the **same `GOOGLE_PLACES_API_KEY`** via a single Google Cloud Console toggle per API. Dedicated per-service keys (`GOOGLE_ELEVATION_API_KEY`, `GOOGLE_ROUTES_API_KEY`, etc.) are optional overrides.

### 1.3 Web Evidence Providers

| Provider | Role | Env Key(s) | Required? | Pipeline Stage(s) |
|---|---|---|---|---|
| **Brave Search** | Government portal + financial news crawl; property listing aggregator sweep | `BRAVE_SEARCH_API_KEY` | **Yes (BAU)** | 1, 3 |
| **Tavily** | AI-native research API; fallback/enrichment for Stage 1 + 3 | `REOS_TAVILY_API_KEY` | Recommended | 1, 3 |

Brave is primary for web evidence. Tavily (`REOS_TAVILY_API_KEY`) is read by `CatalystScoutAgent` and `MarketSweepAgent` as a secondary source. Both agents also accept the bare `TAVILY_API_KEY` env name. DuckDuckGo (DDGS) is the zero-cost last-resort fallback.

### 1.4 Satellite / Geospatial

| Provider | Role | Env Key(s) | Required? | Pipeline Stage(s) |
|---|---|---|---|---|
| **Copernicus / Sentinel-2** | Optical satellite imagery for Claude Vision VLM prompt (flood, settlement, HV line) | `REOS_FACILITY_VERIFIER_VISUAL=1`, `REOS_SENTINEL_CACHE_DIR` | Recommended | 4 |
| **Sentinel-1 SAR** | Radar-based flood detection (temporal compositing) | `REOS_SAR_VERIFIER_ENABLED=1`, `REOS_SAR_TEMPORAL_WINDOW_DAYS` | No (opt-in) | 4 |

Sentinel data is accessed via the Copernicus Open Access Hub (free registration). Cassette mode (`REOS_SENTINEL_CASSETTE_DIR`) provides deterministic replay for CI without network access.

### 1.5 Graph + Persistence

| Provider | Role | Env Key(s) | Required? | Pipeline Stage(s) |
|---|---|---|---|---|
| **Neo4j Aura** | Production land KG: parcels, catalysts, owners, zoning, edges | `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `NEO4J_DATABASE`, `REOS_KG_STORE=neo4j` | **Yes (for swarm)** | 5 |
| **Universal Resolvers** (Wikidata / OpenCorporates / GLEIF / ROR) | Cross-run company identity resolution; owner-network edges | `REOS_USE_UNIVERSAL_IDS=1`, `REOS_UNIVERSAL_IDS_CACHE_TTL_DAYS` | No (opt-in) | 5 |
| **PostgreSQL + pgvector** | Alternative KG / vector store / agentic memory | `REOS_POSTGRES_DSN`, `REOS_PGVECTOR_DSN`, `REOS_KG_STORE=postgres`, `REOS_VECTOR_STORE=pgvector` | No (JSON/FAISS default) | 5 |
| **FAISS** | Local vector store for RAG (default) | `REOS_VECTOR_STORE=faiss` | Default for RAG | All |
| **Redis** | Distributed Academy job bus (parallel workers) | `REOS_REDIS_URL`, `REOS_ACADEMY_BUS=redis` | No | Swarm only |
| **HuggingFace Hub** | Embedding model download (RAG) | `HF_TOKEN`, `REOS_EMBEDDING_MODEL` | No (cached) | All RAG paths |

### 1.6 Commercial Land Data Integrations (Roadmap — not yet wired)

These integrations are planned but not yet implemented in `src/`, and no code reads a key for them. `.env.example` carries commented-out key placeholders for each so operators can provision API access ahead of implementation.

| Provider | Data | Notes |
|---|---|---|
| **PropertyGuru** (via PropAPIS / Apify) | MY/SG/TH/VN/ID land listings | Stage 3 direct integration; currently accessed via Brave/Tavily scraping. PropAPIS: https://propapis.com/platforms/asia-pacific/propertyguru-my |
| **Zoneomics** | Zoning classifications (current + proposed) | Stage 3 zoning data enrichment. https://www.zoneomics.com/ |
| **Regrid** | Parcel boundaries, owner, assessed value (US/CA) | Stage 5 parcel entity enrichment for Western markets. https://regrid.com/ |

---

## 2. LandIntel 5-Stage Discovery Cascade

```
Stage 1 — Macro-Scout (CatalystScoutAgent)
  Brave/Tavily → gov portals + financial news
  DeepSeek V3 → cheap anchor extraction (HSR/highway/port/DC/SEZ/industrial park)
  Google Geocoding → lat/lon + H3(res 9) → CatalystAnchor[]

Stage 2 — Topological Void Detection
  Google Places → urban density sweep around each anchor
  OSM / Overpass → road/infrastructure graph (free fallback)
  src/topology/ (TDA — persistent homology) → VoidPolygon[] ranked by SNR

Stage 3 — Market Web Sweep (MarketSweepAgent)
  Brave / Tavily → PropertyGuru / iProperty / Lelong scrape
  DeepSeek → bulk noisy-page filter (thousands of listings)
  Claude Sonnet → hard-data extraction for void-intersecting listings
  Output: LandCandidate[] (price/sqm, zoning, owner, restrictions, area)

Stage 4 — Multimodal Geo-Audit (GeoAuditVisionAgent)
  Google Elevation API → slope % → HARD DROP if >30%
  Google Routes / Distance-Matrix → drive-time to nearest motorway/port
  Sentinel-2 optical + Sentinel-1 SAR → Claude Vision VLM prompt:
    (1) flooded/swamp? (2) illegal settlements? (3) HV lines crossing?
  Output: physical viability rating + accessibility metrics on each parcel

Stage 5 — Entity Resolution → Neo4j (RelationalKGGraft)
  UUID5 deterministic MERGE → parcels / catalysts / owners / zoning districts
  OWNS / ANCHORED_BY / NEAR / WITHIN / REZONING_CANDIDATE_OF edges
  Owner-network connected components (same company across plots)
  Rezoning flag: agriculture-zoned <500m from newly rezoned industrial
```

**OSRM** is used for routing distance estimates when Google Routes is unavailable (embedded, TTL-based cache, `REOS_ROAD_NETWORK_REFRESH_DAYS`).

---

## 3. Google Cloud Expansion Roadmap

All APIs enable on the **existing `GOOGLE_PLACES_API_KEY`** via a single Cloud Console toggle. Prioritised by ROI for this platform:

| Google API | Stage need | Hook point | Status |
|---|---|---|---|
| **Places (New)** | Stage 2 density sweep | `maps_provider_router.py::candidate_chain` | Live (primary) |
| **Elevation API** | Stage 4 slope discard | `google_apis.GoogleElevationProvider` → `GeoAuditVisionAgent` | Shipped + wired (`REOS_GOOGLE_ELEVATION_ENABLED`) |
| **Routes API** | Stage 4 drive-time to motorway/port | `google_apis.GoogleRoutesProvider` → `GeoAuditVisionAgent` | Shipped + wired (`REOS_GOOGLE_ROUTES_ENABLED`) |
| **Geocoding API** | Stage 1 anchor geocoding; Stage 5 land filter | `google_geocode.GoogleReverseGeocoder` | Shipped + wired (`REOS_SWARM_LAND_FILTER=google`) |
| **Place Details** | Stage 2/3 review → Tier-1 evidence | `GooglePlaceDetailsProvider` | Opt-in (`REOS_GOOGLE_PLACE_DETAILS_ENABLED`) |
| **Address Validation** | Stage 5 KG dedup blocking key | `GoogleGeoEnricher` | Opt-in (`REOS_GOOGLE_ADDRESS_VALIDATION_ENABLED`) |
| **Air Quality** | Stage 5 ESG enrichment | `GoogleGeoEnricher` | Opt-in (`REOS_GOOGLE_AIR_QUALITY_ENABLED`) |
| **Solar API** | Stage 5 ESG optionality | `GoogleGeoEnricher` | Opt-in (`REOS_GOOGLE_SOLAR_ENABLED`) |

---

## 4. Quotas, Rate Limits, Caching, Circuit Breakers

- **Circuit breakers:** `src/runtime/circuit_breaker.py` aborts the discovery pipeline if any provider exceeds `REOS_CIRCUIT_BREAKER_MAX_PROVIDER_FAILURE_RATE` (default 0.5) or RAG defaults exceed the cap. Per-role LLM breaker: `llm_circuit_breaker.py`. Escape hatch: `REOS_CIRCUIT_BREAKER_DISABLE=1` (flags outputs).
- **Rate limits / backoff:** Overpass 1 req/s + exponential backoff + mirror pool; Google Places `REOS_GOOGLE_PLACES_TIMEOUT_SECONDS` + 429 → breaker; Brave timeout → DDGS fallback.
- **Caching:** content-addressed stage cache (`REOS_CACHE_POLICY=reuse|refresh|off`); Overpass graph + last-good mirror; FAISS index; 7-day universal-ID cache; Sentinel-2 tile cache (`REOS_SENTINEL_CACHE_TTL_DAYS`).
- **Per-stage budget envelopes:** each Stage agent enforces an independent daily USD ceiling (`REOS_CATALYST_DAILY_BUDGET_USD`, `REOS_TOPOLOGY_DAILY_BUDGET_USD`, `REOS_MARKETSWEEP_DAILY_BUDGET_USD`, `REOS_GEOAUDIT_DAILY_BUDGET_USD`). The swarm's top-level kill-switch is `REOS_SWARM_DAILY_USD_CEILING`.
- **Preflight canary:** `scripts/preflight_check.py` (`make preflight`) fires canary queries against Google Places + Neo4j + Brave before any live sweep starts.

---

## 5. Cost Optimisation (Swarm Runs)

Six env-gated levers recover ~40–55% of run cost with no functionality loss. All default off globally; the SE-Asia swarm profiles enable the recommended subset.

| # | Lever | Flag (default) | Mechanism |
|---|---|---|---|
| 1 | Regional market-intel cache | `REOS_LANDINTEL_MARKET_INTEL_CACHE` (`1`) | Cross-process disk cache keyed by (locality, country); ~6× fewer Sonnet extraction calls per region |
| 2 | Drop 75/100 km tiers | `REOS_LANDINTEL_TIER_SCHEDULE_KM` (`""`→25,50,75) | Set `25,50` → ~⅓ fewer Google Places calls |
| 3 | Prompt caching | `REOS_ANTHROPIC_PROMPT_CACHE_BETA` (`0`) | Anthropic ephemeral cache; machinery present in `claude_provider.py` |
| 4 | Brave Top-N + dedupe | `REOS_LANDINTEL_WEB_EVIDENCE_TOP_N` (`0`=all), `REOS_LANDINTEL_WEB_EVIDENCE_CACHE` (`1`) | Paid web evidence only for Top-N; in-process TTL cache dedupes identical Brave queries |
| 5 | Reasoning-model knob | `REOS_LANDINTEL_REASONING_MODEL` (`""`) | Override market-intel reasoning model; Lever 1 cuts its frequency ~6× |
| 6 | DeepSeek provider switch | `REOS_LANDINTEL_LLM_PROVIDER` (`claude`) | Route Stage 1/3 LLM tiers to DeepSeek; missing key degrades gracefully to Claude. Google/Brave unaffected |

**Reference run (SE-Asia, 6 h):** ~$40 Claude (Sonnet $26 + Haiku $14, 0% cached), €299.77 gross Google, 14,432 Brave calls. Applying Levers 1–6 targets ~$22–$24 Claude + significant Google reduction on tighter tier schedules.

---

## 6. Concurrency Safety

`RegionSampler` serialises the visited-set read-modify-persist cycle and `BudgetGovernor.try_spend` is an atomic check-and-record under lock, so `REOS_SWARM_REGION_CONCURRENCY` / `REOS_SWARM_DESK_CONCURRENCY` > 1 cannot double-hand a region or overrun the daily ceiling. `SwarmConfig.from_env` errors at startup if `REOS_SWARM_COUNTRY_ALLOWLIST` is set without `REOS_SWARM_LAND_FILTER=google` (the allowlist silently no-ops otherwise and the full continent is walked).

---

## 7. Minimum Keys to Run (Quickstart)

To execute a shadow (zero-spend) discovery sweep over SE Asia:

```bash
# .env — fill at minimum:
CLAUDE_API_KEY="change-me"
GOOGLE_PLACES_API_KEY="change-me"
BRAVE_SEARCH_API_KEY="change-me"
NEO4J_URI="neo4j+s://xxxx.databases.neo4j.io"
NEO4J_USERNAME="neo4j"
NEO4J_PASSWORD="change-me"
REOS_KG_STORE="neo4j"
REOS_ENV="development"

# Then:
make preflight                              # validate all live API keys
make kg-neo4j-import APPLY=1               # seed KG into AuraDB
SWARM_PROFILE=se_asia make swarm-run       # SHADOW dry-run (zero spend)

# For a live budget-capped run:
REOS_SWARM_MODE=live REOS_SWARM_DAILY_USD_CEILING=25 make swarm-run ARGS=--daemon
```

Add `DEEPSEEK_API_KEY` + `REOS_LANDINTEL_LLM_PROVIDER=deepseek` for the ~40% LLM cost reduction. Add `REOS_TAVILY_API_KEY` for richer Stage 1/3 web evidence. Enable `REOS_FACILITY_VERIFIER_VISUAL=1` for full Stage 4 satellite verification.

---

## 8. Known Gaps

The full list as of 2026-07-17 is in the Production Readiness & Cut Line record (docs-vault). API-related items:

- No per-call LLM token/cost telemetry (D-021) — spend is not observable at the sub-call level before scaling.
- MCP rate limiting is in-process and unbounded (D-008).
- PropertyGuru, Zoneomics, and Regrid are documented as roadmap integrations but are not yet wired in `src/` — Stage 3 relies on Brave/Tavily scraping for listing discovery.

---

## See Also

- [docs/operations/environment-variables.md](environment-variables.md) — full env reference.
- Production Readiness & Cut Line (docs-vault record, 2026-07-17) — readiness + API risks.
- [docs/technical/swarm-multiagent-architecture.md](../technical/swarm-multiagent-architecture.md) — Flow-1 multi-agent build (M1-M8).
- [docs/operations/swarm-runbook.md](swarm-runbook.md) — keys → preflight → shadow → live.

**External references (research grounding):**
- Google Maps Platform Real Estate: https://mapsplatform.google.com/solutions/real-estate/
- Copernicus/Sentinel Open Access: https://browser.dataspace.copernicus.eu/
- PropAPIS PropertyGuru: https://propapis.com/platforms/asia-pacific/propertyguru-my
- Zoneomics Zoning API: https://www.zoneomics.com/
- Regrid Parcel Data: https://regrid.com/
- TDA for GIS (IJGIS 2023): https://doi.org/10.1080/13658816.2022.2155654
- Sentinel-1/2 flood + slope detection (MDPI Water 2024): https://doi.org/10.3390/w16010001
