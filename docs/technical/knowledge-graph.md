# Cross-Run Knowledge Graph

**Last Updated:** 2026-07-13
**Source files:** [src/agentic_layer/schemas/knowledge_graph.py](../../src/agentic_layer/schemas/knowledge_graph.py), [src/agentic_layer/services/kg_store.py](../../src/agentic_layer/services/kg_store.py), [src/agentic_layer/services/kg_store_postgres.py](../../src/agentic_layer/services/kg_store_postgres.py), [src/agentic_layer/services/kg_store_neo4j.py](../../src/agentic_layer/services/kg_store_neo4j.py), [src/agentic_layer/services/kg_candidate_writeback.py](../../src/agentic_layer/services/kg_candidate_writeback.py), [src/agentic_layer/services/entity_resolution.py](../../src/agentic_layer/services/entity_resolution.py), [src/agentic_layer/services/entity_resolver.py](../../src/agentic_layer/services/entity_resolver.py), [src/agentic_layer/services/tiered_entity_resolution.py](../../src/agentic_layer/services/tiered_entity_resolution.py), [src/agentic_layer/services/universal_entity_resolver.py](../../src/agentic_layer/services/universal_entity_resolver.py), [src/agentic_layer/services/graphrag_extractor.py](../../src/agentic_layer/services/graphrag_extractor.py), [scripts/kg_visualize.py](../../scripts/kg_visualize.py), [scripts/migrate_kg_to_neo4j.py](../../scripts/migrate_kg_to_neo4j.py).

The cross-run KG models a real-estate market graph with 5 Platform node types (parcel, catalyst, zoning_district, owner_company, road_junction). It uses deterministic UUID5 entity identity, 5-level entity resolution, three interchangeable storage backends, and GraphRAG triplet extraction.

## Neo4j backend (production graph backbone)

- **Neo4j backend** -- `Neo4jKGStore` (`kg_store_neo4j.py`) is the **production graph backbone for the Autonomous Swarm**. It is selected in one of two ways: (1) explicitly via `REOS_KG_STORE=neo4j`, or (2) **automatically** — `resolve_kg_backend()` in `kg_store.py` auto-upgrades from JSON to Neo4j whenever `NEO4J_URI`, `NEO4J_USERNAME` (or `NEO4J_USER`), and `NEO4J_PASSWORD` are all present in the environment, even if `REOS_KG_STORE` is unset or set to `json`. A startup log line confirms the upgrade: `"KG store: Neo4j credentials detected — auto-upgrading from json to neo4j."` The database defaults to `"neo4j"` and can be overridden with `NEO4J_DATABASE`. AuraDB uses a `neo4j+s://` URI; TLS is managed by the official driver. When Neo4j is unreachable, `is_ready()` returns `False` and the factory falls back to the JSON store, keeping the offline default green. Schema: `(:Entity {entity_id UNIQUE, ...all KGEntity fields..., location POINT, name_prefix blocking index})` and `(:Entity)-[:<PREDICATE> {edge_id, confidence, evidence_run_refs, last_observed_at}]->(:Entity)`. Same UUID5 MERGE semantics as JSON/Postgres. Concurrent Region Planner writes are safe: `MERGE` takes a node-level lock. Migrate with `python scripts/migrate_kg_to_neo4j.py [--apply]` (`make kg-neo4j-import`).
- **Cross-run candidate writeback** -- `kg_candidate_writeback.py` upserts approved candidates into the persistent KG after the Approval Gate (`REOS_KG_CROSS_RUN_WRITEBACK`, default off; on for swarm profiles). Re-discovering a parcel MERGEs onto the existing node by deterministic UUID5 -- the KG grows by *distinct* parcels, not by run count. Optional reverse-geocode (`REOS_KG_REVERSE_GEOCODE`) fills locality/region/address from lat/lon. Fire-and-forget: failures are logged, never break the run.
- **New KGEntity fields** -- cockpit/report assessment (`estimated_size_sqm`, `asking_price_per_sqm`, `valuation_citation`, `assessment_summary`, `development_potential_score`, `catalyst_proximity_score`, `confidence_score`, `website`, `phone`, `evidence_url`, `rating`, `reviews_count`); geocoding canonicalisation (`formatted_address`, `place_id`); Google geo-context (`elevation_m`, `air_quality_aqi`, `solar_yearly_kwh`, `validated_address`).
- **Storage backend factory** -- `REOS_KG_STORE` in `json` (default) | `postgres` | `neo4j`; all three honour the same merge contract. See [Postgres Everywhere](../operations/postgres-everywhere.md) and [Swarm Runbook](../operations/swarm-runbook.md).

## Universal entity IDs

- **Universal entity IDs** -- every KG entity now carries an optional `UniversalIdSet { qid, lei, opencorporates_id, ror_id }` produced by the cascade in [universal_entity_resolver.py](../../src/agentic_layer/services/universal_entity_resolver.py).
- **ISIC codes** -- every entity now carries an optional `isic_code` (Rev. 4) resolved via [isic_resolver.py](../../src/agentic_layer/services/isic_resolver.py). The Country Bootstrap Agent uses ISIC to look up sub-trees per asset class when drafting a new country pack.
- **Cross-country clustering** -- owner companies that appear in multiple countries (Peer C, Peer M, Peer N, Peer O) collapse onto one Wikidata Q-number across runs. The operator-dossier builder uses this for cross-country aggregation.

## What the KG models

The cross-run KG represents the *land market that LandIntel has discovered so far*. Nodes are real-world entities; edges are observed relationships. Both accumulate evidence across runs.

**Platform node types (5)**

| Type | Examples | Cardinality |
|---|---|---|
| `parcel` | "Example Site Industrial Plot 42", "Taman Example Estate Phase 3" | High (hundreds per region) |
| `catalyst` | "Region A Example Town-Country C RTS Link", "Example Town SEZ" | Low (tens per region) |
| `zoning_district` | "Example Site Industrial Zone", "Region A Example Town CBD" | Low (dozens per region) |
| `owner_company` | "Peer C Property Berhad", "Peer N" | Medium (dozens per country) |
| `road_junction` | "Example Site Interchange (NSE Exit 253)" | Medium (major junctions only) |

**Edge predicates (sample)**

| Predicate | Source -> Target | Meaning |
|---|---|---|
| `zones_as` | `zoning_district -> parcel` | The district's zoning applies to this parcel |
| `catalyses` | `catalyst -> parcel` | The catalyst impacts this parcel's value |
| `owns` | `owner_company -> parcel` | The company holds title to this parcel |
| `co_located_with` | `parcel <-> parcel` | Adjacent or nearby parcels |
| `competes_with` | `owner_company <-> owner_company` | Competing for land in the same district |
| `connects_to` | `road_junction <-> road_junction` | Road network connection (major arteries) |

The full predicate dictionary lives in [schemas/provenance.py](../../src/agentic_layer/schemas/provenance.py) (`GRAPHRAG_PREDICATES`).

## Deterministic entity identity

Every entity has a stable, deterministic ID:

```python
entity_id = uuid5(
    namespace=KG_NAMESPACE,
    name=f"{country_iso2.upper()}::{normalize_canonical_name(canonical_name)}"
)
```

`normalize_canonical_name` strips legal suffixes (Berhad, Ltd, Ltd, Inc, LLC, Corp, ...), lowercases, and collapses whitespace. So `"Peer C Property Berhad"`, `"Peer C Property"`, and `"PEER C PROPERTY  Berhad"` all collapse to the same `entity_id` -- **without a central registry**.

Edges follow the same pattern:

```python
edge_id = uuid5(KG_NAMESPACE, f"{subject_id}::{predicate}::{object_id}")
```

This guarantees idempotency: re-observing the same `(subject, predicate, object)` triple just bumps `last_observed_at` and appends to `evidence_run_refs`.

## Three-tier cross-portal dedup

Before candidates enter the KG resolver, `entity_resolution.py` deduplicates parcels that have been discovered from multiple portals within the same sweep. This is a distinct layer from the within-KG five-level resolver below: it operates on the raw candidate list immediately after discovery, collapsing duplicates so only a clean, deduplicated set reaches the KG.

**Source:** [src/agentic_layer/services/entity_resolution.py](../../src/agentic_layer/services/entity_resolution.py) (`resolve_duplicates(candidates, country_iso2, asset_class)`)

**How it works:**

Candidates are first grouped by `(country_iso2, asset_class)`. Within each group the three tiers run in order:

| Tier | Mechanism | Threshold | Cost |
|---|---|---|---|
| 1 — Deterministic | UUID5 identity — same country + H3 cell + lot_id yields the same `entity_id` upstream; duplicates are blocked before they reach this service | O(1), sub-ms | Free |
| 2 — Probabilistic | Levenshtein name similarity + haversine coordinate proximity | name_sim > 0.7 AND coord_sim > 0.5 (or both entries lack coordinates); max 50 pairwise comparisons per group | Cheap, no LLM |
| 3 — Deep LLM | Haiku-class LLM asked: "Are these the same land parcel?" — compares title and description text | LLM confidence > 0.7; max 5 pairs per remaining candidate | ~$0.001/call |

**Coordinate proximity formula:** `coord_sim = max(0, 1 - distance_km / 5.0)` — two parcels 5 km or more apart score 0.

**Merger outcome:** When two candidates match, the first (surviving) entry absorbs the second.

- `source_ids` — union of both sets
- `evidence_url` — both URLs collected in `merged_evidence_urls`
- Structured fields (`price_per_sqm`, `area_sqm`, `current_zoning_type`, `owner_name`, `total_asking_price`, `currency`, `latitude`, `longitude`) — non-null wins
- The survivor is marked `entity_resolution = "merged"` and carries a `merged_from` list

**Related flags (broader resolution framework):** The complementary `tiered_entity_resolution.py` service (used within the KG resolver and the `RelationalKGGraftAgent`) is gated by `REOS_TIERED_ENTITY_RESOLUTION=1` (default ON) and `REOS_DEEP_ENTITY_RESOLUTION=0` (default OFF). LLM-based KG-level resolution in `relational_kg_graft.py` is gated by `REOS_LLM_ENTITY_RESOLUTION=1` (default ON).

## Five-level entity resolution

After the cross-portal dedup pass above, each deduplicated candidate is matched against existing KG entities by the [entity_resolver](../../src/agentic_layer/services/entity_resolver.py), which walks five levels in order:

| Level | Mechanism | Notes |
|---|---|---|
| 0 -- Override | Operator mapping via `POST /api/v1/land-intel/entity-override` | Highest priority; survives all algorithms |
| 1 -- Deterministic | UUID5 match on `(country_iso2, normalised_name)` | O(1); catches exact and near-exact names |
| 2 -- Embedding cosine | sentence-transformer similarity >= 0.85 within the same `(country, asset_class)` block | First-two-token prefix prefilter to cut search space |
| 3 -- LLM disambiguation | Haiku-class LLM resolves remaining ambiguity | Bounded by `REOS_LANDINTEL_LLM_SCORE_LIMIT` |
| 4 -- Fresh | New entity created with the supplied `(country, canonical_name)` | Default outcome for new discoveries |

Each resolution level emits a telemetry event so operators can see *why* a candidate was merged with an existing entity (or kept fresh). The audit trail lives in the entity's `aliases` and `source_ids` fields.

## Operator override surface

Operators correct mismatches via three endpoints:

- `POST /api/v1/land-intel/entity-override` -- upsert a mapping `(country_iso2, raw_name) -> canonical_entity_id`.
- `GET /api/v1/land-intel/entity-overrides` -- list current overrides.
- `DELETE /api/v1/land-intel/entity-override` -- remove a mapping.

Overrides take effect on the next LandIntel sweep.

## Operator-grade metadata

Beyond `canonical_name` / `country_iso2`, every entity carries operator-grade metadata:

```text
industry_code        e.g. "68100"  -- ISIC Rev. 4
industry_label       e.g. "Real estate activities with own property"
latitude, longitude
address_line, locality, region
estimated_size_sqm   buildable area (when verified)
asking_price_per_sqm asking price (when extracted)
zoning_category      industrial | residential | commercial | agricultural | mixed_use | transit_oriented
source_ids           list of evidence source identifiers
```

This makes the KG directly consumable for downstream portfolio and market-research workflows without re-joining external data.

## Provenance

Every entity tracks `first_seen_run_ref` and `last_seen_run_ref`. Every edge tracks an `evidence_run_refs` array. Re-observing an edge in a new run appends to that array and bumps `last_observed_at`. So:

- "How confident are we in this relationship?" -> count `evidence_run_refs`.
- "When did we last see this entity?" -> `last_seen_run_ref`.
- "What runs contributed to this part of the graph?" -> join `evidence_run_refs` across edges.

## Storage backends

Three interchangeable backends behind the `KGStoreInterface` Protocol (`kg_store.py`), selected by `REOS_KG_STORE` via `get_default_kg_store()`. Each falls back to JSON when its credentials are absent, so the offline default path always works:

- `KGStore` (JSON file at `cache/kg_store/v1.json`) -- default; PoC / single-analyst.
- `PostgresKGStore` (multi-tenant) -- opt-in via `REOS_KG_STORE=postgres` (+ `REOS_POSTGRES_DSN`).
- `Neo4jKGStore` (native graph DB) -- opt-in via `REOS_KG_STORE=neo4j` (+ `NEO4J_URI`/`NEO4J_USERNAME`/`NEO4J_PASSWORD`). The recommended backbone for the autonomous swarm: `MERGE` gives lock-per-node concurrent writes for the parallel Region Planners, first-class relationship queries for cross-run hints, and a native visual surface (Neo4j Browser/Bloom). Managed cloud = Neo4j AuraDB (`neo4j+s://...` URI; TLS in the scheme). Entities map to `(:Entity {entity_id UNIQUE, ...})` nodes; the predicates become typed relationships carrying `{edge_id, confidence, evidence_run_refs}`. Source: [src/agentic_layer/services/kg_store_neo4j.py](../../src/agentic_layer/services/kg_store_neo4j.py).

Migrate the JSON KG into Neo4j with `python scripts/migrate_kg_to_neo4j.py --apply` (dry-run by default; idempotent `MERGE`; `make kg-neo4j-import [APPLY=1]`).

Tenancy keys (`REOS_TENANT_ID`, `REOS_WORKSPACE_ID`, `REOS_PROJECT_ID`) scope every Postgres row.

## KG Read API (cockpit Graph tab)

`src/api/kg_service.py` exposes two read-only FastAPI endpoints that turn the persistent KG into the payloads the cockpit Graph tab consumes. Both are safe on an empty KG (return empty collections). Authentication: `RBAC_ANALYST`.

**`GET /api/v1/kg/graph`** -- returns `{nodes, links, total, truncated}`:

- `nodes` -- one entry per entity: `id`, `label`, `assetClass`, `country`, `region`, `locality`, `entityType`, `degree`, `lat/lon`, `relevance`, `confidence`, `industryLabel`, `estimatedSizeSqm`, `askingPricePerSqm`, `zoningCategory`, `firstSeenRun`, `lastSeenRun`. (`region`/`locality` let the cockpit cluster + draw hull territories by region.)
- `links` -- one entry per edge in the filtered + capped set: `source`, `target`, `predicate`, `confidence`, `evidenceRunRefs`.
- `total` -- `{nodes, edges, matchedNodes}` where `nodes`/`edges` are the full store counts and `matchedNodes` is the pre-cap filter count.
- `truncated` -- true when the filter matched more nodes than `limit`; nodes are ranked by degree before truncation so the most-connected survive.

Server-side filters: `country`, `assetClass`, `predicates` (comma-separated), `min_confidence`, `since_run`, `limit` (default 1500, max 20000).

**Ego / expand mode** -- `focus=<entity_id>&depth=N` (`depth` 1-3, default 1) switches `kg_graph` to neighbourhood mode: it returns the focus node + every node within `depth` hops + their interconnecting edges, **unfiltered and uncapped** (the other knobs are ignored), with `focus` echoed in the response. An unknown id resolves to empty nodes. This powers the Graph tab's click-to-expand (`fetchKgNeighbors`), so an expanded node always has its neighbours present even under the global degree cap.

**`GET /api/v1/kg/stats`** -- returns `{entityCount, edgeCount, byAssetClass, byCountry, byPredicate, byEntityType, growth}`:

- `byAssetClass`, `byCountry`, `byPredicate`, `byEntityType` -- descending-sorted count maps.
- `growth` -- `[{runRef, cumulativeNodes}]` sorted ascending by `first_seen_run_ref`; drives the Graph tab's SVG sparkline.

**`all_edges()` on `KGStoreInterface`** -- a method added to all three backends (JSON, Postgres, Neo4j) and used by the service layer to collect every edge in a single call. The `kg_service._collect_edges` helper falls back to walking `all_entities()` + `get_edges_for_entity()` for any backend that predates it, de-duplicating by `edge_id`.

**`kg_search(query, country, asset_class, limit)`** -- not a FastAPI route; a helper called internally by `AssistantTools.kg_search` when the Platform Assistant needs to look up entities. Returns compact rows ranked by degree then relevance.

The BFF routes `app/api/kg-graph` and `app/api/kg-stats` proxy these endpoints for the cockpit.

## Cockpit Graph tab visualisation

`frontend/src/components/swarm/SwarmGraphPanel.tsx` renders the live force-directed view of the KG in the `/swarm` Graph tab using `react-force-graph-2d` (WebGL canvas, `ssr: false`). The interaction model as of 2026-07-18 is in Frontend -- Swarm Surface (docs-vault record).

The node shape `{nodes, links}` returned by `/api/v1/kg/graph` is identical to the format produced by `scripts/kg_visualize.py`, so both surfaces read the same proven layout.

## Visualisation (offline script)

`scripts/kg_visualize.py` renders the persistent KG to interactive HTML + static SVG.

```bash
python scripts/kg_visualize.py \
  --kg cache/kg_store/v1.json \
  --country MY \
  --asset-class industrial_land \
  --min-degree 2 \
  --html cache/kg_store/kg_visualization.html \
  --svg cache/kg_store/kg_visualization.svg
```

Options:

- `--country MY|SG|ID|TH|VN|PH|...` -- filter by ISO-2 country code
- `--asset-class industrial_land|residential_land|commercial_land|...` -- filter by asset class
- `--min-degree N` -- include only nodes with at least N edges (declutter view)
- `--stats-only` -- print stats, skip rendering
- `--quiet` -- suppress per-entity summary table

Predefined colour palettes for countries and predicates make scans across regions visually distinct.

## Pipeline integration

LandIntel:

1. Discovers candidates per provider.
2. Runs the entity resolver against the KG.
3. Annotates each candidate with `kg_links` (matched entities + relation).
4. Emits `kg_hints` on the discovery plan (e.g. "We've previously seen 3 industrial parcels around this anchor").
5. After tribunal sign-off, persists new entities + edges back to the KG.

This makes the KG a true *cross-run* state -- the second run benefits from the first run's discoveries without re-scraping.

## GraphRAG triplet extraction

[graphrag_extractor.py](../../src/agentic_layer/services/graphrag_extractor.py) is the facade over a dedicated triplet-extraction LLM, built by `LandIntelLLMClientFactory.build_graphrag_or_fallback` in `src/agentic_layer/services/landintel_llm_clients.py`: `REOS_LANDINTEL_GRAPHRAG_MODEL` (default `claude-haiku-4-5-20251001`) with `REOS_LANDINTEL_GRAPHRAG_FALLBACK_MODEL` (default `gpt-4.1-nano`) as fallback. It reads rich candidate context (web evidence, RAG hits, structured POI data) and emits `(subject, predicate, object, confidence)` triplets that are deduplicated and merged into the KG via `derive_edge_id`.

## Tests

- [tests/test_kg_store.py](../../tests/test_kg_store.py) -- JSON store CRUD.
- [tests/test_kg_cross_run.py](../../tests/test_kg_cross_run.py) -- cross-run accumulation, deterministic UUID5, blocking.
- [tests/test_entity_resolver.py](../../tests/test_entity_resolver.py) -- five-level resolution.
- [tests/test_phase_17_13_kg_enrichment.py](../../tests/test_phase_17_13_kg_enrichment.py) -- operator-grade metadata.
- [tests/test_rlaif_to_kg.py](../../tests/test_rlaif_to_kg.py) -- RLAIF labels propagating into KG nodes.

## See Also

- [Persistence Layer](persistence-layer.md) -- DDL, multi-tenant scope, migration
- [Agentic Intelligence](agentic-intelligence.md) -- GraphRAG triplet extractor in the agent fabric
- Dated records in docs-vault: Zoning & FAR (2026-07-06) -- zoning_district data consumed by KG entities · LandIntel Discovery (2026-07-13) -- how candidates enter the KG · Module Inventory (2026-07-13)
- WTB originals in docs-vault: Implementation Phases -- Phase 7, Phase 15 (2026-05-09) · Research Roadmap -- Item 4.2 (2026-05-18)
