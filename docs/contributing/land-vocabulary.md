# Platform LandIntel — Canonical Land Vocabulary

**Status:** authoritative. Platform LandIntel is a **land-discovery / land-valuation**
platform. Its domain vocabulary is land / real-estate throughout — code, data
contracts, configuration, and tests. This page is the single reference for the
land lexicon and records the one-time migration away from the waste-to-biomethane
(WTB) vocabulary the engine was originally forked from.

> If you find a WTB term (`pome`, `poultry`, `feedstock`, `tonnage`, `biomethane`,
> `biogas`, `ffb`) anywhere in `src/`, `config/`, or `tests/`, it is a vestige —
> replace it with the land term below. New code must never introduce these.

## 1. Core domain nouns

| Concept | Canonical land term |
|---|---|
| The thing we discover | **parcel** / **land** (a developable site) |
| Its class | **asset class** (`optimizer_category` / `asset_class`) |
| The six asset classes | `industrial_land`, `residential_land`, `commercial_land`, `agricultural_land`, `mixed_development_land`, `transit_oriented_land` |
| The headline value | **GDV** — gross development value (`estimated_gdv`), local currency |
| Valuation provenance | **valuation tier** (`valuation_tier`, a `ValuationTier` enum) + `valuation_citation` |
| Valuation inputs (corpus) | `valuation_factors` (`sale_price_per_sqm`, `permitted_far`, `construction_cost_per_sqm`) + `price_bounds` (`gdv_min` / `gdv_max`) |
| Land registries | title / cadastre / valuation-board / zoning (e.g. MY: `agency_a`, `ptg`, `local_plan`) |
| Identity resolvers | Wikidata · OpenCorporates · GLEIF · ROR (universal, kept) |
| Spatial graph node buckets | `parcel_nodes` (primary) / `secondary_nodes`; counts `primary` / `secondary` |
| Demand model | **demand-absorption seasonality** (`demand_seasonality`) — per asset class |

## 2. WTB → land migration map (what was renamed)

| WTB vestige | Land-native replacement | Surface |
|---|---|---|
| `estimated_t_per_month`, `estimated_waste_tons_monthly` | `estimated_gdv` | KG SQLite, KGEntity, run artifacts, verdict |
| `tonnage_source` | `valuation_tier` | KG + serialized |
| `tonnage_citation` | `valuation_citation` | KG + serialized |
| `scaled_estimate_t_per_month` | `scaled_estimate_gdv` | corpus / generated packs |
| `tonnage_factors` | `valuation_factors` | corpus / country pack |
| `constitutional_bound` (+ `tonnage_t_per_month_min/max`) | `price_bounds` (+ `gdv_min`/`gdv_max`) | corpus / country pack |
| `reference_feedstock` | `reference_asset` | discovery target |
| `tonnage_seasonality` | `demand_seasonality` | candidate / cockpit |
| `pome_nodes` / `poultry_nodes` | `parcel_nodes` / `secondary_nodes` | spatial payload |
| `vol_pome` / `vol_poultry` | `vol_primary` / `vol_secondary` | GNN features |
| `GenericFeedstockSpecialist` | `GenericLandSpecialist` | specialist class |
| `supported_feedstock_categories` / `is_supported_feedstock` | `supported_asset_classes` / `is_supported_asset_class` | factory |
| feedstock categories `pome`/`poultry`/`food_waste`/`municipal_organic`/`agro_industrial`/`horeca_basin` | the six land asset classes | everywhere |
| ISIC `1030`/`0146`/… (feedstock) | `6810` real-estate family | ISIC taxonomy |
| `predicted_biomethane_nm3_y`, `total_biomass_tons` | `estimated_gdv`, `total_buildable_area_sqm` | tribunal / debate |

## 3. Removed WTB subsystems (no land meaning)

- **Palm-oil registry enrichers** (Body B / Body A / Body C / Body D / Agency S) — deleted; the
  land path uses the generic land-valuation specialist + universal resolvers +
  Sentinel-2 size proxy. Land-registry providers plug into `registry_fanout`.
- **Biogas / biomethane economics** — FFB→biogas conversion, carbon-intensity
  (`ci_score`, `gCO2e/MJ`), biomethane revenue: deleted. The land DCF
  (`business_case/land_valuation.py`) values parcels via GDV = buildable area ×
  price/m², a country-prior ladder, and rezoning/catalyst uplift.
- **Feedstock capacity / harvest-seasonality models** — replaced by land
  demand-absorption seasonality and the land valuation ladder.

## 4. Data contract

The KG (`entity_capacity_kg` SQLite + Neo4j `KGEntity` + JSON) and GNN training
data use the land field names above. The WTB→land rename was a **clean break** —
on-disk caches were regenerated rather than migrated in place. There are no
back-compat aliases for the old field names; readers key on the land names only.

## See also

- [ai-assistant-instructions.md](ai-assistant-instructions.md) — operating contract.
- `config/country_packs/<ISO2>.yaml` — the per-country land economics + registries.
- `config/discovery_keywords/*.yaml` — the six land asset-class keyword bundles.
