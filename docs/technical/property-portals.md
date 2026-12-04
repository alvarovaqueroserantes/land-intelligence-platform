# Property Portals

**Last Updated:** 2026-07-06
**Audience:** engineers integrating property listing data.
**Source files:** [config/property_portals_registry.yaml](../../config/property_portals_registry.yaml), [src/agentic_layer/services/web_search_router.py](../../src/agentic_layer/services/web_search_router.py).

## Purpose

Property portals are the land-domain analogue of Platform LandIntel's maps providers: structured data sources that LandIntel queries for parcel listings, asking prices, and transaction histories. The portals registry externalises every portal's API shape, country scope, and authentication so adding a new portal is a YAML edit, not a code change.

## Portal registry (`config/property_portals_registry.yaml`)

```yaml
version: "1.0.0"
portals:
  - id: propertyguru_my
    name: "PropertyGuru Country A"
    country_iso2: "MY"
    base_url: "https://www.propertyguru.com.my"
    api_endpoint: null      # scrape-only for now; API key pending
    search_params:
      - property_type: land
      - listing_type: sale
    auth:
      type: none            # scrape-only
    rate_limit_rpm: 10
    enabled: false          # not yet wired — API key pending

  - id: iproperty_my
    name: "iProperty Country A"
    country_iso2: "MY"
    base_url: "https://www.iproperty.com.my"
    api_endpoint: null
    search_params:
      - property_type: land
    auth:
      type: none
    enabled: false

  - id: propertyguru_sg
    name: "PropertyGuru Country C"
    country_iso2: "SG"
    base_url: "https://www.propertyguru.com.sg"
    enabled: false

  - id: ddproperty_th
    name: "DDproperty Country E"
    country_iso2: "TH"
    base_url: "https://www.ddproperty.com"
    enabled: false

  - id: batdongsan_vn
    name: "Batdongsan Country B"
    country_iso2: "VN"
    base_url: "https://batdongsan.com.vn"
    enabled: false

  - id: rumah123_id
    name: "Rumah123 Country D"
    country_iso2: "ID"
    base_url: "https://www.rumah123.com"
    enabled: false

  - id: lamudi_ph
    name: "Lamudi Country F"
    country_iso2: "PH"
    base_url: "https://www.lamudi.com.ph"
    enabled: false
```

Each portal entry is consumed by the `WebSearchRouter` and the Market Sweep agent during LandIntel's Stage 3 (Market Web Sweep). Portals are **enabled: false** by default until an API key or scraping strategy is validated. The portal list is cumulative — adding a new country adds its portals; the existing ones are unaffected.

## How portals are consumed

```
LandIntel Stage 3 — Market Web Sweep
   │
   ├── Google Places (primary) — structured land parcel search
   ├── Brave Search — broad web evidence
   ├── WebSearchRouter — routes to Tavily if Brave unavailable
   └── Property Portals (per country pack)
       ├── Read config/property_portals_registry.yaml
       ├── Filter by country_iso2 + enabled=true
       ├── Build search URL per portal (base_url + search_params)
       ├── Scrape listing cards (name, price, size, url)
       └── Enrich candidates with portal-derived price evidence
```

## Roadmap — portal API integrations

| Portal | API available? | Status |
|---|---|---|
| PropertyGuru (MY, SG) | API partner program | Key pending; scrape-only for now |
| iProperty (MY) | No public API | Scrape-only |
| DDproperty (TH) | No public API | Scrape-only |
| Batdongsan (VN) | No public API | Scrape-only |
| Rumah123 (ID) | No public API | Scrape-only |
| Lamudi (PH) | No public API | Scrape-only |
| Zoneomics (US) | REST API | API key in `.env.example`; not yet wired |
| Regrid (US) | REST API | API key in `.env.example`; not yet wired |

## WebSearchRouter (`web_search_router.py`)

Provider-agnostic web search routing — the same pattern as `maps_provider_router.py`. Routes search queries through:

1. **Brave Search** (primary) — `BRAVE_SEARCH_API_KEY`.
2. **Tavily** (fallback) — `REOS_TAVILY_API_KEY`.
3. **DuckDuckGo** (free, last-resort) — no key needed.

The router is used by both LandIntel (Stage 3 web evidence) and Catalyst Scout (Stage 1 news detection). It presents the same interface regardless of which backend is live.

## Configuration

| Portal | Env var (if API key) | Default |
|---|---|---|
| PropertyGuru MY | (in roadmap) | `enabled: false` |
| PropertyGuru SG | (in roadmap) | `enabled: false` |
| Zoneomics | `ZONEOMICS_API_KEY` | not yet wired |
| Regrid | `REGRID_API_KEY` | not yet wired |

The portal registry itself requires no env vars — it's a static YAML loaded at config-boot time. Only the API-backed portals carry env-var gates.

## Tests

- [tests/test_property_portals_registry.py](../../tests/) — portal YAML validation
- [tests/test_web_search_router.py](../../tests/) — Brave → Tavily → DDGS cascade

## See Also

- LandIntel Discovery (docs-vault record, 2026-07-13) — Stage 3 Market Web Sweep
- [API & Provider Strategy](../operations/api-strategy.md) — provider cascade + quotas
- Country Packs — per-country portal associations
