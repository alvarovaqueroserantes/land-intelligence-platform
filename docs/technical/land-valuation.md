# Land Valuation

**Last Updated:** 2026-07-06
**Audience:** engineers working on the valuation layer.
**Source files:** [src/business_case/land_valuation.py](../../src/business_case/land_valuation.py), [src/business_case/automated_valuation_model.py](../../src/business_case/automated_valuation_model.py), [src/business_case/spatial_hedonic_model.py](../../src/business_case/spatial_hedonic_model.py), [src/business_case/country_prior_resolver.py](../../src/business_case/country_prior_resolver.py), [src/business_case/learned_valuation_priors.py](../../src/business_case/learned_valuation_priors.py), [src/agentic_layer/specialists/land_valuation_specialist.py](../../src/agentic_layer/specialists/land_valuation_specialist.py), [config/zoning_far_table.yaml](../../config/zoning_far_table.yaml).

## Purpose

The land valuation subsystem produces a defensible price-per-sqm estimate with confidence bands for every candidate parcel LandIntel discovers. It combines a multi-model ensemble of FAR-based GDV, XGBoost AVM, spatial hedonic regression, and country-prior resolution.

## Valuation stack (4 models)

```
LandIntel candidate
   │
   ▼
① LandValuationOracle (FAR-based GDV)
   ├── Resolve zoning → FAR from config/zoning_far_table.yaml
   ├── buildable_area_sqm = parcel_area_sqm × permitted_FAR
   ├── GDV = buildable_area_sqm × sale_price_per_sqm (from zoning table)
   ├── development_cost = buildable_area_sqm × construction_cost_per_sqm
   └── development_potential_score ∈ [0, 1]
   │
   ▼
② Automated Valuation Model (XGBoost ensemble)
   ├── Primary: XGBoost regressor trained on KG-accumulated price data
   ├── Secondary: LightGBM regressor (ensemble fallback)
   ├── Spatial cross-validation (blocked by H3 cell for unbiased split)
   └── Weekly retraining; gated by REOS_AVM_ENABLED (default 1), used once trained
   │
   ▼
③ Spatial Hedonic Model (log-linear SAR)
   ├── Model: ln(P_i) = α + Σ(β_k × X_ik) + ρ × W × ln(P) + ε_i
   ├── Features (20): area_sqm_log, terrain_slope_pct, flood_risk_score,
   │   distance_to_motorway_km, distance_to_port_km, catalyst_proximity_score,
   │   rezoning_probability, country_onehots (MY,SG,TH,VN,ID,PH),
   │   asset_class_onehots (industrial,residential,commercial,agricultural,mixed,transit)
   ├── XGBoost regressor + SHAP for interpretability
   └── Gated by REOS_HEDONIC_MODEL_ENABLED (default 1), used once trained
   │
   ▼
④ Country Prior Resolver (4-rung ladder for data-sparse jurisdictions)
   ├── Rung 1: Country pack (config/country_packs/<ISO2>.yaml)
   ├── Rung 2: Region default (SE-Asia anchor)
   ├── Rung 3: SE-Asia global anchor
   └── Rung 4: Global conservative prior
   │
   ▼
Per-parcel valuation verdict → 04_agentic/valuation_verdicts.json
```

## LandValuationOracle (`land_valuation.py`)

The core pricing model for every land parcel candidate.

Key functions:
- `load_zoning_far_table()` → reads `config/zoning_far_table.yaml` (MYR-denominated, v1.0.0).
- `resolve_zoning_key(asset_class)` → maps asset class to zoning category.
- `LandValuationOracle.predict_for_parcel(parcel)` → individual parcel valuation.
- `LandValuationOracle.predict_for_batch(parcels)` → batch valuation.
- `LandValuationOracle.development_potential_score(parcel)` → 0-1 composite score.

Asset class → zoning map:

| Asset class | Zoning key | Permitted FAR | Price band (MYR/sqm) | Construction cost (MYR/sqm) |
|---|---|---|---|---|
| industrial_land | industrial | 2.0 | 500–1,200 | 1,500–2,500 |
| residential_land | residential | 3.5 | 1,500–4,000 | 2,000–3,500 |
| commercial_land | commercial | 5.0 | 3,000–8,000 | 2,500–5,000 |
| agricultural_land | agricultural | 0.5 | 50–200 | 800–1,500 |
| mixed_development_land | mixed_use | 4.0 | 2,000–6,000 | 2,000–4,000 |
| transit_oriented_land | transit_oriented | 6.0 | 4,000–12,000 | 3,000–5,500 |

These bands are the Country A (MYR) seed. Country packs override them per jurisdiction.

## Automated Valuation Model (`automated_valuation_model.py`)

Tier-3 (P1.4). Ensemble model predicting parcel price-per-sqm from KG features. Gated by `REOS_AVM_ENABLED` (default on); `AVMModel.is_ready` stays false until a model has been trained (or a saved one loaded), so an untrained model is never used.

Key class: `AVMModel`
- `fit(parcels, prices)` → trains XGBoost regressor.
- `predict(parcel)` → returns predicted price-per-sqm.
- Saves R-squared, feature importance, and trained_at timestamp.
- Weekly retraining cycle (scheduled in the GATv2 cron pattern).

## Spatial Hedonic Model (`spatial_hedonic_model.py`)

Tier-3 (P1.3). Log-linear spatial autoregressive (SAR) model. Gated by `REOS_HEDONIC_MODEL_ENABLED` (default on; applies only once a model is trained).

The spatial autoregressive term `ρ × W × ln(P)` captures neighbourhood spillover: a parcel's price is correlated with nearby parcels' prices even after controlling for observables. The spatial-weights matrix W uses inverse road-network distance.

SHAP values expose which features drive each valuation (catalyst_proximity_score is typically the top driver for transit_oriented parcels; area_sqm_log for agricultural).

## Country Prior Resolver (`country_prior_resolver.py`)

When no transaction data exists for a parcel's jurisdiction, the resolver walks a 4-rung ladder:

1. **Country pack** — `config/country_packs/<ISO2>.yaml` with per-zoning price/cost bands.
2. **Region default** — SE-Asia anchor values (closest comparable market).
3. **SE-Asia global anchor** — broad SE-Asia medians across all packs.
4. **Global conservative prior** — hardcoded safe minimums/maximums.

Each rung carries a confidence weight and provenance tier. The ladder is read-only over raw YAML — no code change needed for new countries.

Enums/dataclasses: `PriorTier` (COUNTRY_PACK, REGION_DEFAULT, SE_ASIA_ANCHOR, GLOBAL_CONSERVATIVE), `ResolvedLandFactors`.

## Learned Valuation Priors (`learned_valuation_priors.py`)

Conjugate Normal-Normal Bayesian update on log price-per-sqm. Closed-form posterior (no sampler needed). Gated by `REOS_LEARNED_VALUATION_PRIORS` (default on).

When an operator corrects a valuation verdict, the correction enters the posterior:
- Prior: country-pack prior (μ₀, σ₀²).
- Likelihood: operator-correction observation (x̄, s²/n).
- Posterior: closed-form Normal-Normal update with precision-weighted mean.

`PricePosterior(mean, std, n_observations)` is attached to the parcel's KG entity. The next run reads it back as a country-prior overlay.

## Land Valuation Specialist (`land_valuation_specialist.py`)

A single generic specialist parameterised by `asset_class`. Runs the 3-tier estimation ladder:

1. **Tier 1 — Web-evidence cited price.** Explicit asking price / transaction price found in a Brave snippet or property portal listing.
2. **Tier 2 — Scaled estimate.** LandValuationOracle FAR-based GDV + per-asset-class value-driver policy weights.
3. **Tier 3 — LLM fallback.** Claude / DeepSeek estimates based on web evidence + country prior.

Value-driver policy weights per asset class:

| Asset class | Catalyst proximity | Rezoning uplift | GDV magnitude |
|---|---|---|---|
| industrial_land | 0.30 | 0.15 | 0.55 |
| residential_land | 0.20 | 0.25 | 0.55 |
| commercial_land | 0.35 | 0.20 | 0.45 |
| agricultural_land | 0.45 | 0.35 | 0.20 |
| mixed_development_land | 0.25 | 0.30 | 0.45 |
| transit_oriented_land | 0.50 | 0.15 | 0.35 |

Note: the specialist still uses the legacy method name `estimate_tonnage` and `TonnageVerdict` return type. `TODO(land):` rename deferred to `estimate_price()` / `PriceVerdict`.

## Configuration

| Variable | Default | Effect |
|---|---|---|
| `REOS_AVM_ENABLED` | `1` | Enable XGBoost AVM (requires at least one training run) |
| `REOS_HEDONIC_MODEL_ENABLED` | `1` | Enable spatial hedonic model (used only once trained) |
| `REOS_LEARNED_VALUATION_PRIORS` | `1` | Enable Bayesian posterior update from operator corrections |

Defaults are the in-code values, matching `config/feature_flags.yaml`.

## Tests

- [tests/test_land_valuation_oracle.py](../../tests/) — FAR-based GDV
- [tests/test_automated_valuation_model.py](../../tests/) — AVM training + prediction
- [tests/test_spatial_hedonic_model.py](../../tests/) — SAR model
- [tests/test_country_prior_resolver.py](../../tests/) — 4-rung ladder
- [tests/test_learned_valuation_priors.py](../../tests/) — Bayesian update
- [tests/test_land_valuation_specialist.py](../../tests/) — 3-tier ladder

## See Also

Dated records in docs-vault:

- LandIntel Discovery (2026-07-13) — what feeds the valuation engine
- Catalyst Scout (2026-07-06) — catalyst proximity scores consumed here
- Zoning & FAR (2026-07-06) — the underlying data tables
- Pipeline Stages — Sub-Phase 1.5 (2026-07-06) — land valuation in Phase 1
