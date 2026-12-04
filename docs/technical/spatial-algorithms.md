# Platform LandIntel -- Spatial & AI Algorithms

**Last Updated:** 2026-07-06
**Audience:** ML Engineers, Algorithm Designers, Technical Reviewers

This document provides algorithm-level descriptions of the core spatial, topological, and neural methods used in the platform.

---

## 1. Road Network Topology (Non-Euclidean Distance)

### Why road networks, not Euclidean distance?

For land development logistics, what matters is **travel distance and time**, not straight-line distance. A parcel 5 km away across a river may be logistically more expensive to access than one 15 km away on a highway. Infrastructure catalyst impact (a new transit station, a highway interchange) propagates along the road network, not as-the-crow-flies.

The platform extracts real road networks from OpenStreetMap and computes actual road-network distances between all facility candidates. This produces a **non-Euclidean metric space** where distance reflects real access cost.

### OSMnx Graph Properties

- **Node:** Road junction or dead-end, with WGS84 coordinates
- **Edge:** Road segment with attributes: length (m), speed limit, road type, max traversal time
- **Network type:** `drive` (default) -- only motor vehicle accessible roads
- **Graph type:** `MultiDiGraph` -- directed (one-way streets respected), multiple parallel edges allowed

### Metric CRS Projection

All network computations are performed in a **projected metric CRS** (Coordinate Reference System), not geographic WGS84. This ensures distance calculations are accurate in meters, not degrees.

The platform auto-resolves the appropriate UTM zone from the bounding box center, or accepts a manual override (`--metric-crs-override EPSG:32648`).

---

## 2. Sparse MSSP Distance Computation

### Problem

For a graph with N nodes, computing all-pairs shortest paths (APSP) requires O(N2) space and O(N2 log N) time. For a macro-regional road network with 50,000+ nodes, this is impractical.

### Solution: Multi-Source Shortest Path with Landmark Sampling

1. **Landmark selection:** Sample L landmark nodes from the POI registry (default L=64). Landmarks are selected to provide good spatial coverage using farthest-point sampling.

2. **MSSP computation:** Run Dijkstra from each of the L landmarks to all nodes in the graph. Cost: O(L x N log N). Store: O(L x N).

3. **Distance approximation:** For any two nodes u, v:
   ```
   d(u, v) ~ min over all landmarks k of: d(u, k) + d(k, v)
   ```
   This is the **landmark lower bound** -- it underestimates the true distance but provides a fast approximation sufficient for site selection.

4. **Sparse bundle storage:** Results stored as a `.npz` sparse matrix. Only landmark-to-POI distances are needed for ALNS, not the full NxN matrix.

### Accuracy vs. Speed Trade-off

The landmark count L controls the accuracy/speed trade-off:
- L=64: Fast; ~5-8% distance underestimation for most regional networks
- L=128: Slower; ~2-4% underestimation
- Dense (L=N): Exact APSP; prohibitive for large graphs

For site selection, a 5-8% distance underestimation has negligible impact on placement quality, since ALNS optimizes relative rankings rather than absolute distances.

---

## 3. Topological Data Analysis (TDA)

### Why TDA for site selection?

Standard graph metrics (centrality, clustering coefficient) capture local structure. TDA captures **global topological structure** -- the number of connected development clusters, the presence of access loops, and spatial gaps in parcel coverage. These are directly relevant to infrastructure resilience and portfolio diversification.

### Witness Complex Construction

A witness complex is a computationally efficient approximation of the Cech complex:

1. **Landmark set L:** L representative points sampled from the POI registry (same as MSSP landmarks)
2. **Witness points W:** All POI nodes (potential development sites, parcels, catalysts)
3. **Witness relation:** Point w in W witnesses simplex sigma subset of L if d(w, sigma) <= d(w, L \ sigma) + epsilon for filtration parameter epsilon

The witness complex is sparser than the full Cech complex while preserving the same topological features at most scales.

### Persistent Homology (via Ripser)

Persistent homology tracks how topological features (connected components, loops, voids) appear and disappear as the filtration parameter epsilon increases:

- **beta0 (connected components):** Birth at epsilon=0 (each point), death when two clusters merge. High beta0 persistence indicates geographically isolated development clusters.
- **beta1 (1-cycles / loops):** Birth when a loop forms, death when the loop is "filled in." High beta1 persistence indicates road-network redundancy (multiple access routes between parcels).

**Feature extraction for site selection:**
- **Void radius:** The filtration value at which the last significant beta0 feature dies -- the largest spatial gap in parcel coverage.
- **Network resilience:** Fraction of beta1 features with persistence above a threshold -- the degree of access-route redundancy.
- **Topological prominence:** For each POI node, its contribution to persistent features -- identifies structurally significant development locations.

### Landmark-Witness Mode vs. Dense Mode

| Mode | Complex | Memory | Time | Accuracy |
|---|---|---|---|---|
| `landmark_witness` | Witness complex over L=64 landmarks | O(L2) | Minutes | Good for macro-regions |
| `dense_legacy` | Vietoris-Rips complex | O(N2) | Hours | Exact; impractical for large regions |

---

## 4. Graph Attention Network v2 (GATv2)

### Problem

We need to assign a valuation suitability score to each node in the road network. This score should reflect:
- Proximity to multiple land parcels and development clusters
- Network centrality (can be reached from many directions)
- Zoning compatibility with nearby parcels
- Market context (asset-class mix, competition density)

These factors involve complex interactions between a node and its graph neighborhood -- exactly what Graph Neural Networks are designed for.

### Why GATv2 over GCN or GAT v1?

**GCN (Graph Convolutional Network):** Uses the normalized adjacency matrix for message passing. Aggregation weights are static and computed only from graph structure, not node features. Cannot differentiate between equally-connected neighbors with different valuation profiles.

**GAT v1 (Brody et al., 2021):** Computes attention weights as a function of node features, but uses an additive attention mechanism that is computationally limited in expressiveness.

**GATv2:** Computes dynamic attention weights conditioned on both source and target node features simultaneously, using a learnable linear combination before the non-linearity. More expressive than GAT v1 for heterogeneous node feature spaces.

```
GATv2 attention for edge (i, j):
e_ij = a^T . LeakyReLU(W[h_i || h_j])   (GATv2 -- dynamic)
versus
e_ij = a^T . LeakyReLU(W_1 h_i + W_2 h_j)  (GAT v1 -- static)
```

The dynamic formulation allows GATv2 to learn different attention patterns for different pairs of node types (hub vs. satellite, industrial vs. residential parcels).

### Feature Engineering

**Node features (per candidate site):**

| Feature | Computation | Rationale |
|---|---|---|
| Betweenness centrality | Standard network metric | High-betweenness nodes are on many optimal routes |
| Closeness centrality | Standard network metric | Centrally located nodes minimize average access distance |
| PageRank | Standard network metric | Captures importance in directed road flow |
| Parcel proximity score | Inverse-distance weighted sum by tier | Quantifies accessible buildable area |
| Development potential | Zoning FAR x land price band | Parcel development viability |
| Catalyst proximity | Inverse-distance weighted catalyst score | Infrastructure uplift potential |
| Asset-class encoding | One-hot over 6 asset classes | Development type context |
| LandIntel confidence | Candidate confidence score if present | Discovery quality signal |
| Temporal decay | Exponential decay by listing age | Recency preference for active parcels |

### Current Model Status

The model runs in **inference mode** with pre-trained weights derived from synthetic scenarios. There is no production fine-tuning pipeline yet. The current weights were trained on the Country A reference market and generalize reasonably to other tropical/subtropical regions with similar asset-class mixes.

Future work: fine-tune per-geography using RLAIF feedback signals from tribunal verdicts and field verification outcomes.

---

## 5. ALNS (Adaptive Large Neighborhood Search)

### Why ALNS for site selection?

Parcel portfolio selection is a variant of the **Capacitated Facility Location Problem** (CFLP) -- NP-hard for arbitrary instances. Exact solvers (integer programming) are impractical for regional-scale instances with hundreds of candidate parcels.

ALNS is a mature metaheuristic designed for this class of problems. It:
- Systematically explores the solution space through destroy/repair operators
- Adapts operator selection probabilities based on historical performance (the "Adaptive" part)
- Uses Simulated Annealing acceptance to escape local optima

### Destroy Operators

| Operator | Strategy | Use case |
|---|---|---|
| Random removal | Remove k random parcels | Exploration |
| Worst removal | Remove parcels with lowest GDV/buildable ratio | Exploitation |
| Route removal | Remove all parcels on worst access route | Route consolidation |
| Shaw removal | Remove parcels similar to a reference parcel | Spatial concentration |

### Repair Operators

| Operator | Strategy | Use case |
|---|---|---|
| Greedy insertion | Insert best-GDV parcel at each step | Exploitation |
| Random insertion | Insert random eligible parcel | Exploration |
| Regret insertion | Insert parcel with highest regret cost | Anticipatory |

### Adaptive Weight Update

After each iteration, operator weights are updated based on whether the operator:
- Found a new global best solution (weight boost: x3)
- Improved the current solution (weight boost: x2)
- Was accepted (weight neutral: x1)
- Was rejected (weight decay: x0.8)

This adaptation causes the algorithm to progressively favor operators that work well for the current problem instance.

### Simulated Annealing Acceptance

The algorithm accepts worse solutions with probability:
```
P(accept) = exp(-(cost_new - cost_current) / T)
```
where T is the temperature, which decreases linearly over iterations. This allows the algorithm to escape local optima in early iterations and converge to good solutions in late iterations.

---

## 6. Land Valuation Models

### LandValuationOracle

The `LandValuationOracle` in `src/business_case/land_valuation.py` is the primary pricing model. It resolves zoning, Floor Area Ratio, and market price bands to compute Gross Development Value (GDV) for every candidate parcel.

Key computations:

1. **Zoning resolution:** Maps LandIntel's `asset_class` (e.g. `industrial_land`) to a zoning key (e.g. `industrial`) via the lookup table in `config/zoning_far_table.yaml`.

2. **FAR-based buildable area:**
   ```
   buildable_area_sqm = parcel_area_sqm x permitted_FAR
   ```
   where `permitted_FAR` comes from the zoning table. A commercial parcel in Country A gets FAR=5.0 (5,000 sqm buildable on 1,000 sqm land); agricultural gets FAR=0.5.

3. **Gross Development Value:**
   ```
   GDV = buildable_area_sqm x sale_price_per_sqm
   ```
   where `sale_price_per_sqm` is the mid-band price from the zoning table for that category and country.

4. **Residual land value:**
   ```
   residual_land_value = GDV - (buildable_area_sqm x construction_cost_per_sqm)
   ```

### Automated Valuation Model (AVM)

A tier-3 XGBoost ensemble (`src/business_case/automated_valuation_model.py`) that predicts parcel price-per-sqm from KG-accumulated features. Uses spatial cross-validation blocked by H3 cell to prevent information leakage across nearby parcels. Gated by `REOS_AVM_ENABLED=0` (default off until at least one training run completes).

### Spatial Hedonic Model

A tier-3 log-linear spatial autoregressive (SAR) model (`src/business_case/spatial_hedonic_model.py`):

```
ln(P_i) = alpha + sum(beta_k x X_ik) + rho x W x ln(P) + epsilon_i
```

The spatial autoregressive term `rho x W x ln(P)` captures neighborhood spillover: a parcel's price is correlated with nearby parcels' prices even after controlling for observables. The spatial-weights matrix W uses inverse road-network distance. SHAP values expose which features drive each valuation (catalyst_proximity_score is typically the top driver for transit_oriented parcels).

See [Land Valuation](land-valuation.md) for the complete specification.

---

## 7. Country Prior Resolver

When no transaction data exists for a parcel's jurisdiction, the `CountryPriorResolver` (`src/business_case/country_prior_resolver.py`) walks a 4-rung ladder:

1. **Country pack** -- `config/country_packs/<ISO2>.yaml` with per-zoning price/cost bands.
2. **Region default** -- SE-Asia anchor values (closest comparable market).
3. **SE-Asia global anchor** -- broad SE-Asia medians across all packs.
4. **Global conservative prior** -- hardcoded safe minimums/maximums.

Each rung carries a confidence weight and provenance tier (`COUNTRY_PACK`, `REGION_DEFAULT`, `SE_ASIA_ANCHOR`, `GLOBAL_CONSERVATIVE`). The ladder is read-only over raw YAML -- no code change needed for new countries.

The 6 SE-Asia country packs (MY, SG, TH, VN, ID, PH) provide per-zoning price bands, FAR values, construction costs, and currency information. The country pack loader validates against a JSON schema and converts local-currency values to the project's base currency (EUR).

---

## References

- [Land Valuation](land-valuation.md) -- LandValuationOracle + AVM + hedonic model
- Dated records in docs-vault: Pipeline Stages Deep Dive (2026-07-06) · Zoning & FAR (2026-07-06) -- the underlying data tables · Module Map (2026-07-06) · System Diagrams (2026-07-06)
- For ALNS theory: Ropke & Pisinger (2006), "An Adaptive Large Neighborhood Search Heuristic for the Pickup and Delivery Problem with Time Windows"
- For GATv2: Brody et al. (2021), "How Attentive are Graph Attention Networks?"
- For TDA: Edelsbrunner & Harer (2010), "Computational Topology: An Introduction"
- For hedonic pricing: Rosen (1974), "Hedonic Prices and Implicit Markets"
