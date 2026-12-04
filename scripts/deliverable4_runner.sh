#!/usr/bin/env bash
# Deliverable-4 runner — applies sweet-spot envelope on top of .env
# Anthropic is throttled to 2026-06-01; OpenAI fallback forced to gpt-4.1-nano
# to avoid the gpt-4.1-mini TPM saturation that killed the 2026-05-22T07:54 run.
set -euo pipefail

cd "$(dirname "$0")/.."

# Load base .env
set -a
source .env
set +a

# Brief envelope (operator-supplied, MAX_CANDIDATES reduced to sweet spot)
export REOS_REQUIRE_APPROVED_REGISTRY=1
export REOS_CIRCUIT_BREAKER_DISABLE=0
export REOS_ENABLE_MONTE_CARLO=1
export REOS_MONTE_CARLO_SIMULATIONS=1000
export REOS_LANDINTEL_ALLOW_INVENTORY_FALLBACK=1
export REOS_LANDINTEL_ALLOW_LLM_SCORING=1
export REOS_LANDINTEL_MAX_CANDIDATES=200
# Concurrency reduced further (6→4) on 2026-05-25 — we now fire 6 categories
# instead of 2, so the per-minute LLM-token burst is ~3× larger. Workers=4
# stays under the OpenAI gpt-4.1-nano 200K TPM cap across all sub-stages.
export REOS_LANDINTEL_QUALIFY_WORKERS=4
export REOS_LANDINTEL_QUERY_WORKERS=4
export REOS_LANDINTEL_WEB_EVIDENCE_MAX_WORKERS=4

# G5 — enable the 6 buildable land classes. The corpus YAMLs in
# config/discovery_keywords/ already define synonyms × 5 languages and the
# valuation_factors block per asset class.
export REOS_DISCOVERY_CATEGORIES="industrial_land,residential_land,commercial_land,agricultural_land,mixed_development_land,transit_oriented_land"
export REOS_LANDINTEL_VERIFY_TOP_N=20
export REOS_LANDINTEL_TIER_SCHEDULE_KM="25,50,75,100"
export REOS_LANDINTEL_POLYGLOT_LANGUAGES="en,ms,zh"
export REOS_BRAVE_SNIPPETS_PER_CANDIDATE=5
export REOS_BORDER_LATITUDE=1.45
export REOS_DISABLE_LEGACY_MIRROR=1

# Force OpenAI fallback to nano on every LandIntel sub-stage to avoid TPM saturation
export REOS_LANDINTEL_TRIAGE_FALLBACK_MODEL=gpt-4.1-nano
export REOS_LANDINTEL_QUALIFY_FALLBACK_MODEL=gpt-4.1-nano
export REOS_LANDINTEL_GRAPHRAG_FALLBACK_MODEL=gpt-4.1-nano
export REOS_LANDINTEL_POLYGLOT_FALLBACK_MODEL=gpt-4.1-nano
export REOS_OPENAI_MODEL=gpt-4.1-nano

# Pin OSRM/Overpass user-agent so Overpass doesn't 406 us
export REOS_HTTP_USER_AGENT="platform-landintel/1.0 (deliverable4)"

# ── H1 / H2 / H3 — research-grounded LandIntel enhancements ──────────────────
# H1: CRAG + FLARE + LongRAG evidence enrichment (default ON).
export REOS_H1_EVIDENCE_ENRICHMENT="${REOS_H1_EVIDENCE_ENRICHMENT:-true}"
export REOS_H1_ACTIVE_RESEARCH="${REOS_H1_ACTIVE_RESEARCH:-true}"
export REOS_H1_PDF_EXTRACT="${REOS_H1_PDF_EXTRACT:-true}"
export REOS_PDF_FETCH_MAX_PER_CANDIDATE="${REOS_PDF_FETCH_MAX_PER_CANDIDATE:-2}"

# H2.A: Multi-registry fan-out (cadastre + land registry + planning authority + zoning board + land office).
export REOS_H2_REGISTRY_FANOUT="${REOS_H2_REGISTRY_FANOUT:-true}"
# H2.B: Persistent entity capacity KG — seed-on-load + persist.
export REOS_H2_KG_SEED_ON_LOAD="${REOS_H2_KG_SEED_ON_LOAD:-true}"
export REOS_H2_KG_PERSIST="${REOS_H2_KG_PERSIST:-true}"

# H3.A: Sentinel-2 mill-footprint size proxy. Opt-in.
export REOS_H3_SENTINEL_SIZE_PROXY="${REOS_H3_SENTINEL_SIZE_PROXY:-false}"
# H3.B: ReAct loop for residual candidates. Opt-in.
export REOS_H3_REACT_LOOP="${REOS_H3_REACT_LOOP:-false}"

ANCHOR_LAT="$1"
ANCHOR_LON="$2"
CITY_LABEL="$3"
ANCHOR_LABEL="$4"
LOG_NAME="$5"
# Optional positional args (post-W19):
#   $6 — ANCHOR_POI_ID  (candidate_id to pin via --anchor-poi-id; empty = skip)
#   $7 — DEPLOYMENT_MANIFEST  (path to a YAML under config/deployments/; empty = skip)
ANCHOR_POI_ID="${6:-}"
DEPLOYMENT_MANIFEST="${7:-}"

mkdir -p logs/deliverable4

echo "=== Starting run: ${ANCHOR_LABEL} (${ANCHOR_LAT},${ANCHOR_LON}) ==="
echo "    log: logs/deliverable4/${LOG_NAME}"
echo "    anchor_poi_id: ${ANCHOR_POI_ID:-<none>}"
echo "    deployment_manifest: ${DEPLOYMENT_MANIFEST:-<none>}"
echo "    started: $(date -u +%Y-%m-%dT%H:%M:%SZ)"

EXTRA_ARGS=()
if [[ -n "${ANCHOR_POI_ID}" ]]; then
    EXTRA_ARGS+=(--anchor-poi-id "${ANCHOR_POI_ID}")
fi
if [[ -n "${DEPLOYMENT_MANIFEST}" ]]; then
    EXTRA_ARGS+=(--deployment-manifest "${DEPLOYMENT_MANIFEST}")
fi

.venv/bin/python -m src.pipeline_orchestrator \
    --anchor-site "${ANCHOR_LAT},${ANCHOR_LON}" \
    --anchor-label "${ANCHOR_LABEL}" \
    --city "${CITY_LABEL}" \
    --anchor-radius-km 100 \
    --approval-mode auto_approve_all \
    "${EXTRA_ARGS[@]}" \
    2>&1 | tee "logs/deliverable4/${LOG_NAME}"

echo "=== Finished run: ${ANCHOR_LABEL} ==="
echo "    finished: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
