#!/usr/bin/env bash
# P9.B1 — Max-power 4-anchor sweep
#
# Runs the 4 anchors in config/deployments/region_a.yaml sequentially with
# every quality knob turned up:
#
#   • Models: Claude Sonnet 4.6 on the qualify + specialist hot path,
#             Sonnet on graphrag + triage, gpt-4o as the OpenAI fallback.
#   • Workers: 12 across qualify / query / web-evidence (3× the legacy 4).
#   • Candidates: 1 200 max (200 × 6 categories) with per-category caps.
#   • Verifiers: ALL on — Sentinel-2 satellite, ReAct, KG seed-on-load,
#                KG persist, universal-IDs (Wikidata + OC + GLEIF + ROR).
#   • Polyglot: en + ms + zh + ta + hi (full Malay-region spread).
#   • Tier schedule: 25 → 50 → 75 → 100 km (full progressive radius).
#   • Verify-top-N: 60 (3× legacy) — exercises the satellite / universal-ID
#                   layers across the strongest candidates.
#
# Pre-flight: requires .env to have a working ANTHROPIC_API_KEY (this
# script will fail soft if Claude is throttled and fall back to gpt-4o).
#
# Per-anchor artefacts land under
#   data/scenarios/<slug>/runs/<RUN>/exports/
# and the cross-anchor analysis lands at
#   reports/deliverable/FOUR_ANCHOR_ANALYSIS.md
#
# Usage:
#   ./scripts/run_max_power_sweep.sh                  # all 4 anchors
#   ./scripts/run_max_power_sweep.sh --only example_site     # one anchor by slug
#   ./scripts/run_max_power_sweep.sh --skip-analysis  # no cross-anchor report

set -euo pipefail

cd "$(dirname "$0")/.."

# ── Args ────────────────────────────────────────────────────────────────────
ONLY=""
SKIP_ANALYSIS=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --only)         ONLY="$2"; shift 2 ;;
        --skip-analysis) SKIP_ANALYSIS=1; shift ;;
        --help|-h)
            sed -n '2,30p' "$0"; exit 0 ;;
        *)
            echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

# ── Load base .env ──────────────────────────────────────────────────────────
set -a
source .env
set +a

# ── MAX-POWER ENVIRONMENT ───────────────────────────────────────────────────
# Models — Sonnet 4.6 everywhere except the polyglot translator (Haiku is
# cheaper and sufficient for cross-language query expansion). OpenAI fallback
# is gpt-4o (the strong fallback, not nano) so the model floor stays high
# under a transient Anthropic outage.
export REOS_LANDINTEL_QUALIFY_MODEL=claude-sonnet-4-6
export REOS_LANDINTEL_SPECIALIST_MODEL=claude-sonnet-4-6
export REOS_LANDINTEL_GRAPHRAG_MODEL=claude-sonnet-4-6
export REOS_LANDINTEL_TRIAGE_MODEL=claude-haiku-4-5-20251001
export REOS_LANDINTEL_POLYGLOT_MODEL=claude-haiku-4-5-20251001
export REOS_LANDINTEL_QUALIFY_FALLBACK_MODEL=gpt-4o
export REOS_LANDINTEL_SPECIALIST_FALLBACK_MODEL=gpt-4o
export REOS_LANDINTEL_GRAPHRAG_FALLBACK_MODEL=gpt-4o
export REOS_LANDINTEL_TRIAGE_FALLBACK_MODEL=gpt-4.1-mini
export REOS_LANDINTEL_POLYGLOT_FALLBACK_MODEL=gpt-4.1-mini
export REOS_OPENAI_MODEL=gpt-4o

# Concurrency — 3× the legacy 4-worker pool. Sonnet's higher TPM ceiling
# can absorb this; the P6 TPM-aware fail-soft catches transient 429s.
export REOS_LANDINTEL_QUALIFY_WORKERS=12
export REOS_LANDINTEL_QUERY_WORKERS=12
export REOS_LANDINTEL_WEB_EVIDENCE_MAX_WORKERS=12

# Candidate budget — 200 per category × 6 categories = 1 200 global.
export REOS_LANDINTEL_MAX_CANDIDATES=1200
export REOS_LANDINTEL_PER_CATEGORY_MAX_CANDIDATES=200

# P9.B-fix · F3 — Max-power sweep: walk every tier without the
# early-stop epsilon. Without this, the sweep stops as soon as
# marginal yield drops below 10%, which leaves under-represented
# categories starved (the 20260602T080750Z Example Site run stopped at
# tier 2 of 4 and produced only 15 industrial_land-tagged candidates).
export REOS_LANDINTEL_TIER_EPSILON=0.0
export REOS_LANDINTEL_TIER_K_PER_CATEGORY=30

# Categories — all 6 active. The P9.A1 regex prefilter blocks any
# excluded-category leak inside the buildable land classes.
export REOS_DISCOVERY_CATEGORIES="industrial_land,residential_land,commercial_land,agricultural_land,mixed_development_land,transit_oriented_land"

# Maps provider — Google Places API (New) is the primary discovery
# provider as of 2026-06-03. BrightData is deprecated due to the
# silent-failure mode in run 20260602T160535Z (590 OK responses, 0
# records returned across 5 snapshots — billing-balance-related).
# Google Places: $200/month free credit, structured business data,
# never silent-fails. See .env section E for the cascade order.
export REOS_LANDINTEL_MAPS_PROVIDER="google_places"

# Verifiers — every layer on. The P9.A3 + P9.A4 reporting surfaces what
# actually fired so we'll see if a layer goes silent.
export REOS_LANDINTEL_VERIFY_TOP_N=60
export REOS_LANDINTEL_TIER_SCHEDULE_KM="25,50,75,100"
export REOS_USE_UNIVERSAL_IDS=1
export REOS_FACILITY_VERIFIER_VISUAL=1
export REOS_H1_EVIDENCE_ENRICHMENT=true
export REOS_H1_ACTIVE_RESEARCH=true
export REOS_H1_PDF_EXTRACT=true
export REOS_PDF_FETCH_MAX_PER_CANDIDATE=3
export REOS_H2_REGISTRY_FANOUT=true
export REOS_H2_KG_SEED_ON_LOAD=true
export REOS_H2_KG_PERSIST=true
export REOS_H3_SENTINEL_SIZE_PROXY=true
export REOS_H3_REACT_LOOP=true

# Polyglot — full Malay-region spread.
export REOS_LANDINTEL_POLYGLOT_LANGUAGES="en,ms,zh,ta,hi"

# Web evidence — 8 snippets per candidate (vs. legacy 5) for richer
# context to the LLM specialist.
export REOS_BRAVE_SNIPPETS_PER_CANDIDATE=8

# Standard infra
export REOS_REQUIRE_APPROVED_REGISTRY=1
export REOS_CIRCUIT_BREAKER_DISABLE=0
export REOS_ENABLE_MONTE_CARLO=1
export REOS_MONTE_CARLO_SIMULATIONS=1000
export REOS_LANDINTEL_ALLOW_INVENTORY_FALLBACK=1
export REOS_LANDINTEL_ALLOW_LLM_SCORING=1
export REOS_BORDER_LATITUDE=1.45
export REOS_DISABLE_LEGACY_MIRROR=1
export REOS_HTTP_USER_AGENT="platform-landintel/1.0 (max-power-sweep)"

# P6 protections — keep on
export REOS_LANDINTEL_FAIL_OPEN=false
export REOS_LANDINTEL_FAIL_SOFT_ON_TPM=true

# ── Anchors ────────────────────────────────────────────────────────────────
# Tuple format: slug|lat|lon|city_label|anchor_label|anchor_poi_id
ANCHORS=(
  "example_operator_example_example_site|10.02976|20.85758|Example Operator Example Site|Example Site A|synthetic:inventory:example"
  "example_town|10.03206|19.91224|Example Town|Example Site C|"
  "example_operator_example_example_town|10.64865|20.11371|Example Operator Example Town|Example Site B|"
  "example_park|9.92751|20.46037|Example Industrial Park|Example Site D|"
)

# Match the slug filter — short-circuit
filter_match() {
    local slug="$1"
    [[ -z "$ONLY" ]] && return 0
    [[ "$slug" == *"$ONLY"* ]] && return 0
    return 1
}

MANIFEST="config/deployments/region_a.yaml"
SWEEP_UTC="$(date -u +%Y%m%dT%H%M%SZ)"
export REOS_RUN_DIR_SUFFIX="max_power_${SWEEP_UTC}"

mkdir -p logs/max_power_sweep

echo "============================================================"
echo "  P9.B · MAX-POWER 4-ANCHOR SWEEP"
echo "  Manifest:    ${MANIFEST}"
echo "  Sweep tag:   ${SWEEP_UTC}"
echo "  Models:      Sonnet 4.6 (qualify+specialist+graphrag), Haiku 4.5 (triage+polyglot)"
echo "  Workers:     12 qualify / 12 query / 12 web-evidence"
echo "  Budget:      1 200 candidates (200/category × 6)"
echo "  Verifiers:   universal-IDs + Sentinel-2 + ReAct + KG seed/persist"
echo "  Provider:    Google Places API (New) [primary] · Overpass [fallback]"
echo "  Started:     $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "============================================================"
echo

# ── Pre-flight gate ─────────────────────────────────────────────────────────
# Run the live preflight before kicking off any per-anchor run. This catches
# the BrightData-style silent-failure case BEFORE we burn 1.5 hours of
# compute — every API key is live-verified (Google Places does a real
# searchText with maxResultCount=3; Anthropic/OpenAI/Brave/Overpass do
# canary pings). On red, abort. The runner is not allowed to proceed
# against a broken provider chain.
echo "[preflight] verifying provider chain before sweep"
if ! .venv/bin/python scripts/preflight_check.py; then
    echo
    echo "[preflight] FAILED — refusing to start sweep against broken keys" >&2
    echo "[preflight] Fix the red lines above, then re-run." >&2
    exit 3
fi
echo "[preflight] ALL GREEN — proceeding to sweep"
echo

# ── Per-anchor loop ─────────────────────────────────────────────────────────
RUN_DIRS=()
for entry in "${ANCHORS[@]}"; do
    IFS='|' read -r SLUG LAT LON CITY ANCHOR_LABEL ANCHOR_POI_ID <<<"$entry"
    filter_match "$SLUG" || { echo "[skip] $SLUG (--only $ONLY)"; continue; }

    LOG_NAME="${SWEEP_UTC}_${SLUG}.log"
    echo "------------------------------------------------------------"
    echo "  ANCHOR: ${ANCHOR_LABEL}"
    echo "  COORDS: ${LAT}, ${LON}"
    echo "  SLUG:   ${SLUG}"
    echo "  LOG:    logs/max_power_sweep/${LOG_NAME}"
    echo "  START:  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "------------------------------------------------------------"

    EXTRA_ARGS=()
    if [[ -n "${ANCHOR_POI_ID}" ]]; then
        EXTRA_ARGS+=(--anchor-poi-id "${ANCHOR_POI_ID}")
    fi
    EXTRA_ARGS+=(--deployment-manifest "${MANIFEST}")

    set +e
    .venv/bin/python -m src.pipeline_orchestrator \
        --anchor-site "${LAT},${LON}" \
        --anchor-label "${ANCHOR_LABEL}" \
        --city "${CITY}" \
        --anchor-radius-km 100 \
        --approval-mode auto_approve_all \
        "${EXTRA_ARGS[@]}" \
        2>&1 | tee "logs/max_power_sweep/${LOG_NAME}"
    RC=${PIPESTATUS[0]}
    set -e

    if [[ $RC -ne 0 ]]; then
        echo "  STATUS: FAILED (rc=$RC) — continuing to next anchor"
    else
        echo "  STATUS: ok"
    fi

    # Locate the freshly-created run dir + record it for the analysis step.
    LATEST_RUN_DIR=$(ls -td data/scenarios/${SLUG}/runs/*/ 2>/dev/null | head -n 1 | sed 's:/$::' || true)
    if [[ -n "$LATEST_RUN_DIR" ]]; then
        RUN_DIRS+=("$LATEST_RUN_DIR")
        echo "  RUN DIR: $LATEST_RUN_DIR"

        # Per-anchor honest summary + CSV (P9.A2 outputs).
        echo "  >> generating exports/RUN_SUMMARY.md + exports/candidates.csv"
        .venv/bin/python scripts/build_run_summary.py --run-dir "$LATEST_RUN_DIR" || true
        .venv/bin/python scripts/export_run_candidates.py "$LATEST_RUN_DIR" || true
    fi
    echo "  END:   $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo
done

# ── Cross-anchor comparative analysis (P9.B3) ───────────────────────────────
if [[ $SKIP_ANALYSIS -eq 0 ]] && [[ ${#RUN_DIRS[@]} -gt 1 ]]; then
    echo "============================================================"
    echo "  CROSS-ANCHOR ANALYSIS"
    echo "============================================================"
    .venv/bin/python scripts/build_comparative_analysis.py \
        --run-dirs "${RUN_DIRS[@]}" \
        --out reports/deliverable/FOUR_ANCHOR_ANALYSIS.md
fi

echo
echo "============================================================"
echo "  P9.B SWEEP COMPLETE — $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "  Anchors processed: ${#RUN_DIRS[@]}"
for d in "${RUN_DIRS[@]}"; do echo "    • $d"; done
echo "============================================================"
