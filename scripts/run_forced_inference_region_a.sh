#!/usr/bin/env bash
# P2 — Forced-Inference Runner (HARD ZERO agricultural + mixed-development, 100 km Region A-Example Site)
#
# Wraps `deliverable4_runner.sh` with three substantive changes:
#   1. Manifest:   `config/deployments/region_a_forced_inference.yaml`
#                  (agricultural_land=0 / mixed_development_land=0 quotas — see manifest comments).
#   2. Anchor:     Example Operator Example Site (10.02976, 20.85758) by default; override
#                  via positional args.
#   3. Output:     stamped under `runs/forced_inference_<UTC>/` so the
#                  baseline run at `runs/20260525T174352Z/` stays intact
#                  for the side-by-side comparison report.
#
# Acceptance after the run completes:
#   - `approved_candidate_registry.json` has `agricultural_land.approved == 0` AND
#     `mixed_development_land.approved == 0`.
#   - At least one approved candidate in EACH of industrial_land /
#     residential_land / commercial_land / transit_oriented_land.
#   - Report generated via `scripts/build_forced_inference_report.py`.
#
# Usage:
#     ./scripts/run_forced_inference_region_a.sh \\
#         [ANCHOR_LAT] [ANCHOR_LON] [CITY_LABEL] [ANCHOR_LABEL]
#
# All positional args optional — defaults match the Example Site anchor used
# in region_a_forced_inference.yaml.

set -euo pipefail

cd "$(dirname "$0")/.."

ANCHOR_LAT="${1:-10.02976}"
ANCHOR_LON="${2:-20.85758}"
CITY_LABEL="${3:-Example Operator Example Site}"
ANCHOR_LABEL="${4:-Example Site A (forced inference, HARD ZERO agricultural+mixed-development)}"
LOG_NAME="run_forced_inference_example_site_$(date -u +%Y%m%dT%H%M%SZ).log"
MANIFEST="config/deployments/region_a_forced_inference.yaml"

# Pin the anchor POI id so the orchestrator doesn't pick a different
# manifest entry (e.g. PEERP / PEERQ / PEERR).
ANCHOR_POI_ID="synthetic:inventory:example"

echo "=== FORCED INFERENCE — HARD ZERO agricultural + mixed-development — Region A-Example Site 100 km ==="
echo "    manifest: ${MANIFEST}"
echo "    anchor:   ${ANCHOR_LABEL}  (${ANCHOR_LAT},${ANCHOR_LON})"
echo "    log:      logs/deliverable4/${LOG_NAME}"
echo "    started:  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo

# Run-output dir suffix — written into the same scenario folder so the
# baseline `20260525T174352Z` run stays untouched.
export REOS_RUN_DIR_SUFFIX="forced_inference"

# Delegate to the canonical runner with the new manifest. All env vars
# in deliverable4_runner.sh (H1/H2/H3 flags, sweet-spot envelope, etc.)
# carry through unchanged.
./scripts/deliverable4_runner.sh \
    "${ANCHOR_LAT}" \
    "${ANCHOR_LON}" \
    "${CITY_LABEL}" \
    "${ANCHOR_LABEL}" \
    "${LOG_NAME}" \
    "${ANCHOR_POI_ID}" \
    "${MANIFEST}"

echo
echo "=== Run complete. Generating FORCED_INFERENCE_REPORT.md ==="
.venv/bin/python scripts/build_forced_inference_report.py

echo "=== Done. Report at reports/deliverable/FORCED_INFERENCE_REPORT.md ==="
