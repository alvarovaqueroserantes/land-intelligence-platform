#!/usr/bin/env bash
#
# One-command launcher for the Autonomous Asset Swarm (M7).
#
# SAFE BY DEFAULT: with no env overrides the swarm runs a single SHADOW cycle —
# it plans regions/types/experts and reads KG priors but spends nothing and
# submits no jobs. This is the dry-run that proves the loop before any spend.
#
# Live, budget-capped multi-hour run (only after `make preflight` is green and
# the KG is migrated):
#
#   REOS_SWARM_ENABLED=1 \
#   REOS_SWARM_MODE=live \
#   REOS_SWARM_REGION_SOURCE=global \
#   REOS_SWARM_DAILY_BUDGET_UNITS=200 \
#   REOS_SWARM_DAILY_USD_CEILING=25 \
#   bash scripts/run_swarm.sh --daemon
#
# The daily USD kill-switch (REOS_SWARM_DAILY_USD_CEILING) pauses the swarm for
# the UTC day on breach; watch spend/throughput live in the cockpit Mission
# Control tab (/swarm). See docs/operations/swarm-runbook.md.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-.venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="python"
fi

# Optional named profile (config/swarm_profiles/<name>.yaml). Profile values use
# setdefault semantics, so any env var already set by the operator wins.
if [ -n "${SWARM_PROFILE:-}" ]; then
  echo "Applying swarm profile: ${SWARM_PROFILE}"
  eval "$("$PY" -m src.runtime.swarm.profiles --export "${SWARM_PROFILE}")"
fi

echo "Platform Autonomous Asset Swarm launcher"
echo "  enabled=${REOS_SWARM_ENABLED:-0}  mode=${REOS_SWARM_MODE:-shadow}  region_source=${REOS_SWARM_REGION_SOURCE:-fixed}"
echo "  budget_units=${REOS_SWARM_DAILY_BUDGET_UNITS:-0}  usd_ceiling=${REOS_SWARM_DAILY_USD_CEILING:-0}"
echo "  region_concurrency=${REOS_SWARM_REGION_CONCURRENCY:-1}  desk_concurrency=${REOS_SWARM_DESK_CONCURRENCY:-1}"
echo "  (override via env; see the header of this script + docs/operations/swarm-runbook.md)"
echo

exec "$PY" -m src.runtime.swarm "$@"
