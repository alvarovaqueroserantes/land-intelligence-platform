#!/usr/bin/env bash
#
# One-command LIVE multi-hour SE-Asia run — no tmux needed.
#
# Starts the two processes a live run requires, both detached via `nohup` with
# timestamped logs, and arms `caffeinate` so macOS does not sleep mid-run:
#   1. the Academy worker  — executes the real pipeline + writes Neo4j
#   2. the swarm daemon     — the autonomous loop (se_asia profile, LIVE)
#
# Prereqs (see docs/operations/swarm-runbook.md): `.env` filled (incl.
# REOS_KG_STORE=neo4j + AuraDB creds), `make preflight` green, KG migrated.
#
# Usage:
#   bash scripts/run_live_12h.sh                 # se_asia profile, LIVE
#   SWARM_PROFILE=se_asia bash scripts/run_live_12h.sh
#   REOS_SWARM_DAILY_USD_CEILING=15 bash scripts/run_live_12h.sh   # tighter cap
# Stop:
#   bash scripts/stop_live.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-.venv/bin/python}"
[ -x "$PY" ] || PY="python"

LOGDIR="$ROOT/logs"          # gitignored
mkdir -p "$LOGDIR"
TS="$(date +%Y%m%dT%H%M%SZ)"
WORKER_LOG="$LOGDIR/worker_$TS.log"
SWARM_LOG="$LOGDIR/swarm_$TS.log"

PROFILE="${SWARM_PROFILE:-se_asia}"
MODE="${REOS_SWARM_MODE:-live}"
echo "Platform live run launcher — profile=$PROFILE  mode=$MODE  python=$PY"

# Apply the profile to THIS shell so the Academy worker(s) — which spawn the
# pipeline that does discovery + the cross-run KG write-back + Google enrichment
# — inherit REOS_KG_STORE, REOS_KG_CROSS_RUN_WRITEBACK, the Google flags, etc.
# (run_swarm.sh applies the profile to the daemon, but the workers are separate
# processes). Lock the live mode FIRST so the profile's setdefault `shadow` can't
# override the operator's intent; operator-exported vars + .env still win.
export REOS_SWARM_MODE="$MODE"
if PROFILE_EXPORTS="$("$PY" -m src.runtime.swarm.profiles --export "$PROFILE" 2>/dev/null)"; then
  eval "$PROFILE_EXPORTS"
fi
export SWARM_PROFILE="$PROFILE"
echo "profile applied to worker env — kg_store=${REOS_KG_STORE:-<unset>}  writeback=${REOS_KG_CROSS_RUN_WRITEBACK:-<unset>}"

# 1) Academy worker(s) — run pipeline_orchestrator → LandIntel → KG persist.
#    WORKERS>1 needs the Redis bus (atomic job claim); the local JSON bus is
#    single-worker-safe, so we force 1 worker there to avoid double-processing.
WORKERS="${WORKERS:-1}"
if [ "$WORKERS" -gt 1 ] && [ "${REOS_ACADEMY_BUS:-local}" != "redis" ]; then
  echo "WARNING: WORKERS=$WORKERS but REOS_ACADEMY_BUS!=redis — the local JSON bus has no"
  echo "         atomic job claim (parallel workers would double-process). Forcing WORKERS=1."
  echo "         Parallel workers: export REOS_ACADEMY_BUS=redis + REOS_REDIS_URL + run redis-server."
  WORKERS=1
fi
: > "$LOGDIR/worker.pids"
for i in $(seq 1 "$WORKERS"); do
  WLOG="$LOGDIR/worker${i}_$TS.log"
  nohup "$PY" -m src.runtime.academy.worker --queue default > "$WLOG" 2>&1 &
  echo "$!" >> "$LOGDIR/worker.pids"
  echo "  worker $i  PID $!  →  $WLOG"
done
echo "bus=${REOS_ACADEMY_BUS:-local}  workers=$WORKERS"

# 2) Swarm daemon — the autonomous loop (env overrides win over the profile).
SWARM_PROFILE="$PROFILE" REOS_SWARM_MODE="$MODE" \
  nohup bash "$ROOT/scripts/run_swarm.sh" --daemon > "$SWARM_LOG" 2>&1 &
SWARM_PID=$!
echo "$SWARM_PID" > "$LOGDIR/swarm.pid"

# 3) Keep macOS awake until the daemon exits (idle + system sleep).
if command -v caffeinate >/dev/null 2>&1; then
  nohup caffeinate -is -w "$SWARM_PID" > /dev/null 2>&1 &
  echo "caffeinate armed — the Mac stays awake until the daemon stops."
fi

sleep 3
echo
echo "  daemon  PID $SWARM_PID  →  $SWARM_LOG"
echo
echo "  watch:   tail -f $SWARM_LOG"
echo "           tail -f $LOGDIR/worker*_$TS.log"
echo "  cockpit: http://localhost:3077/swarm   (start API + frontend separately)"
echo "  stop:    bash scripts/stop_live.sh"
