#!/usr/bin/env bash
#
# Stop a live run started by scripts/run_live_12h.sh — gracefully kills the
# swarm daemon + the Academy worker. The budget ledger + KG persist, so the
# next run resumes the continent walk where it left off.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGDIR="$ROOT/logs"

# Single-pid files (swarm daemon, legacy single worker).
for name in swarm worker; do
  f="$LOGDIR/$name.pid"
  if [ -f "$f" ]; then
    pid="$(cat "$f" 2>/dev/null || true)"
    if [ -n "${pid:-}" ] && kill "$pid" 2>/dev/null; then
      echo "stopped $name (PID $pid)"
    fi
    rm -f "$f"
  fi
done
# N-worker pid list (run_live_12h.sh WORKERS>1).
if [ -f "$LOGDIR/worker.pids" ]; then
  while read -r pid; do
    [ -n "${pid:-}" ] && kill "$pid" 2>/dev/null && echo "stopped worker (PID $pid)"
  done < "$LOGDIR/worker.pids"
  rm -f "$LOGDIR/worker.pids"
fi

# Belt-and-suspenders in case the pid files were lost.
pkill -f "src.runtime.swarm" 2>/dev/null || true
pkill -f "src.runtime.academy.worker" 2>/dev/null || true

echo "live run stopped (budget ledger + KG persist; safe to relaunch)."
