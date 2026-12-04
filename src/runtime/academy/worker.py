"""Academy worker entry point.

This is a production-shape skeleton. The existing FastAPI routes still use
local subprocess execution by default; workers can be wired to the same service
functions once Redis infrastructure is enabled.
"""
from __future__ import annotations

import argparse
import time
from uuid import uuid4

# Load `.env` up-front so a worker started bare (`python -m
# src.runtime.academy.worker`) has the API keys + DB creds before it executes
# any pipeline job, instead of relying on a downstream import to do it.
from dotenv import load_dotenv

load_dotenv()

# Discovery pipelines the worker executes share the same deep async/provider
# stack as the daemon — give them recursion headroom too (see recursion.py).
from src.runtime.recursion import ensure_recursion_headroom  # noqa: E402

ensure_recursion_headroom()

from src.config.settings import config  # noqa: E402
from src.runtime.academy.job_bus import build_job_bus
from src.runtime.academy.executor import execute_job
from src.runtime.academy.schemas import JobEvent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run an Academy worker.")
    parser.add_argument("--queue", choices=("cpu", "gpu", "default"), default="default")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--idle-sleep", type=float, default=2.0)
    args = parser.parse_args(argv)

    bus = build_job_bus(data_root=config.Paths.BASE_DIR / "data")
    worker_id = f"{args.queue}-{uuid4().hex[:8]}"
    # Startup log — workers producing 0-byte log files was a known issue.
    # This log confirms the worker started, loaded its bus, and began polling.
    print(
        f"[academy-worker] worker_id={worker_id} queue={args.queue} "
        f"once={args.once} idle_sleep={args.idle_sleep}s started",
        flush=True,
    )
    while True:
        job = bus.lease_next(worker_id=worker_id, queue=args.queue)
        if job is None:
            if args.once:
                return 0
            time.sleep(args.idle_sleep)
            continue
        if job.status == "cancelled":
            bus.append_event(
                JobEvent(
                    job_id=job.job_id,
                    run_ref=job.run_ref,
                    event_type="cancelled",
                    message="Worker skipped cancelled job.",
                )
            )
            if args.once:
                return 0
            continue
        bus.update_status(job.job_id, "running", message=f"Worker {worker_id} started job.")
        try:
            result = execute_job(job)
            bus.update_status(
                job.job_id,
                "completed",
                run_ref=str(result.get("runRef") or job.run_ref) if isinstance(result, dict) else job.run_ref,
                message="Worker completed job.",
            )
        except Exception as exc:
            bus.update_status(job.job_id, "failed", message=str(exc))
            if args.once:
                return 1
        if args.once:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
