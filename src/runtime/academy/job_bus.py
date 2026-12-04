"""Academy job bus implementations.

`LocalJsonJobBus` is the default compatibility implementation. It gives the
FastAPI control plane a stable asynchronous contract now, while keeping Redis
optional until production infrastructure is present.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Protocol

from src.config.settings import read_json_file, write_json_file
from src.runtime.academy.events import job_queued
from src.runtime.academy.schemas import JobEvent, RunJob, utc_now_iso


class JobBus(Protocol):
    def submit(self, job: RunJob) -> RunJob: ...
    def get(self, job_id: str) -> RunJob | None: ...
    def lease_next(self, *, worker_id: str, queue: str = "default") -> RunJob | None: ...
    def append_event(self, event: JobEvent) -> JobEvent: ...
    def events(self, job_id: str) -> list[dict[str, Any]]: ...
    def update_status(self, job_id: str, status: str, *, run_ref: str | None = None, message: str | None = None) -> RunJob | None: ...
    def cancel(self, job_id: str) -> RunJob | None: ...
    def cancel_run(self, run_ref: str) -> list[RunJob]: ...


class LocalJsonJobBus:
    def __init__(self, *, runtime_root: Path):
        self.runtime_root = Path(runtime_root)
        self.jobs_dir = self.runtime_root / "jobs"
        self.events_dir = self.runtime_root / "events"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.events_dir.mkdir(parents=True, exist_ok=True)

    def _job_path(self, job_id: str) -> Path:
        return self.jobs_dir / f"{job_id}.json"

    def _events_path(self, job_id: str) -> Path:
        return self.events_dir / f"{job_id}.json"

    def submit(self, job: RunJob) -> RunJob:
        if job.idempotency_key:
            existing = self._find_by_idempotency_key(job.idempotency_key)
            if existing is not None:
                return existing
        write_json_file(self._job_path(job.job_id), job.to_dict())
        self.append_event(job_queued(job.job_id, run_ref=job.run_ref))
        return job

    def _find_by_idempotency_key(self, key: str) -> RunJob | None:
        for path in self.jobs_dir.glob("*.json"):
            payload = read_json_file(path, default={})
            if isinstance(payload, dict) and payload.get("idempotencyKey") == key:
                return RunJob.from_dict(payload)
        return None

    def get(self, job_id: str) -> RunJob | None:
        payload = read_json_file(self._job_path(job_id), default=None)
        if not isinstance(payload, dict):
            return None
        return RunJob.from_dict(payload)

    def lease_next(self, *, worker_id: str, queue: str = "default") -> RunJob | None:
        _ = queue
        queued: list[RunJob] = []
        for path in self.jobs_dir.glob("*.json"):
            payload = read_json_file(path, default={})
            if not isinstance(payload, dict):
                continue
            job = RunJob.from_dict(payload)
            if job.status == "queued":
                queued.append(job)
        if not queued:
            return None
        priority_rank = {"high": 0, "normal": 1, "low": 2}
        queued.sort(key=lambda item: (priority_rank.get(item.priority, 1), item.created_at, item.job_id))
        job = queued[0]
        job.status = "leased"
        job.lease_owner = worker_id
        job.updated_at = utc_now_iso()
        write_json_file(self._job_path(job.job_id), job.to_dict())
        self.append_event(JobEvent(job_id=job.job_id, run_ref=job.run_ref, event_type="leased", message=f"Job leased by {worker_id}."))
        return job

    def append_event(self, event: JobEvent) -> JobEvent:
        path = self._events_path(event.job_id)
        payload = read_json_file(path, default=[])
        if not isinstance(payload, list):
            payload = []
        payload.append(event.to_dict())
        write_json_file(path, payload)
        return event

    def events(self, job_id: str) -> list[dict[str, Any]]:
        payload = read_json_file(self._events_path(job_id), default=[])
        return payload if isinstance(payload, list) else []

    def update_status(
        self,
        job_id: str,
        status: str,
        *,
        run_ref: str | None = None,
        message: str | None = None,
    ) -> RunJob | None:
        job = self.get(job_id)
        if job is None:
            return None
        job.status = status  # type: ignore[assignment]
        job.updated_at = utc_now_iso()
        if run_ref is not None:
            job.run_ref = run_ref
        write_json_file(self._job_path(job.job_id), job.to_dict())
        self.append_event(JobEvent(job_id=job.job_id, run_ref=job.run_ref, event_type=status, message=message or f"Job {status}."))
        return job

    def cancel(self, job_id: str) -> RunJob | None:
        return self.update_status(job_id, "cancelled", message="Job cancellation requested.")

    def cancel_run(self, run_ref: str) -> list[RunJob]:
        cancelled: list[RunJob] = []
        for path in self.jobs_dir.glob("*.json"):
            payload = read_json_file(path, default={})
            if not isinstance(payload, dict):
                continue
            job = RunJob.from_dict(payload)
            if job.run_ref == run_ref and job.status in {"queued", "leased", "running"}:
                updated = self.cancel(job.job_id)
                if updated is not None:
                    cancelled.append(updated)
        return cancelled


class RedisJobBus:
    """Redis-backed job bus (TD-010).

    Production-ready binding that matches the ``LocalJsonJobBus``
    contract. Adds three things that were previously missing:

      • **run_ref index** — a set per run_ref so ``cancel_run`` can
        find every job belonging to a run (the previous version was a
        documented no-op).
      • **Idempotency** — ``idempotency_key`` deduplicates submits the
        same way the local bus does; second-submit returns the
        existing job rather than queuing a duplicate.
      • **Priority queues** — submits land in ``arx:queue:<priority>``
        and lease drains high → normal → low (matching the local bus's
        priority_rank).

    The constructor accepts a pre-built client (for tests / connection
    pooling) or a URL (production path). The optional client is the
    seam tests use to inject the in-memory stub in
    `tests/test_job_bus_redis.py`.
    """

    # Key namespace constants — keep these in one place so the integration
    # tests can assert against them deterministically.
    JOB_KEY = "arx:jobs:{job_id}"
    EVENTS_KEY = "arx:events:{job_id}"
    QUEUE_KEY = "arx:queue:{priority}"
    RUN_INDEX_KEY = "arx:runref:{run_ref}"
    IDEMPOTENCY_KEY = "arx:idempotency:{key}"
    PRIORITY_ORDER = ("high", "normal", "low")

    def __init__(self, *, redis_url: str | None = None, client: Any | None = None):
        if client is not None:
            self.client = client
            return
        if redis_url is None:
            raise RuntimeError("RedisJobBus requires either redis_url or a client.")
        try:
            import redis  # type: ignore
        except ImportError as exc:  # pragma: no cover - depends on optional package
            raise RuntimeError("redis package is required for RedisJobBus") from exc
        self.client = redis.Redis.from_url(redis_url, decode_responses=True)

    # ------------------------------------------------------------------
    # Key helpers
    # ------------------------------------------------------------------

    def _job_key(self, job_id: str) -> str:
        return self.JOB_KEY.format(job_id=job_id)

    def _events_key(self, job_id: str) -> str:
        return self.EVENTS_KEY.format(job_id=job_id)

    def _queue_key(self, priority: str) -> str:
        return self.QUEUE_KEY.format(priority=priority)

    def _run_index_key(self, run_ref: str) -> str:
        return self.RUN_INDEX_KEY.format(run_ref=run_ref)

    def _idempotency_key(self, key: str) -> str:
        return self.IDEMPOTENCY_KEY.format(key=key)

    @staticmethod
    def _normalized_priority(value: str | None) -> str:
        priority = (value or "normal").strip().lower()
        return priority if priority in ("high", "normal", "low") else "normal"

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def submit(self, job: RunJob) -> RunJob:
        # TD-010 — honor idempotency_key: the first submit wins, every
        # later submit with the same key returns the existing job.
        if job.idempotency_key:
            idempotency_redis_key = self._idempotency_key(job.idempotency_key)
            existing_job_id = self.client.get(idempotency_redis_key)
            if existing_job_id:
                existing = self.get(str(existing_job_id))
                if existing is not None:
                    return existing
            # Reserve the key before persisting the job; do it atomically
            # so concurrent submits don't both think they won.
            reserved = self.client.set(idempotency_redis_key, job.job_id, nx=True)
            if not reserved:
                # Lost the race — fetch whatever the other writer claimed.
                claimed = self.client.get(idempotency_redis_key)
                existing = self.get(str(claimed)) if claimed else None
                if existing is not None:
                    return existing

        priority = self._normalized_priority(job.priority)
        self.client.hset(self._job_key(job.job_id), mapping={"payload": json.dumps(job.to_dict())})
        # TD-010 — push to a priority-specific queue. `lease_next` drains
        # high → normal → low so the priority hint is actually honored.
        self.client.lpush(self._queue_key(priority), job.job_id)
        if job.run_ref:
            self.client.sadd(self._run_index_key(job.run_ref), job.job_id)
        self.append_event(job_queued(job.job_id, run_ref=job.run_ref))
        return job

    def get(self, job_id: str) -> RunJob | None:
        raw = self.client.hget(self._job_key(job_id), "payload")
        return RunJob.from_dict(json.loads(raw)) if raw else None

    def lease_next(self, *, worker_id: str, queue: str = "default") -> RunJob | None:
        # If the caller asks for a specific queue we honor it first, then
        # fall through to the priority drain so a "default" worker still
        # sees `high` jobs ahead of `normal` and `low`.
        ordered_queues: list[str] = []
        if queue and queue not in ("default", "normal"):
            ordered_queues.append(queue)
        for priority in self.PRIORITY_ORDER:
            if priority not in ordered_queues:
                ordered_queues.append(priority)

        job_id = None
        for q in ordered_queues:
            job_id = self.client.rpop(self._queue_key(q))
            if job_id:
                break
        if not job_id:
            return None
        job = self.get(str(job_id))
        if job is None or job.status == "cancelled":
            return None
        job.status = "leased"
        job.lease_owner = worker_id
        job.updated_at = utc_now_iso()
        self.client.hset(self._job_key(job.job_id), mapping={"payload": json.dumps(job.to_dict())})
        self.append_event(JobEvent(job_id=job.job_id, run_ref=job.run_ref, event_type="leased", message=f"Job leased by {worker_id}."))
        return job

    def append_event(self, event: JobEvent) -> JobEvent:
        self.client.rpush(self._events_key(event.job_id), json.dumps(event.to_dict()))
        return event

    def events(self, job_id: str) -> list[dict[str, Any]]:
        return [json.loads(item) for item in self.client.lrange(self._events_key(job_id), 0, -1)]

    def update_status(self, job_id: str, status: str, *, run_ref: str | None = None, message: str | None = None) -> RunJob | None:
        job = self.get(job_id)
        if job is None:
            return None
        previous_run_ref = job.run_ref
        job.status = status  # type: ignore[assignment]
        job.updated_at = utc_now_iso()
        if run_ref is not None:
            job.run_ref = run_ref
        # TD-010 — maintain the run_ref index when a job's run_ref
        # changes (e.g. the worker resolves the run_ref after the
        # pipeline materializes the run directory).
        if run_ref is not None and previous_run_ref != run_ref:
            if previous_run_ref:
                self.client.srem(self._run_index_key(previous_run_ref), job_id)
            self.client.sadd(self._run_index_key(run_ref), job_id)
        self.client.hset(self._job_key(job_id), mapping={"payload": json.dumps(job.to_dict())})
        self.append_event(JobEvent(job_id=job_id, run_ref=job.run_ref, event_type=status, message=message or f"Job {status}."))
        return job

    def cancel(self, job_id: str) -> RunJob | None:
        return self.update_status(job_id, "cancelled", message="Job cancellation requested.")

    def cancel_run(self, run_ref: str) -> list[RunJob]:
        """TD-010 — cancel every active job for the given run_ref.

        Reads the per-run index (populated on submit/update) and
        cancels every queued/leased/running job belonging to the run.
        Terminal states (cancelled / completed / failed) are skipped.
        """
        if not run_ref:
            return []
        index_key = self._run_index_key(run_ref)
        job_ids_raw = self.client.smembers(index_key) or set()
        cancelled: list[RunJob] = []
        active_states = {"queued", "leased", "running"}
        for raw_job_id in job_ids_raw:
            job_id = str(raw_job_id)
            job = self.get(job_id)
            if job is None:
                # Stale index entry — clean it up so the next cancel_run
                # doesn't walk dead pointers.
                self.client.srem(index_key, job_id)
                continue
            if job.status not in active_states:
                continue
            updated = self.cancel(job_id)
            if updated is not None:
                cancelled.append(updated)
        return cancelled


def build_job_bus(*, data_root: Path) -> JobBus:
    redis_url = os.getenv("REOS_REDIS_URL") or os.getenv("REDIS_URL")
    if redis_url and os.getenv("REOS_ACADEMY_BUS", "local").strip().lower() == "redis":
        return RedisJobBus(redis_url=redis_url)
    return LocalJsonJobBus(runtime_root=Path(data_root) / "runtime" / "academy")
