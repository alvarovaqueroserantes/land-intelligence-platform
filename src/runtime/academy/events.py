"""Event helpers for Academy jobs."""
from __future__ import annotations

from src.runtime.academy.schemas import JobEvent


def job_queued(job_id: str, *, run_ref: str | None = None) -> JobEvent:
    return JobEvent(job_id=job_id, run_ref=run_ref, event_type="queued", message="Job queued.")


def job_started(job_id: str, *, run_ref: str | None = None) -> JobEvent:
    return JobEvent(job_id=job_id, run_ref=run_ref, event_type="started", message="Job started.")


def job_completed(job_id: str, *, run_ref: str | None = None, payload: dict | None = None) -> JobEvent:
    return JobEvent(job_id=job_id, run_ref=run_ref, event_type="completed", message="Job completed.", payload=payload or {})


def job_failed(job_id: str, message: str, *, run_ref: str | None = None) -> JobEvent:
    return JobEvent(job_id=job_id, run_ref=run_ref, event_type="failed", message=message)

