"""
Run-aware logging and status tracking utilities.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
import sys
from typing import Any, Optional

from src.config.runtime import RunContext, upsert_run_manifest
from src.config.settings import utc_now_iso, write_json_file


LOG_FORMAT = "%(asctime)s - [%(levelname)s] - %(name)s: %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str) -> logging.Logger:
    """Return a named logger with a console fallback for non-orchestrated usage."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    root_logger = logging.getLogger()
    if not root_logger.handlers and not logger.handlers:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT))
        logger.addHandler(console_handler)

    return logger


def initialize_run_logging(run_context: RunContext) -> None:
    """Attach console + file handlers for a specific pipeline run."""
    run_context.create_dirs()
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers.clear()
    for logger_obj in logging.root.manager.loggerDict.values():
        if isinstance(logger_obj, logging.Logger):
            logger_obj.handlers.clear()

    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(run_context.pipeline_log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)


@dataclass
class RunStatusTracker:
    run_context: RunContext
    started_at: Optional[str] = None
    metric_crs: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)

    def _write_status_file(
        self,
        *,
        state: str,
        progress_pct: int,
        current_stage: str,
        error_message: Optional[str] = None,
        finished_at: Optional[str] = None,
        process_id: Optional[int] = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        payload = {
            "state": state,
            "progress_pct": int(progress_pct),
            "current_stage": current_stage,
            "started_at": self.started_at,
            "updated_at": now,
            "finished_at": finished_at,
            "city_name": self.run_context.city_name,
            "city_slug": self.run_context.city_slug,
            "run_ref": self.run_context.run_ref,
            "run_id": self.run_context.run_id,
            "storage_mode": self.run_context.storage_mode,
            "metric_crs": self.metric_crs,
            "base_crs": self.run_context.base_crs,
            "process_id": int(process_id) if process_id is not None else None,
            "error_message": error_message,
        }
        payload.update(self.extra)
        write_json_file(self.run_context.run_status_path, payload)
        upsert_run_manifest(
            self.run_context,
            status=state,
            progress_pct=int(progress_pct),
            current_stage=current_stage,
            error_message=error_message,
            metric_crs=self.metric_crs,
            process_id=process_id,
            started_at=self.started_at,
            finished_at=finished_at,
            extra=self.extra,
        )
        return payload

    def queue(self, process_id: Optional[int] = None) -> dict[str, Any]:
        return self._write_status_file(
            state="queued",
            progress_pct=0,
            current_stage="Queued",
            process_id=process_id,
        )

    def start(self, current_stage: str = "Initializing pipeline", progress_pct: int = 0) -> dict[str, Any]:
        if self.started_at is None:
            self.started_at = utc_now_iso()
        return self._write_status_file(
            state="running",
            progress_pct=progress_pct,
            current_stage=current_stage,
            process_id=os.getpid(),
        )

    def update(
        self,
        *,
        progress_pct: int,
        current_stage: str,
        metric_crs: Optional[str] = None,
    ) -> dict[str, Any]:
        if metric_crs is not None:
            self.metric_crs = metric_crs
        if self.started_at is None:
            self.started_at = utc_now_iso()
        return self._write_status_file(
            state="running",
            progress_pct=progress_pct,
            current_stage=current_stage,
            process_id=os.getpid(),
        )

    def complete(self, current_stage: str = "Pipeline completed", progress_pct: int = 100) -> dict[str, Any]:
        if self.started_at is None:
            self.started_at = utc_now_iso()
        return self._write_status_file(
            state="completed",
            progress_pct=progress_pct,
            current_stage=current_stage,
            finished_at=utc_now_iso(),
            process_id=os.getpid(),
        )

    def fail(self, error_message: str, *, progress_pct: int, current_stage: str) -> dict[str, Any]:
        if self.started_at is None:
            self.started_at = utc_now_iso()
        return self._write_status_file(
            state="failed",
            progress_pct=progress_pct,
            current_stage=current_stage,
            error_message=error_message,
            finished_at=utc_now_iso(),
            process_id=os.getpid(),
        )


def seed_run_status(run_context: RunContext, process_id: Optional[int] = None) -> dict[str, Any]:
    """Create or refresh the queued status before the subprocess starts."""
    tracker = RunStatusTracker(run_context=run_context)
    return tracker.queue(process_id=process_id)
