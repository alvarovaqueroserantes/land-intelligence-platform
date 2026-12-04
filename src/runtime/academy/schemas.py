"""Schemas for the Academy execution bus."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

JobType = Literal[
    "pipeline", "landintel", "land_discovery", "tribunal", "what_if", "meta_tool"
]
JobPriority = Literal["low", "normal", "high"]
JobStatus = Literal["queued", "leased", "running", "completed", "failed", "cancelled"]


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@dataclass
class RunJob:
    job_type: JobType
    scenario_id: str | None = None
    run_ref: str | None = None
    source_run_ref: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    priority: JobPriority = "normal"
    idempotency_key: str | None = None
    job_id: str = field(default_factory=lambda: uuid4().hex)
    status: JobStatus = "queued"
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    testing_mode: bool = False
    lease_owner: str | None = None
    tenant_id: str = "default"
    workspace_id: str = "default"
    project_id: str = "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "jobId": self.job_id,
            "jobType": self.job_type,
            "scenarioId": self.scenario_id,
            "runRef": self.run_ref,
            "sourceRunRef": self.source_run_ref,
            "payload": self.payload,
            "priority": self.priority,
            "idempotencyKey": self.idempotency_key,
            "status": self.status,
            "createdAt": self.created_at,
            "updatedAt": self.updated_at,
            "testingMode": self.testing_mode,
            "leaseOwner": self.lease_owner,
            "tenantId": self.tenant_id,
            "workspaceId": self.workspace_id,
            "projectId": self.project_id,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RunJob":
        return cls(
            job_id=str(payload.get("jobId") or payload.get("job_id") or uuid4().hex),
            job_type=str(payload.get("jobType") or payload.get("job_type") or "pipeline"),  # type: ignore[arg-type]
            scenario_id=payload.get("scenarioId"),
            run_ref=payload.get("runRef"),
            source_run_ref=payload.get("sourceRunRef"),
            payload=dict(payload.get("payload") or {}),
            priority=str(payload.get("priority") or "normal"),  # type: ignore[arg-type]
            idempotency_key=payload.get("idempotencyKey"),
            status=str(payload.get("status") or "queued"),  # type: ignore[arg-type]
            created_at=str(payload.get("createdAt") or utc_now_iso()),
            updated_at=str(payload.get("updatedAt") or utc_now_iso()),
            testing_mode=bool(payload.get("testingMode", False)),
            lease_owner=payload.get("leaseOwner"),
            tenant_id=str(payload.get("tenantId") or "default"),
            workspace_id=str(payload.get("workspaceId") or "default"),
            project_id=str(payload.get("projectId") or "default"),
        )


@dataclass
class JobEvent:
    job_id: str
    event_type: str
    message: str
    run_ref: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    event_id: str = field(default_factory=lambda: uuid4().hex)
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "eventId": self.event_id,
            "jobId": self.job_id,
            "runRef": self.run_ref,
            "eventType": self.event_type,
            "message": self.message,
            "payload": self.payload,
            "createdAt": self.created_at,
        }


@dataclass
class ArtifactPointer:
    artifact_id: str
    uri: str
    media_type: str
    checksum_sha256: str | None = None


@dataclass
class WorkerHeartbeat:
    worker_id: str
    queue: str
    resource_class: str
    status: str = "ready"
    updated_at: str = field(default_factory=utc_now_iso)


@dataclass
class JobLease:
    job_id: str
    worker_id: str
    leased_at: str = field(default_factory=utc_now_iso)
    ttl_seconds: int = 300

