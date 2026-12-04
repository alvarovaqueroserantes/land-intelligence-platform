# Platform LandIntel — Runtime & SaaS Transition Layer

**Last Updated:** 2026-05-25
**Audience:** engineers, architects, DevOps.

This document describes the `src/runtime/` module family. Originally a transitional layer wrapping the PoC execution model, it now also hosts the production-grade scaffolding for the unified workflow: [`CognitiveCircuitBreaker`](../../src/runtime/circuit_breaker.py) and [`WorkflowTelemetry`](../../src/runtime/workflow_telemetry.py).

## Module index (2026-05-25)

| Package | Module | Role |
|---|---|---|
| `academy/` | (see Module Inventory below) | Job bus + worker (Redis target) |
| `artifacts/` | `store.py`, s3_store.py | Local + S3-compatible artifact store |
| `circuit_breaker.py` | — | Cognitive Circuit Breaker between Sub-Phase 1.3 and 1.4 |
| `graphectory/` | `state_graph_auditor.py`, `consensus_detector.py`, `evidence_coverage.py`, `semantic_checks.py` | Post-tribunal semantic audit |
| `halo/` | `dag.py`, `scheduler.py`, `executor.py`, `resource_model.py`, `cache_keys.py` | Pipeline DAG model + scheduler |
| `persistence/` | `postgres.py` | Postgres adapter (multi-tenant) |
| `policy/` | `engine.py`, `rules.py`, `decision_log.py`, `schemas.py` | Bounded-Agentic policy engine |
| `runs/` | repository.py | Run repository facade (artifact paths, catalogs) |
| `security/` | `auth.py` | API-key + OIDC-compatible auth + RBAC dependencies |
| `topaz/` | `router.py` | LLM model routing decisions + audit log |
| `workflow_telemetry.py` | — | `<run_dir>/logs/workflow.jsonl` structured event emitter |

---

## Design Philosophy

The runtime layer follows a **compatibility-first migration strategy**:

1. Define stable interface contracts (Python ABCs and Pydantic schemas)
2. Implement a local adapter that preserves the existing file-based behavior
3. The platform continues to work exactly as before — no regressions
4. Production infrastructure adapters are swapped in at the binding layer without changing business logic
5. Each subsystem migrates independently; the platform is never in a half-migrated broken state

This approach allows the PoC to remain a fully working development environment while the SaaS infrastructure is built around it.

---

## Module Inventory

### Academy — Job Execution Bus (`src/runtime/academy/`)

**Purpose:** Decouple job submission from execution. Operators submit pipeline, LandIntel, and tribunal jobs through a stable job contract; workers pick them up and execute them.

| File | Role |
|---|---|
| `schemas.py` | `AcademyJob`, `JobStatus`, `JobType` Pydantic models |
| `job_bus.py` | `AcademyJobBus` — submit, lease, complete, cancel jobs |
| `worker.py` | `python -m src.runtime.academy.worker` — job worker process |
| `executor.py` | Maps job types to subprocess execution |
| `events.py` | Job event stream (submitted, leased, progress, completed, failed, cancelled) |
| `mailbox.py` | Per-run message mailbox for cancellation and operator signals |
| `locks.py` | Worker lease locking |

**Current implementation:** Local JSON file bus under `data/runtime/academy/`  
**Production target:** Redis Streams with durable worker fleet

**Activation:** Set `REOS_EXECUTION_BACKEND=academy`. Without this, existing routes use direct subprocess execution.

**Supported job types:**
- `pipeline` — runs `src.pipeline_orchestrator`
- `landintel` — runs LandIntel maps sweep
- `tribunal` — runs LangGraph tribunal workflow
- `meta_tool` — reserved for scheduled meta-operations (e.g., nightly MARL training)

---

### Artifact Store (src/runtime/artifacts/)

**Purpose:** Abstract all artifact read/write operations behind a storage interface.

| File | Role |
|---|---|
| `store.py` | `LocalArtifactStore` — reads from `data/scenarios/` file system |
| s3_store.py | `S3ArtifactStore` — adapter interface for S3-compatible object storage |

`LocalArtifactStore` provides:
- Artifact catalog with file URI, media type, byte size, and SHA-256 checksum
- Artifact path resolution for a given run reference
- Exposed on `GET /api/v1/site/runs/{run_ref}/artifacts`

**Production target:** S3-compatible object storage (AWS S3, GCS, MinIO)

---

### Run Repository (src/runtime/runs/)

**Purpose:** Abstract run metadata reads behind a repository interface.

| File | Role |
|---|---|
| repository.py | `RunRepository` — reads from `data/scenarios/` manifests |

`RunRepository` provides:
- Run summary list with status, mode, anchor metadata
- Single run summary
- City manifest management

**Production target:** Postgres read models with object storage pointers

---

### Halo — Pipeline DAG Scheduler (`src/runtime/halo/`)

**Purpose:** Define the pipeline as a formal DAG with resource requirements and execution contracts.

| File | Role |
|---|---|
| `dag.py` | `PipelineDAG`, `DAGNode` — stage dependency graph |
| `scheduler.py` | `build_pipeline_dag()` — constructs the canonical pipeline DAG |
| `executor.py` | DAG executor (not in production path yet) |
| `resource_model.py` | CPU/GPU/memory resource requirements per stage |
| `cache_keys.py` | Content-hash cache key computation per stage |

The DAG manifest is written into `artifact_manifest.json` for every run, making the exact execution graph auditable.

**Production target:** Scheduler-backed distributed CPU/GPU node execution with per-stage resource allocation

---

### Topaz — Model Router (`src/runtime/topaz/`)

**Purpose:** Route LLM calls through a cost/latency-aware router with budget enforcement.

| File | Role |
|---|---|
| `router.py` | `TopazRouter` — logs model routing decisions |

All LLM factory calls in the pipeline and tribunal pass through the Topaz router. Routing decisions are written to `data/runtime/topaz/llm_calls.jsonl`.

**Current implementation:** Decision logging only  
**Production target:** Budget-aware routing with cost caps, latency SLOs, and fallback model selection

---

### Bounded-Agentic Policy Engine (`src/runtime/policy/`)

**Purpose:** Gate autonomous AI actions (pipeline launch, tribunal launch, LandIntel sweep) against policy rules before execution.

| File | Role |
|---|---|
| `engine.py` | `PolicyEngine` — evaluates rules and returns decisions |
| `rules.py` | Hard and soft policy rule definitions |
| `schemas.py` | `PolicyDecision`, `PolicyCheckResult` models |
| `decision_log.py` | Audit log of policy decisions |

Policy checks:
- Validate anchor coordinates are within reasonable bounds
- Validate search radius against configured maximum
- Block tribunal launch when no math artifacts exist
- Rate-limit LandIntel sweeps per run

All pipeline and tribunal launch routes return `policyDecisions` in their response payloads, making every automated decision auditable.

**Current implementation:** Hard/soft checks; no RBAC enforcement  
**Production target:** Full Bounded-Agentic RBAC with tenant isolation

---

### Graphectory — Semantic Auditor (`src/runtime/graphectory/`)

**Purpose:** Post-hoc semantic quality evaluation of tribunal outputs.

| File | Role |
|---|---|
| `state_graph_auditor.py` | `StateGraphAuditor` — orchestrates semantic audit |
| `semantic_checks.py` | Individual semantic check functions |
| `consensus_detector.py` | Detects CFO/Risk consensus or persistent disagreement |
| `evidence_coverage.py` | Measures evidence citation coverage in agent arguments |

Graphectory reads `debate_transcript.json` and `investment_verdict.json` and produces a structured semantic audit report. Persisted audit results are served by `GET /api/v1/runs/{run_ref}/semantic-audit`.

When no persisted audit exists, FastAPI computes a best-effort audit from available tribunal artifacts.

**Current status:** Operational but not in the critical decision path; advisory output only

---

### Postgres Persistence (`src/runtime/persistence/`)

**Purpose:** Production read model for run metadata.

| File | Role |
|---|---|
| `postgres.py` | Postgres schema definition and adapter interface |

**Current status:** Schema defined; not the default; SQLite used for `field_feedback` table  
**Production target:** Default run/job/feedback store for multi-tenant deployments

---

### Security (`src/runtime/security/`)

**Purpose:** Authentication and authorization.

| File | Role |
|---|---|
| `auth.py` | API-key extraction; OIDC-compatible claim extraction |

**Current status:**
- `REOS_MCP_API_KEY` enforced on MCP routes via FastAPI middleware
- OIDC claim extraction present in `auth.py`
- No route-level RBAC enforcement yet
- No token signature validation

**Production target:** Full OIDC signature validation + RBAC per route + tenant-scoped data access

---

## Activation Summary

| Feature | Environment Variable | Default |
|---|---|---|
| Academy job bus | `REOS_EXECUTION_BACKEND=academy` | `local` (subprocess) |
| Redis job bus | `REOS_REDIS_URL=redis://...` | unset |
| MCP API key auth | `REOS_MCP_API_KEY=<key>` | unset (no auth) |
| Postgres adapter | Requires code binding | unset |
| S3 store | Requires code binding | unset |

---

## Migration Checklist

For a production SaaS deployment, the following work is required:

- [ ] Bind `AcademyJobBus` to Redis Streams
- [ ] Implement worker process termination (currently cooperative only)
- [ ] Bind `LocalArtifactStore` interface to S3-compatible store
- [ ] Bind `RunRepository` to Postgres read models
- [ ] Implement OIDC signature validation in `auth.py`
- [ ] Enforce RBAC on all FastAPI routes
- [ ] Implement tenant-scoped data isolation
- [ ] Activate Topaz budget enforcement (cost caps, latency SLOs)
- [ ] Schedule MARL training as nightly Academy meta-tool job
- [ ] Migrate `field_feedback` SQLite table to Postgres

---

## References

Dated records in docs-vault:

- Architecture Overview (2026-07-06)
- System Diagrams (2026-07-06)
- Module Map (2026-07-06)
- Maturity Assessment (2026-07-06)
- Known Limitations (2026-07-13)
