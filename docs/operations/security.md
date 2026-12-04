# Security

## Contents

- [Secrets and Credentials](#secrets-and-credentials)
- [Network Egress](#network-egress)
- [Local File Access Risks](#local-file-access-risks)
- [HTTP Surface Risks](#http-surface-risks)
- [Data Handling](#data-handling)

## Secrets and Credentials

Verified secret-bearing environment variables include:

```text
CLAUDE_API_KEY
ANTHROPIC_API_KEY
OPENAI_API_KEY
OPEN_AI_API_KEY
GOOGLE_MAPS_API_KEY
BRAVE_SEARCH_API_KEY
HF_TOKEN
HUGGINGFACEHUB_API_TOKEN
```

These are consumed by:

- Anthropic-backed agentic services
- OpenAI fallback chat and agentic services when `REOS_LLM_FALLBACK_ENABLED=1`
- Next.js chat routes and FastAPI-backed operator routes
- Google Places anchored POI discovery
- Brave Search web evidence and market-research calls
- optional Hugging Face embedding downloads

This documentation does not reproduce any secret values.

## Network Egress

The codebase can reach external services for:

- Overpass / OSM extraction
- Open Topo Data elevation fallback
- Anthropic Claude APIs
- OpenAI chat completions APIs
- Brave Search API
- optional DDGS fallback search
- Hugging Face model downloads
- optional DDGS web search inside the MCP server

Security consequence:

- local execution is not fully offline unless those paths are disabled or cached

## Local File Access Risks

The system is strongly file-based and expects direct read/write access to:

- `data/`
- `cache/`
- `.venv/`

FastAPI can spawn local Python subprocesses and read repository-local artifacts. The active Next.js operator routes proxy that backend over HTTP, but the overall platform is still tightly coupled to the machine filesystem.

## HTTP Surface Risks

Verified risks in the current implementation:

- no authentication was found on Next.js API routes
- no authentication was found on the FastAPI endpoints
- `DELETE /api/runs` performs filesystem deletion when given a run reference
- FastAPI execution routes can trigger pipeline, tribunal, and LandIntel execution

New partial mitigation:

- Pipeline and site-run launches now pass through Bounded-Agentic policy checks for coordinate and radius validity.
- Tribunal launch now passes through a bounded policy check that blocks explicitly running/failed/cancelled traces.
- Cancel requests are recorded through a mailbox API instead of deleting run state.
- `REOS_AUTH_MODE=api_key` can enforce an `x-api-key` header.
- `REOS_AUTH_MODE=oidc` can extract bearer-token claims for tenant/workspace/project context when JWT validation is handled upstream.

These checks are not a substitute for authentication or RBAC.

The FastAPI app does limit CORS origins to local development hosts:

- `http://localhost:3077`
- `http://localhost:3000`

However, that is not a substitute for authentication.

## Data Handling

The RAG subsystem can ingest client financial, thermodynamic, and infrastructure documents into:

```text
cache/faiss_index/
```

That means local derived embeddings and manifests may contain sensitive business context even when the original client files remain elsewhere in `data/00_client_inputs/`.

`not confirmed`:

- encryption at rest for cached embeddings
- production secret rotation
- audit logging for API-triggered destructive operations
- full tenant isolation in all read models
- OIDC JWKS signature validation inside FastAPI
- production-grade route-level RBAC for job submission and run deletion
