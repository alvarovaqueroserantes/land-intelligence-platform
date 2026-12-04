# Onboarding

**Last Updated:** 2026-09-13
**Audience:** new engineers, new operators, new AI assistants meeting this repository for the first time.

This section is the **first-time-reader path**. Read the two docs below in order — about 15 minutes — and you'll have enough context to start contributing safely.

## The 15-minute path

1. **[Quickstart](quickstart.md)** (10 min) — Install the toolchain, run one anchored workflow, and confirm the artefacts land where they should.
2. **[Documentation index](../README.md)** (5 min) — Skim it so you know where the technical docs live.

Business context, decisions and the roadmap are not in this repository: they live in `alvarovaqueroserantes/docs-vault`, starting at the product page RE-OS_LANDINTEL.md.

After that, pick the doc for what you'll be working on. Common starting points by role:

| Role | Next reading |
|---|---|
| Backend engineer | [SpatialIntelligenceWorkflow](../technical/spatial-intelligence-workflow.md) → [Spatial Algorithms](../technical/spatial-algorithms.md) → [Runtime & SaaS Transition Layer](../architecture/runtime-saas-layer.md) |
| Frontend engineer | [Frontend README](../../frontend/README.md) → [API Reference](../api/api-reference.md) (BFF routes: section 12) |
| AI / agentic engineer | [Agent Architecture](../technical/agent-architecture.md) → [Agentic Intelligence](../technical/agentic-intelligence.md) → [Model Router](../technical/model-router.md) |
| Operator | [Runbook](../operations/runbook.md) → [Swarm Runbook](../operations/swarm-runbook.md) → [Environment Variables](../operations/environment-variables.md) |
| Region rollout (new country) | [Runbook — Country-Pack Approval](../operations/runbook.md#country-pack-approval) |
| AI assistant (Codex / Claude Code) | [AI-Assistant Instructions](../contributing/ai-assistant-instructions.md) |

## What "done" looks like after onboarding

You can:

- Clone the repo, install backend + frontend dependencies, and run one anchored workflow end-to-end.
- Name the phases of `SpatialIntelligenceWorkflow` and explain why each invariant holds.
- Open the right technical doc for any subsystem from the documentation index — and check the code when the two disagree.
- Say where a plan, report or sign-off goes (`alvarovaqueroserantes/docs-vault`, as a dated record) and why it does not go under `docs/`.

## See Also

- [Quickstart](quickstart.md)
- [Documentation index](../README.md)
- [Contributing](../contributing/README.md)
