# Contributing

**Last Updated:** 2026-09-13

This section is for engineers and AI assistants making changes to the Platform LandIntel repository. It is **not** an introduction to the platform — for that, start at [Onboarding](../onboarding/README.md).

## Authoritative documents

| Document | Audience | Purpose |
|---|---|---|
| [AI-Assistant Instructions](ai-assistant-instructions.md) | Codex / Claude Code / Cursor / any LLM | Operating rules, specialist modes, documentation rules, definition of done. |
| [Branching Model](branching-model.md) | Everyone committing | `main` and `dev` only; `feature/*` / `fix/*` → PR into `dev` → fast-forward `main`. |
| [Canonical Land Vocabulary](land-vocabulary.md) | Anyone naming things in code, config or tests | The land lexicon; WTB terms are vestiges. |

## Core rules in one screen

1. **`docs/` holds only what the doc-reference gate can verify.** `scripts/check_doc_references.py` fails on a quoted path that is not in git, a `REOS_*` variable no code reads, or a broken relative link. It is a blocking CI step; run `make docs-check` locally. Thin pointer READMEs (root `README.md`, `frontend/README.md`) stay for framework convention.
2. **Records live in `alvarovaqueroserantes/docs-vault`.** Plans, reports, sign-offs, deliverables, changelog entries and anything with a date in its name go there as dated records — see the documentation policy for code repositories. The docs that used to live here are indexed in docs/08-knowledge/re-os/README.md.
3. **Code is the source of truth for behaviour.** If a doc and the code disagree, the doc is wrong: fix it, or remove the claim, in the same change.
4. **Tests stay green.** `make test-core` (the suites CI blocks on), `tests/workflow/` and the LandIntel characterization test (`tests/test_landintel_characterization.py`) are non-negotiable.
5. **Navigate with a graph.** codebase-memory-mcp (project `re-os-itelligence`), or a local graphify graph — see [AI-Assistant Instructions §2](ai-assistant-instructions.md).

## Where to file a change

| Change in… | Update this doc |
|---|---|
| `src/workflow.py` / `src/phase0_discovery.py` / `src/phase2_tribunal.py` | [SpatialIntelligenceWorkflow](../technical/spatial-intelligence-workflow.md) |
| `src/api/app.py` (new route) or `frontend/src/app/api/` (BFF route) | [API Reference](../api/api-reference.md) |
| `src/agentic_layer/graph/` (LangGraph) | [Agentic Intelligence](../technical/agentic-intelligence.md) |
| `src/agentic_layer/providers/` / `config/model_router.yaml` | [Model Router](../technical/model-router.md) |
| `src/business_case/` valuation models | [Land Valuation](../technical/land-valuation.md) |
| `src/runtime/swarm/` | [Autonomous Land Swarm](../technical/autonomous-land-swarm.md) / [Swarm Runbook](../operations/swarm-runbook.md) |
| `src/agentic_layer/services/kg_store*.py` | [Knowledge Graph](../technical/knowledge-graph.md) |
| A new or renamed `REOS_*` variable | [Environment Variables](../operations/environment-variables.md) |
| `config/country_packs/<ISO2>.yaml` / `scripts/` (new operator script) | [Runbook](../operations/runbook.md) |
| `ops/windows/` | [Windows Machine Prep](../operations/windows-machine-prep.md) |
| `migrations/` / Postgres setup | [Postgres Everywhere](../operations/postgres-everywhere.md) + [Persistence Layer](../technical/persistence-layer.md) |
| A symbol named in the Deliverable-4 diagram legend | LandIntel Architecture (guarded by `tests/test_diagram_anchors.py`) |
| A new top-level feature | The technical doc of its subsystem here; the product page and a dated record in `alvarovaqueroserantes/docs-vault` |

## Definition of Done

A change is done only when:

- The repository remains coherent (no half-finished feature flags).
- Relevant tests have been run, or limitations are explained.
- The docs that describe changed behaviour are updated and `make docs-check` passes.
- The `git diff` is reviewable in a single sitting (split otherwise).
- A substantive change is recorded as a dated entry in `alvarovaqueroserantes/docs-vault`, not in a changelog here.

## See Also

- [AI-Assistant Instructions](ai-assistant-instructions.md)
- [Branching Model](branching-model.md)
- [Onboarding](../onboarding/README.md)
- [Documentation index](../README.md)
