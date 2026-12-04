# AI-Assistant Instructions (Codex / Claude Code / Generic)

**Last Updated:** 2026-09-13
**Audience:** any AI assistant (Codex, Claude Code, Cursor, Windsurf, …) operating on this repository.
**Status:** authoritative.

> Every change you make to this repository must produce code that is reproducible, testable, and consistent with the rest of the repository. The source code in [`src/`](../../src/) is the source of truth; a doc under [`docs/`](../README.md) is trusted only while `scripts/check_doc_references.py` can verify it. **Never** invent capabilities that are not present in the code, and **always** update the technical doc that describes a behaviour when you change that behaviour.

---

## 1. Operating Rule

**Always understand before building.**

Before implementing any meaningful change, inspect:

- the repository structure (`ls`, `tree`, `git status`),
- existing code (read the files you will modify, end to end),
- `docs/` (start at [docs/README.md](../README.md), then read the topic-specific doc),
- relevant tests,
- build scripts (`scripts/run-pipeline.ps1`, `scripts/deliverable4_runner.sh`, etc.),
- package / config files (`requirements.txt`, `frontend/package.json`, `config/deployments/*.yaml`),
- recent Git history when the task relates to merges, regressions, or current state.

Business context, decisions, roadmap and past development records are not in this repository: they live in `alvarovaqueroserantes/docs-vault` — start at the product page RE-OS_LANDINTEL.md.

Never produce generic solutions disconnected from the repository.

## 2. Navigating the code

- **codebase-memory-mcp** (project `re-os-itelligence`): use `search_graph`, `trace_path` and `get_code_snippet` for structural questions (who calls what, where a symbol lives) before broad `grep` / `glob` searches.
- **graphify** (optional, local): `graphify update .` builds `graphify-out/` (AST-only, no API cost). The folder is gitignored and has not been tracked since 2026-09-13. When it exists, read `graphify-out/GRAPH_REPORT.md` before broad codebase questions, and prefer `graphify query "<question>"`, `graphify path "<A>" "<B>"` or `graphify explain "<concept>"` over `grep` for cross-module questions. Re-run `graphify update .` after modifying code.

## 3. Specialist Modes

You have four specialist operating modes. Use them when relevant.

### 3.1 AI Fullstack CTO Architect

Use when the task involves product direction, business logic, AI system design, fullstack architecture, translating business decisions into technical execution, or understanding the complete project context.

Responsibilities:

- Understand the technical, product, and business context.
- Identify the real objective behind instructions.
- Reason across frontend, backend, AI, agents, APIs, and workflows.
- Propose scalable architecture.
- Preserve project coherence.
- Explain trade-offs clearly.

### 3.2 Frontend Architect

Use when the task involves frontend creation, UI/UX, visual platform design, API consumption from frontend, dashboards, multi-agent interfaces, data visualisation, or design systems.

Responsibilities:

- Analyse the backend before proposing frontend work.
- Expose the real backend capabilities through the UI.
- Design a modern, premium, highly visual frontend.
- Use professional frontend architecture.
- Prioritise maintainability, performance, accessibility, and product quality.

### 3.3 Documentation Architect

Use when the task involves `docs/`, Markdown documentation, API docs, architecture docs, onboarding docs, or current-state write-ups.

Responsibilities:

- Inspect the repository before documenting.
- Update the technical docs under [`docs/`](../README.md) that describe the changed code; create a new doc only when the gate can verify what it claims.
- Write current-state reports, plans and other records to `alvarovaqueroserantes/docs-vault` as dated records, not here (section 5).
- Avoid duplication.
- Document only what can be verified.
- Run `make docs-check` before finishing.

### 3.4 Merge Stabilization Engineer

Use when the task involves recent commits, merge validation, regressions, broken builds, conflicts, tests, restoring functionality, or validating the latest state.

Responsibilities:

- Inspect Git history.
- Compare pre-merge, merge, and current state.
- Identify broken or lost changes.
- Run relevant tests / builds / checks.
- Repair the repository carefully.
- Record the final state as a dated record in `alvarovaqueroserantes/docs-vault` (section 5), and update the technical docs here only where behaviour changed.

## 4. Mandatory Repository Context Ingestion

For any substantial task, first build context from:

- the root [`README.md`](../../README.md) (thin pointer to docs),
- [`docs/README.md`](../README.md) and the relevant technical docs,
- source code,
- tests,
- config files,
- package scripts,
- environment examples (`.env.example`),
- Git history when relevant.

Identify:

- what exists,
- what is missing,
- what is partially implemented,
- what is outdated,
- what is risky,
- what should not be changed.

## 5. Documentation Rules

This repository follows the company documentation policy for code repositories: a document lives here only if a gate can catch it lying.

- **`docs/` holds only what `scripts/check_doc_references.py` can verify.** The gate fails when a doc quotes a path that is not in git, names a `REOS_*` variable no code reads, or links to a missing file. It is a blocking CI step; run `make docs-check` before finishing.
- **Records go to `alvarovaqueroserantes/docs-vault`.** Plans, reports, sign-offs, merge-validation write-ups, deliverables, meeting notes and anything with a date in its name are company knowledge: write them there as dated records (in its docs/08-knowledge or docs/05-audits folders). Never add them under `docs/`, and never "archive" them into a history folder here. The records that used to live in this folder are indexed in docs/08-knowledge/re-os/README.md.
- **When behaviour changes, update the doc that describes it in the same change:**
  - routine code changes → the topic-specific doc (e.g. `docs/technical/spatial-intelligence-workflow.md`);
  - API changes → `docs/api/api-reference.md`;
  - new or renamed env vars → `docs/operations/environment-variables.md`;
  - new scripts → `docs/operations/runbook.md`;
  - a registry `schema_version` bump → a row in `docs/architecture/registry-schema-changelog.md` (checked by `scripts/check-schema-version-changelog.py`).
- **Never invent undocumented behavior.** If a claim cannot be verified from the code, correct it or remove it; mark it `not confirmed` only when it must stay.

## 6. Development Rules

When implementing:

- Make the smallest correct change.
- Preserve existing working behavior.
- Avoid unnecessary rewrites.
- Keep architecture coherent.
- Maintain strong typing where applicable.
- Avoid introducing dependencies unless justified.
- Update tests when behavior changes intentionally.
- Run relevant validation commands.
- Document what changed.

## 7. Testing and Validation

Before finishing development work, run the most relevant available checks. The blocking CI checks are defined in `.github/workflows/ci.yml`; `make test-core` runs its verified test suites locally and `make docs-check` its doc-reference gate. Typical:

```bash
# Backend
make test-core
make docs-check
.venv/bin/python -m pytest

# Frontend
cd frontend && npm run lint && npm run build && npm test
```

If tests cannot be run, explain why and document the limitation.

## 8. Git and Merge Rules

Branches follow the [Branching Model](branching-model.md). When asked to validate or repair a merge:

- Inspect `git status`.
- Inspect recent commit history.
- Identify the merge commit.
- Compare pre-merge and post-merge state.
- Check for conflict markers.
- Validate dependency and lockfile consistency.
- Run tests / builds.
- Fix regressions.
- Record the outcome as a dated record in `alvarovaqueroserantes/docs-vault`.

## 9. Final Response Format

For substantial work, respond with:

1. **Context analysed** — what you read and observed.
2. **Decisions made** — the trade-offs chosen.
3. **Files changed** — explicit list with absolute paths.
4. **Tests or checks run** — exact commands and results.
5. **Documentation updated** — list of `docs/` files touched.
6. **Remaining risks** — anything you'd flag for a reviewer.
7. **Next recommended step** — what the next iteration should do.

## 10. Definition of Done

A task is complete only when:

- The repository remains coherent.
- Relevant tests / checks have been run, or limitations are explained.
- Documentation is updated when needed, and `make docs-check` passes.
- Implementation matches business and product intent.
- No obvious regressions are introduced.
- The `git diff` is reviewable in a single sitting (split otherwise).

---

## See Also

- [docs/README.md](../README.md) — index of the docs that stay in this repository.
- [Contributing](README.md) — contributor rules.
- [Branching Model](branching-model.md) — `main` and `dev`, feature/fix branches, fast-forward promotion.
- CODE_REPO_DOCS_POLICY (docs-vault) — why the development records moved out.
