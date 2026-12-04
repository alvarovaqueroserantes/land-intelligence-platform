# Branching Model

**Last Updated:** 2026-09-13
**Audience:** every engineer and AI assistant committing to this repository.
**Source:** the alvarovaqueroserantes organisation branch policy (`ADR-0009` in `alvarovaqueroserantes/docs-vault`); CI gates in `.github/workflows/ci.yml`.

> **TL;DR** — Only two long-lived branches exist: `main` and `dev`. Work happens on short-lived `feature/*` or `fix/*` branches that open a pull request into `dev`. `main` is promoted by fast-forwarding it to `dev` — never through a pull request *from* `dev`, because auto-delete of head branches would delete `dev` when that PR merges.

---

## The tree

```
main                ← promoted by fast-forwarding to dev
 └─ dev             ← integration; every pull request targets it
     ├─ feature/<slug>   ← new work; PR into dev; deleted after merge
     └─ fix/<slug>       ← a fix; PR into dev; deleted after merge
```

## Branch roles

| Branch | Branches from | Reaches | Lifetime |
|---|---|---|---|
| `main` | — | — | permanent |
| `dev` | `main` | `main`, by fast-forward | permanent |
| `feature/<slug>` | `dev` | `dev`, via pull request | hours–days |
| `fix/<slug>` | `dev` | `dev`, via pull request | hours–days |

No other long-lived branches are kept.

## How to work

**Start a change:**

```bash
git checkout dev && git pull
git checkout -b feature/<slug>        # or fix/<slug>
# ...work, commit...
git push -u origin feature/<slug>
# open a pull request: feature/<slug> → dev
```

**Promote `dev` to `main`** (deploying `main` is a human checkpoint — propose it, a person does it):

```bash
git fetch origin
git checkout main && git merge --ff-only origin/dev
git push origin main
```

Never open a pull request from `dev` into `main`: with head-branch auto-delete on, merging it deletes `dev`.

## Pull-request flow

1. Branch from `dev`.
2. Open the pull request into `dev`.
3. CI must be green. `.github/workflows/ci.yml` blocks on the gitleaks secret scan, Ruff syntax / undefined-name errors, the doc-reference gate (`scripts/check_doc_references.py`), the verified test suites and the LandIntel characterization test; the full test suite, mypy, bandit, pip-audit and the frontend checks run advisory.
4. Review, merge; the head branch is deleted after merge.

## What belongs in either branch

- Experimental feature flags stay **OFF by default** (`config/feature_flags.yaml`); cleanly flag-gated code may ship dark.
- Never commit secrets (only the `.env.example` templates are tracked) or local output: `data/` (except the curated corpus in `data/00_client_inputs/`), `cache/`, `logs/`, `_archive/` and `graphify-out/` are gitignored.
- Plans, reports and other development records go to `alvarovaqueroserantes/docs-vault` as dated records, not into either branch (see [AI-Assistant Instructions §5](ai-assistant-instructions.md)).

## Commit conventions

Conventional Commits: `feat:`, `fix:`, `docs:`, `chore:`, `refactor:`, `test:`, `perf:`, `ci:`, optionally scoped (`feat(landintel): ...`). Keep each commit reviewable in a single sitting.

## See Also

- CLAUDE.md — top-level working rules.
- [AI-Assistant Instructions](ai-assistant-instructions.md) — authoritative contributor codex.
