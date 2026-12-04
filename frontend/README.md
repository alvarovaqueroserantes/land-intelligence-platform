# Platform LandIntel — Frontend

The operator cockpit: a Next.js 15 App Router application (React 19, TypeScript) with two pages, `/` and `/swarm` (`frontend/src/app/`). The route handlers under `frontend/src/app/api/` are thin proxies onto the FastAPI backend, reached through `FASTAPI_BASE_URL` (default `http://127.0.0.1:8000`); the route list is section 12 of the [API Reference](../docs/api/api-reference.md).

**Documentation policy.** This README and `docs/` hold only what `scripts/check_doc_references.py` can verify (run `make docs-check` from the repository root). The long-form frontend reference that used to live under `docs/` is a dated record now: the Frontend reference in `alvarovaqueroserantes/docs-vault` describes the cockpit as of 2026-07-18. The old frontend test guide was stale and was removed; the commands below are current.

## Minimum dev commands

```bash
npm install
npm run dev -- --port 3077    # dev server on 3077, the port Playwright expects (plain `npm run dev` uses Next's default 3000)
npm run build
npm run lint
npm test                       # vitest unit tests
npm run test:e2e               # playwright (requires `npm run test:e2e:install` once)
```

End-to-end smoke tests: [tests/e2e/README.md](tests/e2e/README.md).
