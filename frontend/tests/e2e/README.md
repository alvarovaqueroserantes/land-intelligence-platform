# Cockpit e2e smoke tests (Playwright)

These smoke specs exercise the agent-backbone surfaces end-to-end with the
network **fully mocked at the BFF boundary** (`page.route('**/api/**')`), so no
FastAPI backend is required — only the Next dev server, which Playwright's
`webServer` block auto-starts on port **3077**.

## Run

```bash
cd frontend
npm run test:e2e            # starts the dev server + runs the specs
# or, against an already-running dev server:
REOS_E2E_SKIP_WEBSERVER=1 REOS_E2E_BASE_URL=http://localhost:3077 npx playwright test
```

## Coverage

| Spec | Surface |
|---|---|
| `backbone.spec.ts` | Monitor → Backbone: routing matrix + provider-health pills |
| `tribunal.spec.ts` | Report → Decision: PROCEED verdict + CFO/Risk debate lanes |

## Follow-ups

- **Change-set curation** e2e (Graph node → Curate → diff → Cancel) needs a
  node click on the `react-force-graph-2d` **canvas**, which isn't
  DOM-selectable; drive it via the Report row "Curate" action instead (a plain
  DOM button) once a candidate fixture with an `entityId` is wired.
- These specs are **parse-verified** (`playwright test --list`) but require the
  running dev server + a browser to execute; the surfaces themselves are covered
  by the vitest component/integration suite (`frontend/tests/unit/swarm/**`).
