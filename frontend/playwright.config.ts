/**
 * TD-007 — Playwright configuration for the Platform frontend.
 *
 * E2E tests cover full user journeys (Global Oracle, tribunal trigger,
 * field feedback). They are run via `npm run test:e2e`, which starts
 * the Next.js dev server (port 3077, matching the documented dev port)
 * and points Playwright at it.
 *
 * The webServer block is the bootstrap for CI as well: if the server is
 * already running, Playwright reuses it; otherwise it spawns `npm run dev`.
 */
import { defineConfig, devices } from '@playwright/test';

const PORT = Number(process.env.REOS_E2E_PORT ?? 3077);
const BASE_URL = process.env.REOS_E2E_BASE_URL ?? `http://localhost:${PORT}`;

export default defineConfig({
  testDir: './tests/e2e',
  fullyParallel: false,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 2 : 0,
  workers: process.env.CI ? 1 : undefined,
  reporter: process.env.CI ? [['github'], ['list']] : 'list',
  use: {
    baseURL: BASE_URL,
    trace: 'on-first-retry',
    screenshot: 'only-on-failure',
  },
  projects: [
    {
      name: 'chromium',
      use: { ...devices['Desktop Chrome'] },
    },
  ],
  // Skip auto-spawn when CI manages the server externally
  // (set REOS_E2E_BASE_URL and REOS_E2E_SKIP_WEBSERVER=1).
  webServer: process.env.REOS_E2E_SKIP_WEBSERVER
    ? undefined
    : {
        command: `npm run dev -- --port ${PORT}`,
        url: BASE_URL,
        timeout: 120_000,
        reuseExistingServer: true,
      },
});
