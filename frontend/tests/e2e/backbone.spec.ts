import { test, expect, type Page, type Route } from '@playwright/test';

/**
 * Smoke: the cockpit Backbone surfaces render from mocked BFF responses.
 *
 * Network is fully mocked at the BFF boundary (`page.route('**\/api/**')`), so
 * no FastAPI backend is required — only the Next dev server (auto-started by the
 * Playwright `webServer` block on port 3077). Run: `npm run test:e2e`.
 */

const ROUTING = {
  cascadeEnabled: false,
  defaultTier: 't1_extract',
  roles: [
    {
      role: 'qualify',
      tier: 't1_extract',
      candidates: [
        { provider: 'deepseek', id: 'deepseek-v4-flash', inPerMtok: 0.14, outPerMtok: 0.28, rpm: 500, keyPresent: true, order: 0 },
      ],
    },
  ],
  providerLayer: { providers: {}, tiers: {} },
};

const HEALTH = {
  windowSize: 50,
  providers: [{ provider: 'brave', successes: 49, failures: 1, total: 50, failureRate: 0.02 }],
};

/** Per-path JSON, with a permissive default so unrelated polls never 404. */
function mockApi(route: Route): Promise<void> {
  const url = route.request().url();
  const json = (body: unknown) => route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });
  if (url.includes('/api/providers-routing')) return json(ROUTING);
  if (url.includes('/api/providers-health-live')) return json(HEALTH);
  if (url.includes('/api/swarm-telemetry')) return json({ spend: { usd: { byProvider: {} } }, byRole: {}, byRegion: {}, modelMix: [] });
  return json({});
}

/**
 * Select a top-level Radix tab, retrying the click until it reports
 * `data-state="active"`. `domcontentloaded` fires before React hydrates, so the
 * first click can land on the un-hydrated SSR button (focus, no switch) — the
 * retry absorbs that race.
 */
async function selectTab(page: Page, name: string): Promise<void> {
  const tab = page.getByRole('tab', { name, exact: true });
  await expect(async () => {
    await tab.click();
    await expect(tab).toHaveAttribute('data-state', 'active', { timeout: 1000 });
  }).toPass({ timeout: 30_000 });
}

test('Monitor → Backbone shows the routing matrix + provider health', async ({ page }) => {
  await page.route('**/api/**', mockApi);
  await page.goto('/swarm', { waitUntil: 'domcontentloaded', timeout: 60_000 });

  await selectTab(page, 'Monitor');
  await page.getByRole('tab', { name: /backbone/i }).click();

  await expect(page.getByText('Model routing')).toBeVisible();
  await expect(page.getByText('qualify')).toBeVisible();
  await expect(page.getByText('Provider health')).toBeVisible();
  // exact — "brave" the health pill, not "Brave Search API Key" elsewhere.
  await expect(page.getByText('brave', { exact: true })).toBeVisible();
});
