import { test, expect, type Page, type Route } from '@playwright/test';

/**
 * Smoke: Report → Decision renders the tribunal verdict + CFO/Risk debate from a
 * mocked typed-dashboard payload. Network mocked at the BFF boundary; only the
 * Next dev server is needed. Run: `npm run test:e2e`.
 */

const DASHBOARD = {
  runRef: '20260601T120000Z',
  status: 'ok',
  cognitive: {
    investmentVerdict: {
      consensus: 'PROCEED',
      consensusReached: true,
      roundsCompleted: 2,
      cfoFinalPosition: 'PROCEED',
      riskFinalPosition: 'CONDITIONAL',
      fieldOperationsTasks: [],
    },
    debateTranscript: [
      { round: 1, role: 'cfo', recommendation: 'PROCEED', argumentSnippet: 'Strong GDV upside.', dataCitations: ['GDV model'], fieldOperationsTasks: [] },
      { round: 1, role: 'risk', recommendation: 'HALT', argumentSnippet: 'Flood exposure.', dataCitations: ['DEM'], fieldOperationsTasks: [] },
    ],
    cfoAgent: { agentName: 'CFO', recommendation: 'PROCEED', summary: '', status: 'proceed' },
    riskAgent: { agentName: 'Risk', recommendation: 'HALT', summary: '', status: 'halt' },
  },
};

function mockApi(route: Route): Promise<void> {
  const url = route.request().url();
  const json = (body: unknown) => route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });
  if (url.includes('/api/dashboard')) return json(DASHBOARD);
  if (url.includes('/api/swarm-candidates')) return json({ type: 'FeatureCollection', features: [] });
  return json({});
}

/** Select a top-level Radix tab, retrying past the hydration race (see backbone.spec). */
async function selectTab(page: Page, name: string): Promise<void> {
  const tab = page.getByRole('tab', { name, exact: true });
  await expect(async () => {
    await tab.click();
    await expect(tab).toHaveAttribute('data-state', 'active', { timeout: 1000 });
  }).toPass({ timeout: 30_000 });
}

test('Report → Decision renders the PROCEED verdict + debate lanes', async ({ page }) => {
  await page.route('**/api/**', mockApi);
  await page.goto('/swarm', { waitUntil: 'domcontentloaded', timeout: 60_000 });

  await selectTab(page, 'Report');
  await page.getByRole('tab', { name: /decision/i }).click();

  await expect(page.getByText('Investment verdict')).toBeVisible();
  await expect(page.getByText('CFO ⇄ Risk debate', { exact: false })).toBeVisible();
  await expect(page.getByText('Strong GDV upside.')).toBeVisible();
});
