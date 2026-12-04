/**
 * InteractiveArtifact — inline controls that regenerate a refreshable artifact
 * in place (Phase 5). With provenance it renders controls + refetches; without
 * it renders the card untouched.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { InteractiveArtifact } from '@/components/swarm/assistant/InteractiveArtifact';
import type { ChartArtifact } from '@/lib/api/assistant';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

const CHART: ChartArtifact = {
  type: 'chart',
  chartKind: 'bar',
  title: 'KG by country',
  series: [{ label: 'MY', value: 12 }],
};

/** A trivial renderer so the test stays decoupled from the real card switch. */
function renderArtifact(a: { title: string }) {
  return <div data-testid="card">{a.title}</div>;
}

describe('InteractiveArtifact', () => {
  afterEach(() => vi.restoreAllMocks());

  it('renders the card untouched when there is no provenance', () => {
    render(<InteractiveArtifact artifact={CHART} provenance={null} renderArtifact={renderArtifact} />);
    expect(screen.getByTestId('card')).toHaveTextContent('KG by country');
    expect(screen.queryByLabelText(/dimension/i)).not.toBeInTheDocument();
  });

  it('renders a dimension control and swaps the artifact in place on change', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      jsonResponse({
        ok: true,
        summary: 'KG by asset class',
        artifact: { type: 'chart', chartKind: 'bar', title: 'KG by asset class', series: [{ label: 'industrial_land', value: 9 }] },
      }),
    );

    const user = userEvent.setup();
    render(
      <InteractiveArtifact
        artifact={CHART}
        provenance={{ tool: 'chart_kg_distribution', params: { dimension: 'country' } }}
        renderArtifact={renderArtifact}
      />,
    );

    const select = screen.getByLabelText(/dimension/i);
    await user.selectOptions(select, 'assetClass');

    await waitFor(() => expect(screen.getByTestId('card')).toHaveTextContent('KG by asset class'));
    const [url, init] = spy.mock.calls[0];
    expect(String(url)).toBe('/api/assistant-artifact');
    expect(JSON.parse((init as RequestInit).body as string)).toEqual({
      tool: 'chart_kg_distribution',
      params: { dimension: 'assetClass' },
    });
  });

  it('surfaces an inline error when the refresh fails (keeps the old card)', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse({ ok: false, error: 'No entities' }));
    const user = userEvent.setup();
    render(
      <InteractiveArtifact
        artifact={CHART}
        provenance={{ tool: 'entities_map', params: {} }}
        renderArtifact={renderArtifact}
      />,
    );
    await user.selectOptions(screen.getByLabelText(/^country$/i), 'MY');
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('No entities'));
    // The original card is still on screen.
    expect(screen.getByTestId('card')).toHaveTextContent('KG by country');
  });
});
