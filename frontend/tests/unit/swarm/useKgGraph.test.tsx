/**
 * PR2 — `useKgGraph` filter→query-string wiring.
 *
 * The hook is the bridge between the Graph-tab control rail and the BFF: it
 * must (a) request the BFF with the operator's active assumptions encoded as
 * the documented query params, and (b) refetch when a filter changes. We stub
 * `fetch` so no BFF/FastAPI is needed.
 */
import { describe, expect, it, vi, beforeEach } from 'vitest';
import { renderHook, waitFor } from '@testing-library/react';
import { useKgGraph } from '@/hooks/useKgGraph';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

const GRAPH_PAYLOAD = {
  nodes: [{ id: 'a', label: 'Alpha', degree: 1 }],
  links: [],
  total: { nodes: 1, edges: 0, matchedNodes: 1 },
  truncated: false,
};

function lastFetchedUrl(spy: ReturnType<typeof vi.spyOn>): string {
  const calls = spy.mock.calls;
  const url = calls[calls.length - 1]?.[0];
  return typeof url === 'string' ? url : String(url);
}

describe('useKgGraph', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('hits the kg-graph BFF route and surfaces the normalized graph', async () => {
    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValue(jsonResponse(GRAPH_PAYLOAD));

    const { result } = renderHook(() => useKgGraph());
    await waitFor(() => expect(result.current.loading).toBe(false));

    expect(lastFetchedUrl(fetchSpy)).toMatch(/^\/api\/kg-graph/);
    expect(result.current.error).toBeNull();
    expect(result.current.data?.nodes).toHaveLength(1);
  });

  it('encodes every active filter as the documented query params', async () => {
    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValue(jsonResponse(GRAPH_PAYLOAD));

    const { result } = renderHook(() =>
      useKgGraph({
        country: 'MY',
        assetClass: 'industrial_land',
        predicates: ['OWNS', 'ADJACENT_TO'],
        minConfidence: 0.4,
        sinceRun: '20260601T000000Z',
        limit: 5000,
      }),
    );
    await waitFor(() => expect(result.current.loading).toBe(false));

    const url = new URL(lastFetchedUrl(fetchSpy), 'http://localhost');
    expect(url.pathname).toBe('/api/kg-graph');
    expect(url.searchParams.get('country')).toBe('MY');
    expect(url.searchParams.get('asset_class')).toBe('industrial_land');
    expect(url.searchParams.get('predicates')).toBe('OWNS,ADJACENT_TO');
    expect(url.searchParams.get('min_confidence')).toBe('0.4');
    expect(url.searchParams.get('since_run')).toBe('20260601T000000Z');
    expect(url.searchParams.get('limit')).toBe('5000');
  });

  it('refetches when a filter changes', async () => {
    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValue(jsonResponse(GRAPH_PAYLOAD));

    const { result, rerender } = renderHook((props: { assetClass?: string }) => useKgGraph(props), {
      initialProps: { assetClass: undefined as string | undefined },
    });
    await waitFor(() => expect(result.current.loading).toBe(false));
    const firstCount = fetchSpy.mock.calls.length;

    rerender({ assetClass: 'residential_land' });
    await waitFor(() => expect(fetchSpy.mock.calls.length).toBeGreaterThan(firstCount));

    const url = new URL(lastFetchedUrl(fetchSpy), 'http://localhost');
    expect(url.searchParams.get('asset_class')).toBe('residential_land');
  });

  it('surfaces a friendly error when the BFF returns 500', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      jsonResponse({ error: 'KG store unavailable' }, 500),
    );

    const { result } = renderHook(() => useKgGraph());
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.error).toMatch(/KG store unavailable/);
    expect(result.current.data).toBeNull();
  });
});
