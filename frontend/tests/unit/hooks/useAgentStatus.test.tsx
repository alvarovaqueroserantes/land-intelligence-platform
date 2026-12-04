/**
 * useAgentStatus — Agent Inspector monitoring poll.
 *
 * Verifies: it polls the status BFF on mount and exposes the normalized
 * snapshot; stays dormant (no fetch) when `enabled` is false; and surfaces a
 * friendly error when the BFF fails. Fetch is stubbed; timers are real but the
 * first tick fires synchronously on mount so we don't wait the 10s interval.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { renderHook, waitFor } from '@testing-library/react';
import { useAgentStatus } from '@/hooks/useAgentStatus';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

const SNAPSHOT = {
  store: { backend: 'redis', reachable: true, conversationCount: 7 },
  runtime: { orchestrator: true, providerDefault: 'auto', memoryEnabled: false, actionsEnabled: false },
  llm: {
    totals: { calls: 5, input_tokens: 100, output_tokens: 50, cost_usd: 0.02 },
    byProvider: { claude: { calls: 5, failures: 0, input_tokens: 100, output_tokens: 50, cost_usd: 0.02 } },
    byRole: {},
  },
};

describe('useAgentStatus', () => {
  afterEach(() => vi.restoreAllMocks());

  it('polls the status BFF on mount and exposes the normalized snapshot', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse(SNAPSHOT));
    const { result } = renderHook(() => useAgentStatus());
    await waitFor(() => expect(result.current.loading).toBe(false));

    expect(String(spy.mock.calls[0][0])).toBe('/api/assistant-status');
    expect(result.current.data?.store.backend).toBe('redis');
    expect(result.current.data?.store.reachable).toBe(true);
    expect(result.current.data?.store.conversationCount).toBe(7);
    expect(result.current.data?.llm.totals.costUsd).toBe(0.02);
    expect(result.current.data?.llm.byProvider.claude.calls).toBe(5);
    expect(result.current.transport).toBe('polling');
  });

  it('is dormant when disabled (no fetch, idle transport)', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse(SNAPSHOT));
    const { result } = renderHook(() => useAgentStatus({ enabled: false }));
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(spy).not.toHaveBeenCalled();
    expect(result.current.transport).toBe('idle');
    expect(result.current.data).toBeNull();
  });

  it('surfaces a friendly error when the BFF fails', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      jsonResponse({ error: 'agent status unavailable' }, 500),
    );
    const { result } = renderHook(() => useAgentStatus());
    await waitFor(() => expect(result.current.error).toMatch(/agent status unavailable/));
    expect(result.current.data).toBeNull();
  });
});
