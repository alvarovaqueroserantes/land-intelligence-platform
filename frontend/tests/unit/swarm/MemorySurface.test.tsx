/**
 * MemorySurface — long-term memory (Phase 4): the two groups, add + forget, and
 * the disabled state.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { TooltipProvider } from '@radix-ui/react-tooltip';
import { MemorySurface } from '@/components/swarm/assistant/MemorySurface';

class RO {
  observe() {}
  unobserve() {}
  disconnect() {}
}
vi.stubGlobal('ResizeObserver', RO);

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

const SNAPSHOT = {
  enabled: true,
  namespace: 'user:alvaro',
  core: [{ id: 'm1', text: 'Focus on poultry in CountryA', kind: 'preference', source: 'user' }],
  longTerm: [{ id: 'm2', text: 'IWK operates Region A sites' }],
};

function renderSurface() {
  return render(
    <TooltipProvider>
      <MemorySurface enabled />
    </TooltipProvider>,
  );
}

describe('MemorySurface', () => {
  afterEach(() => vi.restoreAllMocks());

  it('renders core profile + long-term notes', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse(SNAPSHOT));
    renderSurface();
    await waitFor(() => expect(screen.getByText('Focus on poultry in CountryA')).toBeInTheDocument());
    expect(screen.getByText('IWK operates Region A sites')).toBeInTheDocument();
    expect(screen.getByText('Core profile')).toBeInTheDocument();
    expect(screen.getByText('Long-term notes')).toBeInTheDocument();
  });

  it('adds a memory pinned to core', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockImplementation((input, init) => {
      const url = typeof input === 'string' ? input : (input as Request).url;
      if (init?.method === 'POST') {
        return Promise.resolve(jsonResponse({ ok: true, memory: { id: 'm9', text: 'new fact' } }));
      }
      void url;
      return Promise.resolve(jsonResponse(SNAPSHOT));
    });

    const user = userEvent.setup();
    renderSurface();
    await waitFor(() => expect(screen.getByText('Focus on poultry in CountryA')).toBeInTheDocument());

    await user.click(screen.getByRole('button', { name: /pin to core profile/i }));
    await user.type(screen.getByLabelText(/teach the assistant something/i), 'new fact');
    await user.click(screen.getByRole('button', { name: /^add$/i }));

    await waitFor(() => {
      const post = spy.mock.calls.find((c) => (c[1] as RequestInit | undefined)?.method === 'POST');
      expect(post).toBeTruthy();
      expect(JSON.parse((post![1] as RequestInit).body as string)).toEqual({ text: 'new fact', core: true });
    });
  });

  it('forgets a memory', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockImplementation((input, init) => {
      if (init?.method === 'DELETE') return Promise.resolve(jsonResponse({ ok: true, deleted: true }));
      const url = typeof input === 'string' ? input : (input as Request).url;
      void url;
      return Promise.resolve(jsonResponse(SNAPSHOT));
    });

    const user = userEvent.setup();
    renderSurface();
    await waitFor(() => expect(screen.getByText('Focus on poultry in CountryA')).toBeInTheDocument());

    await user.click(screen.getByRole('button', { name: /forget: focus on poultry in countrya/i }));
    await waitFor(() => {
      const del = spy.mock.calls.find((c) => (c[1] as RequestInit | undefined)?.method === 'DELETE');
      expect(String(del?.[0])).toBe('/api/assistant-memory/m1');
    });
  });

  it('shows the disabled state when memory is off', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse({ enabled: false }));
    renderSurface();
    await waitFor(() => expect(screen.getByText(/memory is off/i)).toBeInTheDocument());
    expect(screen.getByText(/REOS_AGENT_MEMORY=1/)).toBeInTheDocument();
  });
});
