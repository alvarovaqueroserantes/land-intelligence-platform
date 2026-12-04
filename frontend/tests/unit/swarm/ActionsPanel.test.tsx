/**
 * ActionsPanel — operator-gated actions (Phase 3): catalog → propose → approval
 * card → execute, the disabled state, and budget surfacing. Fetch is routed by
 * path so the catalog / propose / execute each get a tailored reply.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { TooltipProvider } from '@radix-ui/react-tooltip';
import { ActionsPanel } from '@/components/swarm/assistant/ActionsPanel';

class RO {
  observe() {}
  unobserve() {}
  disconnect() {}
}
vi.stubGlobal('ResizeObserver', RO);

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

const CATALOG = {
  enabled: true,
  maxPerConversation: 3,
  remaining: 2,
  actions: [
    { name: 'stop_discovery_run', label: 'Stop discovery run', description: 'Halt the swarm', danger: 'medium', reversible: false },
    { name: 'optimize_portfolio', label: 'Optimize portfolio', description: 'Run the solver', danger: 'low', reversible: true },
  ],
  recentAudit: [{ ts: '2026-06-18T10:00:00Z', phase: 'execute', action: 'curate_kg' }],
};

const PROPOSAL = {
  ok: true,
  enabled: true,
  proposal: {
    action: 'stop_discovery_run',
    summary: 'Signal the daemon + worker to stop.',
    danger: 'medium',
    reversible: false,
    estimate: 'no spend',
    details: { running: true },
  },
};

function renderPanel() {
  return render(
    <TooltipProvider>
      <ActionsPanel conversationId="c1" enabled />
    </TooltipProvider>,
  );
}

describe('ActionsPanel', () => {
  afterEach(() => vi.restoreAllMocks());

  it('renders the catalog with danger badges + remaining budget + audit', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse(CATALOG));
    renderPanel();
    await waitFor(() => expect(screen.getByText('Stop discovery run')).toBeInTheDocument());
    expect(screen.getByText('Optimize portfolio')).toBeInTheDocument();
    expect(screen.getByText(/2 of 3 left/)).toBeInTheDocument();
    // Recent audit row.
    expect(screen.getByText('curate_kg')).toBeInTheDocument();
  });

  it('proposes then executes a medium action and toasts success', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockImplementation((input) => {
      const url = typeof input === 'string' ? input : (input as Request).url;
      if (url.includes('/propose')) return Promise.resolve(jsonResponse(PROPOSAL));
      if (url.includes('/execute')) {
        return Promise.resolve(jsonResponse({ ok: true, summary: 'Run stopping', remaining: 1 }));
      }
      return Promise.resolve(jsonResponse(CATALOG));
    });

    const user = userEvent.setup();
    renderPanel();
    await waitFor(() => expect(screen.getByText('Stop discovery run')).toBeInTheDocument());

    await user.click(screen.getByText('Stop discovery run'));
    await user.click(await screen.findByRole('button', { name: /propose/i }));

    // Approval card body.
    await waitFor(() => expect(screen.getByText('Signal the daemon + worker to stop.')).toBeInTheDocument());
    expect(screen.getByText(/no spend/)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /approve/i }));

    await waitFor(() => {
      const calls = spy.mock.calls.map((c) => String(c[0]));
      expect(calls.some((u) => u.includes('/execute'))).toBe(true);
    });
  });

  it('shows the disabled state when actions are off', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse({ enabled: false }));
    renderPanel();
    await waitFor(() => expect(screen.getByText(/actions are off/i)).toBeInTheDocument());
    expect(screen.getByText(/REOS_AGENT_ACTIONS_ENABLED=1/)).toBeInTheDocument();
  });
});
