/**
 * PR3 — ConversationSidebar render + actions.
 *
 * Verifies the list renders (pinned first as returned), the relativeTime
 * helper, the search box drives the search endpoint, selecting a row resumes,
 * and the per-row pin / rename / delete actions fire (delete via ConfirmDialog).
 * Fetch is stubbed and routed by method/path.
 */
import type { ReactElement } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { TooltipProvider } from '@radix-ui/react-tooltip';
import {
  ConversationSidebar,
  relativeTime,
} from '@/components/swarm/assistant/ConversationSidebar';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

const LIST = {
  conversations: [
    { id: 'p1', title: 'Pinned brief', pinned: true, updatedAt: '2026-06-18T09:00:00Z', preview: 'top sites', messageCount: 6 },
    { id: 'c1', title: 'CountryA poultry', updatedAt: '2026-06-18T08:00:00Z', preview: 'how many', messageCount: 3 },
  ],
};

function mockRoutes(over: { search?: () => Response; patch?: () => Response; del?: () => Response } = {}) {
  return vi.spyOn(globalThis, 'fetch').mockImplementation((input, init) => {
    const url = typeof input === 'string' ? input : String(input);
    const method = (init?.method ?? 'GET').toUpperCase();
    if (method === 'DELETE') return Promise.resolve((over.del ?? (() => jsonResponse({ deleted: true })))());
    if (method === 'PATCH') return Promise.resolve((over.patch ?? (() => jsonResponse({ id: 'c1', messages: [] })))());
    if (url.includes('/search')) return Promise.resolve((over.search ?? (() => jsonResponse({ conversations: [] })))());
    return Promise.resolve(jsonResponse(LIST));
  });
}

function renderSidebar(ui: ReactElement) {
  return render(<TooltipProvider>{ui}</TooltipProvider>);
}

const noop = () => undefined;

describe('relativeTime', () => {
  const now = Date.parse('2026-06-18T12:00:00Z');
  it('formats recent/min/hour/day and falls back to a date', () => {
    expect(relativeTime('2026-06-18T11:59:50Z', now)).toBe('just now');
    expect(relativeTime('2026-06-18T11:30:00Z', now)).toBe('30m');
    expect(relativeTime('2026-06-18T09:00:00Z', now)).toBe('3h');
    expect(relativeTime('2026-06-16T12:00:00Z', now)).toBe('2d');
    // > 7d falls back to a localized month/day.
    expect(relativeTime('2026-06-01T12:00:00Z', now)).toMatch(/Jun/);
  });
  it('returns empty string for an unparseable timestamp', () => {
    expect(relativeTime('not-a-date', now)).toBe('');
  });
});

describe('ConversationSidebar', () => {
  afterEach(() => vi.restoreAllMocks());

  it('renders the list pinned-first with a New chat button', async () => {
    mockRoutes();
    renderSidebar(<ConversationSidebar activeId={null} onSelect={noop} onNew={noop} />);
    expect(screen.getByRole('button', { name: /new chat/i })).toBeInTheDocument();
    await waitFor(() => expect(screen.getByText('Pinned brief')).toBeInTheDocument());
    expect(screen.getByText('CountryA poultry')).toBeInTheDocument();
    // Pinned marker is present on the first row.
    expect(screen.getByLabelText('Pinned')).toBeInTheDocument();
  });

  it('selecting a row resumes that conversation', async () => {
    mockRoutes();
    const onSelect = vi.fn();
    renderSidebar(<ConversationSidebar activeId={null} onSelect={onSelect} onNew={noop} />);
    const row = await screen.findByText('CountryA poultry');
    await userEvent.click(row);
    expect(onSelect).toHaveBeenCalledWith('c1');
  });

  it('drives the search endpoint as the operator types', async () => {
    const spy = mockRoutes({
      search: () => jsonResponse({ conversations: [{ id: 's1', title: 'Search hit' }] }),
    });
    renderSidebar(<ConversationSidebar activeId={null} onSelect={noop} onNew={noop} />);
    await screen.findByText('CountryA poultry');

    await userEvent.type(screen.getByLabelText(/search conversations/i), 'hit');
    await waitFor(() => expect(screen.getByText('Search hit')).toBeInTheDocument());
    expect(spy.mock.calls.some((c) => String(c[0]).includes('/search'))).toBe(true);
  });

  it('pins a conversation via its row action', async () => {
    const spy = mockRoutes({ patch: () => jsonResponse({ id: 'c1', pinned: true, messages: [] }) });
    renderSidebar(<ConversationSidebar activeId={null} onSelect={noop} onNew={noop} />);
    await screen.findByText('CountryA poultry');

    await userEvent.click(screen.getByRole('button', { name: /^Pin CountryA poultry$/i }));
    await waitFor(() => {
      const patched = spy.mock.calls.find((c) => (c[1] as RequestInit)?.method === 'PATCH');
      expect(patched).toBeDefined();
      expect(JSON.parse((patched![1] as RequestInit).body as string)).toEqual({ pinned: true });
    });
  });

  it('renames a conversation via the rename dialog', async () => {
    const spy = mockRoutes({ patch: () => jsonResponse({ id: 'c1', title: 'Renamed', messages: [] }) });
    renderSidebar(<ConversationSidebar activeId={null} onSelect={noop} onNew={noop} />);
    await screen.findByText('CountryA poultry');

    await userEvent.click(screen.getByRole('button', { name: /rename countrya poultry/i }));
    const input = await screen.findByLabelText(/conversation title/i);
    await userEvent.clear(input);
    await userEvent.type(input, 'Renamed{Enter}');

    await waitFor(() => {
      const patched = spy.mock.calls.find((c) => (c[1] as RequestInit)?.method === 'PATCH');
      expect(patched).toBeDefined();
      expect(JSON.parse((patched![1] as RequestInit).body as string)).toEqual({ title: 'Renamed' });
    });
  });

  it('deletes a conversation after the confirm dialog', async () => {
    const spy = mockRoutes({ del: () => jsonResponse({ deleted: true }) });
    renderSidebar(<ConversationSidebar activeId={null} onSelect={noop} onNew={noop} />);
    await screen.findByText('CountryA poultry');

    await userEvent.click(screen.getByRole('button', { name: /delete countrya poultry/i }));
    // Confirm dialog appears.
    const dialog = await screen.findByText(/delete conversation\?/i);
    expect(dialog).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /^Delete$/ }));

    await waitFor(() => {
      expect(spy.mock.calls.some((c) => (c[1] as RequestInit)?.method === 'DELETE')).toBe(true);
    });
  });

  it('shows the empty state when there are no conversations', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse({ conversations: [] }));
    renderSidebar(<ConversationSidebar activeId={null} onSelect={noop} onNew={noop} />);
    await waitFor(() => expect(screen.getByText(/no conversations yet/i)).toBeInTheDocument());
  });

  it('highlights the active conversation', async () => {
    mockRoutes();
    renderSidebar(<ConversationSidebar activeId="c1" onSelect={noop} onNew={noop} />);
    const row = await screen.findByText('CountryA poultry');
    const button = row.closest('button');
    expect(button).toHaveAttribute('aria-current', 'true');
    // The active row also references its name for screen readers via the row button.
    expect(within(button!).getByText('CountryA poultry')).toBeInTheDocument();
  });
});
