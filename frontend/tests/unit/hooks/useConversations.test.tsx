/**
 * PR3 — `useConversations` (Assistant sidebar data hook).
 *
 * Verifies: initial list load, debounced search → search endpoint, and the
 * optimistic rename / pin / delete mutations (each updates the row instantly
 * then reconciles via a refresh). Fetch is stubbed; no BFF/FastAPI required.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, renderHook, waitFor } from '@testing-library/react';
import { useConversations } from '@/hooks/useConversations';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

/** Route by path so list / search / patch / delete each get a sensible reply. */
function mockRoutes(handlers: {
  list?: () => Response;
  search?: () => Response;
  patch?: () => Response;
  del?: () => Response;
}) {
  return vi.spyOn(globalThis, 'fetch').mockImplementation((input, init) => {
    const url = typeof input === 'string' ? input : String(input);
    const method = (init?.method ?? 'GET').toUpperCase();
    if (method === 'DELETE') return Promise.resolve((handlers.del ?? (() => jsonResponse({ deleted: true })))());
    if (method === 'PATCH') {
      return Promise.resolve((handlers.patch ?? (() => jsonResponse({ id: 'x', messages: [] })))());
    }
    if (url.includes('/search')) {
      return Promise.resolve((handlers.search ?? (() => jsonResponse({ conversations: [] })))());
    }
    return Promise.resolve((handlers.list ?? (() => jsonResponse({ conversations: [] })))());
  });
}

describe('useConversations', () => {
  afterEach(() => vi.restoreAllMocks());

  it('loads the list on mount (pinned-first as returned)', async () => {
    mockRoutes({
      list: () =>
        jsonResponse({
          conversations: [
            { id: 'p', title: 'Pinned', pinned: true },
            { id: 'a', title: 'Alpha' },
          ],
        }),
    });
    const { result } = renderHook(() => useConversations());
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.conversations.map((c) => c.id)).toEqual(['p', 'a']);
    expect(result.current.conversations[0].pinned).toBe(true);
  });

  it('debounces the query into the search endpoint', async () => {
    const spy = mockRoutes({
      search: () => jsonResponse({ conversations: [{ id: 'm', title: 'CountryA' }], query: 'mal' }),
    });
    const { result } = renderHook(() => useConversations({ searchDebounceMs: 10 }));
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => result.current.setQuery('mal'));
    await waitFor(() =>
      expect(result.current.conversations.map((c) => c.id)).toEqual(['m']),
    );
    const searched = spy.mock.calls.some((c) => String(c[0]).includes('/search'));
    expect(searched).toBe(true);
  });

  it('renames optimistically and the reconcile-refresh keeps the new title', async () => {
    // The server reflects the patch on the next list (post-mutation refresh).
    const title = { current: 'Old' };
    mockRoutes({
      list: () => jsonResponse({ conversations: [{ id: 'c1', title: title.current }] }),
      patch: () => {
        title.current = 'New';
        return jsonResponse({ id: 'c1', title: 'New', messages: [] });
      },
    });
    const { result } = renderHook(() => useConversations());
    await waitFor(() => expect(result.current.conversations).toHaveLength(1));

    await act(async () => {
      await result.current.rename('c1', 'New');
    });
    await waitFor(() => expect(result.current.conversations[0].title).toBe('New'));
  });

  it('toggles pin optimistically and the reconcile-refresh keeps it pinned', async () => {
    const pinned = { current: false };
    mockRoutes({
      list: () => jsonResponse({ conversations: [{ id: 'c1', title: 'A', pinned: pinned.current }] }),
      patch: () => {
        pinned.current = true;
        return jsonResponse({ id: 'c1', title: 'A', pinned: true, messages: [] });
      },
    });
    const { result } = renderHook(() => useConversations());
    await waitFor(() => expect(result.current.conversations).toHaveLength(1));

    await act(async () => {
      await result.current.togglePin('c1', true);
    });
    await waitFor(() => expect(result.current.conversations[0].pinned).toBe(true));
  });

  it('removes a row and returns true on a successful delete', async () => {
    mockRoutes({
      list: () => jsonResponse({ conversations: [{ id: 'c1', title: 'A' }, { id: 'c2', title: 'B' }] }),
      del: () => jsonResponse({ deleted: true }),
    });
    const { result } = renderHook(() => useConversations());
    await waitFor(() => expect(result.current.conversations).toHaveLength(2));

    let ok = false;
    await act(async () => {
      ok = await result.current.remove('c1');
    });
    expect(ok).toBe(true);
    expect(result.current.conversations.map((c) => c.id)).not.toContain('c1');
  });

  it('rolls back a delete that the backend reports as not deleted', async () => {
    mockRoutes({
      list: () => jsonResponse({ conversations: [{ id: 'c1', title: 'A' }] }),
      del: () => jsonResponse({ deleted: false }),
    });
    const { result } = renderHook(() => useConversations());
    await waitFor(() => expect(result.current.conversations).toHaveLength(1));

    let ok = true;
    await act(async () => {
      ok = await result.current.remove('c1');
    });
    expect(ok).toBe(false);
    // Rolled back — the row is restored and an error is surfaced.
    expect(result.current.conversations.map((c) => c.id)).toContain('c1');
    expect(result.current.error).toBeTruthy();
  });

  it('surfaces a friendly error when the list call fails', async () => {
    mockRoutes({ list: () => jsonResponse({ error: 'store down' }, 500) });
    const { result } = renderHook(() => useConversations());
    await waitFor(() => expect(result.current.error).toMatch(/store down/));
  });
});
