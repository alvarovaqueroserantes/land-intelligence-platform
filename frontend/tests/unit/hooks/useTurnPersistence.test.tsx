/**
 * useTurnPersistence — the per-turn persistence lifecycle the Assistant shows.
 *
 * Verifies: idle on an unsaved thread; `streaming` while the turn streams; and
 * `persisting` → `saved` (with the stored turn count) once a conversation
 * refetch confirms the new turn landed in the store. Fetch is stubbed; the
 * confirmation refetch hits the conversation BFF.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { renderHook, waitFor } from '@testing-library/react';
import { useTurnPersistence } from '@/hooks/useTurnPersistence';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

/** A stored conversation with `n` assistant turns (each preceded by a user turn). */
function conversation(id: string, assistantTurns: number) {
  const messages: Array<{ role: string; content: string }> = [];
  for (let i = 0; i < assistantTurns; i += 1) {
    messages.push({ role: 'user', content: `q${i}` });
    messages.push({ role: 'assistant', content: `a${i}` });
  }
  return { id, title: 'T', provider: 'auto', messages };
}

describe('useTurnPersistence', () => {
  afterEach(() => vi.restoreAllMocks());

  it('is idle on an unsaved thread (no conversation id)', () => {
    const { result } = renderHook(() =>
      useTurnPersistence({ streaming: false, assistantTurnCount: 0, conversationId: null }),
    );
    expect(result.current.state).toBe('idle');
  });

  it('reports streaming while the turn streams (with a conversation id)', () => {
    const { result } = renderHook(() =>
      useTurnPersistence({ streaming: true, assistantTurnCount: 1, conversationId: 'c1' }),
    );
    expect(result.current.state).toBe('streaming');
  });

  it('transitions persisting → saved once the refetch confirms the turn', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse(conversation('c1', 1)));

    const { result } = renderHook(() =>
      useTurnPersistence({ streaming: false, assistantTurnCount: 1, conversationId: 'c1' }),
    );

    // It begins by persisting, then confirms via the conversation refetch.
    await waitFor(() => expect(result.current.state).toBe('saved'));
    // The stored count includes the user + assistant turn.
    expect(result.current.turnCount).toBe(2);
  });
});
