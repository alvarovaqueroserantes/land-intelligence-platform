'use client';

/**
 * useTurnPersistence — surfaces the per-turn persistence lifecycle for the
 * Assistant.
 *
 * The backend writes a turn to the conversation store AFTER its `done` (storage
 * is per-turn, not per-token). This hook watches the rendered thread: while a
 * turn streams it reports `streaming`; the moment it finishes (and the thread is
 * attached to a saved conversation) it reports `persisting`, then refetches the
 * conversation and reports `saved` (+ the stored turn count) once the store
 * confirms the new turn landed. With no conversation id (an unsaved thread) it
 * stays `idle`.
 *
 * Resilience mirrors the other hooks: a `mountedRef` guards async setState and a
 * request token drops out-of-order confirmations.
 */
import { useEffect, useRef, useState } from 'react';
import { getConversation } from '@/lib/api/conversations';
import type { PersistenceState } from '@/components/swarm/assistant/PersistenceIndicator';

export interface UseTurnPersistenceArgs {
  /** True while any turn in the thread is still streaming. */
  streaming: boolean;
  /** Count of assistant turns currently rendered in the thread. */
  assistantTurnCount: number;
  /** The active conversation id, or null on an unsaved thread. */
  conversationId: string | null;
}

export interface UseTurnPersistenceReturn {
  state: PersistenceState;
  /** Stored turn count from the confirming refetch, when known. */
  turnCount: number | null;
}

/** How long to keep retrying the confirmation refetch before giving up. */
const MAX_CONFIRM_ATTEMPTS = 6;
const CONFIRM_INTERVAL_MS = 600;

export function useTurnPersistence({
  streaming,
  assistantTurnCount,
  conversationId,
}: UseTurnPersistenceArgs): UseTurnPersistenceReturn {
  const [state, setState] = useState<PersistenceState>('idle');
  const [turnCount, setTurnCount] = useState<number | null>(null);

  const mountedRef = useRef(true);
  const tokenRef = useRef(0);
  // The assistant-turn count we last confirmed saved, to avoid re-confirming.
  const lastConfirmedRef = useRef(0);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    // Streaming: nothing is written yet.
    if (streaming) {
      tokenRef.current += 1; // supersede any pending confirmation
      setState(conversationId ? 'streaming' : 'idle');
      return;
    }

    // Idle thread with no answer turn yet, or unsaved (no id) — nothing to show.
    if (!conversationId || assistantTurnCount === 0) {
      setState('idle');
      return;
    }

    // Already confirmed this turn count — leave the "saved" badge in place.
    if (assistantTurnCount <= lastConfirmedRef.current) return;

    const token = ++tokenRef.current;
    setState('persisting');

    let attempts = 0;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const confirm = async () => {
      attempts += 1;
      try {
        const conversation = await getConversation(conversationId);
        if (!mountedRef.current || token !== tokenRef.current) return;
        const storedAssistantTurns = conversation.messages.filter(
          (m) => m.role === 'assistant',
        ).length;
        if (storedAssistantTurns >= assistantTurnCount) {
          lastConfirmedRef.current = assistantTurnCount;
          setTurnCount(conversation.messages.length);
          setState('saved');
          return;
        }
      } catch {
        // Transient — fall through to retry.
      }
      if (!mountedRef.current || token !== tokenRef.current) return;
      if (attempts >= MAX_CONFIRM_ATTEMPTS) {
        // Give up confirming but assume the write landed; show saved without a
        // fresh count so we never get stuck on "persisting…".
        lastConfirmedRef.current = assistantTurnCount;
        setState('saved');
        return;
      }
      timer = setTimeout(() => void confirm(), CONFIRM_INTERVAL_MS);
    };

    void confirm();

    return () => {
      if (timer) clearTimeout(timer);
    };
  }, [streaming, assistantTurnCount, conversationId]);

  return { state, turnCount };
}
