'use client';

/**
 * useConversations — drives the Assistant-tab conversation sidebar.
 *
 * Owns the conversation list (pinned-first, as returned by the backend), a
 * debounced full-text search, and the rename / pin / delete mutations. Each
 * mutation is optimistic (the row updates instantly) and then reconciled by a
 * background refresh; on failure it rolls back and surfaces a non-fatal error.
 *
 * Mirrors the resilience posture of `useKgGraph` / `useSwarmSessions`:
 * `mountedRef` guards every async setState and a request token drops
 * out-of-order list/search responses so a slow search can't clobber a newer one.
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import {
  deleteConversation,
  listConversations,
  patchConversation,
  searchConversations,
  type ConversationSummary,
} from '@/lib/api/conversations';
import { toErrorMessage } from '@/lib/api/errors';

export interface UseConversationsOptions {
  limit?: number;
  /** Debounce window for search input, in ms. Default 250ms. */
  searchDebounceMs?: number;
}

export interface UseConversationsReturn {
  conversations: ConversationSummary[];
  loading: boolean;
  error: string | null;
  query: string;
  setQuery: (q: string) => void;
  /** Force a fresh list (used after sending a turn that creates a thread). */
  refresh: () => Promise<void>;
  rename: (id: string, title: string) => Promise<void>;
  togglePin: (id: string, pinned: boolean) => Promise<void>;
  remove: (id: string) => Promise<boolean>;
}

export function useConversations(
  options: UseConversationsOptions = {},
): UseConversationsReturn {
  const { limit = 50, searchDebounceMs = 250 } = options;

  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  const [debouncedQuery, setDebouncedQuery] = useState('');

  const mountedRef = useRef(true);
  const reqIdRef = useRef(0);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  // Debounce the raw query into `debouncedQuery`.
  useEffect(() => {
    const trimmed = query.trim();
    if (trimmed === debouncedQuery) return;
    const t = setTimeout(() => setDebouncedQuery(trimmed), searchDebounceMs);
    return () => clearTimeout(t);
  }, [query, debouncedQuery, searchDebounceMs]);

  const load = useCallback(async () => {
    const reqId = ++reqIdRef.current;
    setLoading(true);
    try {
      const next = debouncedQuery
        ? await searchConversations(debouncedQuery, limit)
        : await listConversations(limit);
      if (!mountedRef.current || reqId !== reqIdRef.current) return;
      setConversations(next);
      setError(null);
    } catch (err) {
      if (!mountedRef.current || reqId !== reqIdRef.current) return;
      setError(toErrorMessage(err, 'Could not load conversations'));
    } finally {
      if (mountedRef.current && reqId === reqIdRef.current) setLoading(false);
    }
  }, [debouncedQuery, limit]);

  useEffect(() => {
    void load();
  }, [load]);

  const refresh = useCallback(async () => {
    await load();
  }, [load]);

  const rename = useCallback(
    async (id: string, title: string) => {
      const trimmed = title.trim();
      if (!trimmed) return;
      const prev = conversations;
      setConversations((cs) => cs.map((c) => (c.id === id ? { ...c, title: trimmed } : c)));
      try {
        await patchConversation(id, { title: trimmed });
        await load();
      } catch (err) {
        if (!mountedRef.current) return;
        setConversations(prev);
        setError(toErrorMessage(err, 'Could not rename the conversation'));
      }
    },
    [conversations, load],
  );

  const togglePin = useCallback(
    async (id: string, pinned: boolean) => {
      const prev = conversations;
      setConversations((cs) => cs.map((c) => (c.id === id ? { ...c, pinned } : c)));
      try {
        await patchConversation(id, { pinned });
        await load();
      } catch (err) {
        if (!mountedRef.current) return;
        setConversations(prev);
        setError(toErrorMessage(err, 'Could not pin the conversation'));
      }
    },
    [conversations, load],
  );

  const remove = useCallback(
    async (id: string): Promise<boolean> => {
      const prev = conversations;
      setConversations((cs) => cs.filter((c) => c.id !== id));
      try {
        const deleted = await deleteConversation(id);
        if (!deleted && mountedRef.current) {
          setConversations(prev);
          setError('Could not delete the conversation');
          return false;
        }
        return true;
      } catch (err) {
        if (!mountedRef.current) return false;
        setConversations(prev);
        setError(toErrorMessage(err, 'Could not delete the conversation'));
        return false;
      }
    },
    [conversations],
  );

  return {
    conversations,
    loading,
    error,
    query,
    setQuery,
    refresh,
    rename,
    togglePin,
    remove,
  };
}
