'use client';

/**
 * useAgentMemory — drives the Inspector's "What I remember" surface (Phase 4).
 *
 * Loads the agent's memory snapshot (`GET /api/v1/assistant/memory`: core
 * profile + long-term notes + the `enabled` flag), adds a memory (optionally
 * pinned to core), and forgets one. Mutations re-fetch so the two groups stay
 * authoritative. Dormant when `enabled` is false (Inspector closed).
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import {
  addMemory,
  deleteMemory,
  getMemory,
  type MemorySnapshot,
} from '@/lib/api/agentMemory';
import { toErrorMessage } from '@/lib/api/errors';

export interface UseAgentMemoryOptions {
  /** When false, the hook is dormant (no fetch). Default: true. */
  enabled?: boolean;
}

export interface UseAgentMemoryReturn {
  data: MemorySnapshot | null;
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
  add: (text: string, core: boolean) => Promise<boolean>;
  forget: (id: string) => Promise<boolean>;
}

export function useAgentMemory(
  options: UseAgentMemoryOptions = {},
): UseAgentMemoryReturn {
  const { enabled = true } = options;

  const [data, setData] = useState<MemorySnapshot | null>(null);
  const [loading, setLoading] = useState<boolean>(enabled);
  const [error, setError] = useState<string | null>(null);

  const mountedRef = useRef(true);
  const inFlightRef = useRef(false);

  const refresh = useCallback(async () => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    try {
      const next = await getMemory();
      if (!mountedRef.current) return;
      setData(next);
      setError(null);
    } catch (err) {
      if (!mountedRef.current) return;
      setError(toErrorMessage(err, 'Could not load memory'));
    } finally {
      inFlightRef.current = false;
      if (mountedRef.current) setLoading(false);
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    if (!enabled) {
      setLoading(false);
      return () => {
        mountedRef.current = false;
      };
    }
    setLoading(true);
    void refresh();
    return () => {
      mountedRef.current = false;
    };
  }, [enabled, refresh]);

  const add = useCallback(
    async (text: string, core: boolean) => {
      const item = await addMemory(text, core);
      if (item) await refresh();
      return item !== null;
    },
    [refresh],
  );

  const forget = useCallback(
    async (id: string) => {
      const ok = await deleteMemory(id);
      if (ok) await refresh();
      return ok;
    },
    [refresh],
  );

  return { data, loading, error, refresh, add, forget };
}
