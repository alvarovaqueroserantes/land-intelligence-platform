'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { getSystemFlags, type SystemFlags } from '@/lib/api/systemFlags';
import { toErrorMessage } from '@/lib/api/errors';

export interface UseSystemFlagsReturn {
  data: SystemFlags | null;
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
}

/**
 * One-shot loader for the agent-backbone feature-flag matrix. Flag state changes
 * out-of-band (deployment / .env), so we fetch once on mount (when `enabled`)
 * and expose a manual `refresh` — no poll.
 */
export function useSystemFlags(enabled = true): UseSystemFlagsReturn {
  const [data, setData] = useState<SystemFlags | null>(null);
  const [loading, setLoading] = useState<boolean>(enabled);
  const [error, setError] = useState<string | null>(null);
  const mountedRef = useRef<boolean>(true);
  const inFlightRef = useRef<boolean>(false);

  const load = useCallback(async () => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    setLoading(true);
    try {
      const next = await getSystemFlags();
      if (!mountedRef.current) return;
      setData(next);
      setError(null);
    } catch (err) {
      if (!mountedRef.current) return;
      setError(toErrorMessage(err, 'Could not load the feature-flag matrix'));
    } finally {
      inFlightRef.current = false;
      if (mountedRef.current) setLoading(false);
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    if (enabled) void load();
    else setLoading(false);
    return () => {
      mountedRef.current = false;
    };
  }, [enabled, load]);

  return { data, loading, error, refresh: load };
}
