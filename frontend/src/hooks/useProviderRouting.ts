'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { getProviderRouting, type RoutingMatrix } from '@/lib/api/providers';
import { toErrorMessage } from '@/lib/api/errors';

export interface UseProviderRoutingReturn {
  data: RoutingMatrix | null;
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
}

/**
 * One-shot loader for the model-router matrix. Routing is static config, so we
 * fetch once on mount (when `enabled`) and expose a manual `refresh` — no poll.
 */
export function useProviderRouting(enabled = true): UseProviderRoutingReturn {
  const [data, setData] = useState<RoutingMatrix | null>(null);
  const [loading, setLoading] = useState<boolean>(enabled);
  const [error, setError] = useState<string | null>(null);
  const mountedRef = useRef<boolean>(true);
  const inFlightRef = useRef<boolean>(false);

  const load = useCallback(async () => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    setLoading(true);
    try {
      const next = await getProviderRouting();
      if (!mountedRef.current) return;
      setData(next);
      setError(null);
    } catch (err) {
      if (!mountedRef.current) return;
      setError(toErrorMessage(err, 'Could not load the model-router matrix'));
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
