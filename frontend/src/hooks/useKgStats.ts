'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { getKgStats, type KgStats } from '@/lib/api/kg';
import { toErrorMessage } from '@/lib/api/errors';

export interface UseKgStatsReturn {
  data: KgStats | null;
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
}

/**
 * One-shot fetch (with manual refresh) of the KG headline stats + growth
 * series that back the Graph-tab control rail and growth sparkline. No params,
 * no polling — refreshed alongside the graph via the panel's refresh control.
 */
export function useKgStats(): UseKgStatsReturn {
  const [data, setData] = useState<KgStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const mountedRef = useRef(true);
  const reqIdRef = useRef(0);

  const fetchStats = useCallback(async () => {
    const reqId = ++reqIdRef.current;
    setLoading(true);
    try {
      const next = await getKgStats();
      if (!mountedRef.current || reqId !== reqIdRef.current) return;
      setData(next);
      setError(null);
    } catch (err) {
      if (!mountedRef.current || reqId !== reqIdRef.current) return;
      setError(toErrorMessage(err, 'Could not load knowledge-graph stats'));
    } finally {
      if (mountedRef.current && reqId === reqIdRef.current) setLoading(false);
    }
  }, []);

  const refresh = useCallback(async () => {
    await fetchStats();
  }, [fetchStats]);

  useEffect(() => {
    mountedRef.current = true;
    void fetchStats();
    return () => {
      mountedRef.current = false;
    };
  }, [fetchStats]);

  return { data, loading, error, refresh };
}
