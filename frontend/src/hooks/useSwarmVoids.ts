'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { getSwarmVoids, type SwarmVoidsResponse } from '@/lib/api/swarm';
import { toErrorMessage } from '@/lib/api/errors';

export interface UseSwarmVoidsReturn {
  data: SwarmVoidsResponse | null;
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
}

/**
 * One-shot fetch (with manual refresh) for the LandIntel "Voids" overlay —
 * the latest land run's topological void polygons (probable vacant land).
 *
 * Mirrors `useSwarmCandidates`: stale-while-revalidate, mounted-guard, and an
 * out-of-order request token. Degrades to `null`/empty so the map renders
 * nothing when no land run has produced voids yet (graceful offline).
 */
export function useSwarmVoids(): UseSwarmVoidsReturn {
  const [data, setData] = useState<SwarmVoidsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const mountedRef = useRef(true);
  const reqIdRef = useRef(0);

  const fetchVoids = useCallback(async () => {
    const reqId = ++reqIdRef.current;
    setLoading(true);
    try {
      const next = await getSwarmVoids();
      if (!mountedRef.current || reqId !== reqIdRef.current) return;
      setData(next);
      setError(null);
    } catch (err) {
      if (!mountedRef.current || reqId !== reqIdRef.current) return;
      setError(toErrorMessage(err, 'Could not load swarm voids'));
    } finally {
      if (mountedRef.current && reqId === reqIdRef.current) setLoading(false);
    }
  }, []);

  const refresh = useCallback(async () => {
    await fetchVoids();
  }, [fetchVoids]);

  useEffect(() => {
    mountedRef.current = true;
    void fetchVoids();
    return () => {
      mountedRef.current = false;
    };
  }, [fetchVoids]);

  return { data, loading, error, refresh };
}
