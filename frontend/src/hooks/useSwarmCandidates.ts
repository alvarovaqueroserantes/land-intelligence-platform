'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import {
  getSwarmCandidates,
  type SwarmCandidatesResponse,
} from '@/lib/api/swarm';
import { toErrorMessage } from '@/lib/api/errors';

export interface UseSwarmCandidatesOptions {
  /** Asset-class filter (server-side). Empty = all. */
  assetClass?: string;
  /** Country ISO2 filter (server-side). Empty = all. */
  country?: string;
  /** Max features to request. Default 5000. */
  limit?: number;
}

export interface UseSwarmCandidatesReturn {
  data: SwarmCandidatesResponse | null;
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
}

/**
 * One-shot fetch (with manual refresh) for the Flow-1 candidate map.
 *
 * Re-fetches whenever a filter changes. Stale-while-revalidate: the prior
 * collection stays rendered while the next loads, so the map never blanks
 * out mid-filter. Ignores out-of-order responses via a request token.
 */
export function useSwarmCandidates(
  { assetClass, country, limit = 5000 }: UseSwarmCandidatesOptions = {},
): UseSwarmCandidatesReturn {
  const [data, setData] = useState<SwarmCandidatesResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const mountedRef = useRef(true);
  const reqIdRef = useRef(0);

  const fetchCandidates = useCallback(async () => {
    const reqId = ++reqIdRef.current;
    setLoading(true);
    try {
      const next = await getSwarmCandidates({ assetClass, country, limit });
      // Drop stale responses (a newer request superseded this one).
      if (!mountedRef.current || reqId !== reqIdRef.current) return;
      setData(next);
      setError(null);
    } catch (err) {
      if (!mountedRef.current || reqId !== reqIdRef.current) return;
      setError(toErrorMessage(err, 'Could not load swarm candidates'));
    } finally {
      if (mountedRef.current && reqId === reqIdRef.current) setLoading(false);
    }
  }, [assetClass, country, limit]);

  const refresh = useCallback(async () => {
    await fetchCandidates();
  }, [fetchCandidates]);

  useEffect(() => {
    mountedRef.current = true;
    void fetchCandidates();
    return () => {
      mountedRef.current = false;
    };
  }, [fetchCandidates]);

  return { data, loading, error, refresh };
}
