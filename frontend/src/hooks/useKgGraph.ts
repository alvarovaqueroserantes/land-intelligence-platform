'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { getKgGraph, type KgGraphFilters, type KgGraphResponse } from '@/lib/api/kg';
import { toErrorMessage } from '@/lib/api/errors';

export interface UseKgGraphReturn {
  data: KgGraphResponse | null;
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
}

/**
 * One-shot fetch (with manual refresh) of the cross-run KG for the Graph tab.
 *
 * Re-fetches whenever a filter changes — NOT polling (the KG is a slow,
 * cross-run store; live growth is shown via the stats sparkline + manual
 * refresh). Stale-while-revalidate: the prior graph stays rendered while the
 * next loads, so the force layout never blanks out mid-filter. Out-of-order
 * responses are dropped via a request token, exactly like `useSwarmCandidates`.
 *
 * The individual filter primitives are passed as args (rather than the object)
 * so the effect's dependency array stays stable across renders even when the
 * caller rebuilds the filter object inline.
 */
export function useKgGraph(filters: KgGraphFilters = {}): UseKgGraphReturn {
  const { country, assetClass, minConfidence, sinceRun, limit } = filters;
  // Predicates is an array; serialize to a stable string for the dep array.
  const predicatesKey = (filters.predicates ?? []).join(',');

  const [data, setData] = useState<KgGraphResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const mountedRef = useRef(true);
  const reqIdRef = useRef(0);

  const fetchGraph = useCallback(async () => {
    const reqId = ++reqIdRef.current;
    setLoading(true);
    try {
      const next = await getKgGraph({
        country,
        assetClass,
        predicates: predicatesKey ? predicatesKey.split(',') : undefined,
        minConfidence,
        sinceRun,
        limit,
      });
      if (!mountedRef.current || reqId !== reqIdRef.current) return;
      setData(next);
      setError(null);
    } catch (err) {
      if (!mountedRef.current || reqId !== reqIdRef.current) return;
      setError(toErrorMessage(err, 'Could not load the knowledge graph'));
    } finally {
      if (mountedRef.current && reqId === reqIdRef.current) setLoading(false);
    }
  }, [country, assetClass, predicatesKey, minConfidence, sinceRun, limit]);

  const refresh = useCallback(async () => {
    await fetchGraph();
  }, [fetchGraph]);

  useEffect(() => {
    mountedRef.current = true;
    void fetchGraph();
    return () => {
      mountedRef.current = false;
    };
  }, [fetchGraph]);

  return { data, loading, error, refresh };
}
