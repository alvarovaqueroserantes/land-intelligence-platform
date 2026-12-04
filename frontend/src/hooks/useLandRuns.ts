'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import {
  getLandRuns,
  getLatestLandRun,
  getLandRunPortfolio,
  type LandRunsResponse,
  type LandRunIndexEntry,
  type LandRunPortfolio,
} from '@/lib/api/swarm';
import { toErrorMessage } from '@/lib/api/errors';

/**
 * One-shot fetch hooks (with manual refresh) for the LandIntel land-runs
 * surfaces. All three mirror `useSwarmCandidates`: stale-while-revalidate,
 * mounted-guard, and an out-of-order request token, degrading to `null`/empty
 * so the KPI/History surfaces render nothing on a partial/empty backend.
 */

export interface UseLandRunsOptions {
  /** Max index rows to request. Default 20. */
  limit?: number;
  /** Country ISO2 filter (server-side). Empty = all. */
  country?: string;
  /** Asset-class filter (server-side). Empty = all. */
  assetClass?: string;
}

export interface UseLandRunsReturn {
  data: LandRunsResponse | null;
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
}

export function useLandRuns(
  { limit = 20, country, assetClass }: UseLandRunsOptions = {},
): UseLandRunsReturn {
  const [data, setData] = useState<LandRunsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const mountedRef = useRef(true);
  const reqIdRef = useRef(0);

  const fetchRuns = useCallback(async () => {
    const reqId = ++reqIdRef.current;
    setLoading(true);
    try {
      const next = await getLandRuns({ limit, country, assetClass });
      if (!mountedRef.current || reqId !== reqIdRef.current) return;
      setData(next);
      setError(null);
    } catch (err) {
      if (!mountedRef.current || reqId !== reqIdRef.current) return;
      setError(toErrorMessage(err, 'Could not load land runs'));
    } finally {
      if (mountedRef.current && reqId === reqIdRef.current) setLoading(false);
    }
  }, [limit, country, assetClass]);

  const refresh = useCallback(async () => {
    await fetchRuns();
  }, [fetchRuns]);

  useEffect(() => {
    mountedRef.current = true;
    void fetchRuns();
    return () => {
      mountedRef.current = false;
    };
  }, [fetchRuns]);

  return { data, loading, error, refresh };
}

export interface UseLatestLandRunOptions {
  /** Country ISO2 filter (server-side). Empty = all. */
  country?: string;
  /** Asset-class filter (server-side). Empty = all. */
  assetClass?: string;
}

export interface UseLatestLandRunReturn {
  data: LandRunIndexEntry | null;
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
}

export function useLatestLandRun(
  { country, assetClass }: UseLatestLandRunOptions = {},
): UseLatestLandRunReturn {
  const [data, setData] = useState<LandRunIndexEntry | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const mountedRef = useRef(true);
  const reqIdRef = useRef(0);

  const fetchLatest = useCallback(async () => {
    const reqId = ++reqIdRef.current;
    setLoading(true);
    try {
      const next = await getLatestLandRun({ country, assetClass });
      if (!mountedRef.current || reqId !== reqIdRef.current) return;
      setData(next);
      setError(null);
    } catch (err) {
      if (!mountedRef.current || reqId !== reqIdRef.current) return;
      setError(toErrorMessage(err, 'Could not load the latest land run'));
    } finally {
      if (mountedRef.current && reqId === reqIdRef.current) setLoading(false);
    }
  }, [country, assetClass]);

  const refresh = useCallback(async () => {
    await fetchLatest();
  }, [fetchLatest]);

  useEffect(() => {
    mountedRef.current = true;
    void fetchLatest();
    return () => {
      mountedRef.current = false;
    };
  }, [fetchLatest]);

  return { data, loading, error, refresh };
}

export interface UseLandRunPortfolioReturn {
  data: LandRunPortfolio | null;
  loading: boolean;
  error: string | null;
}

/**
 * Fetch one land run's portfolio bundle. Only fetches when `runRef` is
 * non-null; a `null` ref leaves `data` null and `loading` false (idle).
 */
export function useLandRunPortfolio(runRef: string | null): UseLandRunPortfolioReturn {
  const [data, setData] = useState<LandRunPortfolio | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const mountedRef = useRef(true);
  const reqIdRef = useRef(0);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (!runRef) {
      setData(null);
      setError(null);
      setLoading(false);
      return;
    }
    const reqId = ++reqIdRef.current;
    setLoading(true);
    void (async () => {
      try {
        const next = await getLandRunPortfolio(runRef);
        if (!mountedRef.current || reqId !== reqIdRef.current) return;
        setData(next);
        setError(null);
      } catch (err) {
        if (!mountedRef.current || reqId !== reqIdRef.current) return;
        setError(toErrorMessage(err, 'Could not load the land-run portfolio'));
      } finally {
        if (mountedRef.current && reqId === reqIdRef.current) setLoading(false);
      }
    })();
  }, [runRef]);

  return { data, loading, error };
}
