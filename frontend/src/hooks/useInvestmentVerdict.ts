'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { getInvestmentVerdict, type TribunalDecision } from '@/lib/api/dashboard';
import { toErrorMessage } from '@/lib/api/errors';

export interface UseInvestmentVerdictReturn {
  data: TribunalDecision | null;
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
}

/**
 * One-shot loader for a run's tribunal decision (verdict + CFO/Risk debate).
 * Re-fetches when `runRef` changes; `null` runRef → the latest run. No poll —
 * a signed verdict is an artifact, not a live stream.
 */
export function useInvestmentVerdict(
  runRef: string | null = null,
  enabled = true,
): UseInvestmentVerdictReturn {
  const [data, setData] = useState<TribunalDecision | null>(null);
  const [loading, setLoading] = useState<boolean>(enabled);
  const [error, setError] = useState<string | null>(null);
  const mountedRef = useRef<boolean>(true);
  const inFlightRef = useRef<boolean>(false);

  const load = useCallback(async () => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    setLoading(true);
    try {
      const next = await getInvestmentVerdict(runRef);
      if (!mountedRef.current) return;
      setData(next);
      setError(null);
    } catch (err) {
      if (!mountedRef.current) return;
      setError(toErrorMessage(err, 'Could not load the tribunal decision'));
    } finally {
      inFlightRef.current = false;
      if (mountedRef.current) setLoading(false);
    }
  }, [runRef]);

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
