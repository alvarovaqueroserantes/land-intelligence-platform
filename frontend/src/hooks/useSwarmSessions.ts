'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { getSwarmSessions, type SwarmSessionsResponse } from '@/lib/api/swarm';
import { toErrorMessage } from '@/lib/api/errors';

export interface UseSwarmSessionsOptions {
  /** When false, the hook is dormant — no polling. Default: true. */
  enabled?: boolean;
  /** Poll interval in ms. Default: 30000ms (history changes slowly). */
  pollMs?: number;
  /** Number of recent sessions to request. Default: 50. */
  limit?: number;
}

export interface UseSwarmSessionsReturn {
  data: SwarmSessionsResponse | null;
  loading: boolean;
  error: string | null;
  transport: 'polling' | 'idle';
  refresh: () => Promise<void>;
}

/**
 * Polling-only session-ledger feed for the Monitor · History view.
 *
 * Structurally mirrors `useSwarmTelemetry` (ref-held timer, explicit cleanup,
 * `transport` indicator, pause-while-hidden) but targets `/api/swarm-sessions`
 * on a slow (30s) cadence — past runs change only when a run starts or stops,
 * and the operator can force an immediate fetch via `refresh()`.
 */
export function useSwarmSessions(
  options: UseSwarmSessionsOptions = {},
): UseSwarmSessionsReturn {
  const { enabled = true, pollMs = 30000, limit = 50 } = options;

  const [data, setData] = useState<SwarmSessionsResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(enabled);
  const [error, setError] = useState<string | null>(null);
  const [transport, setTransport] = useState<'polling' | 'idle'>('idle');

  const pollTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const inFlightRef = useRef<boolean>(false);
  const mountedRef = useRef<boolean>(true);

  const stopPolling = useCallback(() => {
    if (pollTimerRef.current) {
      clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  const tick = useCallback(async () => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    try {
      const next = await getSwarmSessions(limit);
      if (!mountedRef.current) return;
      setData(next);
      setError(null);
    } catch (err) {
      if (!mountedRef.current) return;
      setError(toErrorMessage(err, 'Could not load swarm sessions'));
    } finally {
      inFlightRef.current = false;
      if (mountedRef.current) setLoading(false);
    }
  }, [limit]);

  const refresh = useCallback(async () => {
    await tick();
  }, [tick]);

  const startPolling = useCallback(() => {
    stopPolling();
    setTransport('polling');
    void tick();
    pollTimerRef.current = setInterval(() => {
      // Skip the network when the tab is backgrounded.
      if (typeof document !== 'undefined' && document.hidden) return;
      void tick();
    }, pollMs);
  }, [pollMs, stopPolling, tick]);

  useEffect(() => {
    mountedRef.current = true;
    if (!enabled) {
      stopPolling();
      setTransport('idle');
      setLoading(false);
      return () => {
        mountedRef.current = false;
        stopPolling();
      };
    }

    setLoading(true);
    startPolling();

    const onVisibility = () => {
      if (typeof document !== 'undefined' && !document.hidden) void tick();
    };
    document.addEventListener('visibilitychange', onVisibility);

    return () => {
      mountedRef.current = false;
      document.removeEventListener('visibilitychange', onVisibility);
      stopPolling();
    };
  }, [enabled, startPolling, stopPolling, tick]);

  return { data, loading, error, transport, refresh };
}
