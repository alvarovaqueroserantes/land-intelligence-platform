'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { getSwarmRunStatus, type SwarmRunStatus } from '@/lib/api/swarm';
import { toErrorMessage } from '@/lib/api/errors';

export interface UseSwarmRunStatusOptions {
  /** When false, the hook is dormant — no polling. Default: true. */
  enabled?: boolean;
  /** Poll interval in ms. Default: 10000ms. */
  pollMs?: number;
}

export interface UseSwarmRunStatusReturn {
  data: SwarmRunStatus | null;
  loading: boolean;
  error: string | null;
  transport: 'polling' | 'idle';
  refresh: () => Promise<void>;
}

/**
 * Polling-only run-status feed for the Autonomous Asset-Class Swarm Monitor.
 *
 * Tells the Live view whether a run is active (daemon + worker liveness) and
 * carries the daemon/worker PIDs. Structurally mirrors `useSwarmTelemetry`
 * (ref-held timer, explicit cleanup, `transport` indicator, pause-while-hidden)
 * but targets `/api/swarm-run-status` on a ~10s cadence.
 */
export function useSwarmRunStatus(
  options: UseSwarmRunStatusOptions = {},
): UseSwarmRunStatusReturn {
  const { enabled = true, pollMs = 10000 } = options;

  const [data, setData] = useState<SwarmRunStatus | null>(null);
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
      const next = await getSwarmRunStatus();
      if (!mountedRef.current) return;
      setData(next);
      setError(null);
    } catch (err) {
      if (!mountedRef.current) return;
      setError(toErrorMessage(err, 'Could not load swarm run status'));
    } finally {
      inFlightRef.current = false;
      if (mountedRef.current) setLoading(false);
    }
  }, []);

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
