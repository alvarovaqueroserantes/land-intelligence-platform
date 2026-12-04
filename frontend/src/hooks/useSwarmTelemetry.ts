'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { fetchSwarmTelemetry, type SwarmTelemetry } from '@/lib/api/swarm';
import { toErrorMessage } from '@/lib/api/errors';

export interface UseSwarmTelemetryOptions {
  /** When false, the hook is dormant — no polling. Default: true. */
  enabled?: boolean;
  /** Poll interval in ms. Default: 15000ms. */
  pollMs?: number;
  /** Number of recent cycles to request. Default: 50. */
  limit?: number;
}

export interface UseSwarmTelemetryReturn {
  data: SwarmTelemetry | null;
  loading: boolean;
  error: string | null;
  transport: 'polling' | 'idle';
  refresh: () => Promise<void>;
}

/**
 * Polling-only Mission Control telemetry feed for the Autonomous Asset-Class
 * Swarm. Structurally mirrors `useSwarmInsights` (ref-held timer, explicit
 * cleanup, `transport` indicator, pause-while-hidden) but targets
 * `/api/swarm-telemetry` and polls on a slower (15s) cadence — telemetry
 * rolls up less frequently than the per-cycle insight feed.
 */
export function useSwarmTelemetry(
  options: UseSwarmTelemetryOptions = {},
): UseSwarmTelemetryReturn {
  const { enabled = true, pollMs = 15000, limit = 50 } = options;

  const [data, setData] = useState<SwarmTelemetry | null>(null);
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
      const next = await fetchSwarmTelemetry(limit);
      if (!mountedRef.current) return;
      setData(next);
      setError(null);
    } catch (err) {
      if (!mountedRef.current) return;
      setError(toErrorMessage(err, 'Could not load swarm telemetry'));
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
