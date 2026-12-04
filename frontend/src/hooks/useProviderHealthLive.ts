'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { getProviderHealthLive, type ProviderHealthLive } from '@/lib/api/providers';
import { toErrorMessage } from '@/lib/api/errors';

export interface UseProviderHealthLiveOptions {
  /** When false, the hook is dormant — no polling. Default: true. */
  enabled?: boolean;
  /** Poll interval in ms. Default: 12000ms (health rolls up slowly). */
  pollMs?: number;
}

export interface UseProviderHealthLiveReturn {
  data: ProviderHealthLive | null;
  loading: boolean;
  error: string | null;
  transport: 'polling' | 'idle';
  refresh: () => Promise<void>;
}

/**
 * Dormant-by-default provider-health poll for the cockpit Backbone panel.
 * Structurally mirrors `useSwarmTelemetry` (ref-held timer, explicit cleanup,
 * `transport` indicator, pause-while-hidden). Mount it with `enabled` bound to
 * "the Backbone segment is active" so it never polls in the background.
 */
export function useProviderHealthLive(
  options: UseProviderHealthLiveOptions = {},
): UseProviderHealthLiveReturn {
  const { enabled = true, pollMs = 12000 } = options;

  const [data, setData] = useState<ProviderHealthLive | null>(null);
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
      const next = await getProviderHealthLive();
      if (!mountedRef.current) return;
      setData(next);
      setError(null);
    } catch (err) {
      if (!mountedRef.current) return;
      setError(toErrorMessage(err, 'Could not load provider health'));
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
