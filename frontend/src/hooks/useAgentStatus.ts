'use client';

/**
 * useAgentStatus — drives the Agent Inspector's monitoring panel.
 *
 * Polls the Agent Platform observability snapshot (`/api/assistant-status` →
 * FastAPI `GET /api/v1/assistant/status`): conversation-store backend +
 * reachability + count, runtime posture, and live LLM cost/token/call metrics.
 *
 * Structurally mirrors `useSwarmTelemetry` — ref-held timer, explicit cleanup,
 * `transport` indicator, pause-while-hidden, and a refresh on tab re-focus — on
 * a ~10s cadence (the "is everything working" panel). Dormant when `enabled` is
 * false so it doesn't poll while the Inspector sheet is closed.
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import { getAssistantStatus, type AgentStatus } from '@/lib/api/conversations';
import { toErrorMessage } from '@/lib/api/errors';

export interface UseAgentStatusOptions {
  /** When false, the hook is dormant — no polling. Default: true. */
  enabled?: boolean;
  /** Poll interval in ms. Default: 10000ms. */
  pollMs?: number;
}

export interface UseAgentStatusReturn {
  data: AgentStatus | null;
  loading: boolean;
  error: string | null;
  transport: 'polling' | 'idle';
  refresh: () => Promise<void>;
}

export function useAgentStatus(
  options: UseAgentStatusOptions = {},
): UseAgentStatusReturn {
  const { enabled = true, pollMs = 10000 } = options;

  const [data, setData] = useState<AgentStatus | null>(null);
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
      const next = await getAssistantStatus();
      if (!mountedRef.current) return;
      setData(next);
      setError(null);
    } catch (err) {
      if (!mountedRef.current) return;
      setError(toErrorMessage(err, 'Could not load agent status'));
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
