'use client';

/**
 * useAgentActions — drives the Inspector's operator-gated Actions panel (Phase 3).
 *
 * Loads the action catalog + per-conversation budget + recent audit
 * (`GET /api/v1/assistant/actions`), proposes an action (a dry-run approval
 * card), and executes an approved one. After a successful execute it decrements
 * `remaining` optimistically and refreshes the catalog so the audit trail and
 * authoritative budget update.
 *
 * Dormant when `enabled` is false (Inspector closed) so it doesn't fetch while
 * nobody is looking — same posture as `useAgentStatus`.
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import {
  executeAction,
  getActionsCatalog,
  proposeAction,
  type ActionsCatalog,
  type ExecuteResult,
  type ProposeResult,
} from '@/lib/api/agentActions';
import { toErrorMessage } from '@/lib/api/errors';

export interface UseAgentActionsOptions {
  /** Scope the budget to the active conversation. */
  conversationId?: string | null;
  /** When false, the hook is dormant (no fetch). Default: true. */
  enabled?: boolean;
}

export interface UseAgentActionsReturn {
  catalog: ActionsCatalog | null;
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
  propose: (action: string, params: Record<string, unknown>) => Promise<ProposeResult>;
  execute: (action: string, params: Record<string, unknown>) => Promise<ExecuteResult>;
}

export function useAgentActions(
  options: UseAgentActionsOptions = {},
): UseAgentActionsReturn {
  const { conversationId = null, enabled = true } = options;

  const [catalog, setCatalog] = useState<ActionsCatalog | null>(null);
  const [loading, setLoading] = useState<boolean>(enabled);
  const [error, setError] = useState<string | null>(null);

  const mountedRef = useRef(true);
  const inFlightRef = useRef(false);
  const conversationIdRef = useRef(conversationId);
  conversationIdRef.current = conversationId;

  const refresh = useCallback(async () => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    try {
      const next = await getActionsCatalog(conversationIdRef.current);
      if (!mountedRef.current) return;
      setCatalog(next);
      setError(null);
    } catch (err) {
      if (!mountedRef.current) return;
      setError(toErrorMessage(err, 'Could not load actions'));
    } finally {
      inFlightRef.current = false;
      if (mountedRef.current) setLoading(false);
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    if (!enabled) {
      setLoading(false);
      return () => {
        mountedRef.current = false;
      };
    }
    setLoading(true);
    void refresh();
    return () => {
      mountedRef.current = false;
    };
  }, [enabled, conversationId, refresh]);

  const propose = useCallback(
    (action: string, params: Record<string, unknown>) => proposeAction(action, params),
    [],
  );

  const execute = useCallback(
    async (action: string, params: Record<string, unknown>) => {
      const result = await executeAction(action, params, conversationIdRef.current);
      if (mountedRef.current && result.ok) {
        // Optimistically reflect the authoritative remaining; then re-fetch so the
        // audit trail catches up.
        setCatalog((prev) =>
          prev
            ? {
                ...prev,
                remaining: result.remaining ?? prev.remaining,
              }
            : prev,
        );
        void refresh();
      }
      return result;
    },
    [refresh],
  );

  return { catalog, loading, error, refresh, propose, execute };
}
