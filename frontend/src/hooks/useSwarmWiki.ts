'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import {
  getSwarmWikiIndex,
  getSwarmWikiEntry,
  triggerSwarmConsolidation,
  type SwarmWikiIndex,
  type SwarmWikiContent,
  type SwarmConsolidationResult,
} from '@/lib/api/swarm';
import { toErrorMessage } from '@/lib/api/errors';

export interface UseSwarmWikiReturn {
  /** Full index of compiled wiki entries (section + name pairs). */
  index: SwarmWikiIndex | null;
  /** The currently selected entry's Markdown content. */
  content: SwarmWikiContent | null;
  /** Whether the index is loading. */
  indexLoading: boolean;
  /** Whether a content fetch is in-flight. */
  contentLoading: boolean;
  /** Last error message, if any. */
  error: string | null;
  /** Result of the last manual consolidation trigger. */
  consolidationResult: SwarmConsolidationResult | null;
  /** Whether a consolidation is currently running. */
  consolidating: boolean;
  /** Reload the wiki index. */
  refreshIndex: () => Promise<void>;
  /** Fetch a specific section's Markdown content. */
  fetchEntry: (section: string, name: string) => Promise<void>;
  /** Manually trigger the Drift consolidation daemon. */
  runConsolidation: (force?: boolean) => Promise<void>;
}

/**
 * Hook for the LLM Wiki surface (Swarm → Wiki tab).
 *
 * Fetches the wiki entry index on mount and exposes `fetchEntry` for on-demand
 * content loading (click-to-open).  `runConsolidation` triggers the Drift
 * overnight synthesis daemon directly from the UI.
 */
export function useSwarmWiki(): UseSwarmWikiReturn {
  const [index, setIndex] = useState<SwarmWikiIndex | null>(null);
  const [content, setContent] = useState<SwarmWikiContent | null>(null);
  const [indexLoading, setIndexLoading] = useState<boolean>(true);
  const [contentLoading, setContentLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [consolidationResult, setConsolidationResult] = useState<SwarmConsolidationResult | null>(
    null,
  );
  const [consolidating, setConsolidating] = useState<boolean>(false);
  const mountedRef = useRef<boolean>(true);

  const refreshIndex = useCallback(async () => {
    setIndexLoading(true);
    setError(null);
    try {
      const idx = await getSwarmWikiIndex();
      if (!mountedRef.current) return;
      setIndex(idx);
    } catch (err) {
      if (!mountedRef.current) return;
      setError(toErrorMessage(err, 'Could not load LLM Wiki index'));
    } finally {
      if (mountedRef.current) setIndexLoading(false);
    }
  }, []);

  const fetchEntry = useCallback(async (section: string, name: string) => {
    setContentLoading(true);
    setError(null);
    try {
      const entry = await getSwarmWikiEntry(section, name);
      if (!mountedRef.current) return;
      setContent(entry);
    } catch (err) {
      if (!mountedRef.current) return;
      setError(toErrorMessage(err, `Could not load wiki entry ${section}/${name}`));
    } finally {
      if (mountedRef.current) setContentLoading(false);
    }
  }, []);

  const runConsolidation = useCallback(async (force = false) => {
    setConsolidating(true);
    setError(null);
    setConsolidationResult(null);
    try {
      const result = await triggerSwarmConsolidation(force);
      if (!mountedRef.current) return;
      setConsolidationResult(result);
      // Refresh the index after consolidation so new entries appear.
      const idx = await getSwarmWikiIndex();
      if (!mountedRef.current) return;
      setIndex(idx);
    } catch (err) {
      if (!mountedRef.current) return;
      setError(toErrorMessage(err, 'Could not trigger wiki consolidation'));
    } finally {
      if (mountedRef.current) setConsolidating(false);
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    void refreshIndex();
    return () => {
      mountedRef.current = false;
    };
  }, [refreshIndex]);

  return {
    index,
    content,
    indexLoading,
    contentLoading,
    error,
    consolidationResult,
    consolidating,
    refreshIndex,
    fetchEntry,
    runConsolidation,
  };
}
