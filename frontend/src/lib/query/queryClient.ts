/**
 * Platform · Phase 5 Slice 5.1 — TanStack Query client
 *
 * Single source of truth for server-state fetching. Phase 3 §C.3 contract:
 *   staleTime: 30s, gcTime: 5min, refetchOnWindowFocus, refetchOnReconnect,
 *   retry: 2 with exponential backoff capped at 10s.
 *
 * Query keys live in `queryKeys.ts` so we never typo a string.
 */
import { QueryClient } from '@tanstack/react-query';

export const createQueryClient = () =>
  new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: 30_000,
        gcTime:    5 * 60_000,
        refetchOnWindowFocus: true,
        refetchOnReconnect:   true,
        retry: 2,
        retryDelay: (attempt) => Math.min(1000 * 2 ** attempt, 10_000),
      },
      mutations: {
        retry: 0,
      },
    },
  });
