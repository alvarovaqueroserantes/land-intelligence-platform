'use client';

/**
 * Platform · Phase 5 Slice 5.1 — QueryProvider
 *
 * Wraps the app in TanStack Query's QueryClientProvider. A single client
 * is instantiated lazily so it survives HMR and never re-creates the
 * cache mid-session.
 */
import { useState, type ReactNode } from 'react';
import { QueryClientProvider } from '@tanstack/react-query';
import { createQueryClient } from '@/lib/query/queryClient';

export function QueryProvider({ children }: { children: ReactNode }) {
  const [client] = useState(() => createQueryClient());
  return <QueryClientProvider client={client}>{children}</QueryClientProvider>;
}
