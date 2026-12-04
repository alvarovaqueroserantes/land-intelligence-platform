'use client';

/**
 * Platform · Phase 5 Slice 2.1 — AppProviders
 *
 * Single mount point for every cross-cutting provider. Composition order
 * is load-bearing — outer providers must be available to inner ones.
 *
 *   GlobalErrorBoundary  (outermost — catches everything below)
 *     └ NuqsAdapter (App Router URL-state, e.g. Assistant `?c=<conversation>`)
 *         └ ThemeProvider
 *             └ QueryProvider (TanStack)
 *                 └ TooltipProvider (Radix, mounted once globally)
 *                     └ children
 *
 * Toast portal and command-palette mounts are wired by `RouteShell` so
 * they sit inside the providers but outside per-page content.
 */
import { TooltipProvider } from '@radix-ui/react-tooltip';
import { NuqsAdapter } from 'nuqs/adapters/next/app';
import type { ReactNode } from 'react';
import { GlobalErrorBoundary } from './GlobalErrorBoundary';
import { ThemeProvider } from './ThemeProvider';
import { QueryProvider } from './QueryProvider';
import { ToastPortal } from '@/components/ui-v2/Toast';
import {
  CommandPaletteProvider,
  CommandPaletteShell,
} from '@/components/ui-v2/CommandPalette';
import { CommandPaletteContent } from '@/components/shell/CommandPaletteContent';

export function AppProviders({ children }: { children: ReactNode }) {
  return (
    <GlobalErrorBoundary>
      <NuqsAdapter>
        <ThemeProvider>
          <QueryProvider>
            <TooltipProvider delayDuration={200} skipDelayDuration={300}>
              <CommandPaletteProvider>
                {children}
                <CommandPaletteShell>
                  <CommandPaletteContent />
                </CommandPaletteShell>
                <ToastPortal />
              </CommandPaletteProvider>
            </TooltipProvider>
          </QueryProvider>
        </ThemeProvider>
      </NuqsAdapter>
    </GlobalErrorBoundary>
  );
}
