'use client';

/**
 * Platform · Phase 5 Slice 2.3 — root error boundary
 * Tier-3 calm error per Phase 3 §B.5.
 */
import { useEffect } from 'react';

export default function RootError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    if (process.env.NODE_ENV !== 'production') {
      // eslint-disable-next-line no-console
      console.error('[app/error]', error);
    }
  }, [error]);

  return (
    <div className="grid min-h-screen place-items-center bg-surface-canvas px-6">
      <div className="max-w-md text-center">
        <p className="font-display text-caption-xs uppercase tracking-[0.2em] text-text-muted">
          Platform
        </p>
        <h1 className="mt-4 font-display text-display-sm text-text-primary">
          Something failed loading.
        </h1>
        <p className="mt-3 text-body-md text-text-secondary">
          Try again, or reopen the cockpit if the failure persists.
        </p>
        <pre className="mx-auto mt-6 max-w-sm overflow-x-auto rounded-md bg-surface-sunken p-3 text-left font-mono text-mono-sm text-text-muted">
          {error.message}
          {error.digest ? `\n${error.digest}` : ''}
        </pre>
        <div className="mt-6 flex justify-center gap-2">
          <button
            type="button"
            onClick={reset}
            className="rounded-md bg-brand-green-500 px-4 py-2 text-body-sm font-medium text-text-inverse transition-colors duration-micro hover:bg-brand-green-600"
          >
            Retry
          </button>
          <a
            href="/swarm"
            className="rounded-md border border-border-strong bg-surface-sheet px-4 py-2 text-body-sm font-medium text-text-primary transition-colors duration-micro hover:bg-surface-sunken"
          >
            Go to cockpit
          </a>
        </div>
      </div>
    </div>
  );
}
