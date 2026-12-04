'use client';

/**
 * Platform · Phase 5 Slice 2.1 — GlobalErrorBoundary
 *
 * Catches render errors before `app/error.tsx` is invoked so transient
 * state errors don't take down the app shell. Falls back to a calm
 * tier-3 error per Phase 3 §B.5: monogram + headline + cause + actions.
 */
import { Component, type ErrorInfo, type ReactNode } from 'react';

interface Props {
  children: ReactNode;
  fallback?: (props: { error: Error; reset: () => void }) => ReactNode;
}

interface State {
  error: Error | null;
}

export class GlobalErrorBoundary extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    if (process.env.NODE_ENV !== 'production') {
      // eslint-disable-next-line no-console
      console.error('[GlobalErrorBoundary]', error, info);
    }
  }

  reset = () => this.setState({ error: null });

  render() {
    if (this.state.error) {
      if (this.props.fallback) {
        return this.props.fallback({ error: this.state.error, reset: this.reset });
      }
      return (
        <div
          role="alert"
          className="grid min-h-screen place-items-center bg-surface-canvas px-6"
        >
          <div className="max-w-md text-center">
            <p className="font-display text-caption-xs uppercase tracking-[0.2em] text-text-muted">
              Platform
            </p>
            <h1 className="mt-4 font-display text-display-sm text-text-primary">
              Something failed loading.
            </h1>
            <p className="mt-3 text-body-md text-text-secondary">
              We caught it before it took the app down. Try again, or reopen the cockpit.
            </p>
            <pre className="mx-auto mt-6 max-w-sm overflow-x-auto rounded-md bg-surface-sunken p-3 text-left font-mono text-mono-sm text-text-muted">
              {this.state.error.message}
            </pre>
            <div className="mt-6 flex justify-center gap-2">
              <button
                type="button"
                onClick={this.reset}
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
    return this.props.children;
  }
}
