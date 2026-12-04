'use client';

/**
 * PersistenceIndicator — makes the per-turn persistence model legible.
 *
 * The backend persists a conversation row at the START of a turn (the
 * `conversation` event) and writes the full turn (content + toolSteps +
 * artifacts + citations + agentTrace) to the store AFTER `done` — so storage is
 * per-turn, not per-token. This indicator narrates that lifecycle:
 *   • streaming  → "streaming…" (the turn hasn't been written yet)
 *   • persisting → "persisting…" (just hit `done`, store write in flight)
 *   • saved      → "saved ✓ · N turns" (the conversation refetch confirms it)
 *
 * It carries no fetching of its own — the caller derives the state from the
 * turn's stream lifecycle + a conversation refetch, so it works the same in the
 * chat column and the Inspector.
 */
import { Check, CloudUpload, Loader2 } from 'lucide-react';
import { cn } from '@/lib/utils';

export type PersistenceState = 'streaming' | 'persisting' | 'saved' | 'idle';

export interface PersistenceIndicatorProps {
  state: PersistenceState;
  /** Stored turn count once saved (the conversation's message count). */
  turnCount?: number | null;
  /** Backend label for the "saved to …" hint (json / redis / postgres). */
  backendLabel?: string;
  className?: string;
}

export function PersistenceIndicator({
  state,
  turnCount,
  backendLabel,
  className,
}: PersistenceIndicatorProps) {
  if (state === 'idle') return null;

  if (state === 'streaming') {
    return (
      <span
        className={cn('inline-flex items-center gap-1 text-caption-xs text-text-muted', className)}
        aria-live="polite"
      >
        <Loader2
          size={11}
          strokeWidth={2}
          aria-hidden="true"
          className="animate-spin motion-reduce:animate-none"
        />
        streaming…
      </span>
    );
  }

  if (state === 'persisting') {
    return (
      <span
        className={cn('inline-flex items-center gap-1 text-caption-xs text-text-secondary', className)}
        aria-live="polite"
        title={backendLabel ? `Writing this turn to ${backendLabel}` : undefined}
      >
        <CloudUpload size={11} strokeWidth={1.75} aria-hidden="true" className="text-brand-green-700" />
        persisting…
      </span>
    );
  }

  // saved
  const count = typeof turnCount === 'number' && turnCount > 0 ? turnCount : null;
  return (
    <span
      className={cn('inline-flex items-center gap-1 text-caption-xs text-brand-green-700', className)}
      aria-live="polite"
      title={backendLabel ? `Saved to ${backendLabel}` : undefined}
    >
      <Check size={12} strokeWidth={2.25} aria-hidden="true" />
      saved
      {count != null ? (
        <span className="tabular-nums-strict text-text-muted">· {count} turns</span>
      ) : null}
    </span>
  );
}
