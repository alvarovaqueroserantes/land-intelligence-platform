'use client';

/**
 * ChangeList — the change-set stage's diff view (Phase 3 change-set engine).
 *
 * Renders one {@link DiffCard} per staged op from a server dry-run, with a
 * header count and a clear failure banner when an op could not be staged
 * (`failedIndex`). Read-only; the {@link ConfirmBar} owns apply/cancel.
 */
import { AlertTriangle, GitCompareArrows } from 'lucide-react';
import type { DiffRow } from '@/lib/api/changeset';
import { DiffCard } from './DiffCard';

export interface ChangeListProps {
  rows: DiffRow[];
  failedIndex: number | null;
  error: string | null;
}

export function ChangeList({ rows, failedIndex, error }: ChangeListProps) {
  return (
    <section className="space-y-2" aria-label="Change-set preview">
      <p className="flex items-center gap-1.5 text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
        <GitCompareArrows size={12} strokeWidth={1.5} aria-hidden="true" />
        {rows.length} {rows.length === 1 ? 'change' : 'changes'}
      </p>

      {error ? (
        <p
          role="alert"
          className="inline-flex items-start gap-1.5 rounded-md border border-signal-halt/30 bg-signal-halt-soft/40 px-2.5 py-1.5 text-caption-sm text-signal-halt"
        >
          <AlertTriangle size={13} strokeWidth={1.75} aria-hidden="true" className="mt-0.5 shrink-0" />
          <span>
            {failedIndex != null ? `Change #${failedIndex + 1} can't be applied: ` : ''}
            {error}
          </span>
        </p>
      ) : null}

      {rows.length > 0 ? (
        <div className="space-y-2">
          {rows.map((row) => (
            <DiffCard key={row.index} row={row} failed={failedIndex === row.index} />
          ))}
        </div>
      ) : (
        <p className="text-caption-sm text-text-muted">This change-set is empty.</p>
      )}
    </section>
  );
}
