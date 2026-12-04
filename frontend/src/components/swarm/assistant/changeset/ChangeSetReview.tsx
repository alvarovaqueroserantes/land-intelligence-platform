'use client';

/**
 * The ONE reusable change-set review surface: dry-run diff → confirm → apply →
 * snapshot-undo toast. Mounted anywhere a write needs the safe path — the
 * assistant Actions stage, Graph entity curation, candidate edits.
 *
 * Given `ops` + a `ctx`, it previews on mount (server-side dry-run, always
 * rolled back) and renders the existing ChangeList + ConfirmBar. Apply fires the
 * Undo toast (via `useChangeSet`) and calls `onDone`.
 */
import { useEffect, useMemo } from 'react';
import { Loader2 } from 'lucide-react';
import { useChangeSet } from '@/hooks/useChangeSet';
import type { ChangeOpInput, ChangeSetContext } from '@/lib/api/changeset';
import { ChangeList } from './ChangeList';
import { ConfirmBar } from './ConfirmBar';

export interface ChangeSetReviewProps {
  ops: ChangeOpInput[];
  ctx?: ChangeSetContext;
  /** Called after a successful apply (e.g. close the sheet + refresh). */
  onDone?: () => void;
  /** Cancel affordance (Back / close). */
  onCancel?: () => void;
}

export function ChangeSetReview({ ops, ctx = {}, onDone, onCancel }: ChangeSetReviewProps) {
  const cs = useChangeSet(ctx);
  const { preview } = cs;

  // Re-preview whenever the staged ops change (stable stringified key).
  const opsKey = useMemo(() => JSON.stringify(ops), [ops]);
  useEffect(() => {
    void preview(ops);
    // opsKey captures ops; preview is stable.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [opsKey, preview]);

  const hasDelete = ops.some((op) => op.verb === 'delete');

  return (
    <div className="space-y-3">
      {cs.dryRun ? (
        <ChangeList rows={cs.dryRun.rows} failedIndex={cs.dryRun.failedIndex} error={cs.dryRun.error} />
      ) : cs.previewing ? (
        <p className="inline-flex items-center gap-1.5 text-caption-sm text-text-muted" aria-live="polite">
          <Loader2 size={13} strokeWidth={1.75} aria-hidden="true" className="motion-safe:animate-spin" />
          Previewing changes…
        </p>
      ) : null}

      {cs.error ? (
        <p
          role="alert"
          className="rounded-md border border-signal-halt/30 bg-signal-halt-soft/40 px-2.5 py-1.5 text-caption-sm text-signal-halt"
        >
          {cs.error}
        </p>
      ) : null}

      <ConfirmBar
        applicable={!!cs.dryRun?.ok && cs.dryRun.enabled}
        hasDelete={hasDelete}
        applying={cs.applying}
        onApply={() => void cs.apply(onDone)}
        onCancel={onCancel ?? (() => undefined)}
      />
    </div>
  );
}
