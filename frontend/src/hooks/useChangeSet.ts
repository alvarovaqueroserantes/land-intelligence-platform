'use client';

import { useCallback, useRef, useState } from 'react';
import {
  applyChangeSet,
  dryRunChangeSet,
  undoChangeSet,
  type ChangeOpInput,
  type ChangeSetContext,
  type DryRunResult,
} from '@/lib/api/changeset';
import { toast } from '@/components/ui-v2/Toast';

export interface UseChangeSetReturn {
  ops: ChangeOpInput[];
  dryRun: DryRunResult | null;
  previewing: boolean;
  applying: boolean;
  error: string | null;
  /** Stage ops + run a dry-run preview (always rolled back server-side). */
  preview: (ops: ChangeOpInput[]) => Promise<void>;
  /** Apply the staged ops atomically; fires an Undo toast on success. */
  apply: (onDone?: () => void) => Promise<void>;
  reset: () => void;
}

/**
 * The single reusable change-set flow: dry-run → diff → apply → snapshot-undo.
 * Lifted verbatim from `ActionsPanel` so every write surface (Graph curation,
 * candidate edits, assistant actions) shares one audited, undoable path.
 */
export function useChangeSet(ctx: ChangeSetContext = {}): UseChangeSetReturn {
  // Keep ctx fresh without destabilising the callbacks.
  const ctxRef = useRef<ChangeSetContext>(ctx);
  ctxRef.current = ctx;

  const [ops, setOps] = useState<ChangeOpInput[]>([]);
  const [dryRun, setDryRun] = useState<DryRunResult | null>(null);
  const [previewing, setPreviewing] = useState(false);
  const [applying, setApplying] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const reset = useCallback(() => {
    setOps([]);
    setDryRun(null);
    setError(null);
    setPreviewing(false);
    setApplying(false);
  }, []);

  const preview = useCallback(async (next: ChangeOpInput[]) => {
    setOps(next);
    setDryRun(null);
    setError(null);
    if (next.length === 0) return;
    setPreviewing(true);
    try {
      const result = await dryRunChangeSet(next, ctxRef.current);
      setDryRun(result);
      if (!result.enabled) setError('The change-set engine is disabled on the backend.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not preview the change-set.');
    } finally {
      setPreviewing(false);
    }
  }, []);

  const apply = useCallback(
    async (onDone?: () => void) => {
      if (ops.length === 0) return;
      setApplying(true);
      setError(null);
      try {
        const result = await applyChangeSet(ops, ctxRef.current);
        if (!result.ok) {
          setError(result.error ?? 'The change-set could not be applied.');
          return;
        }
        const snapshotId = result.snapshotId;
        const registryPath = ctxRef.current.registryPath ?? null;
        toast.show({
          variant: 'success',
          title: 'Changes applied',
          description: `${result.appliedCount} change${result.appliedCount === 1 ? '' : 's'} committed.`,
          ...(snapshotId
            ? {
                action: {
                  label: 'Undo',
                  onClick: () => {
                    void undoChangeSet(snapshotId, { registryPath }).then((u) => {
                      if (u.ok) toast.success('Change-set undone');
                      else toast.error('Could not undo', u.error ?? undefined);
                    });
                  },
                },
              }
            : {}),
        });
        reset();
        onDone?.();
      } catch (err) {
        setError(err instanceof Error ? err.message : 'The change-set could not be applied.');
      } finally {
        setApplying(false);
      }
    },
    [ops, reset],
  );

  return { ops, dryRun, previewing, applying, error, preview, apply, reset };
}
