'use client';

/**
 * Graph → curate a KG entity through the change-set engine.
 *
 * Builds a `kg_entity` update (or delete/reject) ChangeOp from an operator edit
 * and renders it in the reusable ChangeSetReview: dry-run diff (with the
 * server-side valuation delta) → confirm → atomic apply → snapshot-undo. The FE
 * never computes value; it only renders the server's before/after.
 */
import { useMemo, useState } from 'react';
import { Sheet, SheetContent, SheetHeader, SheetTitle, SheetBody } from '@/components/ui-v2/Sheet';
import { Chip } from '@/components/ui-v2/Chip';
import { ChangeSetReview } from '@/components/swarm/assistant/changeset/ChangeSetReview';
import type { ChangeOpInput } from '@/lib/api/changeset';
import { cn } from '@/lib/utils';

export interface CurateEntityTarget {
  entityId: string;
  name: string;
  assetClass?: string | null;
  country?: string | null;
  investmentScore?: number | null;
}

export interface CurateEntitySheetProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  entity: CurateEntityTarget | null;
  onApplied?: () => void;
}

type Mode = 'edit' | 'reject';

export function CurateEntitySheet({ open, onOpenChange, entity, onApplied }: CurateEntitySheetProps) {
  const [mode, setMode] = useState<Mode>('edit');
  const [name, setName] = useState('');
  const [assetClass, setAssetClass] = useState('');
  const [score, setScore] = useState('');

  // Seed the form when a new entity is opened.
  const seededFor = useMemo(() => entity?.entityId ?? null, [entity?.entityId]);
  const [seededKey, setSeededKey] = useState<string | null>(null);
  if (open && seededFor && seededFor !== seededKey) {
    setSeededKey(seededFor);
    setMode('edit');
    setName(entity?.name ?? '');
    setAssetClass(entity?.assetClass ?? '');
    setScore(entity?.investmentScore != null ? String(entity.investmentScore) : '');
  }

  const ops = useMemo<ChangeOpInput[]>(() => {
    if (!entity) return [];
    if (mode === 'reject') {
      return [
        {
          verb: 'delete',
          entity: 'kg_entity',
          targetId: entity.entityId,
          summary: `Reject KG entity '${entity.name}'`,
        },
      ];
    }
    const args: Record<string, unknown> = {};
    if (name.trim() && name.trim() !== entity.name) args.canonical_name = name.trim();
    if (assetClass.trim() && assetClass.trim() !== (entity.assetClass ?? '')) {
      args.asset_class = assetClass.trim();
    }
    const scoreNum = Number(score);
    if (score.trim() && Number.isFinite(scoreNum) && scoreNum !== entity.investmentScore) {
      args.land_relevance_score = scoreNum;
    }
    if (Object.keys(args).length === 0) return [];
    return [
      {
        verb: 'update',
        entity: 'kg_entity',
        targetId: entity.entityId,
        args,
        summary: `Correct KG entity '${entity.name}'`,
      },
    ];
  }, [entity, mode, name, assetClass, score]);

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent position="right" size="md" aria-label="Curate entity">
      <SheetHeader>
        <SheetTitle className="flex items-center gap-2 text-body-sm font-medium text-text-primary">
          Curate entity
          {entity ? <code className="text-mono-xs text-text-muted">{entity.entityId}</code> : null}
        </SheetTitle>
      </SheetHeader>
      <SheetBody>
        {!entity ? (
          <p className="text-body-sm text-text-muted">No entity selected.</p>
        ) : (
          <div className="space-y-4">
            {/* mode toggle */}
            <div role="tablist" aria-label="Curate mode" className="inline-flex items-center gap-1 rounded-md bg-stone-100 p-1">
              {(['edit', 'reject'] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  role="tab"
                  aria-selected={mode === m}
                  onClick={() => setMode(m)}
                  className={cn(
                    'h-7 rounded-sm px-3 text-body-sm font-medium capitalize transition-colors duration-micro',
                    'focus-visible:outline-none focus-visible:shadow-focus-green',
                    mode === m ? 'bg-surface-sheet text-text-primary shadow-float' : 'text-text-secondary hover:text-text-primary',
                  )}
                >
                  {m}
                </button>
              ))}
            </div>

            {mode === 'edit' ? (
              <div className="space-y-3">
                <Field label="Name">
                  <input
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    className="h-8 w-full rounded-md border border-border-strong bg-surface-canvas px-2 text-caption-sm text-text-primary focus-visible:outline-none focus-visible:shadow-focus-green"
                  />
                </Field>
                <Field label="Asset class">
                  <input
                    value={assetClass}
                    onChange={(e) => setAssetClass(e.target.value)}
                    className="h-8 w-full rounded-md border border-border-strong bg-surface-canvas px-2 text-caption-sm text-text-primary focus-visible:outline-none focus-visible:shadow-focus-green"
                  />
                </Field>
                <Field label="Investment score (0–1)">
                  <input
                    type="number"
                    min={0}
                    max={1}
                    step={0.05}
                    value={score}
                    onChange={(e) => setScore(e.target.value)}
                    className="h-8 w-full rounded-md border border-border-strong bg-surface-canvas px-2 text-caption-sm tabular-nums-strict text-text-primary focus-visible:outline-none focus-visible:shadow-focus-green"
                  />
                </Field>
              </div>
            ) : (
              <div className="flex items-center gap-2">
                <Chip variant="halt" size="sm">
                  delete
                </Chip>
                <p className="text-caption-sm text-text-secondary">
                  Reject removes <strong className="text-text-primary">{entity.name}</strong> from the
                  cross-run KG. Reversible via the Undo snapshot.
                </p>
              </div>
            )}

            {ops.length === 0 ? (
              <p className="text-caption-sm text-text-muted">
                Edit a field to preview the change.
              </p>
            ) : (
              <ChangeSetReview
                ops={ops}
                onDone={() => {
                  onApplied?.();
                  onOpenChange(false);
                }}
                onCancel={() => onOpenChange(false)}
              />
            )}
          </div>
        )}
      </SheetBody>
      </SheetContent>
    </Sheet>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <span className="mb-1 block text-caption-xs font-medium text-text-muted">{label}</span>
      {children}
    </label>
  );
}
