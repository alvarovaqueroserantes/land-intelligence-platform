'use client';

/**
 * DiffCard — one change-op's before/after preview (Phase 3 change-set engine).
 *
 * Renders the per-op field diff (only fields that changed) plus the
 * **server-computed** valuation delta chip (GDV before→after + investment-score
 * before→after). The valuation numbers arrive from the backend's deterministic
 * land-valuation specialist — this component only renders them ("no AI calculates
 * money"; there is no client-side valuation math here).
 */
import { ArrowRight, FilePlus2, FileX2, PencilLine } from 'lucide-react';
import { Card } from '@/components/ui-v2/Card';
import type { ChangeVerb, DiffRow, ValuationDelta } from '@/lib/api/changeset';
import { cn } from '@/lib/utils';

const VERB_META: Record<ChangeVerb, { label: string; className: string; icon: React.ReactNode }> = {
  create: {
    label: 'Create',
    className: 'bg-signal-proceed-soft text-brand-green-700 border-brand-green-300',
    icon: <FilePlus2 size={11} strokeWidth={2} aria-hidden="true" />,
  },
  update: {
    label: 'Update',
    className: 'bg-signal-conditional-soft text-stone-900 border-signal-conditional/40',
    icon: <PencilLine size={11} strokeWidth={2} aria-hidden="true" />,
  },
  delete: {
    label: 'Delete',
    className: 'bg-signal-halt-soft text-signal-halt border-signal-halt/30',
    icon: <FileX2 size={11} strokeWidth={2} aria-hidden="true" />,
  },
};

function fmtValue(value: unknown): string {
  if (value == null || value === '') return '—';
  if (Array.isArray(value)) return value.length ? value.join(', ') : '—';
  if (typeof value === 'object') return JSON.stringify(value);
  if (typeof value === 'number') return value.toLocaleString();
  return String(value);
}

function fmtMoney(value: number | null): string {
  if (value == null) return '—';
  return value.toLocaleString(undefined, { maximumFractionDigits: 0 });
}

function fmtScore(value: number | null): string {
  return value == null ? '—' : `${Math.round(value * 100)}%`;
}

function ValuationChip({ valuation }: { valuation: ValuationDelta }) {
  const { gdvBefore, gdvAfter, investmentScoreBefore, investmentScoreAfter } = valuation;
  const gdvUp = gdvBefore != null && gdvAfter != null && gdvAfter >= gdvBefore;
  return (
    <div className="mt-2 flex flex-wrap items-center gap-2 rounded-md border border-border-subtle bg-surface-canvas px-2.5 py-1.5">
      <span className="text-caption-xs font-medium uppercase tracking-wide text-text-muted">
        Valuation (deterministic)
      </span>
      <span className="inline-flex items-center gap-1 text-caption-sm tabular-nums-strict text-text-secondary">
        GDV {fmtMoney(gdvBefore)}
        <ArrowRight size={11} strokeWidth={2} aria-hidden="true" className="text-text-muted" />
        <span className={cn('font-medium', gdvUp ? 'text-brand-green-700' : 'text-signal-halt')}>
          {fmtMoney(gdvAfter)}
        </span>
      </span>
      <span className="inline-flex items-center gap-1 text-caption-sm tabular-nums-strict text-text-secondary">
        Score {fmtScore(investmentScoreBefore)}
        <ArrowRight size={11} strokeWidth={2} aria-hidden="true" className="text-text-muted" />
        <span className="font-medium text-text-primary">{fmtScore(investmentScoreAfter)}</span>
      </span>
    </div>
  );
}

export function DiffCard({ row, failed = false }: { row: DiffRow; failed?: boolean }) {
  const meta = VERB_META[row.verb];
  const fields =
    row.changedFields.length > 0
      ? row.changedFields
      : Object.keys({ ...(row.before ?? {}), ...(row.after ?? {}) });

  return (
    <Card
      variant="flat"
      padding="md"
      className={cn('bg-surface-sheet', failed && 'border-signal-halt/50')}
      role="group"
      aria-label={`Change ${row.index + 1}: ${meta.label}`}
    >
      <div className="mb-2 flex items-start justify-between gap-2">
        <span className="inline-flex items-center gap-1.5 text-body-sm font-medium text-text-primary">
          <span
            className={cn(
              'inline-flex items-center gap-1 rounded-sm border px-1.5 py-0.5 text-[10px] font-medium uppercase leading-none tracking-wide',
              meta.className,
            )}
          >
            {meta.icon}
            {meta.label}
          </span>
          <span className="font-mono text-caption-sm text-text-muted">{row.entity}</span>
        </span>
        {row.targetId ? (
          <span className="truncate font-mono text-caption-xs text-text-muted" title={row.targetId}>
            {row.targetId}
          </span>
        ) : null}
      </div>

      {row.summary ? <p className="mb-2 text-caption-sm text-text-secondary">{row.summary}</p> : null}

      {fields.length > 0 ? (
        <dl className="grid grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] items-center gap-x-2 gap-y-1">
          {fields.map((key) => (
            <div key={key} className="contents">
              <dt className="col-span-3 mt-1 text-caption-xs font-medium text-text-muted">{key}</dt>
              <dd className="truncate rounded-sm bg-surface-canvas px-2 py-0.5 text-caption-sm tabular-nums-strict text-text-secondary" title={fmtValue(row.before?.[key])}>
                {fmtValue(row.before?.[key])}
              </dd>
              <ArrowRight size={11} strokeWidth={2} aria-hidden="true" className="text-text-muted" />
              <dd className="truncate rounded-sm bg-signal-proceed-soft/40 px-2 py-0.5 text-caption-sm tabular-nums-strict text-text-primary" title={fmtValue(row.after?.[key])}>
                {fmtValue(row.after?.[key])}
              </dd>
            </div>
          ))}
        </dl>
      ) : (
        <p className="text-caption-sm text-text-muted">No field-level changes.</p>
      )}

      {row.valuation ? <ValuationChip valuation={row.valuation} /> : null}
    </Card>
  );
}
