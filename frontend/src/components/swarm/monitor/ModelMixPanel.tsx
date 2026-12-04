'use client';

/**
 * Mission Control (M5) — Model-mix panel.
 *
 * One row per provider showing cost share + call share as paired horizontal
 * bars (cost vs calls), so the DeepSeek↔Claude tier split reads at a glance.
 * Bars are plain CSS widths — no chart dependency — matching the cockpit's
 * lightweight inline-SVG/CSS visual language.
 */
import { Layers } from 'lucide-react';
import { Card } from '@/components/ui-v2/Card';
import { StatusPill } from '@/components/ui-v2/StatusPill';
import { Skeleton } from '@/components/ui-v2/Skeleton';
import type { SwarmModelMixEntry } from '@/lib/api/swarm';
import { cn } from '@/lib/utils';

function fmtUsd(v?: number | null): string {
  if (v == null || !Number.isFinite(v)) return '—';
  return `$${v.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

function fmtPct(share?: number | null): string {
  if (share == null || !Number.isFinite(share)) return '—';
  return `${Math.round(Math.max(0, Math.min(1, share)) * 100)}%`;
}

function barWidth(share?: number | null): string {
  const v = Number.isFinite(share ?? NaN) ? Math.max(0, Math.min(1, share as number)) : 0;
  return `${v * 100}%`;
}

export interface ModelMixPanelProps {
  modelMix: SwarmModelMixEntry[] | null | undefined;
  loading?: boolean;
  /** Reached the backend but telemetry is unavailable. */
  unavailable?: boolean;
  className?: string;
}

export function ModelMixPanel({ modelMix, loading, unavailable, className }: ModelMixPanelProps) {
  const rows = modelMix ?? [];

  return (
    <Card variant="flat" padding="none" className={cn('overflow-hidden', className)}>
      <header className="flex items-center justify-between gap-3 border-b border-border-subtle px-4 py-3">
        <div className="flex items-center gap-2">
          <Layers size={16} strokeWidth={1.5} className="text-brand-green-700" />
          <p className="text-body-sm font-medium text-text-primary">Model mix</p>
        </div>
        {unavailable ? (
          <StatusPill variant="provider-down" size="sm">
            UNAVAILABLE
          </StatusPill>
        ) : null}
      </header>

      {loading && rows.length === 0 ? (
        <div className="space-y-4 p-4" aria-busy="true">
          {[0, 1].map((i) => (
            <div key={i} className="space-y-2">
              <Skeleton className="h-3 w-28" />
              <Skeleton className="h-2 w-full rounded-full" />
              <Skeleton className="h-2 w-4/5 rounded-full" />
            </div>
          ))}
        </div>
      ) : rows.length === 0 ? (
        <div className="px-4 py-8 text-center">
          <p className="text-body-sm text-text-muted">
            {unavailable ? 'No model-mix telemetry available.' : 'No LLM calls recorded yet.'}
          </p>
        </div>
      ) : (
        <div className="space-y-4 p-4">
          {rows.map((entry) => (
            <div key={entry.provider}>
              <div className="flex items-baseline justify-between gap-2">
                <span className="truncate text-body-sm font-medium text-text-primary">
                  {entry.provider}
                </span>
                <span className="shrink-0 text-caption-sm tabular-nums-strict text-text-muted">
                  {fmtUsd(entry.costUsd)} · {entry.calls.toLocaleString('en-US')} calls
                </span>
              </div>

              {/* Cost share */}
              <div className="mt-2 flex items-center gap-2">
                <span className="w-8 shrink-0 text-caption-xs uppercase tracking-[0.1em] text-text-muted">
                  $
                </span>
                <div className="h-2 flex-1 overflow-hidden rounded-full bg-stone-200">
                  <span
                    className="block h-full rounded-full bg-brand-gradient transition-[width] duration-layout ease-out-expo"
                    style={{ width: barWidth(entry.costShare) }}
                  />
                </div>
                <span className="w-9 shrink-0 text-right text-caption-sm tabular-nums-strict text-text-secondary">
                  {fmtPct(entry.costShare)}
                </span>
              </div>

              {/* Call share */}
              <div className="mt-1.5 flex items-center gap-2">
                <span className="w-8 shrink-0 text-caption-xs uppercase tracking-[0.1em] text-text-muted">
                  #
                </span>
                <div className="h-2 flex-1 overflow-hidden rounded-full bg-stone-200">
                  <span
                    className="block h-full rounded-full bg-brand-green-300 transition-[width] duration-layout ease-out-expo"
                    style={{ width: barWidth(entry.callShare) }}
                  />
                </div>
                <span className="w-9 shrink-0 text-right text-caption-sm tabular-nums-strict text-text-secondary">
                  {fmtPct(entry.callShare)}
                </span>
              </div>
            </div>
          ))}
        </div>
      )}
    </Card>
  );
}
