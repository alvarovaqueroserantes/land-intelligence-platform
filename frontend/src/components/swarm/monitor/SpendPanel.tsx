'use client';

/**
 * Mission Control (M5) — Spend panel.
 *
 * A cost-unit gauge (spent / ceiling → remaining), a USD ledger (spent vs
 * ceiling + per-provider $), and a loud KILL-SWITCH badge when the budget
 * governor has tripped. Defensive against null/empty: renders a skeleton on
 * first load and an UNAVAILABLE state when the telemetry never arrives.
 */
import { CircleDollarSign, OctagonAlert } from 'lucide-react';
import { Card, CardKicker } from '@/components/ui-v2/Card';
import { StatusPill } from '@/components/ui-v2/StatusPill';
import { Skeleton } from '@/components/ui-v2/Skeleton';
import type { SwarmSpend } from '@/lib/api/swarm';
import { cn } from '@/lib/utils';

function fmtUnits(v?: number | null): string {
  if (v == null || !Number.isFinite(v)) return '—';
  return v.toLocaleString('en-US', { maximumFractionDigits: 2 });
}

function fmtUsd(v?: number | null): string {
  if (v == null || !Number.isFinite(v)) return '—';
  return `$${v.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

/** Clamp a fraction to [0, 1] so a ledger over-spend never overflows the bar. */
function pct(spent: number, ceiling: number): number {
  if (!Number.isFinite(ceiling) || ceiling <= 0) return 0;
  return Math.max(0, Math.min(1, spent / ceiling));
}

export interface SpendPanelProps {
  spend: SwarmSpend | null | undefined;
  loading?: boolean;
  /** Reached the backend but telemetry is unavailable. */
  unavailable?: boolean;
  className?: string;
}

export function SpendPanel({ spend, loading, unavailable, className }: SpendPanelProps) {
  return (
    <Card variant="flat" padding="none" className={cn('overflow-hidden', className)}>
      <header className="flex items-center justify-between gap-3 border-b border-border-subtle px-4 py-3">
        <div className="flex items-center gap-2">
          <CircleDollarSign size={16} strokeWidth={1.5} className="text-brand-green-700" />
          <p className="text-body-sm font-medium text-text-primary">Spend</p>
        </div>
        {spend?.killSwitchTripped ? (
          <span
            role="status"
            className="inline-flex items-center gap-1.5 rounded-full bg-signal-halt px-2.5 py-1 text-caption-xs font-semibold uppercase tracking-[0.1em] text-text-inverse"
          >
            <OctagonAlert size={12} strokeWidth={2} aria-hidden="true" />
            Kill-switch
          </span>
        ) : (
          <StatusPill variant={unavailable ? 'provider-down' : 'provider-ready'} size="sm">
            {unavailable ? 'UNAVAILABLE' : 'OK'}
          </StatusPill>
        )}
      </header>

      {loading && !spend ? (
        <div className="space-y-4 p-4" aria-busy="true">
          <Skeleton className="h-3 w-24" />
          <Skeleton className="h-2.5 w-full rounded-full" />
          <Skeleton className="h-3 w-24" />
          <Skeleton className="h-2.5 w-full rounded-full" />
        </div>
      ) : !spend || unavailable ? (
        <div className="px-4 py-8 text-center">
          <p className="text-body-sm text-text-muted">No spend telemetry available.</p>
        </div>
      ) : (
        <div className="space-y-5 p-4">
          {/* Cost-unit gauge */}
          <div>
            <div className="flex items-baseline justify-between">
              <CardKicker>Cost units</CardKicker>
              <p className="text-caption-sm tabular-nums-strict text-text-muted">
                {fmtUnits(spend.units.spent)} / {fmtUnits(spend.units.ceiling)}
              </p>
            </div>
            <div
              className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-stone-200"
              role="meter"
              aria-label="Cost units spent"
              aria-valuenow={spend.units.spent}
              aria-valuemin={0}
              aria-valuemax={spend.units.ceiling || undefined}
            >
              <span
                className="block h-full rounded-full bg-brand-gradient transition-[width] duration-layout ease-out-expo"
                style={{ width: `${pct(spend.units.spent, spend.units.ceiling) * 100}%` }}
              />
            </div>
            <p className="mt-1.5 text-caption-sm tabular-nums-strict text-text-secondary">
              {fmtUnits(spend.units.remaining)} remaining
            </p>
          </div>

          {/* USD ledger */}
          <div>
            <div className="flex items-baseline justify-between">
              <CardKicker>USD spent</CardKicker>
              <p className="text-caption-sm tabular-nums-strict text-text-muted">
                {fmtUsd(spend.usd.spent)} / {fmtUsd(spend.usd.ceiling)}
              </p>
            </div>
            <div
              className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-stone-200"
              role="meter"
              aria-label="USD spent"
              aria-valuenow={spend.usd.spent}
              aria-valuemin={0}
              aria-valuemax={spend.usd.ceiling || undefined}
            >
              <span
                className={cn(
                  'block h-full rounded-full transition-[width] duration-layout ease-out-expo',
                  spend.killSwitchTripped ? 'bg-signal-halt' : 'bg-brand-gradient',
                )}
                style={{ width: `${pct(spend.usd.spent, spend.usd.ceiling) * 100}%` }}
              />
            </div>
          </div>

          {/* Per-provider $ */}
          <div>
            <CardKicker>By provider</CardKicker>
            {Object.keys(spend.usd.byProvider).length > 0 ? (
              <dl className="mt-2 space-y-1.5">
                {Object.entries(spend.usd.byProvider)
                  .sort((a, b) => b[1] - a[1])
                  .map(([provider, usd]) => (
                    <div key={provider} className="flex items-center justify-between">
                      <dt className="truncate text-body-sm text-text-secondary">{provider}</dt>
                      <dd className="ml-3 shrink-0 text-body-sm tabular-nums-strict text-text-primary">
                        {fmtUsd(usd)}
                      </dd>
                    </div>
                  ))}
              </dl>
            ) : (
              <p className="mt-1.5 text-body-sm text-text-muted">No provider spend yet.</p>
            )}
          </div>

          {/* LLM totals */}
          <div className="flex items-center justify-between border-t border-border-subtle pt-3 text-caption-sm text-text-muted">
            <span>
              LLM <span className="tabular-nums-strict text-text-secondary">{fmtUsd(spend.llmCostUsd)}</span>
            </span>
            <span>
              <span className="tabular-nums-strict text-text-secondary">
                {fmtUnits(spend.llmCalls)}
              </span>{' '}
              calls
            </span>
          </div>
        </div>
      )}
    </Card>
  );
}
