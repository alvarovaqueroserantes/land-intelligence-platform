'use client';

/**
 * Backbone → cost attribution.
 *
 * Three compact breakdowns (by provider · by role · by region) rendered from the
 * *already-fetched* swarm-telemetry payload — no second cost poll. All $ are
 * server-side deterministic; the FE only formats.
 */
import { CircleDollarSign } from 'lucide-react';
import { Card, CardKicker } from '@/components/ui-v2/Card';
import { Skeleton } from '@/components/ui-v2/Skeleton';
import type { SwarmTelemetry, SwarmTelemetryBucket } from '@/lib/api/swarm';

function fmtUsd(v?: number | null): string {
  if (v == null || !Number.isFinite(v)) return '—';
  return `$${v.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

/** A labelled two-column ledger (name → $), sorted desc, capped for density. */
function Ledger({
  title,
  entries,
  cap = 8,
}: {
  title: string;
  entries: Array<[string, number]>;
  cap?: number;
}) {
  const sorted = entries.filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]);
  const shown = sorted.slice(0, cap);
  const rest = sorted.slice(cap);
  const restTotal = rest.reduce((sum, [, v]) => sum + v, 0);
  return (
    <div>
      <CardKicker>{title}</CardKicker>
      {shown.length === 0 ? (
        <p className="mt-1.5 text-body-sm text-text-muted">No spend yet.</p>
      ) : (
        <dl className="mt-2 space-y-1.5">
          {shown.map(([name, usd]) => (
            <div key={name} className="flex items-center justify-between gap-3">
              <dt className="truncate text-body-sm text-text-secondary" title={name}>
                {name}
              </dt>
              <dd className="ml-3 shrink-0 text-body-sm tabular-nums-strict text-text-primary">
                {fmtUsd(usd)}
              </dd>
            </div>
          ))}
          {rest.length > 0 ? (
            <div className="flex items-center justify-between gap-3 border-t border-border-subtle pt-1.5 text-text-muted">
              <dt className="text-caption-sm">+{rest.length} more</dt>
              <dd className="text-caption-sm tabular-nums-strict">{fmtUsd(restTotal)}</dd>
            </div>
          ) : null}
        </dl>
      )}
    </div>
  );
}

function bucketCost(buckets: Record<string, SwarmTelemetryBucket>): Array<[string, number]> {
  return Object.entries(buckets).map(([k, b]) => [k, b?.cost_usd ?? 0]);
}

export interface CostAttributionPanelProps {
  telemetry: SwarmTelemetry | null;
  loading?: boolean;
}

export function CostAttributionPanel({ telemetry, loading }: CostAttributionPanelProps) {
  const byProvider = Object.entries(telemetry?.spend?.usd?.byProvider ?? {});
  const byRole = bucketCost(telemetry?.byRole ?? {});
  const byRegion = bucketCost(telemetry?.byRegion ?? {});

  return (
    <Card variant="flat" padding="none" className="overflow-hidden">
      <header className="flex items-center justify-between gap-3 border-b border-border-subtle px-4 py-3">
        <div className="flex items-center gap-2">
          <CircleDollarSign size={16} strokeWidth={1.5} className="text-brand-green-700" />
          <p className="text-body-sm font-medium text-text-primary">Cost attribution</p>
        </div>
        {telemetry?.spend?.usd ? (
          <span className="text-caption-xs tabular-nums-strict text-text-muted">
            total {fmtUsd(telemetry.spend.usd.spent)}
          </span>
        ) : null}
      </header>

      {loading && !telemetry ? (
        <div className="grid grid-cols-1 gap-4 p-4 sm:grid-cols-3">
          {Array.from({ length: 3 }, (_, i) => (
            <Skeleton key={i} className="h-32 w-full rounded-md" />
          ))}
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-5 p-4 sm:grid-cols-3">
          <Ledger title="By provider" entries={byProvider} />
          <Ledger title="By role" entries={byRole} />
          <Ledger title="By region" entries={byRegion} />
        </div>
      )}
    </Card>
  );
}
