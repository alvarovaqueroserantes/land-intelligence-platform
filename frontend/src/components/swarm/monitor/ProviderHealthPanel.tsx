'use client';

/**
 * Backbone → provider health.
 *
 * A grid of provider-readiness pills driven by the rolling-window failure rate
 * (`/api/providers-health-live`) + a compact per-role latency strip from the
 * already-fetched swarm telemetry (`byRole` p50/p95). Reuses the previously-dead
 * `StatusPill` `provider-ready|warming|down` variants.
 */
import { Activity } from 'lucide-react';
import { Card, CardKicker } from '@/components/ui-v2/Card';
import { StatusPill } from '@/components/ui-v2/StatusPill';
import { Skeleton } from '@/components/ui-v2/Skeleton';
import { EmptyState } from '@/components/ui-v2/EmptyState';
import { SimpleTooltip } from '@/components/ui-v2/Tooltip';
import {
  healthLevel,
  type ProviderHealthLive,
  type ProviderHealthLevel,
} from '@/lib/api/providers';
import type { SwarmTelemetryBucket } from '@/lib/api/swarm';

const LEVEL_VARIANT: Record<ProviderHealthLevel, 'provider-ready' | 'provider-warming' | 'provider-down'> = {
  ready: 'provider-ready',
  warming: 'provider-warming',
  down: 'provider-down',
};

const LEVEL_LABEL: Record<ProviderHealthLevel, string> = {
  ready: 'READY',
  warming: 'WARMING',
  down: 'DOWN',
};

function fmtMs(v?: number | null): string {
  if (v == null || !Number.isFinite(v) || v <= 0) return '—';
  if (v >= 1000) return `${(v / 1000).toFixed(1)}s`;
  return `${Math.round(v)}ms`;
}

function fmtPct(v: number): string {
  return `${(v * 100).toFixed(v < 0.1 ? 1 : 0)}%`;
}

export interface ProviderHealthPanelProps {
  data: ProviderHealthLive | null;
  loading?: boolean;
  error?: string | null;
  /** Per-role latency buckets from swarm telemetry (`byRole`). */
  latencyByRole?: Record<string, SwarmTelemetryBucket>;
}

export function ProviderHealthPanel({
  data,
  loading,
  error,
  latencyByRole,
}: ProviderHealthPanelProps) {
  const providers = data?.providers ?? [];
  const roles = Object.entries(latencyByRole ?? {})
    .filter(([, b]) => (b?.calls ?? 0) > 0)
    .sort((a, b) => (b[1].latency_ms_p95 ?? 0) - (a[1].latency_ms_p95 ?? 0));

  return (
    <Card variant="flat" padding="none" className="overflow-hidden">
      <header className="flex items-center justify-between gap-3 border-b border-border-subtle px-4 py-3">
        <div className="flex items-center gap-2">
          <Activity size={16} strokeWidth={1.5} className="text-brand-green-700" />
          <p className="text-body-sm font-medium text-text-primary">Provider health</p>
        </div>
        {data ? (
          <span className="text-caption-xs text-text-muted">
            rolling window · {data.windowSize} calls
          </span>
        ) : null}
      </header>

      {loading && !data ? (
        <div className="grid grid-cols-2 gap-3 p-4 sm:grid-cols-3">
          {Array.from({ length: 6 }, (_, i) => (
            <Skeleton key={i} className="h-16 w-full rounded-md" />
          ))}
        </div>
      ) : error && !data ? (
        <div role="alert" className="px-4 py-6 text-center text-body-sm text-signal-halt">
          {error}
        </div>
      ) : providers.length === 0 ? (
        <EmptyState title="No provider health yet" description="Providers report health as the swarm makes calls." />
      ) : (
        <div className="grid grid-cols-2 gap-3 p-4 sm:grid-cols-3">
          {providers.map((p) => {
            const level = healthLevel(p);
            return (
              <div
                key={p.provider}
                className="rounded-md border border-border-subtle bg-surface-canvas px-3 py-2.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate text-body-sm font-medium text-text-primary" title={p.provider}>
                    {p.provider}
                  </span>
                  <StatusPill variant={LEVEL_VARIANT[level]} size="sm" dot>
                    {LEVEL_LABEL[level]}
                  </StatusPill>
                </div>
                <p className="mt-1.5 text-caption-xs tabular-nums-strict text-text-muted">
                  {p.total > 0 ? (
                    <>
                      {p.total} calls · {fmtPct(p.failureRate)} fail
                    </>
                  ) : (
                    'no calls yet'
                  )}
                </p>
              </div>
            );
          })}
        </div>
      )}

      {roles.length > 0 ? (
        <div className="border-t border-border-subtle px-4 py-3">
          <CardKicker>Latency by role (p50 · p95)</CardKicker>
          <dl className="mt-2 grid grid-cols-1 gap-1.5 sm:grid-cols-2">
            {roles.map(([role, b]) => (
              <div key={role} className="flex items-center justify-between gap-3">
                <dt className="truncate text-body-sm text-text-secondary" title={role}>
                  {role}
                </dt>
                <dd className="ml-3 shrink-0 text-caption-sm tabular-nums-strict text-text-primary">
                  <SimpleTooltip content={`avg ${fmtMs(b.latency_ms_avg)} · p99 ${fmtMs(b.latency_ms_p99)}`}>
                    <span>
                      {fmtMs(b.latency_ms_p50)} · {fmtMs(b.latency_ms_p95)}
                    </span>
                  </SimpleTooltip>
                </dd>
              </div>
            ))}
          </dl>
        </div>
      ) : null}
    </Card>
  );
}
