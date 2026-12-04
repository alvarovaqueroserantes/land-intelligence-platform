'use client';

/**
 * Backbone → model-router matrix.
 *
 * The tiered route as a "who runs what, and at what price" table: every role,
 * its tier, and the ordered model candidates (provider · model · $/Mtok · rpm ·
 * key-presence). Prices/ids come straight from `config/model_router.yaml` — the
 * FE only renders. One-shot config (refresh button, no poll).
 */
import { Route } from 'lucide-react';
import { Card } from '@/components/ui-v2/Card';
import { Chip } from '@/components/ui-v2/Chip';
import { StatusPill } from '@/components/ui-v2/StatusPill';
import { IconButton } from '@/components/ui-v2/IconButton';
import { RefreshCcw } from 'lucide-react';
import { SimpleTooltip } from '@/components/ui-v2/Tooltip';
import { DataTable, type DataTableColumn } from '@/components/ui-v2/DataTable';
import { prettyModelId } from '@/lib/api/assistant';
import type { RoutingMatrix, RoutingRow } from '@/lib/api/providers';

function fmtUsd(v: number): string {
  if (!Number.isFinite(v) || v <= 0) return '—';
  return `$${v.toFixed(v < 1 ? 2 : 0)}`;
}

const COLUMNS: DataTableColumn<RoutingRow>[] = [
  {
    id: 'role',
    header: 'Role',
    width: '18%',
    sortBy: (a, b) => a.role.localeCompare(b.role),
    cell: (r) => <span className="font-medium text-text-primary">{r.role}</span>,
  },
  {
    id: 'tier',
    header: 'Tier',
    width: '14%',
    sortBy: (a, b) => a.tier.localeCompare(b.tier),
    cell: (r) => (
      <Chip variant="neutral" size="sm">
        {r.tier}
      </Chip>
    ),
  },
  {
    id: 'candidates',
    header: 'Candidates (cheap → premium)',
    cell: (r) => {
      if (r.error) {
        return <span className="text-caption-sm text-signal-halt">{r.error}</span>;
      }
      return (
        <div className="flex flex-wrap items-center gap-1.5">
          {r.candidates.map((c) => (
            <SimpleTooltip
              key={`${c.provider}:${c.id}`}
              content={
                <span>
                  {c.provider} · in {fmtUsd(c.inPerMtok)}/Mtok · out {fmtUsd(c.outPerMtok)}/Mtok
                  {c.rpm > 0 ? ` · ${c.rpm} rpm` : ''}
                  {c.keyPresent ? '' : ' · key missing'}
                </span>
              }
            >
              <span className="inline-flex items-center gap-1">
                <Chip variant={c.order === 0 ? 'brand' : 'neutral'} size="sm">
                  <span
                    aria-hidden="true"
                    className={`mr-1 inline-block h-1.5 w-1.5 rounded-full ${
                      c.keyPresent ? 'bg-brand-green-500' : 'bg-signal-halt'
                    }`}
                  />
                  {prettyModelId(c.id)}
                  <span className="ml-1 text-caption-xs text-text-muted">{fmtUsd(c.inPerMtok)}</span>
                </Chip>
              </span>
            </SimpleTooltip>
          ))}
        </div>
      );
    },
  },
];

export interface RoutingMatrixPanelProps {
  data: RoutingMatrix | null;
  loading?: boolean;
  error?: string | null;
  onRefresh?: () => void;
}

export function RoutingMatrixPanel({ data, loading, error, onRefresh }: RoutingMatrixPanelProps) {
  return (
    <Card variant="flat" padding="none" className="overflow-hidden">
      <header className="flex items-center justify-between gap-3 border-b border-border-subtle px-4 py-3">
        <div className="flex items-center gap-2">
          <Route size={16} strokeWidth={1.5} className="text-brand-green-700" />
          <p className="text-body-sm font-medium text-text-primary">Model routing</p>
          {data ? (
            <StatusPill variant={data.cascadeEnabled ? 'provider-warming' : 'provider-ready'} size="sm">
              {data.cascadeEnabled ? 'CASCADE ON' : 'SINGLE-SHOT'}
            </StatusPill>
          ) : null}
        </div>
        <div className="flex items-center gap-2">
          {data ? (
            <span className="text-caption-xs text-text-muted">default: {data.defaultTier}</span>
          ) : null}
          {onRefresh ? (
            <IconButton size="sm" variant="ghost" aria-label="Refresh routing" onClick={onRefresh}>
              <RefreshCcw size={14} strokeWidth={1.5} className={loading ? 'motion-safe:animate-spin' : ''} />
            </IconButton>
          ) : null}
        </div>
      </header>

      <div className="p-4">
        <DataTable<RoutingRow>
          rows={data?.roles ?? []}
          columns={COLUMNS}
          rowKey={(r) => r.role}
          defaultSortId="tier"
          defaultSortDir="asc"
          loading={loading && !data}
          error={error && !data ? error : undefined}
          ariaLabel="Model-router matrix"
          emptyState={
            <p className="px-6 py-12 text-center text-body-sm text-text-muted">No routing config found.</p>
          }
        />
      </div>
    </Card>
  );
}
