'use client';

/**
 * Mission Control (M5) — Agent tree.
 *
 * The live cycle as Swarm Master → regions → desks (asset class + action badge)
 * → sub-agents (role chips with provider/model). Regions are collapsible.
 * Defensive against null/empty: skeleton on first load, UNAVAILABLE state when
 * telemetry never arrives, and an empty state when no cycle has run.
 */
import { useState } from 'react';
import { ChevronDown, Cpu, Network } from 'lucide-react';
import { Card, CardKicker } from '@/components/ui-v2/Card';
import { Chip, type ChipProps } from '@/components/ui-v2/Chip';
import { StatusPill } from '@/components/ui-v2/StatusPill';
import { Skeleton } from '@/components/ui-v2/Skeleton';
import { EmptyState } from '@/components/ui-v2/EmptyState';
import type { SwarmAgentDesk, SwarmAgentRegion, SwarmAgentTree } from '@/lib/api/swarm';
import { cn } from '@/lib/utils';

const ACTION_VARIANT: Record<string, NonNullable<ChipProps['variant']>> = {
  planned: 'info',
  enqueued: 'proceed',
  skipped_budget: 'conditional',
  skipped_disabled: 'conditional',
  error: 'halt',
};

function actionVariant(action: string | null): NonNullable<ChipProps['variant']> {
  if (!action) return 'neutral';
  return ACTION_VARIANT[action] ?? 'neutral';
}

function DeskNode({ desk }: { desk: SwarmAgentDesk }) {
  return (
    <li className="border-l border-border-subtle pl-3">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-body-sm font-medium text-text-primary">
          {desk.assetClass ?? 'unknown'}
        </span>
        {desk.action ? (
          <Chip variant={actionVariant(desk.action)} size="sm">
            {desk.action}
          </Chip>
        ) : null}
        {desk.specialist ? (
          <span className="text-caption-sm text-text-muted">{desk.specialist}</span>
        ) : null}
      </div>

      {desk.subAgents.length > 0 ? (
        <ul className="mt-1.5 flex flex-wrap gap-1.5">
          {desk.subAgents.map((sa, i) => (
            <li key={`${sa.role}-${i}`}>
              <Chip
                variant="neutral"
                size="sm"
                prefix={<Cpu size={11} strokeWidth={1.5} aria-hidden="true" />}
                title={sa.model ? `${sa.provider} · ${sa.model}` : sa.provider}
              >
                {sa.role}
                {sa.provider ? (
                  <span className="ml-1 text-text-muted">· {sa.provider}</span>
                ) : null}
              </Chip>
            </li>
          ))}
        </ul>
      ) : null}
    </li>
  );
}

function RegionNode({ region, defaultOpen }: { region: SwarmAgentRegion; defaultOpen: boolean }) {
  const [open, setOpen] = useState(defaultOpen);
  const desks = region.desks ?? [];

  return (
    <li>
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-left transition-colors duration-micro hover:bg-surface-sheet focus-visible:outline-none focus-visible:shadow-focus-green"
      >
        <span className="flex items-center gap-2">
          <span className="font-mono text-mono-sm text-text-primary">{region.regionLabel}</span>
          <span className="text-caption-sm text-text-muted">
            {desks.length} desk{desks.length === 1 ? '' : 's'}
          </span>
        </span>
        <ChevronDown
          size={14}
          strokeWidth={1.5}
          aria-hidden="true"
          className={cn('shrink-0 text-text-muted transition-transform duration-micro', open && 'rotate-180')}
        />
      </button>
      {open && desks.length > 0 ? (
        <ul className="ml-2 mt-1.5 space-y-2.5">
          {desks.map((desk, i) => (
            <DeskNode key={`${desk.assetClass}-${i}`} desk={desk} />
          ))}
        </ul>
      ) : null}
    </li>
  );
}

export interface AgentTreePanelProps {
  agentTree: SwarmAgentTree | null | undefined;
  loading?: boolean;
  /** Reached the backend but telemetry is unavailable. */
  unavailable?: boolean;
  className?: string;
}

export function AgentTreePanel({ agentTree, loading, unavailable, className }: AgentTreePanelProps) {
  const firstLoad = loading && !agentTree;
  const regions = agentTree?.regions ?? [];

  return (
    <Card variant="flat" padding="none" className={cn('overflow-hidden', className)}>
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-border-subtle px-4 py-3">
        <div className="flex items-center gap-2">
          <Network size={16} strokeWidth={1.5} className="text-brand-green-700" />
          <p className="text-body-sm font-medium text-text-primary">Agent tree</p>
          {agentTree?.cycleId ? (
            <span className="font-mono text-mono-sm text-text-muted">{agentTree.cycleId}</span>
          ) : null}
        </div>
        {unavailable ? (
          <StatusPill variant="provider-down" size="sm">
            UNAVAILABLE
          </StatusPill>
        ) : agentTree?.mode ? (
          <Chip variant={agentTree.mode === 'live' ? 'proceed' : 'neutral'} size="sm">
            {agentTree.mode}
          </Chip>
        ) : null}
      </header>

      {firstLoad ? (
        <div className="space-y-3 p-4" aria-busy="true">
          <Skeleton className="h-4 w-32" />
          <Skeleton className="h-4 w-2/3" />
          <Skeleton className="h-4 w-1/2" />
        </div>
      ) : !agentTree || unavailable ? (
        <div className="px-4 py-8 text-center">
          <p className="text-body-sm text-text-muted">No agent-tree telemetry available.</p>
        </div>
      ) : regions.length === 0 ? (
        <EmptyState
          icon={<Network size={40} strokeWidth={1} />}
          title="No active cycle"
          description="The swarm has not planned a cycle yet. The tree will populate on the next run."
          tone="neutral"
          className="border-0"
        />
      ) : (
        <div className="p-4">
          {/* Swarm Master root */}
          <div className="mb-2 flex items-center gap-2">
            <span className="inline-flex h-6 items-center rounded-md bg-brand-green-100 px-2 text-caption-sm font-medium text-brand-green-700">
              Swarm Master
            </span>
            <CardKicker>
              {regions.length} region{regions.length === 1 ? '' : 's'}
            </CardKicker>
          </div>
          <ul className="space-y-1">
            {regions.map((region, i) => (
              <RegionNode key={region.regionLabel || `region-${i}`} region={region} defaultOpen={i === 0} />
            ))}
          </ul>
        </div>
      )}
    </Card>
  );
}
