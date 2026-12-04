'use client';

/**
 * Agent Inspector → Monitoring (top section).
 *
 * The "is everything working" ops view. Rolled-up surfaces from
 * `GET /api/v1/assistant/status` (via `useAgentStatus`), made legible:
 *   1. Storage — which backend (JSON / Redis / Postgres) with a friendly label
 *      + a green/red reachability pill + how many conversations are stored, and
 *      (when supplied) the latest turn's persistence status (persisting → saved).
 *   2. Swarm engine — the orchestrator mode (swarm/multi/single) + the four
 *      model tiers (planner/reason/fast/synthesis) so it's obvious which models
 *      power the swarm, plus the runtime/memory/actions posture.
 *   3. LLM metrics — total calls / cost (USD) / tokens, with a per-provider and
 *      per-role breakdown.
 *
 * Read-only; auto-refreshes (the hook polls ~10s). Loading shows skeletons;
 * a fetch error surfaces inline without hiding any prior data.
 */
import { Activity, Cpu, Database, GitBranch, Layers, Network, RefreshCw } from 'lucide-react';
import { Card } from '@/components/ui-v2/Card';
import { Chip } from '@/components/ui-v2/Chip';
import { IconButton } from '@/components/ui-v2/IconButton';
import { Skeleton } from '@/components/ui-v2/Skeleton';
import { StatusPill } from '@/components/ui-v2/StatusPill';
import { prettyModelId } from '@/lib/api/assistant';
import type {
  AgentStatus,
  AgentStatusLlmBucket,
  AgentStatusModels,
  AgentStatusSwarm,
  OrchestratorMode,
} from '@/lib/api/conversations';
import { cn } from '@/lib/utils';
import {
  PersistenceIndicator,
  type PersistenceState,
} from './PersistenceIndicator';

function fmtInt(n: number): string {
  return Math.round(n).toLocaleString('en-US');
}

function fmtUsd(n: number): string {
  // Sub-cent costs are common early in a session — show enough precision.
  if (n > 0 && n < 0.01) return `$${n.toFixed(4)}`;
  return `$${n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

/** Friendly, capitalized label for a conversation-store backend id. */
const STORE_LABEL: Record<string, string> = {
  json: 'JSON (file)',
  redis: 'Redis',
  postgres: 'Postgres',
};
function storeLabel(backend: string): string {
  return STORE_LABEL[backend.toLowerCase()] ?? backend;
}

/** How each orchestrator topology reads + the Chip tone that carries it. */
const ORCHESTRATOR_MODE: Record<
  OrchestratorMode,
  { label: string; variant: 'brand' | 'info' | 'neutral'; hint: string }
> = {
  swarm: {
    label: 'Swarm',
    variant: 'brand',
    hint: 'A lead planner decomposes the task across specialist agents and their subagents.',
  },
  multi: {
    label: 'Multi-agent',
    variant: 'info',
    hint: 'A supervisor delegates to specialist agents for the turn.',
  },
  single: {
    label: 'Single',
    variant: 'neutral',
    hint: 'One agent answers the turn directly.',
  },
};

/** The four swarm tiers, in planner → reason → fast → synthesis order. */
const MODEL_TIERS: ReadonlyArray<{ key: keyof AgentStatusModels; label: string }> = [
  { key: 'planner', label: 'Planner' },
  { key: 'reason', label: 'Reason' },
  { key: 'fast', label: 'Fast' },
  { key: 'synthesis', label: 'Synthesis' },
];

/** A label + tabular numeric value, the unit of every monitoring tile. */
function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="min-w-0">
      <p className="text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
        {label}
      </p>
      <p className="mt-0.5 truncate text-title-sm font-semibold tabular-nums-strict text-text-primary">
        {value}
      </p>
    </div>
  );
}

function ProviderRow({ name, bucket }: { name: string; bucket: AgentStatusLlmBucket }) {
  return (
    <div className="flex items-center justify-between gap-3 rounded-md border border-border-subtle bg-surface-canvas px-2.5 py-1.5">
      <span className="truncate text-caption-sm font-medium text-text-secondary" title={name}>
        {name}
      </span>
      <span className="flex shrink-0 items-center gap-3 text-caption-xs tabular-nums-strict text-text-muted">
        <span title="Calls">{fmtInt(bucket.calls)} calls</span>
        <span className="font-medium text-text-secondary" title="Cost (USD)">
          {fmtUsd(bucket.costUsd)}
        </span>
      </span>
    </div>
  );
}

/** The planner/reason/fast/synthesis model-tier table — which models run the swarm. */
function ModelTiers({ models }: { models: AgentStatusModels }) {
  const present = MODEL_TIERS.filter(({ key }) => models[key].length > 0);
  if (present.length === 0) return null;
  return (
    <ul className="overflow-hidden rounded-md border border-border-subtle">
      {present.map(({ key, label }, i) => (
        <li
          key={key}
          className={cn(
            'flex items-center justify-between gap-2 bg-surface-canvas px-2.5 py-1.5',
            i > 0 ? 'border-t border-border-subtle' : '',
          )}
        >
          <span className="text-caption-xs font-medium uppercase tracking-wide text-text-muted">
            {label}
          </span>
          <span className="min-w-0 text-right">
            <span className="block truncate text-caption-sm text-text-secondary" title={models[key]}>
              {prettyModelId(models[key])}
            </span>
            <span className="block truncate font-mono text-[10px] leading-none text-text-muted" title={models[key]}>
              {models[key]}
            </span>
          </span>
        </li>
      ))}
    </ul>
  );
}

/**
 * The hierarchical swarm summary — the workflow lanes (with agent counts), the
 * total agent count, and any active per-agent model overrides. Hidden when the
 * backend reports no workflows (older build / non-swarm).
 */
function SwarmSummary({ swarm }: { swarm: AgentStatusSwarm }) {
  if (swarm.workflows.length === 0) return null;
  const overrides = Object.entries(swarm.overrides);
  return (
    <div className="mt-2">
      <p className="mb-1 flex items-center gap-1.5 text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
        <GitBranch size={12} strokeWidth={1.5} aria-hidden="true" />
        Workflows
        <span className="tabular-nums-strict text-text-muted/70">
          ({swarm.workflows.length} · {swarm.agentCount} agent{swarm.agentCount === 1 ? '' : 's'})
        </span>
      </p>
      <ul className="flex flex-wrap gap-1.5">
        {swarm.workflows.map((w) => (
          <li
            key={w.name}
            className="inline-flex items-center gap-1.5 rounded-sm border border-border-subtle bg-surface-canvas px-2 py-1 text-caption-xs text-text-secondary"
            title={`${w.label} · ${w.agents} agent${w.agents === 1 ? '' : 's'}`}
          >
            <span className="truncate">{w.label}</span>
            <span className="rounded-sm bg-brand-green-100 px-1 py-0.5 text-[10px] font-medium leading-none text-brand-green-700 tabular-nums-strict">
              {w.agents}
            </span>
          </li>
        ))}
      </ul>
      {overrides.length > 0 ? (
        <p className="mt-1.5 text-caption-xs text-text-muted">
          <span className="font-medium text-text-secondary">
            {overrides.length} model override{overrides.length === 1 ? '' : 's'}
          </span>{' '}
          active —{' '}
          {overrides
            .map(([agent, model]) => `${agent} → ${prettyModelId(model)}`)
            .join(', ')}
        </p>
      ) : null}
    </div>
  );
}

export interface InspectorMonitoringProps {
  status: AgentStatus | null;
  loading: boolean;
  error: string | null;
  onRefresh: () => void;
  /**
   * The latest turn's persistence lifecycle (streaming → persisting → saved),
   * surfaced beside the store badge. Optional — omit for a pure status view.
   */
  persistence?: { state: PersistenceState; turnCount: number | null };
}

export function InspectorMonitoring({
  status,
  loading,
  error,
  onRefresh,
  persistence,
}: InspectorMonitoringProps) {
  const showSkeleton = loading && !status;
  const providers = status ? Object.entries(status.llm.byProvider) : [];
  const roles = status ? Object.entries(status.llm.byRole) : [];
  const mode = status ? ORCHESTRATOR_MODE[status.runtime.orchestratorMode] : null;
  const hasModels =
    status != null && MODEL_TIERS.some(({ key }) => status.capabilities.models[key].length > 0);

  return (
    <Card variant="flat" padding="md" className="bg-surface-canvas">
      <div className="mb-3 flex items-center justify-between gap-2">
        <span className="inline-flex items-center gap-1.5 text-body-sm font-medium text-text-primary">
          <Activity size={15} strokeWidth={1.5} aria-hidden="true" className="text-brand-green-700" />
          Monitoring
        </span>
        <IconButton
          aria-label="Refresh agent status"
          tooltip="Refresh"
          variant="ghost"
          size="sm"
          onClick={onRefresh}
        >
          <RefreshCw size={14} strokeWidth={1.5} aria-hidden="true" />
        </IconButton>
      </div>

      {error ? (
        <p
          role="alert"
          className="mb-3 rounded-md border border-signal-halt/30 bg-signal-halt-soft/40 px-2.5 py-1.5 text-caption-sm text-signal-halt"
        >
          {error}
        </p>
      ) : null}

      {showSkeleton ? (
        <div className="space-y-3" aria-busy="true">
          <Skeleton className="h-16 w-full" />
          <Skeleton className="h-24 w-full" />
          <Skeleton className="h-20 w-full" />
        </div>
      ) : status ? (
        <div className="space-y-4">
          {/* 1 — Storage (backend + reachability + count + persistence) */}
          <section>
            <div className="mb-1.5 flex items-center gap-1.5">
              <Database size={13} strokeWidth={1.5} aria-hidden="true" className="text-text-muted" />
              <span className="text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
                Conversation storage
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Chip
                size="sm"
                variant="neutral"
                title={`Conversations are persisted to ${storeLabel(status.store.backend)}`}
              >
                {storeLabel(status.store.backend)}
              </Chip>
              <StatusPill
                size="sm"
                variant={status.store.reachable ? 'provider-ready' : 'provider-down'}
              >
                {status.store.reachable ? 'reachable' : 'unreachable'}
              </StatusPill>
              <span className="text-caption-sm tabular-nums-strict text-text-secondary">
                {fmtInt(status.store.conversationCount)} stored
              </span>
              {persistence && persistence.state !== 'idle' ? (
                <PersistenceIndicator
                  state={persistence.state}
                  turnCount={persistence.turnCount}
                  backendLabel={storeLabel(status.store.backend)}
                  className="ml-auto"
                />
              ) : null}
            </div>
            <p className="mt-1.5 text-caption-xs leading-relaxed text-text-muted">
              Each turn is written to the store after it finishes — the row is created when the
              answer starts, then the full turn (text, tool steps, artifacts, citations, and trace)
              is saved on completion.
            </p>
          </section>

          {/* 2 — Swarm engine (orchestrator mode + model tiers + posture) */}
          <section>
            <div className="mb-1.5 flex items-center gap-1.5">
              <Cpu size={13} strokeWidth={1.5} aria-hidden="true" className="text-text-muted" />
              <span className="text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
                Swarm engine
              </span>
            </div>
            <div className="mb-2 flex flex-wrap items-center gap-1.5">
              {mode ? (
                <Chip
                  size="sm"
                  variant={mode.variant}
                  prefix={<Network size={11} strokeWidth={1.75} aria-hidden="true" />}
                  title={mode.hint}
                >
                  {mode.label} mode
                </Chip>
              ) : null}
              <Chip size="sm" variant="neutral">
                Runtime: {status.runtime.runtime || 'loop'}
              </Chip>
              <Chip size="sm" variant={status.runtime.memoryEnabled ? 'proceed' : 'neutral'}>
                Memory {status.runtime.memoryEnabled ? `on · ${status.runtime.memoryCount}` : 'off'}
              </Chip>
              <Chip size="sm" variant={status.runtime.actionsEnabled ? 'proceed' : 'neutral'}>
                Actions {status.runtime.actionsEnabled ? 'on' : 'off'}
              </Chip>
              <Chip size="sm" variant="neutral">
                Default: {status.runtime.providerDefault}
              </Chip>
            </div>
            {hasModels ? (
              <>
                <p className="mb-1 flex items-center gap-1.5 text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
                  <Layers size={12} strokeWidth={1.5} aria-hidden="true" />
                  Model tiers
                </p>
                <ModelTiers models={status.capabilities.models} />
              </>
            ) : (
              <p className="text-caption-xs text-text-muted">
                The backend did not report the per-tier model ids for this build.
              </p>
            )}
            <SwarmSummary swarm={status.capabilities.swarm} />
          </section>

          {/* 3 — LLM metrics */}
          <section>
            <p className="mb-1.5 text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
              LLM metrics
            </p>
            <div className="grid grid-cols-3 gap-3 rounded-md border border-border-subtle bg-surface-sheet px-3 py-2.5">
              <Metric label="Calls" value={fmtInt(status.llm.totals.calls)} />
              <Metric label="Cost" value={fmtUsd(status.llm.totals.costUsd)} />
              <Metric
                label="Tokens"
                value={fmtInt(status.llm.totals.inputTokens + status.llm.totals.outputTokens)}
              />
            </div>
            {providers.length > 0 ? (
              <div className="mt-2 space-y-1">
                {providers.map(([name, bucket]) => (
                  <ProviderRow key={name} name={name} bucket={bucket} />
                ))}
              </div>
            ) : (
              <p className="mt-2 text-caption-xs text-text-muted">
                No LLM calls recorded yet this session.
              </p>
            )}
            {roles.length > 0 ? (
              <ul className="mt-2 flex flex-wrap gap-x-3 gap-y-1">
                {roles.map(([role, bucket]) => (
                  <li key={role} className="text-caption-xs text-text-muted">
                    <span className="text-text-secondary">{role}</span>{' '}
                    <span className="tabular-nums-strict">
                      {fmtInt(bucket.calls)} · {fmtUsd(bucket.costUsd)}
                    </span>
                  </li>
                ))}
              </ul>
            ) : null}
          </section>
        </div>
      ) : null}
    </Card>
  );
}
