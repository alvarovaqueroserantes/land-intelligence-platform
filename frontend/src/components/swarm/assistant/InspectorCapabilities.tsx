'use client';

/**
 * Agent Inspector → Capabilities (Phase 5).
 *
 * Renders the `capabilities` block from `GET /api/v1/assistant/status`: the MCP
 * tools the host exposes, the skills (specialist packs) the agent can run, and
 * the operator-gated actions — plus the runtime posture (graph vs loop, memory
 * count, actions on/off). Read-only; a quiet reference of "what the agent can
 * do right now". Degrades to a single line when the backend omits the block.
 */
import { Boxes, Cpu, Layers, Network, ShieldAlert, Wrench } from 'lucide-react';
import { Chip } from '@/components/ui-v2/Chip';
import { prettyModelId } from '@/lib/api/assistant';
import type {
  AgentStatus,
  AgentStatusAction,
  AgentStatusModels,
  OrchestratorMode,
} from '@/lib/api/conversations';
import { cn } from '@/lib/utils';

const DANGER_STYLE: Record<AgentStatusAction['danger'], string> = {
  low: 'text-brand-green-700',
  medium: 'text-stone-900',
  high: 'text-signal-halt',
};

/** How each orchestrator topology reads + which Chip tone carries it. */
const ORCHESTRATOR_MODE: Record<
  OrchestratorMode,
  { label: string; variant: 'brand' | 'info' | 'neutral'; hint: string }
> = {
  swarm: {
    label: 'Swarm',
    variant: 'brand',
    hint: 'Lead planner decomposes the task across specialist agents and their subagents.',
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

function Section({
  title,
  icon,
  count,
  children,
}: {
  title: string;
  icon: React.ReactNode;
  count: number;
  children: React.ReactNode;
}) {
  return (
    <section>
      <p className="mb-1.5 flex items-center gap-1.5 text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
        {icon}
        {title}
        <span className="tabular-nums-strict text-text-muted/70">({count})</span>
      </p>
      {children}
    </section>
  );
}

export interface InspectorCapabilitiesProps {
  status: AgentStatus | null;
}

export function InspectorCapabilities({ status }: InspectorCapabilitiesProps) {
  if (!status) return null;
  const { capabilities, runtime } = status;
  const empty =
    capabilities.mcpTools.length === 0 &&
    capabilities.skills.length === 0 &&
    capabilities.actions.length === 0;

  const mode = ORCHESTRATOR_MODE[runtime.orchestratorMode];
  const { models } = capabilities;
  const hasModels = MODEL_TIERS.some(({ key }) => models[key].length > 0);

  return (
    <div className="space-y-4">
      {/* Runtime posture line */}
      <div className="flex flex-wrap items-center gap-1.5">
        <Chip
          size="sm"
          variant={mode.variant}
          prefix={<Network size={11} strokeWidth={1.75} aria-hidden="true" />}
          title={mode.hint}
        >
          {mode.label} mode
        </Chip>
        <Chip size="sm" variant="neutral" prefix={<Cpu size={11} strokeWidth={1.75} aria-hidden="true" />}>
          Runtime: {runtime.runtime || 'loop'}
        </Chip>
        <Chip size="sm" variant={runtime.memoryEnabled ? 'proceed' : 'neutral'}>
          Memory {runtime.memoryEnabled ? `on · ${runtime.memoryCount}` : 'off'}
        </Chip>
        <Chip size="sm" variant={runtime.actionsEnabled ? 'proceed' : 'neutral'}>
          Actions {runtime.actionsEnabled ? 'on' : 'off'}
        </Chip>
      </div>

      {/* Model tiers — the per-role model ids the swarm routes to. Hidden when
          the backend reports no tier (older build). */}
      {hasModels ? (
        <Section title="Model tiers" icon={<Layers size={12} strokeWidth={1.5} aria-hidden="true" />} count={MODEL_TIERS.filter(({ key }) => models[key].length > 0).length}>
          <ul className="overflow-hidden rounded-md border border-border-subtle">
            {MODEL_TIERS.filter(({ key }) => models[key].length > 0).map(({ key, label }, i) => (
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
        </Section>
      ) : null}

      {empty ? (
        <p className="text-caption-sm text-text-muted">
          The backend did not report any tools, skills, or actions for this build.
        </p>
      ) : null}

      {capabilities.skills.length > 0 ? (
        <Section title="Skills" icon={<Boxes size={12} strokeWidth={1.5} aria-hidden="true" />} count={capabilities.skills.length}>
          <ul className="space-y-1.5">
            {capabilities.skills.map((s) => (
              <li key={s.name} className="rounded-md border border-border-subtle bg-surface-canvas px-2.5 py-1.5">
                <p className="text-caption-sm font-medium text-text-secondary">{s.label}</p>
                {s.description ? <p className="text-caption-xs text-text-muted">{s.description}</p> : null}
                {s.specialists.length > 0 || s.tools.length > 0 ? (
                  <p className="mt-0.5 text-caption-xs text-text-muted">
                    {s.specialists.length > 0 ? `${s.specialists.length} specialists` : null}
                    {s.specialists.length > 0 && s.tools.length > 0 ? ' · ' : null}
                    {s.tools.length > 0 ? `${s.tools.length} tools` : null}
                  </p>
                ) : null}
              </li>
            ))}
          </ul>
        </Section>
      ) : null}

      {capabilities.mcpTools.length > 0 ? (
        <Section title="MCP tools" icon={<Wrench size={12} strokeWidth={1.5} aria-hidden="true" />} count={capabilities.mcpTools.length}>
          <ul className="flex flex-wrap gap-1.5">
            {capabilities.mcpTools.map((t, i) => (
              <li
                key={`${t.server}-${t.name}-${i}`}
                className="inline-flex items-center gap-1.5 rounded-sm border border-border-subtle bg-surface-canvas px-2 py-1 text-caption-xs text-text-secondary"
                title={t.description || `${t.server}/${t.name}`}
              >
                {t.server ? (
                  <span className="rounded-sm bg-brand-green-100 px-1 py-0.5 text-[10px] font-medium uppercase leading-none text-brand-green-700">
                    {t.server}
                  </span>
                ) : null}
                <span className="font-mono">{t.name}</span>
              </li>
            ))}
          </ul>
        </Section>
      ) : null}

      {capabilities.actions.length > 0 ? (
        <Section title="Actions" icon={<ShieldAlert size={12} strokeWidth={1.5} aria-hidden="true" />} count={capabilities.actions.length}>
          <ul className="space-y-1">
            {capabilities.actions.map((a) => (
              <li key={a.name} className="flex items-center justify-between gap-2 rounded-md border border-border-subtle bg-surface-canvas px-2.5 py-1.5">
                <span className="min-w-0">
                  <span className="block truncate text-caption-sm text-text-secondary" title={a.description}>
                    {a.label}
                  </span>
                </span>
                <span className={cn('shrink-0 text-[10px] font-medium uppercase tracking-wide', DANGER_STYLE[a.danger])}>
                  {a.danger}
                  {a.reversible ? '' : ' · irreversible'}
                </span>
              </li>
            ))}
          </ul>
        </Section>
      ) : null}
    </div>
  );
}
