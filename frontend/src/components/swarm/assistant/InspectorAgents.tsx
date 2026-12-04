'use client';

/**
 * Agent Inspector → Agents (Developer Agent Console).
 *
 * For the AI engineer: a legible tree of the swarm — Planner Master → Workflows
 * → Agents — exposing each node's system prompt + description + tools, and a
 * one-click, persisted model override per agent.
 *
 *   • Planner Master — label + model + collapsible system prompt.
 *   • Each Workflow  — label + description + model + collapsible system prompt,
 *                      containing its agents.
 *   • Each Agent     — label + description + tools (chips) + complexityDefault +
 *                      a model selector (Auto-dynamic | availableModels). The
 *                      current value is `override ?? auto`; the effectiveModel is
 *                      badged; changing it PATCHes the backend (persisted) and
 *                      refreshes the row with a saved / error state. The full
 *                      system prompt is visible (collapsible, monospace).
 *
 * Reads `GET /api/v1/assistant/agents` via the typed client on mount (only while
 * the Inspector tab is active). All mutations go through the same client.
 */
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import {
  AlertTriangle,
  Bot,
  Check,
  ChevronRight,
  Cpu,
  GitBranch,
  Layers,
  Loader2,
  Save,
  SlidersHorizontal,
  Workflow,
  Wrench,
} from 'lucide-react';
import { Skeleton } from '@/components/ui-v2/Skeleton';
import { prettyModelId } from '@/lib/api/assistant';
import {
  clearAgentModel,
  getAgentsOverview,
  setAgentModel,
  updateAgent,
  updateDefinition,
  type AgentDefinitionRow,
  type AgentPatch,
  type AgentRow,
  type AgentTier,
  type AgentWorkflow,
  type AgentsOverview,
} from '@/lib/api/agents';
import { toErrorMessage } from '@/lib/api/errors';
import { useProviderRouting } from '@/hooks/useProviderRouting';
import { GovernanceBanner } from './agentconsole/GovernanceBanner';
import { SystemPromptEditor } from './agentconsole/SystemPromptEditor';
import { ToolsMultiSelect } from './agentconsole/ToolsMultiSelect';
import { StageSelect } from './agentconsole/StageSelect';
import { cn } from '@/lib/utils';

/** Shared console context — tool registry, stages, and per-model cost lookup. */
interface ConsoleCtxValue {
  availableTools: string[];
  stages: string[];
  costForModel: (id: string) => { provider: string; inPerMtok: number } | null;
}
const AgentConsoleContext = createContext<ConsoleCtxValue>({
  availableTools: [],
  stages: [],
  costForModel: () => null,
});

/** The "no pin" sentinel value for the model selector. */
const AUTO = 'auto';
const TIERS: AgentTier[] = ['low', 'medium', 'high'];

/** A collapsible, monospace system-prompt block. Collapsed by default. */
function SystemPrompt({ prompt, label = 'System prompt' }: { prompt: string; label?: string }) {
  const [open, setOpen] = useState(false);
  if (!prompt.trim()) return null;
  return (
    <div className="mt-1.5">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className={cn(
          'inline-flex items-center gap-1 rounded-sm px-1 py-0.5 text-caption-xs font-medium text-text-muted',
          'transition-colors duration-micro hover:text-text-secondary focus-visible:outline-none focus-visible:shadow-focus-green',
        )}
      >
        <ChevronRight
          size={12}
          strokeWidth={2}
          aria-hidden="true"
          className={cn('shrink-0 transition-transform duration-micro', open ? 'rotate-90' : '')}
        />
        {label}
      </button>
      {open ? (
        <pre className="mt-1 max-h-64 overflow-auto whitespace-pre-wrap break-words rounded-md border border-border-subtle bg-surface-canvas px-2.5 py-2 font-mono text-[11px] leading-relaxed text-text-secondary">
          {prompt}
        </pre>
      ) : null}
    </div>
  );
}

/** A model id badge (pretty + raw id on hover). */
function ModelBadge({ model, title }: { model: string; title?: string }) {
  if (!model) return null;
  return (
    <span
      className="rounded-sm bg-brand-green-100 px-1.5 py-0.5 text-[10px] font-medium leading-none text-brand-green-700"
      title={title ?? model}
    >
      {prettyModelId(model)}
    </span>
  );
}

/** A provider + input-price rate card for a model id (from the routing matrix). */
function CostBadge({ modelId }: { modelId: string }) {
  const ctx = useContext(AgentConsoleContext);
  const info = modelId ? ctx.costForModel(modelId) : null;
  if (!info) return null;
  return (
    <span
      className="text-caption-xs text-text-muted"
      title={`${info.provider} · $${info.inPerMtok}/Mtok input (rate card)`}
    >
      {info.provider} · ${info.inPerMtok}
    </span>
  );
}

type SaveState = 'idle' | 'saving' | 'saved' | 'error';

/**
 * A collapsed-by-default "Advanced" editor for the catalog-governed fields —
 * tier + additive role — persisted via a PATCH. Kept collapsed so it never adds
 * controls to the default view (the model selector stays the primary control).
 */
function TierRoleEditor({
  name,
  currentTier,
  currentRole,
  currentSystemPrompt,
  currentTools,
  currentStage,
  showStage,
  tiers,
  onSave,
}: {
  name: string;
  currentTier: AgentTier;
  currentRole: string;
  currentSystemPrompt: string;
  currentTools: string[];
  currentStage: string | null;
  showStage: boolean;
  tiers: AgentTier[];
  onSave: (patch: AgentPatch) => Promise<void>;
}) {
  const ctx = useContext(AgentConsoleContext);
  const [open, setOpen] = useState(false);
  const [tier, setTier] = useState<AgentTier>(currentTier);
  const [role, setRole] = useState(currentRole);
  const [save, setSave] = useState<SaveState>('idle');
  const [error, setError] = useState<string | null>(null);
  const savedTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => { if (savedTimer.current) clearTimeout(savedTimer.current); }, []);

  const commit = useCallback(
    async (patch: AgentPatch) => {
      setSave('saving');
      setError(null);
      try {
        await onSave(patch);
        setSave('saved');
        if (savedTimer.current) clearTimeout(savedTimer.current);
        savedTimer.current = setTimeout(() => setSave('idle'), 2000);
      } catch (err) {
        setError(toErrorMessage(err, 'Could not save'));
        setSave('error');
      }
    },
    [onSave],
  );

  const tierId = `tier-${name}`;
  const roleId = `role-${name}`;

  return (
    <div className="mt-2 border-t border-border-subtle pt-2">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className={cn(
          'inline-flex items-center gap-1 rounded-sm px-1 py-0.5 text-caption-xs font-medium text-text-muted',
          'transition-colors duration-micro hover:text-text-secondary focus-visible:outline-none focus-visible:shadow-focus-green',
        )}
      >
        <SlidersHorizontal size={12} strokeWidth={2} aria-hidden="true" className="shrink-0" />
        Advanced (tier · role · prompt · tools{showStage ? ' · stage' : ''})
      </button>
      {open ? (
        <div className="mt-2 space-y-2">
          <div className="flex flex-wrap items-center gap-2">
            <label htmlFor={tierId} className="inline-flex items-center gap-1 text-caption-xs font-medium text-text-muted">
              <Layers size={12} strokeWidth={1.75} aria-hidden="true" />
              Tier
            </label>
            <select
              id={tierId}
              value={tier}
              disabled={save === 'saving'}
              onChange={(e) => {
                const next = e.target.value as AgentTier;
                setTier(next);
                void commit({ tier: next });
              }}
              className={cn(
                'h-7 rounded-md border border-border-strong bg-surface-canvas px-2 text-caption-sm text-text-primary',
                'transition-colors duration-micro focus-visible:border-border-focus focus-visible:outline-none focus-visible:shadow-focus-green',
                'disabled:opacity-60',
              )}
            >
              {tiers.map((t) => (
                <option key={t} value={t}>
                  {t}
                </option>
              ))}
            </select>
            {save === 'saving' ? (
              <span className="inline-flex items-center gap-1 text-caption-xs text-brand-green-700" aria-live="polite">
                <Loader2 size={11} strokeWidth={2} aria-hidden="true" className="animate-spin motion-reduce:animate-none" />
                saving
              </span>
            ) : save === 'saved' ? (
              <span className="inline-flex items-center gap-1 text-caption-xs text-brand-green-700" aria-live="polite">
                <Check size={11} strokeWidth={2} aria-hidden="true" />
                saved
              </span>
            ) : null}
          </div>
          <div>
            <label htmlFor={roleId} className="mb-1 block text-caption-xs font-medium text-text-muted">
              Additive role (prepended to the prompt)
            </label>
            <textarea
              id={roleId}
              value={role}
              disabled={save === 'saving'}
              onChange={(e) => setRole(e.target.value)}
              rows={2}
              placeholder="e.g. Bias toward brownfield industrial parcels."
              className={cn(
                'w-full rounded-md border border-border-strong bg-surface-canvas px-2 py-1.5 font-mono text-[11px] leading-relaxed text-text-primary',
                'transition-colors duration-micro focus-visible:border-border-focus focus-visible:outline-none focus-visible:shadow-focus-green',
                'disabled:opacity-60',
              )}
            />
            <button
              type="button"
              onClick={() => void commit({ role })}
              disabled={save === 'saving'}
              className={cn(
                'mt-1 inline-flex items-center gap-1 rounded-md border border-border-strong bg-surface-canvas px-2 py-1 text-caption-xs font-medium text-text-secondary',
                'transition-colors duration-micro hover:text-text-primary focus-visible:outline-none focus-visible:shadow-focus-green disabled:opacity-60',
              )}
            >
              <Save size={11} strokeWidth={1.75} aria-hidden="true" />
              Save role
            </button>
          </div>

          <SystemPromptEditor
            value={currentSystemPrompt}
            saving={save === 'saving'}
            onSave={(text) => void commit({ system_prompt: text })}
          />

          <ToolsMultiSelect
            value={currentTools}
            available={ctx.availableTools}
            saving={save === 'saving'}
            onSave={(tools) => void commit({ tools })}
          />

          {showStage ? (
            <StageSelect
              value={currentStage}
              stages={ctx.stages}
              saving={save === 'saving'}
              onChange={(stage) => void commit({ stage })}
            />
          ) : null}

          {save === 'error' && error ? (
            <p
              role="alert"
              className="inline-flex items-center gap-1 rounded-md border border-signal-halt/30 bg-signal-halt-soft/40 px-2 py-1 text-caption-xs text-signal-halt"
            >
              <AlertTriangle size={11} strokeWidth={1.75} aria-hidden="true" />
              {error}
            </p>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

/** One agent row — description, tools, complexity, and the persisted model selector. */
function AgentCard({
  agent,
  availableModels,
  onChanged,
}: {
  agent: AgentRow;
  availableModels: string[];
  onChanged: (next: AgentRow) => void;
}) {
  const [save, setSave] = useState<SaveState>('idle');
  const [error, setError] = useState<string | null>(null);
  const savedTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => { if (savedTimer.current) clearTimeout(savedTimer.current); }, []);

  const current = agent.override ?? AUTO;

  const onSelect = useCallback(
    async (value: string) => {
      if (value === current) return;
      setSave('saving');
      setError(null);
      try {
        // `auto` clears the override (DELETE); a concrete id pins it (PATCH).
        const next =
          value === AUTO ? await clearAgentModel(agent.name) : await setAgentModel(agent.name, value);
        onChanged(next);
        setSave('saved');
        if (savedTimer.current) clearTimeout(savedTimer.current);
        savedTimer.current = setTimeout(() => setSave('idle'), 2000);
      } catch (err) {
        setError(toErrorMessage(err, 'Could not update the model'));
        setSave('error');
      }
    },
    [agent.name, current, onChanged],
  );

  const selectId = `agent-model-${agent.name}`;

  return (
    <li className="rounded-md border border-border-subtle bg-surface-sheet px-3 py-2.5">
      <div className="flex flex-wrap items-center gap-1.5">
        <Bot size={13} strokeWidth={1.75} aria-hidden="true" className="shrink-0 text-brand-green-700" />
        <span className="text-caption-sm font-medium text-text-primary">{agent.label}</span>
        <span className="font-mono text-[10px] text-text-muted">{agent.name}</span>
        <span
          className={cn(
            'ml-auto rounded-sm border px-1 py-0.5 text-[10px] font-medium uppercase leading-none',
            agent.complexityDefault === 'high'
              ? 'border-signal-conditional/40 bg-signal-conditional-soft text-stone-900'
              : 'border-border-subtle text-text-muted',
          )}
          title="Default complexity tier for this agent"
        >
          {agent.complexityDefault}
        </span>
      </div>

      {agent.description ? (
        <p className="mt-1 text-caption-xs leading-relaxed text-text-muted">{agent.description}</p>
      ) : null}

      {agent.tools.length > 0 ? (
        <ul className="mt-1.5 flex flex-wrap gap-1">
          {agent.tools.map((tool) => (
            <li
              key={tool}
              className="inline-flex items-center gap-1 rounded-sm border border-border-subtle bg-surface-canvas px-1.5 py-0.5 text-[11px] font-mono text-text-secondary"
            >
              <Wrench size={10} strokeWidth={1.75} aria-hidden="true" className="text-brand-green-700" />
              {tool}
            </li>
          ))}
        </ul>
      ) : null}

      {/* Model selector — Auto (dynamic) + the selectable models. */}
      <div className="mt-2 flex flex-wrap items-center gap-2">
        <label htmlFor={selectId} className="inline-flex items-center gap-1 text-caption-xs font-medium text-text-muted">
          <Cpu size={12} strokeWidth={1.75} aria-hidden="true" />
          Model
        </label>
        <select
          id={selectId}
          value={current}
          disabled={save === 'saving'}
          onChange={(e) => void onSelect(e.target.value)}
          className={cn(
            'h-7 rounded-md border border-border-strong bg-surface-canvas px-2 text-caption-sm text-text-primary',
            'transition-colors duration-micro focus-visible:border-border-focus focus-visible:outline-none focus-visible:shadow-focus-green',
            'disabled:opacity-60',
          )}
        >
          <option value={AUTO}>Auto (dynamic)</option>
          {availableModels.map((m) => (
            <option key={m} value={m}>
              {prettyModelId(m)}
            </option>
          ))}
        </select>

        {/* The effective model (what would run at this agent's default complexity). */}
        <span className="inline-flex items-center gap-1 text-caption-xs text-text-muted">
          <span>effective</span>
          <ModelBadge
            model={agent.effectiveModel}
            title={`Effective model at ${agent.complexityDefault} complexity: ${agent.effectiveModel}`}
          />
          <CostBadge modelId={agent.effectiveModel} />
        </span>

        {/* Save / error affordance. */}
        {save === 'saving' ? (
          <span className="inline-flex items-center gap-1 text-caption-xs text-brand-green-700" aria-live="polite">
            <Loader2 size={11} strokeWidth={2} aria-hidden="true" className="animate-spin motion-reduce:animate-none" />
            saving
          </span>
        ) : save === 'saved' ? (
          <span className="inline-flex items-center gap-1 text-caption-xs text-brand-green-700" aria-live="polite">
            <Check size={11} strokeWidth={2} aria-hidden="true" />
            saved
          </span>
        ) : null}
      </div>

      {save === 'error' && error ? (
        <p
          role="alert"
          className="mt-1.5 inline-flex items-center gap-1 rounded-md border border-signal-halt/30 bg-signal-halt-soft/40 px-2 py-1 text-caption-xs text-signal-halt"
        >
          <AlertTriangle size={11} strokeWidth={1.75} aria-hidden="true" />
          {error}
        </p>
      ) : null}

      <SystemPrompt prompt={agent.systemPrompt} />

      <TierRoleEditor
        name={agent.name}
        currentTier={agent.tier ?? 'medium'}
        currentRole={agent.role ?? ''}
        currentSystemPrompt={agent.systemPrompt}
        currentTools={agent.tools}
        currentStage={agent.stage ?? null}
        showStage={false}
        tiers={TIERS}
        onSave={async (patch) => {
          const next = await updateAgent(agent.name, patch);
          if ('effectiveModel' in next) onChanged(next);
        }}
      />
    </li>
  );
}

/** One discovery-stage / tribunal-board / specialist definition row. */
function DefinitionCard({ def, tiers }: { def: AgentDefinitionRow; tiers: AgentTier[] }) {
  const [row, setRow] = useState(def);
  return (
    <li className="rounded-md border border-border-subtle bg-surface-sheet px-3 py-2.5">
      <div className="flex flex-wrap items-center gap-1.5">
        <Bot size={13} strokeWidth={1.75} aria-hidden="true" className="shrink-0 text-brand-green-700" />
        <span className="text-caption-sm font-medium text-text-primary">{row.label}</span>
        <span className="font-mono text-[10px] text-text-muted">{row.name}</span>
        {row.stage ? (
          <span className="rounded-sm border border-border-subtle px-1 py-0.5 font-mono text-[10px] text-text-muted" title="Discovery stage">
            {row.stage}
          </span>
        ) : null}
        <span className="ml-auto rounded-sm bg-brand-green-100 px-1.5 py-0.5 text-[10px] font-medium leading-none text-brand-green-700" title="Resolved model tier">
          {row.tier}
        </span>
        {row.model ? <CostBadge modelId={row.model} /> : null}
      </div>
      {row.description ? (
        <p className="mt-1 text-caption-xs leading-relaxed text-text-muted">{row.description}</p>
      ) : null}
      <p className="mt-1 text-caption-xs text-text-muted">
        <span className="font-medium">{row.kind}</span> · {row.autonomy}
        {row.systemPromptIsOverride ? ' · prompt overridden' : ' · code-default prompt'}
      </p>
      <TierRoleEditor
        name={row.name}
        currentTier={row.tier}
        currentRole={row.role}
        currentSystemPrompt={row.systemPrompt ?? ''}
        currentTools={row.tools}
        currentStage={row.stage}
        showStage={row.system === 'discovery'}
        tiers={tiers}
        onSave={async (patch) => {
          const next = await updateDefinition(row.name, patch);
          setRow(next);
        }}
      />
    </li>
  );
}

/** A collapsible section of definition rows (Discovery / Tribunal / Specialists). */
function DefinitionSection({
  title,
  icon,
  defs,
  tiers,
}: {
  title: string;
  icon: ReactNode;
  defs: AgentDefinitionRow[];
  tiers: AgentTier[];
}) {
  const [open, setOpen] = useState(false);
  if (defs.length === 0) return null;
  return (
    <section className="rounded-lg border border-border-subtle bg-surface-canvas p-3">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="flex w-full flex-wrap items-center gap-1.5 text-left focus-visible:outline-none focus-visible:shadow-focus-green"
      >
        <ChevronRight
          size={14}
          strokeWidth={2}
          aria-hidden="true"
          className={cn('shrink-0 transition-transform duration-micro', open ? 'rotate-90' : '')}
        />
        {icon}
        <span className="text-body-sm font-medium text-text-primary">{title}</span>
        <span className="ml-auto text-caption-xs text-text-muted">
          {defs.length} agent{defs.length === 1 ? '' : 's'}
        </span>
      </button>
      {open ? (
        <ul className="mt-2.5 space-y-2">
          {defs.map((d) => (
            <DefinitionCard key={d.name} def={d} tiers={tiers} />
          ))}
        </ul>
      ) : null}
    </section>
  );
}

/** One workflow lane — label + description + model + system prompt + its agents. */
function WorkflowSection({
  workflow,
  availableModels,
  onAgentChanged,
}: {
  workflow: AgentWorkflow;
  availableModels: string[];
  onAgentChanged: (next: AgentRow) => void;
}) {
  return (
    <section className="rounded-lg border border-border-subtle bg-surface-canvas p-3">
      <div className="flex flex-wrap items-center gap-1.5">
        <Workflow size={14} strokeWidth={1.75} aria-hidden="true" className="shrink-0 text-brand-green-700" />
        <span className="text-body-sm font-medium text-text-primary">{workflow.label}</span>
        <span className="font-mono text-[10px] text-text-muted">{workflow.name}</span>
        <ModelBadge model={workflow.model} />
        <span className="ml-auto text-caption-xs text-text-muted">
          {workflow.agents.length} agent{workflow.agents.length === 1 ? '' : 's'}
        </span>
      </div>
      {workflow.description ? (
        <p className="mt-1 text-caption-sm leading-relaxed text-text-secondary">{workflow.description}</p>
      ) : null}
      <SystemPrompt prompt={workflow.systemPrompt} label="Workflow system prompt" />

      {workflow.agents.length > 0 ? (
        <ul className="mt-2.5 space-y-2">
          {workflow.agents.map((agent) => (
            <AgentCard
              key={agent.name}
              agent={agent}
              availableModels={availableModels}
              onChanged={onAgentChanged}
            />
          ))}
        </ul>
      ) : (
        <p className="mt-2 text-caption-sm text-text-muted">This workflow has no agents.</p>
      )}
    </section>
  );
}

export interface InspectorAgentsProps {
  /** When false the console is dormant — no fetch. Default: true. */
  enabled?: boolean;
}

export function InspectorAgents({ enabled = true }: InspectorAgentsProps) {
  const [data, setData] = useState<AgentsOverview | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const mountedRef = useRef(true);
  const loadedRef = useRef(false);

  // Routing matrix → per-model provider + rate card (for the cost badge).
  const routing = useProviderRouting(enabled);
  const costForModel = useCallback(
    (id: string): { provider: string; inPerMtok: number } | null => {
      const rm = routing.data;
      if (!rm || !id) return null;
      for (const role of rm.roles) {
        for (const c of role.candidates) {
          if (c.id === id) return { provider: c.provider, inPerMtok: c.inPerMtok };
        }
      }
      return null;
    },
    [routing.data],
  );

  const ctxValue = useMemo<ConsoleCtxValue>(
    () => ({
      availableTools: data?.availableTools ?? [],
      stages: data?.stages ?? [],
      costForModel,
    }),
    [data?.availableTools, data?.stages, costForModel],
  );

  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const overview = await getAgentsOverview();
      if (mountedRef.current) setData(overview);
    } catch (err) {
      if (mountedRef.current) setError(toErrorMessage(err, 'Could not load the agent console'));
    } finally {
      if (mountedRef.current) setLoading(false);
    }
  }, []);

  // Load once when the tab becomes active.
  useEffect(() => {
    if (!enabled || loadedRef.current) return;
    loadedRef.current = true;
    void load();
  }, [enabled, load]);

  // Patch one agent row in place after a persisted model change.
  const onAgentChanged = useCallback((next: AgentRow) => {
    setData((prev) => {
      if (!prev) return prev;
      return {
        ...prev,
        workflows: prev.workflows.map((w) =>
          w.name === next.workflow || w.agents.some((a) => a.name === next.name)
            ? { ...w, agents: w.agents.map((a) => (a.name === next.name ? next : a)) }
            : w,
        ),
      };
    });
  }, []);

  if (loading && !data) {
    return (
      <div className="space-y-3" aria-busy="true">
        <Skeleton className="h-16 w-full" />
        <Skeleton className="h-40 w-full" />
        <Skeleton className="h-40 w-full" />
      </div>
    );
  }

  if (error && !data) {
    return (
      <div className="space-y-2">
        <p role="alert" className="rounded-md border border-signal-halt/30 bg-signal-halt-soft/40 px-2.5 py-1.5 text-caption-sm text-signal-halt">
          {error}
        </p>
        <button
          type="button"
          onClick={() => void load()}
          className="rounded-sm px-1 py-0.5 text-caption-sm text-brand-green-700 hover:underline focus-visible:outline-none focus-visible:shadow-focus-green"
        >
          Retry
        </button>
      </div>
    );
  }

  if (!data) return null;

  const totalAgents = data.workflows.reduce((n, w) => n + w.agents.length, 0);

  return (
    <AgentConsoleContext.Provider value={ctxValue}>
    <div className="space-y-4">
      <GovernanceBanner governance={data.governance} />
      {/* Planner Master */}
      <section className="rounded-lg border border-border-subtle bg-surface-canvas p-3">
        <div className="flex flex-wrap items-center gap-1.5">
          <GitBranch size={15} strokeWidth={1.75} aria-hidden="true" className="shrink-0 text-brand-green-700" />
          <span className="text-body-sm font-medium text-text-primary">{data.master.label}</span>
          <ModelBadge model={data.master.model} />
          <span className="ml-auto text-caption-xs text-text-muted">
            {data.workflows.length} workflow{data.workflows.length === 1 ? '' : 's'} · {totalAgents} agent
            {totalAgents === 1 ? '' : 's'}
          </span>
        </div>
        {data.master.description ? (
          <p className="mt-1 text-caption-sm leading-relaxed text-text-secondary">{data.master.description}</p>
        ) : null}
        <SystemPrompt prompt={data.master.systemPrompt} label="Planner system prompt" />
      </section>

      {/* Workflows → Agents */}
      {data.workflows.length > 0 ? (
        data.workflows.map((workflow) => (
          <WorkflowSection
            key={workflow.name}
            workflow={workflow}
            availableModels={data.availableModels}
            onAgentChanged={onAgentChanged}
          />
        ))
      ) : (
        <p className="text-caption-sm text-text-muted">
          The backend did not report any workflows for this build.
        </p>
      )}

      {/* Phase 2 — unified catalog: assistant specialists + discovery + tribunal. */}
      <DefinitionSection
        title="Assistant specialists"
        icon={<Bot size={14} strokeWidth={1.75} aria-hidden="true" className="shrink-0 text-brand-green-700" />}
        defs={data.assistantSpecialists ?? []}
        tiers={data.tiers ?? TIERS}
      />
      <DefinitionSection
        title="Discovery stages"
        icon={<Layers size={14} strokeWidth={1.75} aria-hidden="true" className="shrink-0 text-brand-green-700" />}
        defs={data.discoveryStages ?? []}
        tiers={data.tiers ?? TIERS}
      />
      <DefinitionSection
        title="Discovery specialists"
        icon={<Layers size={14} strokeWidth={1.75} aria-hidden="true" className="shrink-0 text-brand-green-700" />}
        defs={data.discoverySpecialists ?? []}
        tiers={data.tiers ?? TIERS}
      />
      <DefinitionSection
        title="Tribunal board"
        icon={<GitBranch size={14} strokeWidth={1.75} aria-hidden="true" className="shrink-0 text-brand-green-700" />}
        defs={data.tribunalBoard ?? []}
        tiers={data.tiers ?? TIERS}
      />
    </div>
    </AgentConsoleContext.Provider>
  );
}
