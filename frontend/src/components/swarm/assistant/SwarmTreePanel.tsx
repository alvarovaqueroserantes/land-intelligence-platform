'use client';

/**
 * SwarmTreePanel — the live "Planner Master → workflows → steps → tools" view.
 *
 * Rendered inside an assistant turn whenever it streamed a hierarchical `plan`
 * (swarm mode). Shows the planner strategy, then a lane per workflow (label +
 * rationale), and under each its steps — one agent working one objective, badged
 * with its model (prettyModelId) + complexity tag, lighting up running → done as
 * `step_start`/`step_result` arrive, with the tool calls each step made AND the
 * step's result summary shown once it completes. It reads the same `SwarmTree`
 * the hook folds live and the RunTraceDrawer rebuilds from a stored turn, so the
 * live and resumed views match.
 *
 * Compact mode (used inside the run-trace drawer) drops the workflow rationale to
 * fit the narrower sheet.
 */
import { Bot, GitBranch, ListTree, Loader2, Workflow, Wrench } from 'lucide-react';
import { prettyModelId } from '@/lib/api/assistant';
import type {
  SwarmNodeState,
  SwarmStep,
  SwarmToolStep,
  SwarmTree,
  SwarmWorkflowNode,
} from '@/lib/swarm/swarmTree';
import { cn } from '@/lib/utils';

function formatToolInput(input: Record<string, unknown>): string {
  return Object.entries(input)
    .filter(([, v]) => v != null && v !== '')
    .map(([k, v]) => `${k}=${typeof v === 'object' ? JSON.stringify(v) : String(v)}`)
    .join(', ');
}

/** A small running/done/pending dot — color + motion carry state, label is for SR. */
function StateDot({ state }: { state: SwarmNodeState }) {
  if (state === 'running') {
    return (
      <Loader2
        size={11}
        strokeWidth={2}
        aria-label="running"
        className="shrink-0 animate-spin text-brand-green-700 motion-reduce:animate-none"
      />
    );
  }
  return (
    <span
      aria-label={state === 'done' ? 'done' : 'pending'}
      className={cn(
        'inline-block h-2 w-2 shrink-0 rounded-full',
        state === 'done' ? 'bg-brand-green-500' : 'border border-border-strong bg-transparent',
      )}
    />
  );
}

/** A model id/label badge — `prettyModelId` if it looks like an id, else verbatim. */
function ModelBadge({ model }: { model: string }) {
  if (!model) return null;
  // step_start sends a human label (`DeepSeek (deepseek-v4-pro)`); the plan sends
  // a bare id. Only prettify the bare-id form (no parentheses / spaces).
  const display = /[()\s]/.test(model) ? model : prettyModelId(model);
  return (
    <span
      className="rounded-sm bg-brand-green-100 px-1.5 py-0.5 text-[10px] font-medium leading-none text-brand-green-700"
      title={model}
    >
      {display}
    </span>
  );
}

function ToolStepLine({ step }: { step: SwarmToolStep }) {
  const args = formatToolInput(step.input);
  return (
    <li className="text-caption-xs">
      <span className="flex items-start gap-1.5">
        <Wrench size={11} strokeWidth={1.75} aria-hidden="true" className="mt-0.5 shrink-0 text-brand-green-700" />
        <span className="min-w-0">
          <span className="font-mono text-text-secondary">
            {step.tool}
            {args ? <span className="text-text-muted">({args})</span> : '()'}
          </span>
          {step.summary ? (
            <span className="mt-0.5 block border-l border-border-subtle pl-2 text-text-muted">
              {step.summary}
            </span>
          ) : (
            <span
              aria-label="pending"
              className="ml-1.5 inline-block h-1.5 w-1.5 rounded-full bg-brand-green-300 align-middle motion-safe:animate-pulse"
            />
          )}
        </span>
      </span>
    </li>
  );
}

function StepRow({ step }: { step: SwarmStep }) {
  return (
    <li className="relative pl-3">
      <span
        aria-hidden="true"
        className="absolute -left-[1px] top-2 h-2 w-2 -translate-x-1/2 rounded-full bg-surface-sheet"
      />
      <div className="flex flex-wrap items-center gap-1.5">
        <StateDot state={step.state} />
        <Bot size={11} strokeWidth={1.75} aria-hidden="true" className="shrink-0 text-brand-green-700" />
        <span
          className={cn(
            'text-caption-sm font-medium',
            step.state === 'pending' ? 'text-text-muted' : 'text-text-secondary',
          )}
        >
          {step.label}
        </span>
        <ModelBadge model={step.model} />
        {step.complexity === 'high' ? (
          <span
            className="rounded-sm border border-signal-conditional/40 bg-signal-conditional-soft px-1 py-0.5 text-[10px] font-medium uppercase leading-none text-stone-900"
            title="High-complexity step — routed to a stronger model"
          >
            high
          </span>
        ) : (
          <span
            className="rounded-sm border border-border-subtle px-1 py-0.5 text-[10px] font-medium uppercase leading-none text-text-muted"
            title="Normal-complexity step"
          >
            normal
          </span>
        )}
      </div>

      {step.objective ? (
        <p
          className={cn(
            'mt-0.5 text-caption-sm leading-snug',
            step.state === 'pending' ? 'text-text-muted' : 'text-text-secondary',
          )}
        >
          {step.objective}
        </p>
      ) : null}

      {step.toolSteps.length > 0 ? (
        <ul className="ml-[7px] mt-1 space-y-1 border-l border-border-subtle pl-2.5">
          {step.toolSteps.map((tool, i) => (
            <ToolStepLine key={`${tool.tool}-${i}`} step={tool} />
          ))}
        </ul>
      ) : null}

      {/* The step's result — shown under the step once it completes. */}
      {step.result ? (
        <p className="ml-[7px] mt-1 flex items-start gap-1.5 border-l-2 border-brand-green-300 pl-2 text-caption-xs leading-relaxed text-text-secondary">
          <ListTree size={11} strokeWidth={1.75} aria-hidden="true" className="mt-0.5 shrink-0 text-brand-green-700" />
          <span className="min-w-0">{step.result}</span>
        </p>
      ) : null}
    </li>
  );
}

function WorkflowCard({ workflow, compact }: { workflow: SwarmWorkflowNode; compact: boolean }) {
  return (
    <li className="rounded-md border border-border-subtle bg-surface-sheet px-2.5 py-2">
      <div className="flex items-center gap-1.5">
        <StateDot state={workflow.state} />
        <Workflow size={12} strokeWidth={1.75} aria-hidden="true" className="shrink-0 text-brand-green-700" />
        <span className="text-caption-sm font-medium text-text-primary">{workflow.label}</span>
        <span className="ml-auto text-caption-xs text-text-muted">
          {workflow.steps.length} step{workflow.steps.length === 1 ? '' : 's'}
        </span>
      </div>

      {!compact && workflow.rationale ? (
        <p className="mt-1 text-caption-xs leading-relaxed text-text-muted">{workflow.rationale}</p>
      ) : null}

      {workflow.steps.length > 0 ? (
        <ul className="ml-[5px] mt-1.5 space-y-2 border-l border-border-subtle">
          {workflow.steps.map((step) => (
            <StepRow key={step.id} step={step} />
          ))}
        </ul>
      ) : null}
    </li>
  );
}

export interface SwarmTreePanelProps {
  tree: SwarmTree;
  /** Compact rendering for the narrow run-trace drawer. Default: false. */
  compact?: boolean;
  className?: string;
}

export function SwarmTreePanel({ tree, compact = false, className }: SwarmTreePanelProps) {
  if (tree.workflows.length === 0) return null;
  const stepCount = tree.workflows.reduce((n, w) => n + w.steps.length, 0);
  const running = tree.workflows.some(
    (w) => w.state === 'running' || w.steps.some((s) => s.state === 'running'),
  );

  return (
    <section
      className={cn(
        'rounded-md border border-border-subtle bg-surface-canvas px-2.5 py-2',
        className,
      )}
      aria-label="Swarm plan and live workflow tree"
    >
      <div className="mb-1.5 flex items-center gap-1.5">
        <GitBranch size={13} strokeWidth={1.75} aria-hidden="true" className="shrink-0 text-brand-green-700" />
        <span className="text-caption-sm font-medium text-text-primary">Planner Master</span>
        <span className="text-caption-xs text-text-muted">
          · {tree.workflows.length} workflow{tree.workflows.length === 1 ? '' : 's'} · {stepCount} step
          {stepCount === 1 ? '' : 's'}
        </span>
        {running ? (
          <span className="ml-auto inline-flex items-center gap-1 text-caption-xs text-brand-green-700" aria-live="polite">
            <Loader2 size={11} strokeWidth={2} aria-hidden="true" className="animate-spin motion-reduce:animate-none" />
            working
          </span>
        ) : (
          <span className="ml-auto inline-flex items-center gap-1 text-caption-xs text-text-muted">
            <ListTree size={11} strokeWidth={1.5} aria-hidden="true" />
            complete
          </span>
        )}
      </div>

      {tree.strategy ? (
        <p className="mb-2 border-l-2 border-brand-green-300 pl-2 text-caption-sm leading-relaxed text-text-secondary">
          {tree.strategy}
        </p>
      ) : null}

      <ul className="space-y-1.5">
        {tree.workflows.map((workflow) => (
          <WorkflowCard key={workflow.workflow} workflow={workflow} compact={compact} />
        ))}
      </ul>
    </section>
  );
}
