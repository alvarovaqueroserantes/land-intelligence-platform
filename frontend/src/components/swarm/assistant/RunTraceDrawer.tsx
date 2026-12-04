'use client';

/**
 * RunTraceDrawer — the per-turn run trace (Phase 5).
 *
 * Opens from a "Trace" affordance on any assistant turn and shows, in order:
 * the agent timeline (each badged with its model), every tool_call → tool_result
 * grouped under the agent that ran it, the artifacts produced, and the
 * citations — for *that* turn. It reads the same `AssistantThreadMessage` the
 * chat renders, so it works live (folding SSE events) and on a resumed thread
 * (rebuilt from the stored `agentTrace` + `toolSteps`).
 *
 * A footer surfaces the session-wide LLM metrics (`GET /api/v1/assistant/
 * status` → `llm.totals` / `byProvider` / `byRole`) so the operator sees the
 * cost of the work without leaving the turn.
 */
import { useMemo, useState } from 'react';
import {
  Bot,
  FileText,
  Layers,
  ListTree,
  Network,
  Quote,
  Sparkles,
  Wrench,
} from 'lucide-react';
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetTitle,
  SheetTrigger,
} from '@/components/ui-v2/Sheet';
import { useAgentStatus } from '@/hooks/useAgentStatus';
import type {
  AssistantThreadMessage,
  AssistantToolStep,
} from '@/hooks/useAssistantChat';
import type { AgentStatus } from '@/lib/api/conversations';
import { cn } from '@/lib/utils';
import { SwarmTreePanel } from './SwarmTreePanel';

function fmtInt(n: number): string {
  return Math.round(n).toLocaleString('en-US');
}

function fmtUsd(n: number): string {
  if (n > 0 && n < 0.01) return `$${n.toFixed(4)}`;
  return `$${n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

function formatToolInput(input: Record<string, unknown>): string {
  return Object.entries(input)
    .filter(([, v]) => v != null && v !== '')
    .map(([k, v]) => `${k}=${typeof v === 'object' ? JSON.stringify(v) : String(v)}`)
    .join(', ');
}

/** Group consecutive tool steps under the agent that ran them. */
function groupSteps(
  steps: AssistantToolStep[],
): Array<{ agent: string | null; steps: AssistantToolStep[] }> {
  const groups: Array<{ agent: string | null; steps: AssistantToolStep[] }> = [];
  for (const step of steps) {
    const last = groups[groups.length - 1];
    if (last && last.agent === step.agent) last.steps.push(step);
    else groups.push({ agent: step.agent, steps: [step] });
  }
  return groups;
}

function AgentTimeline({ message }: { message: AssistantThreadMessage }) {
  if (message.agentOrder.length === 0) return null;
  return (
    <section>
      <p className="mb-1.5 flex items-center gap-1.5 text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
        <ListTree size={12} strokeWidth={1.5} aria-hidden="true" />
        Agents
      </p>
      <ol className="space-y-1 border-l border-border-subtle pl-3">
        {message.agentOrder.map((agentId, i) => {
          const info = message.agents[agentId];
          if (!info) return null;
          return (
            <li key={`${agentId}-${i}`} className="relative">
              <span aria-hidden="true" className="absolute -left-[15px] top-1.5 h-1.5 w-1.5 rounded-full bg-brand-green-500" />
              <span className="inline-flex flex-wrap items-center gap-1.5">
                <Bot size={11} strokeWidth={1.75} aria-hidden="true" className="text-brand-green-700" />
                <span className="text-caption-sm font-medium text-text-secondary">{info.label}</span>
                {info.model ? (
                  <span className="rounded-sm bg-brand-green-100 px-1.5 py-0.5 text-[10px] font-medium leading-none text-brand-green-700">
                    {info.model}
                  </span>
                ) : null}
              </span>
            </li>
          );
        })}
      </ol>
    </section>
  );
}

function ToolSteps({ message }: { message: AssistantThreadMessage }) {
  if (message.toolSteps.length === 0) return null;
  const groups = groupSteps(message.toolSteps);
  return (
    <section>
      <p className="mb-1.5 flex items-center gap-1.5 text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
        <Wrench size={12} strokeWidth={1.5} aria-hidden="true" />
        Tool calls
        <span className="tabular-nums-strict text-text-muted/70">({message.toolSteps.length})</span>
      </p>
      <div className="space-y-1.5 rounded-md border border-border-subtle bg-surface-canvas px-2 py-1.5">
        {groups.map((group, gi) => {
          const info = group.agent ? message.agents[group.agent] : null;
          return (
            <div key={`${group.agent ?? 'none'}-${gi}`}>
              {info ? (
                <p className="mb-0.5 inline-flex items-center gap-1 text-[10px] font-medium uppercase tracking-wide text-text-muted">
                  <Bot size={10} strokeWidth={1.75} aria-hidden="true" />
                  {info.label}
                </p>
              ) : null}
              <ul className={cn('space-y-1', info ? 'border-l border-border-subtle pl-2' : '')}>
                {group.steps.map((step, i) => {
                  const args = formatToolInput(step.input);
                  return (
                    <li key={`${step.tool}-${i}`} className="text-caption-xs">
                      <span className="flex items-start gap-1.5">
                        <Wrench size={11} strokeWidth={1.75} aria-hidden="true" className="mt-0.5 shrink-0 text-brand-green-700" />
                        <span className="min-w-0">
                          <span className="font-mono text-text-secondary">
                            {step.tool}
                            <span className="text-text-muted">({args})</span>
                          </span>
                          {step.summary ? (
                            <span className="mt-0.5 block border-l border-border-subtle pl-2 text-text-muted">{step.summary}</span>
                          ) : (
                            <span className="ml-1.5 inline-block h-1.5 w-1.5 rounded-full bg-brand-green-300 align-middle motion-safe:animate-pulse" aria-label="pending" />
                          )}
                        </span>
                      </span>
                    </li>
                  );
                })}
              </ul>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function Artifacts({ message }: { message: AssistantThreadMessage }) {
  if (message.artifacts.length === 0) return null;
  return (
    <section>
      <p className="mb-1.5 flex items-center gap-1.5 text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
        <Layers size={12} strokeWidth={1.5} aria-hidden="true" />
        Artifacts
        <span className="tabular-nums-strict text-text-muted/70">({message.artifacts.length})</span>
      </p>
      <ul className="flex flex-wrap gap-1.5">
        {message.artifacts.map((a, i) => (
          <li
            key={`${a.type}-${i}`}
            className="inline-flex items-center gap-1.5 rounded-sm border border-border-subtle bg-surface-canvas px-2 py-1 text-caption-xs text-text-secondary"
          >
            <span className="rounded-sm bg-brand-green-100 px-1 py-0.5 text-[10px] font-medium uppercase leading-none text-brand-green-700">
              {a.type}
            </span>
            <span className="max-w-[180px] truncate" title={a.title}>
              {a.title}
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}

function Citations({ message }: { message: AssistantThreadMessage }) {
  if (message.citations.length === 0) return null;
  return (
    <section>
      <p className="mb-1.5 flex items-center gap-1.5 text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
        <Quote size={12} strokeWidth={1.5} aria-hidden="true" />
        Citations
        <span className="tabular-nums-strict text-text-muted/70">({message.citations.length})</span>
      </p>
      <ul className="flex flex-wrap gap-1.5">
        {message.citations.map((c, i) => (
          <li
            key={`${c.type}-${c.id}-${i}`}
            className="inline-flex items-center gap-1 rounded-sm border border-border-subtle bg-surface-canvas px-2 py-1 text-caption-xs text-text-secondary"
          >
            {c.type === 'entity' ? (
              <Network size={10} strokeWidth={1.5} aria-hidden="true" className="text-brand-green-700" />
            ) : (
              <FileText size={10} strokeWidth={1.5} aria-hidden="true" className="text-text-muted" />
            )}
            <span className="max-w-[160px] truncate" title={c.label}>
              {c.label}
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}

function LlmFooter({ status }: { status: AgentStatus | null }) {
  if (!status) return null;
  const { totals, byRole } = status.llm;
  const roles = Object.entries(byRole);
  return (
    <div className="border-t border-border-subtle px-5 py-3">
      <p className="mb-1.5 text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
        Session LLM cost
      </p>
      <div className="grid grid-cols-3 gap-3 rounded-md border border-border-subtle bg-surface-canvas px-3 py-2">
        <div>
          <p className="text-caption-xs text-text-muted">Calls</p>
          <p className="text-body-sm font-semibold tabular-nums-strict text-text-primary">{fmtInt(totals.calls)}</p>
        </div>
        <div>
          <p className="text-caption-xs text-text-muted">Cost</p>
          <p className="text-body-sm font-semibold tabular-nums-strict text-text-primary">{fmtUsd(totals.costUsd)}</p>
        </div>
        <div>
          <p className="text-caption-xs text-text-muted">Tokens</p>
          <p className="text-body-sm font-semibold tabular-nums-strict text-text-primary">
            {fmtInt(totals.inputTokens + totals.outputTokens)}
          </p>
        </div>
      </div>
      {roles.length > 0 ? (
        <ul className="mt-1.5 flex flex-wrap gap-x-3 gap-y-1">
          {roles.map(([role, bucket]) => (
            <li key={role} className="text-caption-xs text-text-muted">
              <span className="text-text-secondary">{role}</span>{' '}
              <span className="tabular-nums-strict">{fmtInt(bucket.calls)} · {fmtUsd(bucket.costUsd)}</span>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

export interface RunTraceDrawerProps {
  message: AssistantThreadMessage;
  /** The turn's 1-based index in the thread, for the header. */
  turnNumber: number;
  trigger: React.ReactNode;
}

export function RunTraceDrawer({ message, turnNumber, trigger }: RunTraceDrawerProps) {
  // Local open state so the status hook only polls while the drawer is open.
  const [open, setOpen] = useState(false);
  const { data: status } = useAgentStatus({ enabled: open });

  const hasTrace = useMemo(
    () =>
      message.agentOrder.length > 0 ||
      message.toolSteps.length > 0 ||
      message.artifacts.length > 0 ||
      message.citations.length > 0,
    [message],
  );

  return (
    <Sheet open={open} onOpenChange={setOpen}>
      <SheetTrigger asChild>{trigger}</SheetTrigger>
      <SheetContent position="right" size="lg" showClose className="w-full max-w-[520px] bg-surface-sheet p-0 sm:w-[90vw]" aria-label="Run trace">
        <div className="flex h-full flex-col">
          <header className="shrink-0 border-b border-border-subtle px-5 py-4 pr-12">
            <SheetTitle className="mt-0 flex items-center gap-2 font-serif text-[18px] font-medium leading-tight tracking-tight text-text-primary">
              <Sparkles size={16} strokeWidth={1.5} aria-hidden="true" className="text-brand-green-700" />
              Run trace · turn {turnNumber}
            </SheetTitle>
            <SheetDescription className="mt-0.5 text-caption-sm text-text-secondary">
              The agents, tool calls, artifacts, and sources behind this answer.
            </SheetDescription>
          </header>

          <div className="min-h-0 flex-1 space-y-4 overflow-y-auto px-5 py-4">
            {hasTrace ? (
              <>
                {/* Swarm mode: the compact planner → agents → subagents → tools
                    tree (rebuilt from the stored plan + boundaries + steps). It
                    subsumes the flat agent + tool sections, which still render
                    for stored non-swarm turns. */}
                {message.swarm ? (
                  <SwarmTreePanel tree={message.swarm} compact />
                ) : (
                  <>
                    <AgentTimeline message={message} />
                    <ToolSteps message={message} />
                  </>
                )}
                <Artifacts message={message} />
                <Citations message={message} />
              </>
            ) : (
              <p className="text-caption-sm text-text-muted">
                This turn answered directly — no tools, agents, or sources were used.
              </p>
            )}
          </div>

          <LlmFooter status={status} />
        </div>
      </SheetContent>
    </Sheet>
  );
}
