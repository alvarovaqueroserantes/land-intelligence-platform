'use client';

/**
 * Agent Inspector → Per-turn agent trace (detail pane).
 *
 * Loads the selected conversation's full thread (`GET /api/v1/assistant/
 * conversations/{id}`) and renders a clean, collapsible trace viewer — a mini
 * LangSmith in the brand style. Each turn is a row; every assistant turn is
 * expandable into:
 *   • Agent timeline — the stored `agent_start`/`agent_end` boundaries, each
 *     badged with its label + model.
 *   • Tool calls — `toolSteps` (tool name + summarized input + observation),
 *     grouped under the agent that ran them when stamped.
 *   • Artifacts — title + type per artifact the turn produced.
 *   • Citations — the entity/passage sources the answer grounded in.
 *
 * Pure render over normalized data; no streaming. Loading shows a spinner; a
 * fetch error surfaces inline.
 */
import { useEffect, useMemo, useState } from 'react';
import {
  Bot,
  ChevronRight,
  FileText,
  Layers,
  ListTree,
  Network,
  Quote,
  Sparkles,
  User,
  Wrench,
} from 'lucide-react';
import { EmptyState } from '@/components/ui-v2/EmptyState';
import {
  getConversation,
  type Conversation,
  type ConversationAgentEvent,
  type Turn,
  type TurnToolStep,
} from '@/lib/api/conversations';
import { toErrorMessage } from '@/lib/api/errors';
import { cn } from '@/lib/utils';

/* -------------------------------------------------------------------------- */
/* Agent timeline                                                             */
/* -------------------------------------------------------------------------- */

/** Collapse the raw start/end stream into labeled agent segments. */
function agentSegments(
  trace: ConversationAgentEvent[],
): Array<{ agent: string; label: string; model: string }> {
  const out: Array<{ agent: string; label: string; model: string }> = [];
  for (const event of trace) {
    if (event.type === 'agent_start') {
      out.push({ agent: event.agent, label: event.label, model: event.model });
    }
  }
  return out;
}

function AgentTimeline({ trace }: { trace: ConversationAgentEvent[] }) {
  const segments = agentSegments(trace);
  if (segments.length === 0) return null;
  return (
    <div>
      <p className="mb-1 flex items-center gap-1.5 text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
        <ListTree size={12} strokeWidth={1.5} aria-hidden="true" />
        Agent timeline
      </p>
      <ol className="space-y-1 border-l border-border-subtle pl-3">
        {segments.map((seg, i) => (
          <li key={`${seg.agent}-${i}`} className="relative">
            <span
              aria-hidden="true"
              className="absolute -left-[15px] top-1.5 h-1.5 w-1.5 rounded-full bg-brand-green-500"
            />
            <span className="inline-flex flex-wrap items-center gap-1.5">
              <Bot size={11} strokeWidth={1.75} aria-hidden="true" className="text-brand-green-700" />
              <span className="text-caption-sm font-medium text-text-secondary">{seg.label}</span>
              {seg.model ? (
                <span className="rounded-sm bg-brand-green-100 px-1.5 py-0.5 text-[10px] font-medium leading-none text-brand-green-700">
                  {seg.model}
                </span>
              ) : null}
            </span>
          </li>
        ))}
      </ol>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Tool steps                                                                 */
/* -------------------------------------------------------------------------- */

function formatToolInput(input: Record<string, unknown>): string {
  return Object.entries(input)
    .filter(([, v]) => v != null && v !== '')
    .map(([k, v]) => `${k}=${typeof v === 'object' ? JSON.stringify(v) : String(v)}`)
    .join(', ');
}

function ToolStepItem({ step }: { step: TurnToolStep }) {
  const args = formatToolInput(step.input);
  return (
    <li className="text-caption-xs">
      <span className="flex items-start gap-1.5">
        <Wrench
          size={11}
          strokeWidth={1.75}
          aria-hidden="true"
          className="mt-0.5 shrink-0 text-brand-green-700"
        />
        <span className="min-w-0">
          <span className="font-mono text-text-secondary">
            {step.tool}
            <span className="text-text-muted">({args})</span>
          </span>
          {step.summary ? (
            <span className="mt-0.5 block border-l border-border-subtle pl-2 text-text-muted">
              {step.summary}
            </span>
          ) : null}
        </span>
      </span>
    </li>
  );
}

/** Group consecutive tool steps under the agent that ran them (when stamped). */
function groupSteps(
  steps: TurnToolStep[],
): Array<{ agent: string | null; steps: TurnToolStep[] }> {
  const groups: Array<{ agent: string | null; steps: TurnToolStep[] }> = [];
  for (const step of steps) {
    const last = groups[groups.length - 1];
    if (last && last.agent === step.agent) last.steps.push(step);
    else groups.push({ agent: step.agent, steps: [step] });
  }
  return groups;
}

function ToolSteps({ steps }: { steps: TurnToolStep[] }) {
  if (steps.length === 0) return null;
  const groups = groupSteps(steps);
  return (
    <div>
      <p className="mb-1 flex items-center gap-1.5 text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
        <Wrench size={12} strokeWidth={1.5} aria-hidden="true" />
        Tool calls
        <span className="tabular-nums-strict text-text-muted/70">({steps.length})</span>
      </p>
      <div className="space-y-1.5 rounded-md border border-border-subtle bg-surface-canvas px-2 py-1.5">
        {groups.map((group, gi) => (
          <div key={`${group.agent ?? 'none'}-${gi}`}>
            {group.agent ? (
              <p className="mb-0.5 inline-flex items-center gap-1 text-[10px] font-medium uppercase tracking-wide text-text-muted">
                <Bot size={10} strokeWidth={1.75} aria-hidden="true" />
                {group.agent}
              </p>
            ) : null}
            <ul className={cn('space-y-1', group.agent ? 'border-l border-border-subtle pl-2' : '')}>
              {group.steps.map((step, i) => (
                <ToolStepItem key={`${step.tool}-${i}`} step={step} />
              ))}
            </ul>
          </div>
        ))}
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Artifacts + citations                                                      */
/* -------------------------------------------------------------------------- */

function TurnArtifacts({ turn }: { turn: Turn }) {
  if (turn.artifacts.length === 0) return null;
  return (
    <div>
      <p className="mb-1 flex items-center gap-1.5 text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
        <Layers size={12} strokeWidth={1.5} aria-hidden="true" />
        Artifacts
        <span className="tabular-nums-strict text-text-muted/70">({turn.artifacts.length})</span>
      </p>
      <ul className="flex flex-wrap gap-1.5">
        {turn.artifacts.map((a, i) => (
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
    </div>
  );
}

function TurnCitations({ turn }: { turn: Turn }) {
  if (turn.citations.length === 0) return null;
  return (
    <div>
      <p className="mb-1 flex items-center gap-1.5 text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
        <Quote size={12} strokeWidth={1.5} aria-hidden="true" />
        Citations
        <span className="tabular-nums-strict text-text-muted/70">({turn.citations.length})</span>
      </p>
      <ul className="flex flex-wrap gap-1.5">
        {turn.citations.map((c, i) => (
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
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Turn row                                                                   */
/* -------------------------------------------------------------------------- */

function TurnRow({ turn, index }: { turn: Turn; index: number }) {
  const isUser = turn.role === 'user';
  // Assistant turns carry the trace detail; expand them by default so the
  // operator sees the work immediately. User turns are a single content line.
  const [open, setOpen] = useState(!isUser);
  const hasDetail =
    !isUser &&
    (turn.agentTrace.length > 0 ||
      turn.toolSteps.length > 0 ||
      turn.artifacts.length > 0 ||
      turn.citations.length > 0);

  const preview = turn.content.trim() || (isUser ? '(empty)' : '(no answer text)');

  return (
    <li className="rounded-lg border border-border-subtle bg-surface-sheet">
      <button
        type="button"
        onClick={() => hasDetail && setOpen((v) => !v)}
        aria-expanded={hasDetail ? open : undefined}
        className={cn(
          'flex w-full items-start gap-2 rounded-lg px-3 py-2.5 text-left transition-colors duration-micro',
          'focus-visible:outline-none focus-visible:shadow-focus-green',
          hasDetail ? 'hover:bg-stone-100/60' : 'cursor-default',
        )}
      >
        {hasDetail ? (
          <ChevronRight
            size={14}
            strokeWidth={2}
            aria-hidden="true"
            className={cn(
              'mt-0.5 shrink-0 text-text-muted transition-transform duration-micro',
              open ? 'rotate-90' : '',
            )}
          />
        ) : (
          <span aria-hidden="true" className="mt-0.5 w-3.5 shrink-0" />
        )}
        <span
          aria-hidden="true"
          className={cn(
            'mt-0.5 grid h-5 w-5 shrink-0 place-items-center rounded-full',
            isUser ? 'bg-stone-200 text-text-secondary' : 'bg-brand-green-100 text-brand-green-700',
          )}
        >
          {isUser ? <User size={11} strokeWidth={1.75} /> : <Sparkles size={11} strokeWidth={1.75} />}
        </span>
        <span className="min-w-0 flex-1">
          <span className="flex items-center gap-2">
            <span className="text-caption-xs font-medium uppercase tracking-wide text-text-muted">
              {isUser ? 'User' : 'Assistant'} · turn {index + 1}
            </span>
            {hasDetail ? (
              <span className="text-caption-xs tabular-nums-strict text-text-muted/70">
                {turn.agentTrace.length > 0 ? `${agentSegments(turn.agentTrace).length} agents · ` : ''}
                {turn.toolSteps.length} tools
              </span>
            ) : null}
          </span>
          <span className="mt-0.5 line-clamp-2 block text-caption-sm text-text-secondary">
            {preview}
          </span>
        </span>
      </button>

      {open && hasDetail ? (
        <div className="space-y-3 border-t border-border-subtle px-3 py-3 pl-[44px]">
          <AgentTimeline trace={turn.agentTrace} />
          <ToolSteps steps={turn.toolSteps} />
          <TurnArtifacts turn={turn} />
          <TurnCitations turn={turn} />
        </div>
      ) : null}
    </li>
  );
}

/* -------------------------------------------------------------------------- */
/* Pane                                                                       */
/* -------------------------------------------------------------------------- */

export interface InspectorTraceProps {
  conversationId: string | null;
}

export function InspectorTrace({ conversationId }: InspectorTraceProps) {
  const [conversation, setConversation] = useState<Conversation | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!conversationId) {
      setConversation(null);
      setError(null);
      return;
    }
    let active = true;
    setLoading(true);
    setError(null);
    getConversation(conversationId)
      .then((c) => {
        if (active) setConversation(c);
      })
      .catch((err: unknown) => {
        if (active) {
          setConversation(null);
          setError(toErrorMessage(err, 'Could not load the conversation'));
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [conversationId]);

  const turns = useMemo(() => conversation?.messages ?? [], [conversation]);

  if (!conversationId) {
    return (
      <EmptyState
        icon={<ListTree size={40} strokeWidth={1} />}
        title="Select a conversation"
        description="Pick a stored conversation to inspect each turn's agent plan, tool calls, artifacts, and citations."
        tone="neutral"
        className="h-full border-none bg-transparent"
      />
    );
  }

  if (loading) {
    return (
      <div className="grid h-full place-items-center">
        <span className="inline-flex items-center gap-2 text-caption-sm text-text-muted">
          <span
            aria-hidden="true"
            className="inline-block h-4 w-4 animate-spin rounded-full border-2 border-brand-green-300 border-r-transparent"
          />
          Loading trace…
        </span>
      </div>
    );
  }

  if (error) {
    return (
      <p
        role="alert"
        className="rounded-md border border-signal-halt/30 bg-signal-halt-soft/40 px-3 py-2 text-caption-sm text-signal-halt"
      >
        {error}
      </p>
    );
  }

  if (turns.length === 0) {
    return (
      <EmptyState
        icon={<ListTree size={40} strokeWidth={1} />}
        title="No turns in this conversation"
        description="This stored conversation has no messages yet."
        tone="neutral"
        className="h-full border-none bg-transparent"
      />
    );
  }

  return (
    <div className="space-y-3">
      {conversation ? (
        <div className="flex items-center justify-between gap-2">
          <p className="truncate text-body-sm font-medium text-text-primary" title={conversation.title}>
            {conversation.title}
          </p>
          <span className="shrink-0 text-caption-xs tabular-nums-strict text-text-muted">
            {turns.length} turns
          </span>
        </div>
      ) : null}
      <ul className="space-y-2">
        {turns.map((turn, i) => (
          <TurnRow key={i} turn={turn} index={i} />
        ))}
      </ul>
    </div>
  );
}
