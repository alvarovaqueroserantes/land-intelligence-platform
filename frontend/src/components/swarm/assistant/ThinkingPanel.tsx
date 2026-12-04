'use client';

/**
 * ThinkingPanel — the ChatGPT/Claude-style "thinking" display for an assistant
 * turn. The *narrative* reasoning view (a running transcript), complementary to
 * the structured `SwarmTreePanel`.
 *
 * While the turn is reasoning (no answer tokens yet) it streams the lead plan
 * strategy + each agent rationale + each subagent objective + every `thought`
 * line, auto-scrolling, with a subtle "Thinking…" shimmer. When the first answer
 * token arrives (or the turn ends) it collapses to a one-line summary —
 * "Thought for Ns · N agents · N steps" — that the user can click to re-expand,
 * exactly like ChatGPT/Claude's collapsible chain-of-thought.
 *
 * For a stored (resumed) turn the entries are reconstructed from the persisted
 * agentTrace, `thinkingEndedAt` is set, so it renders collapsed by default.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { Bot, Brain, ChevronRight, GitBranch, Lightbulb, Loader2 } from 'lucide-react';
import type { AssistantThreadMessage } from '@/hooks/useAssistantChat';
import type { ThinkingEntry, ThinkingKind } from '@/lib/swarm/thinking';
import { summarizeThinking } from '@/lib/swarm/thinking';
import { cn } from '@/lib/utils';

const KIND_ICON: Record<ThinkingKind, typeof Brain> = {
  strategy: GitBranch,
  agent: Bot,
  subagent: ChevronRight,
  thought: Lightbulb,
};

/** Build the collapsed-summary copy: "Thought for 4s · 3 agents · 6 steps". */
function summaryLabel(
  seconds: number | null,
  agents: number,
  steps: number,
): string {
  const parts: string[] = [];
  parts.push(seconds != null && seconds > 0 ? `Thought for ${seconds}s` : 'Thought process');
  if (agents > 0) parts.push(`${agents} agent${agents === 1 ? '' : 's'}`);
  if (steps > 0) parts.push(`${steps} step${steps === 1 ? '' : 's'}`);
  return parts.join(' · ');
}

function ThinkingLine({ entry }: { entry: ThinkingEntry }) {
  const Icon = KIND_ICON[entry.kind];
  return (
    <li className="flex items-start gap-1.5 text-caption-sm leading-snug">
      <Icon
        size={12}
        strokeWidth={1.75}
        aria-hidden="true"
        className="mt-0.5 shrink-0 text-brand-green-700"
      />
      <span className="min-w-0 text-text-secondary">
        {entry.agentLabel ? (
          <span className="mr-1 font-medium text-text-primary">{entry.agentLabel}</span>
        ) : null}
        {entry.text}
      </span>
    </li>
  );
}

export interface ThinkingPanelProps {
  message: AssistantThreadMessage;
  className?: string;
}

/**
 * Renders the reasoning panel for one assistant turn. Returns null when the turn
 * produced no reasoning (a direct answer) — nothing to narrate.
 */
export function ThinkingPanel({ message, className }: ThinkingPanelProps) {
  const { thinking, streaming, thinkingStartedAt, thinkingEndedAt } = message;

  // Live = still reasoning (no answer tokens yet). Once the first token lands,
  // thinkingEndedAt is stamped and the panel collapses by default.
  const live = streaming && thinkingEndedAt == null;

  // Default expanded while live; collapsed once done (user can re-expand).
  const [expanded, setExpanded] = useState(live);
  // Follow the live → done transition: collapse on first token, but never
  // override an explicit user toggle while still live.
  const wasLive = useRef(live);
  useEffect(() => {
    if (wasLive.current && !live) setExpanded(false);
    if (!wasLive.current && live) setExpanded(true);
    wasLive.current = live;
  }, [live]);

  const scrollRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    if (live && expanded && scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [thinking, live, expanded]);

  const summary = useMemo(() => {
    const elapsed =
      thinkingEndedAt != null && thinkingStartedAt > 0
        ? (thinkingEndedAt - thinkingStartedAt) / 1000
        : null;
    const agentCount = Object.keys(message.agents).length;
    return summarizeThinking(thinking, message.toolSteps, agentCount, elapsed);
  }, [thinking, thinkingEndedAt, thinkingStartedAt, message.agents, message.toolSteps]);

  if (thinking.length === 0) return null;

  return (
    <section
      className={cn(
        'overflow-hidden rounded-md border border-border-subtle bg-surface-canvas',
        className,
      )}
      aria-label="Assistant reasoning"
    >
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        aria-expanded={expanded}
        className={cn(
          'flex w-full items-center gap-1.5 px-2.5 py-1.5 text-left transition-colors duration-micro',
          'hover:bg-stone-100/60 focus-visible:outline-none focus-visible:shadow-focus-green',
        )}
      >
        {live ? (
          <Loader2
            size={13}
            strokeWidth={2}
            aria-hidden="true"
            className="shrink-0 animate-spin text-brand-green-700 motion-reduce:animate-none"
          />
        ) : (
          <Brain size={13} strokeWidth={1.75} aria-hidden="true" className="shrink-0 text-brand-green-700" />
        )}
        <span
          className={cn(
            'text-caption-sm font-medium',
            live ? 'text-brand-green-700 motion-safe:animate-pulse' : 'text-text-secondary',
          )}
        >
          {live ? 'Thinking…' : summaryLabel(summary.seconds, summary.agents, summary.steps)}
        </span>
        <ChevronRight
          size={13}
          strokeWidth={2}
          aria-hidden="true"
          className={cn(
            'ml-auto shrink-0 text-text-muted transition-transform duration-micro',
            expanded ? 'rotate-90' : '',
          )}
        />
      </button>

      {expanded ? (
        <div
          ref={scrollRef}
          className={cn(
            'border-t border-border-subtle px-2.5 py-2',
            live ? 'max-h-44 overflow-y-auto' : '',
          )}
        >
          <ul className="space-y-1" aria-live={live ? 'polite' : undefined}>
            {thinking.map((entry, i) => (
              <ThinkingLine key={`${entry.kind}-${i}`} entry={entry} />
            ))}
          </ul>
        </div>
      ) : null}
    </section>
  );
}
