'use client';

/**
 * /swarm → "Assistant" tab.
 *
 * A persistent, multi-agent conversational surface over the platform + cross-run
 * Knowledge Graph. Layout is a conversation sidebar (resumable threads with
 * search / rename / pin / delete) + the chat column. The active conversation id
 * lives in the URL (`?c=<id>`) so a reload resumes the thread.
 *
 * The chat streams the agent's work as one SSE turn via `useAssistantChat`: a
 * quiet tool-step timeline grouped under the specialist that ran each step (a
 * model badge per group), artifact cards (chart → CSS bars/line SVG, graph →
 * the shared `<KgForceGraph/>`, report → markdown with copy; future artifact
 * types are ignored gracefully until PR4 renders them), the markdown answer, and
 * a row of citation chips.
 *
 * Composer: a textarea (Enter sends, Shift+Enter newlines), a provider toggle
 * (Claude · DeepSeek · Auto, recommended), and suggested-prompt chips on an
 * empty thread. Entity citations deep-link to the Graph tab (`?tab=graph`);
 * passage citations are non-navigational labels.
 */
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
} from 'react';
import { useQueryState } from 'nuqs';
import {
  Bot,
  ChevronRight,
  Copy,
  FileDown,
  FileText,
  Gauge,
  ListTree,
  MessagesSquare,
  Network,
  Send,
  Sparkles,
  Square,
  Wrench,
} from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { Button } from '@/components/ui-v2/Button';
import { Card } from '@/components/ui-v2/Card';
import { Chip } from '@/components/ui-v2/Chip';
import { EmptyState } from '@/components/ui-v2/EmptyState';
import { IconButton } from '@/components/ui-v2/IconButton';
import {
  Sheet,
  SheetContent,
  SheetTrigger,
} from '@/components/ui-v2/Sheet';
import {
  useAssistantChat,
  type AssistantThreadMessage,
  type AssistantToolStep,
} from '@/hooks/useAssistantChat';
import {
  ASSISTANT_PROVIDER_LABEL,
  ASSISTANT_PROVIDERS,
  type AssistantArtifact,
  type AssistantCitation,
  type AssistantProvider,
  type ChartArtifact,
  type CodeArtifact,
  type GraphArtifact,
  type ImageArtifact,
  type MapArtifact,
  type ReportArtifact,
  type TableArtifact,
} from '@/lib/api/assistant';
import { useTurnPersistence } from '@/hooks/useTurnPersistence';
import { AgentInspector } from './assistant/AgentInspector';
import { ConversationSidebar } from './assistant/ConversationSidebar';
import { SwarmTreePanel } from './assistant/SwarmTreePanel';
import { ThinkingPanel } from './assistant/ThinkingPanel';
import { PersistenceIndicator } from './assistant/PersistenceIndicator';
import { MapArtifactCard } from './assistant/MapArtifactCard';
import { TableArtifactCard } from './assistant/TableArtifactCard';
import { CodeArtifactCard } from './assistant/CodeArtifactCard';
import { ImageArtifactCard } from './assistant/ImageArtifactCard';
import { InteractiveArtifact } from './assistant/InteractiveArtifact';
import { RunTraceDrawer } from './assistant/RunTraceDrawer';

/** Spec 11: theme-aware CSS custom property reader (SSR-safe). */
function cssProp(name: string, fallback: string): string {
  if (typeof window === 'undefined') return fallback;
  return window.getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}
import { KgForceGraph } from './KgForceGraph';
import type { ArtifactProvenanceHint } from '@/lib/api/assistant';
import {
  exportConversationMarkdown,
  exportConversationPdf,
  type ConversationExportMessage,
} from '@/lib/swarm/exportConversation';
import { cn } from '@/lib/utils';

const PROSE_CLASS = cn(
  'prose prose-stone prose-sm max-w-none',
  'prose-headings:font-semibold prose-headings:text-text-primary',
  'prose-p:text-text-secondary prose-p:leading-relaxed',
  'prose-strong:text-text-primary',
  'prose-a:text-brand-green-700',
  'prose-code:rounded prose-code:bg-stone-100 prose-code:px-1 prose-code:text-brand-green-700',
  'prose-ul:text-text-secondary prose-ol:text-text-secondary prose-li:my-0.5',
  'prose-table:text-text-secondary',
);

const SUGGESTED_PROMPTS = [
  'Which regions have the most catalyst-anchored vacant land?',
  'Show the owner network for the top parcels',
  'List rezoning candidates near new data centers',
  'Cheapest industrial plots within 5 min of a motorway',
] as const;

/** Spec 8: generate 2-3 contextual follow-up prompts from the last answer. */
function generateFollowUps(lastContent: string): string[] {
  const hasGraph = /graph|network|owner|relation|connect/i.test(lastContent);
  const hasList = /list|parcel|plot|candidate|site/i.test(lastContent);
  const hasValuation = /price|value|gdv|cost|$/i.test(lastContent);
  const suggestions: string[] = [];
  if (hasGraph) suggestions.push('Show me the subgraph for the top entity');
  if (hasList) suggestions.push('Export this list as a report');
  if (hasValuation) suggestions.push('Which of these has the best investment score?');
  suggestions.push('Tell me more about the methodology');
  suggestions.push('Summarize the key findings in 3 bullet points');
  return suggestions.slice(0, 3);
}

function FollowUpChips({
  messages,
  onSend,
}: {
  messages: AssistantThreadMessage[];
  onSend: (text: string) => void;
}) {
  const lastAssistant = [...messages].reverse().find((m) => m.role === 'assistant');
  if (!lastAssistant) return null;
  const content = typeof lastAssistant.content === 'string' ? lastAssistant.content : '';
  if (!content.trim()) return null;
  const suggestions = generateFollowUps(content);
  return (
    <div className="flex flex-wrap gap-1.5 border-t border-border-subtle px-4 py-2">
      <span className="text-caption-xs text-text-muted self-center mr-1">Follow up:</span>
      {suggestions.map((s) => (
        <Chip key={s} interactive size="sm" variant="neutral" onClick={() => onSend(s)}>
          {s}
        </Chip>
      ))}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Tool-step timeline (agent-grouped)                                         */
/* -------------------------------------------------------------------------- */

function formatToolInput(input: Record<string, unknown>): string {
  const parts = Object.entries(input)
    .filter(([, v]) => v != null && v !== '')
    .map(([k, v]) => `${k}=${typeof v === 'object' ? JSON.stringify(v) : String(v)}`);
  return parts.join(', ');
}

function ToolStepRow({ step }: { step: AssistantToolStep }) {
  const [open, setOpen] = useState(false);
  const args = formatToolInput(step.input);
  const hasDetail = !!step.summary || args.length > 0;

  return (
    <li className="text-caption-sm">
      <button
        type="button"
        onClick={() => hasDetail && setOpen((v) => !v)}
        aria-expanded={hasDetail ? open : undefined}
        className={cn(
          'flex w-full items-center gap-1.5 rounded-sm px-1 py-0.5 text-left transition-colors duration-micro',
          'focus-visible:outline-none focus-visible:shadow-focus-green',
          hasDetail ? 'hover:bg-stone-100' : 'cursor-default',
        )}
      >
        <ChevronRight
          size={12}
          strokeWidth={2}
          aria-hidden="true"
          className={cn(
            'shrink-0 text-text-muted transition-transform duration-micro',
            open ? 'rotate-90' : '',
            hasDetail ? '' : 'opacity-0',
          )}
        />
        <Wrench size={11} strokeWidth={1.75} aria-hidden="true" className="shrink-0 text-brand-green-700" />
        <span className="font-mono text-text-secondary">
          {step.tool}
          {args ? <span className="text-text-muted">({args})</span> : '()'}
        </span>
        {step.summary == null ? (
          <span
            aria-hidden="true"
            className="ml-1 h-1.5 w-1.5 shrink-0 rounded-full bg-brand-green-300 motion-safe:animate-pulse"
          />
        ) : null}
      </button>
      {open && step.summary ? (
        <p className="ml-[26px] mt-0.5 border-l border-border-subtle pl-2 text-caption-xs text-text-muted">
          {step.summary}
        </p>
      ) : null}
    </li>
  );
}

/**
 * Group tool steps under the specialist agent that ran them. Steps with no
 * agent (single-agent / fast mode) fall into an unlabeled leading group and
 * render exactly as before.
 */
function groupStepsByAgent(steps: AssistantToolStep[]): Array<{
  agent: string | null;
  steps: AssistantToolStep[];
}> {
  const groups: Array<{ agent: string | null; steps: AssistantToolStep[] }> = [];
  for (const step of steps) {
    const last = groups[groups.length - 1];
    if (last && last.agent === step.agent) {
      last.steps.push(step);
    } else {
      groups.push({ agent: step.agent, steps: [step] });
    }
  }
  return groups;
}

function ToolStepTimeline({ message }: { message: AssistantThreadMessage }) {
  if (message.toolSteps.length === 0) return null;
  const groups = groupStepsByAgent(message.toolSteps);

  return (
    <ul className="mb-2 space-y-1 rounded-md border border-border-subtle bg-surface-sheet px-1.5 py-1">
      {groups.map((group, gi) => {
        const info = group.agent ? message.agents[group.agent] : null;
        return (
          <li key={`${group.agent ?? 'none'}-${gi}`}>
            {info ? (
              <div className="mb-0.5 flex items-center gap-1.5 px-1 pt-0.5">
                <Bot size={11} strokeWidth={1.75} aria-hidden="true" className="shrink-0 text-brand-green-700" />
                <span className="text-caption-xs font-medium text-text-secondary">{info.label}</span>
                {info.model ? (
                  <span className="rounded-sm bg-brand-green-100 px-1.5 py-0.5 text-[10px] font-medium leading-none text-brand-green-700">
                    {info.model}
                  </span>
                ) : null}
              </div>
            ) : null}
            <ul className={cn('space-y-0.5', info ? 'border-l border-border-subtle pl-2 ml-1.5' : '')}>
              {group.steps.map((step, i) => (
                <ToolStepRow key={`${step.tool}-${i}`} step={step} />
              ))}
            </ul>
          </li>
        );
      })}
    </ul>
  );
}

/* -------------------------------------------------------------------------- */
/* Chart artifact (pure CSS bars / SVG line — no chart dep)                   */
/* -------------------------------------------------------------------------- */

function fmtValue(v: number): string {
  return v.toLocaleString('en-US');
}

function ChartCard({ artifact }: { artifact: ChartArtifact }) {
  const max = Math.max(1, ...artifact.series.map((p) => p.value));
  return (
    <Card variant="flat" padding="sm" className="bg-white">
      <p className="mb-2 text-caption-sm font-medium text-text-primary">{artifact.title}</p>
      {artifact.series.length === 0 ? (
        <p className="text-caption-xs text-text-muted">No data points.</p>
      ) : artifact.chartKind === 'line' ? (
        <LineChart series={artifact.series} max={max} />
      ) : (
        <div className="space-y-1.5">
          {artifact.series.map((p) => (
            <div key={p.label} className="flex items-center gap-2">
              <span className="w-24 shrink-0 truncate text-caption-xs text-text-muted" title={p.label}>
                {p.label}
              </span>
              <div className="relative h-3.5 flex-1 overflow-hidden rounded-sm bg-stone-100">
                <span
                  className="absolute inset-y-0 left-0 rounded-sm bg-brand-green-500"
                  style={{ width: `${Math.max(2, (p.value / max) * 100)}%` }}
                />
              </div>
              <span className="w-14 shrink-0 text-right text-caption-xs tabular-nums-strict text-text-secondary">
                {fmtValue(p.value)}
              </span>
            </div>
          ))}
        </div>
      )}
    </Card>
  );
}

function LineChart({ series, max }: { series: ChartArtifact['series']; max: number }) {
  const w = 320;
  const h = 80;
  const stepX = series.length > 1 ? w / (series.length - 1) : w;
  const coords = series.map((p, i) => {
    const x = i * stepX;
    const y = h - (p.value / max) * (h - 8) - 4;
    return [x, y] as const;
  });
  const linePath = coords
    .map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`)
    .join(' ');
  const areaPath = coords.length ? `${linePath} L${w},${h} L0,${h} Z` : '';
  const latest = series[series.length - 1];
  return (
    <div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="block w-full"
        role="img"
        aria-label={`Line chart, latest value ${latest ? fmtValue(latest.value) : 0}`}
      >
        <path d={areaPath} fill={cssProp('--platform-chart-growth', '#76BC21')} fillOpacity={0.1} />
        <path
          d={linePath}
          fill="none"
          stroke={cssProp('--platform-chart-growth', '#76BC21')}
          strokeWidth={1.75}
          strokeLinejoin="round"
          strokeLinecap="round"
        />
        {coords.length ? (
          <circle
            cx={coords[coords.length - 1][0]}
            cy={coords[coords.length - 1][1]}
            r={3}
            fill={cssProp('--platform-chart-growth-dark', '#4A7C2A')}
          />
        ) : null}
      </svg>
      <p className="mt-1 text-caption-xs text-text-muted">
        {latest ? `${latest.label}: ${fmtValue(latest.value)}` : null} · {series.length} points
      </p>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Graph artifact (shared KgForceGraph)                                       */
/* -------------------------------------------------------------------------- */

function GraphCard({ artifact }: { artifact: GraphArtifact }) {
  return (
    <Card variant="flat" padding="sm" className="bg-white">
      <div className="mb-2 flex items-center justify-between gap-2">
        <span className="inline-flex items-center gap-1.5 text-caption-sm font-medium text-text-primary">
          <Network size={13} strokeWidth={1.5} aria-hidden="true" className="text-brand-green-700" />
          {artifact.title}
        </span>
        <span className="text-caption-xs text-text-muted">
          {artifact.nodes.length} entities · {artifact.links.length} relations
          {artifact.truncated ? ' · truncated' : ''}
        </span>
      </div>
      <div className="h-[280px] w-full overflow-hidden rounded-md border border-border-subtle">
        {artifact.nodes.length > 0 ? (
          <KgForceGraph nodes={artifact.nodes} links={artifact.links} />
        ) : (
          <div className="grid h-full place-items-center text-caption-xs text-text-muted">
            No entities in this subgraph.
          </div>
        )}
      </div>
    </Card>
  );
}

/* -------------------------------------------------------------------------- */
/* Report artifact (markdown sections + copy)                                 */
/* -------------------------------------------------------------------------- */

function ReportCard({ artifact }: { artifact: ReportArtifact }) {
  const [copied, setCopied] = useState(false);
  const markdown = useMemo(
    () =>
      [
        `# ${artifact.title}`,
        ...artifact.sections.map((s) => `## ${s.heading}\n\n${s.body}`),
      ].join('\n\n'),
    [artifact],
  );

  const copy = useCallback(async () => {
    try {
      await navigator.clipboard.writeText(markdown);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard denied — no-op; the report stays on screen.
    }
  }, [markdown]);

  return (
    <Card variant="flat" padding="sm" className="bg-white">
      <div className="mb-2 flex items-center justify-between gap-2">
        <span className="inline-flex items-center gap-1.5 text-caption-sm font-medium text-text-primary">
          <FileText size={13} strokeWidth={1.5} aria-hidden="true" className="text-brand-green-700" />
          {artifact.title}
        </span>
        <Button variant="ghost" size="xs" onClick={copy} className="gap-1">
          <Copy size={12} strokeWidth={1.5} aria-hidden="true" />
          {copied ? 'Copied' : 'Copy'}
        </Button>
      </div>
      <div className={PROSE_CLASS}>
        {artifact.sections.map((s, i) => (
          <section key={`${s.heading}-${i}`} className={i > 0 ? 'mt-3' : ''}>
            {s.heading ? <h3>{s.heading}</h3> : null}
            <ReactMarkdown remarkPlugins={[remarkGfm]}>{s.body}</ReactMarkdown>
          </section>
        ))}
      </div>
    </Card>
  );
}

// The artifact renderer switch. `chart`/`graph`/`report` render inline; the
// heavier `map`/`table`/`code`/`image` renderers live under `assistant/` (the
// map + highlighter are lazy). Still-unknown types arrive as `UnknownArtifact`
// (carrying `raw`) and are ignored gracefully here — nothing is lost.
function ArtifactCard({ artifact }: { artifact: AssistantArtifact }) {
  switch (artifact.type) {
    case 'chart':
      return <ChartCard artifact={artifact as ChartArtifact} />;
    case 'graph':
      return <GraphCard artifact={artifact as GraphArtifact} />;
    case 'report':
      return <ReportCard artifact={artifact as ReportArtifact} />;
    case 'map':
      return <MapArtifactCard artifact={artifact as MapArtifact} />;
    case 'table':
      return <TableArtifactCard artifact={artifact as TableArtifact} />;
    case 'code':
      return <CodeArtifactCard artifact={artifact as CodeArtifact} />;
    case 'image':
      return <ImageArtifactCard artifact={artifact as ImageArtifact} />;
    default:
      return null;
  }
}

// Render an artifact card; when it carries a refreshable-tool provenance hint,
// wrap it with inline controls that regenerate it in place (Phase 5). Otherwise
// it renders untouched (graceful degrade).
function renderArtifact(
  artifact: AssistantArtifact,
  provenance: ArtifactProvenanceHint | null,
) {
  if (!provenance) return <ArtifactCard artifact={artifact} />;
  return (
    <InteractiveArtifact
      artifact={artifact}
      provenance={provenance}
      renderArtifact={(a) => <ArtifactCard artifact={a} />}
    />
  );
}

/* -------------------------------------------------------------------------- */
/* Citations                                                                  */
/* -------------------------------------------------------------------------- */

function CitationRow({
  citations,
  onEntityClick,
}: {
  citations: AssistantCitation[];
  onEntityClick: (id: string) => void;
}) {
  if (citations.length === 0) return null;
  return (
    <div className="mt-2 flex flex-wrap items-center gap-1.5">
      <span className="text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
        Sources
      </span>
      {citations.map((c) =>
        c.type === 'entity' ? (
          <Chip
            key={`${c.type}-${c.id}`}
            interactive
            size="sm"
            variant="brand"
            prefix={<Network size={11} strokeWidth={1.5} aria-hidden="true" />}
            onClick={() => onEntityClick(c.id)}
            title={`Open ${c.label} in the Graph tab`}
          >
            {c.label}
          </Chip>
        ) : (
          <Chip
            key={`${c.type}-${c.id}`}
            size="sm"
            variant="neutral"
            prefix={<FileText size={11} strokeWidth={1.5} aria-hidden="true" />}
            title={
              c.provenance
                ? `${c.provenance.source_document}${c.provenance.confidence ? ` · ${Math.round(c.provenance.confidence * 100)}% match` : ''}`
                : 'Knowledge-base passage'
            }
          >
            {c.label}
          </Chip>
        ),
      )}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Message turns                                                              */
/* -------------------------------------------------------------------------- */

function UserTurn({ content }: { content: string }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[80%] rounded-2xl rounded-br-sm bg-brand-green-500 px-3.5 py-2 text-body-sm leading-relaxed text-text-inverse">
        <p className="whitespace-pre-wrap">{content}</p>
      </div>
    </div>
  );
}

function AssistantTurn({
  message,
  turnNumber,
  onEntityClick,
}: {
  message: AssistantThreadMessage;
  turnNumber: number;
  onEntityClick: (id: string) => void;
}) {
  // The static "Thinking" dots are a fallback only — shown while the turn is
  // streaming but nothing (no reasoning narrative, tools, or content) has
  // arrived yet. Once a `ThinkingPanel` has entries it owns the live indicator.
  const showThinking =
    message.streaming &&
    message.thinking.length === 0 &&
    message.content.length === 0 &&
    message.toolSteps.length === 0 &&
    message.artifacts.length === 0;

  // A turn has a trace worth opening once it has agents, tools, artifacts, or
  // citations — and it has finished streaming.
  const hasTrace =
    !message.streaming &&
    (message.agentOrder.length > 0 ||
      message.toolSteps.length > 0 ||
      message.artifacts.length > 0 ||
      message.citations.length > 0);

  return (
    <div className="flex justify-start">
      <div className="flex max-w-[88%] gap-2">
        <span
          aria-hidden="true"
          className="mt-0.5 grid h-6 w-6 shrink-0 place-items-center rounded-full bg-brand-green-100 text-brand-green-700"
        >
          <Sparkles size={13} strokeWidth={1.75} />
        </span>
        <div className="min-w-0 flex-1">
          {/* The narrative reasoning ("thinking") — the lead strategy, agent
              rationale, subagent objectives, and thought lines that stream
              before the answer. Collapses to a "Thought for Ns" summary once the
              answer begins. Complementary to the structured tree below. */}
          <ThinkingPanel message={message} className="mb-2" />

          {/* Swarm mode: the live planner → agents → subagents → tools tree
              (which already shows each subagent's tool calls). In multi/single
              mode `swarm` is null and the flat agent-grouped timeline renders
              exactly as before. */}
          {message.swarm ? (
            <SwarmTreePanel tree={message.swarm} className="mb-2" />
          ) : (
            <ToolStepTimeline message={message} />
          )}

          {message.artifacts.length > 0 ? (
            <div className="mb-2 space-y-2">
              {message.artifacts.map((artifact, i) => (
                <div key={i}>{renderArtifact(artifact, message.artifactProvenance[i] ?? null)}</div>
              ))}
            </div>
          ) : null}

          {showThinking ? (
            <p className="inline-flex items-center gap-2 text-caption-sm text-text-muted" aria-live="polite">
              <span className="inline-flex gap-0.5" aria-hidden="true">
                <span className="h-1.5 w-1.5 rounded-full bg-brand-green-300 motion-safe:animate-bounce [animation-delay:-0.2s]" />
                <span className="h-1.5 w-1.5 rounded-full bg-brand-green-300 motion-safe:animate-bounce [animation-delay:-0.1s]" />
                <span className="h-1.5 w-1.5 rounded-full bg-brand-green-300 motion-safe:animate-bounce" />
              </span>
              Thinking
            </p>
          ) : null}

          {message.content ? (
            <div className={PROSE_CLASS}>
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown>
              {message.streaming ? (
                <span
                  aria-hidden="true"
                  className="ml-0.5 inline-block h-4 w-1.5 align-middle rounded-sm bg-brand-green-400 motion-safe:animate-pulse"
                />
              ) : null}
            </div>
          ) : null}

          {message.error ? (
            <p
              role="alert"
              className="mt-1 rounded-md border border-signal-halt/30 bg-signal-halt-soft/40 px-2.5 py-1.5 text-caption-sm text-signal-halt"
            >
              {message.error}
            </p>
          ) : null}

          <CitationRow citations={message.citations} onEntityClick={onEntityClick} />

          {hasTrace ? (
            <RunTraceDrawer
              message={message}
              turnNumber={turnNumber}
              trigger={
                <button
                  type="button"
                  className="mt-2 inline-flex items-center gap-1 rounded-sm px-1 py-0.5 text-caption-xs text-text-muted transition-colors duration-micro hover:text-text-secondary focus-visible:outline-none focus-visible:shadow-focus-green"
                >
                  <ListTree size={12} strokeWidth={1.5} aria-hidden="true" />
                  View run trace
                </button>
              }
            />
          ) : null}
        </div>
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Whole-conversation export                                                  */
/* -------------------------------------------------------------------------- */

/** Map the rendered thread to the pure export shape (subset of each turn). */
function toExportMessages(
  messages: AssistantThreadMessage[],
): ConversationExportMessage[] {
  return messages.map((m) => ({
    role: m.role,
    content: m.content,
    toolSteps: m.toolSteps,
    artifacts: m.artifacts,
    citations: m.citations,
  }));
}

/** First user line, trimmed to a title-ish length, for the export filename/header. */
function deriveConversationTitle(messages: AssistantThreadMessage[]): string {
  const firstUser = messages.find((m) => m.role === 'user' && m.content.trim());
  const raw = firstUser?.content.trim() ?? 'Assistant conversation';
  return raw.length > 64 ? `${raw.slice(0, 61)}…` : raw;
}

function ConversationExportMenu({ messages }: { messages: AssistantThreadMessage[] }) {
  const [busy, setBusy] = useState(false);

  const buildInput = useCallback(
    () => ({ title: deriveConversationTitle(messages), messages: toExportMessages(messages) }),
    [messages],
  );

  const onMarkdown = useCallback(() => {
    exportConversationMarkdown(buildInput());
  }, [buildInput]);

  const onPdf = useCallback(async () => {
    if (busy) return;
    setBusy(true);
    try {
      await exportConversationPdf(buildInput());
    } catch {
      // Export failed (e.g. jspdf chunk) — silent; the thread stays intact.
    } finally {
      setBusy(false);
    }
  }, [buildInput, busy]);

  const disabled = messages.length === 0;

  return (
    <div className="inline-flex items-center gap-1" role="group" aria-label="Export conversation">
      <Button
        variant="ghost"
        size="xs"
        onClick={onMarkdown}
        disabled={disabled}
        className="gap-1"
        aria-label="Export conversation as Markdown"
        title="Export Markdown"
      >
        <FileText size={12} strokeWidth={1.5} aria-hidden="true" />
        <span className="hidden sm:inline">Markdown</span>
      </Button>
      <Button
        variant="ghost"
        size="xs"
        onClick={() => void onPdf()}
        disabled={disabled || busy}
        className="gap-1"
        aria-label="Export conversation as PDF"
        title="Export PDF"
      >
        <FileDown size={12} strokeWidth={1.5} aria-hidden="true" />
        <span className="hidden sm:inline">PDF</span>
      </Button>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Panel                                                                      */
/* -------------------------------------------------------------------------- */

export interface SwarmAssistantPanelProps {
  /** Switch the surface to the Graph tab (entity-citation deep-link). */
  onOpenGraph?: (entityId?: string) => void;
  className?: string;
}

export function SwarmAssistantPanel({ onOpenGraph, className }: SwarmAssistantPanelProps) {
  // Resumable conversation id lives in the URL so a reload restores the thread.
  const [urlConversationId, setUrlConversationId] = useQueryState('c');

  const {
    messages,
    send,
    stop,
    busy,
    provider,
    setProvider,
    error,
    conversationId,
    loadConversation,
    newConversation,
    loadingConversation,
  } = useAssistantChat({
    initialProvider: 'auto',
    initialConversationId: urlConversationId,
    onConversationIdChange: (id) => void setUrlConversationId(id),
  });

  const [draft, setDraft] = useState('');
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  // Keep the latest turn in view as it streams.
  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages]);

  const submit = useCallback(() => {
    const text = draft.trim();
    if (!text || busy) return;
    send(text);
    setDraft('');
  }, [draft, busy, send]);

  const onKeyDown = useCallback(
    (e: KeyboardEvent<HTMLTextAreaElement>) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        submit();
      }
    },
    [submit],
  );

  const handleEntityClick = useCallback((id: string) => {
    onOpenGraph?.(id);
  }, [onOpenGraph]);

  const handleSelect = useCallback(
    (id: string) => {
      setMobileSidebarOpen(false);
      void loadConversation(id);
    },
    [loadConversation],
  );

  const handleNew = useCallback(() => {
    setMobileSidebarOpen(false);
    newConversation();
  }, [newConversation]);

  const empty = messages.length === 0;

  // Per-turn persistence lifecycle (streaming → persisting → saved ✓), driven by
  // the thread's stream state + a confirming conversation refetch.
  const assistantTurnCount = useMemo(
    () => messages.filter((m) => m.role === 'assistant').length,
    [messages],
  );
  const persistence = useTurnPersistence({
    streaming: busy,
    assistantTurnCount,
    conversationId,
  });

  const sidebar = (
    <ConversationSidebar
      activeId={conversationId}
      onSelect={handleSelect}
      onNew={handleNew}
      onDeleteActive={newConversation}
    />
  );

  return (
    <Card
      variant="flat"
      padding="none"
      className={cn(
        'flex h-[calc(100vh-220px)] min-h-[480px] overflow-hidden',
        className,
      )}
    >
      {/* Sidebar — fixed column on md+, drawer below md. */}
      <aside className="hidden w-[280px] shrink-0 border-r border-border-subtle bg-surface-canvas md:flex md:flex-col">
        {sidebar}
      </aside>

      {/* Chat column */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Header */}
        <header className="flex items-center justify-between gap-3 border-b border-border-subtle px-4 py-3">
          <div className="flex items-center gap-2">
            {/* Mobile: open the conversation drawer */}
            <Sheet open={mobileSidebarOpen} onOpenChange={setMobileSidebarOpen}>
              <SheetTrigger asChild>
                <IconButton
                  aria-label="Open conversations"
                  tooltip="Conversations"
                  variant="ghost"
                  size="md"
                  className="md:hidden"
                >
                  <MessagesSquare size={16} strokeWidth={1.5} />
                </IconButton>
              </SheetTrigger>
              <SheetContent position="left" size="sm" className="bg-surface-canvas p-0" showClose>
                <div className="flex h-full flex-col pt-10">{sidebar}</div>
              </SheetContent>
            </Sheet>

            <Sparkles size={16} strokeWidth={1.5} className="text-brand-green-700" aria-hidden="true" />
            <p className="text-body-sm font-medium text-text-primary">Assistant</p>
            <span className="hidden text-caption-sm text-text-muted sm:inline">
              grounded in the platform + knowledge graph
            </span>
          </div>
          <div className="flex items-center gap-2">
            {/* Per-turn persistence status — makes "this turn is being saved"
                legible right where the conversation happens. */}
            <PersistenceIndicator
              state={persistence.state}
              turnCount={persistence.turnCount}
              className="hidden sm:inline-flex"
            />
            {!empty ? <ConversationExportMenu messages={messages} /> : null}
            <AgentInspector
              initialConversationId={conversationId}
              persistence={persistence}
              trigger={
                <IconButton
                  aria-label="Open the Agent Inspector"
                  tooltip="Inspector — backend, stored conversations, per-agent trace"
                  variant="ghost"
                  size="md"
                >
                  <Gauge size={16} strokeWidth={1.5} />
                </IconButton>
              }
            />
            <ProviderToggle provider={provider} onChange={setProvider} disabled={busy} />
          </div>
        </header>

        {/* Thread */}
        <div ref={scrollRef} className="min-h-0 flex-1 overflow-y-auto px-4 py-4">
          {loadingConversation ? (
            <div className="grid h-full place-items-center">
              <span className="inline-flex items-center gap-2 text-caption-sm text-text-muted">
                <span
                  aria-hidden="true"
                  className="inline-block h-4 w-4 animate-spin rounded-full border-2 border-brand-green-300 border-r-transparent"
                />
                Loading conversation…
              </span>
            </div>
          ) : empty ? (
            <div className="grid h-full place-items-center">
              <div className="w-full max-w-lg text-center">
                <EmptyState
                  icon={<Sparkles size={44} strokeWidth={1} />}
                  title="Ask about the land portfolio"
                  description="Query the land knowledge graph, summarize a region's parcels, surface owner networks and rezoning plays, or chart what the LandIntel swarm has discovered. The assistant shows its tool steps and cites its sources."
                  tone="neutral"
                  className="border-none bg-transparent"
                />
                <div className="mt-3 flex flex-wrap justify-center gap-2">
                  {SUGGESTED_PROMPTS.map((p) => (
                    <Chip
                      key={p}
                      interactive
                      size="md"
                      variant="neutral"
                      onClick={() => send(p)}
                      prefix={<Sparkles size={12} strokeWidth={1.5} aria-hidden="true" />}
                    >
                      {p}
                    </Chip>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            <div className="space-y-5">
              {messages.map((m, i) =>
                m.role === 'user' ? (
                  <UserTurn key={m.id} content={m.content} />
                ) : (
                  <AssistantTurn
                    key={m.id}
                    message={m}
                    turnNumber={i + 1}
                    onEntityClick={handleEntityClick}
                  />
                ),
              )}
            </div>
          )}
        </div>

        {/* Connection-level error (request never started streaming) */}
        {error ? (
          <p
            role="alert"
            className="border-t border-signal-halt/30 bg-signal-halt-soft/40 px-4 py-2 text-caption-sm text-signal-halt"
          >
            {error}
          </p>
        ) : null}

        {/* Spec 8: dynamic follow-up suggestion chips after last assistant reply */}
        {!busy && !empty && messages.length > 0 ? (
          <FollowUpChips messages={messages} onSend={send} />
        ) : null}

        {/* Composer */}
        <div className="border-t border-border-subtle px-4 py-3">
          <div className="flex items-end gap-2">
            <label htmlFor="assistant-composer" className="sr-only">
              Ask the assistant
            </label>
            <textarea
              id="assistant-composer"
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={onKeyDown}
              rows={1}
              placeholder="Ask anything — Enter to send, Shift+Enter for a new line"
              className={cn(
                'max-h-40 min-h-[40px] flex-1 resize-y rounded-md border border-border-strong bg-surface-sheet px-3 py-2',
                'text-body-sm text-text-primary placeholder:text-text-muted',
                'transition-colors duration-micro focus-visible:border-border-focus focus-visible:outline-none focus-visible:shadow-focus-green',
              )}
            />
            {busy ? (
              <IconButton
                aria-label="Stop generating"
                variant="tonal"
                size="lg"
                tooltip="Stop"
                onClick={stop}
              >
                <Square size={16} strokeWidth={1.75} />
              </IconButton>
            ) : (
              <Button
                variant="primary"
                size="md"
                onClick={submit}
                disabled={!draft.trim()}
                aria-label="Send message"
                className="h-10 w-10 p-0"
              >
                <Send size={16} strokeWidth={1.75} aria-hidden="true" />
              </Button>
            )}
          </div>
        </div>
      </div>
    </Card>
  );
}

function ProviderToggle({
  provider,
  onChange,
  disabled,
}: {
  provider: AssistantProvider;
  onChange: (provider: AssistantProvider) => void;
  disabled?: boolean;
}) {
  return (
    <div
      role="group"
      aria-label="Model provider"
      className="inline-flex items-center gap-1 rounded-md border border-border-subtle bg-surface-sheet p-0.5"
    >
      {ASSISTANT_PROVIDERS.map((p) => (
        <Chip
          key={p}
          interactive
          size="sm"
          selected={provider === p}
          disabled={disabled}
          onClick={() => onChange(p)}
          aria-label={
            p === 'auto'
              ? 'Use Auto (recommended — tiers DeepSeek + Claude)'
              : `Use ${ASSISTANT_PROVIDER_LABEL[p]}`
          }
          title={p === 'auto' ? 'Recommended — tiers DeepSeek + Claude by task' : undefined}
        >
          {ASSISTANT_PROVIDER_LABEL[p]}
        </Chip>
      ))}
    </div>
  );
}
