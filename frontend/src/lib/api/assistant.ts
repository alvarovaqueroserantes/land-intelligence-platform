/**
 * Platform Assistant — types + SSE frame parser for the /swarm Assistant tab.
 *
 * Mirrors the merged FastAPI contract (`POST /api/v1/assistant/chat`, an
 * `text/event-stream` of `data: {json}\n\n` frames). The agent streams a typed
 * event union (`type` discriminator); we narrow each frame defensively so a
 * malformed line never crashes the thread — exactly how `lib/api/kg.ts` narrows
 * the cross-run graph payload.
 *
 * Artifact node/link shapes are the same `KgNode` / `KgLink` the Graph tab
 * already renders, so the assistant's mini graph reuses `<KgForceGraph/>`.
 */
import type { KgLink, KgNode } from './kg';

/* -------------------------------------------------------------------------- */
/* Conversation                                                               */
/* -------------------------------------------------------------------------- */

export type AssistantRole = 'user' | 'assistant';

/** One turn in the assistant conversation (request shape + thread item base). */
export interface AssistantMessage {
  role: AssistantRole;
  content: string;
}

/** Which LLM provider the agent should run on for this turn. */
export type AssistantProvider = 'claude' | 'deepseek' | 'auto';

export const ASSISTANT_PROVIDERS: readonly AssistantProvider[] = [
  'claude',
  'deepseek',
  'auto',
] as const;

export const ASSISTANT_PROVIDER_LABEL: Record<AssistantProvider, string> = {
  claude: 'Claude',
  deepseek: 'DeepSeek',
  auto: 'Auto',
};

/* -------------------------------------------------------------------------- */
/* Artifacts                                                                  */
/* -------------------------------------------------------------------------- */

/** One datum in a chart artifact. */
export interface ChartSeriesPoint {
  label: string;
  value: number;
}

/** A bar/line chart the agent composed from the KG (no chart dep client-side). */
export interface ChartArtifact {
  type: 'chart';
  chartKind: 'bar' | 'line';
  title: string;
  series: ChartSeriesPoint[];
}

/** A compact KG subgraph — same node/link shape as the Graph tab. */
export interface GraphArtifact {
  type: 'graph';
  title: string;
  nodes: KgNode[];
  links: KgLink[];
  truncated: boolean;
}

/** One section of a composed report (markdown body). */
export interface ReportSection {
  heading: string;
  body: string;
}

/** A multi-section markdown report the agent composed. */
export interface ReportArtifact {
  type: 'report';
  title: string;
  sections: ReportSection[];
}

/** One pin on a map artifact (a geocoded candidate / KG entity). */
export interface MapPoint {
  lat: number;
  lon: number;
  label: string;
  /** Asset class — drives the brand pin color (shared with the Map tab). */
  assetClass: string | null;
  /** ISO2 country, for the hover/click label. */
  country: string | null;
}

/** A compact MapLibre map the agent composed from geocoded KG entities. */
export interface MapArtifact {
  type: 'map';
  title: string;
  points: MapPoint[];
}

/** One column of a table artifact. */
export interface TableColumn {
  key: string;
  label: string;
  /** Cell alignment — `right` for numeric columns. Defaults to `left`. */
  align: 'left' | 'right';
}

/** A tabular artifact (typed columns + arbitrary string-keyed rows). */
export interface TableArtifact {
  type: 'table';
  title: string;
  columns: TableColumn[];
  rows: Array<Record<string, unknown>>;
}

/** A syntax-highlighted code/query artifact (e.g. a generated Cypher query). */
export interface CodeArtifact {
  type: 'code';
  title: string;
  /** Highlighter language hint (e.g. `cypher`, `sql`, `python`). */
  language: string;
  source: string;
}

/**
 * An image artifact. Forward-ready: the backend may not emit it yet, so the
 * renderer draws nothing unless `src` is present.
 */
export interface ImageArtifact {
  type: 'image';
  title: string;
  src: string;
  caption: string;
}

/** The artifacts this PR renders today (a clean discriminated union). */
export type TypedArtifact =
  | ChartArtifact
  | GraphArtifact
  | ReportArtifact
  | MapArtifact
  | TableArtifact
  | CodeArtifact
  | ImageArtifact;

/** The artifact `type` literals the renderer `switch` knows how to draw. */
export const RENDERED_ARTIFACT_TYPES = [
  'chart',
  'graph',
  'report',
  'map',
  'table',
  'code',
  'image',
] as const;

/** True when an artifact is one this PR knows how to draw. */
export function isRenderedArtifact(a: AssistantArtifact): a is TypedArtifact {
  return (RENDERED_ARTIFACT_TYPES as readonly string[]).includes(a.type);
}

/**
 * A forward-compatible artifact the renderer does not yet know how to draw
 * (e.g. `map` / `table` / `code` / `image`, shipped by PR4). Carrying the raw
 * payload means a new artifact type reaches the thread intact — the renderer's
 * `switch` ignores it for now and PR4 adds a case without a parser change.
 */
export interface UnknownArtifact {
  type: string;
  title: string;
  /** The untouched upstream payload, for the PR4 renderer to consume. */
  raw: Record<string, unknown>;
}

export type AssistantArtifact = TypedArtifact | UnknownArtifact;

/**
 * Tool provenance hint carried alongside an artifact, when the backend reports
 * which read-only tool produced it (`{tool, params}`). Drives the inline
 * "refresh in place" controls (Phase 5 generative UI). Absent → no controls.
 */
export interface ArtifactProvenanceHint {
  tool: string;
  params: Record<string, unknown>;
}

/** Extract a `{tool, params}` provenance hint from a raw artifact payload, if any. */
export function readArtifactProvenanceHint(raw: unknown): ArtifactProvenanceHint | null {
  if (!isRecord(raw)) return null;
  const tool = typeof raw.tool === 'string' && raw.tool.length > 0 ? raw.tool : null;
  if (!tool) return null;
  const params = isRecord(raw.params) ? raw.params : {};
  return { tool, params };
}

/* -------------------------------------------------------------------------- */
/* Citations                                                                  */
/* -------------------------------------------------------------------------- */

/** A source the agent grounded its answer in (KG entity or RAG passage). */
export interface AssistantCitation {
  type: 'entity' | 'passage';
  id: string;
  label: string;
  /** P3.3 — provenance metadata for auditability and trust. */
  provenance?: {
    source_document: string;    // e.g. "price_per_sqm_benchmarks_seasia.csv"
    source_url?: string;        // e.g. "https://www.napic.gov.my/..."
    ingested_at: string;        // ISO date
    chunk_index: number;        // which chunk in the document
    confidence: number;         // retrieval relevance score 0-1
  };
}

/* -------------------------------------------------------------------------- */
/* Streamed event union                                                       */
/* -------------------------------------------------------------------------- */

/** A summarized tool invocation (e.g. `kg_search(country=MY)`). */
export interface AssistantToolCallEvent {
  type: 'tool_call';
  tool: string;
  input: Record<string, unknown>;
  /** Provider-native tool-use id — correlates parallel same-name calls to their
   *  results. Optional: the structured-output path omits it (name-match fallback). */
  id?: string;
}

/** The first line of a tool's observation. */
export interface AssistantToolResultEvent {
  type: 'tool_result';
  tool: string;
  summary: string;
  /** The `tool_call.id` this result answers (native tool-use). Optional. */
  id?: string;
}

/**
 * Emitted FIRST on a new conversation's first turn — the server-assigned id (+
 * generated title). The hook adopts the id, persists it to the URL (`?c=`), and
 * keeps sending it back on subsequent turns so the thread is resumable.
 */
export interface AssistantConversationEvent {
  type: 'conversation';
  id: string;
  title: string;
}

/**
 * A specialist agent began running (multi-agent orchestration). Every
 * tool_call/tool_result between this and the matching `agent_end` is grouped
 * under this agent in the timeline, badged with its label + model.
 */
export interface AssistantAgentStartEvent {
  type: 'agent_start';
  agent: string;
  label: string;
  model: string;
}

/** The specialist agent finished; subsequent steps belong to no agent (or the next one). */
export interface AssistantAgentEndEvent {
  type: 'agent_end';
  agent: string;
}

/* -------------------------------------------------------------------------- */
/* Swarm orchestration (Planner Master → workflows → steps → tools)           */
/* -------------------------------------------------------------------------- */

/** A step's compute weight — drives the model the planner resolves for it. */
export type SwarmStepComplexity = 'normal' | 'high';

/** One workflow lane in the planner's decomposition (a group of steps). */
export interface SwarmPlanWorkflow {
  workflow: string;
  label: string;
  rationale: string;
}

/** One planned step — an agent working a single objective, with its resolved model. */
export interface SwarmPlanStep {
  id: string;
  workflow: string;
  agent: string;
  label: string;
  objective: string;
  complexity: SwarmStepComplexity;
  /** The resolved model id for this step (e.g. `deepseek-v4-pro`). */
  model: string;
}

/**
 * The Planner Master's decomposition, emitted FIRST in a swarm-mode turn. The
 * chat lights this tree up live as `workflow_start` / `step_start` / tool /
 * `step_result` / `workflow_end` arrive. Absent in `multi`/`single` mode.
 */
export interface AssistantPlanEvent {
  type: 'plan';
  strategy: string;
  workflows: SwarmPlanWorkflow[];
  steps: SwarmPlanStep[];
}

/** A workflow lane began running. */
export interface AssistantWorkflowStartEvent {
  type: 'workflow_start';
  workflow: string;
  label: string;
}

/** A workflow lane finished. */
export interface AssistantWorkflowEndEvent {
  type: 'workflow_end';
  workflow: string;
}

/** A step (one agent + objective) began running, with its human model label. */
export interface AssistantStepStartEvent {
  type: 'step_start';
  id: string;
  workflow: string;
  agent: string;
  label: string;
  objective: string;
  complexity: SwarmStepComplexity;
  /** Human model label, e.g. `DeepSeek (deepseek-v4-pro)`. */
  model: string;
}

/** A step finished — its result summary (and any artifacts it produced). */
export interface AssistantStepResultEvent {
  type: 'step_result';
  id: string;
  summary: string;
  artifacts: AssistantArtifact[];
}

/* -------------------------------------------------------------------------- */
/* Legacy swarm events (multi-mode supervisor + pre-hierarchy stored turns)   */
/* -------------------------------------------------------------------------- */

/**
 * One agent in the *legacy* flat swarm plan. Retained only so a pre-hierarchy
 * stored turn's `agentTrace` still narrows; the live hierarchy uses
 * `SwarmPlanWorkflow` + `SwarmPlanStep`.
 */
export interface SwarmPlanAgent {
  agent: string;
  label: string;
  rationale: string;
  subtasks: string[];
}

/** A subagent (one objective under a planned agent) began running. Legacy/back-compat. */
export interface AssistantSubagentStartEvent {
  type: 'subagent_start';
  agent: string;
  objective: string;
}

/** A subagent finished its objective. Legacy/back-compat. */
export interface AssistantSubagentEndEvent {
  type: 'subagent_end';
  agent: string;
  objective: string;
}

export type AssistantSSEEvent =
  | AssistantConversationEvent
  | { type: 'thought'; text: string }
  | AssistantPlanEvent
  | AssistantWorkflowStartEvent
  | AssistantWorkflowEndEvent
  | AssistantStepStartEvent
  | AssistantStepResultEvent
  | AssistantAgentStartEvent
  | AssistantAgentEndEvent
  | AssistantSubagentStartEvent
  | AssistantSubagentEndEvent
  | AssistantToolCallEvent
  | AssistantToolResultEvent
  | { type: 'artifact'; artifact: AssistantArtifact; provenance: ArtifactProvenanceHint | null }
  | { type: 'token'; text: string }
  | { type: 'citations'; citations: AssistantCitation[] }
  | { type: 'done' }
  | { type: 'error'; message: string };

/* -------------------------------------------------------------------------- */
/* SSE frame parser                                                           */
/* -------------------------------------------------------------------------- */

function isRecord(v: unknown): v is Record<string, unknown> {
  return !!v && typeof v === 'object' && !Array.isArray(v);
}

function asString(v: unknown, fallback = ''): string {
  return typeof v === 'string' ? v : fallback;
}

function asNumber(v: unknown): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : 0;
}

function narrowChartSeries(v: unknown): ChartSeriesPoint[] {
  if (!Array.isArray(v)) return [];
  return v
    .filter(isRecord)
    .map((p) => ({ label: asString(p.label), value: asNumber(p.value) }))
    .filter((p) => p.label.length > 0);
}

function narrowReportSections(v: unknown): ReportSection[] {
  if (!Array.isArray(v)) return [];
  return v
    .filter(isRecord)
    .map((s) => ({ heading: asString(s.heading), body: asString(s.body) }))
    .filter((s) => s.heading.length > 0 || s.body.length > 0);
}

/** A finite number from any input (string-or-number), else null. */
function asFiniteNumber(v: unknown): number | null {
  if (typeof v === 'number' && Number.isFinite(v)) return v;
  if (typeof v === 'string' && v.trim() !== '') {
    const n = Number(v);
    if (Number.isFinite(n)) return n;
  }
  return null;
}

/** A nullable ISO2-ish / category string (trimmed; null when absent). */
function asNullableString(v: unknown): string | null {
  if (typeof v !== 'string') return null;
  const t = v.trim();
  return t.length > 0 ? t : null;
}

/** Defensive caps so a runaway artifact can never freeze the thread. */
const MAX_MAP_POINTS = 2000;
const MAX_TABLE_ROWS = 1000;
const MAX_TABLE_COLUMNS = 40;

/** Drop points without finite lat/lon; coerce coords to numbers; cap the count. */
function narrowMapPoints(v: unknown): MapPoint[] {
  if (!Array.isArray(v)) return [];
  const out: MapPoint[] = [];
  for (const p of v) {
    if (!isRecord(p)) continue;
    const lat = asFiniteNumber(p.lat);
    const lon = asFiniteNumber(p.lon);
    if (lat == null || lon == null) continue;
    if (lat < -90 || lat > 90 || lon < -180 || lon > 180) continue;
    out.push({
      lat,
      lon,
      label: asString(p.label),
      assetClass: asNullableString(p.assetClass),
      country: asNullableString(p.country),
    });
    if (out.length >= MAX_MAP_POINTS) break;
  }
  return out;
}

/** Narrow table columns; drop entries without a `key`; cap the count. */
function narrowTableColumns(v: unknown): TableColumn[] {
  if (!Array.isArray(v)) return [];
  const out: TableColumn[] = [];
  for (const c of v) {
    if (!isRecord(c)) continue;
    const key = asString(c.key);
    if (!key) continue;
    out.push({
      key,
      label: asString(c.label) || key,
      align: c.align === 'right' ? 'right' : 'left',
    });
    if (out.length >= MAX_TABLE_COLUMNS) break;
  }
  return out;
}

/** Narrow table rows to plain records; cap the count. */
function narrowTableRows(v: unknown): Array<Record<string, unknown>> {
  if (!Array.isArray(v)) return [];
  const out: Array<Record<string, unknown>> = [];
  for (const r of v) {
    if (!isRecord(r)) continue;
    out.push(r);
    if (out.length >= MAX_TABLE_ROWS) break;
  }
  return out;
}

/** Narrow a raw artifact payload to a typed artifact this PR renders (or null). */
export function narrowArtifact(raw: unknown): TypedArtifact | null {
  if (!isRecord(raw)) return null;
  switch (raw.type) {
    case 'chart': {
      const chartKind = raw.chartKind === 'line' ? 'line' : 'bar';
      return {
        type: 'chart',
        chartKind,
        title: asString(raw.title, 'Chart'),
        series: narrowChartSeries(raw.series),
      };
    }
    case 'graph':
      return {
        type: 'graph',
        title: asString(raw.title, 'Knowledge graph'),
        // Nodes/links are normalized by the renderer (it shares the Graph tab's
        // `normalizeKgGraph`); pass through as the loose KG types here.
        nodes: Array.isArray(raw.nodes) ? (raw.nodes as KgNode[]) : [],
        links: Array.isArray(raw.links) ? (raw.links as KgLink[]) : [],
        truncated: raw.truncated === true,
      };
    case 'report':
      return {
        type: 'report',
        title: asString(raw.title, 'Report'),
        sections: narrowReportSections(raw.sections),
      };
    case 'map':
      return {
        type: 'map',
        title: asString(raw.title, 'Map'),
        points: narrowMapPoints(raw.points),
      };
    case 'table':
      return {
        type: 'table',
        title: asString(raw.title, 'Table'),
        columns: narrowTableColumns(raw.columns),
        rows: narrowTableRows(raw.rows),
      };
    case 'code':
      return {
        type: 'code',
        title: asString(raw.title, 'Code'),
        language: asString(raw.language, 'text'),
        source: asString(raw.source),
      };
    case 'image': {
      const src = asString(raw.src);
      // Forward-ready: render nothing without a `src` — fall through to the
      // passthrough so the frame survives until the backend supplies one.
      if (!src) return null;
      return {
        type: 'image',
        title: asString(raw.title, 'Image'),
        src,
        caption: asString(raw.caption),
      };
    }
    default:
      // Still unknown (a future artifact PR has not promoted yet): not a typed
      // artifact. The event-level narrower keeps a passthrough so it isn't lost.
      return null;
  }
}

/**
 * Narrow a raw artifact for the streamed `artifact` event. Returns a fully
 * typed artifact when recognized, else a forward-compatible `UnknownArtifact`
 * passthrough (so PR4's renderer can pick up map/table/code/image), or `null`
 * only when the payload isn't an object with a usable string `type`.
 */
export function narrowArtifactEvent(raw: unknown): AssistantArtifact | null {
  const typed = narrowArtifact(raw);
  if (typed) return typed;
  if (!isRecord(raw) || typeof raw.type !== 'string' || raw.type.length === 0) {
    return null;
  }
  return { type: raw.type, title: asString(raw.title, raw.type), raw };
}

/** Defensive caps so a runaway plan can never freeze the tree. */
const MAX_PLAN_WORKFLOWS = 16;
const MAX_PLAN_STEPS = 64;

/** Coerce any input to a step complexity tag (`high` only when explicit). */
function asComplexity(v: unknown): SwarmStepComplexity {
  return v === 'high' ? 'high' : 'normal';
}

/** Narrow the planner's `workflows` array; drop entries without a `workflow` id. */
function narrowPlanWorkflows(v: unknown): SwarmPlanWorkflow[] {
  if (!Array.isArray(v)) return [];
  const out: SwarmPlanWorkflow[] = [];
  for (const w of v) {
    if (!isRecord(w)) continue;
    const workflow = asString(w.workflow);
    if (!workflow) continue;
    out.push({
      workflow,
      label: asString(w.label) || workflow,
      rationale: asString(w.rationale),
    });
    if (out.length >= MAX_PLAN_WORKFLOWS) break;
  }
  return out;
}

/** Narrow the planner's `steps` array; drop entries without an `id` + `agent`. */
function narrowPlanSteps(v: unknown): SwarmPlanStep[] {
  if (!Array.isArray(v)) return [];
  const out: SwarmPlanStep[] = [];
  for (const s of v) {
    if (!isRecord(s)) continue;
    const id = asString(s.id);
    const agent = asString(s.agent);
    if (!id || !agent) continue;
    out.push({
      id,
      workflow: asString(s.workflow),
      agent,
      label: asString(s.label) || agent,
      objective: asString(s.objective),
      complexity: asComplexity(s.complexity),
      model: asString(s.model),
    });
    if (out.length >= MAX_PLAN_STEPS) break;
  }
  return out;
}

/** Narrow a step_result's artifacts array (each via the artifact-event narrower). */
function narrowStepArtifacts(v: unknown): AssistantArtifact[] {
  if (!Array.isArray(v)) return [];
  const out: AssistantArtifact[] = [];
  for (const raw of v) {
    const a = narrowArtifactEvent(raw);
    if (a) out.push(a);
  }
  return out;
}

/**
 * Pretty-print a known model id (`claude-fable-5` → "Claude Fable 5",
 * `deepseek-v4-pro` → "DeepSeek V4 Pro"). Falls back to a title-cased,
 * de-hyphenated rendering so an unknown id still reads cleanly.
 */
export function prettyModelId(id: string): string {
  const raw = id.trim();
  if (!raw) return '';
  const KNOWN: Record<string, string> = {
    'claude-opus-4-8': 'Claude Opus 4.8',
    'claude-fable-5': 'Claude Fable 5',
    'claude-sonnet-4-5': 'Claude Sonnet 4.5',
    'claude-haiku-4-5': 'Claude Haiku 4.5',
    'deepseek-v4-pro': 'DeepSeek V4 Pro',
    'deepseek-v4-flash': 'DeepSeek V4 Flash',
    'deepseek-reasoner': 'DeepSeek Reasoner',
    'deepseek-chat': 'DeepSeek Chat',
  };
  const hit = KNOWN[raw.toLowerCase()];
  if (hit) return hit;
  return raw
    .split(/[-_]/g)
    .filter(Boolean)
    .map((part) =>
      /^v?\d/.test(part)
        ? part.toUpperCase()
        : part.charAt(0).toUpperCase() + part.slice(1),
    )
    .join(' ');
}

function narrowCitations(v: unknown): AssistantCitation[] {
  if (!Array.isArray(v)) return [];
  return v
    .filter(isRecord)
    .map((c) => ({
      type: c.type === 'passage' ? ('passage' as const) : ('entity' as const),
      id: asString(c.id),
      label: asString(c.label) || asString(c.id),
    }))
    .filter((c) => c.id.length > 0 || c.label.length > 0);
}

/**
 * Narrow a parsed JSON object to a typed assistant event, or `null` if it is
 * not a recognized frame. Never throws.
 */
export function narrowAssistantEvent(raw: unknown): AssistantSSEEvent | null {
  if (!isRecord(raw) || typeof raw.type !== 'string') return null;
  switch (raw.type) {
    case 'conversation': {
      const id = asString(raw.id);
      if (!id) return null;
      return { type: 'conversation', id, title: asString(raw.title) };
    }
    case 'agent_start': {
      const agent = asString(raw.agent);
      if (!agent) return null;
      return {
        type: 'agent_start',
        agent,
        label: asString(raw.label) || agent,
        model: asString(raw.model),
      };
    }
    case 'agent_end': {
      const agent = asString(raw.agent);
      if (!agent) return null;
      return { type: 'agent_end', agent };
    }
    case 'plan': {
      // Hierarchical swarm plan: workflows + steps. A plan with no usable steps
      // is not actionable — drop it so the turn renders as a non-swarm turn.
      const steps = narrowPlanSteps(raw.steps);
      if (steps.length === 0) return null;
      return {
        type: 'plan',
        strategy: asString(raw.strategy),
        workflows: narrowPlanWorkflows(raw.workflows),
        steps,
      };
    }
    case 'workflow_start': {
      const workflow = asString(raw.workflow);
      if (!workflow) return null;
      return { type: 'workflow_start', workflow, label: asString(raw.label) || workflow };
    }
    case 'workflow_end': {
      const workflow = asString(raw.workflow);
      if (!workflow) return null;
      return { type: 'workflow_end', workflow };
    }
    case 'step_start': {
      const id = asString(raw.id);
      const agent = asString(raw.agent);
      if (!id || !agent) return null;
      return {
        type: 'step_start',
        id,
        workflow: asString(raw.workflow),
        agent,
        label: asString(raw.label) || agent,
        objective: asString(raw.objective),
        complexity: asComplexity(raw.complexity),
        model: asString(raw.model),
      };
    }
    case 'step_result': {
      const id = asString(raw.id);
      if (!id) return null;
      return {
        type: 'step_result',
        id,
        summary: asString(raw.summary),
        artifacts: narrowStepArtifacts(raw.artifacts),
      };
    }
    case 'subagent_start': {
      const agent = asString(raw.agent);
      if (!agent) return null;
      return { type: 'subagent_start', agent, objective: asString(raw.objective) };
    }
    case 'subagent_end': {
      const agent = asString(raw.agent);
      if (!agent) return null;
      return { type: 'subagent_end', agent, objective: asString(raw.objective) };
    }
    case 'thought':
      return { type: 'thought', text: asString(raw.text) };
    case 'tool_call':
      return {
        type: 'tool_call',
        tool: asString(raw.tool, 'tool'),
        input: isRecord(raw.input) ? raw.input : {},
        ...(typeof raw.id === 'string' && raw.id ? { id: raw.id } : {}),
      };
    case 'tool_result':
      return {
        type: 'tool_result',
        tool: asString(raw.tool, 'tool'),
        summary: asString(raw.summary),
        ...(typeof raw.id === 'string' && raw.id ? { id: raw.id } : {}),
      };
    case 'artifact': {
      const artifact = narrowArtifactEvent(raw.artifact);
      if (!artifact) return null;
      // Capture a `{tool, params}` provenance hint from the raw payload (when
      // the backend reports which read-only tool produced it) so the renderer
      // can offer "refresh in place" controls.
      const provenance = readArtifactProvenanceHint(raw.artifact);
      return { type: 'artifact', artifact, provenance };
    }
    case 'token':
      return { type: 'token', text: asString(raw.text) };
    case 'citations':
      return { type: 'citations', citations: narrowCitations(raw.citations) };
    case 'done':
      return { type: 'done' };
    case 'error':
      return { type: 'error', message: asString(raw.message, 'Assistant error') };
    default:
      return null;
  }
}

/**
 * Parse a single SSE line into a typed event. Returns `null` for blank lines,
 * comment lines (`:`), non-`data:` fields, and any malformed JSON — so the hook
 * can ignore noise and keep streaming.
 */
export function parseAssistantSSELine(line: string): AssistantSSEEvent | null {
  const trimmed = line.trimEnd();
  if (!trimmed || trimmed.startsWith(':')) return null;
  if (!trimmed.startsWith('data:')) return null;
  const payload = trimmed.slice('data:'.length).trim();
  if (!payload || payload === '[DONE]') return null;
  try {
    return narrowAssistantEvent(JSON.parse(payload));
  } catch {
    return null;
  }
}

/**
 * Incremental SSE frame reader. Feed it raw decoded chunks (which may split a
 * frame across reads); it buffers and yields a typed event per complete
 * `\n\n`-delimited frame. Call `flush()` after the stream ends to drain a final
 * unterminated frame.
 */
export function createAssistantSSEParser() {
  let buffer = '';

  function drain(): AssistantSSEEvent[] {
    const events: AssistantSSEEvent[] = [];
    // Frames are separated by a blank line. Normalize CRLF first.
    const normalized = buffer.replace(/\r\n/g, '\n');
    const frames = normalized.split('\n\n');
    // Keep the trailing partial frame in the buffer.
    buffer = frames.pop() ?? '';
    for (const frame of frames) {
      for (const line of frame.split('\n')) {
        const event = parseAssistantSSELine(line);
        if (event) events.push(event);
      }
    }
    return events;
  }

  return {
    /** Feed a decoded chunk; returns any newly-complete events. */
    push(chunk: string): AssistantSSEEvent[] {
      buffer += chunk;
      return drain();
    },
    /** Drain any final buffered frame after the stream closes. */
    flush(): AssistantSSEEvent[] {
      if (!buffer.trim()) {
        buffer = '';
        return [];
      }
      const events: AssistantSSEEvent[] = [];
      for (const line of buffer.replace(/\r\n/g, '\n').split('\n')) {
        const event = parseAssistantSSELine(line);
        if (event) events.push(event);
      }
      buffer = '';
      return events;
    },
  };
}

export type AssistantSSEParser = ReturnType<typeof createAssistantSSEParser>;
