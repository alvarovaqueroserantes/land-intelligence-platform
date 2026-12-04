/**
 * Assistant conversations — persistent, resumable chat threads.
 *
 * Mirrors the merged FastAPI CRUD/search contract
 * (`GET/PATCH/DELETE /api/v1/assistant/conversations[...]`) proxied by the BFF
 * under `/api/assistant-conversations`. Every payload is narrowed defensively
 * (exactly like `lib/api/swarm.ts`) so an older or partial backend never
 * crashes the sidebar or the resumed thread.
 *
 * `Turn.artifacts` reuse the assistant artifact union (the renderer draws the
 * ones it supports and ignores the rest — see `RENDERED_ARTIFACT_TYPES`).
 * `Turn.agentTrace` carries the raw `agent_start`/`agent_end` event objects so
 * a resumed thread can rebuild the agent-orchestration timeline.
 */
import { fetchJson } from './errors';
import {
  narrowArtifactEvent,
  type AssistantAgentEndEvent,
  type AssistantAgentStartEvent,
  type AssistantArtifact,
  type AssistantCitation,
  type AssistantPlanEvent,
  type AssistantProvider,
  type AssistantStepResultEvent,
  type AssistantStepStartEvent,
  type AssistantSubagentEndEvent,
  type AssistantSubagentStartEvent,
  type AssistantWorkflowEndEvent,
  type AssistantWorkflowStartEvent,
  type SwarmPlanAgent,
  type SwarmPlanStep,
  type SwarmPlanWorkflow,
  type SwarmStepComplexity,
} from './assistant';

/* -------------------------------------------------------------------------- */
/* Types                                                                      */
/* -------------------------------------------------------------------------- */

/**
 * A *legacy* flat swarm plan as persisted by a pre-hierarchy build (carries
 * `agents`, not `workflows` + `steps`). Retained so an old stored turn still
 * narrows; `buildSwarmTreeFromStored` ignores it (no `steps`) and the turn
 * degrades to the flat agent timeline.
 */
export interface LegacyPlanEvent {
  type: 'plan';
  strategy: string;
  agents: SwarmPlanAgent[];
}

/**
 * One persisted orchestration boundary within a turn. Carries the Planner
 * Master's hierarchical `plan` (workflows + steps) plus the `workflow_*` /
 * `step_*` boundaries, alongside the legacy agent / subagent boundaries, so a
 * resumed thread can rebuild the full planner → workflows → steps → tools tree
 * (new builds) or degrade gracefully (older builds).
 */
export type ConversationAgentEvent =
  | AssistantPlanEvent
  | LegacyPlanEvent
  | AssistantWorkflowStartEvent
  | AssistantWorkflowEndEvent
  | AssistantStepStartEvent
  | AssistantStepResultEvent
  | AssistantAgentStartEvent
  | AssistantAgentEndEvent
  | AssistantSubagentStartEvent
  | AssistantSubagentEndEvent;

/** One persisted tool invocation inside a stored turn. */
export interface TurnToolStep {
  tool: string;
  input: Record<string, unknown>;
  summary: string | null;
  /** The agent that ran this step (multi-agent mode), else null. */
  agent: string | null;
}

/** One stored conversation turn (user or assistant). */
export interface Turn {
  role: 'user' | 'assistant';
  content: string;
  toolSteps: TurnToolStep[];
  artifacts: AssistantArtifact[];
  citations: AssistantCitation[];
  /** The raw agent_start/agent_end boundary events, in order. */
  agentTrace: ConversationAgentEvent[];
}

/** A row in the conversation sidebar list. */
export interface ConversationSummary {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  pinned: boolean;
  provider: AssistantProvider;
  messageCount: number;
  preview: string;
}

/** A full conversation with its message thread. */
export interface Conversation {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  pinned: boolean;
  provider: AssistantProvider;
  messages: Turn[];
}

/* -------------------------------------------------------------------------- */
/* Agent Platform status (Inspector monitoring)                               */
/* -------------------------------------------------------------------------- */

/** Conversation-store health: which backend, is it reachable, how many stored. */
export interface AgentStatusStore {
  backend: string;
  reachable: boolean;
  conversationCount: number;
}

/** Orchestrator topology: full conversational swarm, multi-agent, or single. */
export type OrchestratorMode = 'swarm' | 'multi' | 'single';

/** Runtime posture chips — orchestrator on/off, default provider, memory/actions. */
export interface AgentStatusRuntime {
  orchestrator: boolean;
  /** Topology of the orchestrator (swarm > multi > single). */
  orchestratorMode: OrchestratorMode;
  providerDefault: string;
  memoryEnabled: boolean;
  actionsEnabled: boolean;
  /** Execution mode: durable LangGraph (`graph`) vs the structured loop. */
  runtime: 'graph' | 'loop' | '';
  /** How many memories the agent currently holds (when memory is on). */
  memoryCount: number;
}

/** One MCP tool exposed to the agent (in-memory FastMCP or external server). */
export interface AgentStatusMcpTool {
  server: string;
  name: string;
  description: string;
}

/** One skill the agent can run (a specialist pack with its own tools). */
export interface AgentStatusSkill {
  name: string;
  label: string;
  description: string;
  specialists: string[];
  tools: string[];
}

/** One operator-gated action surfaced in the capabilities block. */
export interface AgentStatusAction {
  name: string;
  label: string;
  description: string;
  danger: 'low' | 'medium' | 'high';
  reversible: boolean;
}

/** The model id bound to each swarm tier (planner/reason/fast/synthesis). */
export interface AgentStatusModels {
  planner: string;
  reason: string;
  fast: string;
  synthesis: string;
}

/** One workflow lane in the swarm summary (label + how many agents it holds). */
export interface AgentStatusSwarmWorkflow {
  name: string;
  label: string;
  agents: number;
}

/**
 * Compact swarm summary for the Monitoring panel: the workflow lanes, the total
 * agent count, and any active per-agent model overrides (`agentName → modelId`).
 * Empty (`workflows: []`, `agentCount: 0`) when the backend omits the block.
 */
export interface AgentStatusSwarm {
  workflows: AgentStatusSwarmWorkflow[];
  agentCount: number;
  overrides: Record<string, string>;
}

/** What the agent can do — MCP tools, skills, gated actions, model tiers, swarm. */
export interface AgentStatusCapabilities {
  mcpTools: AgentStatusMcpTool[];
  skills: AgentStatusSkill[];
  actions: AgentStatusAction[];
  /** Model id per swarm tier; empty strings when the backend omits a tier. */
  models: AgentStatusModels;
  /** The hierarchical swarm summary (workflows + agent count + overrides). */
  swarm: AgentStatusSwarm;
}

/** Roll-up LLM totals across every provider/model. */
export interface AgentStatusLlmTotals {
  calls: number;
  inputTokens: number;
  outputTokens: number;
  costUsd: number;
}

/** One provider/role bucket of LLM metrics (keyed by provider or `provider:model`). */
export interface AgentStatusLlmBucket {
  calls: number;
  failures: number;
  inputTokens: number;
  outputTokens: number;
  costUsd: number;
}

/** The full LLM-metrics slice the Inspector renders. */
export interface AgentStatusLlm {
  totals: AgentStatusLlmTotals;
  byProvider: Record<string, AgentStatusLlmBucket>;
  byRole: Record<string, AgentStatusLlmBucket>;
}

/** The Agent Platform observability snapshot for the Inspector. */
export interface AgentStatus {
  store: AgentStatusStore;
  runtime: AgentStatusRuntime;
  llm: AgentStatusLlm;
  capabilities: AgentStatusCapabilities;
}

/* -------------------------------------------------------------------------- */
/* Defensive narrowing                                                        */
/* -------------------------------------------------------------------------- */

function isRecord(v: unknown): v is Record<string, unknown> {
  return !!v && typeof v === 'object' && !Array.isArray(v);
}

function asString(v: unknown, fallback = ''): string {
  return typeof v === 'string' ? v : fallback;
}

function asNumber(v: unknown, fallback = 0): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

function asProvider(v: unknown): AssistantProvider {
  return v === 'claude' || v === 'deepseek' ? v : 'auto';
}

function asRole(v: unknown): 'user' | 'assistant' {
  return v === 'assistant' ? 'assistant' : 'user';
}

function normalizeCitations(v: unknown): AssistantCitation[] {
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

function normalizeArtifacts(v: unknown): AssistantArtifact[] {
  if (!Array.isArray(v)) return [];
  return v
    .map((a) => narrowArtifactEvent(a))
    .filter((a): a is AssistantArtifact => a !== null);
}

function normalizeToolSteps(v: unknown): TurnToolStep[] {
  if (!Array.isArray(v)) return [];
  return v.filter(isRecord).map((s) => ({
    tool: asString(s.tool, 'tool'),
    input: isRecord(s.input) ? s.input : {},
    summary: typeof s.summary === 'string' ? s.summary : null,
    agent: typeof s.agent === 'string' && s.agent.length > 0 ? s.agent : null,
  }));
}

/** Narrow one planned agent from a stored legacy `plan` boundary. */
function normalizePlanAgent(raw: unknown): SwarmPlanAgent | null {
  if (!isRecord(raw)) return null;
  const agent = asString(raw.agent);
  if (!agent) return null;
  const subtasks = Array.isArray(raw.subtasks)
    ? raw.subtasks.filter((s): s is string => typeof s === 'string' && s.trim().length > 0)
    : [];
  return {
    agent,
    label: asString(raw.label) || agent,
    rationale: asString(raw.rationale),
    subtasks,
  };
}

/** Narrow one workflow lane from a stored hierarchical `plan` boundary. */
function normalizePlanWorkflow(raw: unknown): SwarmPlanWorkflow | null {
  if (!isRecord(raw)) return null;
  const workflow = asString(raw.workflow);
  if (!workflow) return null;
  return {
    workflow,
    label: asString(raw.label) || workflow,
    rationale: asString(raw.rationale),
  };
}

function asComplexity(v: unknown): SwarmStepComplexity {
  return v === 'high' ? 'high' : 'normal';
}

/** Narrow one step from a stored hierarchical `plan` boundary. */
function normalizePlanStep(raw: unknown): SwarmPlanStep | null {
  if (!isRecord(raw)) return null;
  const id = asString(raw.id);
  const agent = asString(raw.agent);
  if (!id || !agent) return null;
  return {
    id,
    workflow: asString(raw.workflow),
    agent,
    label: asString(raw.label) || agent,
    objective: asString(raw.objective),
    complexity: asComplexity(raw.complexity),
    model: asString(raw.model),
  };
}

function normalizeAgentTrace(v: unknown): ConversationAgentEvent[] {
  if (!Array.isArray(v)) return [];
  const out: ConversationAgentEvent[] = [];
  for (const raw of v) {
    if (!isRecord(raw)) continue;
    if (raw.type === 'plan') {
      // Hierarchical plan (workflows + steps) is preferred; fall back to the
      // legacy flat plan (agents) so an older stored turn still narrows.
      const steps = Array.isArray(raw.steps)
        ? raw.steps.map(normalizePlanStep).filter((s): s is SwarmPlanStep => s !== null)
        : [];
      if (steps.length > 0) {
        const workflows = Array.isArray(raw.workflows)
          ? raw.workflows
              .map(normalizePlanWorkflow)
              .filter((w): w is SwarmPlanWorkflow => w !== null)
          : [];
        out.push({ type: 'plan', strategy: asString(raw.strategy), workflows, steps });
        continue;
      }
      const agents = Array.isArray(raw.agents)
        ? raw.agents.map(normalizePlanAgent).filter((a): a is SwarmPlanAgent => a !== null)
        : [];
      if (agents.length === 0) continue;
      out.push({ type: 'plan', strategy: asString(raw.strategy), agents });
      continue;
    }
    if (raw.type === 'workflow_start') {
      const workflow = asString(raw.workflow);
      if (!workflow) continue;
      out.push({ type: 'workflow_start', workflow, label: asString(raw.label) || workflow });
      continue;
    }
    if (raw.type === 'workflow_end') {
      const workflow = asString(raw.workflow);
      if (!workflow) continue;
      out.push({ type: 'workflow_end', workflow });
      continue;
    }
    if (raw.type === 'step_start') {
      const step = normalizePlanStep(raw);
      if (!step) continue;
      out.push({ type: 'step_start', ...step });
      continue;
    }
    if (raw.type === 'step_result') {
      const id = asString(raw.id);
      if (!id) continue;
      out.push({
        type: 'step_result',
        id,
        summary: asString(raw.summary),
        artifacts: normalizeArtifacts(raw.artifacts),
      });
      continue;
    }
    const agent = asString(raw.agent);
    if (!agent) continue;
    if (raw.type === 'agent_start') {
      out.push({
        type: 'agent_start',
        agent,
        label: asString(raw.label) || agent,
        model: asString(raw.model),
      });
    } else if (raw.type === 'agent_end') {
      out.push({ type: 'agent_end', agent });
    } else if (raw.type === 'subagent_start') {
      out.push({ type: 'subagent_start', agent, objective: asString(raw.objective) });
    } else if (raw.type === 'subagent_end') {
      out.push({ type: 'subagent_end', agent, objective: asString(raw.objective) });
    }
  }
  return out;
}

/** Narrow a single stored turn. Skips a turn with no usable content/steps. */
export function normalizeTurn(raw: unknown): Turn | null {
  if (!isRecord(raw)) return null;
  return {
    role: asRole(raw.role),
    content: asString(raw.content),
    toolSteps: normalizeToolSteps(raw.toolSteps),
    artifacts: normalizeArtifacts(raw.artifacts),
    citations: normalizeCitations(raw.citations),
    agentTrace: normalizeAgentTrace(raw.agentTrace),
  };
}

/** Narrow a sidebar summary record. Returns null without a usable id. */
export function normalizeConversationSummary(raw: unknown): ConversationSummary | null {
  if (!isRecord(raw)) return null;
  const id = asString(raw.id);
  if (!id) return null;
  const createdAt = asString(raw.createdAt);
  const updatedAt = asString(raw.updatedAt) || createdAt;
  return {
    id,
    title: asString(raw.title) || 'Untitled chat',
    createdAt,
    updatedAt,
    pinned: raw.pinned === true,
    provider: asProvider(raw.provider),
    messageCount: asNumber(raw.messageCount),
    preview: asString(raw.preview),
  };
}

/** Narrow a full conversation record. Returns null without a usable id. */
export function normalizeConversation(raw: unknown): Conversation | null {
  if (!isRecord(raw)) return null;
  const id = asString(raw.id);
  if (!id) return null;
  const createdAt = asString(raw.createdAt);
  const updatedAt = asString(raw.updatedAt) || createdAt;
  const messages = Array.isArray(raw.messages)
    ? raw.messages.map((m) => normalizeTurn(m)).filter((m): m is Turn => m !== null)
    : [];
  return {
    id,
    title: asString(raw.title) || 'Untitled chat',
    createdAt,
    updatedAt,
    pinned: raw.pinned === true,
    provider: asProvider(raw.provider),
    messages,
  };
}

function narrowSummaryList(payload: unknown): ConversationSummary[] {
  const list = isRecord(payload) && Array.isArray(payload.conversations)
    ? payload.conversations
    : [];
  return list
    .map((c) => normalizeConversationSummary(c))
    .filter((c): c is ConversationSummary => c !== null);
}

/** One LLM bucket from `byProvider` / `byRole` (extra keys are ignored). */
function normalizeLlmBucket(raw: unknown): AgentStatusLlmBucket {
  const r = isRecord(raw) ? raw : {};
  return {
    calls: asNumber(r.calls),
    failures: asNumber(r.failures),
    inputTokens: asNumber(r.input_tokens),
    outputTokens: asNumber(r.output_tokens),
    costUsd: asNumber(r.cost_usd),
  };
}

/** Narrow a keyed map of LLM buckets (`byProvider` / `byRole`). */
function normalizeLlmBuckets(raw: unknown): Record<string, AgentStatusLlmBucket> {
  if (!isRecord(raw)) return {};
  const out: Record<string, AgentStatusLlmBucket> = {};
  for (const [key, value] of Object.entries(raw)) {
    if (!key) continue;
    out[key] = normalizeLlmBucket(value);
  }
  return out;
}

function asStringArray(v: unknown): string[] {
  if (!Array.isArray(v)) return [];
  return v.filter((x): x is string => typeof x === 'string' && x.length > 0);
}

function asDanger(v: unknown): 'low' | 'medium' | 'high' {
  return v === 'low' || v === 'high' ? v : v === 'medium' ? 'medium' : 'medium';
}

function normalizeMcpTool(raw: unknown): AgentStatusMcpTool | null {
  if (!isRecord(raw)) return null;
  const name = asString(raw.name);
  if (!name) return null;
  return { server: asString(raw.server), name, description: asString(raw.description) };
}

function normalizeSkill(raw: unknown): AgentStatusSkill | null {
  if (!isRecord(raw)) return null;
  const name = asString(raw.name);
  if (!name) return null;
  return {
    name,
    label: asString(raw.label) || name,
    description: asString(raw.description),
    specialists: asStringArray(raw.specialists),
    tools: asStringArray(raw.tools),
  };
}

function normalizeCapabilityAction(raw: unknown): AgentStatusAction | null {
  if (!isRecord(raw)) return null;
  const name = asString(raw.name);
  if (!name) return null;
  return {
    name,
    label: asString(raw.label) || name,
    description: asString(raw.description),
    danger: asDanger(raw.danger),
    reversible: raw.reversible === true,
  };
}

/** Narrow the model-tiers map; absent tiers fall back to empty strings. */
function normalizeModels(raw: unknown): AgentStatusModels {
  const r = isRecord(raw) ? raw : {};
  return {
    planner: asString(r.planner),
    reason: asString(r.reason),
    fast: asString(r.fast),
    synthesis: asString(r.synthesis),
  };
}

/** Narrow one swarm workflow-summary row; drop entries without a `name`. */
function normalizeSwarmWorkflow(raw: unknown): AgentStatusSwarmWorkflow | null {
  if (!isRecord(raw)) return null;
  const name = asString(raw.name);
  if (!name) return null;
  return { name, label: asString(raw.label) || name, agents: asNumber(raw.agents) };
}

/** Narrow the swarm summary (workflows + agent count + per-agent overrides). */
function normalizeSwarm(raw: unknown): AgentStatusSwarm {
  const r = isRecord(raw) ? raw : {};
  const overrides: Record<string, string> = {};
  if (isRecord(r.overrides)) {
    for (const [key, value] of Object.entries(r.overrides)) {
      if (key && typeof value === 'string' && value.length > 0) overrides[key] = value;
    }
  }
  return {
    workflows: Array.isArray(r.workflows)
      ? r.workflows
          .map(normalizeSwarmWorkflow)
          .filter((w): w is AgentStatusSwarmWorkflow => w !== null)
      : [],
    agentCount: asNumber(r.agentCount),
    overrides,
  };
}

/** Narrow the capabilities block (MCP tools, skills, gated actions, models, swarm). */
function normalizeCapabilities(raw: unknown): AgentStatusCapabilities {
  const r = isRecord(raw) ? raw : {};
  return {
    mcpTools: Array.isArray(r.mcpTools)
      ? r.mcpTools.map(normalizeMcpTool).filter((t): t is AgentStatusMcpTool => t !== null)
      : [],
    skills: Array.isArray(r.skills)
      ? r.skills.map(normalizeSkill).filter((s): s is AgentStatusSkill => s !== null)
      : [],
    actions: Array.isArray(r.actions)
      ? r.actions.map(normalizeCapabilityAction).filter((a): a is AgentStatusAction => a !== null)
      : [],
    models: normalizeModels(r.models),
    swarm: normalizeSwarm(r.swarm),
  };
}

function asRuntimeMode(v: unknown): 'graph' | 'loop' | '' {
  return v === 'graph' || v === 'loop' ? v : '';
}

function asOrchestratorMode(v: unknown): OrchestratorMode {
  return v === 'swarm' || v === 'multi' || v === 'single' ? v : 'single';
}

/**
 * Narrow the Agent Platform status snapshot defensively — an older or partial
 * backend (e.g. missing `llm` when telemetry is unavailable) never crashes the
 * Inspector; every slice falls back to a safe, zeroed default.
 */
export function normalizeAgentStatus(raw: unknown): AgentStatus {
  const r = isRecord(raw) ? raw : {};
  const store = isRecord(r.store) ? r.store : {};
  const runtime = isRecord(r.runtime) ? r.runtime : {};
  const llm = isRecord(r.llm) ? r.llm : {};
  const totals = isRecord(llm.totals) ? llm.totals : {};
  return {
    store: {
      backend: asString(store.backend, 'json'),
      reachable: store.reachable === true,
      conversationCount: asNumber(store.conversationCount),
    },
    runtime: {
      orchestrator: runtime.orchestrator === true,
      orchestratorMode: asOrchestratorMode(runtime.orchestratorMode),
      providerDefault: asString(runtime.providerDefault, 'auto'),
      memoryEnabled: runtime.memoryEnabled === true,
      actionsEnabled: runtime.actionsEnabled === true,
      runtime: asRuntimeMode(runtime.runtime),
      memoryCount: asNumber(runtime.memoryCount),
    },
    llm: {
      totals: {
        calls: asNumber(totals.calls),
        inputTokens: asNumber(totals.input_tokens),
        outputTokens: asNumber(totals.output_tokens),
        costUsd: asNumber(totals.cost_usd),
      },
      byProvider: normalizeLlmBuckets(llm.byProvider),
      byRole: normalizeLlmBuckets(llm.byRole),
    },
    capabilities: normalizeCapabilities(r.capabilities),
  };
}

/* Exposed for unit tests — the pure narrowing without a fetch. */
export const __test = {
  normalizeConversationSummary,
  normalizeConversation,
  normalizeTurn,
  narrowSummaryList,
  normalizeAgentStatus,
};

/* -------------------------------------------------------------------------- */
/* Fetchers                                                                   */
/* -------------------------------------------------------------------------- */

const BASE = '/api/assistant-conversations';

/** List recent conversations (pinned-first, as returned by the backend). */
export async function listConversations(limit = 50): Promise<ConversationSummary[]> {
  const payload = await fetchJson<unknown>(
    `${BASE}?limit=${encodeURIComponent(String(limit))}`,
    undefined,
    'Could not load conversations',
  );
  return narrowSummaryList(payload);
}

/** Full-text search across conversation titles + content. */
export async function searchConversations(
  query: string,
  limit = 50,
): Promise<ConversationSummary[]> {
  const params = new URLSearchParams({ q: query, limit: String(limit) });
  const payload = await fetchJson<unknown>(
    `${BASE}/search?${params.toString()}`,
    undefined,
    'Could not search conversations',
  );
  return narrowSummaryList(payload);
}

/** Load one conversation's full thread (for resume). */
export async function getConversation(id: string): Promise<Conversation> {
  const payload = await fetchJson<unknown>(
    `${BASE}/${encodeURIComponent(id)}`,
    undefined,
    'Could not load the conversation',
  );
  const conversation = normalizeConversation(payload);
  if (!conversation) {
    throw new Error('Conversation not found');
  }
  return conversation;
}

export interface PatchConversationInput {
  title?: string;
  pinned?: boolean;
}

/** Rename and/or pin a conversation. */
export async function patchConversation(
  id: string,
  patch: PatchConversationInput,
): Promise<Conversation> {
  const payload = await fetchJson<unknown>(
    `${BASE}/${encodeURIComponent(id)}`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    },
    'Could not update the conversation',
  );
  const conversation = normalizeConversation(payload);
  if (!conversation) {
    throw new Error('Conversation update failed');
  }
  return conversation;
}

/** Delete a conversation. */
export async function deleteConversation(id: string): Promise<boolean> {
  const payload = await fetchJson<{ deleted?: unknown }>(
    `${BASE}/${encodeURIComponent(id)}`,
    { method: 'DELETE' },
    'Could not delete the conversation',
  );
  return payload?.deleted === true;
}

/** Fetch the Agent Platform observability snapshot for the Inspector. */
export async function getAssistantStatus(): Promise<AgentStatus> {
  const payload = await fetchJson<unknown>(
    '/api/assistant-status',
    undefined,
    'Could not load agent status',
  );
  return normalizeAgentStatus(payload);
}
