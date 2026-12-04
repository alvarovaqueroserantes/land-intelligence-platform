/**
 * Developer Agent Console — the swarm hierarchy (Planner Master → Workflows →
 * Agents), each agent's system prompt + description + tools + model, and the
 * one-click model override (persisted).
 *
 * Mirrors the merged FastAPI contract proxied by the BFF under
 * `/api/assistant-agents`:
 *   • `GET    /api/v1/assistant/agents`                 → the full hierarchy
 *   • `GET    /api/v1/assistant/agents/models`          → selectable models
 *   • `PATCH  /api/v1/assistant/agents/{name}` `{model}` → pin (or `auto` clears)
 *   • `DELETE /api/v1/assistant/agents/{name}`          → clear the override
 *
 * Every payload is narrowed defensively (exactly like `lib/api/conversations.ts`)
 * so an older or partial backend never crashes the console.
 */
import { fetchJson } from './errors';

/* -------------------------------------------------------------------------- */
/* Types                                                                      */
/* -------------------------------------------------------------------------- */

/** A step's compute weight — the agent's default routing tier. */
export type AgentComplexity = 'normal' | 'high';

/** Canonical model tier (Phase 2 unified catalog). */
export type AgentTier = 'low' | 'medium' | 'high';

/** Which system an agent belongs to. */
export type AgentSystem = 'assistant' | 'discovery' | 'tribunal';

/** The operator-editable patch (all fields optional; empty string clears). */
export interface AgentPatch {
  model?: string;
  tier?: AgentTier;
  role?: string;
  system_prompt?: string;
  tools?: string[];
  stage?: string;
}

/** The Planner Master node — the root of the swarm hierarchy. */
export interface AgentMaster {
  label: string;
  description: string;
  systemPrompt: string;
  model: string;
}

/** One agent in a workflow — the leaf with a tunable model. */
export interface AgentRow {
  name: string;
  label: string;
  workflow: string;
  description: string;
  systemPrompt: string;
  tools: string[];
  defaultModel: string;
  complexityDefault: AgentComplexity;
  /** The pinned model id, or null when running on the dynamic policy. */
  override: string | null;
  /** What WOULD run at the agent's default complexity (pin/complexity/default). */
  effectiveModel: string;
  /* Phase 2 catalog fields (optional; older backends omit them). */
  tier?: AgentTier;
  role?: string;
  kind?: string;
  autonomy?: string;
  stage?: string | null;
  system?: AgentSystem;
}

/** A discovery-stage / tribunal-board / specialist definition row. */
export interface AgentDefinitionRow {
  name: string;
  label: string;
  system: AgentSystem;
  description: string;
  /** The prompt OVERRIDE (null ⇒ the code default prompt is used). */
  systemPrompt: string | null;
  systemPromptIsOverride: boolean;
  tools: string[];
  kind: string;
  autonomy: string;
  tier: AgentTier;
  seedTier: AgentTier;
  role: string;
  stage: string | null;
  model: string | null;
}

/** One workflow lane — a description, a model, and the agents it holds. */
export interface AgentWorkflow {
  name: string;
  label: string;
  description: string;
  systemPrompt: string;
  model: string;
  agents: AgentRow[];
}

/** Whether the catalog governs each system right now (edits take effect). */
export interface AgentGovernance {
  assistant: boolean;
  tribunal: boolean;
  discovery: boolean;
}

/** The full Agent Console overview: master → workflows → agents + the model menu. */
export interface AgentsOverview {
  master: AgentMaster;
  workflows: AgentWorkflow[];
  availableModels: string[];
  /* Phase 2 unified-catalog sections (optional; default to []). */
  assistantSpecialists: AgentDefinitionRow[];
  discoveryStages: AgentDefinitionRow[];
  discoverySpecialists: AgentDefinitionRow[];
  tribunalBoard: AgentDefinitionRow[];
  tiers: AgentTier[];
  /* Backbone editor vocabularies (optional; older backends omit them). */
  governance: AgentGovernance;
  availableTools: string[];
  stages: string[];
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

function asStringArray(v: unknown): string[] {
  if (!Array.isArray(v)) return [];
  return v.filter((x): x is string => typeof x === 'string' && x.length > 0);
}

function asComplexity(v: unknown): AgentComplexity {
  return v === 'high' ? 'high' : 'normal';
}

function asTier(v: unknown, fallback: AgentTier = 'medium'): AgentTier {
  return v === 'low' || v === 'medium' || v === 'high' ? v : fallback;
}

function normalizeMaster(raw: unknown): AgentMaster {
  const r = isRecord(raw) ? raw : {};
  return {
    label: asString(r.label) || 'Planner Master',
    description: asString(r.description),
    systemPrompt: asString(r.systemPrompt),
    model: asString(r.model),
  };
}

/** Narrow one agent row; returns null without a usable `name`. */
export function normalizeAgentRow(raw: unknown): AgentRow | null {
  if (!isRecord(raw)) return null;
  const name = asString(raw.name);
  if (!name) return null;
  const override = typeof raw.override === 'string' && raw.override.length > 0 ? raw.override : null;
  return {
    name,
    label: asString(raw.label) || name,
    workflow: asString(raw.workflow),
    description: asString(raw.description),
    systemPrompt: asString(raw.systemPrompt),
    tools: asStringArray(raw.tools),
    defaultModel: asString(raw.defaultModel),
    complexityDefault: asComplexity(raw.complexityDefault),
    override,
    effectiveModel: asString(raw.effectiveModel) || asString(raw.defaultModel),
    tier: asTier(raw.tier),
    role: asString(raw.role),
    kind: asString(raw.kind) || 'subagent',
    autonomy: asString(raw.autonomy) || 'hybrid',
    stage: typeof raw.stage === 'string' && raw.stage.length > 0 ? raw.stage : null,
    system: raw.system === 'discovery' || raw.system === 'tribunal' ? raw.system : 'assistant',
  };
}

/** Narrow one definition row (discovery / tribunal / specialist); null without name. */
export function normalizeAgentDefinition(raw: unknown): AgentDefinitionRow | null {
  if (!isRecord(raw)) return null;
  const name = asString(raw.name);
  if (!name) return null;
  const sys = raw.system;
  const system: AgentSystem =
    sys === 'discovery' || sys === 'tribunal' || sys === 'assistant' ? sys : 'discovery';
  return {
    name,
    label: asString(raw.label) || name,
    system,
    description: asString(raw.description),
    systemPrompt: typeof raw.systemPrompt === 'string' ? raw.systemPrompt : null,
    systemPromptIsOverride: raw.systemPromptIsOverride === true,
    tools: asStringArray(raw.tools),
    kind: asString(raw.kind) || 'subagent',
    autonomy: asString(raw.autonomy) || 'hybrid',
    tier: asTier(raw.tier),
    seedTier: asTier(raw.seedTier, asTier(raw.tier)),
    role: asString(raw.role),
    stage: typeof raw.stage === 'string' && raw.stage.length > 0 ? raw.stage : null,
    model: typeof raw.model === 'string' && raw.model.length > 0 ? raw.model : null,
  };
}

function asDefinitionArray(v: unknown): AgentDefinitionRow[] {
  return Array.isArray(v)
    ? v.map(normalizeAgentDefinition).filter((d): d is AgentDefinitionRow => d !== null)
    : [];
}

/** Narrow one workflow lane; returns null without a usable `name`. */
function normalizeWorkflow(raw: unknown): AgentWorkflow | null {
  if (!isRecord(raw)) return null;
  const name = asString(raw.name);
  if (!name) return null;
  return {
    name,
    label: asString(raw.label) || name,
    description: asString(raw.description),
    systemPrompt: asString(raw.systemPrompt),
    model: asString(raw.model),
    agents: Array.isArray(raw.agents)
      ? raw.agents.map(normalizeAgentRow).filter((a): a is AgentRow => a !== null)
      : [],
  };
}

/** Narrow the full overview defensively (master + workflows + available models). */
export function normalizeAgentsOverview(raw: unknown): AgentsOverview {
  const r = isRecord(raw) ? raw : {};
  return {
    master: normalizeMaster(r.master),
    workflows: Array.isArray(r.workflows)
      ? r.workflows.map(normalizeWorkflow).filter((w): w is AgentWorkflow => w !== null)
      : [],
    availableModels: asStringArray(r.availableModels),
    assistantSpecialists: asDefinitionArray(r.assistantSpecialists),
    discoveryStages: asDefinitionArray(r.discoveryStages),
    discoverySpecialists: asDefinitionArray(r.discoverySpecialists),
    tribunalBoard: asDefinitionArray(r.tribunalBoard),
    tiers: Array.isArray(r.tiers)
      ? (r.tiers.filter((t) => t === 'low' || t === 'medium' || t === 'high') as AgentTier[])
      : ['low', 'medium', 'high'],
    governance: normalizeGovernance(r.governance),
    availableTools: asStringArray(r.availableTools),
    stages: asStringArray(r.stages),
  };
}

function normalizeGovernance(raw: unknown): AgentGovernance {
  const r = isRecord(raw) ? raw : {};
  return {
    assistant: r.assistant === true,
    tribunal: r.tribunal === true,
    discovery: r.discovery === true,
  };
}

/* Exposed for unit tests — the pure narrowing without a fetch. */
export const __test = { normalizeAgentsOverview, normalizeAgentRow };

/* -------------------------------------------------------------------------- */
/* Fetchers                                                                   */
/* -------------------------------------------------------------------------- */

const BASE = '/api/assistant-agents';

/** Load the swarm hierarchy + available models for the Agent Console. */
export async function getAgentsOverview(): Promise<AgentsOverview> {
  const payload = await fetchJson<unknown>(BASE, undefined, 'Could not load the agent console');
  return normalizeAgentsOverview(payload);
}

/** Load the selectable models (a thinner alternative to the overview's list). */
export async function listAgentModels(): Promise<string[]> {
  const payload = await fetchJson<unknown>(
    `${BASE}/models`,
    undefined,
    'Could not load the model list',
  );
  return isRecord(payload) ? asStringArray(payload.models) : [];
}

/**
 * Pin an agent's model (persisted). Pass `auto` to clear the override (the
 * backend treats `''`/`auto` as a clear). Returns the refreshed agent row.
 */
export async function setAgentModel(name: string, model: string): Promise<AgentRow> {
  const payload = await fetchJson<unknown>(
    `${BASE}/${encodeURIComponent(name)}`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model }),
    },
    'Could not update the agent model',
  );
  const agent = isRecord(payload) ? normalizeAgentRow(payload.agent) : null;
  if (!agent) throw new Error('Agent model update failed');
  return agent;
}

/** Clear an agent's model override (back to the dynamic policy). */
export async function clearAgentModel(name: string): Promise<AgentRow> {
  const payload = await fetchJson<unknown>(
    `${BASE}/${encodeURIComponent(name)}`,
    { method: 'DELETE' },
    'Could not clear the agent model',
  );
  const agent = isRecord(payload) ? normalizeAgentRow(payload.agent) : null;
  if (!agent) throw new Error('Agent model clear failed');
  return agent;
}

/**
 * Update any of an agent's operator-editable catalog fields (tier / role /
 * system_prompt / tools / stage / model). Returns the refreshed row — as an
 * `AgentRow` for assistant agents, or an `AgentDefinitionRow` for discovery /
 * tribunal definitions (the caller narrows via the `system` field).
 */
export async function updateAgent(
  name: string,
  patch: AgentPatch,
): Promise<AgentRow | AgentDefinitionRow> {
  const payload = await fetchJson<unknown>(
    `${BASE}/${encodeURIComponent(name)}`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    },
    'Could not update the agent',
  );
  const raw = isRecord(payload) ? payload.agent : null;
  const row = normalizeAgentRow(raw) ?? normalizeAgentDefinition(raw);
  if (!row) throw new Error('Agent update failed');
  return row;
}

/** Update a discovery / tribunal definition; returns the refreshed definition row. */
export async function updateDefinition(
  name: string,
  patch: AgentPatch,
): Promise<AgentDefinitionRow> {
  const payload = await fetchJson<unknown>(
    `${BASE}/${encodeURIComponent(name)}`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    },
    'Could not update the definition',
  );
  const def = isRecord(payload) ? normalizeAgentDefinition(payload.agent) : null;
  if (!def) throw new Error('Definition update failed');
  return def;
}
