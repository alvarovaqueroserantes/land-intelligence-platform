/**
 * Agent Platform — operator-gated actions (Phase 3).
 *
 * Mirrors the merged FastAPI contract proxied by the BFF under
 * `/api/assistant-actions[...]`:
 *   • `GET  /api/v1/assistant/actions`         → catalog + budget + recent audit
 *   • `POST /api/v1/assistant/actions/propose` → a dry-run approval card
 *   • `POST /api/v1/assistant/actions/execute` → run the proposed action
 *
 * Every payload is narrowed defensively (exactly like `lib/api/conversations.ts`)
 * so an older / partial / actions-disabled backend never crashes the panel.
 * Actions are OFF by default server-side (`REOS_AGENT_ACTIONS_ENABLED=0`); the
 * `enabled` flag drives the panel's disabled state.
 */
import type { ChangeOpInput } from './changeset';
import { fetchJson } from './errors';

/* -------------------------------------------------------------------------- */
/* Types                                                                      */
/* -------------------------------------------------------------------------- */

/** Danger tier of an action — drives the badge color + the confirm gate. */
export type ActionDanger = 'low' | 'medium' | 'high';

export const ACTION_DANGERS: readonly ActionDanger[] = ['low', 'medium', 'high'] as const;

/** One entry in the action catalog. */
export interface ActionDescriptor {
  name: string;
  label: string;
  description: string;
  danger: ActionDanger;
  reversible: boolean;
}

/** One row of the recent action audit trail. */
export interface ActionAuditEntry {
  ts: string;
  phase: string;
  action: string;
  /** Any extra fields the backend attaches (status, summary, …). */
  extra: Record<string, unknown>;
}

/** The `GET /actions` snapshot: catalog + budget + audit. */
export interface ActionsCatalog {
  enabled: boolean;
  maxPerConversation: number;
  /** Remaining executes for this conversation; null when unbounded/unknown. */
  remaining: number | null;
  actions: ActionDescriptor[];
  recentAudit: ActionAuditEntry[];
}

/** A dry-run proposal (the approval card body). */
export interface ActionProposal {
  action: string;
  summary: string;
  danger: ActionDanger;
  reversible: boolean;
  /** Human cost/scope estimate (e.g. "~$40 · 12h cap"). */
  estimate: string;
  /** Resolved params / context lines for the card detail rows. */
  details: Record<string, unknown>;
  /**
   * Phase 3 — when present, this proposal resolves to a change-set: the panel
   * switches to the diff/apply stage (dry-run → DiffCards → ConfirmBar) instead
   * of the single-shot approval card. Absent for all classic actions.
   */
  changeSet?: ChangeOpInput[];
}

/** `POST /propose` result. */
export interface ProposeResult {
  ok: boolean;
  enabled: boolean;
  proposal: ActionProposal | null;
  error: string | null;
}

/** `POST /execute` result. */
export interface ExecuteResult {
  ok: boolean;
  summary: string;
  data: Record<string, unknown> | null;
  /** Remaining executes after this one; null when unbounded/unknown. */
  remaining: number | null;
  error: string | null;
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

/** A finite, non-negative integer, or null when absent/unbounded. */
function asNullableCount(v: unknown): number | null {
  if (typeof v === 'number' && Number.isFinite(v)) return Math.max(0, Math.round(v));
  return null;
}

function asDanger(v: unknown): ActionDanger {
  return v === 'low' || v === 'medium' || v === 'high' ? v : 'medium';
}

function normalizeDescriptor(raw: unknown): ActionDescriptor | null {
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

function normalizeAuditEntry(raw: unknown): ActionAuditEntry | null {
  if (!isRecord(raw)) return null;
  const action = asString(raw.action);
  if (!action) return null;
  const extra = { ...raw };
  delete extra.ts;
  delete extra.phase;
  delete extra.action;
  return {
    ts: asString(raw.ts),
    phase: asString(raw.phase),
    action,
    extra,
  };
}

export function normalizeActionsCatalog(raw: unknown): ActionsCatalog {
  const r = isRecord(raw) ? raw : {};
  const actions = Array.isArray(r.actions)
    ? r.actions.map(normalizeDescriptor).filter((a): a is ActionDescriptor => a !== null)
    : [];
  const recentAudit = Array.isArray(r.recentAudit)
    ? r.recentAudit.map(normalizeAuditEntry).filter((a): a is ActionAuditEntry => a !== null)
    : [];
  return {
    enabled: r.enabled === true,
    maxPerConversation: asNumber(r.maxPerConversation),
    remaining: asNullableCount(r.remaining),
    actions,
    recentAudit,
  };
}

function normalizeChangeOp(raw: unknown): ChangeOpInput | null {
  if (!isRecord(raw)) return null;
  const verb = raw.verb;
  const entity = raw.entity;
  if (verb !== 'create' && verb !== 'update' && verb !== 'delete') return null;
  if (
    entity !== 'kg_entity' &&
    entity !== 'kg_edge' &&
    entity !== 'candidate' &&
    entity !== 'portfolio_artifact'
  ) {
    return null;
  }
  return {
    verb,
    entity,
    args: isRecord(raw.args) ? raw.args : {},
    targetId: typeof raw.targetId === 'string' ? raw.targetId : null,
    summary: asString(raw.summary),
  };
}

function normalizeProposal(raw: unknown): ActionProposal | null {
  if (!isRecord(raw)) return null;
  const action = asString(raw.action);
  if (!action) return null;
  const changeSet = Array.isArray(raw.changeSet)
    ? raw.changeSet.map(normalizeChangeOp).filter((o): o is ChangeOpInput => o !== null)
    : undefined;
  return {
    action,
    summary: asString(raw.summary),
    danger: asDanger(raw.danger),
    reversible: raw.reversible === true,
    estimate: asString(raw.estimate),
    details: isRecord(raw.details) ? raw.details : {},
    ...(changeSet && changeSet.length > 0 ? { changeSet } : {}),
  };
}

export function normalizeProposeResult(raw: unknown): ProposeResult {
  const r = isRecord(raw) ? raw : {};
  const proposal = normalizeProposal(r.proposal);
  return {
    ok: r.ok === true && proposal !== null,
    enabled: r.enabled === true,
    proposal,
    error: typeof r.error === 'string' ? r.error : null,
  };
}

export function normalizeExecuteResult(raw: unknown): ExecuteResult {
  const r = isRecord(raw) ? raw : {};
  return {
    ok: r.ok === true,
    summary: asString(r.summary),
    data: isRecord(r.data) ? r.data : null,
    remaining: asNullableCount(r.remaining),
    error: typeof r.error === 'string' ? r.error : null,
  };
}

/* Exposed for unit tests — the pure narrowing without a fetch. */
export const __test = {
  normalizeActionsCatalog,
  normalizeProposeResult,
  normalizeExecuteResult,
};

/* -------------------------------------------------------------------------- */
/* Fetchers                                                                   */
/* -------------------------------------------------------------------------- */

const BASE = '/api/assistant-actions';

/** Load the action catalog + budget + recent audit for a conversation. */
export async function getActionsCatalog(conversationId?: string | null): Promise<ActionsCatalog> {
  const qs = conversationId
    ? `?conversationId=${encodeURIComponent(conversationId)}`
    : '';
  const payload = await fetchJson<unknown>(
    `${BASE}${qs}`,
    undefined,
    'Could not load actions',
  );
  return normalizeActionsCatalog(payload);
}

/** Dry-run an action with params → an approval card (never executes). */
export async function proposeAction(
  action: string,
  params: Record<string, unknown>,
): Promise<ProposeResult> {
  const payload = await fetchJson<unknown>(
    `${BASE}/propose`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, params }),
    },
    'Could not propose the action',
  );
  return normalizeProposeResult(payload);
}

/** Execute an approved action (operator-gated — may 401/403). */
export async function executeAction(
  action: string,
  params: Record<string, unknown>,
  conversationId?: string | null,
): Promise<ExecuteResult> {
  const payload = await fetchJson<unknown>(
    `${BASE}/execute`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        action,
        params,
        ...(conversationId ? { conversationId } : {}),
      }),
    },
    'Could not execute the action',
  );
  return normalizeExecuteResult(payload);
}
