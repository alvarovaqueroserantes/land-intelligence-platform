/**
 * Agent Platform — change-set engine (Phase 3, dark launch).
 *
 * Mirrors the FastAPI contract proxied by the BFF under `/api/assistant-actions`:
 *   • `POST /api/v1/assistant/changeset/dry-run` → preview + per-op diff
 *   • `POST /api/v1/assistant/changeset/apply`   → atomic apply (snapshot + audit)
 *   • `POST /api/v1/assistant/changeset/undo`    → operator-only restore
 *
 * Every payload is narrowed defensively so an older / disabled backend never
 * crashes the panel. The engine is OFF by default server-side (needs BOTH
 * `REOS_AGENT_ACTIONS_ENABLED=1` and `REOS_CHANGESET_ENGINE=1`); the `enabled`
 * flag drives the panel's disabled state.
 *
 * IMPORTANT: the per-row valuation delta is computed **server-side** by the
 * deterministic land-valuation specialist — this module only renders it. There is
 * no TS valuation mirror ("no AI calculates money").
 */
import { fetchJson } from './errors';

/* -------------------------------------------------------------------------- */
/* Types                                                                      */
/* -------------------------------------------------------------------------- */

export type ChangeVerb = 'create' | 'update' | 'delete';
export type ChangeEntity = 'kg_entity' | 'kg_edge' | 'candidate' | 'portfolio_artifact';

/** One staged mutation the caller sends to dry-run / apply. */
export interface ChangeOpInput {
  verb: ChangeVerb;
  entity: ChangeEntity;
  args?: Record<string, unknown>;
  targetId?: string | null;
  summary?: string;
}

/** Server-computed deterministic valuation delta for one diff row. */
export interface ValuationDelta {
  gdvBefore: number | null;
  gdvAfter: number | null;
  investmentScoreBefore: number | null;
  investmentScoreAfter: number | null;
}

/** One before/after preview row. */
export interface DiffRow {
  index: number;
  verb: ChangeVerb;
  entity: ChangeEntity;
  targetId: string | null;
  summary: string;
  before: Record<string, unknown> | null;
  after: Record<string, unknown> | null;
  changedFields: string[];
  valuation: ValuationDelta | null;
}

export interface DryRunResult {
  ok: boolean;
  enabled: boolean;
  failedIndex: number | null;
  error: string | null;
  rows: DiffRow[];
}

export interface ApplyChangeSetResult {
  ok: boolean;
  enabled: boolean;
  appliedCount: number;
  snapshotId: string | null;
  auditId: string | null;
  error: string | null;
}

export interface UndoResult {
  ok: boolean;
  enabled: boolean;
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

function asNullableNumber(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

function asVerb(v: unknown): ChangeVerb {
  return v === 'create' || v === 'update' || v === 'delete' ? v : 'update';
}

function asEntity(v: unknown): ChangeEntity {
  return v === 'kg_entity' || v === 'kg_edge' || v === 'candidate' || v === 'portfolio_artifact'
    ? v
    : 'kg_entity';
}

function normalizeValuation(raw: unknown): ValuationDelta | null {
  if (!isRecord(raw)) return null;
  return {
    gdvBefore: asNullableNumber(raw.gdvBefore),
    gdvAfter: asNullableNumber(raw.gdvAfter),
    investmentScoreBefore: asNullableNumber(raw.investmentScoreBefore),
    investmentScoreAfter: asNullableNumber(raw.investmentScoreAfter),
  };
}

function normalizeRow(raw: unknown, index: number): DiffRow {
  const r = isRecord(raw) ? raw : {};
  return {
    index: asNumber(r.index, index),
    verb: asVerb(r.verb),
    entity: asEntity(r.entity),
    targetId: typeof r.targetId === 'string' ? r.targetId : null,
    summary: asString(r.summary),
    before: isRecord(r.before) ? r.before : null,
    after: isRecord(r.after) ? r.after : null,
    changedFields: Array.isArray(r.changedFields)
      ? r.changedFields.filter((f): f is string => typeof f === 'string')
      : [],
    valuation: normalizeValuation(r.valuation),
  };
}

export function normalizeDryRun(raw: unknown): DryRunResult {
  const r = isRecord(raw) ? raw : {};
  const diff = isRecord(r.diff) ? r.diff : {};
  const rows = Array.isArray(diff.rows) ? diff.rows.map((row, i) => normalizeRow(row, i)) : [];
  return {
    ok: r.ok === true,
    enabled: r.enabled !== false,
    failedIndex: typeof r.failedIndex === 'number' ? r.failedIndex : null,
    error: typeof r.error === 'string' ? r.error : null,
    rows,
  };
}

export function normalizeApply(raw: unknown): ApplyChangeSetResult {
  const r = isRecord(raw) ? raw : {};
  return {
    ok: r.ok === true,
    enabled: r.enabled !== false,
    appliedCount: asNumber(r.appliedCount),
    snapshotId: typeof r.snapshotId === 'string' ? r.snapshotId : null,
    auditId: typeof r.auditId === 'string' ? r.auditId : null,
    error: typeof r.error === 'string' ? r.error : null,
  };
}

export function normalizeUndo(raw: unknown): UndoResult {
  const r = isRecord(raw) ? raw : {};
  return {
    ok: r.ok === true,
    enabled: r.enabled !== false,
    error: typeof r.error === 'string' ? r.error : null,
  };
}

/* Exposed for unit tests — pure narrowing without a fetch. */
export const __test = { normalizeDryRun, normalizeApply, normalizeUndo, normalizeRow };

/* -------------------------------------------------------------------------- */
/* Fetchers                                                                   */
/* -------------------------------------------------------------------------- */

const BASE = '/api/assistant-actions';

export interface ChangeSetContext {
  runRef?: string | null;
  registryPath?: string | null;
  conversationId?: string | null;
}

export async function dryRunChangeSet(
  ops: ChangeOpInput[],
  ctx: ChangeSetContext = {},
): Promise<DryRunResult> {
  const payload = await fetchJson<unknown>(
    `${BASE}/dry-run`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ops, runRef: ctx.runRef, registryPath: ctx.registryPath }),
    },
    'Could not preview the change-set',
  );
  return normalizeDryRun(payload);
}

export async function applyChangeSet(
  ops: ChangeOpInput[],
  ctx: ChangeSetContext = {},
): Promise<ApplyChangeSetResult> {
  const payload = await fetchJson<unknown>(
    `${BASE}/apply`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ops,
        runRef: ctx.runRef,
        registryPath: ctx.registryPath,
        ...(ctx.conversationId ? { conversationId: ctx.conversationId } : {}),
      }),
    },
    'Could not apply the change-set',
  );
  return normalizeApply(payload);
}

export async function undoChangeSet(
  snapshotId: string,
  ctx: ChangeSetContext = {},
): Promise<UndoResult> {
  const payload = await fetchJson<unknown>(
    `${BASE}/undo`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ snapshotId, registryPath: ctx.registryPath }),
    },
    'Could not undo the change-set',
  );
  return normalizeUndo(payload);
}
