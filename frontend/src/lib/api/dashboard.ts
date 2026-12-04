/**
 * Tribunal decision — the investment verdict + CFO/Risk debate for a run.
 *
 * Reads the typed `DashboardPayload` (`GET /api/dashboard?runRef=`) and extracts
 * `cognitive.{investmentVerdict, debateTranscript, cfoAgent, riskAgent}`. Every
 * field is narrowed defensively (mirrors `dashboard_models.py`) and only present
 * fields are surfaced — an older/partial payload never crashes the Decision view.
 */
import { fetchJson } from './errors';

/* -------------------------------------------------------------------------- */
/* Types                                                                      */
/* -------------------------------------------------------------------------- */

export type Recommendation = 'PROCEED' | 'HALT' | 'CONDITIONAL';

export interface FieldOpTask {
  target: string;
  coordinates: string;
  action: string;
}

export interface AgentVerdict {
  agentName: string;
  recommendation: string;
  summary: string;
  status: string;
}

export interface DebateRound {
  round: number;
  role: 'cfo' | 'risk';
  recommendation: string;
  argumentSnippet: string;
  dataCitations: string[];
  fieldOperationsTasks: FieldOpTask[];
}

export interface InvestmentVerdict {
  consensus: string;
  consensusReached: boolean;
  roundsCompleted: number;
  cfoFinalPosition: string;
  riskFinalPosition: string;
  fieldOperationsTasks: FieldOpTask[];
}

export interface TribunalDecision {
  runRef: string | null;
  status: 'ok' | 'empty';
  message?: string;
  verdict: InvestmentVerdict;
  debate: DebateRound[];
  cfo: AgentVerdict | null;
  risk: AgentVerdict | null;
}

/** Canonical verdict word → signal intent (mirrors backend `verdictSignal`). */
export function verdictWord(raw: string): Recommendation {
  const up = (raw || '').trim().toUpperCase();
  if (up === 'PROCEED') return 'PROCEED';
  if (up === 'HALT') return 'HALT';
  return 'CONDITIONAL';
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

function asStringArray(v: unknown): string[] {
  return Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : [];
}

function normalizeTask(raw: unknown): FieldOpTask | null {
  if (!isRecord(raw)) return null;
  return {
    target: asString(raw.target),
    coordinates: asString(raw.coordinates),
    action: asString(raw.action),
  };
}

function asTasks(v: unknown): FieldOpTask[] {
  return Array.isArray(v)
    ? v.map(normalizeTask).filter((t): t is FieldOpTask => t !== null)
    : [];
}

function normalizeAgentVerdict(raw: unknown): AgentVerdict | null {
  if (!isRecord(raw)) return null;
  return {
    agentName: asString(raw.agentName),
    recommendation: asString(raw.recommendation, 'CONDITIONAL'),
    summary: asString(raw.summary),
    status: asString(raw.status, 'warning'),
  };
}

function normalizeVerdict(raw: unknown): InvestmentVerdict {
  const r = isRecord(raw) ? raw : {};
  return {
    consensus: asString(r.consensus, 'CONDITIONAL'),
    consensusReached: r.consensusReached === true,
    roundsCompleted: asNumber(r.roundsCompleted),
    cfoFinalPosition: asString(r.cfoFinalPosition, 'PROCEED'),
    riskFinalPosition: asString(r.riskFinalPosition, 'HALT'),
    fieldOperationsTasks: asTasks(r.fieldOperationsTasks),
  };
}

export function normalizeDebateRound(raw: unknown): DebateRound | null {
  if (!isRecord(raw)) return null;
  return {
    round: asNumber(raw.round),
    role: raw.role === 'risk' ? 'risk' : 'cfo',
    recommendation: asString(raw.recommendation, 'PROCEED'),
    argumentSnippet: asString(raw.argumentSnippet),
    dataCitations: asStringArray(raw.dataCitations),
    fieldOperationsTasks: asTasks(raw.fieldOperationsTasks),
  };
}

/** Narrow the typed dashboard payload → a Decision (verdict + debate). */
export function normalizeTribunalDecision(raw: unknown): TribunalDecision {
  const r = isRecord(raw) ? raw : {};
  const runRef = typeof r.runRef === 'string' && r.runRef ? r.runRef : null;
  const cognitive = isRecord(r.cognitive) ? r.cognitive : {};
  const empty = r.status === 'empty' || (!isRecord(r.cognitive) && !runRef);
  return {
    runRef,
    status: empty ? 'empty' : 'ok',
    message: typeof r.message === 'string' ? r.message : undefined,
    verdict: normalizeVerdict(cognitive.investmentVerdict),
    debate: Array.isArray(cognitive.debateTranscript)
      ? cognitive.debateTranscript
          .map(normalizeDebateRound)
          .filter((d): d is DebateRound => d !== null)
      : [],
    cfo: normalizeAgentVerdict(cognitive.cfoAgent),
    risk: normalizeAgentVerdict(cognitive.riskAgent),
  };
}

/* Exposed for unit tests — pure narrowing without a fetch. */
export const __test = { normalizeTribunalDecision, normalizeDebateRound, verdictWord };

/* -------------------------------------------------------------------------- */
/* Fetcher                                                                    */
/* -------------------------------------------------------------------------- */

export async function getInvestmentVerdict(runRef?: string | null): Promise<TribunalDecision> {
  const q = runRef ? `?runRef=${encodeURIComponent(runRef)}` : '';
  const payload = await fetchJson<unknown>(
    `/api/dashboard${q}`,
    undefined,
    'Could not load the tribunal decision',
  );
  return normalizeTribunalDecision(payload);
}
