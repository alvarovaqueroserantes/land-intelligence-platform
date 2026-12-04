/**
 * Tribunal decision client — defensive narrowing of the typed dashboard payload
 * into a verdict + CFO/Risk debate.
 */
import { describe, expect, it } from 'vitest';
import { __test } from '@/lib/api/dashboard';

const { normalizeTribunalDecision, normalizeDebateRound, verdictWord } = __test;

describe('verdictWord', () => {
  it('canonicalizes recommendation words', () => {
    expect(verdictWord('proceed')).toBe('PROCEED');
    expect(verdictWord('HALT')).toBe('HALT');
    expect(verdictWord('anything else')).toBe('CONDITIONAL');
    expect(verdictWord('')).toBe('CONDITIONAL');
  });
});

describe('normalizeDebateRound', () => {
  it('narrows a round + defaults role to cfo', () => {
    const r = normalizeDebateRound({
      round: 2,
      role: 'risk',
      recommendation: 'HALT',
      argumentSnippet: 'gradient too steep',
      dataCitations: ['DEM', 'slope'],
      fieldOperationsTasks: [{ target: 'Parcel A', coordinates: '1.3,20.89279', action: 'survey' }],
    });
    expect(r?.role).toBe('risk');
    expect(r?.dataCitations).toEqual(['DEM', 'slope']);
    expect(r?.fieldOperationsTasks).toHaveLength(1);
    expect(normalizeDebateRound({ round: 1 })?.role).toBe('cfo');
    expect(normalizeDebateRound(null)).toBeNull();
  });
});

describe('normalizeTribunalDecision', () => {
  it('extracts verdict + debate + cfo/risk from cognitive', () => {
    const d = normalizeTribunalDecision({
      runRef: '20260601T120000Z',
      cognitive: {
        investmentVerdict: {
          consensus: 'PROCEED',
          consensusReached: true,
          roundsCompleted: 3,
          cfoFinalPosition: 'PROCEED',
          riskFinalPosition: 'CONDITIONAL',
          fieldOperationsTasks: [{ target: 'A', coordinates: 'x', action: 'verify' }],
        },
        debateTranscript: [
          { round: 1, role: 'cfo', recommendation: 'PROCEED', argumentSnippet: 'strong GDV' },
          { round: 1, role: 'risk', recommendation: 'HALT', argumentSnippet: 'flood risk' },
        ],
        cfoAgent: { agentName: 'CFO', recommendation: 'PROCEED', summary: 's', status: 'proceed' },
        riskAgent: { agentName: 'Risk', recommendation: 'HALT', summary: 's', status: 'halt' },
      },
    });
    expect(d.status).toBe('ok');
    expect(d.runRef).toBe('20260601T120000Z');
    expect(d.verdict.consensus).toBe('PROCEED');
    expect(d.verdict.roundsCompleted).toBe(3);
    expect(d.debate).toHaveLength(2);
    expect(d.cfo?.agentName).toBe('CFO');
    expect(d.risk?.recommendation).toBe('HALT');
  });

  it('reports empty when the run is absent', () => {
    const d = normalizeTribunalDecision({ runRef: null, status: 'empty', message: 'No active run' });
    expect(d.status).toBe('empty');
    expect(d.message).toBe('No active run');
    // verdict still defaults so the card never crashes
    expect(d.verdict.consensus).toBe('CONDITIONAL');
    expect(d.debate).toEqual([]);
  });

  it('defaults gracefully on a malformed payload', () => {
    const d = normalizeTribunalDecision(null);
    expect(d.status).toBe('empty');
    expect(d.cfo).toBeNull();
  });
});
