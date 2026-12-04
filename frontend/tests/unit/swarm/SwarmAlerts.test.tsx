/**
 * Swarm alert derivation tests — Autonomous Feedstock Swarm.
 *
 * Covers the four alert conditions an operator must see during a 12-hour
 * autonomous run and the new-error de-dupe contract:
 *   • kill-switch tripped        → persistent CRITICAL banner
 *   • desk action="error"        → one ERROR alert per (region, feedstock)
 *   • no errors                  → empty / quiet state
 *   • same desk error twice      → toasted exactly once (de-dupe)
 *   • paused cycle               → WARNING in the feed
 *   • telemetry unreachable      → WARNING banner
 *
 * The hook is a pure derivation, so we exercise it via `renderHook` and assert
 * on the returned alert list rather than the rendered DOM.
 */
import { describe, expect, it } from 'vitest';
import { renderHook } from '@testing-library/react';
import {
  useSwarmAlerts,
  type UseSwarmAlertsInput,
} from '@/hooks/useSwarmAlerts';
import type {
  SwarmAgentTree,
  SwarmInsightsResponse,
  SwarmSpend,
  SwarmTelemetry,
} from '@/lib/api/swarm';

/* -------------------------------------------------------------------------- */
/* Fixtures                                                                   */
/* -------------------------------------------------------------------------- */

const SPEND_OK: SwarmSpend = {
  units: { ceiling: 100, spent: 10, remaining: 90 },
  usd: { ceiling: 50, spent: 5, byProvider: { google: 5 } },
  llmCostUsd: 0.2,
  llmCalls: 4,
  killSwitchTripped: false,
};

const SPEND_TRIPPED: SwarmSpend = {
  ...SPEND_OK,
  usd: { ceiling: 50, spent: 50, byProvider: { google: 50 } },
  killSwitchTripped: true,
};

function tree(overrides: Partial<SwarmAgentTree> = {}): SwarmAgentTree {
  return {
    cycleId: 'cycle-001',
    mode: 'live',
    startedAt: '2026-06-06T08:00:00Z',
    regions: [],
    ...overrides,
  };
}

function telemetry(overrides: Partial<SwarmTelemetry> = {}): SwarmTelemetry {
  return {
    posture: {
      enabled: true,
      mode: 'live',
      assetClasses: ['industrial_land'],
      countryIso2: 'MY',
      regionSource: 'pack',
      regionConcurrency: 2,
      deskConcurrency: 2,
      subagentDag: false,
    },
    spend: SPEND_OK,
    modelMix: [],
    byRole: {},
    byRegion: {},
    throughput: {
      cycleCount: 1,
      desksRun: 2,
      regionsCovered: 1,
      continentsCovered: ['Asia'],
      kgEntities: 10,
    },
    agentTree: tree(),
    cycleCount: 1,
    ...overrides,
  };
}

function insights(overrides: Partial<SwarmInsightsResponse> = {}): SwarmInsightsResponse {
  return {
    enabled: true,
    mode: 'live',
    assetClasses: ['industrial_land'],
    countryIso2: 'MY',
    dailyBudgetUnits: 100,
    intervalSeconds: 900,
    cycleCount: 1,
    latest: null,
    cycles: [],
    ...overrides,
  };
}

const ERROR_TREE = tree({
  regions: [
    {
      regionLabel: 'Region A',
      desks: [
        { assetClass: 'industrial_land', action: 'error', specialist: 'industrial_land', estimatedCostUnits: 0, subAgents: [] },
        { assetClass: 'residential_land', action: 'enqueued', specialist: 'residential_land', estimatedCostUnits: 1, subAgents: [] },
      ],
    },
  ],
});

function input(overrides: Partial<UseSwarmAlertsInput> = {}): UseSwarmAlertsInput {
  return {
    telemetry: telemetry(),
    insights: insights(),
    telemetryError: null,
    insightsError: null,
    ...overrides,
  };
}

/* -------------------------------------------------------------------------- */
/* Tests                                                                      */
/* -------------------------------------------------------------------------- */

describe('useSwarmAlerts', () => {
  it('raises a persistent CRITICAL banner when the kill-switch is tripped', () => {
    const { result } = renderHook(() =>
      useSwarmAlerts(input({ telemetry: telemetry({ spend: SPEND_TRIPPED }) })),
    );

    const critical = result.current.alerts.find((a) => a.id === 'kill-switch');
    expect(critical).toBeDefined();
    expect(critical?.severity).toBe('critical');
    expect(critical?.banner).toBe(true);
    expect(critical?.title).toMatch(/kill-switch tripped/i);
    expect(critical?.detail).toMatch(/\$50\.00/);
    expect(result.current.hasCritical).toBe(true);
    expect(result.current.banners.some((a) => a.id === 'kill-switch')).toBe(true);
  });

  it('emits one ERROR notification for a desk with action="error"', () => {
    const { result } = renderHook(() =>
      useSwarmAlerts(input({ telemetry: telemetry({ agentTree: ERROR_TREE }) })),
    );

    const deskErrors = result.current.alerts.filter((a) => a.severity === 'error');
    expect(deskErrors).toHaveLength(1);
    expect(deskErrors[0].title).toBe('Desk industrial_land failed in Region A');
    expect(deskErrors[0].region).toBe('Region A');
    expect(deskErrors[0].assetClass).toBe('industrial_land');
    // The healthy "enqueued" desk produces no alert.
    expect(result.current.alerts.some((a) => a.assetClass === 'residential_land')).toBe(false);
  });

  it('is quiet (empty, no critical) when nothing is wrong', () => {
    const { result } = renderHook(() => useSwarmAlerts(input()));

    expect(result.current.alerts).toHaveLength(0);
    expect(result.current.count).toBe(0);
    expect(result.current.banners).toHaveLength(0);
    expect(result.current.hasCritical).toBe(false);
    expect(result.current.newToastAlerts).toHaveLength(0);
  });

  it('toasts a NEW desk error exactly once across re-renders (de-dupe)', () => {
    const props = input({ telemetry: telemetry({ agentTree: ERROR_TREE }) });
    const { result, rerender } = renderHook((p: UseSwarmAlertsInput) => useSwarmAlerts(p), {
      initialProps: props,
    });

    // First derivation: the error is new → it surfaces for a toast.
    expect(result.current.newToastAlerts).toHaveLength(1);
    expect(result.current.newToastAlerts[0].assetClass).toBe('industrial_land');

    // Re-poll with the SAME error present → the seen-set suppresses the toast.
    rerender(input({ telemetry: telemetry({ agentTree: ERROR_TREE }) }));
    expect(result.current.newToastAlerts).toHaveLength(0);
    // …but the alert still lives in the feed.
    expect(result.current.alerts.filter((a) => a.severity === 'error')).toHaveLength(1);
  });

  it('adds a WARNING for a paused cycle', () => {
    const paused = insights({
      cycles: [
        {
          cycleId: 'cycle-paused-1',
          mode: 'live',
          enabled: true,
          startedAt: '2026-06-06T07:00:00Z',
          finishedAt: null,
          cellsTotal: 0,
          desksRun: 0,
          totalEstimatedCostUnits: 0,
          totalKgPriors: 0,
          budgetRemainingUnits: 0,
          lessonsIngested: 0,
          activeGatv2Version: null,
          paused: true,
          spentUsdToday: 49.5,
          reports: [],
        },
      ],
    });
    const { result } = renderHook(() => useSwarmAlerts(input({ insights: paused })));

    const warn = result.current.alerts.find((a) => a.id === 'cycle-paused:cycle-paused-1');
    expect(warn).toBeDefined();
    expect(warn?.severity).toBe('warning');
    expect(warn?.detail).toMatch(/\$49\.50/);
  });

  it('raises a WARNING banner when telemetry is unreachable', () => {
    const { result } = renderHook(() =>
      useSwarmAlerts(
        input({ telemetry: null, telemetryError: 'Could not load swarm telemetry' }),
      ),
    );

    const banner = result.current.banners.find((a) => a.id === 'telemetry-unreachable');
    expect(banner).toBeDefined();
    expect(banner?.severity).toBe('warning');
    expect(banner?.title).toMatch(/telemetry unavailable/i);
  });
});
