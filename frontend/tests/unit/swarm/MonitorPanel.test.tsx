/**
 * MonitorPanel render tests — Autonomous Asset-Class Swarm.
 *
 * Mocks the four polling hooks so no network is touched, then asserts the two
 * core behaviours of the unified Monitor tab:
 *   • Live  — renders the live status + the throughput strip, and keeps the
 *             "Advanced" (model-mix + agent-tree) disclosure COLLAPSED by
 *             default (the progressive-disclosure "make it understandable" fix).
 *   • History — switching the segmented control lists the session ledger rows.
 */
import { describe, expect, it, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, within } from '@testing-library/react';
import { TooltipProvider } from '@/components/ui-v2/Tooltip';
import type {
  SwarmTelemetry,
  SwarmInsightsResponse,
  SwarmRunStatus,
  SwarmSessionsResponse,
} from '@/lib/api/swarm';

/* ── hook mocks ───────────────────────────────────────────────────────────── */
const telemetryReturn = {
  data: null as SwarmTelemetry | null,
  loading: false,
  error: null as string | null,
  transport: 'polling' as const,
  refresh: vi.fn(),
};
const insightsReturn = {
  data: null as SwarmInsightsResponse | null,
  loading: false,
  error: null as string | null,
  transport: 'polling' as const,
  refresh: vi.fn(),
};
const statusReturn = {
  data: null as SwarmRunStatus | null,
  loading: false,
  error: null as string | null,
  transport: 'polling' as const,
  refresh: vi.fn(),
};
const sessionsReturn = {
  data: null as SwarmSessionsResponse | null,
  loading: false,
  error: null as string | null,
  transport: 'polling' as const,
  refresh: vi.fn(),
};

vi.mock('@/hooks/useSwarmTelemetry', () => ({ useSwarmTelemetry: () => telemetryReturn }));
vi.mock('@/hooks/useSwarmInsights', () => ({ useSwarmInsights: () => insightsReturn }));
vi.mock('@/hooks/useSwarmRunStatus', () => ({ useSwarmRunStatus: () => statusReturn }));
vi.mock('@/hooks/useSwarmSessions', () => ({ useSwarmSessions: () => sessionsReturn }));
// LandKpiStrip reads these two KG-backed feeds; mock them empty so the KPI
// tiles render deterministic zeros (graceful-offline path) in this unit test.
vi.mock('@/hooks/useSwarmCandidates', () => ({
  useSwarmCandidates: () => ({ data: null, loading: false, error: null, refresh: vi.fn() }),
}));
vi.mock('@/hooks/useSwarmVoids', () => ({
  useSwarmVoids: () => ({ data: null, loading: false, error: null, refresh: vi.fn() }),
}));

// Imported AFTER the mocks so the component picks up the mocked hooks.
import { MonitorPanel } from '@/components/swarm/MonitorPanel';

const TELEMETRY: SwarmTelemetry = {
  posture: {
    enabled: true,
    mode: 'live',
    assetClasses: ['industrial_land'],
    countryIso2: 'MY',
    regionSource: 'random',
    regionConcurrency: 1,
    deskConcurrency: 1,
    subagentDag: false,
  },
  spend: {
    units: { ceiling: 100, spent: 40, remaining: 60 },
    usd: { ceiling: 50, spent: 12.5, byProvider: { google: 12.5 } },
    llmCostUsd: 1.2,
    llmCalls: 88,
    killSwitchTripped: false,
  },
  modelMix: [{ provider: 'claude', calls: 88, costUsd: 1.2, costShare: 1, callShare: 1 }],
  byRole: {},
  byRegion: {},
  throughput: {
    cycleCount: 3,
    desksRun: 9,
    regionsCovered: 6,
    continentsCovered: ['Asia'],
    kgEntities: 412,
  },
  agentTree: {
    cycleId: 'swarm-20260616T120000Z',
    mode: 'live',
    startedAt: '2026-06-16T12:00:00Z',
    regions: [
      {
        regionLabel: 'Region A',
        desks: [
          {
            assetClass: 'industrial_land',
            action: 'enqueued',
            specialist: 'IndustrialLandSpecialist',
            estimatedCostUnits: 20,
            subAgents: [],
          },
        ],
      },
    ],
  },
  cycleCount: 3,
};

const SESSIONS: SwarmSessionsResponse = {
  sessions: [
    {
      sessionId: 'swarm-20260616T120000Z',
      status: 'running',
      startedAt: '2026-06-16T12:00:00Z',
      stoppedAt: null,
      durationSeconds: 3600,
      countries: ['MY'],
      provider: 'claude',
      mode: 'live',
      maxHours: 12,
      daemonPid: 4242,
      regionsReset: 4,
      cycles: 3,
      desksRun: 9,
      regionsCovered: 6,
      geoEnriched: 2,
      usdSpent: 12.5,
      candidatesDiscovered: 33,
    },
  ],
  count: 1,
};

function renderPanel() {
  return render(
    <TooltipProvider>
      <MonitorPanel />
    </TooltipProvider>,
  );
}

beforeEach(() => {
  telemetryReturn.data = TELEMETRY;
  insightsReturn.data = null;
  statusReturn.data = { running: true, daemonPid: 4242, workerPids: [4243], posture: {} };
  sessionsReturn.data = SESSIONS;
});

describe('MonitorPanel — Live view', () => {
  it('shows the live status and keeps Advanced collapsed by default', () => {
    renderPanel();

    // Live status is the default view.
    expect(screen.getByText('Live status')).toBeInTheDocument();
    expect(screen.getByText('RUNNING')).toBeInTheDocument();

    // The throughput strip renders plain-language metrics.
    expect(screen.getByText('How the swarm is working')).toBeInTheDocument();
    expect(screen.getByText('Regions walked')).toBeInTheDocument();
    // The land-KPI strip is the headline of the Live view.
    expect(screen.getByText('Land discovered')).toBeInTheDocument();

    // The Advanced disclosure exists but is COLLAPSED — its model-mix /
    // agent-tree panel headers must not be in the DOM yet.
    const advanced = screen.getByRole('button', { name: /advanced/i });
    expect(advanced).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByText('Model mix')).not.toBeInTheDocument();
    expect(screen.queryByText('Agent tree')).not.toBeInTheDocument();

    // Expanding reveals the deep panels (no functionality lost — just hidden).
    fireEvent.click(advanced);
    expect(advanced).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByText('Model mix')).toBeInTheDocument();
    expect(screen.getByText('Agent tree')).toBeInTheDocument();
  });
});

describe('MonitorPanel — History view', () => {
  it('lists session ledger rows when switched to History', () => {
    renderPanel();

    fireEvent.click(screen.getByRole('tab', { name: /history/i }));

    const table = screen.getByRole('table', { name: /swarm run sessions/i });
    expect(within(table).getByText('claude')).toBeInTheDocument();
    expect(within(table).getByText('RUNNING')).toBeInTheDocument();
    // Candidates + USD outcomes surface in the row.
    expect(within(table).getByText('33')).toBeInTheDocument();
    expect(within(table).getByText('$12.50')).toBeInTheDocument();
  });
});
