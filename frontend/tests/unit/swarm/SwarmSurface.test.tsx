/**
 * SwarmSurface — Part A: the Assistant tab survives tab switches.
 *
 * The Assistant `TabsContent` is the only force-mounted tab (so its chat thread
 * + in-progress stream survive a tab switch with no `?c=` refetch / flicker).
 * Map/Graph must NOT be force-mounted — they carry heavy WebGL.
 *
 * The child panels are mocked to lightweight markers so the test isolates the
 * mount behaviour (no maplibre/force-graph/network). We assert the Assistant
 * marker is in the DOM while another tab (Map, the default) is active, and that
 * the Map/Graph markers are absent until their tab is selected.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { NuqsTestingAdapter } from 'nuqs/adapters/testing';
import { TooltipProvider } from '@radix-ui/react-tooltip';
import { SwarmSurface } from '@/components/swarm/SwarmSurface';

vi.mock('@/components/swarm/SwarmAssistantPanel', () => ({
  SwarmAssistantPanel: () => <div data-testid="assistant-panel">assistant</div>,
}));
vi.mock('@/components/swarm/MonitorPanel', () => ({
  MonitorPanel: () => <div data-testid="monitor-panel">monitor</div>,
}));
vi.mock('@/components/swarm/SwarmReportPanel', () => ({
  SwarmReportPanel: () => <div data-testid="report-panel">report</div>,
}));
vi.mock('@/components/swarm/SwarmRunControl', () => ({
  SwarmRunControl: () => <div data-testid="run-control">run</div>,
}));
vi.mock('@/components/swarm/NotificationCenter', () => ({
  NotificationCenter: () => <div data-testid="notification-center" />,
}));
// Dynamic (ssr:false) heavy panels — mock the modules the `dynamic()` import targets.
vi.mock('@/components/swarm/SwarmMap', () => ({
  SwarmMap: () => <div data-testid="swarm-map">map</div>,
}));
vi.mock('@/components/swarm/SwarmGraphPanel', () => ({
  SwarmGraphPanel: () => <div data-testid="swarm-graph">graph</div>,
}));

function renderSurface() {
  return render(
    <NuqsTestingAdapter>
      <TooltipProvider>
        <SwarmSurface />
      </TooltipProvider>
    </NuqsTestingAdapter>,
  );
}

describe('SwarmSurface — Assistant force-mount', () => {
  afterEach(() => vi.restoreAllMocks());

  it('force-mounts the Assistant panel even while the Map tab is active', async () => {
    renderSurface();
    // Map is the default tab.
    expect(screen.getByRole('tab', { name: /map/i })).toHaveAttribute('aria-selected', 'true');

    // The Assistant panel is mounted in the DOM despite Map being active —
    // proving forceMount keeps the thread alive across tab switches.
    await waitFor(() => expect(screen.getByTestId('assistant-panel')).toBeInTheDocument());

    // Its TabsContent is force-mounted but inactive — Radix keeps it in the DOM
    // (no `hidden` attribute under forceMount) and we hide it via the
    // `data-[state=inactive]:hidden` class, so the thread survives invisibly.
    const assistantContent = screen.getByTestId('assistant-panel').closest('[role="tabpanel"]');
    expect(assistantContent).toHaveAttribute('data-state', 'inactive');
    expect(assistantContent?.className).toContain('data-[state=inactive]:hidden');
  });

  it('does NOT mount the Graph (heavy WebGL) until its tab is selected', async () => {
    const user = userEvent.setup();
    renderSurface();

    // Graph is absent while Map is active (not force-mounted).
    expect(screen.queryByTestId('swarm-graph')).toBeNull();

    await user.click(screen.getByRole('tab', { name: /graph/i }));
    await waitFor(() => expect(screen.getByTestId('swarm-graph')).toBeInTheDocument());

    // The Assistant panel is still mounted after switching tabs.
    expect(screen.getByTestId('assistant-panel')).toBeInTheDocument();
  });
});

describe('SwarmSurface — tab clarity', () => {
  afterEach(() => vi.restoreAllMocks());

  it('describes the active tab and updates the description on switch', async () => {
    const user = userEvent.setup();
    renderSurface();

    // Map is the default — its one-line description is shown.
    expect(screen.getByText(/land-discovery map/i)).toBeInTheDocument();
    // Each tab carries a self-explanatory tooltip.
    expect(screen.getByRole('tab', { name: /assistant/i })).toHaveAttribute('title');

    await user.click(screen.getByRole('tab', { name: /assistant/i }));
    await waitFor(() =>
      expect(screen.getByText(/multi-agent chat grounded in the knowledge graph/i)).toBeInTheDocument(),
    );
  });
});
