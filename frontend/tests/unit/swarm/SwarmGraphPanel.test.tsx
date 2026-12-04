/**
 * Run A — `SwarmGraphPanel` light render + control-rail smoke test.
 *
 * The panel carries `react-force-graph-2d` (canvas/WebGL) which can't run in
 * jsdom, so we mock it. We also stub the data hooks so the render is hermetic.
 * The goal is not to exercise the d3 simulation (that's covered by the pure
 * `kgGraphModel` tests) but to prove the new chrome is wired: the panel mounts,
 * the **Group by** segmented control is present with all four dimensions, and
 * the legend surfaces the four predicate relations.
 */
import type { ReactElement } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { TooltipProvider } from '@radix-ui/react-tooltip';
import type { KgGraphResponse, KgStats } from '@/lib/api/kg';

// Mock the force-graph lib (reads window/canvas). The dynamic import resolves
// to this stub's default export.
vi.mock('react-force-graph-2d', () => ({
  default: () => <div data-testid="force-graph" />,
}));

// d3-force-cluster-3d touches no DOM but we don't need the real force here.
vi.mock('d3-force-cluster-3d', () => ({
  default: () => {
    const f = () => {};
    f.centers = () => f;
    f.strength = () => f;
    return f;
  },
}));

const GRAPH: KgGraphResponse = {
  nodes: [
    {
      id: 'a',
      label: 'Alpha Mill',
      assetClass: 'industrial_land',
      country: 'MY',
      region: 'Region A',
      locality: 'Example Town',
      entityType: 'facility',
      degree: 3,
      lat: 1.4,
      lon: 20.57104,
      relevance: 0.8,
      confidence: 0.7,
      industryLabel: 'Palm oil mill',
      volumeTpd: 120,
      firstSeenRun: 'r1',
      lastSeenRun: 'r2',
    },
    {
      id: 'b',
      label: 'Beta Co',
      assetClass: 'residential_land',
      country: 'SG',
      region: null,
      locality: null,
      entityType: 'company',
      degree: 1,
      lat: null,
      lon: null,
      relevance: null,
      confidence: null,
      industryLabel: null,
      volumeTpd: null,
      firstSeenRun: 'r1',
      lastSeenRun: 'r1',
    },
  ],
  links: [
    { source: 'a', target: 'b', predicate: 'DOWNSTREAM_OF', confidence: 0.9, evidenceRunRefs: ['r1'] },
  ],
  total: { nodes: 2, edges: 1, matchedNodes: 2 },
  truncated: false,
};

const STATS: KgStats = {
  entityCount: 2,
  edgeCount: 1,
  byAssetClass: { industrial_land: 1, residential_land: 1 },
  byCountry: { MY: 1, SG: 1 },
  byPredicate: { DOWNSTREAM_OF: 1 },
  byEntityType: { facility: 1, company: 1 },
  growth: [{ runRef: 'r1', cumulativeNodes: 2 }],
};

vi.mock('@/hooks/useKgGraph', () => ({
  useKgGraph: () => ({ data: GRAPH, loading: false, error: null, refresh: vi.fn() }),
}));
vi.mock('@/hooks/useKgStats', () => ({
  useKgStats: () => ({ data: STATS, loading: false, error: null, refresh: vi.fn() }),
}));

// ResizeObserver isn't in jsdom — give the panel a size so the canvas branch
// would mount (it's mocked anyway).
class RO {
  observe() {}
  unobserve() {}
  disconnect() {}
}
vi.stubGlobal('ResizeObserver', RO);

// Import after mocks so the panel picks up the stubbed hooks.
import { SwarmGraphPanel } from '@/components/swarm/SwarmGraphPanel';

function renderPanel(ui: ReactElement) {
  return render(<TooltipProvider>{ui}</TooltipProvider>);
}

afterEach(() => {
  vi.clearAllMocks();
});

describe('SwarmGraphPanel (Run A)', () => {
  it('renders the assumptions rail + KPIs without crashing', () => {
    renderPanel(<SwarmGraphPanel />);
    expect(screen.getByText('Assumptions')).toBeInTheDocument();
    expect(screen.getByText('Knowledge graph')).toBeInTheDocument();
    expect(screen.getByText('Entities')).toBeInTheDocument();
  });

  it('shows the Group by segmented control with all four dimensions', () => {
    renderPanel(<SwarmGraphPanel />);
    const radiogroup = screen.getByRole('radiogroup', { name: /group nodes by/i });
    expect(radiogroup).toBeInTheDocument();
    for (const dim of ['Country', 'Region', 'Asset class', 'Entity type']) {
      expect(screen.getByRole('radio', { name: dim })).toBeInTheDocument();
    }
    // Default dimension is asset class.
    expect(screen.getByRole('radio', { name: 'Asset class' })).toHaveAttribute('aria-checked', 'true');
  });

  it('switches the active group-by dimension on click', async () => {
    const user = userEvent.setup();
    renderPanel(<SwarmGraphPanel />);
    const region = screen.getByRole('radio', { name: 'Region' });
    expect(region).toHaveAttribute('aria-checked', 'false');
    await user.click(region);
    expect(region).toHaveAttribute('aria-checked', 'true');
    expect(screen.getByRole('radio', { name: 'Asset class' })).toHaveAttribute('aria-checked', 'false');
  });

  it('surfaces the predicate relations (toggles + legend)', () => {
    renderPanel(<SwarmGraphPanel />);
    // Each predicate label renders in both the relation toggles and the legend,
    // so there are ≥1 of each (the legend section header "Relations" appears too).
    for (const label of [
      'Owns',
      'Listed by',
      'Near',
      'Adjacent to',
    ]) {
      expect(screen.getAllByText(label).length).toBeGreaterThanOrEqual(1);
    }
  });
});
