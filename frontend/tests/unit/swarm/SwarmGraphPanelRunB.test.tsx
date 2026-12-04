/**
 * Run B — `SwarmGraphPanel` hub overlay · growth replay · click-to-expand.
 *
 * Like the Run A panel test, `react-force-graph-2d` can't run in jsdom, so we
 * mock it — but here the mock *captures the props it's handed each render* so we
 * can assert on the data the panel feeds the canvas (hub nodes appearing,
 * merged ego nodes) and invoke the node-click path without a real canvas.
 */
import { forwardRef, useImperativeHandle, type ReactElement } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { TooltipProvider } from '@radix-ui/react-tooltip';
import type { GraphData } from 'react-force-graph-2d';
import type { KgGraphResponse, KgNode, KgLink, KgStats } from '@/lib/api/kg';

type FGProps = {
  graphData: GraphData<KgNode, KgLink>;
  onNodeClick?: (n: KgNode) => void;
  onNodeRightClick?: (n: KgNode) => void;
};

// Capture the most recent props the panel hands the (mocked) force graph.
// `captured` is referenced lazily inside the (hoisted) mock factories, so it is
// declared via `vi.hoisted` to dodge the TDZ hoisting trap.
const captured = vi.hoisted(() => ({ props: null as FGProps | null }));

// The mocked force graph: stash props + expose the imperative ref methods the
// panel calls (d3Force, reheat, centerAt, …) as no-ops so the canvas-mount
// effects don't throw in jsdom. The same component backs `next/dynamic` (which
// would otherwise lazy-resolve and drop the ref).
vi.mock('react-force-graph-2d', () => {
  const Mock = forwardRef<unknown, FGProps>((props, ref) => {
    captured.props = props;
    useImperativeHandle(ref, () => ({
      d3Force: () => undefined,
      d3ReheatSimulation: () => undefined,
      centerAt: () => undefined,
      zoomToFit: () => undefined,
      refresh: () => undefined,
    }));
    return <div data-testid="force-graph" />;
  });
  Mock.displayName = 'MockForceGraph';
  return { default: Mock };
});
// `next/dynamic(...)` returns the mocked component directly (ref preserved).
vi.mock('next/dynamic', () => ({
  default: () =>
    forwardRef<unknown, FGProps>((props, ref) => {
      captured.props = props;
      useImperativeHandle(ref, () => ({
        d3Force: () => undefined,
        d3ReheatSimulation: () => undefined,
        centerAt: () => undefined,
        zoomToFit: () => undefined,
        refresh: () => undefined,
      }));
      return <div data-testid="force-graph" />;
    }),
}));

vi.mock('d3-force-cluster-3d', () => ({
  default: () => {
    const f = () => {};
    f.centers = () => f;
    f.strength = () => f;
    return f;
  },
}));

// Mock only the ego-expand fetcher; keep the rest of the module real.
const fetchKgNeighbors = vi.fn();
vi.mock('@/lib/api/kg', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/lib/api/kg')>();
  return { ...actual, fetchKgNeighbors: (...args: unknown[]) => fetchKgNeighbors(...args) };
});

function kgNode(id: string, over: Partial<KgNode> = {}): KgNode {
  return {
    id,
    label: id,
    assetClass: 'industrial_land',
    country: 'MY',
    region: 'Region A',
    locality: null,
    entityType: 'facility',
    degree: 1,
    lat: null,
    lon: null,
    relevance: null,
    confidence: null,
    industryLabel: null,
    volumeTpd: null,
    firstSeenRun: 'r1',
    lastSeenRun: 'r2',
    ...over,
  };
}

const GRAPH: KgGraphResponse = {
  nodes: [
    kgNode('a', { country: 'MY', firstSeenRun: 'r1' }),
    kgNode('b', { country: 'MY', assetClass: 'residential_land', firstSeenRun: 'r2' }),
    kgNode('c', { country: 'SG', region: null, firstSeenRun: 'r1' }),
  ],
  links: [{ source: 'a', target: 'b', predicate: 'DOWNSTREAM_OF', confidence: 0.9, evidenceRunRefs: ['r1'] }],
  total: { nodes: 3, edges: 1, matchedNodes: 3 },
  truncated: false,
};

const STATS: KgStats = {
  entityCount: 3,
  edgeCount: 1,
  byAssetClass: { industrial_land: 2, residential_land: 1 },
  byCountry: { MY: 2, SG: 1 },
  byPredicate: { DOWNSTREAM_OF: 1 },
  byEntityType: { facility: 3 },
  growth: [
    { runRef: 'r1', cumulativeNodes: 2 },
    { runRef: 'r2', cumulativeNodes: 3 },
  ],
};

vi.mock('@/hooks/useKgGraph', () => ({
  useKgGraph: () => ({ data: GRAPH, loading: false, error: null, refresh: vi.fn() }),
}));
vi.mock('@/hooks/useKgStats', () => ({
  useKgStats: () => ({ data: STATS, loading: false, error: null, refresh: vi.fn() }),
}));

// A ResizeObserver that immediately reports a non-zero size, so the panel's
// canvas branch (and thus the mocked ForceGraph2D, which captures props) mounts.
class RO {
  constructor(private cb: ResizeObserverCallback) {}
  observe(el: Element) {
    this.cb(
      [{ contentRect: { width: 900, height: 600 } } as ResizeObserverEntry],
      this as unknown as ResizeObserver,
    );
  }
  unobserve() {}
  disconnect() {}
}
vi.stubGlobal('ResizeObserver', RO);

// Import after mocks.
import { SwarmGraphPanel } from '@/components/swarm/SwarmGraphPanel';
import { isHubId } from '@/lib/swarm/kgGraphModel';

function renderPanel(ui: ReactElement) {
  return render(<TooltipProvider>{ui}</TooltipProvider>);
}

beforeEach(() => {
  captured.props = null;
  fetchKgNeighbors.mockReset();
});
afterEach(() => {
  vi.clearAllMocks();
});

describe('SwarmGraphPanel (Run B)', () => {
  it('adds hub nodes + membership links when "Connect groups" is on (and removes them off)', async () => {
    const user = userEvent.setup();
    renderPanel(<SwarmGraphPanel />);

    // Off by default — no synthetic hubs.
    expect((captured.props?.graphData.nodes ?? []).some((n) => isHubId(n.id))).toBe(false);

    const toggle = screen.getByRole('switch', { name: /connect groups/i });
    expect(toggle).toHaveAttribute('aria-checked', 'false');
    await user.click(toggle);
    expect(toggle).toHaveAttribute('aria-checked', 'true');

    // Two real groups (MY, SG) → two hubs.
    const hubs = (captured.props?.graphData.nodes ?? []).filter((n) => isHubId(n.id));
    expect(hubs.length).toBe(2);
    // Membership links use the sentinel predicate; real edges are untouched.
    const links = (captured.props?.graphData.links ?? []) as KgLink[];
    expect(links.filter((l) => l.predicate === 'MEMBER_OF')).toHaveLength(3);
    expect(links.filter((l) => l.predicate === 'DOWNSTREAM_OF')).toHaveLength(1);

    await user.click(toggle);
    expect((captured.props?.graphData.nodes ?? []).some((n) => isHubId(n.id))).toBe(false);
  });

  it('renders the growth replay scrubber when there are ≥2 run stops', () => {
    renderPanel(<SwarmGraphPanel />);
    expect(screen.getByRole('slider', { name: /growth playhead/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /play growth replay/i })).toBeInTheDocument();
  });

  it('expands a node and merges the ego net additively without duplicates', async () => {
    const user = userEvent.setup();
    // Ego net of `a`: re-returns `a` + `b` (already present) + a NEW node `z`,
    // plus the existing a→b edge + a NEW a→z edge. Only `z` + a→z should merge.
    fetchKgNeighbors.mockResolvedValue({
      nodes: [GRAPH.nodes[0], GRAPH.nodes[1], kgNode('z', { label: 'Zeta' })],
      links: [
        { source: 'a', target: 'b', predicate: 'DOWNSTREAM_OF', confidence: 0.9, evidenceRunRefs: [] },
        { source: 'a', target: 'z', predicate: 'ADJACENT_TO', confidence: 0.5, evidenceRunRefs: [] },
      ],
      total: { nodes: 4, edges: 2, matchedNodes: 4 },
      truncated: false,
    } satisfies KgGraphResponse);

    renderPanel(<SwarmGraphPanel />);
    expect((captured.props?.graphData.nodes ?? []).some((n) => n.id === 'z')).toBe(false);

    // Select a node via the captured onNodeClick (no real canvas), then click
    // the detail card's "Expand neighbourhood" action.
    act(() => captured.props?.onNodeClick?.(GRAPH.nodes[0]));
    await user.click(await screen.findByRole('button', { name: /expand neighbourhood/i }));

    await waitFor(() => expect(fetchKgNeighbors).toHaveBeenCalledWith('a', 1));
    await waitFor(() => {
      const ids = (captured.props?.graphData.nodes ?? []).map((n) => n.id);
      expect(ids).toContain('z'); // new node merged
      expect(ids.filter((id) => id === 'a')).toHaveLength(1); // no dup
      expect(ids.filter((id) => id === 'b')).toHaveLength(1); // no dup
    });
    const links = (captured.props?.graphData.links ?? []) as KgLink[];
    expect(links.filter((l) => l.predicate === 'ADJACENT_TO')).toHaveLength(1);
    expect(links.filter((l) => l.predicate === 'DOWNSTREAM_OF')).toHaveLength(1); // a→b not duped
  });

  it('shows an "already fully expanded" toast when the ego net adds nothing new', async () => {
    const user = userEvent.setup();
    fetchKgNeighbors.mockResolvedValue({
      nodes: [GRAPH.nodes[0], GRAPH.nodes[1]],
      links: [{ source: 'a', target: 'b', predicate: 'DOWNSTREAM_OF', confidence: 0.9, evidenceRunRefs: [] }],
      total: { nodes: 3, edges: 1, matchedNodes: 2 },
      truncated: false,
    } satisfies KgGraphResponse);

    renderPanel(<SwarmGraphPanel />);
    act(() => captured.props?.onNodeClick?.(GRAPH.nodes[0]));
    await user.click(await screen.findByRole('button', { name: /expand neighbourhood/i }));

    expect(await screen.findByText(/no new neighbours/i)).toBeInTheDocument();
  });
});
