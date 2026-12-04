'use client';

/**
 * /swarm "Graph" tab — a living, *organised* view of the cross-run Neo4j
 * Knowledge Graph (`react-force-graph-2d`).
 *
 * Many KG entities carry no explicit edge, so a raw force layout scatters them.
 * The panel organises the cloud two ways:
 *   1. **Territories** — nodes are clustered by an attribute (Country · Region ·
 *      Asset class · Entity type) via a `d3-force-cluster-3d` force, and each group
 *      is drawn as a translucent, labelled convex-hull territory (`onRenderFramePre`).
 *   2. **Vivid, explorable relations** — the seven land predicates (OWNS /
 *      LISTED_BY / ANCHORED_BY / NEAR / WITHIN / ADJACENT_TO /
 *      REZONING_CANDIDATE_OF) render as colored, flowing directional edges;
 *      hovering/clicking a node dims the rest and rings the focus + its
 *      neighbours (O(1) via a prebuilt adjacency).
 *
 * `react-force-graph-2d` renders to a `<canvas>` and reads `window`, so it is
 * dynamically imported `ssr: false`. Graph data + server-side filtering come via
 * `useKgGraph`; headline KPIs + the growth sparkline come from `useKgStats`.
 *
 * The panel is a thin orchestrator: the filter rail (`GraphControlRail`) and the
 * legend (`GraphLegend`) are extracted; the force-graph wiring, d3 forces, hull
 * rendering, and focus highlighting stay here.
 *
 * Run B seams left intentionally open: hub toggle via `synthesizeHubs`, growth
 * replay via `nodeVisibility`/`linkVisibility` + `firstSeenRun`, click-to-expand
 * via the backend `focus` ego param.
 */
import dynamic from 'next/dynamic';
import { useCallback, useEffect, useMemo, useRef, useState, type ComponentType } from 'react';
import { Network, X, ExternalLink, GitBranch, Loader2 } from 'lucide-react';
import { polygonHull } from 'd3-polygon';
import forceCluster from 'd3-force-cluster-3d';
import type {
  ForceGraphMethods,
  ForceGraphProps,
  GraphData,
  LinkObject,
  NodeObject,
} from 'react-force-graph-2d';
import { Card } from '@/components/ui-v2/Card';
import { Chip } from '@/components/ui-v2/Chip';
import { IconButton } from '@/components/ui-v2/IconButton';
import { EmptyState } from '@/components/ui-v2/EmptyState';
import { Skeleton } from '@/components/ui-v2/Skeleton';
import { useKgGraph } from '@/hooks/useKgGraph';
import { useKgStats } from '@/hooks/useKgStats';
import { fetchKgNeighbors, type KgLink, type KgNode, type KgStats } from '@/lib/api/kg';
import { entityTypeColor } from '@/lib/swarm/entityTypeColors';
import { predicateColor } from '@/lib/swarm/predicates';
import {
  buildAdjacency,
  buildGroups,
  endpointId,
  groupCenters,
  groupColor,
  groupKey,
  growthRunStops,
  HUB_MEMBERSHIP_PREDICATE,
  isNodeVisibleAt,
  linkKey,
  synthesizeHubs,
  type GroupDimension,
  type Point,
} from '@/lib/swarm/kgGraphModel';
import { GraphControlRail } from './graph/GraphControlRail';
import { GrowthTimeline } from './graph/GrowthTimeline';
import { CurateEntitySheet } from './graph/CurateEntitySheet';
import { cn } from '@/lib/utils';

// Canvas/WebGL — must be client-only. Loading shim mirrors SwarmMap's.
// `next/dynamic` collapses the library's generic component to a non-generic
// type, so we re-assert the precise prop type (KgNode/KgLink) via a typed
// alias. The `ref` prop is supported by the underlying component at runtime.
type ForceGraph2DProps = ForceGraphProps<KgNode, KgLink> & {
  ref?: React.MutableRefObject<ForceGraphMethods<KgNode, KgLink> | undefined>;
};
const ForceGraph2D = dynamic(() => import('react-force-graph-2d'), {
  ssr: false,
  loading: () => (
    <div className="grid h-full w-full place-items-center">
      <span className="block h-3 w-12 rounded-full bg-brand-gradient animate-pulse" />
    </div>
  ),
}) as unknown as ComponentType<ForceGraph2DProps>;

const DEFAULT_LIMIT = 1500;
const LIMIT_OPTIONS = [500, 1500, 5000, 10000] as const;
const COOLDOWN_TICKS = 80;
const DEFAULT_GROUP_BY: GroupDimension = 'assetClass';

/** Clustering pull strength toward each node's territory center. */
const CLUSTER_STRENGTH = 0.2;
/** How far hull territories are padded outward from their centroid (canvas px). */
const HULL_PAD = 14;
/** Recompute hull geometry every Nth render frame (throttle for ~1.5k nodes). */
const HULL_RECOMPUTE_EVERY = 3;
/** Below this many group members we don't draw a territory (need ≥3 for a hull). */
const HULL_MIN_MEMBERS = 2;
/** Alpha applied to non-highlighted nodes/labels when a focus is active. */
const DIM_ALPHA = 0.12;
/** Degree at/above which a node is a "hub" and always shows its label. */
const HUB_DEGREE = 6;

/** Playhead advance interval while growth replay is playing (ms/step). */
const GROWTH_STEP_MS = 600;
/** Ego-expand radius (hops) for click-to-expand. */
const EXPAND_DEPTH = 1;
/** How long the "added N / isolated node" toast stays up (ms). */
const EXPAND_TOAST_MS = 2600;

/**
 * The library's node object = our KgNode + the d3 sim fields (x/y/…) + group.
 * `hub` marks a synthetic territory hub (rendered distinctly, no real edges).
 */
type SimNode = NodeObject<KgNode> & { group?: string; hub?: boolean };
type SimLink = LinkObject<KgNode, KgLink>;

function fmtInt(v: number): string {
  return v.toLocaleString('en-US');
}

/** Spec 11: theme-aware CSS custom property reader (same pattern as SwarmMap). */
function cssProp(name: string, fallback: string): string {
  if (typeof window === 'undefined') return fallback;
  return window.getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

/** Spec 6: client-side node search box — filter nodes by name/ID, click to jump. */
function NodeSearchBox({
  nodes,
  onJump,
}: {
  nodes: SimNode[];
  onJump: (node: SimNode) => void;
}) {
  const [q, setQ] = useState('');
  const [open, setOpen] = useState(false);
  const results = useMemo(() => {
    if (!q.trim()) return [];
    const term = q.toLowerCase();
    return nodes
      .filter((n) => !n.hub && (n.id.toLowerCase().includes(term) || (n.name ?? n.label ?? '').toLowerCase().includes(term)))
      .slice(0, 10);
  }, [q, nodes]);
  return (
    <div className="absolute right-3 top-14 z-chrome w-64">
      <input
        type="search"
        placeholder="Search entity…"
        value={q}
        onChange={(e) => { setQ(e.target.value); setOpen(true); }}
        onFocus={() => setOpen(true)}
        onBlur={() => setTimeout(() => setOpen(false), 150)}
        className="w-full rounded-md border border-border-strong bg-surface-sheet px-2.5 py-1.5 text-caption-sm text-text-primary placeholder:text-text-muted focus-visible:outline-none focus-visible:shadow-focus-green"
      />
      {open && results.length > 0 ? (
        <div className="mt-1 rounded-md border border-border-subtle bg-surface-sheet shadow-md">
          {results.map((n) => (
            <button
              key={n.id}
              type="button"
              className="flex w-full items-center gap-2 px-2.5 py-1.5 text-left text-caption-sm text-text-primary hover:bg-surface-canvas"
              onMouseDown={(e) => {
                e.preventDefault();
                onJump(n);
                setQ('');
                setOpen(false);
              }}
            >
              <span className="inline-block h-2 w-2 shrink-0 rounded-full" style={{ backgroundColor: entityTypeColor(n.entityType) }} />
              <span className="truncate">{n.name ?? n.label ?? n.id}</span>
            </button>
          ))}
        </div>
      ) : open && q.trim() ? (
        <div className="mt-1 rounded-md border border-border-subtle bg-surface-sheet px-2.5 py-2 shadow-md text-caption-sm text-text-muted">No match</div>
      ) : null}
    </div>
  );
}

function fmtScore(v: number | null): string {
  if (v == null || !Number.isFinite(v)) return '—';
  return `${Math.round(v * 100)}%`;
}

/** Google Maps deep-link for a KG node (lat/lon only — no place_id in payload). */
function nodeMapsUrl(n: KgNode): string | null {
  if (n.lat != null && n.lon != null) {
    return `https://www.google.com/maps/search/?api=1&query=${n.lat},${n.lon}`;
  }
  return null;
}

/* -------------------------------------------------------------------------- */
/* Growth sparkline (pure SVG — no chart dep, mirrors ModelMixPanel's CSS bars) */
/* -------------------------------------------------------------------------- */

function GrowthSparkline({ growth }: { growth: KgStats['growth'] }) {
  const points = growth;
  if (points.length < 2) {
    return (
      <p className="text-caption-xs text-text-muted">
        {points.length === 1
          ? 'One run recorded — growth shows once a second run lands.'
          : 'No growth history yet.'}
      </p>
    );
  }
  const w = 180;
  const h = 36;
  const max = Math.max(...points.map((p) => p.cumulativeNodes), 1);
  const stepX = points.length > 1 ? w / (points.length - 1) : w;
  const coords = points.map((p, i) => {
    const x = i * stepX;
    const y = h - (p.cumulativeNodes / max) * (h - 4) - 2;
    return [x, y] as const;
  });
  const linePath = coords.map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
  const areaPath = `${linePath} L${w},${h} L0,${h} Z`;
  const latest = points[points.length - 1].cumulativeNodes;

  return (
    <div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        width={w}
        height={h}
        className="block"
        role="img"
        aria-label={`Knowledge graph growth: ${fmtInt(latest)} cumulative nodes across ${points.length} runs`}
      >
        <path d={areaPath} fill={cssProp('--platform-chart-growth', '#76BC21')} fillOpacity={0.12} />
        <path d={linePath} fill="none" stroke={cssProp('--platform-chart-growth', '#76BC21')} strokeWidth={1.5} strokeLinejoin="round" strokeLinecap="round" />
        {coords.length > 0 ? (
          <circle cx={coords[coords.length - 1][0]} cy={coords[coords.length - 1][1]} r={2.5} fill={cssProp('--platform-chart-growth-dark', '#4A7C2A')} />
        ) : null}
      </svg>
      <p className="mt-0.5 text-caption-xs text-text-muted">
        {fmtInt(latest)} nodes over {points.length} runs
      </p>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Panel                                                                      */
/* -------------------------------------------------------------------------- */

export interface SwarmGraphPanelProps {
  className?: string;
  /** Spec 8: entity ID to auto-focus from citation deep-link. */
  focusedEntityId?: string | null;
  /** Called after the entity has been focused (clears the upstream state). */
  onFocusConsumed?: () => void;
}

export function SwarmGraphPanel({ className, focusedEntityId, onFocusConsumed }: SwarmGraphPanelProps) {
  // --- "different assumptions" filter knobs -------------------------------
  const [assetClass, setAssetClass] = useState<string>('');
  const [country, setCountry] = useState<string>('');
  const [predicates, setPredicates] = useState<string[]>([]); // empty = all four
  const [minConfidence, setMinConfidence] = useState<number>(0);
  const [sinceRun, setSinceRun] = useState<string>('');
  const [limit, setLimit] = useState<number>(DEFAULT_LIMIT);
  const [groupBy, setGroupBy] = useState<GroupDimension>(DEFAULT_GROUP_BY);

  // --- Run B: hub overlay · growth replay · click-to-expand ----------------
  const [connectGroups, setConnectGroups] = useState(false);
  const [playheadRun, setPlayheadRun] = useState<string | null>(null); // null = all visible
  const [playing, setPlaying] = useState(false);
  const [loopReplay, setLoopReplay] = useState(false); // Spec 6: growth replay loop
  // Additively-merged ego nodes/links from click-to-expand (de-duped on merge).
  const [egoNodes, setEgoNodes] = useState<KgNode[]>([]);
  const [egoLinks, setEgoLinks] = useState<KgLink[]>([]);
  const [expanding, setExpanding] = useState(false);
  const [expandToast, setExpandToast] = useState<string | null>(null);
  const [curateOpen, setCurateOpen] = useState(false);

  const { data, loading, error, refresh } = useKgGraph({
    assetClass: assetClass || undefined,
    country: country || undefined,
    predicates: predicates.length > 0 ? predicates : undefined,
    minConfidence: minConfidence > 0 ? minConfidence : undefined,
    sinceRun: sinceRun || undefined,
    limit,
  });
  const { data: stats, refresh: refreshStats } = useKgStats();

  const [selected, setSelected] = useState<KgNode | null>(null);
  const [hoverId, setHoverId] = useState<string | null>(null);
  const graphRef = useRef<ForceGraphMethods<SimNode, KgLink> | undefined>(undefined);

  // Auto-size the canvas to its container (ResizeObserver, like a chart shell).
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [size, setSize] = useState<{ width: number; height: number }>({ width: 0, height: 0 });
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (rect) setSize({ width: Math.floor(rect.width), height: Math.floor(rect.height) });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Stable option sets: union of every facet seen so far + the always-present
  // canonical palette keys, so toggling a filter never empties the others.
  const assetClassOpts = useMemo(() => {
    const seen = new Set(Object.keys(stats?.byAssetClass ?? {}));
    for (const n of data?.nodes ?? []) if (n.assetClass) seen.add(n.assetClass);
    return Array.from(seen).filter(Boolean).sort();
  }, [stats, data]);

  const countryOpts = useMemo(() => {
    const seen = new Set(Object.keys(stats?.byCountry ?? {}));
    for (const n of data?.nodes ?? []) if (n.country) seen.add(n.country);
    return Array.from(seen).filter((c) => c && c !== '??').sort();
  }, [stats, data]);

  const runOpts = useMemo(
    () => (stats?.growth ?? []).map((p) => p.runRef).filter((r) => r && r !== 'unknown'),
    [stats],
  );

  // The real graph = server nodes/links + any additively-merged ego nodes/links
  // from click-to-expand, de-duped by id / link key. Kept separate from the hub
  // overlay so the hub toggle never mutates real provenance.
  const realNodes = useMemo<KgNode[]>(() => {
    const base = data?.nodes ?? [];
    if (egoNodes.length === 0) return base;
    const byId = new Map<string, KgNode>();
    for (const n of base) byId.set(n.id, n);
    for (const n of egoNodes) if (!byId.has(n.id)) byId.set(n.id, n);
    return Array.from(byId.values());
  }, [data, egoNodes]);

  const realLinks = useMemo<KgLink[]>(() => {
    const base = data?.links ?? [];
    if (egoLinks.length === 0) return base;
    const seen = new Set<string>();
    const out: KgLink[] = [];
    for (const l of [...base, ...egoLinks]) {
      const k = linkKey(endpointId(l.source) ?? '', endpointId(l.target) ?? '', l.predicate);
      if (seen.has(k)) continue;
      seen.add(k);
      out.push(l);
    }
    return out;
  }, [data, egoLinks]);

  // The hub overlay (one synthetic hub per non-ungrouped group + membership
  // links) — only materialised when "Connect groups" is on.
  const hubOverlay = useMemo(() => {
    if (!connectGroups || realNodes.length === 0) return { hubs: [], links: [] };
    return synthesizeHubs(buildGroups(realNodes, groupBy), groupBy);
  }, [connectGroups, realNodes, groupBy]);

  // Tag every node with its group key for the active dimension and append hubs.
  // Mutating the real nodes in place (rather than cloning) keeps node identity
  // stable so the simulation doesn't re-seed; the force accessor + hull pass
  // both read `node.group`. Hub nodes carry their own group + `hub` marker.
  const graphData = useMemo<GraphData<KgNode, KgLink>>(() => {
    const nodes = realNodes as SimNode[];
    for (const n of nodes) {
      n.group = groupKey(n, groupBy);
      n.hub = false;
    }
    const hubNodes: SimNode[] = hubOverlay.hubs.map((h) => ({
      id: h.id,
      label: h.label,
      assetClass: null,
      country: null,
      region: null,
      locality: null,
      entityType: null,
      degree: h.memberIds.length,
      lat: null,
      lon: null,
      relevance: null,
      confidence: null,
      industryLabel: null,
      volumeTpd: null,
      firstSeenRun: null, // synthetic ⇒ always visible during growth replay
      lastSeenRun: null,
      group: h.groupId,
      hub: true,
    }));
    return {
      nodes: [...nodes, ...hubNodes],
      links: [...(realLinks as SimLink[]), ...(hubOverlay.links as SimLink[])],
    };
  }, [realNodes, realLinks, groupBy, hubOverlay]);

  // Ordered unique first-seen runs across the rendered nodes — the growth
  // scrubber's domain. Prefer the stats growth series (canonical run order),
  // falling back to the nodes themselves.
  const runStops = useMemo(() => {
    const fromStats = (stats?.growth ?? [])
      .map((p) => p.runRef)
      .filter((r) => r && r !== 'unknown');
    if (fromStats.length >= 2) return Array.from(new Set(fromStats)).sort();
    return growthRunStops(realNodes);
  }, [stats, realNodes]);

  // Snap a stale playhead back to "all" if the active run leaves the domain
  // (e.g. after a filter change shrinks the run set).
  useEffect(() => {
    if (playheadRun != null && !runStops.includes(playheadRun)) {
      setPlayheadRun(null);
      setPlaying(false);
    }
  }, [runStops, playheadRun]);

  // Deterministic territory anchors for each group under the active dimension.
  // Built from the real nodes (incl. merged ego nodes) so expanded territories
  // get anchors too; hub nodes share their group's center by construction.
  const centersById = useMemo<Record<string, Point>>(() => {
    if (realNodes.length === 0 || size.width === 0 || size.height === 0) return {};
    const groups = buildGroups(realNodes, groupBy);
    return groupCenters(Array.from(groups.keys()), size.width, size.height);
  }, [realNodes, groupBy, size.width, size.height]);
  const centersRef = useRef(centersById);
  centersRef.current = centersById;

  // O(1) neighbour + incident-link lookup for focus highlighting. Includes the
  // membership links so hovering a hub rings its whole territory.
  const adjacency = useMemo(() => buildAdjacency(graphData.links as KgLink[]), [graphData]);

  // id → node, for the growth-replay link-visibility test (both endpoints must
  // be visible). Reads `firstSeenRun` off resolved endpoints regardless of order.
  const nodeById = useMemo(() => {
    const m = new Map<string, SimNode>();
    for (const n of graphData.nodes as SimNode[]) m.set(n.id, n);
    return m;
  }, [graphData]);

  const matched = data?.total.matchedNodes ?? 0;
  const totalNodes = stats?.entityCount ?? data?.total.nodes ?? 0;
  const rendered = data?.nodes.length ?? 0;
  const hasFilters =
    !!assetClass || !!country || predicates.length > 0 || minConfidence > 0 || !!sinceRun;

  // The active focus = hover takes precedence, else the selected node.
  const focusId = hoverId ?? selected?.id ?? null;
  const highlight = useMemo(() => {
    if (!focusId) return { nodes: new Set<string>(), links: new Set<string>() };
    const nodes = new Set<string>([focusId]);
    for (const nb of adjacency.neighbors.get(focusId) ?? []) nodes.add(nb);
    return { nodes, links: adjacency.linksByNode.get(focusId) ?? new Set<string>() };
  }, [focusId, adjacency]);
  // Keep the latest highlight readable inside the canvas callbacks without
  // re-binding them (which would thrash the renderer) on every hover.
  const highlightRef = useRef(highlight);
  highlightRef.current = highlight;
  const focusIdRef = useRef(focusId);
  focusIdRef.current = focusId;

  const refreshAll = useCallback(() => {
    void refresh();
    void refreshStats();
  }, [refresh, refreshStats]);

  const clearFilters = useCallback(() => {
    setAssetClass('');
    setCountry('');
    setPredicates([]);
    setMinConfidence(0);
    setSinceRun('');
    setLimit(DEFAULT_LIMIT);
    setSelected(null);
    setHoverId(null);
    setPlayheadRun(null);
    setPlaying(false);
    setEgoNodes([]);
    setEgoLinks([]);
  }, []);

  /* --- Run B: growth replay — advance the playhead on an interval. --------- */
  const onTogglePlay = useCallback(() => {
    setPlaying((prev) => {
      const next = !prev;
      // Starting from "All": rewind to the first run so play visibly grows.
      if (next) setPlayheadRun((cur) => cur ?? runStops[0] ?? null);
      return next;
    });
  }, [runStops]);

  useEffect(() => {
    if (!playing || runStops.length < 2) return;
    const id = window.setInterval(() => {
      setPlayheadRun((cur) => {
        const idx = cur == null ? -1 : runStops.indexOf(cur);
        const nextIdx = idx + 1;
        if (nextIdx >= runStops.length) {
          if (loopReplay) return runStops[0]; // Spec 6: loop → restart
          setPlaying(false);
          return runStops[runStops.length - 1];
        }
        return runStops[nextIdx];
      });
    }, GROWTH_STEP_MS);
    return () => window.clearInterval(id);
  }, [playing, runStops, loopReplay]);

  /* --- Run B: click-to-expand — fetch + merge an ego net additively. ------- */
  const expandToastTimer = useRef<number | null>(null);
  const flashToast = useCallback((msg: string) => {
    setExpandToast(msg);
    if (expandToastTimer.current != null) window.clearTimeout(expandToastTimer.current);
    expandToastTimer.current = window.setTimeout(() => setExpandToast(null), EXPAND_TOAST_MS);
  }, []);
  useEffect(
    () => () => {
      if (expandToastTimer.current != null) window.clearTimeout(expandToastTimer.current);
    },
    [],
  );

  const expandNode = useCallback(
    async (entityId: string) => {
      if (expanding) return;
      setExpanding(true);
      try {
        const ego = await fetchKgNeighbors(entityId, EXPAND_DEPTH);
        const knownIds = new Set(realNodes.map((n) => n.id));
        const freshNodes = ego.nodes.filter((n) => !knownIds.has(n.id));
        const knownLinkKeys = new Set(
          realLinks.map((l) =>
            linkKey(endpointId(l.source) ?? '', endpointId(l.target) ?? '', l.predicate),
          ),
        );
        const freshLinks = ego.links.filter(
          (l) => !knownLinkKeys.has(linkKey(l.source, l.target, l.predicate)),
        );
        if (freshNodes.length === 0 && freshLinks.length === 0) {
          flashToast('No new neighbours — this entity is already fully expanded.');
          return;
        }
        if (freshNodes.length > 0) setEgoNodes((prev) => [...prev, ...freshNodes]);
        if (freshLinks.length > 0) setEgoLinks((prev) => [...prev, ...freshLinks]);
        flashToast(
          `Added ${freshNodes.length} ${freshNodes.length === 1 ? 'entity' : 'entities'}` +
            (freshLinks.length > 0 ? ` · ${freshLinks.length} relations` : ''),
        );
        // Let new nodes settle into their territory without a full re-seed.
        graphRef.current?.d3ReheatSimulation();
      } catch {
        flashToast('Could not expand this entity.');
      } finally {
        setExpanding(false);
      }
    },
    [expanding, realNodes, realLinks, flashToast],
  );

  // Spec 8: auto-focus entity from citation deep-link (focusedEntityId prop).
  const focusConsumedRef = useRef(false);
  useEffect(() => {
    if (!focusedEntityId || focusConsumedRef.current) return;
    // Expand the entity's ego net (idempotent — "no new neighbours" toast if
    // already present). The force graph will auto-layout the new nodes.
    void expandNode(focusedEntityId);
    focusConsumedRef.current = true;
    const id = setTimeout(() => { focusConsumedRef.current = false; }, 500);
    onFocusConsumed?.();
    return () => clearTimeout(id);
  }, [focusedEntityId]); // eslint-disable-line react-hooks/exhaustive-deps

  const togglePredicate = useCallback((p: string) => {
    setSelected(null);
    setPredicates((prev) => (prev.includes(p) ? prev.filter((x) => x !== p) : [...prev, p]));
  }, []);

  const toggleAssetClass = useCallback((f: string) => {
    setSelected(null);
    setAssetClass((prev) => (prev === f ? '' : f));
  }, []);

  const toggleCountry = useCallback((c: string) => {
    setSelected(null);
    setCountry((prev) => (prev === c ? '' : c));
  }, []);

  // Switching the group-by dimension re-derives groups/centers/hulls and
  // re-heats the sim briefly so territories re-form live.
  const onGroupByChange = useCallback((dim: GroupDimension) => {
    setGroupBy(dim);
    graphRef.current?.d3ReheatSimulation();
  }, []);

  /* --- d3 forces: install the clustering force on mount + data/group change. */
  useEffect(() => {
    const g = graphRef.current;
    if (!g || rendered === 0) return;
    const cluster = forceCluster<SimNode>()
      .centers((node) => centersRef.current[node.group ?? ''] ?? undefined)
      .strength(CLUSTER_STRENGTH);
    g.d3Force('cluster', cluster);
    g.d3ReheatSimulation();
    // Keep the existing charge + link forces (the library installs them); we
    // only add `cluster`. Re-run whenever the data identity or grouping changes.
  }, [graphData, groupBy, rendered]);

  // Latest playhead, readable inside the canvas callbacks + visibility
  // accessors without re-binding them on every step.
  const playheadRunRef = useRef(playheadRun);
  playheadRunRef.current = playheadRun;

  /* --- hull territories: throttled convex-hull cache, drawn pre-frame. ---- */
  const frameRef = useRef(0);
  const hullsRef = useRef<
    Array<{ group: string; color: string; path: Path2D; cx: number; cy: number; count: number }>
  >([]);

  const recomputeHulls = useCallback(() => {
    const playhead = playheadRunRef.current;
    // Territories enclose only *real*, currently-visible members — never the
    // synthetic hubs, and never nodes hidden by the growth playhead.
    const nodes = (graphData.nodes as SimNode[]).filter(
      (n) => !n.hub && n.x != null && n.y != null && isNodeVisibleAt(n.firstSeenRun, playhead),
    );
    const byGroup = new Map<string, SimNode[]>();
    for (const n of nodes) {
      const key = n.group ?? '';
      const bucket = byGroup.get(key);
      if (bucket) bucket.push(n);
      else byGroup.set(key, [n]);
    }
    const next: typeof hullsRef.current = [];
    for (const [group, members] of byGroup) {
      if (members.length < HULL_MIN_MEMBERS) continue;
      const cx = members.reduce((s, n) => s + (n.x ?? 0), 0) / members.length;
      const cy = members.reduce((s, n) => s + (n.y ?? 0), 0) / members.length;
      const pts = members.map((n) => [n.x as number, n.y as number] as [number, number]);
      // polygonHull needs ≥3 points; for exactly 2 members draw a soft capsule
      // by padding the segment endpoints into a 4-point box.
      let ring: Array<[number, number]> | null = polygonHull(pts);
      if (!ring) ring = pts;
      // Pad each vertex outward from the centroid so the territory hugs but
      // doesn't clip its nodes.
      const padded = ring.map(([x, y]) => {
        const dx = x - cx;
        const dy = y - cy;
        const d = Math.hypot(dx, dy) || 1;
        return [x + (dx / d) * HULL_PAD, y + (dy / d) * HULL_PAD] as [number, number];
      });
      next.push({
        group,
        color: groupColor(groupBy, group),
        path: smoothClosedPath(padded),
        cx,
        cy,
        count: members.length,
      });
    }
    hullsRef.current = next;
  }, [graphData, groupBy]);

  const onRenderFramePre = useCallback(
    (ctx: CanvasRenderingContext2D, globalScale: number) => {
      frameRef.current += 1;
      if (frameRef.current % HULL_RECOMPUTE_EVERY === 0 || hullsRef.current.length === 0) {
        recomputeHulls();
      }
      const dimmed = focusIdRef.current != null;
      for (const hull of hullsRef.current) {
        ctx.save();
        ctx.globalAlpha = dimmed ? 0.04 : 0.08;
        ctx.fillStyle = hull.color;
        ctx.fill(hull.path);
        ctx.globalAlpha = dimmed ? 0.12 : 0.28;
        ctx.lineWidth = 1.5 / globalScale;
        ctx.strokeStyle = hull.color;
        ctx.stroke(hull.path);
        ctx.restore();

        // Territory label near the centroid (skip when focusing, to reduce noise).
        if (!dimmed && hull.group) {
          const fontSize = Math.max(11, 13 / globalScale);
          ctx.save();
          ctx.font = `600 ${fontSize}px Inter, system-ui, sans-serif`;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillStyle = cssProp('--platform-canvas-hull-fill', 'rgba(28, 25, 23, 0.55)');
          ctx.fillText(`${hull.group}  ·  ${hull.count}`, hull.cx, hull.cy);
          ctx.restore();
        }
      }
    },
    [recomputeHulls],
  );

  /* --- node rendering: degree-sized circle + focus ring + dim/label. ------ */
  const nodeCanvasObject = useCallback(
    (node: SimNode, ctx: CanvasRenderingContext2D, globalScale: number) => {
      const x = node.x ?? 0;
      const y = node.y ?? 0;
      const hi = highlightRef.current;
      const focusActive = focusIdRef.current != null;
      const isHighlighted = !focusActive || hi.nodes.has(node.id);
      const isFocus = focusIdRef.current === node.id;

      ctx.save();
      ctx.globalAlpha = isHighlighted ? 1 : DIM_ALPHA;

      // Synthetic hub: larger, group-colored, ringed rounded-square, always
      // labelled — distinct from the round asset-class-colored real entities.
      if (node.hub) {
        const s = 6 + Math.min(6, Math.sqrt(Math.max(1, node.degree)));
        const color = groupColor(groupBy, node.group ?? '');
        // outer ring
        ctx.beginPath();
        ctx.arc(x, y, s + 3, 0, 2 * Math.PI);
        ctx.lineWidth = 1.25 / globalScale;
        ctx.strokeStyle = color;
        ctx.globalAlpha = (isHighlighted ? 1 : DIM_ALPHA) * 0.5;
        ctx.stroke();
        ctx.globalAlpha = isHighlighted ? 1 : DIM_ALPHA;
        // rounded square body
        const radius = 3;
        ctx.beginPath();
        ctx.moveTo(x - s + radius, y - s);
        ctx.arcTo(x + s, y - s, x + s, y + s, radius);
        ctx.arcTo(x + s, y + s, x - s, y + s, radius);
        ctx.arcTo(x - s, y + s, x - s, y - s, radius);
        ctx.arcTo(x - s, y - s, x + s, y - s, radius);
        ctx.closePath();
        ctx.fillStyle = color;
        ctx.fill();
        ctx.lineWidth = 1.5 / globalScale;
        ctx.strokeStyle = cssProp('--platform-canvas-node-stroke', '#ffffff');
        ctx.stroke();
        if (isHighlighted && node.label) {
          const fontSize = Math.max(10, 12 / globalScale);
          ctx.font = `600 ${fontSize}px Inter, system-ui, sans-serif`;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'top';
          ctx.fillStyle = cssProp('--platform-canvas-label-fill', 'rgba(28, 25, 23, 0.9)');
          ctx.fillText(node.label, x, y + s + 2);
        }
        ctx.restore();
        return;
      }

      const r = (1 + Math.sqrt(Math.max(0, node.degree))) * 1.6;

      // Focus / neighbour ring.
      if (focusActive && isHighlighted) {
        ctx.beginPath();
        ctx.arc(x, y, r + (isFocus ? 4 : 2.5), 0, 2 * Math.PI);
        ctx.lineWidth = (isFocus ? 2 : 1.25) / globalScale;
        ctx.strokeStyle = isFocus
          ? cssProp('--platform-canvas-focus-ring', '#4A7C2A')
          : cssProp('--platform-canvas-dimmed-bg', 'rgba(74, 124, 42, 0.5)');
        ctx.stroke();
      }

      ctx.beginPath();
      ctx.arc(x, y, r, 0, 2 * Math.PI);
      // Color by KG entity type first (parcel / catalyst / zoning_district /
      // company / region), falling back to asset class — so catalysts + zoning
      // nodes (no asset class) still read in their brand color and match the
      // entity-type legend.
      ctx.fillStyle = entityTypeColor(node.entityType ?? node.assetClass);
      ctx.fill();
      ctx.lineWidth = 1 / globalScale;
      ctx.strokeStyle = cssProp('--platform-canvas-node-stroke', '#ffffff');
      ctx.stroke();

      // Labels: hubs always, the focus + its neighbours, and everything at high
      // zoom — but never the dimmed background when a focus is active.
      const showLabel =
        isHighlighted &&
        (node.degree >= HUB_DEGREE || isFocus || (focusActive && hi.nodes.has(node.id)) || globalScale > 2.5);
      if (showLabel && node.label) {
        const fontSize = Math.max(9, 11 / globalScale);
        ctx.font = `500 ${fontSize}px Inter, system-ui, sans-serif`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        ctx.fillStyle = cssProp('--platform-canvas-label-fill', 'rgba(28, 25, 23, 0.85)');
        ctx.fillText(node.label, x, y + r + 1.5);
      }
      ctx.restore();
    },
    [groupBy],
  );

  /* --- link styling: predicate color, focus emphasis, flowing particles. -- */
  const linkColorFn = useCallback((link: SimLink) => {
    // Membership (hub→member) links are clearly secondary: thin dashed grey.
    if (link.predicate === HUB_MEMBERSHIP_PREDICATE) return cssProp('--platform-canvas-dimmed-link', 'rgba(120, 113, 108, 0.28)');
    const base = predicateColor(link.predicate);
    if (focusIdRef.current == null) return base;
    const key = makeLinkKey(link);
    return highlightRef.current.links.has(key) ? base : cssProp('--platform-canvas-dimmed-bg', 'rgba(168, 162, 158, 0.1)');
  }, []);
  const linkWidthFn = useCallback((link: SimLink) => {
    if (link.predicate === HUB_MEMBERSHIP_PREDICATE) return 0.4;
    const base = 0.5 + link.confidence * 1.5;
    if (focusIdRef.current == null) return base;
    return highlightRef.current.links.has(makeLinkKey(link)) ? base + 1 : base;
  }, []);
  const linkLineDashFn = useCallback(
    (link: SimLink) => (link.predicate === HUB_MEMBERSHIP_PREDICATE ? [2, 3] : null),
    [],
  );
  const linkParticlesFn = useCallback((link: SimLink) => {
    // Membership links carry no particles (cheap; keeps focus on real edges).
    if (link.predicate === HUB_MEMBERSHIP_PREDICATE) return 0;
    if (focusIdRef.current != null && highlightRef.current.links.has(makeLinkKey(link))) return 4;
    return 1;
  }, []);
  const linkParticleColorFn = useCallback((link: SimLink) => predicateColor(link.predicate), []);
  // Curve parallel relations between the same pair apart so they don't overlap.
  const curvatureByKey = useMemo(() => computeCurvatures(data?.links ?? []), [data]);
  const linkCurvatureFn = useCallback(
    (link: SimLink) => curvatureByKey.get(makeLinkKey(link)) ?? 0,
    [curvatureByKey],
  );

  /* --- growth replay: mask via visibility (NO re-layout). A new function
   * identity per playhead change triggers react-force-graph's `notifyRedraw`,
   * so the canvas repaints even when the simulation is cooled. */
  const nodeVisibilityFn = useCallback(
    (node: SimNode) => isNodeVisibleAt(node.firstSeenRun, playheadRun),
    [playheadRun],
  );
  const linkVisibilityFn = useCallback(
    (link: SimLink) => {
      if (playheadRun == null) return true;
      const s = endpointId(link.source);
      const t = endpointId(link.target);
      const sNode = s != null ? nodeById.get(s) : undefined;
      const tNode = t != null ? nodeById.get(t) : undefined;
      // A link shows only when both endpoints are visible at the playhead.
      return (
        isNodeVisibleAt(sNode?.firstSeenRun ?? null, playheadRun) &&
        isNodeVisibleAt(tNode?.firstSeenRun ?? null, playheadRun)
      );
    },
    [playheadRun, nodeById],
  );

  const nodeLabel = useCallback((node: SimNode) => {
    if (node.hub) return `${node.label} · territory hub`;
    const place = [node.country, node.region].filter(Boolean).join(' · ');
    // `relevance` carries the parcel investment_score (0..1) on the KG node.
    const score = node.relevance != null ? ` · inv ${fmtScore(node.relevance)}` : '';
    return `${node.label ?? 'Unknown'}${place ? ` (${place})` : ''}${score}`;
  }, []);

  const onNodeHover = useCallback((node: SimNode | null) => {
    setHoverId(node?.id ?? null);
  }, []);

  // Manual double-click detection (the lib has no double-click prop): a second
  // click on the same node within 280ms = expand; a single click = select/center.
  const lastClickRef = useRef<{ id: string; t: number }>({ id: '', t: 0 });
  const onNodeClick = useCallback(
    (node: SimNode) => {
      const now = Date.now();
      const prev = lastClickRef.current;
      lastClickRef.current = { id: node.id, t: now };
      if (prev.id === node.id && now - prev.t < 280 && !node.hub) {
        void expandNode(node.id); // double-click = expand the ego net
        return;
      }
      setSelected(node);
      const g = graphRef.current;
      if (g && node.x != null && node.y != null) {
        g.centerAt(node.x, node.y, 400);
      }
    },
    [expandNode],
  );

  // Right-click = expand (discoverable secondary affordance; never on a hub).
  const onNodeRightClick = useCallback(
    (node: SimNode) => {
      if (!node.hub) void expandNode(node.id);
    },
    [expandNode],
  );

  return (
    <div
      ref={containerRef}
      className={cn(
        'relative h-[calc(100vh-220px)] min-h-[480px] w-full overflow-hidden rounded-lg border border-border-subtle bg-white',
        className,
      )}
    >
      {/* Force-graph canvas */}
      {size.width > 0 && size.height > 0 && rendered > 0 ? (
        <ForceGraph2D
          ref={graphRef}
          width={size.width}
          height={size.height}
          graphData={graphData}
          backgroundColor={cssProp('--platform-canvas-node-stroke', '#ffffff')}
          nodeId="id"
          nodeRelSize={4}
          nodeCanvasObjectMode={() => 'replace'}
          nodeCanvasObject={nodeCanvasObject}
          nodeLabel={nodeLabel}
          nodeVisibility={nodeVisibilityFn}
          linkVisibility={linkVisibilityFn}
          linkColor={linkColorFn}
          linkWidth={linkWidthFn}
          linkLineDash={linkLineDashFn}
          linkCurvature={linkCurvatureFn}
          linkDirectionalParticles={linkParticlesFn}
          linkDirectionalParticleColor={linkParticleColorFn}
          linkDirectionalParticleWidth={2}
          linkDirectionalArrowLength={3}
          linkDirectionalArrowRelPos={1}
          onRenderFramePre={onRenderFramePre}
          cooldownTicks={COOLDOWN_TICKS}
          warmupTicks={20}
          d3VelocityDecay={0.3}
          onNodeHover={onNodeHover}
          onNodeClick={onNodeClick}
          onNodeRightClick={onNodeRightClick}
          onBackgroundClick={() => setSelected(null)}
          onEngineStop={() => {
            recomputeHulls();
            graphRef.current?.zoomToFit(400, 40);
          }}
        />
      ) : null}

      {/* Spec 6: node search — jump to any entity by name/ID (client-side filter) */}
      <NodeSearchBox
        nodes={realNodes}
        onJump={(node) => {
          setSelected(node);
          const g = graphRef.current;
          if (g && node.x != null && node.y != null) g.centerAt(node.x, node.y, 400);
        }}
      />

      {/* Control rail (top-left) = the "different assumptions" knobs + group-by. */}
      <GraphControlRail
        groupBy={groupBy}
        onGroupByChange={onGroupByChange}
        connectGroups={connectGroups}
        onToggleConnectGroups={() => setConnectGroups((v) => !v)}
        assetClass={assetClass}
        onToggleAssetClass={toggleAssetClass}
        assetClassOpts={assetClassOpts}
        country={country}
        onToggleCountry={toggleCountry}
        countryOpts={countryOpts}
        predicates={predicates}
        onTogglePredicate={togglePredicate}
        minConfidence={minConfidence}
        onMinConfidenceChange={(v) => {
          setSelected(null);
          setMinConfidence(v);
        }}
        sinceRun={sinceRun}
        onSinceRunChange={(v) => {
          setSelected(null);
          setSinceRun(v);
        }}
        runOpts={runOpts}
        limit={limit}
        onLimitChange={(v) => {
          setSelected(null);
          setLimit(v);
        }}
        limitOptions={LIMIT_OPTIONS}
        hasFilters={hasFilters}
        onClearFilters={clearFilters}
        onRefresh={refreshAll}
        loading={loading}
      />

      {/* Headline KPIs + growth sparkline (top-right) */}
      <Card variant="floating" padding="sm" className="absolute right-3 top-3 z-chrome w-[220px]">
        <p className="mb-1.5 text-caption-xs font-medium uppercase tracking-[0.16em] text-text-muted">
          Knowledge graph
        </p>
        <dl className="grid grid-cols-2 gap-x-3 gap-y-1.5">
          <div>
            <dt className="text-caption-xs text-text-muted">Entities</dt>
            <dd className="text-body-md tabular-nums-strict font-semibold text-text-primary">
              {fmtInt(totalNodes)}
            </dd>
          </div>
          <div>
            <dt className="text-caption-xs text-text-muted">Edges</dt>
            <dd className="text-body-md tabular-nums-strict font-semibold text-text-primary">
              {fmtInt(stats?.edgeCount ?? data?.total.edges ?? 0)}
            </dd>
          </div>
          <div>
            <dt className="text-caption-xs text-text-muted">Matched</dt>
            <dd className="text-body-sm tabular-nums-strict text-text-secondary">{fmtInt(matched)}</dd>
          </div>
          <div>
            <dt className="text-caption-xs text-text-muted">Shown</dt>
            <dd className="text-body-sm tabular-nums-strict text-text-secondary">{fmtInt(rendered)}</dd>
          </div>
        </dl>
        <div className="mt-2 border-t border-border-subtle pt-2">
          <p className="mb-1 text-caption-xs font-medium uppercase tracking-[0.14em] text-text-muted">
            Growth
          </p>
          <GrowthSparkline growth={stats?.growth ?? []} />
        </div>
      </Card>

      {/* Growth replay scrubber (bottom-center) — slim, unobtrusive. */}
      {runStops.length >= 2 ? (
        <div className="absolute bottom-3 left-1/2 z-chrome -translate-x-1/2 flex flex-col items-center gap-1">
          <GrowthTimeline
            runs={runStops}
            value={playheadRun}
            playing={playing}
            onChange={setPlayheadRun}
            onTogglePlay={onTogglePlay}
          />
          {/* Spec 6: loop toggle + playhead position label */}
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setLoopReplay((l) => !l)}
              aria-pressed={loopReplay}
              className={cn(
                'text-caption-xs rounded px-1.5 py-0.5 transition-colors',
                loopReplay ? 'bg-brand-green-100 text-brand-green-700' : 'text-text-muted hover:text-text-secondary',
              )}
              title={loopReplay ? 'Looping — click to stop at end' : 'Click to loop replay'}
            >
              {loopReplay ? '⟳ Loop' : '→ Once'}
            </button>
            <span className="text-caption-xs tabular-nums text-text-muted">
              {playheadRun
                ? `Run ${runStops.indexOf(playheadRun) + 1} / ${runStops.length}`
                : `${runStops.length} runs`}
            </span>
          </div>
        </div>
      ) : null}

      {/* Expand toast (above the growth bar) — added N / isolated / error. */}
      {expandToast ? (
        <div
          role="status"
          aria-live="polite"
          className="absolute bottom-[58px] left-1/2 z-toast -translate-x-1/2"
        >
          <Chip variant="brand" size="sm" prefix={<GitBranch size={12} strokeWidth={1.5} />}>
            {expandToast}
          </Chip>
        </div>
      ) : null}

      {/* Truncation banner — sits just above the growth bar when both show. */}
      {data?.truncated ? (
        <div
          className={cn(
            'absolute left-1/2 z-chrome -translate-x-1/2',
            runStops.length >= 2 ? 'bottom-[58px]' : 'bottom-3',
          )}
        >
          <Chip variant="conditional" size="sm">
            Showing top {fmtInt(rendered)} of {fmtInt(matched)} by connectivity
          </Chip>
        </div>
      ) : null}

      {/* Node detail card (bottom-right) */}
      {selected ? (
        <Card variant="floating" padding="sm" className="absolute bottom-3 right-3 z-chrome w-[280px]">
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0">
              <span className="inline-flex items-center gap-1.5">
                <span
                  aria-hidden="true"
                  className="inline-block h-2.5 w-2.5 shrink-0 rounded-full"
                  style={{ backgroundColor: entityTypeColor(selected.entityType ?? selected.assetClass) }}
                />
                <span className="truncate text-body-sm font-semibold text-text-primary">
                  {selected.label ?? 'Unknown entity'}
                </span>
              </span>
            </div>
            <IconButton
              aria-label="Close detail"
              variant="ghost"
              size="sm"
              onClick={() => setSelected(null)}
            >
              <X size={14} strokeWidth={1.5} />
            </IconButton>
          </div>
          <dl className="mt-2 space-y-1">
            <DetailRow label="Asset class" value={selected.assetClass ?? '—'} />
            <DetailRow label="Country" value={selected.country ?? '—'} />
            {selected.region ? <DetailRow label="Region" value={selected.region} /> : null}
            {selected.locality ? <DetailRow label="Locality" value={selected.locality} /> : null}
            <DetailRow label="Type" value={selected.entityType ?? '—'} />
            {selected.industryLabel ? (
              <DetailRow label="Industry" value={selected.industryLabel} />
            ) : null}
            <DetailRow label="Connections" value={fmtInt(selected.degree)} />
            {/* `relevance` carries the parcel investment_score (0..1) on the KG
                node; `confidence` is the discovery confidence. */}
            {selected.relevance != null ? (
              <DetailRow label="Investment" value={fmtScore(selected.relevance)} />
            ) : null}
            {selected.confidence != null ? (
              <DetailRow label="Confidence" value={fmtScore(selected.confidence)} />
            ) : null}
            <DetailRow label="First seen" value={selected.firstSeenRun ?? '—'} />
            <DetailRow label="Last seen" value={selected.lastSeenRun ?? '—'} />
          </dl>
          <div className="mt-2.5 flex items-center justify-between gap-2 border-t border-border-subtle pt-2">
            <button
              type="button"
              onClick={() => void expandNode(selected.id)}
              disabled={expanding}
              className={cn(
                'inline-flex items-center gap-1.5 rounded-sm px-1.5 py-1 text-caption-sm font-medium transition-colors duration-micro',
                'focus-visible:outline-none focus-visible:shadow-focus-green',
                expanding
                  ? 'text-text-muted'
                  : 'text-brand-green-700 hover:bg-brand-green-100/60',
              )}
            >
              {expanding ? (
                <Loader2 size={12} strokeWidth={1.5} aria-hidden="true" className="motion-safe:animate-spin" />
              ) : (
                <GitBranch size={12} strokeWidth={1.5} aria-hidden="true" />
              )}
              Expand neighbourhood
            </button>
            <button
              type="button"
              onClick={() => setCurateOpen(true)}
              className={cn(
                'inline-flex items-center gap-1.5 rounded-sm px-1.5 py-1 text-caption-sm font-medium transition-colors duration-micro',
                'text-brand-green-700 hover:bg-brand-green-100/60 focus-visible:outline-none focus-visible:shadow-focus-green',
              )}
            >
              <GitBranch size={12} strokeWidth={1.5} aria-hidden="true" />
              Curate
            </button>
            {nodeMapsUrl(selected) ? (
              <a
                href={nodeMapsUrl(selected) as string}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 text-caption-sm font-medium text-brand-green-700 hover:underline"
              >
                Maps
                <ExternalLink size={12} strokeWidth={1.5} aria-hidden="true" />
              </a>
            ) : null}
          </div>
          <p className="mt-1.5 text-caption-xs text-text-muted">
            Double-click or right-click a node to expand it.
          </p>
        </Card>
      ) : null}

      {/* Change-set curation for the selected entity (dry-run → confirm → undo). */}
      <CurateEntitySheet
        open={curateOpen}
        onOpenChange={setCurateOpen}
        entity={
          selected
            ? {
                entityId: selected.id,
                name: selected.label ?? '',
                assetClass: selected.assetClass,
                country: selected.country,
                investmentScore: selected.relevance,
              }
            : null
        }
        onApplied={() => void refresh()}
      />

      {/* Loading skeleton (first load, no data yet) */}
      {loading && !data ? (
        <div className="absolute inset-0 z-slot grid place-items-center bg-white/70 backdrop-blur-sm">
          <div className="flex flex-col items-center gap-3" aria-busy="true">
            <Skeleton className="h-10 w-10 rounded-full" />
            <Skeleton className="h-3 w-40" />
          </div>
        </div>
      ) : null}

      {/* Error (fetch failed, no data) */}
      {error && !loading && !data ? (
        <div className="absolute inset-0 z-slot grid place-items-center bg-white/85 p-6 backdrop-blur-sm">
          <EmptyState
            icon={<Network size={48} strokeWidth={1} />}
            title="Could not load the knowledge graph"
            description={error}
            tone="error"
          />
        </div>
      ) : null}

      {/* Empty (loaded, zero nodes) */}
      {!loading && !error && rendered === 0 ? (
        <div className="absolute inset-0 z-slot grid place-items-center bg-white/85 p-6 backdrop-blur-sm">
          <EmptyState
            icon={<Network size={48} strokeWidth={1} />}
            title={hasFilters ? 'No entities match these assumptions' : 'The knowledge graph is empty'}
            description={
              hasFilters
                ? 'Relax a filter — lower the confidence floor, widen the run window, or clear the asset class/country.'
                : 'As the swarm and operator runs discover and relate land entities, the cross-run graph will assemble here.'
            }
            tone="neutral"
          />
        </div>
      ) : null}
    </div>
  );
}

function DetailRow({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3">
      <dt className="text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
        {label}
      </dt>
      <dd className="truncate text-caption-sm tabular-nums-strict text-text-primary">{value}</dd>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Canvas helpers                                                             */
/* -------------------------------------------------------------------------- */

/** The link key for a sim link whose endpoints may be ids or resolved nodes. */
function makeLinkKey(link: SimLink): string {
  const source = endpointId(link.source) ?? '';
  const target = endpointId(link.target) ?? '';
  return linkKey(source, target, link.predicate);
}

/**
 * Per-link curvature so duplicate / antiparallel relations between the same pair
 * fan apart instead of overlapping. The first link for an unordered pair stays
 * straight; each subsequent one bows a little further.
 */
function computeCurvatures(links: KgLink[]): Map<string, number> {
  const seen = new Map<string, number>();
  const out = new Map<string, number>();
  for (const link of links) {
    const source = endpointId(link.source) ?? '';
    const target = endpointId(link.target) ?? '';
    const pairKey = source < target ? `${source}~${target}` : `${target}~${source}`;
    const n = seen.get(pairKey) ?? 0;
    seen.set(pairKey, n + 1);
    // 0, ±0.2, ±0.4, … alternating sides for a balanced fan.
    const magnitude = Math.ceil(n / 2) * 0.2;
    const sign = n % 2 === 0 ? 1 : -1;
    out.set(makeLinkKeyFromIds(source, target, link.predicate), n === 0 ? 0 : magnitude * sign);
  }
  return out;
}

function makeLinkKeyFromIds(source: string, target: string, predicate: string): string {
  return linkKey(source, target, predicate);
}

/** Build a closed, quadratic-curve-smoothed Path2D through the hull vertices. */
function smoothClosedPath(points: Array<[number, number]>): Path2D {
  const path = new Path2D();
  const n = points.length;
  if (n === 0) return path;
  if (n < 3) {
    // Degenerate hull (1–2 points): draw a small rounded box so it still reads.
    const [x, y] = points[0];
    path.moveTo(x, y);
    for (let i = 1; i < n; i += 1) path.lineTo(points[i][0], points[i][1]);
    path.closePath();
    return path;
  }
  // Midpoint smoothing: move to the first edge midpoint, then quadratic-curve
  // through each vertex to the next midpoint — a closed Catmull-Rom-ish blob.
  const mid = (a: [number, number], b: [number, number]): [number, number] => [
    (a[0] + b[0]) / 2,
    (a[1] + b[1]) / 2,
  ];
  const start = mid(points[n - 1], points[0]);
  path.moveTo(start[0], start[1]);
  for (let i = 0; i < n; i += 1) {
    const curr = points[i];
    const next = points[(i + 1) % n];
    const m = mid(curr, next);
    path.quadraticCurveTo(curr[0], curr[1], m[0], m[1]);
  }
  path.closePath();
  return path;
}
