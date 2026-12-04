'use client';

/**
 * KgForceGraph — a compact, self-sizing `react-force-graph-2d` view of a KG
 * subgraph (nodes/links in the `KgNode` / `KgLink` shape).
 *
 * Extracted as a small shared primitive so the Assistant tab can render the
 * `GraphArtifact` the agent composes with the same brand palette + behavior as
 * the full Graph tab (`SwarmGraphPanel`), without bundling its filter rail.
 * The library reads `window`, so callers should mount it client-only; it also
 * auto-sizes to its container via a `ResizeObserver`.
 */
import dynamic from 'next/dynamic';
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ComponentType,
} from 'react';
import type {
  ForceGraphMethods,
  ForceGraphProps,
  GraphData,
  LinkObject,
  NodeObject,
} from 'react-force-graph-2d';
import { normalizeKgGraph, type KgLink, type KgNode } from '@/lib/api/kg';
import { entityTypeColor } from '@/lib/swarm/entityTypeColors';
import { predicateColor } from '@/lib/swarm/predicates';
import { cn } from '@/lib/utils';

/** Spec 11: read a CSS custom property with hex fallback (SSR-safe). */
function cssProp(name: string, fallback: string): string {
  if (typeof window === 'undefined') return fallback;
  return window.getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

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

type SimNode = NodeObject<KgNode>;
type SimLink = LinkObject<KgNode, KgLink>;

export interface KgForceGraphProps {
  nodes: KgNode[];
  links: KgLink[];
  className?: string;
  /** Disable interaction (drag/zoom) for an embedded, read-only mini view. */
  interactive?: boolean;
}

export function KgForceGraph({
  nodes,
  links,
  className,
  interactive = true,
}: KgForceGraphProps) {
  // Reuse the Graph tab's defensive normalizer so a malformed artifact never
  // crashes the d3 simulation (dangling link endpoints are dropped).
  const safe = useMemo(() => normalizeKgGraph({ nodes, links }), [nodes, links]);
  const graphData = useMemo<GraphData<KgNode, KgLink>>(
    () => ({ nodes: safe.nodes as SimNode[], links: safe.links as SimLink[] }),
    [safe],
  );

  const graphRef = useRef<ForceGraphMethods<SimNode, KgLink> | undefined>(undefined);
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

  const nodeVal = useCallback((node: SimNode) => 1 + Math.sqrt(Math.max(0, node.degree)), []);
  const nodeColorFn = useCallback((node: SimNode) => entityTypeColor(node.assetClass), []);
  const nodeLabel = useCallback((node: SimNode) => {
    const place = [node.country, node.industryLabel].filter(Boolean).join(' · ');
    return `${node.label ?? 'Unknown'}${place ? ` (${place})` : ''}`;
  }, []);
  const linkColorFn = useCallback((link: SimLink) => predicateColor(link.predicate), []);
  const linkWidthFn = useCallback((link: SimLink) => 0.5 + link.confidence * 1.5, []);

  const ready = size.width > 0 && size.height > 0 && safe.nodes.length > 0;

  return (
    <div
      ref={containerRef}
      className={cn('relative h-full w-full overflow-hidden', className)}
      role="img"
      aria-label={`Knowledge graph: ${safe.nodes.length} entities, ${safe.links.length} relations`}
    >
      {ready ? (
        <ForceGraph2D
          ref={graphRef}
          width={size.width}
          height={size.height}
          graphData={graphData}
          backgroundColor={cssProp('--platform-canvas-node-stroke', '#ffffff')}
          nodeId="id"
          nodeRelSize={4}
          nodeVal={nodeVal}
          nodeColor={nodeColorFn}
          nodeLabel={nodeLabel}
          linkColor={linkColorFn}
          linkWidth={linkWidthFn}
          linkDirectionalParticles={0}
          cooldownTicks={60}
          warmupTicks={16}
          d3VelocityDecay={0.32}
          enableZoomInteraction={interactive}
          enablePanInteraction={interactive}
          enableNodeDrag={interactive}
          onEngineStop={() => graphRef.current?.zoomToFit(300, 24)}
        />
      ) : null}
    </div>
  );
}
