/**
 * kgGraphModel — the pure structure engine behind the Graph tab.
 *
 * Many KG entities carry no explicit edge (the land schema has seven
 * predicates: OWNS / LISTED_BY / ANCHORED_BY / NEAR / WITHIN / ADJACENT_TO /
 * REZONING_CANDIDATE_OF), so a raw force layout scatters them. This module
 * turns the flat node/link arrays into *organised* structure the renderer can
 * draw:
 *
 *   • `buildGroups`   — bucket nodes by an attribute dimension (with a stable
 *                       fallback bucket for nulls), so we can cluster them.
 *   • `groupCenters`  — a deterministic on-canvas anchor per group (circle
 *                       packing) that a clustering force pulls members toward.
 *   • `buildAdjacency`— O(1) neighbour + incident-link lookup for hover/click
 *                       focus highlighting.
 *   • `groupColor`    — a brand-consistent, AA-legible color per group (asset
 *                       class reuses the shared entity-type palette; the others
 *                       use a deterministic brand scale).
 *
 * Everything here is pure (no DOM, no d3) and deterministic so the layout never
 * jumps between renders and the logic is unit-testable in isolation.
 */
import type { KgLink, KgNode } from '@/lib/api/kg';
import { entityTypeColor } from '@/lib/swarm/entityTypeColors';

/* -------------------------------------------------------------------------- */
/* Grouping                                                                   */
/* -------------------------------------------------------------------------- */

/** The attribute a node is organised by. */
export type GroupDimension = 'country' | 'region' | 'assetClass' | 'entityType';

/** The display-ordered set of group-by dimensions (drives the segmented UI). */
export const GROUP_DIMENSIONS: readonly GroupDimension[] = [
  'country',
  'region',
  'assetClass',
  'entityType',
] as const;

/** Short label for a group-by dimension. */
export const GROUP_DIMENSION_LABEL: Record<GroupDimension, string> = {
  country: 'Country',
  region: 'Region',
  assetClass: 'Asset class',
  // Clusters parcels / catalysts / zoning_districts / companies (owners) /
  // regions into their own territories — the fastest way to read owner
  // networks + catalyst anchors alongside the OWNS / ANCHORED_BY edges.
  entityType: 'Entity type',
};

/** Bucket key used when a node has no value for the active dimension. */
export const UNGROUPED_KEY = '—';

/** The raw attribute value for a node under a dimension (no fallback applied). */
function rawDimensionValue(node: KgNode, dim: GroupDimension): string | null {
  switch (dim) {
    case 'country':
      return node.country;
    case 'region':
      return node.region;
    case 'assetClass':
      return node.assetClass;
    case 'entityType':
      return node.entityType;
    default:
      return null;
  }
}

/**
 * The group key for a node under a dimension. Null/empty/sentinel (`??`) values
 * collapse into the stable `UNGROUPED_KEY` bucket so every node belongs to
 * exactly one territory.
 */
export function groupKey(node: KgNode, dim: GroupDimension): string {
  const raw = rawDimensionValue(node, dim);
  if (raw == null) return UNGROUPED_KEY;
  const trimmed = raw.trim();
  if (trimmed.length === 0 || trimmed === '??') return UNGROUPED_KEY;
  return trimmed;
}

/**
 * Bucket nodes by group key. Insertion order of the returned Map is
 * deterministic: groups appear in descending member-count order, ties broken
 * lexicographically, with `UNGROUPED_KEY` always last — so downstream center
 * placement and color assignment are stable across renders.
 */
export function buildGroups(nodes: KgNode[], dim: GroupDimension): Map<string, KgNode[]> {
  const raw = new Map<string, KgNode[]>();
  for (const node of nodes) {
    const key = groupKey(node, dim);
    const bucket = raw.get(key);
    if (bucket) bucket.push(node);
    else raw.set(key, [node]);
  }
  const ordered = orderedGroupIds(raw);
  const out = new Map<string, KgNode[]>();
  for (const id of ordered) out.set(id, raw.get(id) ?? []);
  return out;
}

/** Deterministic group ordering: count desc, then key asc, `UNGROUPED_KEY` last. */
function orderedGroupIds(groups: Map<string, KgNode[]>): string[] {
  return Array.from(groups.keys()).sort((a, b) => {
    if (a === UNGROUPED_KEY) return 1;
    if (b === UNGROUPED_KEY) return -1;
    const ca = groups.get(a)?.length ?? 0;
    const cb = groups.get(b)?.length ?? 0;
    if (cb !== ca) return cb - ca;
    return a < b ? -1 : a > b ? 1 : 0;
  });
}

/* -------------------------------------------------------------------------- */
/* Group centers (deterministic territory anchors)                            */
/* -------------------------------------------------------------------------- */

export interface Point {
  x: number;
  y: number;
}

/**
 * A stable on-canvas anchor for each group, arranged as concentric rings
 * ("phyllotaxis"-style) around the canvas center. The ordering of `groupIds`
 * is honoured verbatim, so passing the ordered keys from `buildGroups` yields a
 * layout that does not jump when unrelated nodes change.
 *
 * Returned as a plain record keyed by group id (cheap for the force accessor).
 */
export function groupCenters(
  groupIds: string[],
  width: number,
  height: number,
): Record<string, Point> {
  const out: Record<string, Point> = {};
  const n = groupIds.length;
  if (n === 0) return out;

  const cx = width / 2;
  const cy = height / 2;

  if (n === 1) {
    out[groupIds[0]] = { x: cx, y: cy };
    return out;
  }

  // Radius budget: keep centers inside ~80% of the smaller half-dimension so
  // hull territories have room to breathe at the edges.
  const maxR = Math.max(1, Math.min(width, height) * 0.4);
  // Golden-angle phyllotaxis gives an even, deterministic spread for any count.
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < n; i += 1) {
    // sqrt distributes points by area (denser packing near the center fills out
    // evenly); +0.5 keeps the very first point off the exact center.
    const r = maxR * Math.sqrt((i + 0.5) / n);
    const theta = i * golden;
    out[groupIds[i]] = { x: cx + r * Math.cos(theta), y: cy + r * Math.sin(theta) };
  }
  return out;
}

/* -------------------------------------------------------------------------- */
/* Adjacency (O(1) neighbour + incident-link lookup for focus highlighting)   */
/* -------------------------------------------------------------------------- */

/** A stable per-link identity: `source|target|predicate`. */
export function linkKey(source: string, target: string, predicate: string): string {
  return `${source}|${target}|${predicate}`;
}

export interface Adjacency {
  /** node id → set of directly-connected node ids (undirected). */
  neighbors: Map<string, Set<string>>;
  /** node id → set of incident link keys. */
  linksByNode: Map<string, Set<string>>;
}

/**
 * Build undirected adjacency + per-node incident-link sets from the link list.
 * Endpoints may arrive as plain id strings (pre-simulation) or as resolved node
 * objects (post-simulation, react-force-graph mutates them) — we read the id off
 * either shape so this works at any point in the render cycle.
 */
export function buildAdjacency(links: KgLink[]): Adjacency {
  const neighbors = new Map<string, Set<string>>();
  const linksByNode = new Map<string, Set<string>>();

  const addNeighbor = (a: string, b: string) => {
    const set = neighbors.get(a);
    if (set) set.add(b);
    else neighbors.set(a, new Set([b]));
  };
  const addLink = (id: string, key: string) => {
    const set = linksByNode.get(id);
    if (set) set.add(key);
    else linksByNode.set(id, new Set([key]));
  };

  for (const link of links) {
    const source = endpointId(link.source);
    const target = endpointId(link.target);
    if (source == null || target == null) continue;
    const key = linkKey(source, target, link.predicate);
    addNeighbor(source, target);
    addNeighbor(target, source);
    addLink(source, key);
    addLink(target, key);
  }

  return { neighbors, linksByNode };
}

/** Read a link endpoint id whether it's a raw id or a resolved node object. */
export function endpointId(endpoint: unknown): string | null {
  if (typeof endpoint === 'string') return endpoint;
  if (endpoint && typeof endpoint === 'object') {
    const id = (endpoint as { id?: unknown }).id;
    if (typeof id === 'string') return id;
  }
  return null;
}

/* -------------------------------------------------------------------------- */
/* Group color (brand-consistent, deterministic, AA-legible)                  */
/* -------------------------------------------------------------------------- */

/**
 * A deterministic brand territory palette for the spatial group-by dimensions
 * (country / region). Hand-picked so adjacent entries stay distinguishable and
 * every swatch is legible (used at low alpha for hull fills + full strength for
 * the label dot). Asset class and entity type reuse the shared entity-type
 * palette so the Map and Graph legends stay in lockstep.
 */
const TERRITORY_PALETTE: readonly string[] = [
  '#4A7C2A', // brand green (deep)
  '#76BC21', // brand green
  '#2F6F4F', // pine
  '#8C9A2B', // olive
  '#5C7A3A', // moss
  '#A3B18A', // sage
  '#6B7280', // slate
  '#78716C', // stone-500
  '#57534E', // stone-600
  '#3F6212', // forest
  '#65A30D', // lime-700
  '#0F766E', // teal-700
];

/** FNV-1a hash → stable index into the territory palette (order-independent). */
function hashIndex(key: string, modulo: number): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < key.length; i += 1) {
    h ^= key.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return Math.abs(h) % modulo;
}

/** Neutral color for the `UNGROUPED_KEY` bucket (stone-400). */
export const UNGROUPED_COLOR = '#A8A29E';

/**
 * Resolve a group's color. `assetClass` and `entityType` reuse the canonical
 * entity-type palette so the Map and Graph stay in lockstep; the spatial
 * dimensions (country / region) use a deterministic brand-tinted scale. The
 * `UNGROUPED_KEY` bucket is always neutral.
 */
export function groupColor(dim: GroupDimension, groupId: string): string {
  if (groupId === UNGROUPED_KEY) return UNGROUPED_COLOR;
  if (dim === 'assetClass' || dim === 'entityType') return entityTypeColor(groupId);
  return TERRITORY_PALETTE[hashIndex(groupId, TERRITORY_PALETTE.length)];
}

/* -------------------------------------------------------------------------- */
/* Hub synthesis ("Connect groups" overlay)                                   */
/* -------------------------------------------------------------------------- */

/**
 * Sentinel predicate for synthetic hub→member membership links. Deliberately
 * NOT one of the four real KG predicates so it never collides in adjacency /
 * curvature / color maps, and the renderer can style it as a secondary,
 * non-particle, dashed grey edge.
 */
export const HUB_MEMBERSHIP_PREDICATE = 'MEMBER_OF';

/** Stable id for the synthetic hub of a `(dimension, groupId)` pair. */
export function hubId(dim: GroupDimension, groupId: string): string {
  return `hub:${dim}:${groupId}`;
}

/** True iff `id` is a synthetic hub id for the active dimension. */
export function isHubId(id: string): boolean {
  return id.startsWith('hub:');
}

/** A synthetic "hub" node injected to anchor each territory (toggleable). */
export interface SynthHub {
  id: string;
  label: string;
  dimension: GroupDimension;
  groupId: string;
  memberIds: string[];
  color: string;
}

/**
 * Synthesise one hub node per group + one membership link per member, so sparse
 * territories (most KG entities carry no real edge) gain a visible spine the
 * clustering force can converge on.
 *
 * Decisions:
 *   • The `UNGROUPED_KEY` bucket is **skipped** — orphans share no real identity,
 *     so anchoring them to a fake "—" hub would assert a relationship that does
 *     not exist. They stay loose in their neutral territory.
 *   • Membership links use the `HUB_MEMBERSHIP_PREDICATE` sentinel so they read
 *     as clearly secondary to the four real, particle-flowing relations.
 *   • Hub `label` is `groupId · count` (mirrors the territory label) and `color`
 *     is the group's territory color, so hub and hull read as one unit.
 *
 * Pure + deterministic (honours the `groups` Map's existing order). Returns
 * empty when there are no non-ungrouped groups.
 */
export function synthesizeHubs(
  groups: Map<string, KgNode[]>,
  dim: GroupDimension,
): { hubs: SynthHub[]; links: KgLink[] } {
  const hubs: SynthHub[] = [];
  const links: KgLink[] = [];
  for (const [groupId, members] of groups) {
    if (groupId === UNGROUPED_KEY) continue; // don't anchor orphans to a fake hub
    if (members.length === 0) continue;
    const id = hubId(dim, groupId);
    hubs.push({
      id,
      label: `${groupId} · ${members.length}`,
      dimension: dim,
      groupId,
      memberIds: members.map((m) => m.id),
      color: groupColor(dim, groupId),
    });
    for (const member of members) {
      links.push({
        source: id,
        target: member.id,
        predicate: HUB_MEMBERSHIP_PREDICATE,
        confidence: 1,
        evidenceRunRefs: [],
      });
    }
  }
  return { hubs, links };
}

/* -------------------------------------------------------------------------- */
/* Growth replay (firstSeenRun playhead visibility)                           */
/* -------------------------------------------------------------------------- */

/**
 * Whether a node is visible at the growth playhead. A node with no
 * `firstSeenRun` (synthetic hubs, or entities lacking provenance) is always
 * visible; otherwise it is visible once the playhead reaches its first-seen run.
 * Run refs are timestamp-prefixed, so a lexicographic compare orders by time —
 * the same ordering the backend `since_run` filter uses.
 *
 * `playhead == null` means "show everything" (no time filter — the default).
 */
export function isNodeVisibleAt(firstSeenRun: string | null, playhead: string | null): boolean {
  if (playhead == null) return true;
  if (firstSeenRun == null) return true;
  return firstSeenRun <= playhead;
}

/**
 * The ordered set of unique `firstSeenRun` values across the given nodes,
 * ascending (lexicographic ⇒ chronological). Drops null/empty refs. This is the
 * domain the growth scrubber steps through.
 */
export function growthRunStops(nodes: KgNode[]): string[] {
  const seen = new Set<string>();
  for (const n of nodes) {
    const r = n.firstSeenRun;
    if (r != null && r.length > 0) seen.add(r);
  }
  return Array.from(seen).sort();
}
