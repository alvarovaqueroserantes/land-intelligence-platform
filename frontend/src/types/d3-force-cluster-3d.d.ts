// Ambient declaration for `d3-force-cluster-3d` (ships JS only, no types).
//
// Clustering force for `d3-force-3d` (the engine `react-force-graph` uses): it
// pulls each node toward a per-node cluster center. We type it minimally for the
// subset we use — `.centers(accessor)`, `.strength(n)`, `.centerInertia(n)`.
declare module 'd3-force-cluster-3d' {
  /** A cluster center the force pulls nodes toward (radius is optional). */
  export interface ClusterCenter {
    x?: number;
    y?: number;
    z?: number;
    radius?: number;
  }

  /** The d3-force interface (only the members the engine + we call). */
  export interface ClusterForce<NodeDatum> {
    (alpha: number): void;
    initialize(nodes: NodeDatum[]): void;
    centers(): (node: NodeDatum) => ClusterCenter | undefined;
    centers(
      accessor: (node: NodeDatum) => ClusterCenter | undefined,
    ): ClusterForce<NodeDatum>;
    strength(): number;
    strength(strength: number): ClusterForce<NodeDatum>;
    centerInertia(): number;
    centerInertia(inertia: number): ClusterForce<NodeDatum>;
  }

  export default function forceCluster<NodeDatum = unknown>(): ClusterForce<NodeDatum>;
}
