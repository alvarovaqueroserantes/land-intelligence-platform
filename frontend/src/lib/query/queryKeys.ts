/**
 * Canonical query keys — every TanStack Query consumer references these
 * so renames are safe and `invalidateQueries` is precise.
 */
export const queryKeys = {
  runs: {
    all:      ['runs'] as const,
    catalog:  (include?: readonly string[]) => ['runs', 'catalog', include ?? []] as const,
    detail:   (runRef: string) => ['runs', 'detail', runRef] as const,
    trace:    (runRef: string) => ['runs', 'trace', runRef] as const,
    semanticAudit: (runRef: string) => ['runs', 'semantic-audit', runRef] as const,
    artifacts: (runRef: string) => ['runs', 'artifacts', runRef] as const,
    dashboard: (runRef: string) => ['runs', 'dashboard', runRef] as const,
  },
  pipeline: {
    status: ['pipeline', 'status'] as const,
  },
  llm: {
    status: ['llm', 'status'] as const,
  },
  scenarios: {
    list: ['scenarios'] as const,
  },
  jobs: {
    events: (jobId: string) => ['jobs', 'events', jobId] as const,
  },
  portfolio: {
    optimize: (configHash: string) => ['portfolio', 'optimize', configHash] as const,
    frontier: (configHash: string) => ['portfolio', 'frontier', configHash] as const,
  },
  chat: {
    thread: (runRef: string | null) => ['chat', 'thread', runRef ?? 'none'] as const,
  },
} as const;
