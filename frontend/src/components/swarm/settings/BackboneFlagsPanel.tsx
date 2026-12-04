'use client';

/**
 * Settings → Backbone segment — the agent-backbone feature-flag matrix.
 *
 * A grouped, read-only view of every backbone flag (`/api/system-flags`): its
 * effective state, its default, its scope, and — for provider-layer / native-tool
 * flags — a "needs keys" cue cross-referenced from `/providers/status`, so an
 * operator never enables a real-LLM-path flag blind. Flags are set out-of-band
 * (deployment / .env); this surface is visibility, not a runtime toggle.
 */
import { useMemo } from 'react';
import { KeyRound, ShieldCheck, SlidersHorizontal } from 'lucide-react';
import { Card } from '@/components/ui-v2/Card';
import { Chip } from '@/components/ui-v2/Chip';
import { StatusPill } from '@/components/ui-v2/StatusPill';
import { EmptyState } from '@/components/ui-v2/EmptyState';
import { Skeleton } from '@/components/ui-v2/Skeleton';
import { SimpleTooltip } from '@/components/ui-v2/Tooltip';
import { useSystemFlags } from '@/hooks/useSystemFlags';
import type { SystemFlag } from '@/lib/api/systemFlags';

const GROUP_LABEL: Record<string, string> = {
  governance: 'Governance',
  'safe-mutation': 'Safe mutation',
  'provider-layer': 'Provider layer',
  'native-tools': 'Native tools',
  observability: 'Observability',
};

const GROUP_HELP: Record<string, string> = {
  governance: 'The agent-definitions catalog governs model / role / prompt per system.',
  'safe-mutation': 'Change-set engine + agent-action kill switch (dry-run → confirm → undo).',
  'provider-layer': 'Routes the real LLM call path through the provider layer — needs provider keys + cassette parity.',
  'native-tools': 'Provider-native tool-calling SSE shape — operator-gated until validated.',
  observability: 'Tracing / diagnostics.',
};

function FlagRow({ flag, llmKeyPresent }: { flag: SystemFlag; llmKeyPresent: boolean }) {
  const needsKeysBlocked = flag.needsKeys && !llmKeyPresent;
  return (
    <div className="flex items-start justify-between gap-3 border-b border-border-subtle py-3 last:border-b-0">
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-body-sm font-medium text-text-primary">{flag.label}</span>
          <code className="text-mono-xs text-text-muted">{flag.key}</code>
          {flag.value !== flag.default ? (
            <Chip size="sm" variant="info">
              overridden
            </Chip>
          ) : null}
        </div>
        <p className="mt-0.5 text-caption-sm text-text-secondary">{flag.description}</p>
        <div className="mt-1 flex flex-wrap items-center gap-2 text-caption-xs text-text-muted">
          <span>scope: {flag.scope}</span>
          <span aria-hidden="true">·</span>
          <span>default: {flag.default ? 'on' : 'off'}</span>
          {needsKeysBlocked ? (
            <SimpleTooltip content="No LLM provider key configured — add one in the Keys tab before enabling.">
              <span className="inline-flex items-center gap-1 text-signal-conditional">
                <KeyRound size={11} strokeWidth={2} aria-hidden="true" />
                needs keys
              </span>
            </SimpleTooltip>
          ) : null}
        </div>
      </div>
      <div className="shrink-0">
        {flag.value ? (
          <StatusPill variant="provider-ready" size="sm">
            ON
          </StatusPill>
        ) : (
          <StatusPill variant={needsKeysBlocked ? 'provider-warming' : 'provider-down'} size="sm" dot={false}>
            OFF
          </StatusPill>
        )}
      </div>
    </div>
  );
}

export interface BackboneFlagsPanelProps {
  /** Whether any LLM provider key is configured (drives "needs keys" cues). */
  llmKeyPresent?: boolean;
}

export function BackboneFlagsPanel({ llmKeyPresent = false }: BackboneFlagsPanelProps) {
  const { data, loading, error } = useSystemFlags();

  const grouped = useMemo(() => {
    const map = new Map<string, SystemFlag[]>();
    for (const g of data?.groups ?? []) map.set(g, []);
    for (const f of data?.flags ?? []) {
      if (!map.has(f.group)) map.set(f.group, []);
      map.get(f.group)!.push(f);
    }
    return Array.from(map.entries()).filter(([, flags]) => flags.length > 0);
  }, [data]);

  if (loading && !data) {
    return (
      <div className="space-y-4">
        {Array.from({ length: 3 }, (_, i) => (
          <Skeleton key={i} className="h-40 w-full rounded-lg" />
        ))}
      </div>
    );
  }

  if (error && !data) {
    return <EmptyState icon={<SlidersHorizontal size={48} />} title="Backend unavailable" description={error} tone="error" />;
  }

  if (grouped.length === 0) {
    return <EmptyState icon={<SlidersHorizontal size={48} />} title="No backbone flags reported" />;
  }

  return (
    <div className="space-y-4">
      <div className="flex items-start gap-3 rounded-lg border border-border-subtle bg-surface-sheet px-4 py-3">
        <ShieldCheck size={18} strokeWidth={1.5} className="mt-0.5 shrink-0 text-brand-green-700" />
        <p className="text-caption-sm text-text-secondary">
          Governance + change-set default <strong className="text-text-primary">ON</strong> (deterministic,
          reversible, keyless). Provider-layer + native-tool flags stay operator-gated — flip them via
          deployment / <code className="text-mono-xs">.env</code> once provider keys + cassette parity are in place.
        </p>
      </div>

      {grouped.map(([group, flags]) => (
        <Card key={group} variant="flat" padding="none">
          <header className="border-b border-border-subtle px-4 py-3">
            <p className="text-body-sm font-medium text-text-primary">
              {GROUP_LABEL[group] ?? group}
            </p>
            {GROUP_HELP[group] ? (
              <p className="mt-0.5 text-caption-xs text-text-muted">{GROUP_HELP[group]}</p>
            ) : null}
          </header>
          <div className="px-4">
            {flags.map((f) => (
              <FlagRow key={f.key} flag={f} llmKeyPresent={llmKeyPresent} />
            ))}
          </div>
        </Card>
      ))}
    </div>
  );
}
