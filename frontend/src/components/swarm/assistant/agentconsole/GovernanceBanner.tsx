'use client';

/**
 * Agent Console — governance banner.
 *
 * Catalog edits (model / tier / role / prompt / tools / stage) only *take effect*
 * when the relevant `REOS_CATALOG_GOVERNS_{ASSISTANT,TRIBUNAL,DISCOVERY}` flag is
 * on. This banner names any system whose governance is currently off so an
 * operator never thinks an inert edit has changed behaviour. Clears entirely when
 * all three are on (the default in the cockpit build).
 */
import { AlertTriangle, ShieldCheck } from 'lucide-react';
import type { AgentGovernance } from '@/lib/api/agents';

const SYSTEM_LABEL: Record<keyof AgentGovernance, string> = {
  assistant: 'Assistant',
  tribunal: 'Tribunal',
  discovery: 'Discovery',
};

export function GovernanceBanner({ governance }: { governance: AgentGovernance }) {
  const off = (Object.keys(SYSTEM_LABEL) as Array<keyof AgentGovernance>).filter(
    (k) => !governance[k],
  );

  if (off.length === 0) {
    return (
      <div className="flex items-center gap-2 rounded-lg border border-border-subtle bg-surface-sheet px-3 py-2">
        <ShieldCheck size={15} strokeWidth={1.5} className="shrink-0 text-brand-green-700" aria-hidden="true" />
        <p className="text-caption-sm text-text-secondary">
          Catalog governance is <strong className="text-text-primary">on</strong> for all systems — edits take
          effect immediately.
        </p>
      </div>
    );
  }

  return (
    <div
      role="status"
      className="flex items-start gap-2 rounded-lg border border-signal-conditional/40 bg-signal-conditional-soft/40 px-3 py-2"
    >
      <AlertTriangle size={15} strokeWidth={1.5} className="mt-0.5 shrink-0 text-stone-900" aria-hidden="true" />
      <p className="text-caption-sm text-stone-900">
        Edits to{' '}
        <strong>{off.map((k) => SYSTEM_LABEL[k]).join(', ')}</strong>{' '}
        agents are saved but <strong>inert</strong> until{' '}
        {off.map((k) => (
          <code key={k} className="mx-0.5 text-mono-xs">
            REOS_CATALOG_GOVERNS_{k.toUpperCase()}=1
          </code>
        ))}
        is set.
      </p>
    </div>
  );
}
