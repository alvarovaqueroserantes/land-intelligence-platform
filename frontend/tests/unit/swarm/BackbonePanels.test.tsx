/**
 * Backbone surfaces — provider health / routing / flags render behaviors.
 *
 * Locks the "dead-asset activation" contract: failure rate → provider pill
 * variant, keyPresent/cascade cues in the routing matrix, and the "needs keys"
 * cue in the flag matrix.
 */
import { describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import type { ReactElement } from 'react';
import { TooltipProvider } from '@/components/ui-v2/Tooltip';
import { ProviderHealthPanel } from '@/components/swarm/monitor/ProviderHealthPanel';
import { RoutingMatrixPanel } from '@/components/swarm/monitor/RoutingMatrixPanel';
import { BackboneFlagsPanel } from '@/components/swarm/settings/BackboneFlagsPanel';
import type { ProviderHealthLive, RoutingMatrix } from '@/lib/api/providers';
import type { SystemFlags } from '@/lib/api/systemFlags';

/** Component renders use SimpleTooltip → wrap in the app-root TooltipProvider. */
function renderT(ui: ReactElement) {
  return render(<TooltipProvider>{ui}</TooltipProvider>);
}

const HEALTH: ProviderHealthLive = {
  windowSize: 50,
  providers: [
    { provider: 'brave', successes: 49, failures: 1, total: 50, failureRate: 0.02 },
    { provider: 'google', successes: 20, failures: 30, total: 50, failureRate: 0.6 },
    { provider: 'llm', successes: 0, failures: 0, total: 0, failureRate: 0 },
  ],
};

describe('ProviderHealthPanel', () => {
  it('renders a pill per provider + the rolling-window label', () => {
    renderT(<ProviderHealthPanel data={HEALTH} />);
    expect(screen.getByText('brave')).toBeInTheDocument();
    // 0.02 → READY, 0.6 → DOWN, quiet → READY
    expect(screen.getAllByText('READY').length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText('DOWN')).toBeInTheDocument();
    expect(screen.getByText(/rolling window/i)).toBeInTheDocument();
  });
});

const ROUTING: RoutingMatrix = {
  cascadeEnabled: false,
  defaultTier: 't1_extract',
  roles: [
    {
      role: 'qualify',
      tier: 't1_extract',
      candidates: [
        { provider: 'deepseek', id: 'deepseek-v4-flash', inPerMtok: 0.14, outPerMtok: 0.28, rpm: 500, keyPresent: true, order: 0 },
      ],
    },
  ],
  providerLayer: {},
};

describe('RoutingMatrixPanel', () => {
  it('shows the cascade state + role rows', () => {
    renderT(<RoutingMatrixPanel data={ROUTING} />);
    expect(screen.getByText('SINGLE-SHOT')).toBeInTheDocument();
    expect(screen.getByText('qualify')).toBeInTheDocument();
    expect(screen.getByText(/default: t1_extract/)).toBeInTheDocument();
  });
});

const FLAGS: SystemFlags = {
  groups: ['governance', 'provider-layer'],
  flags: [
    {
      key: 'REOS_CATALOG_GOVERNS_ASSISTANT',
      label: 'Catalog governs — Assistant',
      description: 'gov',
      group: 'governance',
      default: true,
      value: true,
      needsKeys: false,
      scope: 'env',
      toggleable: false,
    },
    {
      key: 'REOS_TRIBUNAL_PROVIDER_LAYER',
      label: 'Provider layer — Tribunal',
      description: 'pl',
      group: 'provider-layer',
      default: false,
      value: false,
      needsKeys: true,
      scope: 'env',
      toggleable: false,
    },
  ],
};

describe('BackboneFlagsPanel', () => {
  it('shows ON/OFF + a "needs keys" cue when no LLM key is present', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(JSON.stringify(FLAGS), { status: 200 })),
    );
    renderT(<BackboneFlagsPanel llmKeyPresent={false} />);
    expect(await screen.findByText('Catalog governs — Assistant')).toBeInTheDocument();
    // The governance flag renders an ON pill (the banner also says "default ON").
    expect(screen.getAllByText('ON').length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText('OFF')).toBeInTheDocument();
    expect(screen.getByText('needs keys')).toBeInTheDocument();
    vi.unstubAllGlobals();
  });

  it('hides "needs keys" once an LLM key is present', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(JSON.stringify(FLAGS), { status: 200 })),
    );
    renderT(<BackboneFlagsPanel llmKeyPresent={true} />);
    expect(await screen.findByText('Provider layer — Tribunal')).toBeInTheDocument();
    expect(screen.queryByText('needs keys')).not.toBeInTheDocument();
    vi.unstubAllGlobals();
  });
});
